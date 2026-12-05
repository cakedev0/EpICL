"""The EpICL network: Kumo-Tabular's regressor trunk (S or L) as released, frozen, and the EpICL tail, a retrained copy of
its last two ICL layers, norm and head that outputs the deep-GP channels. The latent models add zproj, the map of a
latent z ~ N(0, I) onto the input of the tail: one head pass per draw z_k."""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from . import gp
from ._sdm.cache import KVCacheEntry

CHUNK = 4                                                       # latent draws per pass of the tail


def icl_layer(layer: nn.Module, h: Tensor, n: int, kv: int | None, last: bool = False) -> Tensor:
    """One Kumo ICL layer, keys = the n context rows (the last layer: the queries h[:, n:] only). kv: Kumo's grouped KV
    heads (large: 2), as Kumo's own forward: the context rows attend with every head, the query rows read only the
    first kv heads of the context keys / values, repeated here to every query head (the same attention without
    torch's grouped-query fallback, which needs (heads, queries, n) weights). None: every head for every row."""
    if not kv:
        return layer(query=h[:, n:] if last else h, key_value=h[:, :n])
    hc, (k, v) = layer(query=h[:, :0] if last else h[:, :n], key_value=h[:, :n], return_key_value=True)
    r = k.shape[-2] // kv
    hq = layer(query=h[:, n:], key_value=KVCacheEntry(key=k[..., :kv, :].repeat_interleave(r, -2),
                                                      value=v[..., :kv, :].repeat_interleave(r, -2)))
    return hq if last else torch.cat([hc, hq], 1)


def _moments(xc: Tensor) -> tuple[Tensor, Tensor]:
    """The mean and scale (1, 1, F) that standardise each column, from the context rows xc (1, n, F). A missing cell
    (NaN) is ignored here and left to the trunk, which treats it as Kumo-Tabular does: the column's context mean and a
    learned missingness embedding. A column without any observed context cell is missing for every row."""
    if not xc.isnan().any():
        return xc.mean(1, keepdim=True), xc.std(1, unbiased=False, keepdim=True) + 1e-6
    mu = xc.nanmean(1, keepdim=True)                                         # NaN: no observed cell, the column stays NaN
    return mu, (xc - mu).pow(2).nanmean(1, keepdim=True).sqrt() + 1e-6


class _Tail(nn.Module):
    def __init__(self, icl: nn.Module, unfreeze: int, width: int, zshape: tuple | None) -> None:
        super().__init__()
        self.layers = nn.ModuleList(copy.deepcopy(list(icl.layers[len(icl.layers) - unfreeze:])))
        self.norm, self.head = copy.deepcopy(icl.norm), copy.deepcopy(icl.head)
        self.head[-1] = nn.Linear(self.head[-1].in_features, width, device="meta")
        self.gp_nu_raw = nn.Parameter(torch.empty((), device="meta"))
        if zshape:
            self.zproj = nn.Linear(zshape[1], zshape[0], device="meta")


class EpICLNet(nn.Module):
    def __init__(self, config: dict, trunk: dict[str, Tensor], tail: dict[str, Tensor], device: str) -> None:
        super().__init__()
        from ._sdm.models import KumoTabular
        self.config, self.device = config, torch.device(device)
        lat = config.get("latent")
        self.kumo = KumoTabular(task="regression", size=config["size"], pretrained=False, device="meta")
        self.net = next(iter(self.kumo.models.values()))           # Kumo whole: its marginals use every layer
        self.tail = _Tail(self.net.icl_block, config["unfreeze"], sum(gp.widths(config["gp_rank"], config["warp_bins"])),
                          lat and tuple(tail["zproj.weight"].shape))
        self.net.load_state_dict(trunk, assign=True)
        self.tail.load_state_dict(tail, assign=True)
        n = len(self.net.icl_block.layers)
        self.frozen = list(self.net.icl_block.layers[:n - config["unfreeze"]])   # the tail runs in place of the others
        self.own = list(self.net.icl_block.layers[n - config["unfreeze"]:])      # Kumo's own, for its marginals
        self.kv = self.net.icl_block.kv_heads if config["kv_fix"] else None      # Kumo's grouped KV heads, as trained
        self.requires_grad_(False)                                                 # inference only: no autograd graph
        self.to(self.device).eval()

    @torch.no_grad()
    def features(self, x: Tensor, y: Tensor, ctx: dict | None = None) -> Tensor:
        """The input of the tail (1, n + T + n, D): the frozen trunk on [context, queries, copies of the context inputs]
        (the copies are read as queries, for the conditioning). x (1, n + T, F) raw, y (1, n) the context labels.
        ctx: the context's share recorded by context(): only the queries run."""
        n, icl = y.shape[1], self.net.icl_block
        if ctx is not None:
            return torch.cat([ctx["g_c"], self._queries(ctx, x[:, n:]), ctx["g_copies"]], 1)
        x = torch.cat([x, x[:, :n]], 1)
        mu, sd = _moments(x[:, :n])
        x = ((x - mu) / sd).clamp(-4, 4)
        ys = ((y - y.mean(1, keepdim=True)) / y.std(1, unbiased=False, keepdim=True).clamp_min(1e-3)).clamp(-10, 10)
        mask = torch.zeros(x.shape[0], x.shape[-1], dtype=torch.bool, device=x.device)
        h = self.net.row_project(self.net.row_embedding(x, ys, mask))
        h[:, :n] += icl.y_lin(ys.unsqueeze(-1)).to(h.dtype)
        for layer in self.frozen:
            h = icl_layer(layer, h, n, self.kv)
        return h

    @torch.no_grad()
    def context(self, xc: np.ndarray, yc: np.ndarray, kumo: bool = False) -> dict:
        """The context's share of the frozen trunk, recorded once (kv_cache): its standardisation, Kumo's row-embedding
        cache (record, then replay), the key / value projections of every frozen ICL layer (the first kv heads of Kumo
        L, repeated at use, as icl_layer), and the tail inputs of the context rows and of their copies read as queries.
        It depends on the context alone: every query row attends to the context rows only. kumo: also the projections
        of Kumo's own last layers, for quantiles()."""
        from ._sdm.cache import Cache
        icl = self.net.icl_block
        x = torch.as_tensor(xc, dtype=torch.float32, device=self.device)[None]
        y = torch.as_tensor(yc, dtype=torch.float32, device=self.device)[None]
        mu, sd = _moments(x)
        ctx = dict(mu=mu, sd=sd, cache=Cache(), mask=torch.zeros(1, x.shape[-1], dtype=torch.bool, device=self.device))
        ys = ((y - y.mean(1, keepdim=True)) / y.std(1, unbiased=False, keepdim=True).clamp_min(1e-3)).clamp(-10, 10)
        h = self.net.row_project(self.net.row_embedding(((x - ctx["mu"]) / ctx["sd"]).clamp(-4, 4), ys, ctx["mask"],
                                                        cache=ctx["cache"]))
        ctx["cache"].freeze()
        h = h + icl.y_lin(ys.unsqueeze(-1)).to(h.dtype)
        ctx["g_c"], ctx["kv"] = self._record(self.frozen, h)
        ctx["g_copies"] = self._queries(ctx, x)
        if kumo:
            ctx["own_kv"] = self._record(self.own, ctx["g_c"])[1]
        return ctx

    def _record(self, layers: list, h: Tensor) -> tuple[Tensor, list]:
        """The context rows h (1, n, D) through layers, and each layer's key / value projections of them: the first kv
        heads only for Kumo L, with the number of query heads each one serves."""
        kvs = []
        for layer in layers:
            h, (k, v) = layer(query=h, key_value=h, return_key_value=True)
            kvs.append((k[..., :self.kv, :].contiguous(), v[..., :self.kv, :].contiguous(), k.shape[-2] // self.kv)
                       if self.kv else (k, v, 1))
        return h, kvs

    def _replay(self, layers: list, kvs: list, h: Tensor) -> Tensor:
        """Query rows h (1, T, D) through layers, against the recorded keys / values of the context."""
        for layer, (k, v, rep) in zip(layers, kvs):
            if rep > 1:
                k, v = k.repeat_interleave(rep, -2), v.repeat_interleave(rep, -2)
            h = layer(query=h, key_value=KVCacheEntry(key=k, value=v))
        return h

    def _queries(self, ctx: dict, x: Tensor) -> Tensor:
        """The frozen trunk on query rows x (1, T, F) raw, against a recorded context: (1, T, D)."""
        h = self.net.row_project(self.net.row_embedding(((x - ctx["mu"]) / ctx["sd"]).clamp(-4, 4), x.new_zeros(1, 0),
                                                        ctx["mask"], cache=ctx["cache"]))
        return self._replay(self.frozen, ctx["kv"], h)

    @torch.no_grad()
    def head(self, g: Tensor, n: int) -> Tensor:
        """The tail on g (B, rows, D): the head channels (B, T + n, width) at the queries, then at the context copies."""
        t = self.tail
        for layer in t.layers[:-1]:
            g = icl_layer(layer, g, n, self.kv)
        return t.head(t.norm(icl_layer(t.layers[-1], g, n, self.kv, last=True))).float()

    @torch.no_grad()
    def quantiles(self, g: Tensor, n: int, ctx: dict | None = None) -> Tensor:
        """Kumo-Tabular's 999 quantiles (T, 999) at the queries, in the labels as the trunk read them (standardised):
        Kumo's own last layers, norm and quantile head on the tail's input g, the output of features()."""
        icl = self.net.icl_block
        assert self.kv == icl.kv_heads, "the trunk was not run with Kumo's own key / value heads"
        if ctx is not None:
            h = self._replay(self.own, ctx["own_kv"], g[:, n:g.shape[1] - n])
        else:
            h = g[:, :g.shape[1] - n]                                  # without the copies of the context
            for layer in self.own[:-1]:
                h = icl_layer(layer, h, n, self.kv)
            h = icl_layer(self.own[-1], h, n, self.kv, last=True)
        return icl.head(icl.norm(h))[0].float()

    @torch.no_grad()
    def law(self, xc: np.ndarray, yc: np.ndarray, xq: np.ndarray, jit: float, joint: bool, n_draws: int = 32,
            rff_dim: int | None = None, seed: int = 0, ctx: dict | None = None, kumo: bool = False) -> dict:
        """The predictive law at the queries xq given the context (xc, yc), yc standardised: K weighted draws (K = 1 for
        a plain head), each a Student-t process in its own warped space z, float64 on the CPU:
            w (K,), nu (K,) posterior degrees of freedom, mu (K, T), var_f (K, T) function and noise (K, T) variances,
            wp (K, T, W) the warp of each target; joint: cov (K, T, T) the function covariance.
        jit: the training jitter, on every Cholesky and on the targets' noise (the loss's jitter of the target block).
        n_draws: the latent draws z_k (a latent head only), from a generator seeded with seed (0 in the paper), as
        warp_hyper_infer. rff_dim: the kernel through that many random Fourier features (conditioning linear in n);
        None: exact. ctx: the context recorded by context() (kv_cache), whose trunk then runs on the queries only.
        kumo: also q (T, 999), Kumo-Tabular's quantiles of the labels from the same pass of the trunk (quantiles())."""
        c, n = self.config, len(yc)
        x = torch.as_tensor(np.concatenate([xc, xq]), dtype=torch.float32, device=self.device)[None]
        y = torch.as_tensor(yc, dtype=torch.float32, device=self.device)[None]
        g = self.features(x, y, ctx)
        if not c.get("latent"):
            nu = c["nu_min"] + F.softplus(self.tail.gp_nu_raw)
            p = gp.posterior(self.head(g, n), y, nu, c["gp_rank"], c["warp_bins"], jit, rff_dim, joint)
            d = dict(w=torch.ones(1), nu=torch.tensor([float(nu.double()) + n]), mu=p["mu"][None],
                     var_f=p["phi"].pow(2).sum(-1)[None], noise=p["s2"][None], wp=p["wp"][None])
            if joint:
                d["cov"] = (p["phi"] @ p["phi"].T)[None]
        else:
            lat = c["latent"]
            z = torch.randn(1, n_draws, lat["z_dim"], generator=torch.Generator().manual_seed(seed)).to(self.device)
            nu = c["nu_min"] + F.softplus(self.tail.gp_nu_raw.double())
            ps = []                                                     # CHUNK draws at a time: bounded memory
            for i in range(0, n_draws, CHUNK):
                out = self.head((g.unsqueeze(1) + self.tail.zproj(z[:, i:i + CHUNK]).unsqueeze(2)).flatten(0, 1), n).double()
                p = gp.draws(out, y, nu.expand(len(out)), c["gp_rank"], c["warp_bins"], jit, rff_dim, joint)
                if joint:
                    p["var_f"] = p["cov_f"].diagonal(dim1=-2, dim2=-1)
                ps.append({k: v.cpu() for k, v in p.items()})
            p = {k: torch.cat([q[k] for q in ps]) for k in ps[0]}
            d = dict(w=torch.log_softmax(p["ev"], 0).exp(), nu=p["nu"], mu=p["mu"], var_f=p["var_f"], noise=p["noise"], wp=p["wp"])
            if joint:
                d["cov"] = p["cov_f"]
        if kumo:                                                             # back from the trunk's labels to yc's
            d["q"] = self.quantiles(g, n, ctx) * y.std(unbiased=False).clamp_min(1e-3) + y.mean()
        if jit:                                                              # the loss's jitter of the target block
            d["noise"] = d["noise"] + jit * (d["var_f"] + d["noise"]).mean(-1, keepdim=True).clamp_min(1.0)
        return {k: v.detach().double().cpu() for k, v in d.items()}

    @torch.no_grad()
    def marginals(self, xc: np.ndarray, yc: np.ndarray, xq: np.ndarray, n_estimators: int, seed: int,
                  batch: int = 1000) -> np.ndarray:
        """Kumo-Tabular's sorted 999 quantiles (T, 999) at the queries, by Kumo's own recipe and estimator ensemble, the
        released network whole (its own last layers and quantile head)."""
        from ._sdm import TableTensor
        cols = [f"x{i}" for i in range(xc.shape[1])]
        table = lambda a, c: TableTensor.from_tensor(torch.as_tensor(a, dtype=torch.float32, device=self.device), c)
        gen = torch.Generator(device=self.device).manual_seed(seed)
        self.kumo.fit(x=table(xc, cols), y=table(yc[:, None], ["y"]), num_estimators=n_estimators, generator=gen)
        q = [self.kumo.predict(table(xq[i:i + batch], cols)).numerical.float().cpu().numpy() for i in range(0, len(xq), batch)]
        self.kumo.clear()
        return np.sort(np.concatenate(q), axis=1)
