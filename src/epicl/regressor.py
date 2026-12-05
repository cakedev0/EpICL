"""EpICLRegressor: the scikit-learn interface."""
from __future__ import annotations

import hashlib
import inspect
import time
from contextlib import contextmanager

import numpy as np
import torch
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_array, check_is_fitted, column_or_1d

from . import copula, gp, law
from .encode import TableEncoder
from .model import EpICLNet
from .views import Views
from .weights import MODELS, load, resolve

_NETS: dict = {}
N_ESTIMATORS = {"large": 16, "small": 8}                         # the default ensemble of each size
# missing values pass the input checks (scikit-learn 1.6 renamed force_all_finite to ensure_all_finite)
_ALLOW_NAN = {("ensure_all_finite" if "ensure_all_finite" in inspect.signature(check_array).parameters
               else "force_all_finite"): "allow-nan"}


@contextmanager
def _threads(n: int | None):
    """torch's CPU threads set to n inside, restored after; None: unchanged."""
    if n is None:
        yield
        return
    old = torch.get_num_threads()
    torch.set_num_threads(n)
    try:
        yield
    finally:
        torch.set_num_threads(old)


def _net(size: str, latent: bool, weights: str | None, device: str) -> EpICLNet:
    """One network per model, weights and device, shared by every estimator: it holds up to 1 GB."""
    key = (size, latent, weights, device)
    if key not in _NETS:
        name = MODELS[size, latent]
        _NETS[key] = EpICLNet(*load(resolve(name, size, weights), name, size), device)
    return _NETS[key]


class EpICLRegressor(RegressorMixin, BaseEstimator):
    """In-context regression with a joint predictive law and an epistemic / aleatoric split.

    ``fit`` only stores the training rows: every prediction conditions on them in one forward pass, no training.
    The predictive law is a Student-t process over the test rows, in a warped space learned per row, so the marginals
    can be skewed or heavy-tailed. The latent models mix such processes, weighted by how well each explains the
    training rows (``n_draws``). ``predict_epistemic() ** 2 + predict_aleatoric() ** 2 == predict_std() ** 2``.

    Parameters
    ----------
    size : {"large", "small"}, default="large"
        The trunk: Kumo-Tabular L (the paper's main model) or S (smaller and faster).
    latent : bool, default=False
        The latent model (EpICL-Lat): a mixture over a latent variable, for multimodal or table-level uncertainty.
    n_estimators : int, optional
        The ensemble, as Kumo-Tabular's: estimator i sees the table through member i of Kumo-Tabular's default
        preprocessing recipe (numerical transforms, sign flips and shuffles of the columns, a sign flip of the target),
        and the predictive law is the equal-weight mixture of the estimators' laws. 1: the raw table, one pass.
        Default: 16 for a large model, 8 for a small one. The paper reports 1 and 16. The cost grows linearly with
        it.
    n_draws : int, default=32
        The latent models only: the draws of the latent variable (fixed by random_state), each a Student-t process, mixed
        by their evidence on the training rows. The paper uses 32. The cost grows linearly with it; fewer draws give a
        cruder mixture.
    rff : int, optional
        For large training sets (beyond about 10 000 rows): the kernel through that many random Fourier features, e.g.
        1024, so that conditioning on n training rows costs O(n rff^2) time and O(n rff) memory instead of O(n^3) and
        O(n^2). None (default): the exact kernel, as the models were trained and evaluated. The approximation biases
        the epistemic part downwards far from the training rows, and pays when n is much larger than rff.
    kv_cache : bool, default=False
        Run the training rows through the network once, at fit, and keep their share of it (Kumo's row-embedding cache
        and the key / value projections of every frozen layer, per estimator): every later prediction runs the test
        rows only, which makes repeated predictions much faster. The cache takes memory on the device, growing with
        the number of training rows, of columns and of estimators.
    jitter : float, optional
        Added to every covariance the head factorises. Default: the jitter the model was trained with, read from its
        config; keep it. As in training, it scales with the mean variance of the block of query rows, so a row's law
        depends very slightly (about the jitter, relative) on the other rows of its block.
    device : str, optional
        "cuda" when available, else "cpu".
    weights : str, optional
        A local folder with the weight files, or a Hugging Face repository; default: the released weights, downloaded
        once.
    random_state : int, default=0
        Seed of everything random: the estimators' views of the recipe, the latent draws and ``sample_joint``. 0 gives
        the paper's models.
    n_jobs : int, optional
        torch's CPU threads during fit and the predictions; None: torch's current setting.
    verbose : bool, default=False
        Print the progress of the predictions.
    query_batch_size : int, default=1024
        Test rows sent through the network together by predict, predict_std, predict_quantiles, predict_interval,
        predict_epistemic and predict_aleatoric. Without kv_cache, each pass reruns the network on all the training
        rows, so a larger block is faster; memory grows with it (the covariance of the block is query_batch_size
        squared). It does not change the predictions, up to the training jitter (about 1e-5 relative). ``sample_joint``
        runs all its rows in one pass, since it needs the covariance between them.

    X: a numerical array or a pandas DataFrame; columns that are not numerical (strings, categories, booleans) are
    coded as ordinal codes learned at fit. Missing values (NaN, None) are allowed in X, at fit and at predict: the
    network treats them as Kumo-Tabular does, with the column's mean over the training rows and a learned missingness
    embedding. The labels y must be observed.
    """

    def __init__(self, size: str = "large", latent: bool = False, n_estimators: int | None = None, n_draws: int = 32,
                 rff: int | None = None, kv_cache: bool = False, jitter: float | None = None, device: str | None = None,
                 weights: str | None = None, random_state: int = 0, n_jobs: int | None = None, verbose: bool = False,
                 query_batch_size: int = 1024) -> None:
        self.size = size
        self.latent = latent
        self.n_estimators = n_estimators
        self.n_draws = n_draws
        self.rff = rff
        self.kv_cache = kv_cache
        self.jitter = jitter
        self.device = device
        self.weights = weights
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.verbose = verbose
        self.query_batch_size = query_batch_size

    def fit(self, X, y) -> "EpICLRegressor":
        assert (self.size, bool(self.latent)) in MODELS, f"size must be 'large' or 'small', got {self.size!r}"
        n_estimators = int(N_ESTIMATORS[self.size] if self.n_estimators is None else self.n_estimators)
        assert n_estimators >= 1, f"n_estimators must be at least 1, got {self.n_estimators}"
        assert int(self.n_draws) >= 1, f"n_draws must be at least 1, got {self.n_draws}"
        assert self.rff is None or int(self.rff) >= 1, f"rff must be None or a number of features, got {self.rff}"
        self.encoder_ = TableEncoder().fit(X)
        if self.encoder_.columns_ is not None:
            self.feature_names_in_ = np.asarray(self.encoder_.columns_, dtype=object)
        X = check_array(self.encoder_.transform(X), dtype=np.float64, **_ALLOW_NAN)
        y = column_or_1d(y).astype(np.float64)
        assert len(X) == len(y) >= 2 and np.isfinite(y).all(), "need at least 2 rows and finite labels"
        t0 = time.time()
        self.n_features_in_ = X.shape[1]
        self.X_ = X
        self.y_mean_, self.y_scale_ = float(y.mean()), max(float(y.std()), 1e-12)
        self.y_ = (y - self.y_mean_) / self.y_scale_
        self.device_ = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        # the parameters take effect here: a later set_params changes nothing until the next fit
        self.fit_ = dict(size=self.size, latent=bool(self.latent), weights=self.weights, n_draws=int(self.n_draws),
                         rff=self.rff and int(self.rff), seed=int(self.random_state),
                         shared=bool(getattr(self, "shared_trunk", False)))
        self._cache, self.contexts_ = None, None
        with _threads(self.n_jobs):
            self.views_ = Views(X, self.y_, n_estimators, self.fit_["seed"])
            net = self._net()                                     # download / load now, not at the first predict
            self.jitter_ = net.config["train_jitter"] if self.jitter is None else self.jitter
            if self.kv_cache:
                self.contexts_ = [net.context(xc, s * self.y_, self.fit_["shared"])
                                  for xc, s in zip(self.views_.xc, self.views_.sign)]
        self._log(f"fit: {len(X)} rows, {self.views_.n} estimators{', context cached' if self.kv_cache else ''}", t0)
        return self

    def _log(self, msg: str, t0: float) -> None:
        if self.verbose:
            print(f"[EpICL] {msg} ({time.time() - t0:.1f} s)", flush=True)

    def _net(self) -> EpICLNet:
        return _net(self.fit_["size"], self.fit_["latent"], self.fit_["weights"], self.device_)

    def _check(self, X) -> np.ndarray:
        check_is_fitted(self)
        X = check_array(self.encoder_.transform(X), dtype=np.float64, **_ALLOW_NAN)
        assert X.shape[1] == self.n_features_in_, f"X has {X.shape[1]} features, fitted on {self.n_features_in_}"
        return X

    def _views(self, b: np.ndarray, joint: bool) -> list[dict]:
        """The law of each estimator's view at the rows b (model.EpICLNet.law), as a law of y: a view with a flipped
        target reflected, its weights divided by the number of views. With a shared trunk, also q: Kumo-Tabular's
        sorted quantiles of y from that view."""
        net, bins = self._net(), self._net().config["warp_bins"]
        ctxs = self.contexts_ or [None] * self.views_.n
        out = []
        for xc, s, xq, ctx in zip(self.views_.xc, self.views_.sign, self.views_.transform(b), ctxs):
            d = net.law(xc, s * self.y_, xq, self.jitter_, joint, self.fit_["n_draws"], self.fit_["rff"],
                        self.fit_["seed"], ctx, self.fit_["shared"])
            if s < 0:                                               # this view predicts -y
                d["mu"], d["wp"] = -d["mu"], gp.reflect(d["wp"], bins)
            if "q" in d:
                d["q"] = (s * d["q"]).sort(-1).values
            d["w"] = d["w"] / self.views_.n
            out.append(d)
        return out

    def _blocks(self, X, joint: bool) -> tuple[list, tuple | None, np.ndarray]:
        """The query blocks of X (encoded once, here), the key of the call (None if the last call's cache already
        answers) and X encoded."""
        X = self._check(X)
        key = (hashlib.sha1(X.tobytes()).hexdigest(), X.shape)
        if self._cache is not None and self._cache["key"] == key and (self._cache["joint"] or not joint):
            return [], None, X
        bs = self.query_batch_size
        return ([X] if joint else [X[i:i + bs] for i in range(0, len(X), bs)]), key, X

    def _law(self, X, joint: bool = False) -> dict:
        """The marginal laws at the rows of X, in the standardised y; joint: one pass over all rows, with the function
        covariance between them. The last call is cached."""
        blocks, key, _ = self._blocks(X, joint)
        if key is None:
            return self._cache
        t0, parts = time.time(), []
        with _threads(self.n_jobs):
            for j, b in enumerate(blocks):
                parts.append(self._part(self._views(b, joint)))
                self._log(f"block {j + 1}/{len(blocks)}: {len(b)} rows x {self.views_.n} estimators", t0)
        self._cache = {"key": key, "joint": joint, "parts": parts}
        return self._cache

    def _part(self, views: list[dict]) -> dict:
        """The law of a block of rows from its views: their mixture."""
        return {k: torch.cat([e[k] for e in views]) for k in views[0]}

    def _split(self, p: dict) -> dict:
        """The mean of a block of rows and the split of their variance: mean, epi2, alea2."""
        return law.split(p, self._net().config["warp_bins"], self.device_)

    def _moments(self, X, joint: bool = False) -> dict:
        """_law with the mean and the split of the variance of each row (mean, epi2, alea2): a quadrature per row,
        run at the first call that needs it and kept with the cached law."""
        o = self._law(X, joint)
        if "mean" not in o:
            with _threads(self.n_jobs):
                ms = [self._split(p) for p in o["parts"]]
            o.update({k: torch.cat([m[k] for m in ms]) for k in ("mean", "epi2", "alea2")})
        return o

    def predict(self, X) -> np.ndarray:
        """The predictive mean."""
        return self._moments(X)["mean"].numpy() * self.y_scale_ + self.y_mean_

    def predict_std(self, X) -> np.ndarray:
        """The total predictive standard deviation."""
        o = self._moments(X)
        return (o["epi2"] + o["alea2"]).sqrt().numpy() * self.y_scale_

    def predict_quantiles(self, X, alphas=(0.05, 0.5, 0.95)) -> np.ndarray:
        """The predictive quantiles at the levels alphas, shape (len(X), len(alphas))."""
        bins = self._net().config["warp_bins"]
        q = torch.cat([law.quantiles(d, np.asarray(alphas, dtype=np.float64), bins) for d in self._law(X)["parts"]])
        return q.numpy() * self.y_scale_ + self.y_mean_

    def predict_interval(self, X, coverage: float = 0.9) -> tuple[np.ndarray, np.ndarray]:
        """The central predictive interval of that coverage: (lower, upper)."""
        q = self.predict_quantiles(X, ((1 - coverage) / 2, (1 + coverage) / 2))
        return q[:, 0], q[:, 1]

    def _y(self, X, y) -> torch.Tensor:
        """The labels y of the rows of X, standardised as the training labels."""
        y = column_or_1d(y).astype(np.float64)
        assert len(y) == len(X), f"{len(y)} labels for {len(X)} rows"
        return torch.as_tensor((y - self.y_mean_) / self.y_scale_)

    def predict_logpdf(self, X, y) -> np.ndarray:
        """log p(y_t | x_t) of each row, its marginal predictive log-density at the label y_t (in y units)."""
        ys = self._y(X, y)
        bins, i, out = self._net().config["warp_bins"], 0, []
        for p in self._law(X)["parts"]:
            out.append(self._marginal_logpdf(p, ys[i:i + self._rows(p)], bins))
            i += self._rows(p)
        return torch.cat(out).numpy() - np.log(self.y_scale_)

    def predict_cdf(self, X, y) -> np.ndarray:
        """P(Y_t <= y_t | x_t) of each row: the PIT values, uniform when the predictive law is calibrated."""
        ys = self._y(X, y)
        bins, i, out = self._net().config["warp_bins"], 0, []
        for p in self._law(X)["parts"]:
            out.append(self._marginal_cdf(p, ys[i:i + self._rows(p)], bins))
            i += self._rows(p)
        return torch.cat(out).numpy()

    def joint_logpdf(self, X, y) -> float:
        """log p(y_1, ..., y_T | x_1, ..., x_T): the joint predictive log-density of the labels of all rows of X at once
        (in y units), under the joint law. -joint_logpdf / len(X) is the joint NLL per row; minus the sum of
        predict_logpdf, the gain from the dependence between rows. One pass over all rows (a dense covariance)."""
        ys = self._y(X, y)
        p = self._law(X, joint=True)["parts"][0]
        return float(self._joint_logpdf(p, ys, self._net().config["warp_bins"])) - len(ys) * np.log(self.y_scale_)

    def predict_cov(self, X, noise: bool = True) -> np.ndarray:
        """The predictive covariance between the rows of X (len(X), len(X)), in y units. Off the diagonal, the
        covariance of the function (the noise is independent between rows): moment-matched through the warp, K_f
        scaled at each row by the slope of the warp, plus the spread of the latent draws and views. On the diagonal,
        the exact variances: predict_std^2, or predict_epistemic^2 with noise=False (the function's covariance alone).
        One pass over all rows."""
        o = self._moments(X, joint=True)
        M = self._function_cov(o["parts"][0], self._net().config["warp_bins"])
        d = M.diagonal().clamp_min(1e-300).sqrt()
        se = o["epi2"].sqrt()
        cov = (se / d)[:, None] * M * (se / d)[None, :]
        if noise:
            cov = cov + torch.diag(o["alea2"])
        return cov.numpy() * self.y_scale_ ** 2

    def predict_copula(self, X) -> tuple[np.ndarray, np.ndarray]:
        """The t copula between the labels of the rows of X, one per estimator: its correlation matrices R
        (n_estimators, len(X), len(X)) and its degrees of freedom dof (n_estimators,). R is the correlation of the
        labels in the process's own space, function plus noise at the training jitter, and dof the process's posterior
        degrees of freedom. With one estimator, the ranks of sample_joint's draws follow this copula exactly (the
        paper's t copula): the scores s = T_dof^-1(predict_cdf) are a multivariate t with correlation R. With several,
        each estimator's draws follow its own, and KumoEpiRegressor mixes them with equal weights. Plain models only:
        a latent model mixes processes with different marginals, and its copula has no closed form (use sample_joint).
        One pass over all rows."""
        assert not self.fit_["latent"], "predict_copula: plain models only, a latent model's copula has no closed form"
        cov, noise, nu = self._processes(self._law(X, joint=True)["parts"][0])
        C = cov + torch.diag_embed(noise)
        sd = C.diagonal(dim1=-2, dim2=-1).sqrt()
        return (C / (sd[:, :, None] * sd[:, None, :])).numpy(), nu.numpy()

    def _rows(self, p: dict) -> int:
        return p["mu"].shape[1]

    def _processes(self, p: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Each estimator's process at the rows: function covariance (M, T, T), noise (M, T), degrees of freedom (M,)."""
        return p["cov"], p["noise"], p["nu"]

    def _marginal_logpdf(self, p: dict, ys: torch.Tensor, bins: int) -> torch.Tensor:
        return law.marginal_logpdf(p, ys, bins)

    def _marginal_cdf(self, p: dict, ys: torch.Tensor, bins: int) -> torch.Tensor:
        return law.marginal_cdf(p, ys, bins)

    def _joint_logpdf(self, p: dict, ys: torch.Tensor, bins: int) -> torch.Tensor:
        return law.joint_logpdf(p, ys, bins)

    def _function_cov(self, p: dict, bins: int) -> torch.Tensor:
        return law.function_cov(p, bins)

    def predict_mean_quantiles(self, X, alphas=(0.05, 0.5, 0.95)) -> np.ndarray:
        """Quantiles of the posterior of the conditional mean E[y | x] of each row, shape (len(X), len(alphas)): what
        the model believes about the function, without the noise of a label. Exact (law.mean_quantiles); their spread
        is predict_epistemic."""
        a, bins = np.asarray(alphas, dtype=np.float64), self._net().config["warp_bins"]
        with _threads(self.n_jobs):
            q = torch.cat([self._mean_quantiles(p, a, bins) for p in self._law(X)["parts"]])
        return q.numpy() * self.y_scale_ + self.y_mean_

    def predict_mean_interval(self, X, coverage: float = 0.9) -> tuple[np.ndarray, np.ndarray]:
        """The central credible interval of E[y | x] of that coverage: (lower, upper). Narrower than predict_interval,
        which is for a new label."""
        q = self.predict_mean_quantiles(X, ((1 - coverage) / 2, (1 + coverage) / 2))
        return q[:, 0], q[:, 1]

    def _mean_quantiles(self, p: dict, alphas: np.ndarray, bins: int) -> torch.Tensor:
        return law.mean_quantiles(p, alphas, bins)

    def predict_epistemic(self, X) -> np.ndarray:
        """sigma_e: the standard deviation of E[y | f] over the posterior of the function f (the Student-t process's
        draw, its scale and the latent draw included), the part of the uncertainty that more training rows would
        remove."""
        return self._moments(X)["epi2"].sqrt().numpy() * self.y_scale_

    def predict_aleatoric(self, X) -> np.ndarray:
        """sigma_a = sqrt(predict_std^2 - sigma_e^2): the noise of y around the function, which stays."""
        return self._moments(X)["alea2"].sqrt().numpy() * self.y_scale_

    def sample_joint(self, X, n_samples: int = 100, noise: bool = True, random_state: int | None = None) -> np.ndarray:
        """Joint draws (n_samples, len(X)) of the labels of all rows of X at once, from the joint predictive law: each
        draw is one function of the Student-t process (of one latent draw, one view), so the columns are dependent.
        noise=False: joint draws of the mean function E[y | x] instead, the noise averaged out (the epistemic draws:
        their spread at a row is predict_epistemic)."""
        d = self._law(X, joint=True)["parts"][0]
        g = torch.Generator().manual_seed(self.fit_["seed"] if random_state is None else random_state)
        with _threads(self.n_jobs):
            y = law.sample(d, n_samples, noise, self._net().config["warp_bins"], g)
        return y.numpy() * self.y_scale_ + self.y_mean_


class _MarginalCopula(EpICLRegressor):
    """EpICL's dependence and split on the marginal laws of another model, given by its quantiles (_quantiles): the
    law of each row is that model's (copula.QuantileLaw on its quantiles), the ranks of the rows follow EpICL's law.
    One view of a plain head is its t copula (nu + n degrees of freedom); several views or a latent model mix the
    copulas of the views, each view's draws ranked under that view's own marginal. The epistemic part of each row's
    variance is EpICL's, carried through the copula and scaled to the marginal model's variance."""

    def _quantiles(self, X_raw, X: np.ndarray) -> np.ndarray:
        """The marginal model's quantiles at the rows (len(X), L), sorted, in the standardised y, at the levels
        1 / (L + 1), ..., L / (L + 1). X_raw: the rows as they were given, X: encoded."""
        raise NotImplementedError

    def _single_t(self) -> bool:
        """One view of a plain head: the t copula (the paper's KumoL-Epi (1))."""
        return self.views_.n == 1 and not self.fit_["latent"]

    @staticmethod
    def _average(qs: list[torch.Tensor], trim: float = 0.2) -> torch.Tensor:
        """The estimators' sorted quantiles (T, L) averaged as Kumo-Tabular averages its estimators: at each level, the
        mean without the int(trim * M) lowest and the int(trim * M) highest of the M values."""
        q, cut = torch.stack(qs).sort(0).values, int(trim * len(qs))
        return q[cut:len(qs) - cut].mean(0)

    def _law(self, X, joint: bool = False) -> dict:
        X_raw = X
        blocks, key, X = self._blocks(X, joint)
        if key is None:
            return self._cache
        t0, parts = time.time(), []
        with _threads(self.n_jobs):
            if not self.fit_["shared"]:
                q = self._quantiles(X_raw, X)
                self._log(f"marginals: {len(X)} rows", t0)
            i0 = 0
            for j, b in enumerate(blocks):
                views = self._views(b, joint)
                F = copula.QuantileLaw(self._average([v.pop("q") for v in views]) if self.fit_["shared"]
                                       else torch.as_tensor(q[i0:i0 + len(b)]))
                i0 += len(b)
                parts.append(dict(F=F, views=views))
                self._log(f"block {j + 1}/{len(blocks)}: {len(b)} rows x {self.views_.n} estimators", t0)
        self._cache = {"key": key, "joint": joint, "parts": parts}
        return self._cache

    def _split(self, p: dict) -> dict:
        F, views = p["F"], p["views"]
        if self._single_t():
            d = views[0]
            epi2, alea2 = copula.t_split(F, d["var_f"][0] / (d["var_f"][0] + d["noise"][0]), float(d["nu"][0]))
        else:
            epi2, alea2 = copula.mix_split(views, F, self._net().config["warp_bins"])
        return dict(mean=F.mean(), epi2=epi2, alea2=alea2)

    def _rows(self, p: dict) -> int:
        return len(p["F"].q)

    def predict(self, X) -> np.ndarray:
        """The marginal model's predictive mean."""
        return torch.cat([p["F"].mean() for p in self._law(X)["parts"]]).numpy() * self.y_scale_ + self.y_mean_

    def predict_std(self, X) -> np.ndarray:
        """The marginal model's predictive standard deviation."""
        return torch.cat([p["F"].var() for p in self._law(X)["parts"]]).sqrt().numpy() * self.y_scale_

    def predict_quantiles(self, X, alphas=(0.05, 0.5, 0.95)) -> np.ndarray:
        """The marginal model's predictive quantiles at the levels alphas, shape (len(X), len(alphas))."""
        a = torch.as_tensor(np.asarray(alphas, dtype=np.float64))
        q = torch.cat([p["F"].icdf(a.expand(len(p["F"].q), -1)) for p in self._law(X)["parts"]])
        return q.numpy() * self.y_scale_ + self.y_mean_

    def sample_joint(self, X, n_samples: int = 100, noise: bool = True, random_state: int | None = None) -> np.ndarray:
        """Joint draws (n_samples, len(X)): a joint draw of EpICL's law (one view, one of its draws), each value
        replaced by the marginal model's quantile at the value's rank under EpICL's marginal of its view. Each column
        follows the marginal model's law exactly, the columns keep EpICL's dependence. noise=False: joint draws of the
        mean function E[y | x] on the marginal model's scale, the noise averaged out after the map."""
        p = self._law(X, joint=True)["parts"][0]
        g = torch.Generator().manual_seed(self.fit_["seed"] if random_state is None else random_state)
        with _threads(self.n_jobs):
            y = copula.mix_sample(p["views"], p["F"], n_samples, noise, self._net().config["warp_bins"], g)
        return y.numpy() * self.y_scale_ + self.y_mean_

    def _processes(self, p: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return tuple(torch.cat([v[k] for v in p["views"]]) for k in ("cov", "noise", "nu"))

    def _marginal_logpdf(self, p: dict, ys: torch.Tensor, bins: int) -> torch.Tensor:
        return p["F"].logpdf(ys[:, None])[:, 0]                       # the marginal model's law

    def _marginal_cdf(self, p: dict, ys: torch.Tensor, bins: int) -> torch.Tensor:
        return p["F"].cdf(ys[:, None])[:, 0]

    def _joint_logpdf(self, p: dict, ys: torch.Tensor, bins: int) -> torch.Tensor:
        return copula.joint_logpdf(p["views"], p["F"], ys, bins)

    def _function_cov(self, p: dict, bins: int) -> torch.Tensor:
        return copula.function_cov(p["views"], p["F"], bins)

    def _mean_quantiles(self, p: dict, alphas: np.ndarray, bins: int) -> torch.Tensor:
        return copula.mean_quantiles(p["views"], p["F"], alphas, bins)


class KumoEpiRegressor(_MarginalCopula):
    """KumoL-Epi / KumoS-Epi (latent=True: KumoL-Epi-Lat): Kumo-Tabular's marginals, EpICL's dependence and split.

    The marginal law of each test row is Kumo-Tabular's (its 999 quantiles, from an ensemble of ``n_estimators``
    estimators, the same size as EpICL's trunk), so ``predict``, ``predict_std`` and ``predict_quantiles`` are
    Kumo-Tabular's. The ranks of the rows follow EpICL's law (the copula): one view of a
    plain head is its t copula (nu + n degrees of freedom); several views (``n_estimators``) or a latent model mix the
    copulas of the views, each view's draws ranked under that view's own marginal. The epistemic part of each row's
    variance is EpICL's, carried through the copula and scaled to Kumo-Tabular's variance:
    ``predict_epistemic() ** 2 + predict_aleatoric() ** 2 == predict_std() ** 2``.

    Parameters
    ----------
    shared_trunk : bool, default=True
        Read Kumo-Tabular's marginals off EpICL's pass of the trunk. Each estimator runs the trunk once, on its view
        of the table, and Kumo-Tabular's own last layers and quantile head run on it next to EpICL's. The estimators'
        quantiles are averaged as Kumo-Tabular averages its estimators, and with ``kv_cache`` the marginals too run the
        test rows only. False: Kumo-Tabular runs whole a second time, by its own recipe and ensemble of
        ``n_estimators`` estimators, seeded by ``random_state`` too. This takes about one and a half times as long.
    The other parameters are those of EpICLRegressor; ``n_estimators`` sets both Kumo-Tabular's ensemble and EpICL's
    views (the paper reports 1 and 16).
    """

    def __init__(self, size: str = "large", latent: bool = False, n_estimators: int | None = None, n_draws: int = 32,
                 rff: int | None = None, kv_cache: bool = False, jitter: float | None = None, device: str | None = None,
                 weights: str | None = None, random_state: int = 0, n_jobs: int | None = None, verbose: bool = False,
                 query_batch_size: int = 1024, shared_trunk: bool = True) -> None:
        super().__init__(size, latent, n_estimators, n_draws, rff, kv_cache, jitter, device, weights, random_state,
                         n_jobs, verbose, query_batch_size)
        self.shared_trunk = shared_trunk

    def _quantiles(self, X_raw, X: np.ndarray) -> np.ndarray:
        return self._net().marginals(self.X_, self.y_, X, self.views_.n, self.fit_["seed"])


class EpiCopulaRegressor(_MarginalCopula):
    """EpICL's dependence between rows and its epistemic / aleatoric split, on the predictions of any other model.

    The marginal law of each test row is that model's: ``predict``, ``predict_std``, ``predict_quantiles`` and
    ``predict_interval`` return what it predicts. EpICL adds what a marginal model does not have: the joint law of the
    rows (``sample_joint``, ``predict_cov``, ``joint_logpdf``) and the split (``predict_epistemic``,
    ``predict_aleatoric``), as ``KumoEpiRegressor`` does for Kumo-Tabular.

    Parameters
    ----------
    marginals : the model of the marginals. Either an object with ``predict_quantiles(X, alphas)``, or a function
        ``f(X, alphas)``, returning the predictive quantiles of the rows of X at the levels alphas, shape
        ``(len(X), len(alphas))``. It receives X as you pass it.
    fit_marginals : bool, default=True
        Whether ``fit(X, y)`` also fits the marginal model, when it has a ``fit`` method: what an in-context model
        needs. False: it is used as it is, already fitted.
    n_quantiles : int, default=999
        The number L of quantiles asked, at the levels 1 / (L + 1), ..., L / (L + 1). The marginal law is linear
        between them, with exponential tails. Lower it for a model that only has a few quantiles (at least 9): the
        intervals stay right, the densities get cruder.
    The other parameters are those of EpICLRegressor. ``n_estimators`` sets EpICL's views only.

    EpICL knows the rows given to ``fit`` and nothing else. If the marginal model was trained on many more rows, EpICL
    overstates the epistemic part. The paper evaluates this construction on the marginals of Kumo-Tabular, TabICLv2
    and TabPFN.
    """

    def __init__(self, marginals=None, fit_marginals: bool = True, n_quantiles: int = 999, size: str = "large",
                 latent: bool = False, n_estimators: int | None = None, n_draws: int = 32, rff: int | None = None,
                 kv_cache: bool = False, jitter: float | None = None, device: str | None = None,
                 weights: str | None = None, random_state: int = 0, n_jobs: int | None = None, verbose: bool = False,
                 query_batch_size: int = 1024) -> None:
        super().__init__(size, latent, n_estimators, n_draws, rff, kv_cache, jitter, device, weights, random_state,
                         n_jobs, verbose, query_batch_size)
        self.marginals = marginals
        self.fit_marginals = fit_marginals
        self.n_quantiles = n_quantiles

    def fit(self, X, y) -> "EpiCopulaRegressor":
        assert self.marginals is not None, "marginals: a model with predict_quantiles(X, alphas), or a function f(X, alphas)"
        assert int(self.n_quantiles) >= 9, f"n_quantiles must be at least 9, got {self.n_quantiles}"
        super().fit(X, y)
        if self.fit_marginals and hasattr(self.marginals, "fit"):
            self.marginals.fit(X, y)
        return self

    def _quantiles(self, X_raw, X: np.ndarray) -> np.ndarray:
        L = int(self.n_quantiles)
        f = getattr(self.marginals, "predict_quantiles", self.marginals)
        q = np.asarray(f(X_raw, np.arange(1, L + 1) / (L + 1)), dtype=np.float64)
        assert q.shape == (len(X), L), f"the marginal model returned quantiles of shape {q.shape}, expected {(len(X), L)}"
        assert np.isfinite(q).all(), "the marginal model returned quantiles that are not finite"
        return np.sort((q - self.y_mean_) / self.y_scale_, axis=1)
