"""The algebra of the EpICL head: the kvv kernel, the per-point spline warp, the exact Student-t process posterior given
the context. Written out for the one configuration the released models use (kvv kernel, amplitude dimension 1,
point-wise spline warp, conditioned Student-t process); it follows the research code (tabicl_deepgp.gp_condition /
tp_condition / condition_blocks, warp.py, warp_hyper_infer.draws) step by step, float32 round trips included, so its
numbers match."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor

GP_DTYPE = torch.float64
MIN_SIGMA = 1e-3
SPLINE_RANGE, MIN_BIN, MIN_DERIV = 4.0, 1e-3, 1e-3
_D_SHIFT = math.log(math.exp(1 - MIN_DERIV) - 1)            # softplus(raw 0 + this) + MIN_DERIV = 1


def widths(rank: int, n_bins: int) -> tuple[int, int]:
    """Head channels per row: (mean, noise, amplitude and the rank kernel features), then the spline warp's."""
    return 3 + rank, 3 * n_bins - 1


def chol(a: Tensor, jit: float = 0.0) -> Tensor:
    """Cholesky of a + jit x its mean diagonal (at least 1) x I, the jitter the head was trained with; retried once with
    1e-6 on failure."""
    eye = torch.eye(a.shape[-1], dtype=a.dtype, device=a.device)
    scale = lambda m: m.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1.0)[..., None, None]
    if jit:
        a = a + jit * scale(a) * eye
    out, info = torch.linalg.cholesky_ex(a)
    if int(info.any()):
        out, info = torch.linalg.cholesky_ex(a + 1e-6 * scale(a) * eye)
        assert not int(info.any()), "covariance is not positive definite even with jitter"
    return out


def chol_psd(a: Tensor) -> Tensor:
    """Cholesky of a possibly singular covariance (a latent draw's function covariance), with escalating relative
    jitter, to draw from it."""
    eye = torch.eye(a.shape[-1], dtype=a.dtype, device=a.device)
    scale = a.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-12)[..., None, None]
    for j in (1e-10, 1e-8, 1e-6, 1e-4):
        out, info = torch.linalg.cholesky_ex(a + j * scale * eye)
        if not int(info.any()):
            return out
    raise AssertionError("function covariance not positive definite even with jitter")


def kvv(out: Tensor, rank: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """(prior mean, noise sd, kernel features phi / sqrt(rank), signed amplitude v) from the head channels."""
    return out[..., 0], MIN_SIGMA + F.softplus(out[..., 1]), out[..., 3:3 + rank] / math.sqrt(rank), out[..., 2]


def kernel(phi: Tensor, v: Tensor, phi2: Tensor | None = None, v2: Tensor | None = None) -> Tensor:
    """k(x, x') = v v' exp(-|phi - phi'|^2 / 2), between the rows of phi and those of phi2 (default: phi itself)."""
    phi2, v2, sq = (phi, v, None) if phi2 is None else (phi2, v2, phi2.pow(2).sum(-1))
    s = phi.pow(2).sum(-1)
    sq = s if sq is None else sq
    d2 = (phi @ phi2.transpose(-1, -2)).mul_(-2).add_(s.unsqueeze(-1) + sq.unsqueeze(-2))
    return d2.clamp_(min=0).mul_(-0.5).exp_().mul_(v.unsqueeze(-1) * v2.unsqueeze(-2))


def _knots(p: Tensor, n_bins: int) -> tuple[Tensor, Tensor, Tensor]:
    """The spline's knots in y and in z (..., n_bins + 1) and its knot slopes, from its raw parameters (..., 3 n_bins - 1);
    raw zeros give the identity."""
    span = 2 * SPLINE_RANGE
    w = (MIN_BIN + (1 - MIN_BIN * n_bins) * F.softmax(p[..., :n_bins], -1)) * span
    h = (MIN_BIN + (1 - MIN_BIN * n_bins) * F.softmax(p[..., n_bins:2 * n_bins], -1)) * span
    d = MIN_DERIV + F.softplus(p[..., 2 * n_bins:] + _D_SHIFT)
    one = torch.ones_like(d[..., :1])
    d = torch.cat([one, d, one], -1)                                         # linear tails: slope 1 at both ends
    xk = torch.cumsum(torch.cat([torch.zeros_like(w[..., :1]), w], -1), -1) - SPLINE_RANGE
    yk = torch.cumsum(torch.cat([torch.zeros_like(h[..., :1]), h], -1), -1) - SPLINE_RANGE
    return xk, yk, d


def _rq(t: Tensor, p: Tensor, n_bins: int, inverse: bool) -> tuple[Tensor, Tensor]:
    """The monotone rational-quadratic spline (Durkan et al. 2019) on [-4, 4], identity outside, forward (y -> z) or
    inverse, and log |d out / d t|. t (..., M): M values per parameter row p (..., 3 n_bins - 1)."""
    xk, yk, d = _knots(p, n_bins)
    src = yk if inverse else xk
    inside = (t > src[..., :1]) & (t < src[..., -1:])
    i = (torch.searchsorted(src.contiguous(), t.contiguous()) - 1).clamp(0, n_bins - 1)
    at = lambda a: a.gather(-1, i)
    x0, x1, y0, y1, d0, d1 = at(xk[..., :-1]), at(xk[..., 1:]), at(yk[..., :-1]), at(yk[..., 1:]), at(d[..., :-1]), at(d[..., 1:])
    s = (y1 - y0) / (x1 - x0)
    if not inverse:
        xi = ((t - x0) / (x1 - x0)).clamp(0, 1)
        den = s + (d1 + d0 - 2 * s) * xi * (1 - xi)
        out = y0 + (y1 - y0) * (s * xi ** 2 + d0 * xi * (1 - xi)) / den
        logdet = torch.log(s ** 2 * (d1 * xi ** 2 + 2 * s * xi * (1 - xi) + d0 * (1 - xi) ** 2)) - 2 * torch.log(den)
    else:
        dy = t - y0
        a = (y1 - y0) * (s - d0) + dy * (d1 + d0 - 2 * s)
        b = (y1 - y0) * d0 - dy * (d1 + d0 - 2 * s)
        c = -s * dy
        xi = (2 * c / (-b - torch.sqrt((b ** 2 - 4 * a * c).clamp_min(0)))).clamp(0, 1)
        out = x0 + xi * (x1 - x0)
        logdet = torch.zeros_like(out)                                       # not needed
    return torch.where(inside, out, t), torch.where(inside, logdet, torch.zeros_like(logdet))


def warp(y: Tensor, p: Tensor, n_bins: int) -> tuple[Tensor, Tensor]:
    """z = w(y) and log w'(y): y (..., M) through the warps of the rows of p (..., W)."""
    return _rq(y, p, n_bins, inverse=False)


def unwarp(z: Tensor, p: Tensor, n_bins: int) -> Tensor:
    """y = w^-1(z): z (..., M) through the inverse warps of the rows of p (..., W)."""
    return _rq(z, p, n_bins, inverse=True)[0]


def reflect(p: Tensor, n_bins: int) -> Tensor:
    """The warp parameters of y -> -w(-y) (spline on [-4, 4], identity outside): bins and slopes reversed. A view with
    a flipped target (s = -1) predicts -y: its law of y is its Student-t reflected, mean -mu, through this warp."""
    return torch.cat([p[..., :n_bins].flip(-1), p[..., n_bins:2 * n_bins].flip(-1), p[..., 2 * n_bins:].flip(-1)], -1)


_RFF: dict = {}


def rff(phi: Tensor, v: Tensor, dim: int) -> Tensor:
    """kvv through dim random Fourier features (tabicl_deepgp kvv_rff): exp(-|u - u'|^2 / 2) ~ zeta(u) . zeta(u'),
    zeta(u) = sqrt(2 / dim) cos(W u + b), W ~ N(0, I) (dim, r) and b ~ U(0, 2 pi) drawn once with seed 0; returns the
    features a = v zeta(phi) (..., dim), so that k(x, x') ~ a(x) . a(x')."""
    key = (phi.shape[-1], dim, str(phi.device), phi.dtype)
    if key not in _RFF:
        g = torch.Generator().manual_seed(0)
        w = torch.randn(dim, phi.shape[-1], generator=g, dtype=torch.float64)
        _RFF[key] = w.to(phi), (2 * math.pi * torch.rand(dim, generator=g, dtype=torch.float64)).to(phi)
    w, b = _RFF[key]
    return v.unsqueeze(-1) * (math.sqrt(2.0 / dim) * torch.cos(phi @ w.T + b))


def posterior(out: Tensor, y: Tensor, nu: Tensor, rank: int, n_bins: int, jit: float, rff_dim: int | None = None,
              joint: bool = True) -> dict:
    """A plain head's Student-t process posterior in its warped space z at the T targets (TabICL_DeepGP._post):
    mean mu (T,), function features phi (T, R) with K_f = phi phi^T, noise variance s2 (T,), the targets' warp
    parameters wp (T, W), float64. out (1, T + n, channels): the head at the targets, then at the n context inputs
    (float32); y (1, n): the context labels; nu: the prior's degrees of freedom. rff_dim: the kernel through that many
    random Fourier features (gp_condition's low-rank path, R = rff_dim, O(n D^2)); None: exact (R = T, O(n^3)).
    joint=False (exact kernel only): the targets' variances without the covariance between them, phi (T, 1) their
    standard deviations, O(T n^2) instead of O(T^2 n + T^3)."""
    hw, ww = widths(rank, n_bins)
    n = y.shape[1]
    o_t, o_c = out[:, :-n, :hw].to(GP_DTYPE), out[:, -n:, :hw].to(GP_DTYPE)
    z = warp(y[0, :, None], out[0, -n:, hw:hw + ww], n_bins)[0][None, :, 0].to(GP_DTYPE)   # each label by its own map
    m_t, _, phi_t, v_t = kvv(o_t, rank)
    m_c, s_c, phi_c, v_c = kvv(o_c, rank)
    resid = (z - m_c).unsqueeze(-1)
    t = o_t.shape[1]

    if rff_dim:
        # K = A A^T with A = v zeta(phi) (n or T, D): the inversion lemma, M = I + A_c^T S_c^-1 A_c = L L^T, and the
        # posterior covariance A_t M^-1 A_t^T = Psi Psi^T, Psi = A_t L^-T
        a_t, a_c = rff(phi_t, v_t, rff_dim), rff(phi_c, v_c, rff_dim)
        d_inv = 1.0 / s_c.pow(2)
        a_d = a_c * d_inv.unsqueeze(-1)
        lm = chol(torch.eye(rff_dim, dtype=GP_DTYPE, device=out.device) + a_c.transpose(1, 2) @ a_d, jit)
        rhs = a_d.transpose(1, 2) @ resid
        k_inv_r = d_inv.unsqueeze(-1) * resid - a_d @ torch.cholesky_solve(rhs, lm)
        mu = m_t + (a_t @ (a_c.transpose(1, 2) @ k_inv_r)).squeeze(-1)
        feat = torch.linalg.solve_triangular(lm, a_t.transpose(1, 2), upper=False).transpose(1, 2)
        r_out = rff_dim
        # tp_condition's beta by the inversion lemma (its own factorisation of the same M)
        lm2 = chol(torch.eye(rff_dim, dtype=GP_DTYPE, device=out.device) + a_c.transpose(1, 2) @ a_d, jit)
        beta = (resid.pow(2).squeeze(-1) * d_inv).sum(1) - (rhs * torch.cholesky_solve(rhs, lm2)).sum((1, 2))
    else:
        # the exact GP posterior (gp_condition): mean and covariance of f at the targets
        k_cc = kernel(phi_c, v_c)
        k_tc = kernel(phi_t, v_t, phi_c, v_c)
        lc = chol(k_cc + torch.diag_embed(s_c.pow(2)), jit)
        mu = m_t + (k_tc @ torch.cholesky_solve(resid, lc)).squeeze(-1)
        if joint:
            cov = kernel(phi_t, v_t) - k_tc @ torch.cholesky_solve(k_tc.transpose(1, 2), lc)
            cov = 0.5 * (cov + cov.transpose(1, 2))
            scale = cov.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1.0).view(-1, 1, 1)
            feat = chol(cov + 1e-8 * scale * torch.eye(t, dtype=cov.dtype, device=cov.device), jit)
            r_out = t
        else:
            # the diagonal of the same covariance, with the two jitters the factorisation above adds to it
            w = torch.linalg.solve_triangular(lc, k_tc.transpose(1, 2), upper=False)
            var = v_t.pow(2) - w.pow(2).sum(1)
            var = var + 1e-8 * var.mean(-1, keepdim=True).clamp_min(1.0)
            var = var + jit * var.mean(-1, keepdim=True).clamp_min(1.0)
            feat = var.sqrt().unsqueeze(-1)
            r_out = 1
        # tp_condition's beta, the chi^2 of the context residuals under the prior
        beta = (resid * torch.cholesky_solve(resid, chol(kernel(phi_c, v_c) + torch.diag_embed(s_c.pow(2)), jit))).sum((1, 2))
    post = torch.cat([mu.unsqueeze(-1), o_t[..., 1:2], feat * math.sqrt(r_out)], -1).float()

    # the Student-t process (tp_condition): every variance times f = (nu + beta - 2) / (nu + n - 2)
    nu = torch.as_tensor(nu, dtype=GP_DTYPE, device=out.device)
    f = ((nu + beta - 2) / (nu + n - 2)).clamp_min(1e-3)
    o = post.to(GP_DTYPE)
    sigma = ((MIN_SIGMA + F.softplus(o[..., 1])) * f.sqrt().unsqueeze(-1)).clamp_min(MIN_SIGMA + 1e-6)
    raw = sigma - MIN_SIGMA
    o = torch.cat([o[..., :1], (raw + torch.log(-torch.expm1(-raw))).unsqueeze(-1), o[..., 2:] * f.sqrt().view(-1, 1, 1)], -1)

    # read back as the research code does: float32 channels, noise through its softplus, features at rank R
    o = o.float().double()
    return dict(mu=o[0, :, 0], phi=o[0, :, 2:] / math.sqrt(r_out), s2=(MIN_SIGMA + F.softplus(o[0, :, 1])).pow(2),
                wp=out[0, :t, hw:hw + ww].double())


def draws(out: Tensor, y: Tensor, nu: Tensor, rank: int, n_bins: int, jit: float, rff_dim: int | None = None,
          joint: bool = True) -> dict:
    """A latent head's K draws (warp_hyper_infer.draws): each the Student-t process posterior of its own head pass in
    its own warped space, weighted by its evidence p(y_C | z_k). out (K, T + n, channels) float64; y (1, n) the context
    labels; nu (K,) the prior's degrees of freedom. Returns mu (K, T), cov_f (K, T, T), noise (K, T) variances, the log
    evidence ev (K,) (the weights are its softmax over all draws), the targets' warps wp (K, T, W) and the posterior
    degrees of freedom nu + n (K,). rff_dim: each draw's kernel
    through that many random Fourier features, by the inversion lemma (ml_frozen.tp_draws_rff); None: exact.
    joint=False: var_f (K, T), the diagonal of cov_f, in its place, without the (K, T, T) covariance."""
    hw, ww = widths(rank, n_bins)
    n = y.shape[1]
    t = out.shape[1] - n
    z_c, jac_c = warp(y.double().expand(len(out), -1)[..., None], out[:, t:, hw:hw + ww], n_bins)
    z_c, jac_c = z_c[..., 0], jac_c[..., 0]
    m, sig, phi, v = kvv(out[..., :hw], rank)
    rc = (z_c - m[:, t:]).unsqueeze(-1)

    if rff_dim:
        a = rff(phi, v, rff_dim)
        ac, at, sc = a[:, t:], a[:, :t], sig[:, t:].pow(2)
        la = chol(torch.eye(rff_dim, dtype=out.dtype, device=out.device) + ac.transpose(1, 2) @ (ac / sc[..., None]), jit)
        u = ac.transpose(1, 2) @ (rc[..., 0] / sc)[..., None]                       # A_c^T S_c^-1 r_c (K, D, 1)
        au = torch.cholesky_solve(u, la)
        mu = m[:, :t] + (at @ au)[..., 0]
        beta = (rc[..., 0] * rc[..., 0] / sc).sum(1) - (u * au).sum((1, 2))
        half_logdet = la.diagonal(dim1=-2, dim2=-1).log().sum(-1) + 0.5 * sc.log().sum(-1)      # of K_cc + S_c
        w = torch.linalg.solve_triangular(la, at.transpose(1, 2), upper=False)
        if joint:
            cov = w.transpose(1, 2) @ w                                             # A_t M^-1 A_t^T
        else:
            var = w.pow(2).sum(1)
    else:
        # condition_blocks: the context block's Cholesky, alpha = (K_cc + D_c)^-1 r, K_tc, the posterior covariance
        k_cc = kernel(phi[:, t:], v[:, t:])
        k_cc.diagonal(dim1=-2, dim2=-1).add_(sig[:, t:].pow(2))
        lc = chol(k_cc, jit)
        del k_cc
        alpha = torch.cholesky_solve(rc, lc)
        k_tc = kernel(phi[:, :t], v[:, :t], phi[:, t:], v[:, t:])
        if joint:
            cov = kernel(phi[:, :t], v[:, :t]) - k_tc @ torch.cholesky_solve(k_tc.transpose(1, 2), lc)
        else:
            w = torch.linalg.solve_triangular(lc, k_tc.transpose(1, 2), upper=False)
            var = v[:, :t].pow(2) - w.pow(2).sum(1)
        mu = m[:, :t] + (k_tc @ alpha).squeeze(-1)
        beta = (rc * alpha).sum((1, 2))
        half_logdet = lc.diagonal(dim1=-2, dim2=-1).log().sum(-1)

    ev = (jac_c.sum(-1) + torch.lgamma((nu + n) / 2) - torch.lgamma(nu / 2) - 0.5 * n * torch.log((nu - 2) * math.pi)
          - half_logdet - 0.5 * (nu + n) * torch.log1p(beta / (nu - 2)))
    f = ((nu + beta - 2) / (nu + n - 2)).clamp_min(1e-3)
    p = dict(mu=mu, noise=f[:, None] * sig[:, :t].pow(2), ev=ev, wp=out[:, :t, hw:hw + ww], nu=nu + n)
    if joint:
        p["cov_f"] = f[:, None, None] * (0.5 * (cov + cov.transpose(1, 2)))
    else:
        p["var_f"] = f[:, None] * var
    return p
