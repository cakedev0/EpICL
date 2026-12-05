"""API checks of the four models on the real weights (about 1 minute on a laptop CPU). They need a local weight folder:

    EPICL_WEIGHTS=/path/to/release_folder pytest tests/
"""
import os

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import make_friedman1

from epicl import EpICLRegressor

WEIGHTS = os.environ.get("EPICL_WEIGHTS")
pytestmark = pytest.mark.skipif(not WEIGHTS, reason="set EPICL_WEIGHTS to a local weight folder")


@pytest.fixture(scope="module")
def data():
    X, y = make_friedman1(330, n_features=5, noise=1.0, random_state=1)
    return X[:200], 3 * y[:200] + 10, X[200:300], X[300:]


@pytest.fixture(scope="module", params=[("small", False), ("small", True), ("large", False), ("large", True)],
                ids=["small", "lat-small", "large", "lat-large"])
def model(request, data):
    xc, yc, _, _ = data
    size, latent = request.param
    return EpICLRegressor(size=size, latent=latent, n_estimators=1, weights=WEIGHTS, device="cpu").fit(xc, yc)


def test_marginals(model, data):
    _, yc, xq, _ = data
    mean, sd = model.predict(xq), model.predict_std(xq)
    e, a = model.predict_epistemic(xq), model.predict_aleatoric(xq)
    assert mean.shape == sd.shape == e.shape == a.shape == (len(xq),)
    assert np.allclose(e ** 2 + a ** 2, sd ** 2) and (e > 0).all() and (a > 0).all()
    q = model.predict_quantiles(xq, [0.05, 0.5, 0.95])
    lo, hi = model.predict_interval(xq, 0.9)
    assert np.allclose(q[:, 0], lo) and np.allclose(q[:, 2], hi) and (lo < q[:, 1]).all() and (q[:, 1] < hi).all()
    assert abs(mean.mean() - yc.mean()) < yc.std()


def test_batching_does_not_change_marginals(model, data):
    xq = data[2]
    small = clone(model).set_params(query_batch_size=16).fit(model.X_, model.y_ * model.y_scale_ + model.y_mean_)
    # the training jitter scales with the mean variance of the query block: the law moves at about the jitter's level
    assert np.allclose(small.predict_epistemic(xq), model.predict_epistemic(xq), rtol=1e-3)
    assert np.allclose(small.predict(xq), model.predict(xq), rtol=1e-4)


def test_sample_joint(model, data):
    xq = data[2][:20]
    d = model.sample_joint(xq, n_samples=4000, random_state=0)
    assert d.shape == (4000, 20)
    assert np.allclose(d.mean(0), model.predict(xq), atol=4 * model.predict_std(xq).max() / np.sqrt(4000))
    assert np.allclose(d.std(0), model.predict_std(xq), rtol=0.1)
    f = model.sample_joint(xq, n_samples=4000, noise=False, random_state=0)      # draws of the mean function E[y | x]
    assert (f.std(0) < d.std(0)).all()                   # it varies less than the labels,
    assert np.allclose(f.std(0), model.predict_epistemic(xq), rtol=0.12)        # by sigma_e, around the mean
    assert np.allclose(f.mean(0), model.predict(xq), atol=4 * model.predict_epistemic(xq).max() / np.sqrt(4000))
    lo, hi = model.predict_mean_interval(xq, 0.8)                             # the exact credible interval of E[y | x]
    plo, phi = model.predict_interval(xq, 0.8)
    assert (plo < lo).all() and (lo < hi).all() and (hi < phi).all()
    assert np.allclose(np.quantile(f, [0.1, 0.9], axis=0), [lo, hi], atol=0.15 * model.predict_epistemic(xq).max())


def test_call_order_does_not_change_predictions(model, data):
    xq = data[2]
    m = clone(model).fit(model.X_, model.y_ * model.y_scale_ + model.y_mean_)
    q = m.predict_quantiles(xq, [0.1, 0.9])                  # first, without the mean and the split of the variance
    yq = data[1][:len(xq)]
    lp = m.predict_logpdf(xq, yq)
    assert np.array_equal(m.predict(xq), model.predict(xq))
    assert np.array_equal(m.predict_epistemic(xq), model.predict_epistemic(xq))
    assert np.array_equal(q, model.predict_quantiles(xq, [0.1, 0.9]))
    assert np.array_equal(lp, model.predict_logpdf(xq, yq))


def test_parameters_take_effect_at_fit(data):
    xc, yc, xq, _ = data
    m = EpICLRegressor(size="small", latent=True, n_estimators=1, n_draws=4, weights=WEIGHTS, device="cpu").fit(xc, yc)
    before = m.predict(xq)
    m.set_params(n_draws=2, random_state=3, size="large", latent=False)
    m.predict(xq[:5])                                    # another input: the last call's cache is gone
    assert np.allclose(m.predict(xq), before)            # still the fitted model: set_params waits for the next fit


@pytest.mark.parametrize("size", ["small", "large"])
def test_n_draws(size, data):
    xc, yc, xq, _ = data
    m = EpICLRegressor(size=size, latent=True, n_estimators=1, n_draws=4, weights=WEIGHTS, device="cpu").fit(xc, yc)
    assert len(m._law(xq)["parts"][0]["w"]) == 4
    e, a, sd = m.predict_epistemic(xq), m.predict_aleatoric(xq), m.predict_std(xq)
    assert np.allclose(e ** 2 + a ** 2, sd ** 2) and (e > 0).all()


@pytest.mark.parametrize("latent", [False, True])
def test_rff(latent, data):
    xc, yc, xq, _ = data
    exact = EpICLRegressor(size="small", latent=latent, n_estimators=1, weights=WEIGHTS, device="cpu").fit(xc, yc)
    m = clone(exact).set_params(rff=2048).fit(xc, yc)
    e, a, sd = m.predict_epistemic(xq), m.predict_aleatoric(xq), m.predict_std(xq)
    assert np.allclose(e ** 2 + a ** 2, sd ** 2) and (e > 0).all()
    # 2048 features for 200 training rows: close to the exact kernel on average (a kernel error of order 1 / sqrt(D))
    sd0 = exact.predict_std(xq)
    assert np.mean(np.abs(m.predict(xq) - exact.predict(xq)) / sd0) < 0.1 and abs(sd.mean() / sd0.mean() - 1) < 0.05
    assert m.sample_joint(xq[:10], 100).shape == (100, 10)


@pytest.mark.parametrize("latent", [False, True])
def test_n_estimators(latent, data):
    xc, yc, xq, _ = data
    m = EpICLRegressor(size="small", latent=latent, n_estimators=4, n_draws=4, weights=WEIGHTS, device="cpu").fit(xc, yc)
    d = m._law(xq)["parts"][0]
    assert len(d["w"]) == 4 * (4 if latent else 1) and np.isclose(float(d["w"].sum()), 1.0)
    e, a, sd = m.predict_epistemic(xq), m.predict_aleatoric(xq), m.predict_std(xq)
    assert np.allclose(e ** 2 + a ** 2, sd ** 2) and (e > 0).all()
    assert abs(m.predict(xq).mean() - yc.mean()) < yc.std()
    assert m.sample_joint(xq[:10], 100).shape == (100, 10)


def test_default_ensemble(data):
    xc, yc, xq, _ = data
    assert EpICLRegressor(weights=WEIGHTS, device="cpu").fit(xc, yc).views_.n == 16   # the defaults: large, 16 estimators
    m = EpICLRegressor(size="small", weights=WEIGHTS, device="cpu").fit(xc, yc)       # small: 8 estimators
    assert m.views_.n == 8 and len(m._law(xq)["parts"][0]["w"]) == 8
    e, a, sd = m.predict_epistemic(xq), m.predict_aleatoric(xq), m.predict_std(xq)
    assert np.allclose(e ** 2 + a ** 2, sd ** 2) and (e > 0).all()


@pytest.mark.parametrize("size", ["small", "large"])
def test_kv_cache(size, data):
    xc, yc, xq, _ = data
    m = EpICLRegressor(size=size, n_estimators=2, weights=WEIGHTS, device="cpu", query_batch_size=40).fit(xc, yc)
    c = clone(m).set_params(kv_cache=True).fit(xc, yc)
    assert len(c.contexts_) == 2
    # large: the same computation (bit for bit); small: float32 rounding of the trunk
    for f in ("predict", "predict_std", "predict_epistemic"):
        assert np.allclose(getattr(c, f)(xq), getattr(m, f)(xq), rtol=1e-4, atol=0)


def test_random_state(data):
    xc, yc, xq, _ = data
    a = EpICLRegressor(size="small", latent=True, n_estimators=2, n_draws=4, weights=WEIGHTS, device="cpu").fit(xc, yc)
    b = clone(a).fit(xc, yc)
    c = clone(a).set_params(random_state=1).fit(xc, yc)
    assert np.array_equal(a.predict(xq), b.predict(xq))
    assert not np.allclose(a.predict(xq), c.predict(xq), rtol=1e-6, atol=0)    # other views, other latent draws


@pytest.mark.parametrize("latent,M", [(False, 1), (False, 2), (True, 2)])
def test_copula(latent, M, data):
    from epicl import KumoEpiRegressor
    xc, yc, xq, _ = data
    m = KumoEpiRegressor(size="small", latent=latent, n_estimators=M, n_draws=4, weights=WEIGHTS, device="cpu").fit(xc, yc)
    mean, sd = m.predict(xq), m.predict_std(xq)
    e, a = m.predict_epistemic(xq), m.predict_aleatoric(xq)
    assert np.allclose(e ** 2 + a ** 2, sd ** 2) and (e > 0).all() and (a > 0).all()
    q = m.predict_quantiles(xq, [0.05, 0.5, 0.95])
    assert (q[:, 0] < q[:, 1]).all() and (q[:, 1] < q[:, 2]).all()
    d = m.sample_joint(xq[:20], n_samples=4000, random_state=0)            # each column follows Kumo's marginal
    assert np.allclose(d.mean(0), mean[:20], atol=4 * sd.max() / np.sqrt(4000))
    assert np.allclose(d.std(0), sd[:20], rtol=0.1)
    f = m.sample_joint(xq[:20], n_samples=4000, noise=False, random_state=0)   # the mean function on Kumo's scale
    assert np.allclose(f.std(0), e[:20], rtol=0.15) and np.allclose(f.mean(0), mean[:20], atol=4 * e.max() / np.sqrt(4000))
    lo, hi = m.predict_mean_interval(xq[:20], 0.8)
    assert np.allclose(np.quantile(f, [0.1, 0.9], axis=0), [lo, hi], atol=0.15 * e.max())


def test_dataframe_categorical(data):
    import warnings
    import pandas as pd
    xc, yc, xq, _ = data
    cats = np.array(["low", "mid", "high"])
    df = lambda x: pd.DataFrame({"a": x[:, 0], "b": x[:, 1], "c": x[:, 2], "kind": cats[(x[:, 3] * 3).astype(int) % 3],
                                 "flag": x[:, 4] > 0.5})
    m = EpICLRegressor(size="small", n_estimators=2, weights=WEIGHTS, device="cpu").fit(df(xc), yc)
    assert list(m.feature_names_in_) == ["a", "b", "c", "kind", "flag"]
    # the same as the ordinal codes by hand (categories sorted: high, low, mid; flags False, True)
    code = {"high": 0.0, "low": 1.0, "mid": 2.0}
    num = lambda x: np.c_[x[:, :3], [code[v] for v in df(x)["kind"]], (x[:, 4] > 0.5).astype(float)]
    ref = EpICLRegressor(size="small", n_estimators=2, weights=WEIGHTS, device="cpu").fit(num(xc), yc)
    assert np.allclose(m.predict(df(xq)), ref.predict(num(xq)))
    new = df(xq[:5])
    new.loc[0, "kind"] = "unseen"
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        assert np.isfinite(m.predict(new)).all()
    assert any("unseen" in str(x.message) for x in w)
    with pytest.raises(AssertionError):
        m.predict(df(xq).rename(columns={"a": "z"}))


@pytest.mark.parametrize("cls,latent,M", [("EpICLRegressor", False, 1), ("EpICLRegressor", True, 2),
                                          ("KumoEpiRegressor", False, 1), ("KumoEpiRegressor", True, 2)])
def test_densities_and_cov(cls, latent, M, data):
    import epicl
    xc, yc, xq, _ = data
    m = getattr(epicl, cls)(size="small", latent=latent, n_estimators=M, n_draws=4, weights=WEIGHTS, device="cpu").fit(xc, yc)
    x1, mu, sd = xq[:1], m.predict(xq[:1])[0], m.predict_std(xq[:1])[0]
    grid = np.linspace(mu - 12 * sd, mu + 12 * sd, 4001)
    lp = m.predict_logpdf(np.repeat(x1, len(grid), 0), grid)
    F = m.predict_cdf(np.repeat(x1, len(grid), 0), grid)
    assert (np.diff(F) >= -1e-12).all() and F[0] < 1e-3 and F[-1] > 1 - 1e-3 and np.isfinite(lp).all()
    if cls == "EpICLRegressor":   # Kumo-Tabular's density has spikes narrower than the grid: checked against the research
        assert abs(np.trapezoid(np.exp(lp), grid) - 1) < 1e-2                  # a density in y
        i = len(grid) // 2 + np.arange(-200, 201, 100)
        dF = (F[i + 1] - F[i - 1]) / (grid[i + 1] - grid[i - 1])
        assert np.allclose(dF, np.exp(lp[i]), rtol=0.05, atol=1e-4 / sd)
    yq = mu + sd * np.linspace(-1, 1, 20)
    assert np.isclose(m.joint_logpdf(xq[:1], yq[:1]), m.predict_logpdf(xq[:1], yq[:1])[0], atol=1e-6)   # one row
    assert np.isfinite(m.joint_logpdf(xq[:20], yq))
    C = m.predict_cov(xq[:20])
    assert np.allclose(np.diag(C), m.predict_std(xq[:20]) ** 2) and np.allclose(C, C.T)
    assert np.allclose(np.diag(m.predict_cov(xq[:20], noise=False)), m.predict_epistemic(xq[:20]) ** 2)
    assert np.linalg.eigvalsh(C).min() > -1e-8 * np.trace(C)
    s = m.sample_joint(xq[:20], n_samples=8000, random_state=0)
    r_mc, r = np.corrcoef(s.T), C / np.sqrt(np.outer(np.diag(C), np.diag(C)))
    assert np.abs(r_mc - r)[np.triu_indices(20, 1)].mean() < 0.08              # moment matching vs the joint draws


@pytest.mark.parametrize("cls", ["EpICLRegressor", "KumoEpiRegressor"])
def test_predict_copula(cls, data):
    import epicl
    from scipy.stats import kendalltau, multivariate_t, t as student
    xc, yc, xq, _ = data
    xq = xq[:30]
    m = getattr(epicl, cls)(size="small", n_estimators=1, weights=WEIGHTS, device="cpu").fit(xc, yc)
    R, dof = m.predict_copula(xq)
    assert R.shape == (1, 30, 30) and dof.shape == (1,) and dof[0] > len(xc)
    assert np.allclose(R[0].diagonal(), 1) and np.allclose(R[0], R[0].T) and np.linalg.eigvalsh(R[0]).min() > 0
    # the joint density is the marginals times this t copula's density at the scores of the labels
    yq = m.predict(xq) + m.predict_std(xq) * np.linspace(-1, 1, 30)
    s = student.ppf(m.predict_cdf(xq, yq), dof[0])
    logc = multivariate_t(np.zeros(30), R[0], df=dof[0]).logpdf(s) - student.logpdf(s, dof[0]).sum()
    assert np.isclose(m.joint_logpdf(xq, yq), m.predict_logpdf(xq, yq).sum() + logc, rtol=0, atol=1e-4)
    # and the ranks of the joint draws follow it: Kendall's tau of a t copula is 2 / pi arcsin R
    d = m.sample_joint(xq, n_samples=4000, random_state=0)
    off = np.abs(R[0] - np.eye(30))
    i, j = np.unravel_index(off.argmax(), off.shape)
    assert abs(kendalltau(d[:, i], d[:, j])[0] - 2 / np.pi * np.arcsin(R[0][i, j])) < 0.05
    R3, dof3 = clone(m).set_params(n_estimators=3).fit(xc, yc).predict_copula(xq)      # one copula per estimator
    assert R3.shape == (3, 30, 30) and dof3.shape == (3,) and np.allclose(R3.diagonal(axis1=1, axis2=2), 1)
    with pytest.raises(AssertionError):
        clone(m).set_params(latent=True, n_draws=4).fit(xc, yc).predict_copula(xq)



@pytest.mark.parametrize("cls,latent,M", [("EpICLRegressor", False, 1), ("EpICLRegressor", False, 3),
                                          ("EpICLRegressor", True, 1), ("KumoEpiRegressor", False, 1),
                                          ("KumoEpiRegressor", False, 3)])
def test_missing_values(cls, latent, M, data):
    """Missing cells of X, at fit and at predict: finite laws, the same with kv_cache, close to the complete table's
    when few cells are missing; a row without any observed cell gets a wide law around the labels' mean."""
    import epicl
    xc, yc, xq, _ = data
    rng = np.random.default_rng(0)
    xc_m, xq_m = xc.copy(), xq.copy()
    xc_m[rng.random(xc.shape) < 0.1] = np.nan
    xq_m[rng.random(xq.shape) < 0.1] = np.nan
    xq_m[0] = np.nan
    new = lambda **kw: getattr(epicl, cls)(size="small", latent=latent, n_estimators=M, weights=WEIGHTS, device="cpu", **kw)
    full, m = new().fit(xc, yc), new().fit(xc_m, yc)
    mean, sd, e = m.predict(xq_m), m.predict_std(xq_m), m.predict_epistemic(xq_m)
    assert all(np.isfinite(v).all() for v in (mean, sd, e)) and (sd > 0).all() and (e > 0).all()
    assert np.isfinite(m.sample_joint(xq_m, 20)).all() and np.isfinite(m.joint_logpdf(xq_m, np.full(len(xq_m), yc.mean())))
    assert np.corrcoef(mean[1:], full.predict(xq)[1:])[0, 1] > 0.8
    assert abs(mean[0] - yc.mean()) < yc.std() and sd[0] > np.median(sd)
    c = new(kv_cache=True).fit(xc_m, yc)
    assert np.allclose(c.predict(xq_m), mean, rtol=1e-3, atol=1e-3 * yc.std())
    # a query without missing cells, from a context with some
    assert np.isfinite(m.predict(xq)).all()


def test_missing_column_and_category(data):
    """A column without any observed training cell is ignored, and a missing cell of a categorical column is missing,
    not a category."""
    import pandas as pd
    xc, yc, xq, _ = data
    kw = dict(size="small", n_estimators=1, weights=WEIGHTS, device="cpu")
    dead = lambda x, v: np.c_[x, np.full(len(x), v)]
    m = EpICLRegressor(**kw).fit(dead(xc, np.nan), yc)
    assert np.allclose(m.predict(dead(xq, np.nan)), m.predict(dead(xq, 3.0)))        # nothing to compare a value with
    assert np.corrcoef(m.predict(dead(xq, np.nan)), EpICLRegressor(**kw).fit(xc, yc).predict(xq))[0, 1] > 0.95
    cats = np.array(["low", "mid", "high"], dtype=object)
    df = lambda x: pd.DataFrame({"a": x[:, 0], "b": x[:, 1], "kind": cats[(x[:, 3] * 3).astype(int) % 3]})
    tr, te = df(xc), df(xq)
    tr.loc[:9, "kind"], te.loc[:4, "kind"], te.loc[5, "a"] = None, None, np.nan
    t = EpICLRegressor(**kw).fit(tr, yc)
    assert t.encoder_.categories_[2] == ["high", "low", "mid"]                       # None is not a category
    assert np.isnan(t.encoder_.transform(te)[:5, 2]).all() and np.isfinite(t.predict(te)).all()
    with pytest.raises(ValueError):
        EpICLRegressor(**kw).fit(dead(xc, np.inf), yc)                               # infinite values are still refused


def test_epi_copula_on_kumo_is_kumo_epi(data):
    """EpiCopulaRegressor given Kumo-Tabular's quantiles is KumoEpiRegressor: the same marginals, split and joint law."""
    from epicl import EpiCopulaRegressor, KumoEpiRegressor
    xc, yc, xq, _ = data
    kw = dict(size="small", n_estimators=2, weights=WEIGHTS, device="cpu")
    kumo = KumoEpiRegressor(**kw).fit(xc, yc)
    m = EpiCopulaRegressor(marginals=kumo, fit_marginals=False, **kw).fit(xc, yc)    # kumo.predict_quantiles(X, alphas)
    for f in ("predict", "predict_std", "predict_epistemic", "predict_aleatoric"):
        assert np.allclose(getattr(m, f)(xq), getattr(kumo, f)(xq), rtol=1e-6), f
    y = kumo.predict(xq) + 0.5 * kumo.predict_std(xq)
    assert np.allclose(m.predict_logpdf(xq, y), kumo.predict_logpdf(xq, y), atol=1e-6)
    assert np.isclose(m.joint_logpdf(xq[:30], y[:30]), kumo.joint_logpdf(xq[:30], y[:30]), atol=1e-5)
    assert np.allclose(m.sample_joint(xq[:30], 20), kumo.sample_joint(xq[:30], 20), rtol=1e-5, atol=1e-6 * yc.std())


def test_epi_copula_any_model(data):
    """Marginals from any model: an object fitted by fit, a function, a model already fitted; few quantiles."""
    from scipy.stats import norm
    from sklearn.base import clone
    from sklearn.linear_model import LinearRegression
    from epicl import EpiCopulaRegressor
    xc, yc, xq, _ = data

    class Gauss:                                                        # a linear fit with Gaussian quantiles
        n_fit = 0

        def fit(self, X, y):
            self.m, self.n_fit = LinearRegression().fit(X, y), self.n_fit + 1
            self.s = float(np.std(y - self.m.predict(X)))
            return self

        def predict_quantiles(self, X, alphas):
            return self.m.predict(X)[:, None] + self.s * norm.ppf(np.asarray(alphas))[None]

    g, kw = Gauss(), dict(n_quantiles=99, size="small", n_estimators=1, weights=WEIGHTS, device="cpu")
    m = EpiCopulaRegressor(marginals=g, **kw).fit(xc, yc)
    assert g.n_fit == 1
    ref = g.m.predict(xq)
    assert np.allclose(m.predict(xq), ref, atol=0.02 * g.s) and np.allclose(m.predict_std(xq), g.s, rtol=0.1)
    lo, hi = m.predict_interval(xq, 0.9)
    assert np.allclose(hi - lo, 2 * norm.ppf(0.95) * g.s, rtol=0.02)
    e, a = m.predict_epistemic(xq), m.predict_aleatoric(xq)
    assert np.allclose(e ** 2 + a ** 2, m.predict_std(xq) ** 2) and (e > 0).all() and (a > 0).all()
    d = m.sample_joint(xq, 400)
    assert d.shape == (400, len(xq)) and np.abs(d.mean(0) - ref).max() < 0.5 * g.s
    assert np.isfinite(m.joint_logpdf(xq, ref)) and m.predict_cov(xq).shape == (len(xq), len(xq))
    R, dof = m.predict_copula(xq)
    assert R.shape == (1, len(xq), len(xq)) and dof[0] > len(xc)
    f = EpiCopulaRegressor(marginals=g.predict_quantiles, **kw).fit(xc, yc)          # a function: nothing to fit
    assert g.n_fit == 1 and np.allclose(f.predict(xq), m.predict(xq))
    EpiCopulaRegressor(marginals=g, fit_marginals=False, **kw).fit(xc[:50], yc[:50])  # already fitted: left as it is
    assert g.n_fit == 1 and clone(m).get_params()["n_quantiles"] == 99
    with pytest.raises(AssertionError):
        EpiCopulaRegressor(marginals=lambda X, a: np.zeros((len(X), 3)), **kw).fit(xc, yc).predict(xq)
    with pytest.raises(AssertionError):
        EpiCopulaRegressor(**kw).fit(xc, yc)


@pytest.mark.parametrize("size,latent,M", [("small", False, 1), ("large", False, 1), ("large", False, 3), ("small", True, 2)])
def test_shared_trunk(size, latent, M, data):
    """KumoEpiRegressor's default, Kumo-Tabular's marginals from EpICL's pass of the trunk: a valid law, the same with
    kv_cache, close to shared_trunk=False (Kumo-Tabular run whole a second time); with one estimator, Kumo's network
    whole on the table as the trunk reads it."""
    import torch
    from epicl import KumoEpiRegressor
    xc, yc, xq, _ = data
    kw = dict(size=size, latent=latent, n_estimators=M, weights=WEIGHTS, device="cpu", query_batch_size=40)
    ref = KumoEpiRegressor(shared_trunk=False, **kw).fit(xc, yc)
    m = KumoEpiRegressor(**kw).fit(xc, yc)
    c = KumoEpiRegressor(kv_cache=True, **kw).fit(xc, yc)
    assert m.fit_["shared"] and not ref.fit_["shared"]
    q = m.predict_quantiles(xq, (0.1, 0.5, 0.9))
    assert np.isfinite(q).all() and (np.diff(q, axis=1) > 0).all()
    assert np.allclose(m.predict_epistemic(xq) ** 2 + m.predict_aleatoric(xq) ** 2, m.predict_std(xq) ** 2)
    for f in ("predict", "predict_std", "predict_epistemic"):
        assert np.allclose(getattr(c, f)(xq), getattr(m, f)(xq), rtol=1e-4, atol=0), f
    assert np.abs(m.predict(xq) - ref.predict(xq)).mean() < 0.3 * ref.predict_std(xq).mean()
    assert np.isfinite(m.sample_joint(xq[:30], 20)).all() and np.isfinite(m.joint_logpdf(xq[:30], m.predict(xq[:30])))
    if M > 1:
        return
    net, n = m._net(), len(yc)
    x = torch.as_tensor(np.concatenate([xc, xq]), dtype=torch.float32)[None]
    y = torch.as_tensor(m.y_, dtype=torch.float32)[None]
    xs = ((x - x[:, :n].mean(1, keepdim=True)) / (x[:, :n].std(1, unbiased=False, keepdim=True) + 1e-6)).clamp(-4, 4)
    with torch.no_grad():
        whole = net.net(x=xs, y=(y - y.mean()) / y.std(unbiased=False), categorical_mask=torch.zeros(1, 5, dtype=torch.bool))[0]
        part = net.quantiles(net.features(x, y), n)
    assert torch.allclose(whole, part, atol=1e-4)
