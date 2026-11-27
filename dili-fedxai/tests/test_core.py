import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dilifl.calibration import federated_temperature, site_nll_curve  # noqa: E402
from dilifl.data import Standardiser, split_sites  # noqa: E402
from dilifl.explain import aggregate_importance, shapley_permutation  # noqa: E402
from dilifl.features import ALL_FEATURES, BASELINE_FEATURES  # noqa: E402
from dilifl.federated import fedavg  # noqa: E402
from dilifl.generator import cohort_summary, generate_cohort  # noqa: E402
from dilifl.nn import MultiTaskMLP  # noqa: E402
from dilifl.outcomes import dili_definition, pattern_from_peaks  # noqa: E402
from dilifl.stats import holm  # noqa: E402


def test_feature_counts():
    assert len(ALL_FEATURES) == 32 and len(BASELINE_FEATURES) == 24


def test_outcome_definition():
    assert dili_definition(5, 1, 1) and dili_definition(1, 2, 1) and dili_definition(3, 1, 2.1)
    assert not dili_definition(4.9, 1.9, 2.0) and not dili_definition(2.9, 1, 3)
    assert list(pattern_from_peaks([10, 2, 6], [1, 2, 2])) == [0, 1, 2]


def test_generator_reproducible_and_consistent():
    a, b = generate_cohort(7), generate_cohort(7)
    assert a.equals(b)
    assert len(a) == 13000
    d = a[a.dili == 1]
    assert dili_definition(d.peak_alt_uln, d.peak_alp_uln, d.peak_bilirubin).all()
    nd = a[a.dili == 0]
    assert not dili_definition(nd.peak_alt_uln, nd.peak_alp_uln, nd.peak_bilirubin).any()
    s = cohort_summary(a)
    assert 0.08 < s["dili_rate"] < 0.20
    assert (a.pattern[a.dili == 0] == -1).all()


def test_federated_standardiser_matches_pooled():
    df = generate_cohort(3)
    sites = split_sites(df, 3)
    fed = Standardiser.from_site_sums([Standardiser.site_sums(s.train, ALL_FEATURES) for s in sites], ALL_FEATURES)
    import pandas as pd
    pooled = Standardiser.fit(pd.concat([s.train for s in sites]), ALL_FEATURES)
    assert np.allclose(fed.mean, pooled.mean) and np.allclose(fed.sd, pooled.sd)


def test_gradients_numerically():
    rng = np.random.default_rng(0)
    m = MultiTaskMLP(6, (5, 4), seed=1)
    X = rng.normal(size=(12, 6)); ys = rng.integers(0, 3, 12); yp = rng.integers(0, 3, 12)
    _, g = m.grads(X, ys, yp)
    eps = 1e-6
    for k in m.params:
        idx = tuple(rng.integers(0, s) for s in m.params[k].shape)
        old = m.params[k][idx]
        m.params[k][idx] = old + eps; lp = m.loss(X, ys, yp)
        m.params[k][idx] = old - eps; lm = m.loss(X, ys, yp)
        m.params[k][idx] = old
        assert abs((lp - lm) / (2 * eps) - g[k][idx]) < 1e-5, k


def test_fedavg_weighted_mean():
    p1, p2 = {"w": np.array([0.0, 2.0])}, {"w": np.array([4.0, 2.0])}
    assert np.allclose(fedavg([p1, p2], [1, 3])["w"], [3.0, 2.0])


def test_shapley_efficiency_linear():
    rng = np.random.default_rng(0)
    w = rng.normal(size=5)
    f = lambda X: X @ w
    x = rng.normal(size=5); bg = rng.normal(size=(1, 5))
    phi = shapley_permutation(f, x, bg, n_perm=20, rng=rng)
    assert np.allclose(phi, w * (x - bg[0]))  # exact for linear models with one background point
    assert np.isclose(phi.sum(), f(x[None])[0] - f(bg)[0])


def test_importance_aggregation():
    agg = aggregate_importance([[1.0, 0.0], [0.0, 1.0]], [3, 1])
    assert np.allclose(agg, [0.75, 0.25])


def test_federated_temperature_picks_minimum():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(500, 3)) * 3
    y = np.array([rng.choice(3, p=np.exp(r / 2) / np.exp(r / 2).sum()) for r in z])  # true T = 2
    grid = np.round(np.arange(0.5, 4.0, 0.05), 2)
    T = federated_temperature([site_nll_curve(z[:250], y[:250], grid), site_nll_curve(z[250:], y[250:], grid)], grid)
    assert 1.5 < T < 2.7


def test_holm():
    adj, rej = holm([0.01, 0.04, 0.03, 0.2])
    assert np.allclose(adj, [0.04, 0.09, 0.09, 0.2])
    assert list(rej) == [True, False, False, False]
