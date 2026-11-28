import numpy as np
from scipy.stats import multivariate_normal as mvn

from ccm import approval


def test_bvn_cdf_matches_scipy():
    h = np.array([0.3, -1.0, 1.5, 0.0, 2.0])
    k = np.array([0.2, 0.5, -0.4, 0.0, -1.0])
    for rho in (-0.9, -0.3, 0.0, 0.5, 0.9):
        ref = [mvn.cdf([a, b], cov=[[1, rho], [rho, 1]]) for a, b in zip(h, k)]
        assert np.allclose(approval.bvn_cdf(h, k, rho), ref, atol=2e-6)


def test_selection_probit_recovers_rho():
    rng = np.random.default_rng(1)
    n = 6000
    X = np.column_stack([np.ones(n), rng.normal(size=n)])
    Z = np.column_stack([X, rng.normal(size=n)])
    e = rng.multivariate_normal([0, 0], [[1, 0.6], [0.6, 1]], n)
    s = (Z @ [0.2, 0.5, 1.0] + e[:, 1] > 0).astype(int)
    y = (X @ [0.5, 1.0] + e[:, 0] > 0).astype(int)
    opt, _ = approval.bivariate_selection_probit(y * s, s, X, Z)
    assert abs(np.tanh(opt.x[-1]) - 0.6) < 0.2
    assert abs(opt.x[1] - 1.0) < 0.15


def test_calibration_metrics():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.05, 0.95, 20000)
    y = (rng.random(20000) < p).astype(int)
    m = approval.metrics(y, p, boot=20)
    assert m["ece"] < 0.02
    assert abs(m["cal_slope"] - 1) < 0.1 and abs(m["cal_intercept"]) < 0.1


def test_wilson():
    lo, hi = approval.wilson(80, 100)
    assert 0.71 < lo < 0.72 and 0.86 < hi < 0.87
