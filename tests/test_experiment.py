import numpy as np
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize

from ccm import experiment as E


def test_srm():
    assert E.srm(8500, 1500, 0.85)["p"] > 0.5
    assert E.srm(8700, 1300, 0.85)["p"] < 1e-6


def test_cuped_unbiased_and_reduces_variance():
    rng = np.random.default_rng(0)
    n = 200_000
    x = rng.normal(size=n)
    t = rng.integers(0, 2, n)
    y = 0.1 * t + 0.8 * x + rng.normal(size=n)
    r = E.cuped(y, t, x)
    assert abs(r["adjusted"]["diff"] - 0.1) < 3 * r["adjusted"]["se"]
    assert 0.35 < r["adjusted"]["var_reduction"] < 0.45


def test_ratio_delta_matches_bootstrap():
    rng = np.random.default_rng(1)
    n = 20000
    t = rng.integers(0, 2, n)
    den = rng.poisson(3, n) + 1
    num = rng.binomial(den, 0.1 + 0.02 * t)
    r = E.ratio_delta(num, den, t)
    boots = []
    for _ in range(300):
        i = rng.integers(0, n, n)
        a, b = i[t[i] == 1], i[t[i] == 0]
        boots.append(num[a].sum() / den[a].sum() - num[b].sum() / den[b].sum())
    assert abs(np.std(boots) / r["se"] - 1) < 0.15


def test_power_matches_statsmodels():
    n = E.n_per_arm(0.05, 0.005, share_t=0.5)
    es = proportion_effectsize(0.055, 0.05)
    ref = NormalIndPower().solve_power(es, alpha=0.05, power=0.8, ratio=1) * 2
    assert abs(n / ref - 1) < 0.02
    assert abs(E.mde(0.05, n) - 0.005) < 0.0003


def test_msprt_controls_false_positives():
    rng = np.random.default_rng(2)
    y = (rng.random(100_000) < 0.05).astype(float)
    r = E.peeking_sim(y, looks=(20,), reps=200)
    assert r[0]["fpr_msprt"] <= 0.06
    assert r[0]["fpr_fixed"] > 0.12


def test_holm():
    h = E.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert np.isclose(h["a"], 0.03) and np.isclose(h["c"], 0.06) and np.isclose(h["b"], 0.06)


def test_qini_random_score_is_flat():
    rng = np.random.default_rng(3)
    n = 50000
    t = rng.integers(0, 2, n)
    y = (rng.random(n) < 0.05 + 0.02 * t).astype(float)
    q = E.qini(rng.random(n), y, t)
    assert abs(q["qini_coef"]) < 0.002
