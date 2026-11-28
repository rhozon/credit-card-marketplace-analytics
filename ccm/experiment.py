"""Frequentist and sequential reading of randomised experiments: sample ratio mismatch, A/A, balance,
effects with the delta method, CUPED and regression adjustment, power, peeking, mSPRT, Holm, and
heterogeneous effects (X- and DR-learners, Qini, a budgeted targeting policy).

Data: Criteo Uplift Prediction v2.1 (Diemert et al. 2018, CC BY-NC-SA 4.0; only aggregates leave this
code) and Kevin Hillstrom's MineThatData e-mail experiment (2008)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from .sce import DATA

FEATS = [f"f{i}" for i in range(12)]


def load_criteo(path=None, nrows=None) -> pd.DataFrame:
    p = path or DATA / "criteo-uplift-v2.1.csv.gz"
    dt = {c: "float32" for c in FEATS} | {"treatment": "int8", "conversion": "int8", "visit": "int8", "exposure": "int8"}
    return pd.read_csv(p, dtype=dt, nrows=nrows)


def load_hillstrom(path=None) -> pd.DataFrame:
    return pd.read_csv(path or DATA / "hillstrom.csv")


# ---------------- hygiene ----------------
def srm(n_t: int, n_c: int, p_t: float) -> dict:
    n = n_t + n_c
    chi2, p = stats.chisquare([n_t, n_c], [n * p_t, n * (1 - p_t)])
    return {"n_t": int(n_t), "n_c": int(n_c), "expected_share": p_t, "observed_share": n_t / n, "chi2": float(chi2), "p": float(p)}


def balance(df: pd.DataFrame, cols, t="treatment") -> list[dict]:
    a, b = df[df[t] == 1], df[df[t] == 0]
    out = []
    for c in cols:
        sd = np.sqrt((a[c].var() + b[c].var()) / 2)
        out.append({"var": c, "smd": float((a[c].mean() - b[c].mean()) / sd) if sd > 0 else 0.0})
    return out


def treatment_predictability(df: pd.DataFrame, cols, t="treatment", n=600_000, perms=5, seed=0) -> dict:
    """Can the arm be predicted from pre-treatment covariates? Held-out AUC against the same model on shuffled labels."""
    from sklearn.metrics import roc_auc_score
    s = df.sample(min(n, len(df)), random_state=seed)
    k = int(len(s) * 2 / 3)
    tr, te = s.iloc[:k], s.iloc[k:]
    clf = HistGradientBoostingClassifier(max_iter=100, random_state=0)
    auc = roc_auc_score(te[t], clf.fit(tr[cols], tr[t]).predict_proba(te[cols])[:, 1])
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(perms):
        yt = rng.permutation(tr[t].values)
        null.append(roc_auc_score(rng.permutation(te[t].values), clf.fit(tr[cols], yt).predict_proba(te[cols])[:, 1]))
    return {"auc": float(auc), "null_max": float(max(null)), "null_mean": float(np.mean(null))}


def diff_means(y, t) -> dict:
    y, t = np.asarray(y, float), np.asarray(t)
    y1, y0 = y[t == 1], y[t == 0]
    d = y1.mean() - y0.mean()
    se = np.sqrt(y1.var(ddof=1) / len(y1) + y0.var(ddof=1) / len(y0))
    z = d / se
    return {"control": float(y0.mean()), "treated": float(y1.mean()), "diff": float(d), "se": float(se),
            "ci": [float(d - 1.96 * se), float(d + 1.96 * se)], "rel": float(d / y0.mean()) if y0.mean() else None,
            "z": float(z), "p": float(2 * stats.norm.sf(abs(z)))}


def ratio_delta(num, den, t) -> dict:
    """Difference of ratio metrics sum(num)/sum(den) between arms, standard error by the delta method."""
    num, den, t = (np.asarray(x, float) for x in (num, den, t))
    out = {}
    for arm in (0, 1):
        x, y = num[t == arm], den[t == arm]
        n = len(x)
        mx, my = x.mean(), y.mean()
        r = mx / my
        v = (x.var(ddof=1) / my ** 2 - 2 * r * np.cov(x, y)[0, 1] / my ** 2 + r ** 2 * y.var(ddof=1) / my ** 2) / n
        out[arm] = (r, v)
    d = out[1][0] - out[0][0]
    se = np.sqrt(out[1][1] + out[0][1])
    return {"control": float(out[0][0]), "treated": float(out[1][0]), "diff": float(d), "se": float(se),
            "ci": [float(d - 1.96 * se), float(d + 1.96 * se)], "p": float(2 * stats.norm.sf(abs(d / se)))}


def cuped(y, t, X) -> dict:
    """Regression adjustment with pre-treatment covariates (CUPED with one covariate, Lin's estimator with many).
    Returns the adjusted effect, its standard error and the variance reduction."""
    y, t = np.asarray(y, float), np.asarray(t)
    X = np.atleast_2d(np.asarray(X, float).T).T
    Xc = X - X.mean(axis=0)
    # pooled coefficients (theta); with randomisation the adjusted estimator is unbiased
    A = np.column_stack([np.ones(len(y)), Xc])
    beta = np.linalg.lstsq(A, y, rcond=None)[0]
    ya = y - Xc @ beta[1:]
    raw, adj = diff_means(y, t), diff_means(ya, t)
    vr = 1 - adj["se"] ** 2 / raw["se"] ** 2
    adj.update({"var_reduction": float(vr), "sample_equiv": float(1 / (1 - vr))})
    return {"raw": raw, "adjusted": adj}


def holm(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


# ---------------- power ----------------
def n_per_arm(base: float, mde_abs: float, alpha=0.05, power=0.8, share_t=0.5, var_reduction=0.0) -> int:
    """Total sample needed for a two-proportion test, split share_t / 1 - share_t; returns the total n."""
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    p1 = base + mde_abs
    var = base * (1 - base) / (1 - share_t) + p1 * (1 - p1) / share_t
    return int(np.ceil((za + zb) ** 2 * var * (1 - var_reduction) / mde_abs ** 2))


def mde(base: float, n_total: int, alpha=0.05, power=0.8, share_t=0.5, var_reduction=0.0) -> float:
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    var = base * (1 - base) * (1 / (1 - share_t) + 1 / share_t)
    return float((za + zb) * np.sqrt(var * (1 - var_reduction) / n_total))


# ---------------- peeking and always-valid tests ----------------
def msprt_lambda(diff, v, tau2):
    """Mixture SPRT statistic for a difference of means with a normal mixing distribution N(0, tau2)."""
    return np.sqrt(v / (v + tau2)) * np.exp(tau2 * diff ** 2 / (2 * v * (v + tau2)))


def peeking_sim(y, looks=(1, 2, 5, 10, 20, 50, 100), reps=300, alpha=0.05, tau2=None, seed=0) -> list[dict]:
    """A/A on real outcomes: random halves of the control group, examined at K equally spaced looks.
    False positive rate of 'stop at the first p < alpha' against the always-valid mSPRT."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, float)
    n = len(y)
    s2 = y.var()
    if tau2 is None:
        tau2 = (0.1 * y.mean()) ** 2            # mixing scale: a 10% relative effect
    out = []
    for K in looks:
        idx = np.linspace(n / K, n, K).astype(int)
        fixed = msp = 0
        for _ in range(reps):
            perm = rng.permutation(n)
            g = rng.integers(0, 2, n).astype(bool)
            yy = y[perm]
            c1, c0 = np.cumsum(yy * g), np.cumsum(yy * ~g)
            n1, n0 = np.cumsum(g), np.cumsum(~g)
            m1, m0 = c1[idx - 1] / n1[idx - 1], c0[idx - 1] / n0[idx - 1]
            v = s2 * (1 / n1[idx - 1] + 1 / n0[idx - 1])
            d = m1 - m0
            fixed += bool((np.abs(d / np.sqrt(v)) > stats.norm.ppf(1 - alpha / 2)).any())
            msp += bool((msprt_lambda(d, v, tau2) >= 1 / alpha).any())
        out.append({"looks": K, "fpr_fixed": fixed / reps, "fpr_msprt": msp / reps})
    return out


def sequential_on_real(y, t, looks=50, alpha=0.05, tau2=None, seed=0) -> dict:
    """The real treatment effect read over time in random arrival order: when does each test first call it?"""
    rng = np.random.default_rng(seed)
    y, t = np.asarray(y, float), np.asarray(t)
    perm = rng.permutation(len(y))
    y, t = y[perm], t[perm].astype(bool)
    s2 = y.var()
    tau2 = tau2 or (0.1 * y[~t].mean()) ** 2
    idx = np.linspace(len(y) / looks, len(y), looks).astype(int)
    c1, c0, n1, n0 = np.cumsum(y * t), np.cumsum(y * ~t), np.cumsum(t), np.cumsum(~t)
    m1, m0 = c1[idx - 1] / n1[idx - 1], c0[idx - 1] / n0[idx - 1]
    v = s2 * (1 / n1[idx - 1] + 1 / n0[idx - 1])
    d = m1 - m0
    z = d / np.sqrt(v)
    lam = msprt_lambda(d, v, tau2)
    # always-valid confidence sequence from inverting the mSPRT
    half = np.sqrt(v * (v + tau2) / tau2 * (2 * np.log(1 / alpha) + np.log((v + tau2) / v)))
    first = lambda m: int(idx[np.argmax(m)]) if m.any() else None
    return {"n": idx.tolist(), "diff": d.tolist(), "ci_fixed": (1.96 * np.sqrt(v)).tolist(), "cs_half": half.tolist(),
            "first_fixed": first(np.abs(z) > 1.96), "first_msprt": first(lam >= 1 / alpha)}


# ---------------- heterogeneous effects ----------------
def _clf():
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_leaf_nodes=31, min_samples_leaf=200, random_state=0)


def _reg():
    return HistGradientBoostingRegressor(max_iter=200, learning_rate=0.08, max_leaf_nodes=31, min_samples_leaf=200, random_state=0)


def x_learner(X, y, t, p_t):
    m1, m0 = _clf().fit(X[t == 1], y[t == 1]), _clf().fit(X[t == 0], y[t == 0])
    d1 = y[t == 1] - m0.predict_proba(X[t == 1])[:, 1]
    d0 = m1.predict_proba(X[t == 0])[:, 1] - y[t == 0]
    g1, g0 = _reg().fit(X[t == 1], d1), _reg().fit(X[t == 0], d0)
    return lambda Z: (1 - p_t) * g1.predict(Z) + p_t * g0.predict(Z)


def dr_learner(X, y, t, p_t, folds=2, seed=0):
    """DR-learner with cross-fitting; the propensity is the known design share p_t."""
    rng = np.random.default_rng(seed)
    f = rng.integers(0, folds, len(y))
    psi = np.zeros(len(y))
    for k in range(folds):
        tr, te = f != k, f == k
        m1 = _clf().fit(X[tr & (t == 1)], y[tr & (t == 1)])
        m0 = _clf().fit(X[tr & (t == 0)], y[tr & (t == 0)])
        mu1, mu0 = m1.predict_proba(X[te])[:, 1], m0.predict_proba(X[te])[:, 1]
        tt, yy = t[te], y[te]
        psi[te] = mu1 - mu0 + tt * (yy - mu1) / p_t - (1 - tt) * (yy - mu0) / (1 - p_t)
    g = _reg().fit(X, psi)
    return g.predict


def qini(score, y, t, points=20) -> dict:
    """Qini curve: incremental outcomes when treating the top fraction by score, scaled to the treated count."""
    o = np.argsort(-score)
    y, t = np.asarray(y, float)[o], np.asarray(t)[o]
    ct, cc = np.cumsum(y * t), np.cumsum(y * (1 - t))
    nt, nc = np.cumsum(t), np.cumsum(1 - t)
    n = len(y)
    fr = np.linspace(0, 1, points + 1)
    q = [0.0]
    for f in fr[1:]:
        i = max(int(f * n) - 1, 0)
        q.append(float(ct[i] - cc[i] * nt[i] / max(nc[i], 1)))
    total = q[-1]
    area = float(np.trapezoid(np.array(q) - fr * total, fr)) / n
    return {"frac": fr.tolist(), "qini": [v / n for v in q], "random": (fr * total / n).tolist(), "qini_coef": area}


def policy_value(score, y, t, budgets=(0.1, 0.25, 0.5, 1.0)) -> list[dict]:
    """Effect within the treated top fraction (difference in means inside the slice) and the incremental outcomes per 1,000 treated."""
    o = np.argsort(-score)
    y, t = np.asarray(y, float)[o], np.asarray(t)[o]
    out = []
    for b in budgets:
        k = int(b * len(y))
        yy, tt = y[:k], t[:k]
        eff = yy[tt == 1].mean() - yy[tt == 0].mean()
        se = np.sqrt(yy[tt == 1].var() / max((tt == 1).sum(), 1) + yy[tt == 0].var() / max((tt == 0).sum(), 1))
        out.append({"budget": b, "effect": float(eff), "se": float(se), "per_1000": float(1000 * eff)})
    return out
