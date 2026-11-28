"""Approval odds for a credit card application (SCE): models, calibration, selection, discouraged
borrowers, stated beliefs and a calibration-gap report by group."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer

TRAIN_END, VALID_END = 202210, 202310          # fit <= 2022-10, calibrate 2023, test 2024-2025
BINARY = ["N1_1_f", "N1_2_f", "N1_3_f", "N1_5_f", "N3_f", "N15_f", "N14_2_f", "N14_4_f", "checked_recent"]
SMOOTH = ["log_balance", "log_limit_req", "able2000", "n_other_apps"]
BANDS = ["<620", "620-679", "680-719", "720-760", ">760", "don't know", "missing"]
# the app's model: few inputs a visitor can answer
APP_X = ["N1_1_f", "N3_f", "N15_f", "able2000", "log_balance", "n_other_apps"]


def applicants(d: pd.DataFrame) -> pd.DataFrame:
    a = d[(d["applied_card"] == 1) & d["approved"].notna()].copy()
    a["y"] = a["approved"].astype(int)
    return a


def split(a: pd.DataFrame):
    return a[a.wave <= TRAIN_END], a[(a.wave > TRAIN_END) & (a.wave <= VALID_END)], a[a.wave > VALID_END]


def gam_logit():
    ct = ColumnTransformer([
        ("band", OneHotEncoder(categories=[BANDS], handle_unknown="ignore", drop=[">760"]), ["score_band"]),
        ("spl", SplineTransformer(n_knots=4, degree=3), SMOOTH),
        ("bin", "passthrough", BINARY),
    ])
    return make_pipeline(ct, LogisticRegression(C=0.5, max_iter=2000))


def score_ord(df: pd.DataFrame) -> pd.DataFrame:
    X = df[BINARY + SMOOTH].copy()
    X["score_ord"] = df["N22"].where(df["N22"].between(1, 5), 3.0).fillna(3.0)
    X["score_dk"] = (~df["N22"].between(1, 5)).astype(int)
    return X


def gbm():
    cols = BINARY + SMOOTH + ["score_ord", "score_dk"]
    mono = [0] * len(cols)
    mono[cols.index("score_ord")] = 1
    mono[cols.index("N15_f")] = -1
    mono[cols.index("N3_f")] = -1
    return HistGradientBoostingClassifier(max_iter=250, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=40,
                                          l2_regularization=1.0, monotonic_cst=mono, random_state=0), cols


def app_design(df: pd.DataFrame) -> np.ndarray:
    bands = pd.get_dummies(pd.Categorical(df["score_band"].where(df["score_band"].isin(BANDS[:5]), "don't know"),
                                          categories=BANDS[:6])).drop(columns=[">760"]).astype(float)
    return np.column_stack([np.ones(len(df)), bands.values, df[APP_X].astype(float).values])


APP_NAMES = ["const", "band_<620", "band_620-679", "band_680-719", "band_720-760", "band_dk"] + APP_X


# ---------------- calibration metrics ----------------
def ece(y, p, bins: int = 10) -> float:
    y, p = np.asarray(y), np.asarray(p)
    q = np.clip((p * bins).astype(int), 0, bins - 1)
    return float(sum(abs(y[q == b].mean() - p[q == b].mean()) * (q == b).mean() for b in range(bins) if (q == b).any()))


def cal_intercept_slope(y, p):
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    slope = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1]
    inter = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp).fit().params[0]
    return float(inter), float(slope)


def reliability(y, p, bins: int = 10):
    y, p = np.asarray(y), np.asarray(p)
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    q = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    return [{"p": float(p[q == b].mean()), "obs": float(y[q == b].mean()), "n": int((q == b).sum())} for b in range(bins) if (q == b).any()]


def metrics(y, p, boot: int = 300, seed: int = 0) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    inter, slope = cal_intercept_slope(y, p)
    rng = np.random.default_rng(seed)
    auc_b, br_b = [], []
    for _ in range(boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        auc_b.append(roc_auc_score(y[i], p[i]))
        br_b.append(np.mean((p[i] - y[i]) ** 2))
    return {"n": int(len(y)), "base": float(y.mean()), "mean_p": float(p.mean()),
            "auc": float(roc_auc_score(y, p)), "auc_ci": [float(np.quantile(auc_b, .025)), float(np.quantile(auc_b, .975))],
            "brier": float(np.mean((p - y) ** 2)), "brier_ci": [float(np.quantile(br_b, .025)), float(np.quantile(br_b, .975))],
            "brier_base": float(np.mean((y.mean() - y) ** 2)),
            "ece": ece(y, p), "cal_intercept": inter, "cal_slope": slope}


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return [float("nan"), float("nan")]
    ph = k / n
    c = (ph + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [float(c - h), float(c + h)]


def odds_bands(p_valid, y_valid, p_test, y_test, cuts=(0.75, 0.9)):
    """Shown odds in three bands; report the observed approval in each band on validation and test."""
    out = []
    for name, lo, hi in (("low", 0, cuts[0]), ("medium", cuts[0], cuts[1]), ("high", cuts[1], 1.01)):
        mv = (p_valid >= lo) & (p_valid < hi)
        mt = (p_test >= lo) & (p_test < hi)
        kt, nt = int(y_test[mt].sum()), int(mt.sum())
        out.append({"band": name, "lo": lo, "hi": min(hi, 1.0), "valid_obs": float(y_valid[mv].mean()) if mv.any() else None,
                    "valid_n": int(mv.sum()), "test_obs": kt / nt if nt else None, "test_n": nt, "test_ci": wilson(kt, nt),
                    "test_share": float(mt.mean())})
    return out


# ---------------- models end to end ----------------
def fit_all(d: pd.DataFrame) -> dict:
    a = applicants(d)
    tr, va, te = split(a)
    res = {"n_train": len(tr), "n_valid": len(va), "n_test": len(te),
           "waves": {"train": [int(tr.wave.min()), int(tr.wave.max())], "valid": [int(va.wave.min()), int(va.wave.max())],
                     "test": [int(te.wave.min()), int(te.wave.max())]}}
    preds = {}
    # 1 spline logit
    g = gam_logit().fit(tr, tr.y)
    preds["spline_logit"] = (g.predict_proba(va)[:, 1], g.predict_proba(te)[:, 1])
    # 2 monotone gradient boosting
    m, cols = gbm()
    m.fit(score_ord(tr)[cols], tr.y)
    preds["gbm_monotone"] = (m.predict_proba(score_ord(va)[cols])[:, 1], m.predict_proba(score_ord(te)[cols])[:, 1])
    # 3 app model (plain logit, few inputs)
    lr = sm.GLM(tr.y.values, app_design(tr), family=sm.families.Binomial()).fit()
    preds["app_logit"] = (lr.predict(app_design(va)), lr.predict(app_design(te)))
    # 4 naive: approval rate of the score band in training
    rate = tr.groupby("score_band").y.mean()
    preds["band_rate"] = (va.score_band.map(rate).fillna(tr.y.mean()).values, te.score_band.map(rate).fillna(tr.y.mean()).values)
    res["models"] = {}
    for k, (pv, pt) in preds.items():
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.01, y_max=0.995).fit(pv, va.y)
        res["models"][k] = {"test": metrics(te.y.values, pt), "test_isotonic": metrics(te.y.values, iso.predict(pt)),
                            "valid": metrics(va.y.values, pv, boot=0 or 50)}
    # calibration curve and bands for the app model (isotonic on 2023)
    pv, pt = preds["app_logit"]
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.01, y_max=0.995).fit(pv, va.y)
    res["reliability"] = {"app_raw": reliability(te.y.values, pt), "app_iso": reliability(te.y.values, iso.predict(pt)),
                          "gbm": reliability(te.y.values, preds["gbm_monotone"][1])}
    res["bands"] = odds_bands(iso.predict(pv), va.y.values, iso.predict(pt), te.y.values)
    res["app_model"] = {"names": APP_NAMES, "coef": [float(c) for c in lr.params], "se": [float(s) for s in lr.bse],
                        "iso_x": [float(x) for x in iso.X_thresholds_], "iso_y": [float(y) for y in iso.y_thresholds_]}
    # model refit on all waves for the counterfactuals and the app's base
    res["_fitted"] = {"app": sm.GLM(a.y.values, app_design(a), family=sm.families.Binomial()).fit(), "iso": iso}
    # group calibration gaps on test (no protected attribute is in the data; these are the groups we have)
    pt_iso = iso.predict(pt)
    groups = {"score band": te.score_band, "fragile (<50% able to raise $2,000)": np.where(te.N25 < 50, "fragile", "not fragile"),
              "homeowner (has mortgage)": np.where(te.N1_2_f == 1, "mortgage", "no mortgage")}
    res["group_calibration"] = []
    for gname, gv in groups.items():
        for lev in pd.unique(gv):
            mk = np.asarray(gv == lev)
            if mk.sum() < 30:
                continue
            res["group_calibration"].append({"group": gname, "level": str(lev), "n": int(mk.sum()), "pred": float(pt_iso[mk].mean()),
                                             "obs": float(te.y.values[mk].mean()), "ci": wilson(int(te.y.values[mk].sum()), int(mk.sum()))})
    return res


# ---------------- Heckman selection ----------------
def heckman(d: pd.DataFrame) -> dict:
    """Two-step: probit for applying (all respondents) with the exclusion variable need2000, then a probit for
    approval among applicants with the inverse Mills ratio. For a binary outcome this is the usual two-step
    approximation to the bivariate probit with selection."""
    s = d[d["N22"].notna()].copy()
    Xs_cols = ["N1_1_f", "N3_f", "N15_f", "able2000", "log_balance", "checked_recent", "N1_2_f"]
    bands = pd.get_dummies(s["score_band"], drop_first=False).drop(columns=[">760"]).astype(float)
    Z = sm.add_constant(pd.concat([bands, s[Xs_cols], s[["need2000"]]], axis=1).astype(float))
    sel = sm.Probit(s["applied_card"].values, Z).fit(disp=0)
    xb = Z.values @ sel.params.values
    imr = norm.pdf(xb) / np.clip(norm.cdf(xb), 1e-9, None)
    s["imr"] = imr
    ap = s[(s.applied_card == 1) & s.approved.notna()]
    X = sm.add_constant(pd.concat([pd.get_dummies(ap["score_band"]).drop(columns=[">760"]).astype(float).reindex(columns=bands.columns, fill_value=0),
                                   ap[Xs_cols]], axis=1).astype(float))
    naive = sm.Probit(ap["approved"].values, X).fit(disp=0)
    corr = sm.Probit(ap["approved"].values, X.assign(imr=ap["imr"].values)).fit(disp=0)
    return {"selection_coef_need2000": float(sel.params["need2000"]), "selection_z_need2000": float(sel.tvalues["need2000"]),
            "imr_coef": float(corr.params["imr"]), "imr_z": float(corr.tvalues["imr"]),
            "naive": {k: float(v) for k, v in naive.params.items()}, "corrected": {k: float(v) for k, v in corr.params.items() if k != "imr"},
            "_models": (naive, corr, X.columns.tolist(), bands.columns.tolist(), Xs_cols)}


_GL_X, _GL_W = np.polynomial.legendre.leggauss(24)


def bvn_cdf(h, k, rho):
    """P(X<h, Y<k) for a standard bivariate normal with correlation rho (vectorised Gauss-Legendre on Plackett's identity)."""
    h, k = np.asarray(h, float), np.asarray(k, float)
    rho = np.broadcast_to(np.asarray(rho, float), h.shape)[:, None]
    r = 0.5 * rho * (_GL_X + 1)                                    # nodes on [0, rho]
    w = 0.5 * rho * _GL_W
    s = 1 - r ** 2
    e = np.exp(-(h[:, None] ** 2 - 2 * r * h[:, None] * k[:, None] + k[:, None] ** 2) / (2 * s)) / np.sqrt(s)
    return norm.cdf(h) * norm.cdf(k) + (e * w).sum(axis=1) / (2 * np.pi)


def bivariate_selection_probit(y, s, X, Z, start_b=None, start_g=None):
    """Probit with sample selection (van de Ven and van Praag 1981) by maximum likelihood.
    s = applied, y = approved (observed only when s = 1). rho is fitted through atanh to stay in (-1, 1)."""
    from scipy.optimize import minimize
    kx, kz = X.shape[1], Z.shape[1]
    sel = s == 1
    yy = y[sel]

    def nll(t):
        b, g, rho = t[:kx], t[kx:kx + kz], np.tanh(t[-1])
        zg = Z @ g
        xb = X[sel] @ b
        ll0 = norm.logcdf(-zg[~sel]).sum()
        q = 2 * yy - 1
        p = bvn_cdf(q * xb, zg[sel], q * rho)
        return -(ll0 + np.log(np.clip(p, 1e-300, None)).sum())

    t0 = np.concatenate([start_b if start_b is not None else np.zeros(kx), start_g if start_g is not None else np.zeros(kz), [0.0]])
    opt = minimize(nll, t0, method="L-BFGS-B", options={"maxiter": 3000})
    # profile the likelihood over rho to show how well the data pin it down
    return opt, nll


def heckman_mle(d: pd.DataFrame, h2: dict) -> dict:
    naive, corr, cols, bcols, xs = h2["_models"]
    s = d[d["N22"].notna()].copy()
    Xdf = sm.add_constant(pd.concat([pd.get_dummies(s["score_band"]).astype(float).reindex(columns=bcols, fill_value=0), s[xs]], axis=1).astype(float),
                          has_constant="add")[cols]
    Zdf = Xdf.assign(need2000=s["need2000"].values)
    sel = sm.Probit(s["applied_card"].values, Zdf).fit(disp=0)
    y = s["approved"].fillna(0).values.astype(int)
    opt, nll = bivariate_selection_probit(y, s["applied_card"].values, Xdf.values, Zdf.values, naive.params[cols].values, sel.params.values)
    kx = Xdf.shape[1]
    rho = float(np.tanh(opt.x[-1]))
    prof = []
    for r in (-0.6, -0.3, 0.0, 0.3, 0.6, 0.9):
        t = opt.x.copy()
        t[-1] = np.arctanh(r)
        prof.append({"rho": r, "nll_at_fit_params": float(nll(t))})
    return {"rho": rho, "nll": float(opt.fun), "converged": bool(opt.success), "beta": dict(zip(cols, map(float, opt.x[:kx]))),
            "profile": prof, "_beta": opt.x[:kx]}


def heckman_predict(h: dict, df: pd.DataFrame, which: str = "corrected", mle: dict | None = None) -> np.ndarray:
    naive, corr, cols, bcols, xs = h["_models"]
    X = sm.add_constant(pd.concat([pd.get_dummies(df["score_band"]).astype(float).reindex(columns=bcols, fill_value=0), df[xs]], axis=1).astype(float),
                        has_constant="add")[cols]
    if which == "mle":
        return norm.cdf(X.values @ mle["_beta"])
    m = corr if which == "corrected" else naive
    b = m.params[cols].values
    return norm.cdf(X.values @ b)


# ---------------- discouraged borrowers and beliefs ----------------
def discouraged_counterfactual(d: pd.DataFrame, h: dict, mle: dict) -> dict:
    disc = d[(d.discouraged_card == 1) & d.N22.notna()]
    app = d[(d.applied_card == 1) & d.approved.notna() & d.N22.notna()]
    out = {"n_discouraged": int(len(disc)), "share_of_respondents": float(d.discouraged_card.mean())}
    for which in ("naive", "corrected", "mle"):
        p = heckman_predict(h, disc, which, mle)
        out[which] = {"mean": float(p.mean()), "share_over_50": float((p > .5).mean()), "share_over_80": float((p > .8).mean())}
    out["applicants_observed"] = float(app.approved.mean())
    out["by_band"] = (disc.assign(p=heckman_predict(h, disc, "mle", mle), p_naive=heckman_predict(h, disc, "naive")).groupby("score_band")
                      .agg(n=("p", "size"), p=("p", "mean"), p_naive=("p_naive", "mean")).reset_index().to_dict("records"))
    return out


def beliefs(d: pd.DataFrame, app_fit, iso) -> dict:
    """Stated chance of approval (N21_1) against the next observed outcome of the same person, and against the model."""
    b = d[d.belief_granted.notna()][["userid", "wave", "belief_granted"]]
    nxt = d[(d.applied_card == 1) & d.approved.notna()].drop(columns=["belief_granted"])
    m = b.merge(nxt, on="userid", suffixes=("_b", ""))
    m = m[(m.wave > m.wave_b) & (m.wave - m.wave_b <= 100)]                     # outcome reported within ~12 months later
    m = m.sort_values("wave").groupby(["userid", "wave_b"]).head(1)
    m["p_model"] = iso.predict(app_fit.predict(app_design(m)))
    bins = [0, .5, .75, .9, .99, 1.01]
    m["bbin"] = pd.cut(m.belief_granted, bins, right=False)
    tab = m.groupby("bbin", observed=True).agg(n=("approved", "size"), belief=("belief_granted", "mean"), obs=("approved", "mean"),
                                               model=("p_model", "mean")).reset_index()
    tab["bbin"] = tab.bbin.astype(str)
    # who thinks they will be turned down: belief vs model among everyone with a belief
    allb = d[d.belief_granted.notna() & d.N22.notna()].copy()
    allb["p_model"] = iso.predict(app_fit.predict(app_design(allb)))
    allb["gap"] = allb.belief_granted - allb.p_model
    allb["gq"] = pd.qcut(allb.gap.rank(method="first"), 5, labels=False)
    disc = allb.groupby("gq").agg(gap=("gap", "mean"), discouraged=("discouraged_card", "mean"), n=("gap", "size")).reset_index()
    return {"n_pairs": int(len(m)), "mean_belief": float(m.belief_granted.mean()), "mean_obs": float(m.approved.mean()),
            "mean_model": float(m.p_model.mean()), "brier_belief": float(np.mean((m.belief_granted - m.approved) ** 2)),
            "brier_model": float(np.mean((m.p_model - m.approved) ** 2)), "auc_belief": float(roc_auc_score(m.approved, m.belief_granted)),
            "auc_model": float(roc_auc_score(m.approved, m.p_model)), "table": tab.to_dict("records"), "gap_vs_discouraged": disc.to_dict("records")}
