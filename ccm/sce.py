"""SCE Credit Access microdata: cleaning, the funnel by wave and the behavioural segments.

Source: Survey of Consumer Expectations, (c) 2013-2026 Federal Reserve Bank of New York.
The credit access module carries credit products, balances, applications, outcomes, discouragement,
self-reported credit score band and expectations. It has no income, age or education columns, so
none are used here.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(os.environ.get("CCM_DIR", Path.home() / "data" / "card-marketplace"))
SCORE_BANDS = {1: "<620", 2: "620-679", 3: "680-719", 4: "720-760", 5: ">760", 6: "don't know"}


def load(path: Path | None = None) -> pd.DataFrame:
    """Read the microdata (parquet cache, or the FRBNY xlsx) and add the derived columns."""
    p = Path(path) if path else DATA / "sce_micro.parquet"
    if p.suffix == ".xlsx":
        d = pd.read_excel(p, sheet_name="Data", header=1)
    else:
        d = pd.read_parquet(p)
    return derive(d)


def derive(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["wave"] = d["date"].astype(int)
    d["year"] = d["wave"] // 100
    apps = [f"N4_{i}" for i in range(1, 8)]
    d["applied_any"] = d[apps].fillna(0).max(axis=1).astype(int)
    d["applied_card"] = (d["N4_1"] == 1).astype(int)
    # an outcome counts only for card applicants (3 of 39,025 rows report an outcome without an application)
    has_out = d["N9_1"].notna() & (d["applied_card"] == 1)
    d["approved"] = d["N9_1"].isin([1, 2]).astype(float).where(has_out)
    d["approved_full"] = (d["N9_1"] == 1).astype(float).where(has_out)
    d["rejected"] = (d["N9_1"] == 3).astype(float).where(has_out)
    # discouraged from a card: did not apply for a card because they thought they would be turned down
    d["discouraged_card"] = ((d["N6_1"] == 1) | (d["N7_1"] == 1)).astype(int)
    disc_any = d[[f"N6_{i}" for i in range(1, 8)] + [f"N7_{i}" for i in (1, 2, 3, 5, 6, 7)]].fillna(0).max(axis=1)
    d["discouraged_any"] = ((disc_any == 1) | (d["N5_5"] == 1)).astype(int)
    d["need_credit"] = ((d["applied_any"] == 1) | (d["discouraged_any"] == 1)).astype(int)
    d["score_band"] = d["N22"].map(SCORE_BANDS).fillna("missing")
    d["n_other_apps"] = d[[f"N4_{i}" for i in range(2, 8)]].fillna(0).sum(axis=1)
    d["card_balance"] = d["N2_1"].where(d["N1_1"] == 1, 0.0)
    d["log_balance"] = np.log1p(d["card_balance"].fillna(d["card_balance"].median()).clip(0, 200_000))
    d["limit_req"] = d["N8_1"]
    d["log_limit_req"] = np.log1p(d["N8_1"].fillna(d["N8_1"].median()).clip(0, 100_000))
    for c in ("N1_1", "N1_2", "N1_3", "N1_5", "N3", "N15", "N14_2", "N14_4"):
        d[c + "_f"] = d[c].fillna(0)
    d["need2000"] = d["N24"].fillna(d["N24"].median()) / 100
    d["able2000"] = d["N25"].fillna(d["N25"].median()) / 100
    d["checked_recent"] = d["N23"].isin([1, 2]).astype(int)
    d["belief_granted"] = d["N21_1"] / 100
    return d


def _w(g: pd.DataFrame, col: str, mask=None) -> float:
    g = g if mask is None else g[mask]
    w = g["weight"].fillna(1.0)
    x = g[col]
    ok = x.notna()
    return float((x[ok] * w[ok]).sum() / w[ok].sum()) if ok.any() else float("nan")


def funnel_by_wave(d: pd.DataFrame) -> pd.DataFrame:
    """Survey-weighted funnel per wave: need credit, card application, approval, rejection, discouragement."""
    rows = []
    for wave, g in d.groupby("wave"):
        app = g["applied_card"] == 1
        rows.append({
            "wave": int(wave), "n": len(g), "n_apps": int(app.sum()),
            "need_credit": _w(g, "need_credit"),
            "applied_card": _w(g, "applied_card"),
            "approval_rate": _w(g, "approved", app),
            "rejection_rate": _w(g, "rejected", app),
            "discouraged_card": _w(g, "discouraged_card"),
        })
    f = pd.DataFrame(rows)
    # north star: approved card applications per consumer who needs credit
    approved_per = []
    for wave, g in d.groupby("wave"):
        w = g["weight"].fillna(1.0)
        appr = (g["approved"].fillna(0) * w).sum()
        need = (g["need_credit"] * w).sum()
        approved_per.append(appr / need)
    f["north_star"] = approved_per
    return f


def funnel_by_band(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for band, g in d.groupby("score_band"):
        app = g["applied_card"] == 1
        rows.append({"band": band, "n": len(g), "n_apps": int(app.sum()),
                     "applied_card": _w(g, "applied_card"), "approval_rate": _w(g, "approved", app),
                     "discouraged_card": _w(g, "discouraged_card"), "need_credit": _w(g, "need_credit")})
    order = list(SCORE_BANDS.values()) + ["missing"]
    return pd.DataFrame(rows).set_index("band").loc[[b for b in order if b in set(r["band"] for r in rows)]].reset_index()


# ---- behavioural segments: a Bernoulli latent class model fitted by EM ----
SEG_COLS = ["has_card", "maxed", "late30", "applied_card", "discouraged_any", "prime", "fragile", "checked_recent"]


def segment_matrix(d: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "has_card": d["N1_1_f"], "maxed": d["N3_f"], "late30": d["N15_f"], "applied_card": d["applied_card"],
        "discouraged_any": d["discouraged_any"], "prime": d["N22"].isin([4, 5]).astype(int),
        "fragile": (d["N25"] < 50).astype(int), "checked_recent": d["checked_recent"],
    }).astype(float)


def latent_classes(X: np.ndarray, k: int, seed: int = 0, iters: int = 300, restarts: int = 5):
    """Mixture of independent Bernoullis. Returns (weights, item probabilities, posteriors, log-likelihood)."""
    best = None
    rng = np.random.default_rng(seed)
    n, p = X.shape
    for _ in range(restarts):
        pi = np.full(k, 1 / k)
        th = rng.uniform(0.2, 0.8, (k, p))
        ll_old = -np.inf
        for _ in range(iters):
            lt = np.log(th + 1e-12)
            l1 = np.log(1 - th + 1e-12)
            lp = X @ lt.T + (1 - X) @ l1.T + np.log(pi)
            m = lp.max(axis=1, keepdims=True)
            ll = float((m[:, 0] + np.log(np.exp(lp - m).sum(axis=1))).sum())
            r = np.exp(lp - m)
            r /= r.sum(axis=1, keepdims=True)
            pi = r.mean(axis=0)
            th = (r.T @ X + 1) / (r.sum(axis=0)[:, None] + 2)
            if ll - ll_old < 1e-6:
                break
            ll_old = ll
        if best is None or ll > best[3]:
            best = (pi, th, r, ll)
    return best


def bic(ll: float, k: int, p: int, n: int) -> float:
    return -2 * ll + (k - 1 + k * p) * np.log(n)


def name_segment(theta: dict) -> str:
    """Name a class from its item probabilities (the rule is written down so it is reproducible)."""
    if theta["late30"] > 0.3 or (theta["maxed"] > 0.5 and theta["fragile"] > 0.5):
        return "Stretched"
    if theta["discouraged_any"] > 0.4:
        return "Discouraged"
    if theta["applied_card"] > 0.4:
        return "Active shoppers"
    if theta["has_card"] < 0.5:
        return "Thin file"
    return "Settled prime" if theta["prime"] > 0.7 else "Settled"
