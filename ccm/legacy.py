"""The CFPB's earlier credit card survey, January 1990 to July 2022 (Form 2572, data.consumerfinance.gov).

Each sampled institution reported one plan, the one with the most cards outstanding, with a single APR
(no credit tiers), whether it is fixed or variable, the annual fee, the late fee (from 2012) and the
grace period. That is a different design from the survey since July 2022 (all plans of the 25 largest
issuers and at least 125 others, APR by credit tier), so the two are read side by side and not chained:
only 30 of the 146 plans of July 2022 appear by name in the new survey, and their APRs are measured
differently.

One correction to the source: in the January 2018 batch the annual fee and grace period columns are
swapped (the "annual fee" column holds 25, 21, 30, 23, the grace periods of July 2017, and the "grace
period" column holds mostly 0 and a few 75), so they are swapped back. The survey was suspended from
July 2000 to January 2001, and July 2020 has 30 plans (the CFPB's COVID-19 flexibility)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .history import _norm

FILE = "tccp-legacy/tccp_1990-2022.csv"
SWAPPED_FEE_GRACE = ("2018-01-31",)


def load(path: str | Path) -> pd.DataFrame:
    raw = pd.read_csv(path)
    d = pd.DataFrame({
        "date": pd.to_datetime(raw["Agreement Date"]),
        "institution": raw["Institution Name"].astype(str),
        "plan": raw["Plan Name"].astype(str),
        "apr": pd.to_numeric(raw["APR"], errors="coerce") / 100,
        "variable": raw["Index"].astype(str).str.strip().str.upper() == "V",
        "fixed": raw["Index"].astype(str).str.strip().str.upper() == "F",
        "annual_fee": pd.to_numeric(raw["Annual Fee"], errors="coerce"),
        "late_fee": pd.to_numeric(raw["Late Fee"], errors="coerce"),
        "grace": pd.to_numeric(raw["Grace Period"], errors="coerce"),
    })
    bad = d["date"].isin(pd.to_datetime(list(SWAPPED_FEE_GRACE)))
    d.loc[bad, ["annual_fee", "grace"]] = d.loc[bad, ["grace", "annual_fee"]].to_numpy()
    d["label"] = d["date"].dt.strftime("%Y-%m")
    d["key"] = [_norm(i) + " | " + _norm(p) for i, p in zip(d["institution"], d["plan"])]
    return d.sort_values("date", kind="stable").reset_index(drop=True)


def _med(s: pd.Series) -> float | None:
    s = s.dropna()
    return float(s.median()) if len(s) else None


def by_semester(d: pd.DataFrame) -> list[dict]:
    out = []
    for label, g in d.groupby("label", sort=True):
        a = g["apr"].dropna()
        out.append({"label": label, "date": str(g["date"].iloc[0].date()), "n_plans": int(len(g)),
                    "n_institutions": int(g["institution"].nunique()),
                    "apr_median": float(a.median()) if len(a) else None,
                    "apr_p10": float(a.quantile(0.1)) if len(a) else None, "apr_p90": float(a.quantile(0.9)) if len(a) else None,
                    "share_variable": float(g["variable"].mean()),
                    "share_annual_fee": float((g["annual_fee"].fillna(0) > 0).mean()),
                    "late_fee_median": _med(g["late_fee"]), "grace_median": _med(g["grace"])})
    return out


def same_plan(d: pd.DataFrame) -> dict:
    """Same institution and plan name in consecutive survey dates, and the same rate type in both: the share
    of these pairs whose APR changed, for variable and for fixed rates (a plan listed twice counts once)."""
    dates = sorted(d["date"].unique())
    cnt = {"variable": [0, 0], "fixed": [0, 0]}
    for a, b in zip(dates[:-1], dates[1:]):
        A = d[d["date"] == a].drop_duplicates("key").set_index("key")
        B = d[d["date"] == b].drop_duplicates("key").set_index("key")
        for k in A.index.intersection(B.index):
            for t in ("variable", "fixed"):
                if A.at[k, t] and B.at[k, t] and pd.notna(A.at[k, "apr"]) and pd.notna(B.at[k, "apr"]):
                    cnt[t][0] += 1
                    cnt[t][1] += abs(B.at[k, "apr"] - A.at[k, "apr"]) > 1e-9
    return {t: {"pairs": n, "share_changed": (float(c / n) if n else None)} for t, (n, c) in cnt.items()}
