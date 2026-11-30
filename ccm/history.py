"""Seven semesters of the CFPB Terms of Credit Card Plans survey, July 2022 to December 2025.

The catalogue changes every semester: issuers join and leave the survey and launch and close plans, so the
median APR of all plans mixes price changes with a changing mix of plans. Two readings separate them:
- the median APR of each semester's catalogue, as the calculator would see it;
- the change in APR of the same plan (same issuer and product name) from one semester to the next, chained
  from July to December 2022, which holds the mix fixed pair by pair.
FRED's average interest rate on credit card plans (all accounts, and accounts assessed interest) is set
beside them: it is what accounts pay, not what plans list, so it moves with the balances as well."""
from __future__ import annotations

import re
import unicodedata

import numpy as np
import pandas as pd

# (label, first day, last day, file name as the CFPB publishes it)
SEMESTERS = (
    ("2022-H2", "2022-07-01", "2022-12-31", "cfpb_tccp-data_2022-07-01_2022_12-31.xlsx"),
    ("2023-H1", "2023-01-01", "2023-06-30", "cfpb_tccp-data_2023-01-01_2023-06-30.xlsx"),
    ("2023-H2", "2023-07-01", "2023-12-31", "cfpb_tccp-data_2023-07-01_2023_12-31.xlsx"),
    ("2024-H1", "2024-01-01", "2024-06-30", "cfpb_tccp-data_2024-06-30.xlsx"),
    ("2024-H2", "2024-07-01", "2024-12-31", "cfpb_tccp-data_2024-12-31_uYJ9Krf.xlsx"),
    ("2025-H1", "2025-01-01", "2025-06-30", "cfpb_tccp-data_2025-06-30.xlsx"),
    ("2025-H2", "2025-07-01", "2025-12-31", "cfpb_tccp-data_2025-12-31.xlsx"),
)


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return " ".join(re.sub(r"[^a-z0-9]+", " ", s).split())


def plan_key(card: dict) -> str:
    """Issuer and product name without case, accents, marks (® ™ and the broken characters some files carry)
    or spacing, so the same plan is found again in the next semester."""
    return _norm(card["issuer"]) + " | " + _norm(card["name"])


def _first_by_key(cards: list[dict]) -> dict:
    out = {}
    for c in cards:
        out.setdefault(plan_key(c), c)
    return out


def matched_change(prev: list[dict], cur: list[dict], tier: str) -> dict:
    """APR change of the plans present in both semesters with the tier offered in both (a plan listed twice
    counts once, with its first listing)."""
    a, b = _first_by_key(prev), _first_by_key(cur)
    d = np.array([b[k]["apr"][tier] - a[k]["apr"][tier] for k in a.keys() & b.keys()
                  if a[k]["apr"][tier] is not None and b[k]["apr"][tier] is not None])
    if not d.size:
        return {"n": 0, "median": None, "mean": None, "share_up": None, "share_down": None}
    return {"n": int(d.size), "median": float(np.median(d)), "mean": float(np.mean(d)),
            "share_up": float(np.mean(d > 1e-9)), "share_down": float(np.mean(d < -1e-9))}


def chain(changes: list[float | None]) -> list[float]:
    """Cumulative sum of semester-to-semester changes, starting at zero; a missing change counts as none."""
    out, s = [], 0.0
    for i, x in enumerate(changes):
        if i and x is not None:
            s += x
        out.append(round(s, 10))
    return out


def still_offered(best_ids: list[str | None], cards: list[dict], next_cards: list[dict]) -> float:
    """Share of profiles whose best plan this semester is still in the next semester's catalogue."""
    key = {c["id"]: plan_key(c) for c in cards}
    nxt = {plan_key(c) for c in next_cards}
    best = [b for b in best_ids if b is not None]
    return float(np.mean([key[b] in nxt for b in best])) if best else float("nan")


def value_at(s: pd.Series, date: str) -> float | None:
    """Last observation of a dated series on or before the date."""
    v = s.dropna()
    v = v[v.index <= pd.Timestamp(date)]
    return float(v.iloc[-1]) if len(v) else None
