"""Real card terms from the CFPB Terms of Credit Card Plans (TCCP) survey.

Issuers report the terms of their consumer card plans every six months; the file for July to December 2025
lists 663 plans. Only plans available nationally and open to anyone are kept: state and regional plans need
a residence, and plans with "requirements for opening" need a membership, an employer or professional
affiliation or another condition the profile does not carry. Business cards are dropped, and so are plans
without a purchase APR. Each plan becomes a card with an APR per credit tier, the annual fee, the introductory purchase rate,
the balance transfer offer and the kinds of rewards. The survey reports which kinds of rewards a card
pays, not how much, so the reward rate is an assumption made in recommend.py, not a field read here.

Rules for the APR of a tier (no score, 619 or less, 620 to 719, 720 or more):
- a tier the plan does not target is not offered (None);
- if the APR does not vary by tier, every targeted tier gets the median APR;
- if it varies, the tier's own APR is used; the code 9.99 (999%) that some issuers enter for a tier
  means the tier is not offered; a tier with no value takes the plan's maximum APR (the conservative end).
Introductory and transfer periods are capped at 24 months (one issuer enters 999 months)."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

TIERS = ("none", "poor", "good", "great")
TIER_COL = {"none": "no score", "poor": "poor", "good": "good", "great": "great"}
# the label of a tier changed in 2023 ("Poor or fair credit (credit score 619 or less)" became
# "Credit score 619 or less"), so a tier is recognised by the words both versions share
TIER_KEY = (("no credit score", "none"), ("619 or less", "poor"), ("620 to 719", "good"), ("720 or greater", "great"))
REWARD_LABEL = {"Cashback rewards": "cashback", "Travel-related rewards": "travel", "Other rewards": "other"}
FILE = "cfpb_tccp-data_2025-12-31.xlsx"
PERIOD = "2025-07-01 to 2025-12-31"

# July to December 2022 used other names: the purchase, intro, transfer and cash advance blocks
# repeat the same headers, which pandas suffixes .1, .2 and .3
_OLD_FIELD = {"Poor or Fair Credit": "poor", "Good Credit": "good", "Great Credit": "great",
              "Minimum APR": "min", "Median APR": "median", "Maximum APR": "max"}
_OLD_BLOCK = {"": "Purchase APR", ".1": "Intro APR", ".2": "Transfer APR", ".3": "Advance APR"}


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Rename the 2022 layout to the current one; any other layout is returned as is."""
    if "Median APR" not in df.columns:
        return df
    ren = {f"{old}{suf}": f"{block} {new}" for old, new in _OLD_FIELD.items() for suf, block in _OLD_BLOCK.items()}
    return df.rename(columns={c: ren[c] for c in df.columns if c in ren})


def load(path: str | Path) -> pd.DataFrame:
    """The survey sheet: nine lines of title and period, the header on line ten."""
    df = pd.read_excel(path, header=9)
    return normalize(df.loc[:, [c for c in df.columns if not str(c).startswith("Unnamed")]])


def _tier(label: str) -> str | None:
    s = label.strip().lower()
    return next((t for key, t in TIER_KEY if key in s), None)


def _num(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(v) else v


def _rate(x) -> float | None:
    """A rate as a fraction; values above 1 are codes (9.99), not rates."""
    v = _num(x)
    return round(v, 6) if v is not None and 0 <= v <= 1 else None


def _yes(x) -> bool:
    return str(x).strip().lower() in ("yes", "true")


def _months(x) -> int:
    v = _num(x)
    return int(min(v, 24)) if v is not None and v > 0 else 0


def tier_aprs(r) -> dict:
    targeted = {_tier(t) for t in str(r.get("Targeted Credit Tiers", "")).split(";")} - {None}
    median, vmax = _rate(r.get("Purchase APR median")), _rate(r.get("Purchase APR max"))
    raw = {t: _num(r.get(f"Purchase APR {TIER_COL[t]}")) for t in TIERS}
    # in 2022 the "vary" field is often blank or "No" while the tier APRs differ: without a median,
    # the tier APRs are the information there is
    vary = _yes(r.get("Purchase APR Vary by Credit Tier")) or (median is None and any(v is not None for v in raw.values()))
    out = {}
    for t in TIERS:
        if t not in targeted:
            out[t] = None
        elif not vary:
            out[t] = median
        else:
            out[t] = (vmax if vmax is not None else median) if raw[t] is None else _rate(raw[t])
    return out


def to_cards(df: pd.DataFrame) -> dict:
    cards, excluded = [], Counter()
    for i, r in enumerate(df.to_dict("records")):
        if r.get("Availability of Credit Card Plan") != "National":
            excluded["not_national"] += 1
            continue
        if _yes(r.get("Requirements for Opening")):
            excluded["opening_requirement"] += 1
            continue
        name = " ".join(str(r.get("Product Name", "")).split())
        if any(w in name.lower() for w in ("business", "commercial", "corporate")):
            excluded["business"] += 1
            continue
        # until June 2024 the median is blank when the APR varies by tier, so any purchase APR counts
        if str(r.get("Purchase APR Offered?", "")).strip().lower() == "no" or all(
                _rate(r.get(f"Purchase APR {k}")) is None for k in ("median", "max", *TIER_COL.values())):
            excluded["no_purchase_apr"] += 1
            continue
        apr = tier_aprs(r)
        if all(v is None for v in apr.values()):
            excluded["no_tier"] += 1
            continue
        fee = _num(r.get("Annual Fee"))
        if fee is None:
            m = _num(r.get("Monthly Fee"))
            fee = 12 * m if m is not None else 0.0
        intro = _yes(r.get("Introductory APR Offered?")) and _rate(r.get("Intro APR median")) is not None
        bt = _yes(r.get("Balance Transfer Offered?")) and _rate(r.get("Transfer APR median")) is not None
        cards.append({
            "id": f"c{i}",
            "issuer": " ".join(str(r.get("Institution Name", "")).split()),
            "name": name,
            "top25": _yes(r.get("Issued by Top 25 Institution")),
            "secured": _yes(r.get("Secured Card")),
            "apr": apr,
            "annual_fee": round(float(fee), 2),
            "intro_apr": _rate(r.get("Intro APR median")) if intro else None,
            "intro_months": _months(r.get("Median Length of Introductory APR")) if intro else 0,
            "bt_apr": _rate(r.get("Transfer APR median")) if bt else None,
            "bt_months": _months(r.get("Median Length of Balance Transfer APR")) if bt else 0,
            "bt_fee": (_rate(r.get("Balance Transfer Fee (%)")) or 0.0) if bt else 0.0,
            "bt_fee_min": (_num(r.get("Minimum Balance Transfer Fee Amount")) or 0.0) if bt else 0.0,
            "rewards": [REWARD_LABEL[x.strip()] for x in str(r.get("Rewards") or "").split(";") if x.strip() in REWARD_LABEL],
        })
    return {"cards": cards, "excluded": dict(excluded), "n_plans": len(df)}


def summary(cards: list[dict]) -> dict:
    """What the catalogue looks like, per credit tier."""
    out = {"n_cards": len(cards), "n_issuers": len({c["issuer"] for c in cards}),
           "share_top25": float(np.mean([c["top25"] for c in cards])),
           "share_fee": float(np.mean([c["annual_fee"] > 0 for c in cards])),
           "share_rewards": float(np.mean([bool(c["rewards"]) for c in cards])),
           "share_intro": float(np.mean([c["intro_months"] > 0 for c in cards])),
           "share_bt": float(np.mean([c["bt_months"] > 0 for c in cards])),
           "share_secured": float(np.mean([c["secured"] for c in cards])), "tiers": {}}
    for t in TIERS:
        a = np.array([c["apr"][t] for c in cards if c["apr"][t] is not None])
        out["tiers"][t] = {"n": int(a.size), "apr_median": float(np.median(a)) if a.size else None,
                           "apr_p10": float(np.quantile(a, 0.1)) if a.size else None, "apr_p90": float(np.quantile(a, 0.9)) if a.size else None}
    return out
