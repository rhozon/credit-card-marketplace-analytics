"""Card recommendation by expected value, weighted by the chance of approval.

The catalogue in catalog_example.json holds example card types with example terms that a visitor can
edit; it is not a list of real products. The CFPB Terms of Credit Card Plans files (the planned source
for real terms) refused automated download on the day this was built; drop the semester files in the
data folder and map them with the same fields to rank real plans.

Approval odds come from the SCE model and are for a generic card application (the survey does not say
which card was requested), so the same chance applies to every card for a given profile."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

CATALOG = Path(__file__).with_name("catalog_example.json")
# where in a card's APR range a profile lands, by self-reported score band (an assumption, written down)
APR_POSITION = {">760": 0.0, "720-760": 0.25, "680-719": 0.5, "620-679": 0.75, "<620": 1.0, "don't know": 0.75}


def catalog() -> list[dict]:
    return json.loads(CATALOG.read_text())["cards"]


def card_apr(card: dict, band: str) -> float:
    lo, hi = card["apr_min"], card["apr_max"]
    return lo + APR_POSITION.get(band, 0.75) * (hi - lo)


def annual_value(card: dict, band: str, monthly_spend: float, revolving: float) -> dict:
    """First-year value in dollars: rewards minus annual fee minus interest on the revolving balance."""
    rewards = card["reward_rate"] * 12 * monthly_spend
    apr = card_apr(card, band)
    intro = min(card.get("intro_months", 0), 12)
    interest = apr * revolving * (12 - intro) / 12
    bt_fee = card.get("bt_fee", 0.0) * revolving if intro > 0 else 0.0
    v = rewards - card["annual_fee"] - interest - bt_fee
    return {"rewards": rewards, "fee": card["annual_fee"], "interest": interest, "bt_fee": bt_fee, "apr": apr, "value": v}


def expected_value(value: float, p_approve: float, denial_cost: float) -> float:
    return p_approve * value - (1 - p_approve) * denial_cost


def rank(cards, band, monthly_spend, revolving, p_approve, denial_cost=25.0) -> list[dict]:
    out = []
    for c in cards:
        v = annual_value(c, band, monthly_spend, revolving)
        out.append({"id": c["id"], **v, "p": p_approve, "ev": expected_value(v["value"], p_approve, denial_cost)})
    return sorted(out, key=lambda r: -r["ev"])


def apply_or_not(best_ev: float) -> bool:
    """Showing a card is worth it only if its expected value beats not applying (zero)."""
    return best_ev > 0


def regret_study(profiles, cards, denial_cost=25.0) -> dict:
    """For profiles drawn from the survey, the value each simple ranking rule leaves on the table against the
    expected-value ranking, under the same model and terms. It measures the cost of ignoring parts of the
    problem, not an online result."""
    rules = {
        "lowest_apr": lambda c, pr: -card_apr(c, pr["band"]),
        "highest_reward": lambda c, pr: c["reward_rate"],
        "value_ignoring_approval": lambda c, pr: annual_value(c, pr["band"], pr["spend"], pr["revolving"])["value"],
    }
    reg = {k: [] for k in rules}
    apply_wrong = {k: 0 for k in rules}
    for pr in profiles:
        evs = {c["id"]: expected_value(annual_value(c, pr["band"], pr["spend"], pr["revolving"])["value"], pr["p"], denial_cost) for c in cards}
        best = max(max(evs.values()), 0.0)                 # not applying is an option worth zero
        for k, f in rules.items():
            pick = max(cards, key=lambda c: f(c, pr))
            ev = evs[pick["id"]]
            reg[k].append(best - ev)
            apply_wrong[k] += ev < 0
    n = len(profiles)
    return {k: {"mean_regret": float(np.mean(v)), "p90_regret": float(np.quantile(v, 0.9)), "share_negative_ev": apply_wrong[k] / n}
            for k, v in reg.items()} | {"n_profiles": n, "denial_cost": denial_cost}
