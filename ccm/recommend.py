"""Card recommendation by expected value, weighted by the chance of approval.

The cards are real plans from the CFPB Terms of Credit Card Plans survey (ccm/tccp.py): APR by credit
tier, annual fee, introductory purchase rate and balance transfer offer as the issuers reported them for
July to December 2025. Two things are assumptions, written down here and editable on the page:
- the survey says which kinds of rewards a card pays, not how much, so every card that pays rewards is
  given the same rate (REWARD_RATE, 1% of spend by default);
- the self-reported score bands of the New York Fed survey are mapped to the CFPB tiers (TIER_OF); people
  who do not know their score are put in the middle tier.

Approval odds come from the SCE model and are for a generic card application (the survey does not say
which card was requested), so the same chance applies to every card for a given profile."""
from __future__ import annotations

from collections import Counter

import numpy as np

TIER_OF = {">760": "great", "720-760": "great", "680-719": "good", "620-679": "good", "<620": "poor", "don't know": "good"}
REWARD_RATE = 0.01


def tier(band: str) -> str:
    return TIER_OF.get(band, "good")


def card_apr(card: dict, band: str) -> float | None:
    return card["apr"].get(tier(band))


def revolving_cost(card: dict, apr: float, revolving: float) -> tuple[float, float]:
    """First-year interest and transfer fee on a balance carried all year. The balance is either revolved
    on purchase terms (with the introductory purchase rate, if any) or moved with the balance transfer
    offer, whichever costs less."""
    m = min(card.get("intro_months") or 0, 12)
    ia = card["intro_apr"] if card.get("intro_apr") is not None else apr
    purchase = revolving * (ia * m + apr * (12 - m)) / 12
    if card.get("bt_apr") is not None and card.get("bt_months", 0) > 0 and revolving > 0:
        mb = min(card["bt_months"], 12)
        fee = max(card.get("bt_fee", 0.0) * revolving, card.get("bt_fee_min", 0.0))
        transfer = revolving * (card["bt_apr"] * mb + apr * (12 - mb)) / 12
        if transfer + fee < purchase:
            return transfer, fee
    return purchase, 0.0


def annual_value(card: dict, band: str, monthly_spend: float, revolving: float, reward_rate: float = REWARD_RATE) -> dict:
    """First-year value in dollars: rewards minus annual fee minus interest and transfer fee."""
    apr = card_apr(card, band)
    rewards = reward_rate * 12 * monthly_spend if card["rewards"] else 0.0
    interest, bt = revolving_cost(card, apr, revolving)
    v = rewards - card["annual_fee"] - interest - bt
    return {"rewards": rewards, "fee": card["annual_fee"], "interest": interest, "bt_fee": bt, "apr": apr, "value": v}


def expected_value(value: float, p_approve: float, denial_cost: float) -> float:
    return p_approve * value - (1 - p_approve) * denial_cost


def eligible(cards: list[dict], band: str) -> list[dict]:
    """Cards whose issuer offers the plan to the profile's credit tier."""
    return [c for c in cards if card_apr(c, band) is not None]


def rank(cards, band, monthly_spend, revolving, p_approve, denial_cost=25.0, reward_rate=REWARD_RATE) -> list[dict]:
    out = []
    for c in eligible(cards, band):
        v = annual_value(c, band, monthly_spend, revolving, reward_rate)
        out.append({"id": c["id"], **v, "p": p_approve, "ev": expected_value(v["value"], p_approve, denial_cost)})
    return sorted(out, key=lambda r: (-r["ev"], r["apr"], r["fee"]))   # ties: the lower APR, then the lower fee


def apply_or_not(best_ev: float) -> bool:
    """Showing a card is worth it only if its expected value beats not applying (zero)."""
    return best_ev > 0


# simple ranking rules a comparison page could use instead of the expected value
RULES = {
    "lowest_apr": lambda cs, pr, vals: min(cs, key=lambda c: (card_apr(c, pr["band"]), c["annual_fee"])),
    "rewards_lowest_fee": lambda cs, pr, vals: min(cs, key=lambda c: (not c["rewards"], c["annual_fee"], card_apr(c, pr["band"]))),
    "value_ignoring_approval": lambda cs, pr, vals: max(cs, key=lambda c: vals[c["id"]]),
}


def regret_study(profiles, cards, denial_cost=25.0, reward_rate=REWARD_RATE, keep_best=False) -> dict:
    """For profiles drawn from the survey, the value each simple ranking rule leaves on the table against the
    expected-value ranking (where not applying is an option worth zero), under the same model and terms.
    It measures the cost of ignoring parts of the problem, not an online result. With keep_best, "best"
    lists each profile's best plan id (None: better not to apply), for profiles with an eligible card."""
    reg = {k: [] for k in RULES}
    neg = {k: 0 for k in RULES}
    best_card, skipped = [], 0
    for pr in profiles:
        cs = eligible(cards, pr["band"])
        if not cs:
            skipped += 1
            continue
        vals = {c["id"]: annual_value(c, pr["band"], pr["spend"], pr["revolving"], reward_rate)["value"] for c in cs}
        evs = {k: expected_value(v, pr["p"], denial_cost) for k, v in vals.items()}
        top = min(cs, key=lambda c: (-evs[c["id"]], card_apr(c, pr["band"]), c["annual_fee"]))["id"]   # same order as rank()
        best = max(evs[top], 0.0)
        best_card.append(top if evs[top] > 0 else None)
        for k, f in RULES.items():
            ev = evs[f(cs, pr, vals)["id"]]
            reg[k].append(best - ev)
            neg[k] += ev < 0
    n = len(reg["lowest_apr"])
    out = {k: {"mean_regret": float(np.mean(v)), "p90_regret": float(np.quantile(v, 0.9)), "share_negative_ev": neg[k] / n}
           for k, v in reg.items()}
    out |= {"n_profiles": n, "n_no_eligible_card": skipped, "denial_cost": denial_cost, "reward_rate": reward_rate,
            "share_not_apply": float(np.mean([b is None for b in best_card])),
            "n_distinct_best_cards": len({b for b in best_card if b is not None}),
            "top_best": Counter(b for b in best_card if b is not None).most_common(10)}
    if keep_best:
        out["best"] = best_card
    return out
