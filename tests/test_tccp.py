import numpy as np
import pandas as pd

from ccm import tccp

ALL = "No credit score; Credit score 619 or less; Credit scores from 620 to 719; Credit score of 720 or greater"


def row(**kw):
    base = {
        "Institution Name": "Bank A", "Issued by Top 25 Institution": True, "Product Name": "Card",
        "Availability of Credit Card Plan": "National", "Secured Card": "No", "Targeted Credit Tiers": ALL,
        "Purchase APR Offered?": "Yes", "Purchase APR Vary by Credit Tier": "No",
        "Purchase APR no score": np.nan, "Purchase APR poor": np.nan, "Purchase APR good": np.nan, "Purchase APR great": np.nan,
        "Purchase APR median": 0.24, "Purchase APR max": 0.29,
        "Introductory APR Offered?": "No", "Intro APR median": np.nan, "Median Length of Introductory APR": np.nan,
        "Balance Transfer Offered?": "No", "Transfer APR median": np.nan, "Median Length of Balance Transfer APR": np.nan,
        "Balance Transfer Fee (%)": np.nan, "Minimum Balance Transfer Fee Amount": np.nan,
        "Annual Fee": np.nan, "Monthly Fee": np.nan, "Rewards": np.nan,
    }
    base.update(kw)
    return base


def cards(*rows):
    return tccp.to_cards(pd.DataFrame(list(rows)))["cards"]


def test_keeps_only_national_consumer_plans_with_a_purchase_apr():
    out = tccp.to_cards(pd.DataFrame([
        row(), row(**{"Availability of Credit Card Plan": "Regional"}), row(**{"Product Name": "Business Rewards"}),
        row(**{"Purchase APR median": np.nan, "Purchase APR Offered?": "No"}),
    ]))
    assert len(out["cards"]) == 1
    assert out["excluded"] == {"not_national": 1, "business": 1, "no_purchase_apr": 1}


def test_plans_that_require_membership_or_another_condition_are_dropped():
    out = tccp.to_cards(pd.DataFrame([row(), row(**{"Requirements for Opening": "Yes"}), row(**{"Requirements for Opening": "No"})]))
    assert len(out["cards"]) == 2 and out["excluded"] == {"opening_requirement": 1}


def test_flat_apr_applies_to_every_targeted_tier():
    c = cards(row())[0]
    assert c["apr"] == {"none": 0.24, "poor": 0.24, "good": 0.24, "great": 0.24}


def test_tier_apr_and_the_9_99_code_means_not_offered():
    c = cards(row(**{"Purchase APR Vary by Credit Tier": "Yes", "Purchase APR no score": 9.99, "Purchase APR poor": 9.99,
                     "Purchase APR good": 0.27, "Purchase APR great": 0.21}))[0]
    assert c["apr"] == {"none": None, "poor": None, "good": 0.27, "great": 0.21}


def test_tier_outside_the_targeted_tiers_is_not_offered():
    c = cards(row(**{"Targeted Credit Tiers": "Credit score of 720 or greater"}))[0]
    assert c["apr"] == {"none": None, "poor": None, "good": None, "great": 0.24}


def test_varying_apr_with_a_missing_tier_takes_the_maximum():
    c = cards(row(**{"Purchase APR Vary by Credit Tier": "Yes", "Purchase APR good": 0.25, "Purchase APR great": 0.2}))[0]
    assert c["apr"]["poor"] == 0.29 and c["apr"]["good"] == 0.25


def test_fees_intro_transfer_and_rewards():
    c = cards(row(**{"Annual Fee": np.nan, "Monthly Fee": 8.25, "Introductory APR Offered?": "Yes", "Intro APR median": 0.0,
                     "Median Length of Introductory APR": 15.0, "Balance Transfer Offered?": "Yes", "Transfer APR median": 0.0,
                     "Median Length of Balance Transfer APR": 999.0, "Balance Transfer Fee (%)": 0.05,
                     "Minimum Balance Transfer Fee Amount": 5.0, "Rewards": "Cashback rewards; Travel-related rewards"}))[0]
    assert abs(c["annual_fee"] - 99.0) < 1e-9
    assert c["intro_apr"] == 0.0 and c["intro_months"] == 15
    assert c["bt_apr"] == 0.0 and c["bt_months"] == 24 and c["bt_fee"] == 0.05 and c["bt_fee_min"] == 5.0
    assert c["rewards"] == ["cashback", "travel"]


def test_no_intro_or_transfer_gives_zero_months():
    c = cards(row())[0]
    assert c["intro_months"] == 0 and c["bt_months"] == 0 and c["annual_fee"] == 0 and c["rewards"] == []
