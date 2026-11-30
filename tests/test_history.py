import pandas as pd

from ccm import history


def card(issuer, name, great=None, good=None, poor=None):
    return {"issuer": issuer, "name": name, "apr": {"none": None, "poor": poor, "good": good, "great": great}}


def test_plan_key_ignores_case_marks_and_spacing():
    a = card("Comenity Bank", "Bread Rewards� American Express�")
    b = card("COMENITY BANK", "Bread  Rewards® American Express")
    assert history.plan_key(a) == history.plan_key(b)
    assert history.plan_key(a) != history.plan_key(card("Other Bank", "Bread Rewards American Express"))


def test_matched_change_compares_only_plans_in_both_semesters():
    prev = [card("A", "One", great=0.20), card("B", "Two", great=0.25), card("C", "Gone", great=0.10)]
    cur = [card("A", "One", great=0.22), card("B", "Two", great=0.25), card("D", "New", great=0.40)]
    m = history.matched_change(prev, cur, "great")
    assert m["n"] == 2 and abs(m["median"] - 0.01) < 1e-12 and abs(m["mean"] - 0.01) < 1e-12
    assert m["share_up"] == 0.5 and m["share_down"] == 0.0


def test_matched_change_skips_a_tier_not_offered_in_either_semester():
    prev = [card("A", "One", great=0.20, poor=None), card("B", "Two", great=0.25, poor=0.30)]
    cur = [card("A", "One", great=0.21, poor=0.28), card("B", "Two", great=0.25, poor=0.31)]
    assert history.matched_change(prev, cur, "poor")["n"] == 1


def test_duplicate_listings_of_a_plan_count_once():
    prev = [card("A", "One", great=0.20), card("A", "One", great=0.20)]
    cur = [card("A", "One", great=0.21)]
    assert history.matched_change(prev, cur, "great")["n"] == 1


def test_chain_adds_the_changes_from_zero():
    assert history.chain([None, 0.01, -0.004, None]) == [0.0, 0.01, 0.006, 0.006]


def test_share_of_best_plans_still_offered_next_semester():
    prev = [{"id": "c0", "issuer": "A", "name": "One"}, {"id": "c1", "issuer": "B", "name": "Two"}]
    nxt = [{"id": "c9", "issuer": "A", "name": "One"}]
    assert history.still_offered(["c0", "c0", "c1", None], prev, nxt) == 2 / 3


def test_series_value_is_the_last_observation_on_or_before_the_date():
    s = pd.Series([20.0, None, 21.0], index=pd.to_datetime(["2025-05-01", "2025-06-01", "2025-08-01"]))
    assert history.value_at(s, "2025-06-30") == 20.0 and history.value_at(s, "2025-12-31") == 21.0
