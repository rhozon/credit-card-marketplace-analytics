from ccm import recommend


def test_value_and_ev():
    card = {"reward_rate": 0.02, "annual_fee": 95, "apr_min": 0.20, "apr_max": 0.30, "intro_months": 0}
    v = recommend.annual_value(card, "680-719", 1000, 2000)
    assert abs(v["apr"] - 0.25) < 1e-12
    assert abs(v["value"] - (240 - 95 - 500)) < 1e-9
    assert abs(recommend.expected_value(100, 0.8, 25) - 75) < 1e-12


def test_intro_apr_cuts_interest():
    card = {"reward_rate": 0, "annual_fee": 0, "apr_min": 0.2, "apr_max": 0.2, "intro_months": 15, "bt_fee": 0.03}
    v = recommend.annual_value(card, ">760", 0, 1000)
    assert v["interest"] == 0 and abs(v["value"] + 30) < 1e-9


def test_regret_is_never_negative():
    cards = recommend.catalog()
    profiles = [{"band": "720-760", "spend": 1000, "revolving": 0, "p": 0.9}, {"band": "<620", "spend": 500, "revolving": 3000, "p": 0.4}]
    r = recommend.regret_study(profiles, cards)
    assert all(r[k]["mean_regret"] >= 0 for k in ("lowest_apr", "highest_reward", "value_ignoring_approval"))
