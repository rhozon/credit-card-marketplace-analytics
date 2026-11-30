from ccm import recommend

FLAT = {"none": 0.24, "poor": 0.24, "good": 0.24, "great": 0.24}


def card(**kw):
    c = {"id": "x", "issuer": "Bank", "name": "Card", "apr": dict(FLAT), "annual_fee": 0.0, "intro_apr": None, "intro_months": 0,
         "bt_apr": None, "bt_months": 0, "bt_fee": 0.0, "bt_fee_min": 0.0, "rewards": [], "secured": False}
    c.update(kw)
    return c


def test_band_to_tier():
    assert recommend.tier(">760") == "great" and recommend.tier("720-760") == "great"
    assert recommend.tier("680-719") == "good" and recommend.tier("620-679") == "good"
    assert recommend.tier("<620") == "poor" and recommend.tier("don't know") == "good"


def test_value_rewards_only_on_reward_cards_and_fee():
    c = card(rewards=["cashback"], annual_fee=95.0)
    v = recommend.annual_value(c, "680-719", 1000, 2000, reward_rate=0.02)
    assert abs(v["rewards"] - 240) < 1e-9 and abs(v["interest"] - 480) < 1e-9
    assert abs(v["value"] - (240 - 95 - 480)) < 1e-9
    assert recommend.annual_value(card(), "680-719", 1000, 0, reward_rate=0.02)["rewards"] == 0


def test_intro_rate_on_purchases_cuts_interest():
    c = card(intro_apr=0.0, intro_months=6)
    v = recommend.annual_value(c, ">760", 0, 1000)
    assert abs(v["interest"] - 0.24 * 1000 * 6 / 12) < 1e-9 and v["bt_fee"] == 0


def test_balance_transfer_used_only_when_cheaper():
    c = card(bt_apr=0.0, bt_months=18, bt_fee=0.05, bt_fee_min=5.0)
    v = recommend.annual_value(c, ">760", 0, 1000)
    assert v["interest"] == 0 and abs(v["bt_fee"] - 50) < 1e-9 and abs(v["value"] + 50) < 1e-9
    v = recommend.annual_value(c, ">760", 0, 50)      # purchase terms cost 12; the transfer costs its US$ 5 minimum fee
    assert abs(v["interest"] + v["bt_fee"] - 5) < 1e-9
    c2 = card(bt_apr=0.2, bt_months=6, bt_fee=0.05, bt_fee_min=0.0)
    v = recommend.annual_value(c2, ">760", 0, 1000)    # transfer costs 50 fee + 100 + 120 = 270 > 240 on purchase terms
    assert abs(v["interest"] - 240) < 1e-9 and v["bt_fee"] == 0


def test_ineligible_tier_is_not_ranked():
    cs = [card(id="a"), card(id="b", apr={"none": None, "poor": None, "good": 0.2, "great": 0.18})]
    ids = [r["id"] for r in recommend.rank(cs, "<620", 1000, 500, 0.5)]
    assert ids == ["a"]


def test_ties_go_to_the_lower_apr():
    cs = [card(id="hi", rewards=["cashback"], apr=dict(FLAT)), card(id="lo", rewards=["cashback"], apr=dict(FLAT, good=0.15))]
    assert [r["id"] for r in recommend.rank(cs, "680-719", 1000, 0, 0.9)] == ["lo", "hi"]
    r = recommend.regret_study([{"band": "680-719", "spend": 1000, "revolving": 0, "p": 0.9}], cs)
    assert r["top_best"] == [("lo", 1)]


def test_expected_value():
    assert abs(recommend.expected_value(100, 0.8, 25) - 75) < 1e-12


def test_regret_is_never_negative():
    cs = [card(id="a", rewards=["cashback"], annual_fee=0.0, apr=dict(FLAT, great=0.28)),
          card(id="b", apr={"none": None, "poor": 0.3, "good": 0.2, "great": 0.15}),
          card(id="c", bt_apr=0.0, bt_months=15, bt_fee=0.03, annual_fee=0.0)]
    profiles = [{"band": "720-760", "spend": 1000, "revolving": 0, "p": 0.9}, {"band": "<620", "spend": 500, "revolving": 3000, "p": 0.4},
                {"band": "680-719", "spend": 2000, "revolving": 1500, "p": 0.7}]
    r = recommend.regret_study(profiles, cs)
    assert all(r[k]["mean_regret"] >= 0 for k in recommend.RULES)


def test_regret_study_can_return_each_profile_best_plan():
    cs = [card(id="lo", rewards=["cashback"], apr=dict(FLAT, good=0.15)), card(id="hi", annual_fee=500.0)]
    profiles = [{"band": "680-719", "spend": 1000, "revolving": 0, "p": 0.9}, {"band": "680-719", "spend": 0, "revolving": 0, "p": 0.1}]
    r = recommend.regret_study(profiles, cs, keep_best=True)
    assert r["best"] == ["lo", None]
    assert "best" not in recommend.regret_study(profiles, cs)
