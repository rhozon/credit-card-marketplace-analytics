import pandas as pd
import pytest

from ccm import legacy

COLS = ["Agreement Date", "Institution Name", "Plan Name", "Availability of Credit Card Plan", "Location", "APR", "Index",
        "Variable Rate Index", "Grace Period", "Annual Fee", "Late Fee", "Telephone Number for Consumers"]


def write(tmp_path, rows):
    p = tmp_path / "tccp.csv"
    pd.DataFrame(rows, columns=COLS).to_csv(p, index=False)
    return p


def row(date, inst, plan, apr, idx="V", grace=25, fee=0, late=25):
    return [date, inst, plan, "National", "National", apr, idx, "Prime" if idx == "V" else None, grace, fee, late, "(800) 000-0000"]


def test_load_reads_the_apr_as_a_fraction_and_the_semester_as_year_month(tmp_path):
    d = legacy.load(write(tmp_path, [row("1990-01-31", "Bank A", "Visa", 18.0)]))
    assert d.loc[0, "apr"] == pytest.approx(0.18) and d.loc[0, "label"] == "1990-01" and bool(d.loc[0, "variable"])


def test_annual_fee_and_grace_period_swapped_in_january_2018_are_put_back(tmp_path):
    d = legacy.load(write(tmp_path, [row("2018-01-31", "Bank A", "Visa", 15.0, grace=0, fee=25),
                                     row("2018-07-31", "Bank A", "Visa", 15.0, grace=25, fee=0)]))
    assert list(d["annual_fee"]) == [0, 0] and list(d["grace"]) == [25, 25]


def test_by_semester_shares(tmp_path):
    d = legacy.load(write(tmp_path, [row("1990-01-31", "A", "One", 18.0, "F", fee=20), row("1990-01-31", "B", "Two", 16.0, "V"),
                                     row("1990-07-31", "A", "One", 18.0, "F", fee=20)]))
    s = legacy.by_semester(d)
    assert [x["label"] for x in s] == ["1990-01", "1990-07"]
    assert s[0]["n_plans"] == 2 and s[0]["share_variable"] == 0.5 and s[0]["share_annual_fee"] == 0.5
    assert s[0]["apr_median"] == pytest.approx(0.17)


def test_same_plan_counts_changes_by_rate_type(tmp_path):
    d = legacy.load(write(tmp_path, [
        row("1990-01-31", "A", "One", 18.0, "F"), row("1990-07-31", "A", "One", 18.0, "F"),       # fixed, unchanged
        row("1990-01-31", "B", "Two", 16.0, "V"), row("1990-07-31", "B", "Two", 16.5, "V"),       # variable, changed
        row("1990-01-31", "C", "Three", 15.0, "V"), row("1990-07-31", "C", "Three", 15.0, "V"),   # variable, unchanged
        row("1990-07-31", "D", "New", 20.0, "V"),                                                  # only in one semester
    ]))
    s = legacy.same_plan(d)
    assert s["variable"] == {"pairs": 2, "share_changed": 0.5} and s["fixed"] == {"pairs": 1, "share_changed": 0.0}


def test_a_plan_that_switches_rate_type_is_not_counted(tmp_path):
    d = legacy.load(write(tmp_path, [row("1990-01-31", "A", "One", 18.0, "F"), row("1990-07-31", "A", "One", 17.0, "V")]))
    s = legacy.same_plan(d)
    assert s["variable"]["pairs"] == 0 and s["fixed"]["pairs"] == 0
