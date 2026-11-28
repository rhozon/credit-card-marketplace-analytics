"""Funnel: the SQL definitions and the pandas code agree on a sample of the real survey."""
from pathlib import Path

import numpy as np

from ccm import metrics_sql, sce

SAMPLE = Path(__file__).parent / "data" / "sce_sample.parquet"


def test_derived_columns():
    d = sce.load(SAMPLE)
    assert set(d["approved"].dropna().unique()) <= {0.0, 1.0}
    assert (d.loc[d.applied_card == 0, "approved"].isna()).all()
    assert d["need_credit"].ge(d["applied_card"]).all()


def test_sql_matches_pandas():
    d = sce.load(SAMPLE)
    py = sce.funnel_by_wave(d).set_index("wave")
    sq = {r["wave"]: r for r in metrics_sql.run(d)["funnel_wave"]}
    for w, row in py.iterrows():
        for c in ("need_credit", "applied_card", "approval_rate", "discouraged_card", "north_star"):
            assert np.isclose(row[c], sq[w][c], atol=1e-12), (w, c)


def test_latent_classes_recover_two_groups():
    rng = np.random.default_rng(0)
    a = rng.random((600, 6)) < [0.9, 0.9, 0.1, 0.1, 0.9, 0.1]
    b = rng.random((400, 6)) < [0.1, 0.1, 0.9, 0.9, 0.1, 0.9]
    X = np.vstack([a, b]).astype(float)
    pi, th, r, ll = sce.latent_classes(X, 2, seed=0)
    assert sorted(np.round(pi, 1)) == [0.4, 0.6]
