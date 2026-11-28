"""Gold statistics give the same readout as the row-level data; the Databricks bundle points at files that exist."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from ccm import experiment as E, lake

ROOT = Path(__file__).resolve().parents[1]


def fake_criteo(n=5000, seed=0):
    """A schema-only stand-in for the Criteo file (the real rows are not redistributed)."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, 12)), columns=E.FEATS)
    df["treatment"] = (rng.random(n) < 0.85).astype(int)
    df["visit"] = (rng.random(n) < 0.04 + 0.01 * df.treatment + 0.01 * (df.f0 > 0)).astype(int)
    df["conversion"] = (df.visit * (rng.random(n) < 0.06)).astype(int)
    df["exposure"] = (df.treatment * (rng.random(n) < 0.04)).astype(int)
    return df


def test_gold_readout_equals_row_level():
    df = fake_criteo()
    g = lake.gold_stats(df)
    for m in ("visit", "conversion"):
        a, b = lake.readout_from_gold(g, m), E.diff_means(df[m].values, df.treatment.values)
        assert np.isclose(a["diff"], b["diff"]) and np.isclose(a["se"], b["se"])


def test_delta_roundtrip(tmp_path):
    pytest.importorskip("deltalake")
    from deltalake import DeltaTable
    g = lake.build(fake_criteo(), tmp_path)
    back = DeltaTable(str(tmp_path / "gold_arm_stats")).to_pandas().sort_values("treatment").reset_index(drop=True)
    assert np.allclose(back["sum_visit"], g["sum_visit"])


def test_bundle_paths_exist():
    b = yaml.safe_load((ROOT / "databricks.yml").read_text())
    for job in b["resources"]["jobs"].values():
        for t in job["tasks"]:
            p = t.get("spark_python_task", {}).get("python_file") or t.get("notebook_task", {}).get("notebook_path")
            assert (ROOT / p).exists(), p
