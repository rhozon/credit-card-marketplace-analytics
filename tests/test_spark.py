"""The PySpark job and the DuckDB path write the same gold statistics (runs where Java and PySpark exist, as in CI)."""
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from ccm import lake
from tests.test_lake_bundle import fake_criteo

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(shutil.which("java") is None, reason="Spark needs Java")


def test_spark_gold_matches_duckdb(tmp_path):
    pytest.importorskip("pyspark")
    sys.path.insert(0, str(ROOT / "spark"))
    from experiment_spark import gold, session, silver

    df = fake_criteo()
    src = tmp_path / "c.csv"
    df.to_csv(src, index=False)
    spark = session("test")
    try:
        rows = [r.asDict() for r in gold(silver(spark.read.option("header", True).csv(str(src)))).collect()]
    finally:
        spark.stop()
    g = lake.gold_stats(df).set_index("treatment")
    for r in rows:
        for k, v in r.items():
            if k != "treatment":
                assert np.isclose(v, g.loc[r["treatment"], k]), k
