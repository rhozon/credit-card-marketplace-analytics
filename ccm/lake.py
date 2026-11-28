"""The same bronze/silver/gold for the Criteo experiment without a cluster: DuckDB writes the gold
statistics and the deltalake package writes them as Delta tables. tests/test_spark.py checks that
the PySpark job and this path agree."""
from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

GOLD_SQL = """
select treatment, count(*) as n,
       sum(visit) as sum_visit, sum(visit*visit) as ss_visit,
       sum(conversion) as sum_conversion, sum(conversion*conversion) as ss_conversion,
       sum(exposure) as sum_exposure, sum(exposure*exposure) as ss_exposure,
       sum(f0) as sum_f0, sum(f0*f0) as ss_f0, sum(f0*visit) as sxy_f0_visit
from silver group by treatment order by treatment
"""


def gold_stats(silver: pd.DataFrame) -> pd.DataFrame:
    con = duckdb.connect()
    con.register("silver", silver)
    return con.sql(GOLD_SQL).df()


def readout_from_gold(g: pd.DataFrame, metric: str = "visit") -> dict:
    """Difference in means and its standard error from the gold sufficient statistics alone."""
    r = {}
    for _, row in g.iterrows():
        n, s, ss = row["n"], row[f"sum_{metric}"], row[f"ss_{metric}"]
        m = s / n
        r[int(row["treatment"])] = (m, (ss / n - m * m) * n / (n - 1) / n)
    d = r[1][0] - r[0][0]
    return {"diff": float(d), "se": float((r[1][1] + r[0][1]) ** 0.5)}


def write_delta(df: pd.DataFrame, path: Path) -> None:
    from deltalake import write_deltalake
    write_deltalake(str(path), df, mode="overwrite")


def build(criteo: pd.DataFrame, root: Path) -> pd.DataFrame:
    root.mkdir(parents=True, exist_ok=True)
    g = gold_stats(criteo)
    write_delta(g, root / "gold_arm_stats")
    return g
