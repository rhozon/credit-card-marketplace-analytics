"""Run sql/metrics.sql in DuckDB over the SCE responses (the same SQL the Databricks bundle runs)."""
from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

SQL = Path(__file__).resolve().parents[1] / "sql" / "metrics.sql"
COLS = ["userid", "wave", "weight", "need_credit", "applied_card", "approved", "rejected", "discouraged_card"]


def connect(d: pd.DataFrame) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.register("sce_df", d[COLS].assign(weight=d["weight"].fillna(1.0)))
    con.execute("create table sce_responses as select * from sce_df")
    con.execute(SQL.read_text())
    return con


def run(d: pd.DataFrame) -> dict:
    con = connect(d)
    return {"funnel_wave": con.sql("select * from funnel_wave").df().to_dict("records"),
            "denials_year": con.sql("select * from denials_year").df().to_dict("records")}
