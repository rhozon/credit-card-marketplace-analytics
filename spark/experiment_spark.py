"""Criteo experiment in PySpark: bronze (raw csv) -> silver (typed, with an ingestion date) -> gold
(per-arm sufficient statistics). The gold table is all a readout needs: means, variances and the
covariance terms for CUPED come from sums, so the 13.9 million rows never leave the cluster.

Run locally:   python spark/experiment_spark.py <criteo.csv.gz> <out_dir>
On Databricks: the bundle job calls main() with paths in the workspace volume."""
from __future__ import annotations

import sys

FEATS = [f"f{i}" for i in range(12)]


def session(name: str = "ccm"):
    from pyspark.sql import SparkSession
    return (SparkSession.builder.appName(name).master("local[2]")
            .config("spark.sql.shuffle.partitions", "4").config("spark.ui.enabled", "false").getOrCreate())


def silver(df):
    from pyspark.sql import functions as F
    cols = [F.col(c).cast("double").alias(c) for c in FEATS]
    cols += [F.col(c).cast("int").alias(c) for c in ("treatment", "conversion", "visit", "exposure")]
    return df.select(*cols).withColumn("ingested", F.current_date())


def gold(sv):
    """Per arm: n, sums and sums of squares of the outcomes, and sums of f0 and f0*visit for a one-covariate CUPED."""
    from pyspark.sql import functions as F
    aggs = [F.count("*").alias("n")]
    for m in ("visit", "conversion", "exposure"):
        aggs += [F.sum(m).alias(f"sum_{m}"), F.sum(F.col(m) * F.col(m)).alias(f"ss_{m}")]
    aggs += [F.sum("f0").alias("sum_f0"), F.sum(F.col("f0") * F.col("f0")).alias("ss_f0"), F.sum(F.col("f0") * F.col("visit")).alias("sxy_f0_visit")]
    return sv.groupBy("treatment").agg(*aggs).orderBy("treatment")


def main(src: str, out: str) -> None:
    spark = session()
    try:
        raw = spark.read.option("header", True).csv(src)
        sv = silver(raw)
        g = gold(sv)
        try:
            sv.write.format("delta").mode("overwrite").save(f"{out}/silver_criteo")
            g.write.format("delta").mode("overwrite").save(f"{out}/gold_arm_stats")
        except Exception:                      # no Delta jars locally: parquet keeps the same layout
            sv.write.mode("overwrite").parquet(f"{out}/silver_criteo")
            g.write.mode("overwrite").parquet(f"{out}/gold_arm_stats")
        for r in g.collect():
            print(r.asDict())
    finally:
        spark.stop()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
