# Databricks notebook source
# Experiment readout from the gold per-arm statistics written by spark/experiment_spark.py.
# COMMAND ----------
import sys
sys.path.append("..")
from ccm.lake import readout_from_gold
from ccm.report import readout_html

g = spark.read.format("delta").load("/Volumes/main/card_marketplace/raw/lake/gold_arm_stats").toPandas()  # noqa: F821
r = {m: readout_from_gold(g, m) for m in ("visit", "conversion")}
displayHTML(readout_html({"effects_from_gold": r}))  # noqa: F821
