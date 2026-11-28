# Databricks notebook source
# Funnel metrics: runs sql/metrics.sql over the SCE responses table (the same SQL tested in DuckDB in CI).
# COMMAND ----------
sql_text = open("../sql/metrics.sql").read()
for stmt in [s for s in sql_text.split(";") if s.strip()]:
    spark.sql(stmt)  # noqa: F821  (spark is provided by the Databricks runtime)
# COMMAND ----------
display(spark.sql("select * from funnel_wave"))  # noqa: F821
