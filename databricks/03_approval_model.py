# Databricks notebook source
# Approval-odds model: refit after each survey wave, log calibration to MLflow.
# COMMAND ----------
import sys
sys.path.append("..")
from ccm import approval, sce
from ccm.cli import log_mlflow

d = sce.load("/Volumes/main/card_marketplace/raw/sce_micro.parquet")
log_mlflow(approval.fit_all(d))
