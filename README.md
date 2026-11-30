# Credit card marketplace analytics: approval odds, recommendation and experiments

What a product analytics team behind a card comparison site needs, on public data:

1. **Funnel, metrics and cohorts.** The New York Fed's SCE Credit Access Survey (39,025 interviews,
   October 2013 to October 2025): who needs credit, who applies for a card, who is approved, who
   gives up because they expect a denial. A north-star metric with its inputs and guardrails,
   defined once in SQL (`sql/metrics.sql`, `sql/metrics.yml`) and tested against pandas. Behavioural
   segments from a latent class model.
2. **Approval odds.** A spline logit, a monotone gradient boosting model and a small logit for the
   page, trained up to October 2022, calibrated on 2023 and tested on 2024 to 2025. Calibration is
   the main criterion (reliability, Brier, ECE, calibration intercept and slope). Odds are shown in
   three bands whose observed approval rates are reported on the test waves. Selection into applying
   is modelled with a probit with sample selection fitted by maximum likelihood; it gives the
   approval odds of discouraged borrowers. Stated beliefs about approval are compared with the
   outcome the same person reports months later.
3. **Card recommendation.** First-year value of a card for a spending profile, weighted by the
   chance of approval and the cost of a denial, and the value lost by simpler ranking rules, on the
   333 real plans offered nationally to anyone in the CFPB Terms of Credit Card Plans survey for July
   to December 2025 (`ccm/tccp.py`). The same reader, ranking and profiles run on all seven semesters
   since July 2022 (`ccm/history.py`): the APR change of the same plan from one semester to the next,
   chained, against the median of the whole catalogue, and how stable the recommendation is. The
   CFPB's earlier survey (1990 to 2022, one plan per institution, `ccm/legacy.py`) gives the long view:
   the median APR against FRED's average card rate, the share of plans with an annual fee or a
   variable rate, and how often the same plan's APR changes.
4. **Experiment reading.** Criteo Uplift v2.1 (13.98 million users) and the Hillstrom e-mail test:
   sample ratio, A/A, covariate balance and a classifier check, effects with the delta method,
   regression adjustment (CUPED), power, peeking against the always-valid mSPRT, Holm, and
   X- and DR-learners with Qini curves and a budgeted targeting policy. The analysis plan is in
   `docs/analysis-plan.md`; the readout a product manager receives is written by `ccm/report.py`.
5. **Pipeline.** PySpark bronze, silver and gold for the experiment (`spark/`), the same gold in
   DuckDB and Delta (`ccm/lake.py`) with a parity test, MLflow tracking of the approval model, and a
   Databricks Asset Bundle with four jobs (`databricks.yml`), validated in CI and not deployed.

## Run

With Python 3.11 or later:

```bash
pip install -e ".[dev]"
pytest -v
python -m ccm.cli all                 # data in ~/data/card-marketplace (CCM_DIR to change)
python -m ccm.report                  # results/readout.html
python tools/export_site.py site
python -m tests.make_js_reference && node tests/check_js.js
```

## Data

* Survey of Consumer Expectations, Credit Access Survey microdata, (c) 2013-2026 Federal Reserve
  Bank of New York. The FRBNY disclaims responsibility for this analysis and interpretation. A
  1,500-row sample is in `tests/data` for the tests.
* Criteo Uplift Prediction Dataset v2.1 (Diemert et al.), CC BY-NC-SA 4.0, from the Hugging Face
  page of Criteo. Only aggregates are published; the tests use a schema-only stand-in.
* Kevin Hillstrom, MineThatData E-Mail Analytics and Data Mining Challenge (2008).
* CFPB Terms of Credit Card Plans survey data, seven semesters, July 1, 2022 to December 31, 2025
  (the seven `cfpb_tccp-data_*.xlsx` files listed in `ccm/history.py`, from the CFPB's survey page,
  saved in the data folder). The CFPB server refuses scripted downloads, so the files were saved from
  a browser.
* CFPB credit card survey data, January 1990 to July 2022, exported as CSV from
  data.consumerfinance.gov/Credit-Card-Survey-Data (saved as `tccp-legacy/tccp_1990-2022.csv`). In
  its January 2018 batch the annual fee and grace period columns are swapped; `ccm/legacy.py` swaps
  them back.
* CFPB Consumer Complaint Database (API) and FRED series DRTSCLCC, TERMCBCCINTNS, TERMCBCCALLNS.

How the survey becomes a catalogue (`ccm/tccp.py`): plans offered nationally and open to anyone
(no "requirements for opening") are kept, business cards and plans without a purchase APR are
dropped; the APR is read per credit tier, and the code 9.99 that some issuers enter for a tier means
the tier is not offered. The survey gives the kinds of rewards, not their rates, so one assumed
rate (`recommend.REWARD_RATE`, 1% of spend) stands in for all of them. The layout changed over the
years: July to December 2022 uses other column and tier names (`tccp.normalize`), and until June 2024
the median APR is blank when the APR varies by tier, so the tier APRs are read instead.

## Layout

```
ccm/sce.py          survey cleaning, funnel, latent classes
ccm/metrics_sql.py  runs sql/metrics.sql in DuckDB
ccm/approval.py     approval models, calibration, selection probit, discouraged borrowers, beliefs
ccm/recommend.py    card value, expected value, regret of simple rules
ccm/tccp.py         the CFPB survey files as a card catalogue
ccm/history.py      seven semesters: same-plan APR changes, recommendation stability
ccm/legacy.py       the 1990 to 2022 survey: one plan per institution
ccm/experiment.py   SRM, balance, delta method, CUPED, power, peeking, mSPRT, Holm, X/DR learners, Qini
ccm/lake.py         gold statistics in DuckDB and Delta
ccm/report.py       the experiment readout
spark/              PySpark job
databricks/         notebooks called by the bundle
site/               the page's app (sim.js, sim.css, data.json)
```

MIT licence for the code.
