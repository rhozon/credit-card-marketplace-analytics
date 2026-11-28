# Analysis plan for the experiment readings

Written while building the pipeline. It was committed after a first look at the Criteo sample ratio
and raw visit effect, and before the adjusted, sequential and heterogeneous-effect readings were run.

## Criteo Uplift v2.1 (advertising exposure test)

* Unit: user. Planned split: 85% treatment, 15% control.
* Primary metric: visit. Secondary: conversion. Ratio metric: conversions per visit (delta method).
  Exposure is a mediator and is reported, not tested as an outcome.
* Checks, in this order, before any effect is quoted: sample ratio (chi-square, stop if p < 0.001);
  A/A on two random halves of control; standardised mean differences of the 12 pre-treatment
  features (flag above 0.02) and a held-out classifier that tries to predict the arm.
* Effect: difference in means with a 95% normal interval; regression adjustment on the 12 features
  (CUPED with many covariates). If raw and adjusted effects disagree by more than their standard
  errors, the readout says so and does not quote a single lift.
* Multiple metrics: Holm over visit, conversion and conversions per visit.
* Peeking: A/A on 400,000 control users looked at 1 to 100 times, 300 replications; fixed test against
  the mixture SPRT with a normal mixing scale set to a 10% relative effect.
* Heterogeneous effects: X-learner and DR-learner with gradient boosting on 400,000 users, scored on
  200,000 held-out users; Qini curve and the effect inside the top 10%, 25% and 50% by score.

## Hillstrom e-mail test

* Arms: men's e-mail, women's e-mail, no e-mail (one third each). Outcomes: visit, conversion, spend.
* Spend has a heavy tail: report raw and winsorised at the 99th percentile of positive spend.
* Pre-period covariates for adjustment: recency, history, mens, womens, newbie, zip code, channel.
* Holm over the 2 arms x 3 metrics (spend winsorised).
