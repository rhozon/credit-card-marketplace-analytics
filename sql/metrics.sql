-- Metric definitions for the card funnel (DuckDB locally, Databricks SQL in the bundle).
-- Input: sce_responses, one row per respondent and wave, with the derived 0/1 columns of ccm/sce.py.
-- Every rate is survey-weighted; the definitions are documented in sql/metrics.yml.

create or replace view funnel_wave as
select
    wave,
    count(*)                                                                         as n,
    sum(applied_card)                                                                as n_apps,
    sum(weight * need_credit) / sum(weight)                                          as need_credit,
    sum(weight * applied_card) / sum(weight)                                         as applied_card,
    sum(case when applied_card = 1 and approved is not null then weight * approved end)
      / sum(case when applied_card = 1 and approved is not null then weight end)     as approval_rate,
    sum(case when applied_card = 1 and rejected is not null then weight * rejected end)
      / sum(case when applied_card = 1 and rejected is not null then weight end)     as rejection_rate,
    sum(weight * discouraged_card) / sum(weight)                                     as discouraged_card,
    -- north star: approved card applications per consumer who needs credit
    sum(weight * coalesce(approved, 0)) / sum(weight * need_credit)                  as north_star
from sce_responses
group by wave
order by wave;

-- guardrail: denials per 100 applications, by year
create or replace view denials_year as
select wave // 100 as year,
       100 * sum(case when applied_card = 1 and rejected is not null then weight * rejected end)
           / sum(case when applied_card = 1 and rejected is not null then weight end) as denials_per_100_apps
from sce_responses
group by 1
order by 1;
