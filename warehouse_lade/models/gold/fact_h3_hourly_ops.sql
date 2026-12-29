MODEL (
  name gold.fact_h3_hourly_ops,
  kind FULL,
  grain (scenario, city_code, h3_res7, ds, accept_hour),
  description 'Periodic H3 Res-7 x City x Date x Hour x Scenario analytical Gold fact for R-Vine tail risk, Erlang-X staffing, and <350 MB Power BI VertiPaq.'
);

SELECT
    scenario,
    city_code,
    h3_res7,
    ds,
    accept_hour,
    MAX(is_weekend_2022) AS is_weekend_2022,
    MAX(is_china_holiday_2022) AS is_china_holiday_2022,
    COUNT(*)::BIGINT AS order_count,
    COUNT(DISTINCT courier_id)::BIGINT AS active_couriers,
    SUM(raw_elapsed_sec)::HUGEINT AS sum_raw_elapsed_sec,
    SUM(active_dwell_sec)::HUGEINT AS sum_active_dwell_sec,
    SUM(off_hours_elapsed_sec)::HUGEINT AS sum_off_hours_elapsed_sec,
    SUM(CASE WHEN is_overnight_span THEN 1 ELSE 0 END)::BIGINT AS overnight_count,
    SUM(CASE WHEN is_off_hours_only THEN 1 ELSE 0 END)::BIGINT AS off_hours_only_count,
    SUM(CASE WHEN has_benign_gps_skew THEN 1 ELSE 0 END)::BIGINT AS benign_gps_skew_count,
    SUM(CASE WHEN early_pickup_flag THEN 1 ELSE 0 END)::BIGINT AS early_pickup_count,
    SUM(CASE WHEN is_late_sla_breach THEN 1 ELSE 0 END)::BIGINT AS late_breach_count,
    QUANTILE_CONT(effective_dwell_min, 0.5) AS p50_effective_dwell_min,
    QUANTILE_CONT(effective_dwell_min, 0.95) AS p95_effective_dwell_min,
    AVG(accept_to_stop_km) AS mean_accept_to_stop_km
FROM silver.int_lade_business_dwell
GROUP BY 1, 2, 3, 4, 5;
