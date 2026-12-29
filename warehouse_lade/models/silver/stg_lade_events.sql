MODEL (
  name silver.stg_lade_events,
  kind FULL,
  grain (scenario, city_code, order_id),
  description 'Typed Silver staging of 10.65M clean Bronze LaDe fulfillment events (zero plaintext GPS; H3 + scalar distances only).'
);

SELECT
    CAST(order_id AS BIGINT) AS order_id,
    CAST(scenario AS VARCHAR) AS scenario,
    CAST(city_code AS VARCHAR) AS city_code,
    CAST(region_id AS BIGINT) AS region_id,
    CAST(courier_id AS BIGINT) AS courier_id,
    CAST(aoi_id AS BIGINT) AS aoi_id,
    CAST(aoi_type AS BIGINT) AS aoi_type,
    CAST(ds AS VARCHAR) AS ds,
    CAST(accept_ts AS TIMESTAMP) AS accept_ts,
    CAST(finish_ts AS TIMESTAMP) AS finish_ts,
    CAST(accept_gps_ts AS TIMESTAMP) AS accept_gps_ts,
    CAST(time_window_start_ts AS TIMESTAMP) AS time_window_start_ts,
    CAST(time_window_end_ts AS TIMESTAMP) AS time_window_end_ts,
    CAST(raw_elapsed_sec AS BIGINT) AS raw_elapsed_sec,
    CAST(has_benign_gps_skew AS BOOLEAN) AS has_benign_gps_skew,
    CAST(is_overnight_span AS BOOLEAN) AS is_overnight_span,
    CAST(early_pickup_flag AS BOOLEAN) AS early_pickup_flag,
    CAST(is_late_sla_breach AS BOOLEAN) AS is_late_sla_breach,
    CAST(has_missing_accept_gps AS BOOLEAN) AS has_missing_accept_gps,
    CAST(has_missing_finish_gps AS BOOLEAN) AS has_missing_finish_gps,
    CAST(h3_res7 AS VARCHAR) AS h3_res7,
    CAST(h3_res8 AS VARCHAR) AS h3_res8,
    CAST(h3_res9 AS VARCHAR) AS h3_res9,
    CAST(hilbert_idx AS UBIGINT) AS hilbert_idx,
    CAST(accept_to_stop_km AS DOUBLE) AS accept_to_stop_km,
    CAST(finish_to_stop_km AS DOUBLE) AS finish_to_stop_km
FROM bronze.lade_events
WHERE
    raw_elapsed_sec >= 0
    AND accept_ts IS NOT NULL
    AND finish_ts IS NOT NULL;
