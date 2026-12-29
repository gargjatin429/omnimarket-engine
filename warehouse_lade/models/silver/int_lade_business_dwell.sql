MODEL (
  name silver.int_lade_business_dwell,
  kind FULL,
  grain (scenario, city_code, order_id),
  audits (
    assert_lade_dwell_conservation
  ),
  description 'Exact 08:00-20:00 daily (7-day) business-hour dwell math, explicit off-hours handling, 2022 weekend/holiday sensitivity flags, and LaDe-P SLA decomposition.'
);

WITH base AS (
    SELECT
        e.order_id,
        e.scenario,
        e.city_code,
        e.region_id,
        e.courier_id,
        e.aoi_id,
        e.aoi_type,
        e.ds,
        e.accept_ts,
        e.finish_ts,
        e.accept_gps_ts,
        e.time_window_start_ts,
        e.time_window_end_ts,
        e.raw_elapsed_sec,
        e.has_benign_gps_skew,
        e.is_overnight_span,
        e.early_pickup_flag,
        e.is_late_sla_breach,
        e.has_missing_accept_gps,
        e.has_missing_finish_gps,
        e.h3_res7,
        e.h3_res8,
        e.h3_res9,
        e.hilbert_idx,
        e.accept_to_stop_km,
        e.finish_to_stop_km,
        DATE_TRUNC('day', e.accept_ts) AS accept_day,
        DATE_TRUNC('day', e.finish_ts) AS finish_day,
        DATEDIFF('day', DATE_TRUNC('day', e.accept_ts), DATE_TRUNC('day', e.finish_ts)) AS span_days,
        EXTRACT(HOUR FROM e.accept_ts)::INTEGER AS accept_hour,
        -- Reference year 2022 ISO day-of-week (6=Sat, 7=Sun) & official 2022 China public holidays
        (EXTRACT(ISODOW FROM e.accept_ts) IN (6, 7)) AS is_weekend_2022,
        (
            e.ds BETWEEN '0501' AND '0505'
            OR e.ds BETWEEN '0603' AND '0605'
            OR e.ds BETWEEN '0910' AND '0912'
            OR e.ds BETWEEN '1001' AND '1007'
        ) AS is_china_holiday_2022
    FROM silver.stg_lade_events AS e
),

dwell_calc AS (
    SELECT
        b.*,
        CAST(
            CASE
                WHEN b.span_days = 0 THEN
                    GREATEST(
                        0,
                        DATEDIFF(
                            'second',
                            GREATEST(b.accept_ts, b.accept_day + INTERVAL '8 hours'),
                            LEAST(b.finish_ts, b.accept_day + INTERVAL '20 hours')
                        )
                    )
                ELSE
                    GREATEST(
                        0,
                        DATEDIFF(
                            'second',
                            GREATEST(b.accept_ts, b.accept_day + INTERVAL '8 hours'),
                            b.accept_day + INTERVAL '20 hours'
                        )
                    )
                    + ((b.span_days - 1) * 43200)
                    + GREATEST(
                        0,
                        DATEDIFF(
                            'second',
                            b.finish_day + INTERVAL '8 hours',
                            LEAST(b.finish_ts, b.finish_day + INTERVAL '20 hours')
                        )
                    )
            END AS BIGINT
        ) AS active_dwell_sec
    FROM base AS b
)

SELECT
    d.order_id,
    d.scenario,
    d.city_code,
    d.region_id,
    d.courier_id,
    d.aoi_id,
    d.aoi_type,
    d.ds,
    d.accept_ts,
    d.finish_ts,
    d.accept_hour,
    d.h3_res7,
    d.h3_res8,
    d.h3_res9,
    d.hilbert_idx,
    d.accept_to_stop_km,
    d.finish_to_stop_km,
    d.raw_elapsed_sec,
    d.active_dwell_sec,
    CAST(d.raw_elapsed_sec - d.active_dwell_sec AS BIGINT) AS off_hours_elapsed_sec,
    (d.active_dwell_sec = 0 AND d.raw_elapsed_sec > 0) AS is_off_hours_only,
    -- Explicit off-hours handling: never silently clamp an off-hours-only order to 0 minutes
    CAST(
        CASE
            WHEN d.active_dwell_sec = 0 AND d.raw_elapsed_sec > 0 THEN d.raw_elapsed_sec
            ELSE d.active_dwell_sec
        END AS DOUBLE
    ) / 60.0 AS effective_dwell_min,
    CAST(d.raw_elapsed_sec AS DOUBLE) / 60.0 AS raw_elapsed_min,
    -- Sensitivity comparison: what a naive Mon-Fri + holiday-stripped clock would report
    CAST(
        CASE
            WHEN d.is_weekend_2022 OR d.is_china_holiday_2022 THEN 0
            ELSE d.active_dwell_sec
        END AS BIGINT
    ) AS sensitivity_weekday_nonholiday_dwell_sec,
    d.is_weekend_2022,
    d.is_china_holiday_2022,
    d.has_benign_gps_skew,
    d.is_overnight_span,
    d.early_pickup_flag,
    d.is_late_sla_breach,
    d.has_missing_accept_gps,
    d.has_missing_finish_gps,
    CASE
        WHEN d.scenario = 'delivery' THEN 'no_window'
        WHEN d.is_late_sla_breach THEN 'late_breach'
        WHEN d.early_pickup_flag THEN 'early'
        ELSE 'ontime'
    END AS sla_status,
    CASE
        WHEN d.scenario = 'pickup' AND d.time_window_end_ts IS NOT NULL
            THEN CAST(DATEDIFF('second', d.finish_ts, d.time_window_end_ts) AS BIGINT)
        ELSE NULL
    END AS sla_margin_sec,
    CASE
        WHEN d.accept_gps_ts IS NOT NULL
            THEN CAST(DATEDIFF('second', d.accept_gps_ts, d.accept_ts) AS BIGINT)
        ELSE NULL
    END AS accept_gps_skew_sec
FROM dwell_calc AS d;
