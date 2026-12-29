MODEL (
    name silver.int_temporal_spine,
    kind FULL,
    grain (store_id, product_id, dt),
    description 'Complete contiguous calendar spine across all active (store_id, product_id) pairs so quarantined/missing days never corrupt time-series lags.',
    audits (
        not_null(columns := (store_id, product_id, dt, is_observed_row)),
        unique_combination_of_columns(columns := (store_id, product_id, dt))
    )
);

WITH date_bounds AS (
    SELECT
        MIN(dt) AS min_dt,
        MAX(dt) AS max_dt
    FROM silver.stg_freshretail_daily
),

calendar_days AS (
    SELECT CAST(gs.dt AS DATE) AS dt
    FROM date_bounds AS db
    CROSS JOIN GENERATE_SERIES(db.min_dt, db.max_dt, INTERVAL 1 DAY) AS gs (dt)
),

active_pairs AS (
    SELECT DISTINCT
        city_id,
        store_id,
        management_group_id,
        first_category_id,
        second_category_id,
        third_category_id,
        product_id
    FROM silver.stg_freshretail_daily
)

SELECT
    ap.city_id,
    ap.store_id,
    ap.management_group_id,
    ap.first_category_id,
    ap.second_category_id,
    ap.third_category_id,
    ap.product_id,
    cd.dt,
    STRFTIME(cd.dt, '%Y-%m') AS dt_month,
    CASE WHEN s.dt IS NOT NULL THEN 1 ELSE 0 END AS is_observed_row,
    s.sale_amount,
    s.sale_units_micro,
    s.stock_hour6_22_cnt,
    s.is_open_stockout,
    s.discount,
    s.discount_depth,
    s.is_discounted,
    s.holiday_flag,
    s.activity_flag,
    s.precpt,
    s.avg_temperature,
    s.avg_humidity,
    s.avg_wind_level,
    s.source_split,
    s.replay_day
FROM active_pairs AS ap
CROSS JOIN calendar_days AS cd
LEFT JOIN silver.stg_freshretail_daily AS s
    ON
        ap.store_id = s.store_id
        AND ap.product_id = s.product_id
        AND cd.dt = s.dt;
