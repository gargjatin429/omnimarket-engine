MODEL (
    name gold.dim_fiscal_calendar,
    kind FULL,
    grain (dt),
    description 'NRF 4-4-5 retail fiscal calendar anchored to FY2024 start (2024-02-04) with holiday and rainstorm indicators.',
    audits (
        not_null(columns := (dt, fiscal_year, fiscal_quarter, fiscal_period, fiscal_week_of_year, fiscal_week_of_period)),
        unique_values(columns := (dt)),
        accepted_range(column := fiscal_quarter, min_v := 1, max_v := 4),
        accepted_range(column := fiscal_period, min_v := 1, max_v := 12),
        accepted_range(column := fiscal_week_of_year, min_v := 1, max_v := 52),
        accepted_range(column := fiscal_week_of_period, min_v := 1, max_v := 5)
    )
);

WITH date_bounds AS (
    SELECT
        MIN(dt) AS min_dt,
        MAX(dt) AS max_dt
    FROM silver.stg_freshretail_daily
),

daily_flags AS (
    SELECT
        dt,
        MAX(holiday_flag) AS holiday_flag,
        MIN(source_split) AS split_label
    FROM silver.stg_freshretail_daily
    GROUP BY dt
),

spine AS (
    SELECT
        CAST(gs.dt AS DATE) AS dt,
        CAST(DATE_DIFF('day', DATE '2024-02-04', CAST(gs.dt AS DATE)) AS INTEGER) AS days_since_fy_start
    FROM date_bounds AS db
    CROSS JOIN GENERATE_SERIES(db.min_dt, db.max_dt, INTERVAL 1 DAY) AS gs (dt)
),

week_math AS (
    SELECT
        dt,
        2024 AS fiscal_year,
        CAST(FLOOR(days_since_fy_start / 7.0) AS INTEGER) + 1 AS fiscal_week_of_year,
        CAST(ISODOW(dt) AS INTEGER) AS iso_day_of_week,
        STRFTIME(dt, '%A') AS day_name
    FROM spine
),

quarter_math AS (
    SELECT
        dt,
        fiscal_year,
        fiscal_week_of_year,
        CAST(FLOOR((fiscal_week_of_year - 1) / 13.0) AS INTEGER) + 1 AS fiscal_quarter,
        ((fiscal_week_of_year - 1) % 13) + 1 AS week_in_quarter,
        iso_day_of_week,
        day_name
    FROM week_math
)

SELECT
    qm.dt,
    STRFTIME(qm.dt, '%Y-%m') AS dt_month,
    qm.fiscal_year,
    qm.fiscal_quarter,
    (qm.fiscal_quarter - 1) * 3 + CASE
        WHEN qm.week_in_quarter <= 4 THEN 1
        WHEN qm.week_in_quarter <= 8 THEN 2
        ELSE 3
    END AS fiscal_period,
    qm.fiscal_week_of_year,
    CASE
        WHEN qm.week_in_quarter <= 4 THEN qm.week_in_quarter
        WHEN qm.week_in_quarter <= 8 THEN qm.week_in_quarter - 4
        ELSE qm.week_in_quarter - 8
    END AS fiscal_week_of_period,
    CASE WHEN qm.week_in_quarter >= 9 THEN '5-week' ELSE '4-week' END AS period_week_pattern,
    qm.iso_day_of_week,
    qm.day_name,
    CASE WHEN qm.iso_day_of_week IN (6, 7) THEN 1 ELSE 0 END AS is_weekend,
    COALESCE(df.holiday_flag, 0) AS holiday_flag,
    CASE
        WHEN qm.dt BETWEEN DATE '2024-04-18' AND DATE '2024-04-23' THEN 1
        ELSE 0
    END AS rainstorm_window_flag,
    COALESCE(df.split_label, 'eval') AS split_label
FROM quarter_math AS qm
LEFT JOIN daily_flags AS df
    ON qm.dt = df.dt;
