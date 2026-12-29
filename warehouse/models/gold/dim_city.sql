MODEL (
    name gold.dim_city,
    kind FULL,
    grain (city_id),
    description 'City dimension with store/SKU footprint and Module 0 audited rainstorm donor-pool classification.',
    audits (
        not_null(columns := (city_id, store_cnt, product_cnt, rainstorm_candidate_group)),
        unique_values(columns := (city_id))
    )
);

WITH city_base AS (
    SELECT
        city_id,
        CAST(COUNT(DISTINCT store_id) AS INTEGER) AS store_cnt,
        CAST(COUNT(DISTINCT product_id) AS INTEGER) AS product_cnt,
        CAST(COUNT(*) AS BIGINT) AS observed_store_sku_days,
        AVG(precpt) AS overall_mean_precpt
    FROM silver.stg_freshretail_daily
    GROUP BY city_id
),

storm_stats AS (
    SELECT
        city_id,
        AVG(precpt) AS storm_window_mean_precpt,
        MAX(precpt) AS storm_window_max_precpt
    FROM silver.stg_freshretail_daily
    WHERE dt BETWEEN DATE '2024-04-18' AND DATE '2024-04-23'
    GROUP BY city_id
)

SELECT
    cb.city_id,
    cb.store_cnt,
    cb.product_cnt,
    cb.observed_store_sku_days,
    cb.overall_mean_precpt,
    COALESCE(ss.storm_window_mean_precpt, 0.0) AS storm_window_mean_precpt,
    COALESCE(ss.storm_window_max_precpt, 0.0) AS storm_window_max_precpt,
    CASE
        WHEN cb.city_id IN (1, 7, 9, 13) THEN 'treated_south_4'
        WHEN cb.city_id = 2 THEN 'rain_contaminated_city_2'
        ELSE 'dry_donor_13'
    END AS rainstorm_candidate_group
FROM city_base AS cb
LEFT JOIN storm_stats AS ss
    ON cb.city_id = ss.city_id;
