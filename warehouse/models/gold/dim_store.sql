MODEL (
    name gold.dim_store,
    kind FULL,
    grain (store_id),
    description 'Store dimension with city mapping, active SKU assortment size, and observed open-hour stockout baseline.',
    audits (
        not_null(columns := (store_id, city_id, active_sku_cnt, observed_rows)),
        unique_values(columns := (store_id))
    )
);

SELECT
    store_id,
    MIN(city_id) AS city_id,
    CAST(COUNT(DISTINCT product_id) AS INTEGER) AS active_sku_cnt,
    CAST(COUNT(DISTINCT dt) AS INTEGER) AS active_day_cnt,
    CAST(COUNT(*) AS BIGINT) AS observed_rows,
    AVG(CAST(is_open_stockout AS DOUBLE)) AS observed_open_stockout_rate,
    AVG(CAST(stock_hour6_22_cnt AS DOUBLE)) AS mean_open_stockout_hours
FROM silver.stg_freshretail_daily
GROUP BY store_id;
