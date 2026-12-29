MODEL (
    name silver.stg_freshretail_daily,
    kind FULL,
    grain (store_id, product_id, dt),
    description 'Typed, cleaned daily Bronze FreshRetailNet-50K store-SKU records with exact micro-unit control totals.',
    audits (
        not_null(columns := (city_id, store_id, product_id, dt, sale_amount, discount)),
        unique_combination_of_columns(columns := (store_id, product_id, dt)),
        accepted_range(column := discount, min_v := 0.000001, max_v := 1.0),
        accepted_range(column := sale_amount, min_v := 0.0),
        accepted_range(column := stock_hour6_22_cnt, min_v := 0, max_v := 16)
    )
);

SELECT
    CAST(city_id AS INTEGER) AS city_id,
    CAST(store_id AS INTEGER) AS store_id,
    CAST(management_group_id AS INTEGER) AS management_group_id,
    CAST(first_category_id AS INTEGER) AS first_category_id,
    CAST(second_category_id AS INTEGER) AS second_category_id,
    CAST(third_category_id AS INTEGER) AS third_category_id,
    CAST(product_id AS INTEGER) AS product_id,
    CAST(dt AS DATE) AS dt,
    dt_month,
    CAST(sale_amount AS DOUBLE) AS sale_amount,
    CAST(ROUND(sale_amount * 1000000.0) AS BIGINT) AS sale_units_micro,
    hours_stock_status,
    CAST(stock_hour6_22_cnt AS INTEGER) AS stock_hour6_22_cnt,
    CASE WHEN stock_hour6_22_cnt > 0 THEN 1 ELSE 0 END AS is_open_stockout,
    CAST(discount AS DOUBLE) AS discount,
    CAST(1.0 - discount AS DOUBLE) AS discount_depth,
    CASE WHEN discount < 0.90 THEN 1 ELSE 0 END AS is_discounted,
    CAST(holiday_flag AS INTEGER) AS holiday_flag,
    CAST(activity_flag AS INTEGER) AS activity_flag,
    CAST(precpt AS DOUBLE) AS precpt,
    CAST(avg_temperature AS DOUBLE) AS avg_temperature,
    CAST(avg_humidity AS DOUBLE) AS avg_humidity,
    CAST(avg_wind_level AS DOUBLE) AS avg_wind_level,
    _source_split AS source_split,
    CAST(_replay_day AS INTEGER) AS replay_day
FROM bronze.daily_sales;
