MODEL (
    name gold.fct_city_sku_daily,
    kind FULL,
    grain (city_id, product_id, dt),
    description 'Tier 1 Hierarchical Reconciliation grain (3,041 city-SKU series, 74 MB dense MinT covariance budget).',
    audits (
        not_null(columns := (city_id, product_id, dt, total_sale_units, total_sale_units_micro)),
        unique_combination_of_columns(columns := (city_id, product_id, dt)),
        assert_unit_conservation_vs_silver(
            units_col := total_sale_units_micro,
            upstream_model := gold.fct_store_sku_daily,
            upstream_col := sale_units_micro
        )
    )
);

SELECT
    f.city_id,
    f.first_category_id,
    f.product_id,
    f.dt,
    f.fiscal_year,
    f.fiscal_quarter,
    f.fiscal_period,
    f.source_split,
    SUM(f.sale_amount) AS total_sale_units,
    CAST(SUM(f.sale_units_micro) AS BIGINT) AS total_sale_units_micro,
    CAST(COUNT(*) AS INTEGER) AS active_store_sku_cnt,
    CAST(SUM(f.is_open_stockout) AS INTEGER) AS stockout_store_sku_cnt,
    AVG(CAST(f.is_open_stockout AS DOUBLE)) AS open_stockout_rate,
    CAST(SUM(f.stock_hour6_22_cnt) AS INTEGER) AS total_open_stockout_hours,
    AVG(f.discount) AS mean_discount,
    AVG(f.discount_depth) AS mean_discount_depth,
    AVG(CAST(f.activity_flag AS DOUBLE)) AS activity_share,
    AVG(f.precpt) AS mean_precpt
FROM gold.fct_store_sku_daily AS f
GROUP BY
    f.city_id,
    f.first_category_id,
    f.product_id,
    f.dt,
    f.fiscal_year,
    f.fiscal_quarter,
    f.fiscal_period,
    f.source_split;
