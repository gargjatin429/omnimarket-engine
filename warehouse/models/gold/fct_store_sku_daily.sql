MODEL (
    name gold.fct_store_sku_daily,
    kind FULL,
    grain (store_id, product_id, dt),
    description 'Core Kimball atomic daily store-SKU fact with Gap-and-Island spell metrics and strictly leak-free trailing spine lags.',
    audits (
        not_null(columns := (city_id, store_id, product_id, dt, sale_amount, sale_units_micro, discount)),
        unique_combination_of_columns(columns := (store_id, product_id, dt)),
        accepted_range(column := discount, min_v := 0.000001, max_v := 1.0),
        accepted_range(column := sale_amount, min_v := 0.0),
        assert_unit_conservation_vs_silver(
            units_col := sale_units_micro,
            upstream_model := silver.int_temporal_spine,
            upstream_col := sale_units_micro
        )
    )
);

WITH spine_features AS (
    SELECT
        city_id,
        store_id,
        management_group_id,
        first_category_id,
        second_category_id,
        third_category_id,
        product_id,
        dt,
        dt_month,
        is_observed_row,
        sale_amount,
        sale_units_micro,
        stock_hour6_22_cnt,
        is_open_stockout,
        discount,
        discount_depth,
        is_discounted,
        holiday_flag,
        activity_flag,
        precpt,
        avg_temperature,
        avg_humidity,
        avg_wind_level,
        source_split,
        LAG(sale_amount, 1) OVER (
            PARTITION BY store_id, product_id
            ORDER BY dt ASC
        ) AS lag_1d_sale_amount,
        LAG(sale_amount, 7) OVER (
            PARTITION BY store_id, product_id
            ORDER BY dt ASC
        ) AS lag_7d_sale_amount,
        AVG(sale_amount) OVER (
            PARTITION BY store_id, product_id
            ORDER BY dt ASC
            ROWS BETWEEN 7 PRECEDING AND 1 PRECEDING
        ) AS rolling_7d_mean_sale,
        AVG(CAST(is_open_stockout AS DOUBLE)) OVER (
            PARTITION BY store_id, product_id
            ORDER BY dt ASC
            ROWS BETWEEN 7 PRECEDING AND 1 PRECEDING
        ) AS rolling_7d_stockout_rate
    FROM silver.int_temporal_spine
),

daily_spells AS (
    SELECT
        store_id,
        product_id,
        dt,
        CAST(COUNT(*) AS INTEGER) AS stockout_spell_cnt,
        MIN(spell_start_hour) AS first_stockout_hour,
        MAX(spell_duration_hours) AS max_stockout_spell_hours,
        CAST(SUM(spell_duration_hours) AS INTEGER) AS spell_total_hours
    FROM silver.int_stockout_spells
    GROUP BY store_id, product_id, dt
)

SELECT
    sf.city_id,
    sf.store_id,
    sf.management_group_id,
    sf.first_category_id,
    sf.second_category_id,
    sf.third_category_id,
    sf.product_id,
    sf.dt,
    sf.dt_month,
    cal.fiscal_year,
    cal.fiscal_quarter,
    cal.fiscal_period,
    cal.fiscal_week_of_year,
    cal.rainstorm_window_flag,
    sf.source_split,
    sf.sale_amount,
    sf.sale_units_micro,
    sf.stock_hour6_22_cnt,
    sf.is_open_stockout,
    COALESCE(ds.stockout_spell_cnt, 0) AS stockout_spell_cnt,
    ds.first_stockout_hour,
    COALESCE(ds.max_stockout_spell_hours, 0) AS max_stockout_spell_hours,
    sf.discount,
    sf.discount_depth,
    sf.is_discounted,
    sf.holiday_flag,
    sf.activity_flag,
    sf.precpt,
    sf.avg_temperature,
    sf.avg_humidity,
    sf.avg_wind_level,
    sf.lag_1d_sale_amount,
    sf.lag_7d_sale_amount,
    sf.rolling_7d_mean_sale,
    sf.rolling_7d_stockout_rate
FROM spine_features AS sf
INNER JOIN gold.dim_fiscal_calendar AS cal
    ON sf.dt = cal.dt
LEFT JOIN daily_spells AS ds
    ON
        sf.store_id = ds.store_id
        AND sf.product_id = ds.product_id
        AND sf.dt = ds.dt
WHERE sf.is_observed_row = 1;
