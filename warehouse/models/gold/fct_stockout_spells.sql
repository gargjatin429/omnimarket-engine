MODEL (
    name gold.fct_stockout_spells,
    kind FULL,
    grain (store_id, product_id, dt, spell_seq_num),
    description 'Kimball atomic spell-grain fact: one row per contiguous intraday open-hour stockout spell.',
    audits (
        not_null(columns := (store_id, product_id, dt, spell_seq_num, spell_duration_hours)),
        unique_combination_of_columns(columns := (store_id, product_id, dt, spell_seq_num)),
        assert_spell_hour_conservation()
    )
);

SELECT
    sp.city_id,
    sp.store_id,
    sp.first_category_id,
    sp.product_id,
    sp.dt,
    cal.fiscal_year,
    cal.fiscal_quarter,
    cal.fiscal_period,
    sp.spell_seq_num,
    sp.spell_start_hour,
    sp.spell_end_hour,
    sp.spell_duration_hours,
    sp.is_morning_spell,
    sp.is_evening_carryover_spell,
    stg.discount,
    stg.discount_depth,
    stg.activity_flag,
    stg.sale_amount
FROM silver.int_stockout_spells AS sp
INNER JOIN silver.stg_freshretail_daily AS stg
    ON
        sp.store_id = stg.store_id
        AND sp.product_id = stg.product_id
        AND sp.dt = stg.dt
INNER JOIN gold.dim_fiscal_calendar AS cal
    ON sp.dt = cal.dt;
