MODEL (
    name silver.int_stockout_spells,
    kind FULL,
    grain (store_id, product_id, dt, spell_seq_num),
    description 'Gap-and-Island detection of contiguous open-hour (06:00-21:59) stockout spells per store-SKU-day.',
    audits (
        not_null(columns := (store_id, product_id, dt, spell_seq_num, spell_start_hour, spell_end_hour, spell_duration_hours)),
        unique_combination_of_columns(columns := (store_id, product_id, dt, spell_seq_num)),
        accepted_range(column := spell_start_hour, min_v := 6, max_v := 21),
        accepted_range(column := spell_end_hour, min_v := 6, max_v := 21),
        accepted_range(column := spell_duration_hours, min_v := 1, max_v := 16),
        assert_spell_hour_conservation()
    )
);

WITH open_hours AS (
    SELECT CAST(h AS INTEGER) AS hour_idx
    FROM GENERATE_SERIES(6, 21) AS t (h)
),

stockout_hours AS (
    SELECT
        s.city_id,
        s.store_id,
        s.first_category_id,
        s.product_id,
        s.dt,
        oh.hour_idx
    FROM silver.stg_freshretail_daily AS s
    CROSS JOIN open_hours AS oh
    WHERE
        s.stock_hour6_22_cnt > 0
        AND LIST_EXTRACT(s.hours_stock_status, oh.hour_idx + 1) = 1
),

island_tagged AS (
    SELECT
        city_id,
        store_id,
        first_category_id,
        product_id,
        dt,
        hour_idx,
        hour_idx - ROW_NUMBER() OVER (
            PARTITION BY store_id, product_id, dt
            ORDER BY hour_idx ASC
        ) AS island_key
    FROM stockout_hours
),

spells AS (
    SELECT
        city_id,
        store_id,
        first_category_id,
        product_id,
        dt,
        MIN(hour_idx) AS spell_start_hour,
        MAX(hour_idx) AS spell_end_hour,
        CAST(COUNT(*) AS INTEGER) AS spell_duration_hours
    FROM island_tagged
    GROUP BY
        city_id,
        store_id,
        first_category_id,
        product_id,
        dt,
        island_key
)

SELECT
    city_id,
    store_id,
    first_category_id,
    product_id,
    dt,
    CAST(ROW_NUMBER() OVER (
        PARTITION BY store_id, product_id, dt
        ORDER BY spell_start_hour ASC
    ) AS INTEGER) AS spell_seq_num,
    spell_start_hour,
    spell_end_hour,
    spell_duration_hours,
    CASE WHEN spell_start_hour <= 9 THEN 1 ELSE 0 END AS is_morning_spell,
    CASE WHEN spell_end_hour = 21 THEN 1 ELSE 0 END AS is_evening_carryover_spell
FROM spells;
