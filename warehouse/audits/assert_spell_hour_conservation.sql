AUDIT (
    name assert_spell_hour_conservation,
    blocking true
);

WITH spell_total AS (
    SELECT COALESCE(SUM(spell_duration_hours), 0) AS total_spell_hours
    FROM @this_model
),

source_total AS (
    SELECT COALESCE(SUM(stock_hour6_22_cnt), 0) AS total_source_hours
    FROM silver.stg_freshretail_daily
)

SELECT
    sp.total_spell_hours,
    src.total_source_hours
FROM spell_total AS sp
CROSS JOIN source_total AS src
WHERE sp.total_spell_hours <> src.total_source_hours;
