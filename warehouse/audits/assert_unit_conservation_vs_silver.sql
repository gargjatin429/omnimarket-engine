AUDIT (
    name assert_unit_conservation_vs_silver,
    blocking true
);

WITH fact_total AS (
    SELECT COALESCE(SUM(@units_col), 0) AS fact_micro_units
    FROM @this_model
),

upstream_total AS (
    SELECT COALESCE(SUM(@upstream_col), 0) AS upstream_micro_units
    FROM @upstream_model
)

SELECT
    f.fact_micro_units,
    u.upstream_micro_units
FROM fact_total AS f
CROSS JOIN upstream_total AS u
WHERE f.fact_micro_units <> u.upstream_micro_units;
