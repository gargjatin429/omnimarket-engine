MODEL (
    name gold.fact_marketplace_rollups,
    kind FULL,
    owner 'marketplace_eng',
    description 'Single-pass GROUPING SETS rollup across (month, stratum, c0_name), subtotals, and grand total.'
);

SELECT
    COALESCE(CAST(month AS VARCHAR), 'ALL') AS month_key,
    COALESCE(stratum, 'ALL') AS stratum,
    COALESCE(c0_name, 'ALL') AS c0_name,
    CAST(GROUPING(month, stratum, c0_name) AS INT) AS grouping_id,
    CAST(COUNT(*) AS BIGINT) AS total_events,
    CAST(SUM(CASE WHEN event_id = 'buy_comp' THEN 1 ELSE 0 END) AS BIGINT) AS buy_comp_events,
    CAST(SUM(CASE WHEN event_id = 'buy_comp' THEN price_cents ELSE 0 END) AS BIGINT) AS buy_comp_gmv_cents
FROM silver.stg_merrec_events
GROUP BY GROUPING SETS (
    (month, stratum, c0_name),
    (month, stratum),
    (stratum),
    ()
);
