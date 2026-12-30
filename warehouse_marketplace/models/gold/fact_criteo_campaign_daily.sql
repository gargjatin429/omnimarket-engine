MODEL (
    name gold.fact_criteo_campaign_daily,
    kind FULL,
    owner 'marketplace_eng',
    description 'Daily campaign-level Criteo Attribution fact across all 16.47M real impressions.'
);

SELECT
    CAST(FLOOR(timestamp / 86400.0) AS INT) AS day_index,
    campaign,
    CAST(COUNT(*) AS BIGINT) AS impressions,
    CAST(COUNT(DISTINCT uid) AS BIGINT) AS unique_users,
    CAST(SUM(click) AS BIGINT) AS clicks,
    CAST(SUM(conversion) AS BIGINT) AS conversion_impressions,
    CAST(COUNT(DISTINCT CASE WHEN conversion_id != -1 THEN conversion_id END) AS BIGINT) AS unique_conversions,
    CAST(COUNT(DISTINCT CASE WHEN attribution = 1 AND conversion_id != -1 THEN conversion_id END) AS BIGINT) AS attributed_conversions,
    SUM(cost) AS total_scaled_cost,
    AVG(cpo) AS avg_scaled_cpo
FROM silver.stg_criteo_impressions
GROUP BY 1, 2;
