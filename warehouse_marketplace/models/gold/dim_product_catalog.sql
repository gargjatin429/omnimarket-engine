MODEL (
    name gold.dim_product_catalog,
    kind FULL,
    owner 'marketplace_eng',
    description 'Conformed product_id dimension (brand_id x c2_id) across all 35.84M merrec events.'
);

SELECT
    product_id,
    CAST(ANY_VALUE(brand_id) AS BIGINT) AS brand_id,
    ANY_VALUE(brand_name) AS brand_name,
    CAST(ANY_VALUE(c0_id) AS BIGINT) AS c0_id,
    ANY_VALUE(c0_name) AS c0_name,
    CAST(ANY_VALUE(c1_id) AS BIGINT) AS c1_id,
    ANY_VALUE(c1_name) AS c1_name,
    CAST(ANY_VALUE(c2_id) AS BIGINT) AS c2_id,
    ANY_VALUE(c2_name) AS c2_name,
    CAST(COUNT(*) AS BIGINT) AS total_events,
    CAST(COUNT(DISTINCT item_id) AS BIGINT) AS distinct_items,
    CAST(MIN(price_cents) AS BIGINT) AS min_price_cents,
    CAST(ROUND(MEDIAN(price_cents)) AS BIGINT) AS median_price_cents,
    CAST(MAX(price_cents) AS BIGINT) AS max_price_cents
FROM silver.stg_merrec_events
GROUP BY product_id;
