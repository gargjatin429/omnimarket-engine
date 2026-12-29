MODEL (
  name gold.dim_aoi,
  kind FULL,
  grain (city_code, aoi_id),
  description 'Conformed Area-of-Interest (AOI) stop dimension.'
);

SELECT
    city_code,
    aoi_id,
    ANY_VALUE(aoi_type) AS aoi_type,
    COUNT(*)::BIGINT AS total_orders,
    COUNT(DISTINCT h3_res8)::BIGINT AS distinct_h3_res8
FROM silver.int_lade_business_dwell
WHERE aoi_id IS NOT NULL
GROUP BY 1, 2;
