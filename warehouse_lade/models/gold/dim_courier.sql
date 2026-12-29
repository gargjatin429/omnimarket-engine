MODEL (
  name gold.dim_courier,
  kind FULL,
  grain (city_code, courier_id),
  description 'Conformed courier entity dimension across all 5 LaDe cities.'
);

SELECT
    city_code,
    courier_id,
    COUNT(*)::BIGINT AS lifetime_orders,
    SUM(CASE WHEN scenario = 'delivery' THEN 1 ELSE 0 END)::BIGINT AS delivery_orders,
    SUM(CASE WHEN scenario = 'pickup' THEN 1 ELSE 0 END)::BIGINT AS pickup_orders,
    COUNT(DISTINCT ds)::BIGINT AS active_days,
    COUNT(DISTINCT h3_res8)::BIGINT AS distinct_h3_res8,
    SUM(CASE WHEN is_late_sla_breach THEN 1 ELSE 0 END)::BIGINT AS pickup_late_breach_orders
FROM silver.int_lade_business_dwell
GROUP BY 1, 2;
