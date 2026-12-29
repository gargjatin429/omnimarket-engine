MODEL (
    name gold.dim_product,
    kind FULL,
    grain (product_id),
    description 'Product hierarchy dimension (management group -> cat1 -> cat2 -> cat3 -> product_id).',
    audits (
        not_null(columns := (product_id, management_group_id, first_category_id, second_category_id, third_category_id)),
        unique_values(columns := (product_id))
    )
);

SELECT
    product_id,
    MIN(management_group_id) AS management_group_id,
    MIN(first_category_id) AS first_category_id,
    MIN(second_category_id) AS second_category_id,
    MIN(third_category_id) AS third_category_id,
    CAST(COUNT(DISTINCT store_id) AS INTEGER) AS active_store_cnt,
    CAST(COUNT(*) AS BIGINT) AS observed_rows
FROM silver.stg_freshretail_daily
GROUP BY product_id;
