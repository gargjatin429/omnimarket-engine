MODEL (
    name silver.int_product_price_bitemporal,
    kind FULL,
    owner 'marketplace_eng',
    description 'True SCD2 bitemporal product_id market-price table tracking both Valid Time (valid_from/valid_to) and Transaction Time (recorded_at).'
);

WITH initial_series AS (
    SELECT
        product_id,
        valid_from,
        COALESCE(
            LEAD(valid_from) OVER (PARTITION BY product_id ORDER BY valid_from),
            TIMESTAMP '9999-12-31 23:59:59'
        ) AS valid_to,
        recorded_at,
        median_price_cents,
        event_count,
        is_restatement,
        batch_id
    FROM silver.stg_product_price_events
    WHERE NOT is_restatement
),

restated_latest AS (
    SELECT
        product_id,
        valid_from,
        recorded_at,
        median_price_cents,
        event_count,
        is_restatement,
        batch_id
    FROM silver.stg_product_price_events
    QUALIFY ROW_NUMBER() OVER (
        PARTITION BY product_id, valid_from
        ORDER BY recorded_at DESC
    ) = 1
),

restated_series AS (
    SELECT
        product_id,
        valid_from,
        COALESCE(
            LEAD(valid_from) OVER (PARTITION BY product_id ORDER BY valid_from),
            TIMESTAMP '9999-12-31 23:59:59'
        ) AS valid_to,
        recorded_at,
        median_price_cents,
        event_count,
        is_restatement,
        batch_id
    FROM restated_latest
)

SELECT
    'as_initially_recorded' AS ledger_view,
    product_id,
    valid_from,
    valid_to,
    recorded_at,
    median_price_cents,
    event_count,
    is_restatement,
    batch_id
FROM initial_series

UNION ALL

SELECT
    'as_restated_2023_11_30' AS ledger_view,
    product_id,
    valid_from,
    valid_to,
    recorded_at,
    median_price_cents,
    event_count,
    is_restatement,
    batch_id
FROM restated_series;
