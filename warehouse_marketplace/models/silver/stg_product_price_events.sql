MODEL (
    name silver.stg_product_price_events,
    kind VIEW,
    owner 'marketplace_eng',
    description 'Zero-copy Silver staging view over 6.35M bitemporal product_id market-price events.'
);

SELECT
    product_id,
    valid_from,
    recorded_at,
    median_price_cents,
    event_count,
    is_restatement,
    batch_id
FROM bronze.product_price_events;
