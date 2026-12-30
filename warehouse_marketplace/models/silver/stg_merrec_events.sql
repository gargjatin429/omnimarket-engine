MODEL (
    name silver.stg_merrec_events,
    kind VIEW,
    owner 'marketplace_eng',
    description 'Zero-copy Silver staging view over 35.84M clean in-stratum merrec Bronze events.'
);

SELECT
    user_id,
    stratum,
    month,
    stime,
    session_id,
    sequence_id,
    sequence_length,
    event_id,
    item_id,
    product_id,
    name,
    price_cents,
    c0_id,
    c0_name,
    c1_id,
    c1_name,
    c2_id,
    c2_name,
    brand_id,
    brand_name,
    item_condition_id,
    item_condition_name,
    shipper_id,
    shipper_name
FROM bronze.merrec_events;
