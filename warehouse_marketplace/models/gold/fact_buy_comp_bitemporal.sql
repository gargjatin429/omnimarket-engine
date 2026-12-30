MODEL (
    name gold.fact_buy_comp_bitemporal,
    kind FULL,
    owner 'marketplace_eng',
    audits (assert_no_temporal_leakage),
    description 'All 31,490 real buy_comp orders enriched via DuckDB bitemporal ASOF JOIN vs. Naive Latest-Price Join.'
);

WITH orders AS (
    SELECT
        CAST(ROW_NUMBER() OVER (ORDER BY user_id, stime, item_id, session_id) AS BIGINT) AS order_id,
        user_id,
        stratum,
        month,
        stime,
        session_id,
        item_id,
        product_id,
        c0_name,
        brand_name,
        shipper_id,
        shipper_name,
        price_cents AS observed_gmv_cents
    FROM silver.stg_merrec_events
    WHERE event_id = 'buy_comp'
),

initial_prices AS (
    SELECT
        product_id,
        valid_from,
        recorded_at,
        median_price_cents
    FROM silver.int_product_price_bitemporal
    WHERE ledger_view = 'as_initially_recorded'
),

restated_prices AS (
    SELECT
        product_id,
        valid_from,
        recorded_at,
        median_price_cents
    FROM silver.int_product_price_bitemporal
    WHERE ledger_view = 'as_restated_2023_11_30'
),

naive_latest_prices AS (
    SELECT
        product_id,
        median_price_cents AS naive_latest_price_cents
    FROM restated_prices
    QUALIFY ROW_NUMBER() OVER (PARTITION BY product_id ORDER BY valid_from DESC) = 1
),

joined_initial AS (
    SELECT
        o.order_id,
        o.user_id,
        o.stratum,
        o.month,
        o.stime,
        o.session_id,
        o.item_id,
        o.product_id,
        o.c0_name,
        o.brand_name,
        o.shipper_id,
        o.shipper_name,
        o.observed_gmv_cents,
        ip.valid_from AS initial_matched_valid_from,
        ip.recorded_at AS initial_matched_recorded_at,
        ip.median_price_cents AS bitemporal_initial_mkt_cents
    FROM orders AS o
    ASOF JOIN initial_prices AS ip
        ON
            o.product_id = ip.product_id
            AND o.stime >= ip.valid_from
)

SELECT
    ji.order_id,
    ji.user_id,
    ji.stratum,
    ji.month,
    ji.stime,
    ji.session_id,
    ji.item_id,
    ji.product_id,
    ji.c0_name,
    ji.brand_name,
    ji.shipper_id,
    ji.shipper_name,
    ji.observed_gmv_cents,
    ji.initial_matched_valid_from,
    ji.initial_matched_recorded_at,
    ji.bitemporal_initial_mkt_cents,
    rp.valid_from AS restated_matched_valid_from,
    rp.recorded_at AS restated_matched_recorded_at,
    rp.median_price_cents AS bitemporal_restated_mkt_cents,
    nl.naive_latest_price_cents,
    CAST(nl.naive_latest_price_cents - ji.bitemporal_initial_mkt_cents AS BIGINT) AS naive_vs_initial_drift_cents,
    CAST(rp.median_price_cents - ji.bitemporal_initial_mkt_cents AS BIGINT) AS restatement_delta_cents
FROM joined_initial AS ji
ASOF JOIN restated_prices AS rp
    ON
        ji.product_id = rp.product_id
        AND ji.stime >= rp.valid_from
LEFT JOIN naive_latest_prices AS nl
    ON ji.product_id = nl.product_id;
