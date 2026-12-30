MODEL (
    name gold.fact_settlement_ledger,
    kind FULL,
    owner 'marketplace_eng',
    audits (assert_double_entry_balanced, assert_positive_ledger_amounts),
    description 'Exact INT64-cent double-entry settlement ledger aligned with ASC 606 / IFRS 15 agent (net) revenue recognition. Negative net seller payouts on $1-$5 seller-paid-shipping items post honestly to seller_receivable (zero clamping). Payment processing fees (2.9% + $0.30) are non-refundable on deterministic 3% refund reversals.'
);

WITH base_orders AS (
    SELECT
        order_id,
        user_id,
        stratum,
        month,
        stime AS valid_time,
        stime AS transaction_time,
        item_id,
        product_id,
        shipper_name,
        observed_gmv_cents AS gmv_cents,
        CAST(FLOOR((observed_gmv_cents * 10 + 50) / 100.0) AS BIGINT) AS commission_cents,
        CAST(FLOOR((observed_gmv_cents * 29 + 500) / 1000.0) AS BIGINT) + 30 AS proc_fee_cents,
        CASE WHEN shipper_name = 'Buyer' THEN CAST(599 AS BIGINT) ELSE CAST(0 AS BIGINT) END AS buyer_ship_cents,
        CASE WHEN shipper_name = 'Seller' THEN CAST(599 AS BIGINT) ELSE CAST(0 AS BIGINT) END AS seller_ship_cents,
        (ABS(HASH(CAST(order_id AS VARCHAR) || '_refund_p3')) % 100 < 3) AS is_refunded
    FROM gold.fact_buy_comp_bitemporal
),

computed_orders AS (
    SELECT
        order_id,
        month,
        stratum,
        valid_time,
        transaction_time,
        gmv_cents,
        commission_cents,
        proc_fee_cents,
        is_refunded,
        CAST(gmv_cents + buyer_ship_cents AS BIGINT) AS buyer_paid_cents,
        CAST(buyer_ship_cents + seller_ship_cents AS BIGINT) AS total_ship_cents,
        CAST(gmv_cents - commission_cents - proc_fee_cents - seller_ship_cents AS BIGINT) AS net_seller_cents
    FROM base_orders
),

sale_debits_cash AS (
    SELECT
        order_id,
        'SALE' AS journal_type,
        month,
        stratum,
        valid_time,
        transaction_time,
        'cash_clearing' AS account_code,
        'DEBIT' AS entry_side,
        buyer_paid_cents AS amount_cents
    FROM computed_orders
),

sale_debits_seller_receivable AS (
    SELECT
        order_id,
        'SALE' AS journal_type,
        month,
        stratum,
        valid_time,
        transaction_time,
        'seller_receivable' AS account_code,
        'DEBIT' AS entry_side,
        CAST(ABS(net_seller_cents) AS BIGINT) AS amount_cents
    FROM computed_orders
    WHERE net_seller_cents < 0
),

sale_credits_commission AS (
    SELECT
        order_id,
        'SALE' AS journal_type,
        month,
        stratum,
        valid_time,
        transaction_time,
        'platform_commission_revenue' AS account_code,
        'CREDIT' AS entry_side,
        commission_cents AS amount_cents
    FROM computed_orders
    WHERE commission_cents > 0
),

sale_credits_processor AS (
    SELECT
        order_id,
        'SALE' AS journal_type,
        month,
        stratum,
        valid_time,
        transaction_time,
        'payment_processor_payable' AS account_code,
        'CREDIT' AS entry_side,
        proc_fee_cents AS amount_cents
    FROM computed_orders
),

sale_credits_shipping AS (
    SELECT
        order_id,
        'SALE' AS journal_type,
        month,
        stratum,
        valid_time,
        transaction_time,
        'shipping_carrier_payable' AS account_code,
        'CREDIT' AS entry_side,
        total_ship_cents AS amount_cents
    FROM computed_orders
),

sale_credits_seller_payable AS (
    SELECT
        order_id,
        'SALE' AS journal_type,
        month,
        stratum,
        valid_time,
        transaction_time,
        'seller_payable' AS account_code,
        'CREDIT' AS entry_side,
        net_seller_cents AS amount_cents
    FROM computed_orders
    WHERE net_seller_cents > 0
),

refund_credits_cash AS (
    SELECT
        order_id,
        'REFUND' AS journal_type,
        month,
        stratum,
        valid_time + INTERVAL 7 DAY AS valid_time,
        transaction_time + INTERVAL 7 DAY AS transaction_time,
        'cash_clearing' AS account_code,
        'CREDIT' AS entry_side,
        buyer_paid_cents AS amount_cents
    FROM computed_orders
    WHERE is_refunded
),

refund_debits_commission AS (
    SELECT
        order_id,
        'REFUND' AS journal_type,
        month,
        stratum,
        valid_time + INTERVAL 7 DAY AS valid_time,
        transaction_time + INTERVAL 7 DAY AS transaction_time,
        'platform_commission_revenue' AS account_code,
        'DEBIT' AS entry_side,
        commission_cents AS amount_cents
    FROM computed_orders
    WHERE is_refunded AND commission_cents > 0
),

refund_debits_shipping AS (
    SELECT
        order_id,
        'REFUND' AS journal_type,
        month,
        stratum,
        valid_time + INTERVAL 7 DAY AS valid_time,
        transaction_time + INTERVAL 7 DAY AS transaction_time,
        'shipping_carrier_payable' AS account_code,
        'DEBIT' AS entry_side,
        total_ship_cents AS amount_cents
    FROM computed_orders
    WHERE is_refunded
),

refund_debits_proc_loss AS (
    SELECT
        order_id,
        'REFUND' AS journal_type,
        month,
        stratum,
        valid_time + INTERVAL 7 DAY AS valid_time,
        transaction_time + INTERVAL 7 DAY AS transaction_time,
        'refund_processing_fee_expense' AS account_code,
        'DEBIT' AS entry_side,
        proc_fee_cents AS amount_cents
    FROM computed_orders
    WHERE is_refunded
),

refund_debits_seller_payable AS (
    SELECT
        order_id,
        'REFUND' AS journal_type,
        month,
        stratum,
        valid_time + INTERVAL 7 DAY AS valid_time,
        transaction_time + INTERVAL 7 DAY AS transaction_time,
        'seller_payable' AS account_code,
        'DEBIT' AS entry_side,
        net_seller_cents AS amount_cents
    FROM computed_orders
    WHERE is_refunded AND net_seller_cents > 0
),

refund_credits_seller_receivable AS (
    SELECT
        order_id,
        'REFUND' AS journal_type,
        month,
        stratum,
        valid_time + INTERVAL 7 DAY AS valid_time,
        transaction_time + INTERVAL 7 DAY AS transaction_time,
        'seller_receivable' AS account_code,
        'CREDIT' AS entry_side,
        CAST(ABS(net_seller_cents) AS BIGINT) AS amount_cents
    FROM computed_orders
    WHERE is_refunded AND net_seller_cents < 0
),

all_entries AS (
    SELECT * FROM sale_debits_cash
    UNION ALL
    SELECT * FROM sale_debits_seller_receivable
    UNION ALL
    SELECT * FROM sale_credits_commission
    UNION ALL
    SELECT * FROM sale_credits_processor
    UNION ALL
    SELECT * FROM sale_credits_shipping
    UNION ALL
    SELECT * FROM sale_credits_seller_payable
    UNION ALL
    SELECT * FROM refund_credits_cash
    UNION ALL
    SELECT * FROM refund_debits_commission
    UNION ALL
    SELECT * FROM refund_debits_shipping
    UNION ALL
    SELECT * FROM refund_debits_proc_loss
    UNION ALL
    SELECT * FROM refund_debits_seller_payable
    UNION ALL
    SELECT * FROM refund_credits_seller_receivable
)

SELECT
    CAST(ROW_NUMBER() OVER (ORDER BY order_id, journal_type, entry_side, account_code) AS BIGINT) AS ledger_entry_id,
    order_id,
    journal_type,
    month,
    stratum,
    valid_time,
    transaction_time,
    account_code,
    entry_side,
    amount_cents,
    'USD' AS currency
FROM all_entries;
