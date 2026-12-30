AUDIT (
    name assert_positive_ledger_amounts,
    blocking true
);

SELECT
    ledger_entry_id,
    order_id,
    account_code,
    entry_side,
    amount_cents
FROM @this_model
WHERE amount_cents <= 0
   OR entry_side NOT IN ('DEBIT', 'CREDIT');
