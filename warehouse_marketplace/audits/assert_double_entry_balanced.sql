AUDIT (
    name assert_double_entry_balanced,
    blocking true
);

SELECT
    order_id,
    journal_type,
    SUM(CASE WHEN entry_side = 'DEBIT' THEN amount_cents ELSE 0 END)::BIGINT AS total_debits,
    SUM(CASE WHEN entry_side = 'CREDIT' THEN amount_cents ELSE 0 END)::BIGINT AS total_credits
FROM @this_model
GROUP BY order_id, journal_type
HAVING SUM(CASE WHEN entry_side = 'DEBIT' THEN amount_cents ELSE 0 END)
    != SUM(CASE WHEN entry_side = 'CREDIT' THEN amount_cents ELSE 0 END);
