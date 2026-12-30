AUDIT (
    name assert_no_temporal_leakage,
    blocking true
);

SELECT
    order_id,
    stime,
    initial_matched_valid_from,
    restated_matched_valid_from
FROM @this_model
WHERE initial_matched_valid_from > stime
   OR restated_matched_valid_from > stime
   OR bitemporal_initial_mkt_cents IS NULL
   OR bitemporal_restated_mkt_cents IS NULL;
