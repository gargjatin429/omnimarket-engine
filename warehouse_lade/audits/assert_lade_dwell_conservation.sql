AUDIT (
  name assert_lade_dwell_conservation,
  blocking true
);

-- Blocking WAP audit: every row must satisfy exact INT64 conservation
-- active_dwell_sec + off_hours_elapsed_sec == raw_elapsed_sec with non-negative components.
SELECT
    order_id,
    scenario,
    city_code,
    raw_elapsed_sec,
    active_dwell_sec,
    off_hours_elapsed_sec
FROM @this_model
WHERE
    active_dwell_sec < 0
    OR off_hours_elapsed_sec < 0
    OR (active_dwell_sec + off_hours_elapsed_sec) <> raw_elapsed_sec;
