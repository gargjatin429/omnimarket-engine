MODEL (
    name silver.int_merrec_session_gaps,
    kind FULL,
    owner 'marketplace_eng',
    description 'Gap-and-Island 30-minute inactivity sessionization over all 35.84M merrec clickstream events vs. raw session_id.'
);

WITH ordered_events AS (
    SELECT
        user_id,
        stratum,
        month,
        stime,
        session_id,
        event_id,
        price_cents,
        EXTRACT(
            EPOCH FROM (
                stime - LAG(stime) OVER (PARTITION BY user_id ORDER BY stime, item_id)
            )
        ) AS gap_seconds
    FROM silver.stg_merrec_events
),

session_flags AS (
    SELECT
        user_id,
        stratum,
        month,
        stime,
        session_id,
        event_id,
        price_cents,
        SUM(
            CASE
                WHEN gap_seconds IS NULL OR gap_seconds > 1800 THEN 1
                ELSE 0
            END
        ) OVER (
            PARTITION BY user_id
            ORDER BY stime
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ) AS gap_session_seq
    FROM ordered_events
)

SELECT
    user_id,
    MIN(stratum) AS stratum,
    MIN(month) AS start_month,
    gap_session_seq,
    MIN(stime) AS session_start_ts,
    MAX(stime) AS session_end_ts,
    CAST(EXTRACT(EPOCH FROM (MAX(stime) - MIN(stime))) AS BIGINT) AS session_duration_sec,
    CAST(COUNT(*) AS BIGINT) AS event_count,
    CAST(COUNT(DISTINCT session_id) AS BIGINT) AS raw_session_ids_spanned,
    CAST(SUM(CASE WHEN event_id = 'buy_comp' THEN 1 ELSE 0 END) AS BIGINT) AS buy_comp_events,
    CAST(SUM(CASE WHEN event_id = 'buy_comp' THEN price_cents ELSE 0 END) AS BIGINT) AS buy_comp_gmv_cents
FROM session_flags
GROUP BY user_id, gap_session_seq;
