"""Strictly Zero-Leakage Historical Feature Pipeline for Pillar 2 Module 3 (`P2-M3`).

Builds 3-tier feature matrices over ALL 10,650,805 orders in `data/warehouse/lade.duckdb`
under strict 4 GB DuckDB memory caps (processed cleanly per `(scenario, city_code)` partition):

  - **Strict Temporal Split:**
      * Train: `ds <= '0831'` (May 1 - Aug 31, 6.49M orders)
      * Calibration: `'0901' <= ds <= '0930'` (Sept 1 - Sept 30, 1.94M orders)
      * Out-of-Time Test: `ds >= '1001'` (Oct 1 - Oct 31, 2.22M orders)

  - **Zero Temporal Leakage Guarantees:**
      1. `FORBIDDEN_LEAKY_COLUMNS` (`finish_ts`, `finish_to_stop_km`, `raw_elapsed_*`,
         `sla_margin_sec`, `is_late_sla_breach`, etc.) are structurally blocked.
      2. **Exact Causal Courier Backlog (`courier_unfinished_backlog_at_accept`)**: computed via
         an O(N log N) event sweep (`+1` at `accept_ts`, `-1` at `finish_ts` with completions
         ordered before arrivals at equal timestamps), counting strictly `accept_ts_prev < accept_ts
         AND finish_ts_prev > accept_ts` (parcels physically in the courier's bag at `accept_ts`).
      3. **Strictly Lagged Rolling H3 Congestion**: joined strictly on `accept_hour - 1`,
         `[accept_hour - 3, accept_hour - 1]`, and trailing 7 prior days (`< ds`) — NEVER the
         current hour `accept_hour`.
      4. **Strictly Completed-Before-Today Bayesian Smoothed Priors**: AOI and courier historical
         mean dwell are aggregated by `CAST(finish_ts AS DATE)` and joined strictly on
         `finish_date < CAST(accept_ts AS DATE)` so even overnight carry-overs cannot leak!
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import duckdb

from omnichannel.fulfillment.audit_raw_lade import DELIVERY_CITIES, PICKUP_CITIES

TRAIN_MAX_DS: str = "0831"
CAL_MAX_DS: str = "0930"

CITY_TO_IDX: dict[str, int] = {"hz": 0, "sh": 1, "cq": 2, "yt": 3, "jl": 4}
SCENARIO_TO_IDX: dict[str, int] = {"delivery": 0, "pickup": 1}

FORBIDDEN_LEAKY_COLUMNS: frozenset[str] = frozenset(
    {
        "finish_ts",
        "finish_to_stop_km",
        "raw_elapsed_sec",
        "raw_elapsed_min",
        "active_dwell_sec",
        "off_hours_elapsed_sec",
        "is_off_hours_only",
        "is_overnight_span",
        "early_pickup_flag",
        "is_late_sla_breach",
        "sla_status",
        "sla_margin_sec",
        "sensitivity_weekday_nonholiday_dwell_sec",
        "effective_dwell_min",
    }
)

# Tier 1: Haversine-only + calendar/city/scenario baseline
HAVERSINE_BASELINE_FEATURES: tuple[str, ...] = (
    "accept_to_stop_km",
    "has_missing_accept_gps",
    "city_idx",
    "scenario_idx",
    "accept_hour",
    "dow_2022",
    "is_weekend_2022",
    "is_china_holiday_2022",
    "has_benign_gps_skew",
)

# Tier 2: Adds strictly historical H3 congestion, AOI complexity & exact causal courier backlog
CONGESTION_AOI_BACKLOG_FEATURES: tuple[str, ...] = (
    *HAVERSINE_BASELINE_FEATURES,
    "courier_same_ts_batch_size",
    "courier_prior_orders_today",
    "courier_unfinished_backlog_at_accept",
    "h3_orders_prev_1h",
    "h3_orders_prev_3h",
    "h3_active_couriers_prev_1h",
    "h3_load_per_courier_prev_1h",
    "h3_same_hour_prev_7d_mean_orders",
    "aoi_type_clean",
    "aoi_past_log_vol",
    "aoi_past_smoothed_dwell_min",
    "courier_past_smoothed_dwell_min",
)

# Tier 3: Adds 5-city OSM road-network friction features from gold.dim_h3_zone
OSM_ROAD_FRICTION_FEATURES: tuple[str, ...] = (
    "road_segment_count",
    "major_road_share",
    "service_road_share",
    "bridge_tunnel_share",
    "oneway_share",
    "has_osm_roads",
)

FULL_SOTA_FEATURES: tuple[str, ...] = (
    *CONGESTION_AOI_BACKLOG_FEATURES,
    *OSM_ROAD_FRICTION_FEATURES,
)

PRIOR_SMOOTHING_M: float = 20.0


def assert_no_leaky_features(feature_cols: tuple[str, ...] | list[str]) -> None:
    """Raise ValueError if any forbidden post-acceptance target/leak column is present."""
    leaked = sorted(FORBIDDEN_LEAKY_COLUMNS.intersection(feature_cols))
    if leaked:
        raise ValueError(f"Temporal leakage violation! Forbidden columns in features: {leaked}")


def build_partition_feature_sql(
    *,
    scenario: str,
    city_code: str,
    prior_mean_dwell_min: float,
) -> str:
    """Return DuckDB SQL computing strictly zero-leakage features for one `(scenario, city_code)`."""
    city_idx = CITY_TO_IDX[city_code]
    scen_idx = SCENARIO_TO_IDX[scenario]
    m_val = float(PRIOR_SMOOTHING_M)
    mu0 = float(prior_mean_dwell_min)
    m_mu0 = m_val * mu0

    return f"""
    WITH raw_orders AS (
        SELECT
            order_id,
            scenario,
            city_code,
            courier_id,
            aoi_id,
            COALESCE(aoi_type, -1)::INTEGER AS aoi_type_clean,
            CASE
                WHEN aoi_type = 1 THEN 'type_1'
                WHEN aoi_type = 14 THEN 'type_14'
                ELSE 'other'
            END AS aoi_group,
            ds,
            accept_ts,
            finish_ts,
            CAST(accept_ts AS DATE) AS accept_date,
            CAST(finish_ts AS DATE) AS finish_date,
            accept_hour::INTEGER AS accept_hour,
            EXTRACT(ISODOW FROM accept_ts)::INTEGER AS dow_2022,
            CASE WHEN is_weekend_2022 THEN 1 ELSE 0 END AS is_weekend_2022,
            CASE WHEN is_china_holiday_2022 THEN 1 ELSE 0 END AS is_china_holiday_2022,
            CASE WHEN has_benign_gps_skew THEN 1 ELSE 0 END AS has_benign_gps_skew,
            CASE WHEN accept_to_stop_km IS NULL THEN 1 ELSE 0 END AS has_missing_accept_gps,
            h3_res7,
            h3_res8,
            CAST(accept_to_stop_km AS FLOAT) AS accept_to_stop_km,
            CAST(effective_dwell_min AS FLOAT) AS target_dwell_min
        FROM gold.fact_fulfillment_sla
        WHERE scenario = '{scenario}' AND city_code = '{city_code}'
    ),

    -- 1. Exact O(N log N) causal courier unfinished backlog at accept_ts:
    --    Counts strictly (accept_ts_prev < accept_ts AND finish_ts_prev > accept_ts).
    --    Completions (delta=-1, ev_ord=1) at ts <= t precede arrivals (delta=+1, ev_ord=2) at t.
    sweep_events AS (
        SELECT courier_id, finish_ts AS ev_ts, 1 AS ev_ord, -1::INTEGER AS delta
        FROM raw_orders
        UNION ALL
        SELECT courier_id, accept_ts AS ev_ts, 2 AS ev_ord, 1::INTEGER AS delta
        FROM raw_orders
    ),
    sweep_ts_agg AS (
        SELECT
            courier_id,
            ev_ts,
            ev_ord,
            SUM(delta)::INTEGER AS net_delta
        FROM sweep_events
        GROUP BY 1, 2, 3
    ),
    sweep_running AS (
        SELECT
            courier_id,
            ev_ts,
            ev_ord,
            SUM(net_delta) OVER (
                PARTITION BY courier_id
                ORDER BY ev_ts, ev_ord
                ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
            ) AS unfinished_before_ts
        FROM sweep_ts_agg
    ),
    courier_backlog AS (
        SELECT
            courier_id,
            ev_ts AS accept_ts,
            GREATEST(0, COALESCE(unfinished_before_ts, 0))::INTEGER AS courier_unfinished_backlog_at_accept
        FROM sweep_running
        WHERE ev_ord = 2
    ),

    -- Same-timestamp dispatch batch size & strictly prior orders accepted earlier today (< accept_ts)
    courier_ts_counts AS (
        SELECT
            courier_id,
            accept_date,
            accept_ts,
            COUNT(*)::INTEGER AS courier_same_ts_batch_size
        FROM raw_orders
        GROUP BY 1, 2, 3
    ),
    courier_today_cum AS (
        SELECT
            courier_id,
            accept_date,
            accept_ts,
            courier_same_ts_batch_size,
            COALESCE(
                SUM(courier_same_ts_batch_size) OVER (
                    PARTITION BY courier_id, accept_date
                    ORDER BY accept_ts
                    ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
                ),
                0
            )::INTEGER AS courier_prior_orders_today
        FROM courier_ts_counts
    ),

    -- 2. Strictly past rolling H3 Res-7 congestion (< accept_ts; never current accept_hour!)
    h3_hourly AS (
        SELECT
            h3_res7,
            STRPTIME('2022-' || SUBSTR(ds, 1, 2) || '-' || SUBSTR(ds, 3, 2), '%Y-%m-%d')::DATE AS op_date,
            accept_hour::INTEGER AS op_hour,
            order_count::DOUBLE AS ord_cnt,
            active_couriers::DOUBLE AS act_cour
        FROM gold.fact_h3_hourly_ops
        WHERE scenario = '{scenario}' AND city_code = '{city_code}'
    ),
    -- 7-day trailing average for the exact same (h3_res7, op_hour) strictly before op_date
    h3_7d AS (
        SELECT
            h3_res7,
            op_date,
            op_hour,
            COALESCE(
                AVG(ord_cnt) OVER (
                    PARTITION BY h3_res7, op_hour
                    ORDER BY op_date
                    RANGE BETWEEN INTERVAL '7 days' PRECEDING AND INTERVAL '1 day' PRECEDING
                ),
                0.0
            )::FLOAT AS h3_same_hour_prev_7d_mean_orders
        FROM h3_hourly
    ),
    h3_past_1h AS (
        SELECT
            h3_res7,
            op_date AS accept_date,
            (op_hour + 1) AS accept_hour,
            ord_cnt::FLOAT AS h3_orders_prev_1h,
            act_cour::FLOAT AS h3_active_couriers_prev_1h,
            (ord_cnt / GREATEST(act_cour, 1.0))::FLOAT AS h3_load_per_courier_prev_1h
        FROM h3_hourly
        WHERE op_hour < 23
    ),
    h3_past_3h AS (
        SELECT
            a.h3_res7,
            a.op_date AS accept_date,
            h_slot AS accept_hour,
            SUM(a.ord_cnt)::FLOAT AS h3_orders_prev_3h
        FROM h3_hourly AS a
        CROSS JOIN UNNEST([a.op_hour + 1, a.op_hour + 2, a.op_hour + 3]) AS t(h_slot)
        WHERE h_slot BETWEEN 1 AND 23
        GROUP BY 1, 2, 3
    ),

    -- 3. Strictly completed-before-today expanding Bayesian smoothed priors (finish_date < accept_date)
    aoi_daily_fin AS (
        SELECT
            aoi_id,
            finish_date,
            COUNT(*)::DOUBLE AS fin_cnt,
            SUM(target_dwell_min)::DOUBLE AS fin_dwell_sum
        FROM raw_orders
        WHERE aoi_id IS NOT NULL
        GROUP BY 1, 2
    ),
    aoi_cum AS (
        SELECT
            aoi_id,
            finish_date,
            SUM(fin_cnt) OVER (PARTITION BY aoi_id ORDER BY finish_date) AS cum_cnt,
            SUM(fin_dwell_sum) OVER (PARTITION BY aoi_id ORDER BY finish_date) AS cum_dwell_sum
        FROM aoi_daily_fin
    ),
    aoi_asof_dates AS (
        SELECT DISTINCT aoi_id, accept_date FROM raw_orders WHERE aoi_id IS NOT NULL
    ),
    aoi_priors AS (
        SELECT
            d.aoi_id,
            d.accept_date,
            LN(1.0 + COALESCE(c.cum_cnt, 0.0))::FLOAT AS aoi_past_log_vol,
            ((COALESCE(c.cum_dwell_sum, 0.0) + CAST({m_mu0:.6f} AS DOUBLE)) / (COALESCE(c.cum_cnt, 0.0) + CAST({m_val:.6f} AS DOUBLE)))::FLOAT
                AS aoi_past_smoothed_dwell_min
        FROM aoi_asof_dates AS d
        ASOF LEFT JOIN aoi_cum AS c
            ON d.aoi_id = c.aoi_id
            AND c.finish_date < d.accept_date
    ),

    courier_daily_fin AS (
        SELECT
            courier_id,
            finish_date,
            COUNT(*)::DOUBLE AS fin_cnt,
            SUM(target_dwell_min)::DOUBLE AS fin_dwell_sum
        FROM raw_orders
        GROUP BY 1, 2
    ),
    courier_cum AS (
        SELECT
            courier_id,
            finish_date,
            SUM(fin_cnt) OVER (PARTITION BY courier_id ORDER BY finish_date) AS cum_cnt,
            SUM(fin_dwell_sum) OVER (PARTITION BY courier_id ORDER BY finish_date) AS cum_dwell_sum
        FROM courier_daily_fin
    ),
    courier_asof_dates AS (
        SELECT DISTINCT courier_id, accept_date FROM raw_orders
    ),
    courier_priors AS (
        SELECT
            d.courier_id,
            d.accept_date,
            ((COALESCE(c.cum_dwell_sum, 0.0) + CAST({m_mu0:.6f} AS DOUBLE)) / (COALESCE(c.cum_cnt, 0.0) + CAST({m_val:.6f} AS DOUBLE)))::FLOAT
                AS courier_past_smoothed_dwell_min
        FROM courier_asof_dates AS d
        ASOF LEFT JOIN courier_cum AS c
            ON d.courier_id = c.courier_id
            AND c.finish_date < d.accept_date
    ),

    -- 4. Static 5-city OSM Road-Network Friction from gold.dim_h3_zone
    roads_zone AS (
        SELECT
            h3_res8,
            CAST(road_segment_count AS FLOAT) AS road_segment_count,
            CAST(major_road_share AS FLOAT) AS major_road_share,
            CAST(
                CASE WHEN road_segment_count > 0
                    THEN CAST(service_road_segments AS DOUBLE) / CAST(road_segment_count AS DOUBLE)
                    ELSE 0.0
                END AS FLOAT
            ) AS service_road_share,
            CAST(bridge_tunnel_share AS FLOAT) AS bridge_tunnel_share,
            CAST(
                CASE WHEN road_segment_count > 0
                    THEN CAST(oneway_segments AS DOUBLE) / CAST(road_segment_count AS DOUBLE)
                    ELSE 0.0
                END AS FLOAT
            ) AS oneway_share,
            CASE WHEN road_segment_count > 0 THEN 1 ELSE 0 END AS has_osm_roads
        FROM gold.dim_h3_zone
        WHERE city_code = '{city_code}'
    )

    SELECT
        o.order_id,
        o.scenario,
        o.city_code,
        o.ds,
        o.aoi_group,
        o.aoi_type_clean,
        o.target_dwell_min,
        -- Tier 1: Haversine baseline
        o.accept_to_stop_km,
        o.has_missing_accept_gps::FLOAT AS has_missing_accept_gps,
        {city_idx}::FLOAT AS city_idx,
        {scen_idx}::FLOAT AS scenario_idx,
        o.accept_hour::FLOAT AS accept_hour,
        o.dow_2022::FLOAT AS dow_2022,
        o.is_weekend_2022::FLOAT AS is_weekend_2022,
        o.is_china_holiday_2022::FLOAT AS is_china_holiday_2022,
        o.has_benign_gps_skew::FLOAT AS has_benign_gps_skew,
        -- Tier 2: Causal backlog, lagged H3 congestion, AOI/courier completed-before-today priors
        ct.courier_same_ts_batch_size::FLOAT AS courier_same_ts_batch_size,
        ct.courier_prior_orders_today::FLOAT AS courier_prior_orders_today,
        cb.courier_unfinished_backlog_at_accept::FLOAT AS courier_unfinished_backlog_at_accept,
        COALESCE(h1.h3_orders_prev_1h, 0.0)::FLOAT AS h3_orders_prev_1h,
        COALESCE(h3.h3_orders_prev_3h, 0.0)::FLOAT AS h3_orders_prev_3h,
        COALESCE(h1.h3_active_couriers_prev_1h, 0.0)::FLOAT AS h3_active_couriers_prev_1h,
        COALESCE(h1.h3_load_per_courier_prev_1h, 0.0)::FLOAT AS h3_load_per_courier_prev_1h,
        COALESCE(h7.h3_same_hour_prev_7d_mean_orders, 0.0)::FLOAT AS h3_same_hour_prev_7d_mean_orders,
        COALESCE(ap.aoi_past_log_vol, 0.0)::FLOAT AS aoi_past_log_vol,
        COALESCE(ap.aoi_past_smoothed_dwell_min, CAST({mu0:.6f} AS FLOAT))::FLOAT AS aoi_past_smoothed_dwell_min,
        COALESCE(cp.courier_past_smoothed_dwell_min, CAST({mu0:.6f} AS FLOAT))::FLOAT AS courier_past_smoothed_dwell_min,
        -- Tier 3: 5-city OSM Road-Network Friction
        COALESCE(rz.road_segment_count, 0.0)::FLOAT AS road_segment_count,
        COALESCE(rz.major_road_share, 0.0)::FLOAT AS major_road_share,
        COALESCE(rz.service_road_share, 0.0)::FLOAT AS service_road_share,
        COALESCE(rz.bridge_tunnel_share, 0.0)::FLOAT AS bridge_tunnel_share,
        COALESCE(rz.oneway_share, 0.0)::FLOAT AS oneway_share,
        COALESCE(rz.has_osm_roads, 0)::FLOAT AS has_osm_roads
    FROM raw_orders AS o
    INNER JOIN courier_backlog AS cb
        ON o.courier_id = cb.courier_id AND o.accept_ts = cb.accept_ts
    INNER JOIN courier_today_cum AS ct
        ON o.courier_id = ct.courier_id
        AND o.accept_date = ct.accept_date
        AND o.accept_ts = ct.accept_ts
    LEFT JOIN h3_past_1h AS h1
        ON o.h3_res7 = h1.h3_res7
        AND o.accept_date = h1.accept_date
        AND o.accept_hour = h1.accept_hour
    LEFT JOIN h3_past_3h AS h3
        ON o.h3_res7 = h3.h3_res7
        AND o.accept_date = h3.accept_date
        AND o.accept_hour = h3.accept_hour
    LEFT JOIN h3_7d AS h7
        ON o.h3_res7 = h7.h3_res7
        AND o.accept_date = h7.op_date
        AND o.accept_hour = h7.op_hour
    LEFT JOIN aoi_priors AS ap
        ON o.aoi_id = ap.aoi_id AND o.accept_date = ap.accept_date
    LEFT JOIN courier_priors AS cp
        ON o.courier_id = cp.courier_id AND o.accept_date = cp.accept_date
    LEFT JOIN roads_zone AS rz
        ON o.h3_res8 = rz.h3_res8
    """


def build_zero_leakage_feature_splits(
    db_path: Path,
    features_dir: Path,
    *,
    memory_limit: str = "4GB",
    threads: int = 8,
) -> dict[str, Any]:
    """Materialize strictly zero-leakage Train/Cal/Test Parquet splits across all 10.65M rows."""
    assert_no_leaky_features(FULL_SOTA_FEATURES)
    t0 = time.perf_counter()
    features_dir.mkdir(parents=True, exist_ok=True)
    parts_dir = features_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(str(db_path), read_only=True)
    con.execute(f"SET memory_limit='{memory_limit}'")
    con.execute(f"SET threads={threads}")

    # Compute Train-only (ds <= '0831') prior mean dwell per (scenario, city_code)
    prior_rows = con.execute(
        f"""
        SELECT scenario, city_code, AVG(effective_dwell_min)::DOUBLE
        FROM gold.fact_fulfillment_sla
        WHERE ds <= '{TRAIN_MAX_DS}'
        GROUP BY 1, 2
        """
    ).fetchall()
    prior_means = {(str(r[0]), str(r[1])): float(r[2]) for r in prior_rows}

    split_counts = {"train": 0, "cal": 0, "test": 0}
    for scenario, cities in (("delivery", DELIVERY_CITIES), ("pickup", PICKUP_CITIES)):
        for city in cities:
            mu0 = prior_means[(scenario, city)]
            part_sql = build_partition_feature_sql(
                scenario=scenario, city_code=city, prior_mean_dwell_min=mu0
            )
            for split_name, predicate in (
                ("train", f"ds <= '{TRAIN_MAX_DS}'"),
                ("cal", f"ds > '{TRAIN_MAX_DS}' AND ds <= '{CAL_MAX_DS}'"),
                ("test", f"ds > '{CAL_MAX_DS}'"),
            ):
                out_file = parts_dir / f"{split_name}_{scenario}_{city}.parquet"
                out_sql = out_file.as_posix().replace("'", "''")
                con.execute(
                    f"""
                    COPY (
                        SELECT * FROM ({part_sql}) AS f
                        WHERE {predicate}
                    ) TO '{out_sql}' (FORMAT PARQUET, COMPRESSION ZSTD)
                    """
                )
                cnt = int(
                    con.execute(f"SELECT COUNT(*) FROM read_parquet('{out_sql}')").fetchone()[0]  # type: ignore[index]
                )
                split_counts[split_name] += cnt

    con.close()
    total_rows = sum(split_counts.values())
    return {
        "features_dir": features_dir.as_posix(),
        "parts_dir": parts_dir.as_posix(),
        "split_boundaries": {
            "train": f"0501..{TRAIN_MAX_DS}",
            "cal": f"0901..{CAL_MAX_DS}",
            "test": "1001..1031",
        },
        "split_counts": split_counts,
        "total_rows": total_rows,
        "feature_tiers": {
            "tier1_haversine_count": len(HAVERSINE_BASELINE_FEATURES),
            "tier2_congestion_aoi_backlog_count": len(CONGESTION_AOI_BACKLOG_FEATURES),
            "tier3_full_with_roads_count": len(FULL_SOTA_FEATURES),
        },
        "runtime_sec": round(time.perf_counter() - t0, 2),
    }
