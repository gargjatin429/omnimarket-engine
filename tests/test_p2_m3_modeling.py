"""Pillar 2 Module 3 (`P2-M3`) tests:
1. Static leakage guard rejecting post-acceptance columns (`finish_to_stop_km`, etc.).
2. Counterfactual future-shift proof on causal courier backlog, lagged H3 congestion &
   completed-before-today AOI/courier priors (proving zero temporal leakage bit-for-bit!).
3. Synthetic 4D Gumbel R-Vine ground-truth toy proof (outperforming Fair Gaussian & Independence).
4. Heteroscedastic 2-stratum Mondrian CQR vs. Global MAPIE vs. Fair Gaussian toy proof.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import duckdb
import pytest

from omnichannel.fulfillment.modeling.conformal_eta import run_mondrian_conformal_toy_proof
from omnichannel.fulfillment.modeling.features import (
    CONGESTION_AOI_BACKLOG_FEATURES,
    FULL_SOTA_FEATURES,
    HAVERSINE_BASELINE_FEATURES,
    assert_no_leaky_features,
    build_partition_feature_sql,
)
from omnichannel.fulfillment.modeling.rvine_tail_risk import run_rvine_synthetic_toy_proof


def test_forbidden_leaky_columns_blocked() -> None:
    assert_no_leaky_features(HAVERSINE_BASELINE_FEATURES)
    assert_no_leaky_features(CONGESTION_AOI_BACKLOG_FEATURES)
    assert_no_leaky_features(FULL_SOTA_FEATURES)

    for leaky_col in ("finish_to_stop_km", "finish_ts", "is_late_sla_breach", "sla_margin_sec"):
        with pytest.raises(ValueError, match="Temporal leakage violation"):
            assert_no_leaky_features([*FULL_SOTA_FEATURES, leaky_col])


def _seed_mini_warehouse_for_leakage_test(
    db_path: Path,
    *,
    future_dwell_day2: float,
    future_finish_order1: datetime,
) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(str(db_path))
    con.execute("CREATE SCHEMA IF NOT EXISTS gold")
    con.execute(
        """
        CREATE OR REPLACE TABLE gold.fact_fulfillment_sla (
            order_id BIGINT, scenario VARCHAR, city_code VARCHAR, courier_id BIGINT,
            aoi_id BIGINT, aoi_type BIGINT, ds VARCHAR, accept_ts TIMESTAMP, finish_ts TIMESTAMP,
            accept_hour INTEGER, h3_res7 VARCHAR, h3_res8 VARCHAR,
            accept_to_stop_km DOUBLE, effective_dwell_min DOUBLE,
            is_weekend_2022 BOOLEAN, is_china_holiday_2022 BOOLEAN,
            has_benign_gps_skew BOOLEAN, has_missing_accept_gps BOOLEAN
        )
        """
    )
    # 4 orders for courier 10 across 2 days:
    #   Order 1: Day 1 (09-05) 08:00 -> finishes at future_finish_order1 (either 10:00 or 16:00 — both > 09:00!)
    #   Order 2: Day 1 (09-05) 08:30 -> finishes at 08:50 (completed BEFORE 09:00!)
    #   Order 3: Day 1 (09-05) 09:00 -> finishes at 11:00 (at 09:00, Order 1 is unfinished => backlog MUST be 1!)
    #   Order 4: Day 1 (09-05) 19:30 -> overnight carry-over finishing Day 2 (09-06) 08:30 (dwell = future_dwell_day2!)
    #   Order 5: Day 2 (09-06) 09:00 -> finishes Day 2 10:00 (Order 4 finished on Day 2, NOT < Day 2, so Order 4 MUST NOT leak into Day 2's prior!)
    rows = [
        (
            1,
            "delivery",
            "hz",
            10,
            50,
            1,
            "0905",
            datetime(2022, 9, 5, 8, 0),
            future_finish_order1,
            8,
            "h7a",
            "h8a",
            1.5,
            60.0,
            False,
            False,
            False,
            False,
        ),
        (
            2,
            "delivery",
            "hz",
            10,
            50,
            1,
            "0905",
            datetime(2022, 9, 5, 8, 30),
            datetime(2022, 9, 5, 8, 50),
            8,
            "h7a",
            "h8a",
            1.0,
            20.0,
            False,
            False,
            False,
            False,
        ),
        (
            3,
            "delivery",
            "hz",
            10,
            50,
            1,
            "0905",
            datetime(2022, 9, 5, 9, 0),
            datetime(2022, 9, 5, 11, 0),
            9,
            "h7a",
            "h8a",
            2.0,
            120.0,
            False,
            False,
            False,
            False,
        ),
        (
            4,
            "delivery",
            "hz",
            10,
            50,
            1,
            "0905",
            datetime(2022, 9, 5, 19, 30),
            datetime(2022, 9, 6, 8, 30),
            19,
            "h7a",
            "h8a",
            2.5,
            future_dwell_day2,
            False,
            False,
            False,
            False,
        ),
        (
            5,
            "delivery",
            "hz",
            10,
            50,
            1,
            "0906",
            datetime(2022, 9, 6, 9, 0),
            datetime(2022, 9, 6, 10, 0),
            9,
            "h7a",
            "h8a",
            1.2,
            60.0,
            False,
            False,
            False,
            False,
        ),
    ]
    con.executemany(
        "INSERT INTO gold.fact_fulfillment_sla VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        rows,
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE gold.fact_h3_hourly_ops AS
        SELECT
            scenario, city_code, h3_res7, ds, accept_hour,
            COUNT(*)::BIGINT AS order_count,
            COUNT(DISTINCT courier_id)::BIGINT AS active_couriers
        FROM gold.fact_fulfillment_sla
        GROUP BY 1, 2, 3, 4, 5
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE gold.dim_h3_zone AS
        SELECT 'hz' AS city_code, 'h8a' AS h3_res8, 100::BIGINT AS road_segment_count,
               0.30::DOUBLE AS major_road_share, 50::BIGINT AS service_road_segments,
               0.05::DOUBLE AS bridge_tunnel_share, 20::BIGINT AS oneway_segments
        """
    )
    return con


def test_causal_backlog_and_counterfactual_future_shift_zero_leakage(tmp_path: Path) -> None:
    """Prove exact causal backlog + counterfactual invariance when future targets/finishes change."""
    sql = build_partition_feature_sql(
        scenario="delivery", city_code="hz", prior_mean_dwell_min=100.0
    )

    con_a = _seed_mini_warehouse_for_leakage_test(
        tmp_path / "a.duckdb",
        future_dwell_day2=50.0,
        future_finish_order1=datetime(2022, 9, 5, 10, 0),
    )
    res_a = con_a.execute(f"SELECT * FROM ({sql}) ORDER BY order_id").df()
    con_a.close()

    # Counterfactual world B:
    #   1) Order 1 finishes much later (16:00 instead of 10:00 — still strictly > 09:00!)
    #   2) Overnight Order 4 (finishing Day 2) has a 100x extreme dwell (5,000 min instead of 50 min!)
    con_b = _seed_mini_warehouse_for_leakage_test(
        tmp_path / "b.duckdb",
        future_dwell_day2=5000.0,
        future_finish_order1=datetime(2022, 9, 5, 16, 0),
    )
    res_b = con_b.execute(f"SELECT * FROM ({sql}) ORDER BY order_id").df()
    con_b.close()

    # Hand-verified exact backlog at Order 3 (Day 1, 09:00):
    #   Order 1 (08:00->10:00/16:00) is UNFINISHED; Order 2 (08:30->08:50) FINISHED => backlog == 1!
    ord3_a = res_a.loc[res_a["order_id"] == 3].iloc[0]
    ord3_b = res_b.loc[res_b["order_id"] == 3].iloc[0]
    assert ord3_a["courier_unfinished_backlog_at_accept"] == pytest.approx(1.0)
    assert ord3_a["courier_prior_orders_today"] == pytest.approx(2.0)
    assert ord3_a["h3_orders_prev_1h"] == pytest.approx(2.0)  # Hour 8 had Orders 1 & 2

    # Counterfactual invariance for Order 3 (shifting Order 1's future finish 10:00->16:00 leaks ZERO info!)
    for col in FULL_SOTA_FEATURES:
        assert ord3_a[col] == pytest.approx(ord3_b[col], nan_ok=True), f"Leaked feature {col}!"

    # Counterfactual invariance for Order 5 (Day 2): overnight Order 4 finished on Day 2 (NOT < Day 2),
    # so changing Order 4's dwell 50m -> 5,000m MUST NOT change Order 5's AOI or courier priors!
    ord5_a = res_a.loc[res_a["order_id"] == 5].iloc[0]
    ord5_b = res_b.loc[res_b["order_id"] == 5].iloc[0]
    assert ord5_a["aoi_past_smoothed_dwell_min"] == pytest.approx(
        ord5_b["aoi_past_smoothed_dwell_min"]
    )
    assert ord5_a["courier_past_smoothed_dwell_min"] == pytest.approx(
        ord5_b["courier_past_smoothed_dwell_min"]
    )
    # Exact hand math on Day 2 prior: Orders 1, 2, 3 finished on Day 1 (sum = 60+20+120 = 200, n = 3),
    # m = 20, mu0 = 100 => (200 + 20*100) / (3 + 20) = 2200 / 23 = 95.65217...
    assert ord5_a["aoi_past_smoothed_dwell_min"] == pytest.approx(2200.0 / 23.0, abs=1e-4)


def test_rvine_ground_truth_gumbel_tail_crash_recovery() -> None:
    """Prove R-Vine beats Fair Gaussian & Independence on ground-truth Gumbel upper-tail crashes."""
    res = run_rvine_synthetic_toy_proof(seed=42)
    ll = res["out_of_time_loglik"]
    assert ll["sota_rvine_copula"] > ll["fair_gaussian_copula"] + 500.0

    # At q=0.95, Naive Independence (0.000125) and Fair Gaussian underestimate 3-way co-crash;
    # R-Vine must have strictly smaller absolute bias than Fair Gaussian!
    bias = res["q95_3way_tail_bias_pct"]
    assert abs(bias["sota_rvine_bias_pct"]) < abs(bias["fair_gaussian_bias_pct"])
    assert abs(bias["sota_rvine_bias_pct"]) < 15.0

    # Tree-1 fitted pairs must capture strong non-zero upper-tail dependence (true = 0.7401)
    max_lam_u = max(p["upper_tail_lambda_u"] for p in res["rvine_tree1_pairs"])
    assert max_lam_u > 0.55


def test_mondrian_cqr_beats_global_mapie_and_gaussian_on_heteroscedastic_toy() -> None:
    """Prove Mondrian CQR fixes worst-stratum under-coverage and achieves best Winkler Score."""
    res = run_mondrian_conformal_toy_proof(seed=42)
    gauss = res["fair_unscaled_gaussian"]
    g_mapie = res["global_mapie_conformal"]
    m_cqr = res["mondrian_cqr_sota"]

    # Both Global Gaussian and Global MAPIE suffer large conditional coverage distortion
    # across the heteroscedastic strata (over-covering calm_jilin to ~100%, under-covering mountain_cq)
    assert gauss["worst_city_scenario_coverage_pct"] < 88.5
    assert g_mapie["worst_city_scenario_coverage_pct"] < 87.0

    # Mondrian CQR restores balanced ~90% conditional coverage on BOTH strata & wins Winkler Score
    assert m_cqr["worst_city_scenario_coverage_pct"] >= 88.0
    assert m_cqr["max_city_scenario_abs_gap_pp"] < gauss["max_city_scenario_abs_gap_pp"]
    assert m_cqr["max_city_scenario_abs_gap_pp"] < g_mapie["max_city_scenario_abs_gap_pp"]
    assert m_cqr["winkler_score_min"] < gauss["winkler_score_min"]
    assert m_cqr["winkler_score_min"] < g_mapie["winkler_score_min"]
