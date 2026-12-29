"""Pillar 2 Module 2 (`P2-M2`) tests: SQLMesh VDE dev->prod on 20-row toy dataset,
exact 08:00-20:00 daily dwell SQL math, explicit off-hours handling, EPSG:3857->WGS-84,
20-ping trajectory kinematics, and SQLGlot AST column lineage."""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from pathlib import Path

import duckdb
import numpy as np
import polars as pl
import pytest
from sqlmesh.core.context import Context

from omnichannel.config import Settings
from omnichannel.fulfillment.warehouse.lineage_and_audits import (
    extract_sqlmesh_model_lineage,
    run_lade_warehouse_audits,
)
from omnichannel.fulfillment.warehouse.pipeline import stage_bronze_views_in_duckdb
from omnichannel.fulfillment.warehouse.roads_h3 import epsg3857_to_wgs84
from omnichannel.fulfillment.warehouse.trajectory_kinematics import (
    compute_kinematics_from_arrays,
)


def _build_20_row_toy_bronze_parquet(path: Path) -> None:
    """20-row deterministic Bronze Parquet covering daytime, overnight, off-hours-only, weekend, holiday."""
    rows: list[dict[str, object]] = []
    # Rows 1-10: Standard daytime (Mon 2022-09-05, 09:00 -> 10:00 = 60m active, 0m off-hours)
    for i in range(1, 11):
        acc = datetime(2022, 9, 5, 9, 0) + timedelta(minutes=5 * i)
        fin = acc + timedelta(minutes=60)
        rows.append(
            {
                "order_id": i,
                "scenario": "delivery",
                "city_code": "hz",
                "region_id": 1,
                "courier_id": 100 + (i % 3),
                "aoi_id": 10,
                "aoi_type": 14,
                "ds": "0905",
                "accept_ts": acc,
                "finish_ts": fin,
                "accept_gps_ts": acc,
                "time_window_start_ts": None,
                "time_window_end_ts": None,
                "raw_elapsed_sec": 3600,
                "has_benign_gps_skew": False,
                "is_overnight_span": False,
                "early_pickup_flag": False,
                "is_late_sla_breach": False,
                "has_missing_accept_gps": False,
                "has_missing_finish_gps": False,
                "h3_res7": "87309a42dffffff",
                "h3_res8": "88309a42d1fffff",
                "h3_res9": "89309a42d13ffff",
                "hilbert_idx": 1000,
                "accept_to_stop_km": 1.2,
                "finish_to_stop_km": 0.1,
            }
        )

    # Rows 11-14: Overnight carry-over (Mon 19:30 -> Tue 08:30: raw 780m, active 60m, off-hours 720m)
    for i in range(11, 15):
        rows.append(
            {
                **rows[0],
                "order_id": i,
                "scenario": "pickup",
                "accept_ts": datetime(2022, 9, 5, 19, 30),
                "finish_ts": datetime(2022, 9, 6, 8, 30),
                "accept_gps_ts": datetime(2022, 9, 5, 19, 29),
                "time_window_start_ts": datetime(2022, 9, 5, 19, 30),
                "time_window_end_ts": datetime(2022, 9, 6, 10, 0),
                "raw_elapsed_sec": 780 * 60,
                "has_benign_gps_skew": True,
                "is_overnight_span": True,
            }
        )

    # Rows 15-16: Off-hours-only (Mon 20:15 -> 20:45: raw 30m, active 0m, effective MUST be 30m!)
    for i in range(15, 17):
        rows.append(
            {
                **rows[0],
                "order_id": i,
                "scenario": "delivery",
                "accept_ts": datetime(2022, 9, 5, 20, 15),
                "finish_ts": datetime(2022, 9, 5, 20, 45),
                "accept_gps_ts": datetime(2022, 9, 5, 20, 15),
                "raw_elapsed_sec": 30 * 60,
            }
        )

    # Rows 17-18: Saturday 2022-09-03 daytime (active 60m under 7-day primary; 0m under Mon-Fri sensitivity)
    for i in range(17, 19):
        rows.append(
            {
                **rows[0],
                "order_id": i,
                "scenario": "pickup",
                "ds": "0903",
                "accept_ts": datetime(2022, 9, 3, 10, 0),
                "finish_ts": datetime(2022, 9, 3, 11, 0),
                "accept_gps_ts": datetime(2022, 9, 3, 10, 0),
                "time_window_start_ts": datetime(2022, 9, 3, 10, 0),
                "time_window_end_ts": datetime(2022, 9, 3, 10, 30),
                "raw_elapsed_sec": 3600,
                "is_late_sla_breach": True,
            }
        )

    # Rows 19-20: Labor Day holiday 2022-05-01 early pickups (active 45m; sensitivity=0m)
    for i in range(19, 21):
        rows.append(
            {
                **rows[0],
                "order_id": i,
                "scenario": "pickup",
                "ds": "0501",
                "accept_ts": datetime(2022, 5, 1, 14, 0),
                "finish_ts": datetime(2022, 5, 1, 14, 45),
                "accept_gps_ts": datetime(2022, 5, 1, 14, 0),
                "time_window_start_ts": datetime(2022, 5, 1, 15, 0),
                "time_window_end_ts": datetime(2022, 5, 1, 17, 0),
                "raw_elapsed_sec": 45 * 60,
                "early_pickup_flag": True,
            }
        )

    pl.DataFrame(rows).with_columns(pl.col("hilbert_idx").cast(pl.UInt64)).write_parquet(path)


def test_epsg3857_inverse_projection_hangzhou() -> None:
    # Real Hangzhou coordinate from road-network/roads.csv sample row 1
    lat, lng = epsg3857_to_wgs84(13373499.140421594, 3538916.294798451)
    assert math.isclose(lat, 30.27, abs_tol=0.05)
    assert math.isclose(lng, 120.14, abs_tol=0.05)


def test_20_row_sqlmesh_vde_and_dwell_conservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run full SQLMesh VDE (dev -> prod) on a 20-row toy Parquet and verify exact dwell math."""
    events_parquet = tmp_path / "events.parquet"
    roads_parquet = tmp_path / "roads_h3.parquet"
    db_path = tmp_path / "lade_test.duckdb"

    _build_20_row_toy_bronze_parquet(events_parquet)
    pl.DataFrame(
        [
            {
                "h3_res8": "88309a42d1fffff",
                "city_code": "hz",
                "road_segment_count": 42,
                "major_road_segments": 12,
                "service_road_segments": 20,
                "bridge_tunnel_segments": 2,
                "oneway_segments": 8,
            }
        ]
    ).write_parquet(roads_parquet)

    stage_bronze_views_in_duckdb(db_path, events_parquet, roads_parquet)
    monkeypatch.setenv("OME_LADE_WAREHOUSE_DB_PATH", str(db_path))

    repo_root = Settings.from_env().repo_root
    ctx = Context(paths=repo_root / "warehouse_lade")
    ctx.plan(environment="dev", auto_apply=True, no_prompts=True, skip_tests=True)
    ctx.plan(environment="prod", auto_apply=True, no_prompts=True, skip_tests=True)
    ctx.close()

    con = duckdb.connect(str(db_path), read_only=True)
    audits = run_lade_warehouse_audits(con, expected_clean_rows=20)
    assert audits["all_passed"] is True, audits["checks"]

    emp = audits["empirical_summary"]
    # Overnight rows (11-14): naive = 780m, effective = 60m -> exact 13.0x inflation
    assert emp["overnight_mean_naive_raw_min"] == pytest.approx(780.0)
    assert emp["overnight_mean_effective_dwell_min"] == pytest.approx(60.0)
    assert emp["overnight_naive_inflation_ratio"] == pytest.approx(13.0)

    # Off-hours-only rows (15-16): explicitly preserved at 30.0m, NOT clamped to 0!
    assert emp["off_hours_only_rows"] == 2
    off_hrs_mins = con.execute(
        "SELECT effective_dwell_min FROM gold.fact_fulfillment_sla WHERE is_off_hours_only"
    ).fetchall()
    assert [r[0] for r in off_hrs_mins] == [30.0, 30.0]

    # Weekend (2 rows) + Labor Day holiday (2 rows) = 4 rows
    assert emp["weekend_or_holiday_rows_2022"] == 4

    # Road join coverage on dim_h3_zone = 100%
    assert emp["roads_h3_zone_coverage"]["order_weighted_road_coverage_pct"] == pytest.approx(100.0)
    con.close()


def test_toy_trajectory_kinematics_stationary_walk_transit_and_teleport() -> None:
    """Hand-verifiable 6-ping trajectory proving exact stationary, walk, transit & teleport splits."""
    # Courier 0, ds 321, 5 intervals of 20 seconds each:
    #   Interval 1: 0 m / 20s = 0.0 m/s -> stationary (20s)
    #   Interval 2: 20 m / 20s = 1.0 m/s -> slow_walk (20s)
    #   Interval 3: 100 m / 20s = 5.0 m/s (18 km/h) -> active_transit (20s)
    #   Interval 4: 200 m / 20s = 10.0 m/s (36 km/h) -> active_transit (20s)
    #   Interval 5: 1000 m / 20s = 50.0 m/s -> teleport spike (excluded!)
    postman = np.zeros(6, dtype=np.int32)
    ds = np.full(6, 321, dtype=np.int16)
    secs = np.array([0, 20, 40, 60, 80, 100], dtype=np.int32)
    lat_m = np.array([1000.0, 1000.0, 1020.0, 1120.0, 1320.0, 2320.0], dtype=np.float64)
    lng_m = np.full(6, 5000.0, dtype=np.float64)

    res = compute_kinematics_from_arrays(postman, ds, secs, lat_m, lng_m)
    assert res["valid_clean_intervals"] == 4
    assert res["teleport_spike_intervals"] == 1
    assert res["stationary_dwell_pct"] == pytest.approx(25.0)
    assert res["slow_walk_pct"] == pytest.approx(25.0)
    assert res["active_transit_pct"] == pytest.approx(50.0)
    assert res["median_active_transit_kmh"] == pytest.approx(27.0)  # median of 18 & 36 km/h


def test_sqlglot_ast_lineage_parses_all_lade_models() -> None:
    repo_root = Settings.from_env().repo_root
    lineage = extract_sqlmesh_model_lineage(repo_root / "warehouse_lade" / "models")
    assert lineage["model_count"] == 8
    assert "silver.int_lade_business_dwell" in lineage["models"]
    assert "gold.fact_fulfillment_sla" in lineage["models"]
    assert "gold.fact_h3_hourly_ops" in lineage["models"]
    assert "gold.dim_h3_zone" in lineage["models"]
