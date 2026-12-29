"""End-to-end Pillar 2 Module 2 (`P2-M2`) SQLMesh Warehouse & Trajectory Kinematics Pipeline.

Executes on local CPU under strict 4 GB DuckDB / 16 GB RAM caps:
  1. Projects `road-network/roads.csv` (531K EPSG:3857 segments) -> H3 Res-8 Parquet.
  2. Stages zero-copy `bronze.lade_events` & `bronze.lade_roads_h3` views in `data/warehouse/lade.duckdb`.
  3. Runs SQLMesh Virtual Data Environments (`dev` -> zero-copy `prod`) with blocking WAP audits.
  4. Runs the independent 51.12M-ping 20s trajectory kinematics benchmark (stationary-dwell % vs.
     active-transit %) and materializes `gold.fact_trajectory_kinematics_summary`.
  5. Extracts SQLGlot AST column-level lineage & executes conservation / zero-fanout / sensitivity audits.

Usage:
    uv run python -m omnichannel.fulfillment.warehouse.pipeline
"""

from __future__ import annotations

import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
from rich.console import Console
from rich.table import Table
from sqlmesh.core.context import Context

from omnichannel.config import Settings
from omnichannel.fulfillment.warehouse.lineage_and_audits import (
    extract_sqlmesh_model_lineage,
    run_lade_warehouse_audits,
)
from omnichannel.fulfillment.warehouse.roads_h3 import build_roads_h3_summary
from omnichannel.fulfillment.warehouse.trajectory_kinematics import (
    run_trajectory_kinematics_benchmark,
)


def stage_bronze_views_in_duckdb(
    db_path: Path,
    events_glob: Path,
    roads_h3_parquet: Path,
    *,
    memory_limit: str = "4GB",
    threads: int = 8,
) -> None:
    """Create zero-copy DuckDB views over Bronze Parquet partitions for SQLMesh consumption."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db_path))
    con.execute(f"SET memory_limit='{memory_limit}'")
    con.execute(f"SET threads={threads}")
    con.execute("CREATE SCHEMA IF NOT EXISTS bronze")

    ev_sql = events_glob.as_posix().replace("'", "''")
    rd_sql = roads_h3_parquet.as_posix().replace("'", "''")

    con.execute(
        f"""
        CREATE OR REPLACE VIEW bronze.lade_events AS
        SELECT
            order_id,
            scenario,
            city_code,
            region_id,
            courier_id,
            aoi_id,
            aoi_type,
            ds,
            accept_ts,
            finish_ts,
            accept_gps_ts,
            time_window_start_ts,
            time_window_end_ts,
            raw_elapsed_sec,
            has_benign_gps_skew,
            is_overnight_span,
            early_pickup_flag,
            is_late_sla_breach,
            has_missing_accept_gps,
            has_missing_finish_gps,
            h3_res7,
            h3_res8,
            h3_res9,
            hilbert_idx,
            accept_to_stop_km,
            finish_to_stop_km
        FROM read_parquet('{ev_sql}')
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE VIEW bronze.lade_roads_h3 AS
        SELECT * FROM read_parquet('{rd_sql}')
        """
    )
    con.close()


def run_p2_m2_warehouse_pipeline(
    settings: Settings,
    *,
    skip_trajectory_benchmark: bool = False,
    console: Console | None = None,
) -> dict[str, Any]:
    """Execute the full Pillar 2 Module 2 SQLMesh Silver/Gold + Kinematics pipeline."""
    out = console or Console()
    t_start = time.perf_counter()

    bronze_root = settings.bronze_dir / "lade"
    events_glob = bronze_root / "events" / "**" / "*.parquet"
    roads_h3_path = bronze_root / "roads_h3_res8.parquet"
    db_path = (settings.warehouse_dir / "lade.duckdb").resolve()
    sqlmesh_root = settings.repo_root / "warehouse_lade"

    # 1. Project roads.csv (EPSG:3857 -> WGS-84 -> H3 Res-8)
    out.print(
        "[cyan]Step 1/5:[/cyan] Projecting road-network/roads.csv (531K segments) -> H3 Res-8 ..."
    )
    roads_summary = build_roads_h3_summary(
        settings.raw_lade_dir / "road-network" / "roads.csv",
        roads_h3_path,
        memory_limit=settings.duckdb_memory_limit,
        threads=settings.duckdb_threads,
    )

    # 2. Stage zero-copy Bronze views in DuckDB
    out.print(
        "[cyan]Step 2/5:[/cyan] Staging zero-copy Bronze views in data/warehouse/lade.duckdb ..."
    )
    stage_bronze_views_in_duckdb(
        db_path,
        events_glob,
        roads_h3_path,
        memory_limit=settings.duckdb_memory_limit,
        threads=settings.duckdb_threads,
    )

    # 3. Run SQLMesh VDE dev -> zero-copy prod
    out.print(
        "[cyan]Step 3/5:[/cyan] Running SQLMesh VDE (dev -> zero-copy prod) with WAP audits ..."
    )
    os.environ["OME_LADE_WAREHOUSE_DB_PATH"] = str(db_path)
    ctx = Context(paths=sqlmesh_root)
    ctx.plan(environment="dev", auto_apply=True, no_prompts=True, skip_tests=True)
    ctx.plan(environment="prod", auto_apply=True, no_prompts=True, skip_tests=True)
    ctx.close()

    # 4. Run independent 51.12M-ping 20s trajectory kinematics benchmark
    traj_parquet = bronze_root / "trajectory_kinematics_summary.parquet"
    if skip_trajectory_benchmark:
        traj_summary: dict[str, Any] = {"skipped": True}
    else:
        out.print(
            "[cyan]Step 4/5:[/cyan] Running independent 51.12M-ping 20s trajectory kinematics benchmark ..."
        )
        traj_summary = run_trajectory_kinematics_benchmark(
            settings.raw_lade_dir
            / "data_with_trajectory_20s"
            / "courier_detailed_trajectory_20s.pkl.xz",
            traj_parquet,
        )
        con_t = duckdb.connect(str(db_path))
        con_t.execute(f"SET memory_limit='{settings.duckdb_memory_limit}'")
        con_t.execute(f"SET threads={settings.duckdb_threads}")
        con_t.execute("CREATE SCHEMA IF NOT EXISTS gold")
        tp_sql = traj_parquet.as_posix().replace("'", "''")
        con_t.execute(
            f"CREATE OR REPLACE TABLE gold.fact_trajectory_kinematics_summary AS SELECT * FROM read_parquet('{tp_sql}')"
        )
        con_t.close()

    # 5. Extract SQLGlot AST lineage + run comprehensive warehouse conservation & zero-fanout audits
    out.print(
        "[cyan]Step 5/5:[/cyan] Extracting SQLGlot AST lineage & running Gold warehouse audits ..."
    )
    lineage = extract_sqlmesh_model_lineage(sqlmesh_root / "models")
    con_a = duckdb.connect(str(db_path), read_only=True)
    con_a.execute(f"SET memory_limit='{settings.duckdb_memory_limit}'")
    con_a.execute(f"SET threads={settings.duckdb_threads}")
    audits = run_lade_warehouse_audits(con_a, expected_clean_rows=10_650_805)
    con_a.close()

    if not audits["all_passed"]:
        failed = [c for c in audits["checks"] if not c["passed"]]
        raise RuntimeError(f"P2-M2 warehouse audits failed: {failed}")

    total_runtime = round(time.perf_counter() - t_start, 2)
    report: dict[str, Any] = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "module": "P2-M2",
        "total_runtime_sec": total_runtime,
        "roads_h3_projection": roads_summary,
        "sqlmesh_vde": {
            "database": db_path.as_posix(),
            "environments_promoted": ["dev", "prod"],
            "models_compiled": lineage["model_count"],
        },
        "ast_lineage": lineage,
        "warehouse_audits": audits,
        "trajectory_kinematics_benchmark": traj_summary,
    }

    audit_path = settings.audits_dir / "p2_m2_warehouse_audit.json"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out.print(f"[green]Saved P2-M2 Warehouse audit:[/green] {audit_path} (total {total_runtime}s)")

    emp = audits["empirical_summary"]
    tbl = Table(title="P2-M2 SQLMesh Silver/Gold & Kinematics Summary")
    tbl.add_column("Metric", style="bold")
    tbl.add_column("Value", justify="right")
    tbl.add_row("Gold fact_fulfillment_sla Rows", f"{emp['gold_fact_fulfillment_sla_rows']:,}")
    tbl.add_row("Gold fact_h3_hourly_ops Rows", f"{emp['gold_fact_h3_hourly_ops_rows']:,}")
    tbl.add_row("Mean Naive Raw Elapsed (min)", f"{emp['mean_naive_raw_elapsed_min']:.2f}")
    tbl.add_row(
        "Mean 08:00-20:00 Effective Dwell (min)", f"{emp['mean_primary_effective_dwell_min']:.2f}"
    )
    tbl.add_row("Overnight Naive vs. Effective Ratio", f"{emp['overnight_naive_inflation_ratio']}x")
    tbl.add_row(
        "Off-Hours-Only Orders (Explicit)",
        f"{emp['off_hours_only_rows']:,} ({emp['off_hours_only_pct']}%)",
    )
    tbl.add_row(
        "Order-Weighted OSM Road Coverage",
        f"{emp['roads_h3_zone_coverage']['order_weighted_road_coverage_pct']}%",
    )
    tbl.add_row(
        "Warehouse Conservation Audits", f"{audits['passed_count']}/{audits['total_checks']} PASS"
    )
    if not skip_trajectory_benchmark:
        tbl.add_row("Trajectory Stationary Dwell %", f"{traj_summary['stationary_dwell_pct']}%")
        tbl.add_row("Trajectory Active Transit %", f"{traj_summary['active_transit_pct']}%")
    out.print(tbl)
    return report


def main() -> int:
    settings = Settings.from_env()
    run_p2_m2_warehouse_pipeline(settings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
