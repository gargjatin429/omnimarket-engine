"""Module 2 (Layers 3-4 — SQLMesh Silver & Gold Warehouse) Full-Scale Orchestrator.

Executes end-to-end on local Windows CPU (`4GB` DuckDB RAM cap, zero sampling):
  1. Stage Module 1 Delta 3.x Bronze & Quarantine -> DuckDB `bronze` schema
  2. SQLMesh Virtual Data Environment (`dev`) plan & apply with blocking WAP audits
  3. Zero-copy promotion `dev` -> `prod` (verifying physical snapshot reuse!)
  4. 38-check Conservation, Zero-Fanout, Gap-and-Island, Spine, 4-4-5 & Semantic YAML audit suite
  5. SQLGlot AST Column-Level Lineage export (JSON + Mermaid flowchart)
  6. Static SQLGlot AST Temporal Leakage audit + SQLFluff DuckDB lint check
  7. Writes audited report to `data/audits/mod02_sqlmesh_warehouse_report.json`

Usage:
    uv run python -m omnichannel.warehouse.pipeline
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict
from datetime import UTC, datetime
from typing import Any

import duckdb
from rich.console import Console
from rich.table import Table
from sqlmesh.core.context import Context

from omnichannel.config import Settings
from omnichannel.warehouse.audits import run_warehouse_audit_suite
from omnichannel.warehouse.leakage import (
    audit_sql_models_for_temporal_leakage,
    static_audit_to_dict,
)
from omnichannel.warehouse.lineage import export_column_lineage
from omnichannel.warehouse.sql_lint import run_sqlfluff_on_models
from omnichannel.warehouse.stage_bronze import stage_delta_bronze_to_duckdb


def _collect_warehouse_footprint(settings: Settings, db_path: str) -> dict[str, Any]:
    """Capture verified Silver & Gold table row counts and spell statistics."""
    with duckdb.connect(db_path, read_only=True) as con:
        con.execute(f"SET memory_limit = '{settings.duckdb_memory_limit}'")
        con.execute(f"SET threads = {settings.duckdb_threads}")

        tables = [
            "bronze.daily_sales",
            "bronze.quarantine_events",
            "silver.stg_freshretail_daily",
            "silver.int_temporal_spine",
            "silver.int_stockout_spells",
            "gold.dim_fiscal_calendar",
            "gold.dim_city",
            "gold.dim_store",
            "gold.dim_product",
            "gold.fct_store_sku_daily",
            "gold.fct_stockout_spells",
            "gold.fct_city_sku_daily",
            "gold.fct_city_category_daily",
        ]
        counts = {
            tbl: int(con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]) for tbl in tables
        }

        spell_stats_row = con.execute(
            """
            SELECT
                COUNT(*) AS total_spells,
                ROUND(AVG(spell_duration_hours), 4) AS mean_spell_hours,
                MAX(spell_duration_hours) AS max_spell_hours,
                ROUND(AVG(CAST(is_morning_spell AS DOUBLE)), 4) AS morning_spell_share,
                ROUND(AVG(CAST(is_evening_carryover_spell AS DOUBLE)), 4) AS evening_carryover_share
            FROM gold.fct_stockout_spells
            """
        ).fetchone()

        spine_gap_rows = int(
            con.execute(
                "SELECT COUNT(*) FROM silver.int_temporal_spine WHERE is_observed_row = 0"
            ).fetchone()[0]
        )

    return {
        "row_counts": counts,
        "spine_missing_or_quarantined_slots": spine_gap_rows,
        "stockout_spell_profile": {
            "total_spells": int(spell_stats_row[0]),
            "mean_spell_hours": float(spell_stats_row[1]),
            "max_spell_hours": int(spell_stats_row[2]),
            "morning_spell_share": float(spell_stats_row[3]),
            "evening_carryover_share": float(spell_stats_row[4]),
        },
    }


def run_module2_pipeline(settings: Settings, *, console: Console | None = None) -> dict[str, Any]:
    """Execute full-scale Module 2 SQLMesh Silver & Gold Warehouse pipeline."""
    out = console or Console()
    t_total0 = time.perf_counter()

    warehouse_project_dir = settings.repo_root / "warehouse"
    db_path = (settings.warehouse_dir / "omnimarket.duckdb").resolve()
    semantic_yaml_path = warehouse_project_dir / "semantic" / "metrics.yml"

    out.rule("[bold cyan]Stage 1/5: Stage Delta 3.x Bronze -> DuckDB (`4GB` RAM cap)")
    stage_res = stage_delta_bronze_to_duckdb(settings, duckdb_path=db_path)
    out.print(
        f"[green]Staged Bronze[/green]: {stage_res.daily_rows_staged:,} daily rows + "
        f"{stage_res.quarantine_rows_staged:,} quarantine rows in {stage_res.elapsed_seconds}s"
    )

    out.rule("[bold cyan]Stage 2/5: SQLMesh Virtual Data Environment (`dev` -> zero-copy `prod`)")
    prev_override = os.environ.get("OME_WAREHOUSE_DB_PATH")
    os.environ["OME_WAREHOUSE_DB_PATH"] = str(db_path)
    try:
        ctx = Context(paths=str(warehouse_project_dir))
        t_dev0 = time.perf_counter()
        dev_plan = ctx.plan(
            environment="dev",
            auto_apply=True,
            no_prompts=True,
            skip_tests=True,
        )
        dev_sec = round(time.perf_counter() - t_dev0, 2)

        t_prod0 = time.perf_counter()
        prod_plan = ctx.plan(
            environment="prod",
            auto_apply=True,
            no_prompts=True,
            skip_tests=True,
        )
        prod_sec = round(time.perf_counter() - t_prod0, 2)

        prod_requires_backfill = bool(prod_plan.requires_backfill)
        out.print(
            f"[green]SQLMesh VDE dev[/green] built & audited in {dev_sec}s | "
            f"[green]prod promotion[/green] completed in {prod_sec}s "
            f"(zero-copy snapshot reuse={not prod_requires_backfill})"
        )

        out.rule("[bold cyan]Stage 3/5: SQLGlot AST Column-Level Lineage Export")
        lineage_path = settings.audits_dir / "mod02_column_lineage.json"
        lineage_payload = export_column_lineage(ctx, lineage_path)
        out.print(
            f"[green]Exported AST lineage[/green]: {lineage_payload['traced_columns_count']} Gold columns, "
            f"{lineage_payload['total_unique_lineage_edges']} unique column edges -> {lineage_path}"
        )
        ctx.close()
    finally:
        if prev_override is None:
            os.environ.pop("OME_WAREHOUSE_DB_PATH", None)
        else:
            os.environ["OME_WAREHOUSE_DB_PATH"] = prev_override

    out.rule("[bold cyan]Stage 4/5: 38-Check Conservation, Zero-Fanout, Spell & 4-4-5 Audits")
    audit_report = run_warehouse_audit_suite(
        db_path,
        semantic_yaml_path,
        memory_limit=settings.duckdb_memory_limit,
        threads=settings.duckdb_threads,
    )
    out.print(
        f"[green]Warehouse audits[/green]: {audit_report['passed_audits']}/{audit_report['total_audits']} PASSED"
    )
    if not audit_report["all_passed"]:
        failed = [c for c in audit_report["checks"] if not c["passed"]]
        raise RuntimeError(f"Warehouse audits failed: {failed}")

    out.rule("[bold cyan]Stage 5/5: Static Temporal Leakage AST Check & SQLFluff DuckDB Lint")
    leakage_static = audit_sql_models_for_temporal_leakage(warehouse_project_dir / "models")
    sqlfluff_ok, sqlfluff_out = run_sqlfluff_on_models(
        warehouse_project_dir / "models",
        settings.repo_root / ".sqlfluff",
    )
    footprint = _collect_warehouse_footprint(settings, str(db_path))

    table = Table(title="Module 2 SQLMesh Silver & Gold Warehouse Footprint [Empirical Facts]")
    table.add_column("Table", style="bold")
    table.add_column("Row Count", justify="right")
    for tbl, cnt in footprint["row_counts"].items():
        table.add_row(tbl, f"{cnt:,}")
    out.print(table)

    total_sec = round(time.perf_counter() - t_total0, 2)
    report: dict[str, Any] = {
        "module": "mod-02-sqlmesh-warehouse",
        "generated_utc": datetime.now(UTC).isoformat(),
        "total_elapsed_seconds": total_sec,
        "bronze_stage": asdict(stage_res),
        "sqlmesh_vde": {
            "dev_build_and_audit_seconds": dev_sec,
            "prod_promotion_seconds": prod_sec,
            "prod_zero_copy_snapshot_reuse": not prod_requires_backfill,
            "dev_model_count": len(dev_plan.snapshots),
        },
        "footprint": footprint,
        "audits": audit_report,
        "ast_lineage_summary": {
            "traced_columns_count": lineage_payload["traced_columns_count"],
            "total_unique_lineage_edges": lineage_payload["total_unique_lineage_edges"],
            "output_path": str(lineage_path),
        },
        "temporal_leakage_static": static_audit_to_dict(leakage_static),
        "sqlfluff_passed": sqlfluff_ok,
        "sqlfluff_summary": sqlfluff_out.splitlines()[-1] if sqlfluff_out else "ok",
    }

    settings.audits_dir.mkdir(parents=True, exist_ok=True)
    report_path = settings.audits_dir / "mod02_sqlmesh_warehouse_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out.print(f"[bold green]Module 2 Complete in {total_sec}s -> {report_path}[/bold green]")
    return report


def main() -> int:
    settings = Settings.from_env()
    run_module2_pipeline(settings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
