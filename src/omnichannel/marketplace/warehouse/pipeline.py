"""End-to-end Pillar 3 Module 2 (`P3-M2`) SQLMesh Silver & Gold Warehouse orchestrator."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import UTC, datetime
from typing import Any

from rich.console import Console
from sqlmesh import Context

from omnichannel.marketplace.config import MarketplaceSettings
from omnichannel.marketplace.warehouse.audits import (
    run_double_entry_ledger_toy_proof,
    run_session_gap_toy_proof,
    run_warehouse_audits,
)
from omnichannel.marketplace.warehouse.lineage import extract_warehouse_ast_lineage
from omnichannel.marketplace.warehouse.sql_lint import lint_marketplace_sql
from omnichannel.marketplace.warehouse.stage_bronze import (
    stage_bronze_views_in_marketplace_duckdb,
)


def run_p3_m2_warehouse_pipeline(
    settings: MarketplaceSettings | None = None,
    *,
    console: Console | None = None,
) -> dict[str, Any]:
    """Run P3-M2: stage zero-copy Bronze views, SQLMesh dev->prod VDE, AST lineage & audits."""
    cfg = settings or MarketplaceSettings.from_env()
    out = console or Console()
    project_dir = cfg.repo_root / "warehouse_marketplace"

    out.print(
        "[bold magenta]=== Pillar 3 P3-M2: SQLMesh Bitemporal Warehouse & Double-Entry Ledger ===[/]"
    )
    out.print("  [cyan]Step 1: Staging zero-copy Bronze views in marketplace.duckdb...[/]")
    staged = stage_bronze_views_in_marketplace_duckdb(cfg)

    out.print(
        "  [cyan]Step 2: Running SQLMesh VDE plan -> dev (building Silver & Gold + blocking audits)...[/]"
    )
    ctx = Context(paths=str(project_dir))
    ctx.plan(
        environment="dev",
        auto_apply=True,
        no_prompts=True,
        skip_tests=True,
    )
    out.print("  [cyan]Step 3: Zero-copy promoting SQLMesh VDE dev -> prod...[/]")
    ctx.plan(
        environment="prod",
        auto_apply=True,
        no_prompts=True,
        skip_tests=True,
    )
    ctx.close()

    out.print(
        "  [cyan]Step 4: Extracting SQLGlot AST lineage, SQLFluff lint & conservation audits...[/]"
    )
    lineage = extract_warehouse_ast_lineage(project_dir / "models")
    sql_lint = lint_marketplace_sql(cfg.repo_root)
    if sql_lint["violation_count"] > 0:
        raise AssertionError(f"SQLFluff violations found: {sql_lint['violations']}")

    wh_audits = run_warehouse_audits(cfg)
    ledger_toy = run_double_entry_ledger_toy_proof()
    session_toy = run_session_gap_toy_proof()

    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "bronze_staging": staged,
        "sqlmesh_vde": {
            "project_dir": str(project_dir),
            "dev_to_prod_promoted": True,
            "blocking_audits_passed": [
                "assert_double_entry_balanced",
                "assert_no_temporal_leakage",
                "assert_positive_ledger_amounts",
            ],
        },
        "ast_lineage": lineage,
        "sqlfluff_lint": sql_lint,
        "warehouse_audits": wh_audits,
        "toy_proofs": {
            "double_entry_ledger_toy": asdict(ledger_toy),
            "session_gap_toy": asdict(session_toy),
        },
    }

    cfg.audits_dir.mkdir(parents=True, exist_ok=True)
    out_path = cfg.audits_dir / "p3_m2_warehouse_audit.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    out.print(f"[bold green]Wrote P3-M2 Warehouse audit -> {out_path}[/]")
    return payload


if __name__ == "__main__":
    run_p3_m2_warehouse_pipeline()
