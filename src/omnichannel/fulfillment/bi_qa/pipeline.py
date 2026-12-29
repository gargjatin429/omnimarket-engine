"""End-to-end Pillar 2 Module 5 (`P2-M5`) Semantic BI Export, PBIP/TMDL Build & 10-Gate Incident Triage.

Usage:
    uv run python -m omnichannel.fulfillment.bi_qa.pipeline
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from typing import Any

from rich.console import Console
from rich.table import Table

from omnichannel.config import Settings
from omnichannel.fulfillment.bi_qa.build_pbip_model import compile_pbip_with_tabular_editor
from omnichannel.fulfillment.bi_qa.export_semantic_tables import export_lade_semantic_gold
from omnichannel.fulfillment.bi_qa.tmdl_and_triage import (
    run_pillar2_incident_triage,
    validate_fulfillment_tmdl,
)


def run_p2_m5_bi_qa_pipeline(
    settings: Settings,
    *,
    console: Console | None = None,
) -> dict[str, Any]:
    """Export lean Gold tables, compile PBIP/TMDL via Tabular Editor 2, run BPA & 10-gate triage."""
    out = console or Console()
    t0 = time.perf_counter()

    db_path = (settings.warehouse_dir / "lade.duckdb").resolve()
    export_dir = (settings.data_dir / "gold" / "lade_semantic").resolve()
    pbip_dir = (settings.repo_root / "bi" / "omnimarket_fulfillment").resolve()
    bpa_rules = (settings.repo_root / "bi" / "bpa" / "omnimarket_bpa_rules.json").resolve()

    out.print(
        "[cyan]Step 1/4:[/cyan] Exporting 12 lean Gold Parquet tables & checking <350 MB VertiPaq ..."
    )
    export_audit = export_lade_semantic_gold(
        db_path,
        export_dir,
        memory_limit=settings.duckdb_memory_limit,
        threads=settings.duckdb_threads,
    )
    out.print(
        f"  [green]OK[/green] Exported {export_audit['table_count']} tables: "
        f"{export_audit['estimated_vertipaq_mb']} MB est. VertiPaq (< 350 MB), "
        f"INT64 zero drift={export_audit['control_totals']['exact_int64_zero_drift']}"
    )

    out.print("[cyan]Step 2/4:[/cyan] Compiling PBIP/TMDL via Tabular Editor 2 & running BPA ...")
    pbip_audit = compile_pbip_with_tabular_editor(export_dir, pbip_dir, bpa_rules)
    out.print(
        f"  [green]OK[/green] Compiled {pbip_audit['tmdl_file_count']} TMDL files, "
        f"BPA violations={pbip_audit['bpa_violation_count']}"
    )

    out.print("[cyan]Step 3/4:[/cyan] Running OS-agnostic TMDL & Epistemic Hygiene validator ...")
    tmdl_audit = validate_fulfillment_tmdl(
        pbip_dir / "omnimarket_fulfillment.SemanticModel" / "definition"
    )

    out.print("[cyan]Step 4/4:[/cyan] Running 10-gate Pillar 2 Automated Incident Triage ...")
    triage_audit = run_pillar2_incident_triage(
        settings.audits_dir,
        settings.manifests_dir,
        tmdl_audit,
        export_audit,
        pbip_audit["bpa_violation_count"],
    )

    total_runtime = round(time.perf_counter() - t0, 2)
    report: dict[str, Any] = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "module": "P2-M5",
        "total_runtime_sec": total_runtime,
        "semantic_export": export_audit,
        "pbip_tmdl_and_bpa": pbip_audit,
        "tmdl_governance_audit": tmdl_audit,
        "incident_triage": triage_audit,
    }

    audit_path = settings.audits_dir / "p2_m5_bi_qa_audit.json"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out.print(f"[green]Saved P2-M5 BI & QA audit:[/green] {audit_path} (total {total_runtime}s)")

    tbl = Table(title="P2-M5 Pillar 2 Governance & Automated Incident Triage")
    tbl.add_column("Gate", style="bold")
    tbl.add_column("Mod")
    tbl.add_column("Status")
    tbl.add_column("Diagnosis")
    for g in triage_audit["gates"]:
        style = "green" if g["passed"] else "red"
        tbl.add_row(g["gate_id"], g["module"], f"[{style}]{g['status']}[/{style}]", g["diagnosis"])
    out.print(tbl)

    if not triage_audit["all_passed"]:
        raise RuntimeError(
            f"P2-M5 Incident Triage failed: {triage_audit['passed_gates']}/{triage_audit['total_gates']}"
        )
    return report


def main() -> int:
    settings = Settings.from_env()
    run_p2_m5_bi_qa_pipeline(settings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
