"""Module 6 (Layers 6-7) End-to-End Orchestrator: Semantic Export, PBIP/TMDL BPA & Incident Triage.

Usage:
    uv run python -m omnichannel.qa.pipeline
"""

from __future__ import annotations

import time
from typing import Any

from rich.console import Console

from omnichannel.bi.build_pbip_model import build_pbip_and_run_bpa
from omnichannel.bi.export_semantic_tables import export_semantic_gold_tables
from omnichannel.config import Settings
from omnichannel.qa.incident_triage import run_incident_triage


def run_module6_pipeline(settings: Settings, *, console: Console | None = None) -> dict[str, Any]:
    """Run all Layer 6-7 deliverables end-to-end against real DuckDB Gold tables & audit JSONs."""
    out = console or Console()
    t0 = time.perf_counter()

    out.rule(
        "[bold cyan]Stage 1/3: Export 12 Lean Gold Star-Schema Parquet Tables & VertiPaq Audit"
    )
    exp_rep = export_semantic_gold_tables(settings, console=out)

    out.rule("[bold cyan]Stage 2/3: Compile PBIP/TMDL via Tabular Editor 2 & Run Real BPA Scan")
    bpa_rep = build_pbip_and_run_bpa(settings, console=out)

    out.rule(
        "[bold cyan]Stage 3/3: Run Layer 7 TMDL Validator & End-to-End Automated Incident Triage"
    )
    triage_rep = run_incident_triage(settings, console=out)

    elapsed = round(time.perf_counter() - t0, 2)
    out.print(
        f"[bold green]Module 6 Complete in {elapsed}s | VertiPaq={exp_rep['total_est_vertipaq_ram_mb']:.1f} MB "
        f"| BPA Violations={bpa_rep['bpa_total_violations']} "
        f"| Triage={triage_rep['overall_status']}[/bold green]"
    )
    return {
        "elapsed_seconds": elapsed,
        "semantic_export": exp_rep,
        "tabular_editor_bpa": bpa_rep,
        "incident_triage": triage_rep,
    }


def main() -> int:
    settings = Settings.from_env()
    res = run_module6_pipeline(settings)
    return 0 if res["incident_triage"]["failed_gates"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
