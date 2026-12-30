"""End-to-end Pillar 3 Module 5 (`P3-M5`) Semantic BI Export, PBIP/TMDL Build & 10-Gate Triage."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

from rich.console import Console

from omnichannel.marketplace.bi_qa.build_pbip_model import build_marketplace_pbip_project
from omnichannel.marketplace.bi_qa.export_semantic_tables import export_marketplace_semantic_tables
from omnichannel.marketplace.bi_qa.tmdl_and_triage import run_pillar3_incident_triage
from omnichannel.marketplace.config import MarketplaceSettings


def run_p3_m5_bi_qa_pipeline(
    settings: MarketplaceSettings | None = None,
    *,
    console: Console | None = None,
) -> dict[str, Any]:
    """Execute P3-M5: lean Gold export, PBIP/TMDL generation, Tabular Editor BPA & 10-gate triage."""
    cfg = settings or MarketplaceSettings.from_env()
    out = console or Console()

    out.print(
        "[bold magenta]=== Pillar 3 P3-M5: PBIP/TMDL Control Tower & 10-Gate Red-Team Triage ===[/]"
    )
    export_res = export_marketplace_semantic_tables(cfg, console=out)
    pbip_res = build_marketplace_pbip_project(cfg, console=out)
    triage_res = run_pillar3_incident_triage(cfg, export_audit=export_res, pbip_audit=pbip_res)

    if not triage_res["all_gates_green"]:
        failed = [g["gate_id"] for g in triage_res["gates"] if not g["passed"]]
        raise AssertionError(f"Pillar 3 Incident Triage failed gates: {failed}")

    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "semantic_export": export_res,
        "pbip_model": pbip_res,
        "incident_triage": triage_res,
    }
    cfg.audits_dir.mkdir(parents=True, exist_ok=True)
    out_path = cfg.audits_dir / "p3_m5_bi_triage_audit.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    out.print(
        f"[bold green]P3-M5 Complete: {triage_res['passed_gates']}/{triage_res['total_gates']} SLA gates PASS -> {out_path}[/]"
    )
    return payload


if __name__ == "__main__":
    run_p3_m5_bi_qa_pipeline()
