"""End-to-end Pillar 3 Module 1 (`P3-M1`) Streaming Bronze Lakehouse orchestrator."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import UTC, datetime
from typing import Any

from rich.console import Console

from omnichannel.marketplace.bronze.benchmarks import run_storage_pruning_benchmark
from omnichannel.marketplace.bronze.ingest_streaming import (
    ingest_criteo_bronze,
    ingest_merrec_bronze,
    verify_bronze_control_totals,
)
from omnichannel.marketplace.bronze.merkle import build_bronze_merkle_manifest
from omnichannel.marketplace.bronze.replay_bitemporal import (
    build_bitemporal_product_price_events,
    run_bronze_conservation_and_idempotency_toy_proof,
)
from omnichannel.marketplace.config import MarketplaceSettings


def run_p3_m1_bronze_pipeline(
    settings: MarketplaceSettings | None = None,
    *,
    console: Console | None = None,
) -> dict[str, Any]:
    """Execute full P3-M1 Bronze streaming ingestion, replay, Merkle & pruning benchmark."""
    cfg = settings or MarketplaceSettings.from_env()
    out = console or Console()

    out.print("[bold magenta]=== Pillar 3 P3-M1: Streaming Bronze Lakehouse ===[/]")
    merrec_res = ingest_merrec_bronze(cfg, console=out)
    criteo_res = ingest_criteo_bronze(cfg, console=out)
    control_res = verify_bronze_control_totals(cfg, merrec_res, criteo_res)
    price_res = build_bitemporal_product_price_events(cfg, console=out)
    _, merkle_res = build_bronze_merkle_manifest(cfg.bronze_dir)
    bench_res = run_storage_pruning_benchmark(cfg, month="20231001", console=out)
    toy_res = run_bronze_conservation_and_idempotency_toy_proof()

    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "merrec_bronze": merrec_res,
        "criteo_bronze": criteo_res,
        "control_totals": control_res,
        "bitemporal_price_events": price_res,
        "merkle_manifest": merkle_res,
        "storage_pruning_benchmark": bench_res,
        "toy_proof": asdict(toy_res),
    }

    cfg.audits_dir.mkdir(parents=True, exist_ok=True)
    out_path = cfg.audits_dir / "p3_m1_bronze_audit.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    out.print(f"[bold green]Wrote P3-M1 Bronze audit -> {out_path}[/]")
    return payload


if __name__ == "__main__":
    run_p3_m1_bronze_pipeline()
