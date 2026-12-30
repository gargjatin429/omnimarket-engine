"""End-to-end Pillar 3 Module 3 (`P3-M3`) Forensics & Probabilistic Linkage orchestrator."""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from datetime import UTC, datetime
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

from rich.console import Console

from omnichannel.marketplace.config import MarketplaceSettings
from omnichannel.marketplace.forensics.benford_and_motifs import (
    run_benford_and_temporal_motifs,
    run_temporal_motif_toy_proof,
)
from omnichannel.marketplace.forensics.hawkes_bots import (
    run_hawkes_toy_proof_and_synthetic_benchmark,
    run_merrec_hawkes_bot_scoring,
)
from omnichannel.marketplace.forensics.minhash_lsh import (
    run_merrec_minhash_lsh_forensics,
    run_minhash_lsh_toy_proof,
)
from omnichannel.marketplace.forensics.splink_linkage import (
    run_merrec_splink_catalog_linkage,
    run_splink_identity_benchmark,
    run_splink_toy_proof,
)


def run_p3_m3_forensics_pipeline(
    settings: MarketplaceSettings | None = None,
    *,
    console: Console | None = None,
) -> dict[str, Any]:
    """Execute full P3-M3 MinHash LSH, Splink EM, Hawkes bots, Nigrini Benford & Graph Motifs."""
    cfg = settings or MarketplaceSettings.from_env()
    out = console or Console()

    out.print(
        "[bold magenta]=== Pillar 3 P3-M3: Forensics & Probabilistic Entity Resolution ===[/]"
    )
    lsh_res = run_merrec_minhash_lsh_forensics(cfg, console=out)
    splink_real_res = run_merrec_splink_catalog_linkage(cfg, console=out)
    out.print(
        "  [cyan]Splink EM: Running 2,000-record controlled fragmented-identity benchmark...[/]"
    )
    splink_sim_res = run_splink_identity_benchmark(n_users=1_000, seed=2023)
    hawkes_real_res = run_merrec_hawkes_bot_scoring(cfg, min_events_for_mle=2_000, console=out)
    benford_motif_res = run_benford_and_temporal_motifs(cfg, console=out)

    out.print("  [cyan]Running all 4 hand-verifiable P3-M3 toy proofs...[/]")
    lsh_toy = run_minhash_lsh_toy_proof()
    splink_toy = run_splink_toy_proof()
    hawkes_toy = run_hawkes_toy_proof_and_synthetic_benchmark()
    motif_toy = run_temporal_motif_toy_proof()

    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "minhash_lsh": lsh_res,
        "splink_real_catalog_linkage": splink_real_res,
        "splink_controlled_identity_benchmark": splink_sim_res,
        "hawkes_bot_scoring": hawkes_real_res,
        "benford_and_temporal_motifs": benford_motif_res,
        "toy_proofs": {
            "minhash_lsh_toy": asdict(lsh_toy),
            "splink_em_toy": asdict(splink_toy),
            "hawkes_bot_toy": asdict(hawkes_toy),
            "temporal_motif_toy": asdict(motif_toy),
        },
    }

    cfg.audits_dir.mkdir(parents=True, exist_ok=True)
    out_path = cfg.audits_dir / "p3_m3_forensics_audit.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    out.print(f"[bold green]Wrote P3-M3 Forensics audit -> {out_path}[/]")
    return payload


if __name__ == "__main__":
    run_p3_m3_forensics_pipeline()
