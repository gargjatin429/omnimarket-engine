"""End-to-end Pillar 2 Module 3 (`P2-M3`) R-Vine Tail Risk & Mondrian Conformal ETA Pipeline.

Executes on ALL 10,650,805 real LaDe orders + 624,538 active H3-hours on local CPU:
  1. Builds strictly zero-leakage Train (`0501-0831`) / Cal (`0901-0930`) / Test (`1001-1031`)
     feature Parquet splits inside the 4 GB DuckDB cap.
  2. Runs 4D R-Vine Pair-Copula (`pyvinecopulib`) vs. Fair Gaussian Copula vs. Independence on
     all 624,538 active H3-hours (`order_count >= 5`) and persists `gold.fact_rvine_tail_risk`.
  3. Runs full 10.65M-row 3-tier feature ablation (Haversine -> +H3/AOI/Backlog -> +5-City OSM
     Roads) and 4-way 90% PI benchmark (Fair Gaussian, Fair LogNormal, Global MAPIE, SOTA Mondrian
     CQR across 30 strata) and persists `gold.fact_eta_ablation` & `gold.fact_conformal_eta_strata`.

Usage:
    uv run python -m omnichannel.fulfillment.modeling.pipeline
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from typing import Any

from rich.console import Console
from rich.table import Table

from omnichannel.config import Settings
from omnichannel.fulfillment.modeling.conformal_eta import (
    run_full_lade_ablation_and_conformal,
)
from omnichannel.fulfillment.modeling.features import build_zero_leakage_feature_splits
from omnichannel.fulfillment.modeling.rvine_tail_risk import run_full_lade_rvine_tail_risk


def run_p2_m3_modeling_pipeline(
    settings: Settings,
    *,
    reuse_feature_splits: bool = False,
    console: Console | None = None,
) -> dict[str, Any]:
    """Execute the full-scale Pillar 2 Module 3 pipeline and persist JSON audit."""
    out = console or Console()
    t_start = time.perf_counter()

    db_path = (settings.warehouse_dir / "lade.duckdb").resolve()
    features_dir = settings.data_dir / "features" / "lade"
    parts_dir = features_dir / "parts"

    if reuse_feature_splits and parts_dir.is_dir() and len(list(parts_dir.glob("*.parquet"))) == 30:
        out.print(
            "[yellow]Step 1/3:[/yellow] Reusing existing 30 zero-leakage feature Parquet splits ..."
        )
        feat_summary: dict[str, Any] = {"reused_existing": True, "parts_dir": parts_dir.as_posix()}
    else:
        out.print(
            "[cyan]Step 1/3:[/cyan] Building strictly zero-leakage Train/Cal/Test feature splits (10.65M rows) ..."
        )
        feat_summary = build_zero_leakage_feature_splits(
            db_path,
            features_dir,
            memory_limit=settings.duckdb_memory_limit,
            threads=settings.duckdb_threads,
        )
        out.print(
            f"  [green]OK[/green] Built {feat_summary['total_rows']:,} feature rows in {feat_summary['runtime_sec']}s"
        )

    out.print(
        "[cyan]Step 2/3:[/cyan] Fitting 4D R-Vine Pair-Copula vs. Fair Gaussian Copula (624,538 H3-hours) ..."
    )
    rvine_summary = run_full_lade_rvine_tail_risk(
        db_path,
        memory_limit=settings.duckdb_memory_limit,
        threads=settings.duckdb_threads,
    )
    out.print(
        f"  [green]OK[/green] R-Vine OOT delta-LL vs. Gaussian: "
        f"+{rvine_summary['out_of_time_loglik']['rvine_vs_gaussian_delta_ll']:,.2f} "
        f"({rvine_summary['runtime_sec']}s)"
    )

    out.print(
        "[cyan]Step 3/3:[/cyan] Running 10.65M-row Feature Ablation & 4-Way 90% Conformal ETA Benchmark ..."
    )
    eta_summary = run_full_lade_ablation_and_conformal(
        parts_dir,
        db_path,
        n_jobs=settings.duckdb_threads,
        memory_limit=settings.duckdb_memory_limit,
        threads=settings.duckdb_threads,
    )
    out.print(
        f"  [green]OK[/green] Finished full ablation & conformal benchmark in {eta_summary['runtime_sec']}s"
    )

    total_runtime = round(time.perf_counter() - t_start, 2)
    report: dict[str, Any] = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "module": "P2-M3",
        "total_runtime_sec": total_runtime,
        "feature_engineering": feat_summary,
        "rvine_tail_risk": rvine_summary,
        "conformal_eta_and_ablation": eta_summary,
    }

    audit_path = settings.audits_dir / "p2_m3_modeling_audit.json"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out.print(f"[green]Saved P2-M3 Modeling audit:[/green] {audit_path} (total {total_runtime}s)")

    ab = eta_summary["ablation"]
    tbl_ab = Table(title="P2-M3 Out-of-Time Feature Ablation (2.22M Oct Orders)")
    tbl_ab.add_column("Tier", style="bold")
    tbl_ab.add_column("MAE (min)", justify="right")
    tbl_ab.add_column("RMSE (min)", justify="right")
    tbl_ab.add_column("R2", justify="right")
    tbl_ab.add_row(
        "Tier 1: Haversine + Calendar",
        f"{ab['tier1_haversine_only']['mae_min']:.2f}",
        f"{ab['tier1_haversine_only']['rmse_min']:.2f}",
        f"{ab['tier1_haversine_only']['r2']:.4f}",
    )
    tbl_ab.add_row(
        "Tier 2: +H3 Congestion, AOI & Causal Backlog",
        f"{ab['tier2_plus_h3_aoi_backlog']['mae_min']:.2f}",
        f"{ab['tier2_plus_h3_aoi_backlog']['rmse_min']:.2f}",
        f"{ab['tier2_plus_h3_aoi_backlog']['r2']:.4f}",
    )
    tbl_ab.add_row(
        "Tier 3: +5-City OSM Road Friction",
        f"{ab['tier3_full_plus_osm_roads']['mae_min']:.2f}",
        f"{ab['tier3_full_plus_osm_roads']['rmse_min']:.2f}",
        f"{ab['tier3_full_plus_osm_roads']['r2']:.4f}",
    )
    out.print(tbl_ab)

    uq = eta_summary["uncertainty_quantification_90pct"]
    tbl_uq = Table(title="P2-M3 90% Prediction Interval Benchmark (2.22M Oct Orders)")
    tbl_uq.add_column("Method", style="bold")
    tbl_uq.add_column("Global Cov%", justify="right")
    tbl_uq.add_column("Mean Width", justify="right")
    tbl_uq.add_column("Winkler", justify="right")
    tbl_uq.add_column("Worst City-Scen%", justify="right")
    for key, label in (
        ("fair_unscaled_gaussian", "Fair Unscaled Gaussian"),
        ("fair_unscaled_lognormal", "Fair Unscaled LogNormal"),
        ("global_mapie_conformal", "Global MAPIE Conformal"),
        ("mondrian_cqr_sota", "SOTA Mondrian CQR"),
    ):
        r = uq[key]
        tbl_uq.add_row(
            label,
            f"{r['global_coverage_pct']:.2f}%",
            f"{r['mean_width_min']:.1f}m",
            f"{r['winkler_score_min']:.1f}",
            f"{r['worst_city_scenario_coverage_pct']:.2f}%",
        )
    out.print(tbl_uq)
    return report


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Run Pillar 2 Module 3 R-Vine & Conformal ETA pipeline."
    )
    parser.add_argument(
        "--reuse-feature-splits",
        action="store_true",
        help="Reuse existing 30 Parquet feature splits if already materialized.",
    )
    args = parser.parse_args(argv)
    settings = Settings.from_env()
    run_p2_m3_modeling_pipeline(settings, reuse_feature_splits=args.reuse_feature_splits)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
