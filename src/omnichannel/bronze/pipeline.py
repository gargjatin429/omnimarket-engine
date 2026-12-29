"""Module 1 (Layer 2 — Bronze Lakehouse) Full-Scale CPU Pipeline Orchestrator.

Runs end-to-end across all 4,850,000 daily rows (116,400,000 hourly slots) of FreshRetailNet-50K:
  1. 90-day + eval Incremental Replay Harness into Delta Lake 3.x (`freshretail_daily_delta` &
     `bronze_quarantine_delta`) with Deletion Vectors, CDF, Late Restatement, Delayed Backfill,
     Compliance Purge, Time-Travel, Chaos Crash-Recovery, and SHA-256 Merkle Manifest.
  2. 200k-row Streaming Micro-Batch Pandera validation across all 115.98M clean hourly rows.
  3. Polars Streaming + ADBC Zero-Copy load into DuckDB (`4GB` memory cap) + DECIMAL control totals
     + Naive `executemany` vs. ADBC speed benchmark.
  4. Full-scale ZSTD / 2D Hilbert Clustering / Parquet Bloom Filter benchmarks.

Usage:
    uv run python -m omnichannel.bronze.pipeline
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from datetime import UTC, datetime
from typing import Any

import deltalake
import polars as pl
from rich.console import Console
from rich.table import Table

from omnichannel.bronze.adbc_bridge import stream_dataframe_to_duckdb_adbc
from omnichannel.bronze.benchmarks import run_storage_benchmarks
from omnichannel.bronze.contracts import validate_hourly_streaming_microbatches
from omnichannel.bronze.replay_harness import run_incremental_replay_pipeline, summary_to_dict
from omnichannel.config import Settings


def run_module1_pipeline(settings: Settings, *, console: Console | None = None) -> dict[str, Any]:
    """Execute full-scale Module 1 Bronze Lakehouse pipeline and persist JSON audit report."""
    out = console or Console()
    t_total0 = time.perf_counter()

    train_path = settings.raw_freshretail_dir / "train.parquet"
    eval_path = settings.raw_freshretail_dir / "eval.parquet"
    for p in (train_path, eval_path):
        if not p.is_file():
            raise FileNotFoundError(
                f"Missing {p}. Run `uv run python -m omnichannel.data.download_freshretail` first."
            )

    out.rule("[bold cyan]Stage 1/4: 90-Day + Eval Incremental Replay -> Delta Lake 3.x Bronze")
    replay_summary, merkle_manifest = run_incremental_replay_pipeline(
        train_df_or_path=train_path,
        eval_df_or_path=eval_path,
        bronze_root=settings.bronze_dir,
        wave_days=10,
        restatement_sample_size=500,
        purge_synthetic_rows=200,
    )
    out.print(
        f"[green]Bronze Delta v{replay_summary.final_delta_version}[/green]: "
        f"{replay_summary.valid_bronze_rows:,} valid + {replay_summary.quarantined_rows:,} quarantined "
        f"= {replay_summary.total_raw_rows_processed:,} raw rows | "
        f"Merkle root={replay_summary.merkle_root[:16]}... | "
        f"Chaos recovery={replay_summary.chaos_crash_recovery_passed} ({replay_summary.elapsed_seconds}s)"
    )

    out.rule("[bold cyan]Stage 2/4: 200k-Row Streaming Micro-Batch Hourly Pandera Contracts")
    t_h0 = time.perf_counter()
    hourly_audit = validate_hourly_streaming_microbatches(
        [train_path, eval_path],
        hourly_batch_rows=200_000,
        filter_clean_discounts=True,
    )
    hourly_sec = round(time.perf_counter() - t_h0, 2)
    out.print(
        f"[green]Hourly micro-batch contracts passed={hourly_audit.passed}[/green]: "
        f"{hourly_audit.total_hourly_rows_validated:,} hourly rows across "
        f"{hourly_audit.micro_batches_validated:,} micro-batches in {hourly_sec}s"
    )

    out.rule("[bold cyan]Stage 3/4: Polars Streaming + ADBC Zero-Copy -> DuckDB Control Totals")
    dt_bronze = deltalake.DeltaTable(settings.bronze_dir / "freshretail_daily_delta")
    scalar_cols = [
        "city_id",
        "store_id",
        "management_group_id",
        "first_category_id",
        "second_category_id",
        "third_category_id",
        "product_id",
        "dt",
        "dt_month",
        "sale_amount",
        "stock_hour6_22_cnt",
        "discount",
        "holiday_flag",
        "activity_flag",
        "precpt",
        "avg_temperature",
        "avg_humidity",
        "avg_wind_level",
        "_source_split",
        "_replay_day",
        "_record_op",
    ]
    bronze_scalars_df = pl.from_arrow(
        dt_bronze.to_pyarrow_table(columns=scalar_cols, engine="datafusion")
    )
    adbc_result = stream_dataframe_to_duckdb_adbc(
        bronze_scalars_df,
        settings.bronze_dir / "bronze_control.duckdb",
        "bronze_daily_control",
        memory_limit=settings.duckdb_memory_limit,
        threads=settings.duckdb_threads,
        chunk_rows=250_000,
        benchmark_slice_rows=25_000,
    )
    out.print(
        f"[green]ADBC Zero-Copy exact_match={adbc_result.exact_match}[/green]: "
        f"{adbc_result.rows_loaded:,} rows in {adbc_result.adbc_load_seconds}s "
        f"(DECIMAL units={adbc_result.duckdb_decimal_units}) | "
        f"Speedup vs naive executemany: [bold]{adbc_result.adbc_speedup_factor}x[/bold]"
    )

    out.rule("[bold cyan]Stage 4/4: Full-Scale ZSTD / 2D Hilbert / Bloom Filter Benchmarks")
    clean_train_scalars = bronze_scalars_df.filter(pl.col("_source_split") == "train")
    bench_results = run_storage_benchmarks(
        clean_train_scalars,
        settings.bronze_dir / "benchmarks",
        memory_limit=settings.duckdb_memory_limit,
        threads=settings.duckdb_threads,
        row_group_size=100_000,
    )

    bench_table = Table(title="Storage & Skipping Benchmark (Full 4.48M Clean Train Rows)")
    bench_table.add_column("Layout", style="bold")
    bench_table.add_column("Size (MB)", justify="right")
    bench_table.add_column("Ratio", justify="right")
    bench_table.add_column("RGs Pruned %", justify="right")
    bench_table.add_column("Hit Lookup (ms)", justify="right")
    bench_table.add_column("Miss Lookup (ms)", justify="right")
    bench_table.add_column("Bloom")
    for b in bench_results:
        bench_table.add_row(
            b["layout_name"],
            f"{b['size_mb']:.2f}",
            f"{b['compression_ratio_vs_naive']:.2f}x",
            f"{b['row_groups_pruned_pct']:.2f}%",
            f"{b['existing_point_lookup_ms']:.2f}",
            f"{b['missing_key_lookup_ms']:.2f}",
            str(b["has_bloom_filters"]),
        )
    out.print(bench_table)

    total_sec = round(time.perf_counter() - t_total0, 2)
    report: dict[str, Any] = {
        "module": "mod-01-bronze-lakehouse",
        "generated_utc": datetime.now(UTC).isoformat(),
        "total_elapsed_seconds": total_sec,
        "replay_and_delta": summary_to_dict(replay_summary),
        "merkle_manifest_summary": {
            "table_name": merkle_manifest.table_name,
            "delta_version": merkle_manifest.delta_version,
            "merkle_root": merkle_manifest.merkle_root,
            "partition_count": len(merkle_manifest.leaves),
        },
        "hourly_streaming_contracts": {
            **asdict(hourly_audit),
            "elapsed_seconds": hourly_sec,
        },
        "adbc_duckdb_control": asdict(adbc_result),
        "storage_benchmarks": bench_results,
    }

    settings.audits_dir.mkdir(parents=True, exist_ok=True)
    report_path = settings.audits_dir / "mod01_bronze_lakehouse_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out.print(f"[bold green]Module 1 Complete in {total_sec}s -> {report_path}[/bold green]")
    return report


def main() -> int:
    settings = Settings.from_env()
    run_module1_pipeline(settings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
