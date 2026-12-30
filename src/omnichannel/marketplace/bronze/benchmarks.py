"""Honest 3-layout Parquet storage & row-group pruning benchmark for Pillar 3 Bronze.

Benchmarks 3 layouts on full real October 2023 Bronze `merrec` (~6.98M rows):
  1. Unsorted Snappy (Naive baseline)
  2. Time-Sorted (`stime`) ZSTD
  3. Composite Entity+Time Sorted (`product_id, stime`) ZSTD (100K row groups)

Measures file size (MB), Parquet min/max row-group skipping ratio on selective
`product_id` + time-window point-in-time queries, and DuckDB query latency (ms).
"""

from __future__ import annotations

import shutil
import time
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from rich.console import Console

from omnichannel.marketplace.config import MarketplaceSettings, open_marketplace_duckdb


def _count_matching_row_groups(
    parquet_path: Path,
    target_product_id: str,
) -> tuple[int, int]:
    """Count (matching_row_groups, total_row_groups) using Parquet min/max column statistics."""
    pf = pq.ParquetFile(parquet_path)
    md = pf.metadata
    total = md.num_row_groups
    matched = 0
    for rg_i in range(total):
        rg = md.row_group(rg_i)
        for col_i in range(rg.num_columns):
            col = rg.column(col_i)
            if col.path_in_schema == "product_id" and col.statistics is not None:
                cmin = str(col.statistics.min)
                cmax = str(col.statistics.max)
                if cmin <= target_product_id <= cmax:
                    matched += 1
                break
    return matched, total


def run_storage_pruning_benchmark(
    settings: MarketplaceSettings,
    *,
    month: str = "20231001",
    console: Console | None = None,
) -> dict[str, Any]:
    """Run honest 3-layout ZSTD & row-group pruning benchmark on one full Bronze month."""
    out = console or Console()
    src_parquet = settings.bronze_dir / "merrec" / f"month={month}" / "part-000.parquet"
    if not src_parquet.is_file():
        raise FileNotFoundError(f"Missing Bronze month Parquet for benchmark: {src_parquet}")

    bench_dir = settings.bronze_dir / "benchmarks"
    if bench_dir.exists():
        shutil.rmtree(bench_dir)
    bench_dir.mkdir(parents=True, exist_ok=True)

    con = open_marketplace_duckdb(settings)

    # Pick 5 real high-activity product_ids from the month for realistic point-in-time probes
    probe_rows = con.execute(
        f"""
        SELECT product_id
        FROM read_parquet('{src_parquet.as_posix()}')
        GROUP BY product_id
        HAVING COUNT(*) >= 500
        ORDER BY HASH(product_id)
        LIMIT 5
        """
    ).fetchall()
    probe_products = [str(r[0]) for r in probe_rows]

    unsorted_path = bench_dir / "layout1_unsorted_snappy.parquet"
    time_sorted_path = bench_dir / "layout2_stime_zstd.parquet"
    composite_path = src_parquet  # Already sorted by (product_id, stime) with ZSTD & 100K RGs!

    out.print(f"  [cyan]Benchmarking 3 layouts on full {month} Bronze merrec...[/]")
    # Layout 1: Unsorted (deterministic hash-shuffled) Snappy
    con.execute(
        f"""
        COPY (
            SELECT * FROM read_parquet('{src_parquet.as_posix()}')
            ORDER BY HASH(session_id || CAST(item_id AS VARCHAR))
        )
        TO '{unsorted_path.as_posix()}'
        (FORMAT PARQUET, COMPRESSION SNAPPY, ROW_GROUP_SIZE 100000)
        """
    )

    # Layout 2: Time-only sorted (stime) ZSTD
    con.execute(
        f"""
        COPY (
            SELECT * FROM read_parquet('{src_parquet.as_posix()}')
            ORDER BY stime
        )
        TO '{time_sorted_path.as_posix()}'
        (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 100000)
        """
    )

    layouts = [
        ("unsorted_snappy", unsorted_path),
        ("stime_sorted_zstd", time_sorted_path),
        ("product_stime_sorted_zstd", composite_path),
    ]

    results: list[dict[str, Any]] = []
    for name, path in layouts:
        size_mb = round(path.stat().st_size / 1e6, 2)
        matched_total = 0
        rg_total = 0
        latencies_ms: list[float] = []
        rows_returned = 0

        for pid in probe_products:
            m_rg, t_rg = _count_matching_row_groups(path, pid)
            matched_total += m_rg
            rg_total += t_rg

            t0 = time.perf_counter()
            r = con.execute(
                f"""
                SELECT COUNT(*)::BIGINT, SUM(price_cents)::BIGINT
                FROM read_parquet('{path.as_posix()}')
                WHERE product_id = ?
                  AND stime BETWEEN TIMESTAMP '2023-10-10 00:00:00' AND TIMESTAMP '2023-10-20 23:59:59'
                """,
                [pid],
            ).fetchone()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(dt_ms)
            rows_returned += int(r[0]) if r else 0

        pruning_pct = round(100.0 * (1.0 - matched_total / max(1, rg_total)), 2)
        results.append(
            {
                "layout": name,
                "size_mb": size_mb,
                "total_row_groups_per_probe": rg_total // max(1, len(probe_products)),
                "avg_matched_row_groups": round(matched_total / max(1, len(probe_products)), 2),
                "row_group_pruning_pct": pruning_pct,
                "avg_query_latency_ms": round(sum(latencies_ms) / max(1, len(latencies_ms)), 2),
                "probe_rows_returned": rows_returned,
            }
        )

    con.close()
    # Clean up temporary benchmark copies so we don't waste disk space
    shutil.rmtree(bench_dir, ignore_errors=True)

    return {
        "benchmark_month": month,
        "probe_products": probe_products,
        "layouts": results,
    }
