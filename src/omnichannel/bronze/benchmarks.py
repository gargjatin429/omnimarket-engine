"""ZSTD, 2D Hilbert Space-Filling Curve Clustering, and Parquet Bloom Filter benchmarks.

Benchmarks 4 physical layouts side-by-side (Naive vs. SOTA) without sampling:
1. `naive_uncompressed_unsorted`: UNCOMPRESSED Parquet in raw order (baseline)
2. `zstd_unsorted`: ZSTD level 3 in raw order
3. `zstd_hilbert`: ZSTD level 3 sorted by 2D Hilbert index on `(store_id, product_id)`
4. `zstd_hilbert_bloom`: ZSTD level 3 + 2D Hilbert sort + Parquet Bloom filters (`fpp=0.01`)
"""

from __future__ import annotations

import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import deltalake
import duckdb
import numpy as np
import polars as pl
import pyarrow.parquet as pq


def hilbert_xy_to_d(x: np.ndarray, y: np.ndarray, order: int = 10) -> np.ndarray:
    """Vectorized 2D Hilbert curve index mapping integer coordinates `[0, 2^order)^2 -> [0, 4^order)`.

    Preserves 2D spatial locality far better than lexicographic `(store_id, product_id)` sorting
    so queries filtering on either `store_id`, `product_id`, or both prune far more Parquet
    row groups via min/max zone maps.
    """
    n = 1 << order
    x_arr = np.asarray(x, dtype=np.int64).copy()
    y_arr = np.asarray(y, dtype=np.int64).copy()
    if np.any((x_arr < 0) | (x_arr >= n) | (y_arr < 0) | (y_arr >= n)):
        raise ValueError(f"Coordinates must lie in [0, {n - 1}] for Hilbert order={order}.")

    d = np.zeros_like(x_arr, dtype=np.int64)
    s = n >> 1
    while s > 0:
        rx = ((x_arr & s) > 0).astype(np.int64)
        ry = ((y_arr & s) > 0).astype(np.int64)
        d += s * s * ((3 * rx) ^ ry)

        # Rotate quadrant when ry == 0
        rot_mask = ry == 0
        flip_mask = rot_mask & (rx == 1)
        x_arr = np.where(flip_mask, s - 1 - x_arr, x_arr)
        y_arr = np.where(flip_mask, s - 1 - y_arr, y_arr)

        # Swap x and y where ry == 0
        x_new = np.where(rot_mask, y_arr, x_arr)
        y_new = np.where(rot_mask, x_arr, y_arr)
        x_arr, y_arr = x_new, y_new
        s >>= 1

    return d


@dataclass(frozen=True, slots=True)
class LayoutBenchmarkResult:
    layout_name: str
    size_mb: float
    compression_ratio_vs_naive: float
    write_seconds: float
    row_groups_total: int
    row_groups_pruned_pct: float
    existing_point_lookup_ms: float
    missing_key_lookup_ms: float
    has_bloom_filters: bool


def _dir_parquet_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    return sorted(p for p in path.rglob("*.parquet") if "_delta_log" not in p.parts)


def _measure_zone_map_pruning(
    parquet_files: list[Path],
    probes: list[tuple[int, int]],
) -> tuple[int, float]:
    """Compute exact percentage of Parquet row groups skipped by `(store_id, product_id)` zone maps."""
    total_rgs = 0
    rg_bounds: list[tuple[int, int, int, int]] = []

    for pf_path in parquet_files:
        pf = pq.ParquetFile(pf_path)
        schema_names = pf.schema_arrow.names
        store_idx = schema_names.index("store_id")
        prod_idx = schema_names.index("product_id")
        for rg_i in range(pf.num_row_groups):
            rg = pf.metadata.row_group(rg_i)
            s_stats = rg.column(store_idx).statistics
            p_stats = rg.column(prod_idx).statistics
            if s_stats and p_stats and s_stats.has_min_max and p_stats.has_min_max:
                rg_bounds.append(
                    (int(s_stats.min), int(s_stats.max), int(p_stats.min), int(p_stats.max))
                )
            total_rgs += 1

    if total_rgs == 0 or not probes:
        return 0, 0.0

    pruned_fractions: list[float] = []
    for target_store, target_prod in probes:
        skipped = sum(
            1
            for s_min, s_max, p_min, p_max in rg_bounds
            if not (s_min <= target_store <= s_max and p_min <= target_prod <= p_max)
        )
        pruned_fractions.append(skipped / total_rgs)

    return total_rgs, round(float(np.mean(pruned_fractions)) * 100.0, 2)


def _benchmark_duckdb_lookups(
    parquet_glob: str,
    existing_probes: list[tuple[int, int]],
    missing_probes: list[tuple[int, int]],
    *,
    memory_limit: str = "4GB",
    threads: int = 8,
) -> tuple[float, float]:
    """Measure average DuckDB point-lookup latency (ms) on existing and non-existent keys."""
    with duckdb.connect(":memory:") as con:
        con.execute(f"SET memory_limit = '{memory_limit}'")
        con.execute(f"SET threads = {threads}")
        # Warmup metadata cache once
        s0, p0 = existing_probes[0]
        con.execute(
            f"SELECT COUNT(*) FROM read_parquet('{parquet_glob}') "
            f"WHERE store_id = {s0} AND product_id = {p0}"
        ).fetchone()

        t_exist0 = time.perf_counter()
        for sid, pid in existing_probes:
            con.execute(
                f"SELECT COUNT(*), SUM(sale_amount) FROM read_parquet('{parquet_glob}') "
                f"WHERE store_id = {sid} AND product_id = {pid}"
            ).fetchone()
        exist_ms = (time.perf_counter() - t_exist0) * 1000.0 / len(existing_probes)

        t_miss0 = time.perf_counter()
        for sid, pid in missing_probes:
            con.execute(
                f"SELECT COUNT(*), SUM(sale_amount) FROM read_parquet('{parquet_glob}') "
                f"WHERE store_id = {sid} AND product_id = {pid}"
            ).fetchone()
        miss_ms = (time.perf_counter() - t_miss0) * 1000.0 / len(missing_probes)

    return round(exist_ms, 2), round(miss_ms, 2)


def run_storage_benchmarks(
    clean_train_df: pl.DataFrame,
    benchmark_dir: Path,
    *,
    memory_limit: str = "4GB",
    threads: int = 8,
    row_group_size: int = 100_000,
) -> list[dict[str, Any]]:
    """Run all 4 physical storage layouts on the full clean dataset and return comparison metrics."""
    if benchmark_dir.exists():
        shutil.rmtree(benchmark_dir)
    benchmark_dir.mkdir(parents=True, exist_ok=True)

    # Keep scalar analytical columns (representing Bronze/Silver fact layout without list bloat)
    cols = [
        "city_id",
        "store_id",
        "first_category_id",
        "product_id",
        "dt",
        "sale_amount",
        "stock_hour6_22_cnt",
        "discount",
        "activity_flag",
        "precpt",
    ]
    base_df = clean_train_df.select([c for c in cols if c in clean_train_df.columns])

    # Deterministic existing & non-existent probe keys (store_id, product_id)
    sample_pairs = (
        base_df.select(["store_id", "product_id"])
        .unique()
        .sort(["store_id", "product_id"])
        .gather_every(max(1, base_df.select(["store_id", "product_id"]).n_unique() // 10))
        .head(10)
    )
    existing_probes = [(int(r[0]), int(r[1])) for r in sample_pairs.iter_rows()]
    max_store = int(base_df["store_id"].max())
    max_prod = int(base_df["product_id"].max())
    missing_probes = [(max_store + 100 + i, max_prod + 100 + i) for i in range(10)]

    # Compute 2D Hilbert order large enough for max(store_id, product_id)
    max_coord = max(max_store, max_prod, 1)
    hilbert_order = int(np.ceil(np.log2(max_coord + 1)))
    hilbert_idx = hilbert_xy_to_d(
        base_df["store_id"].to_numpy(),
        base_df["product_id"].to_numpy(),
        order=hilbert_order,
    )
    hilbert_sorted_df = (
        base_df.with_columns(pl.Series("_hilbert_idx", hilbert_idx))
        .sort(["_hilbert_idx", "dt"])
        .drop("_hilbert_idx")
    )

    # Shuffle raw order deterministically to simulate unsorted append ingestion
    unsorted_df = base_df.sample(fraction=1.0, shuffle=True, seed=42)

    results: list[LayoutBenchmarkResult] = []
    naive_size_mb: float | None = None

    specs: list[tuple[str, pl.DataFrame, str, bool]] = [
        ("naive_uncompressed_unsorted", unsorted_df, "UNCOMPRESSED", False),
        ("zstd_unsorted", unsorted_df, "ZSTD", False),
        ("zstd_hilbert", hilbert_sorted_df, "ZSTD", False),
        ("zstd_hilbert_bloom", hilbert_sorted_df, "ZSTD", True),
    ]

    for name, df_to_write, compression, use_bloom in specs:
        out_dir = benchmark_dir / name
        t_w0 = time.perf_counter()

        col_props = (
            {
                "store_id": deltalake.ColumnProperties(
                    bloom_filter_properties=deltalake.BloomFilterProperties(
                        set_bloom_filter_enabled=True, fpp=0.01, ndv=1_000
                    )
                ),
                "product_id": deltalake.ColumnProperties(
                    bloom_filter_properties=deltalake.BloomFilterProperties(
                        set_bloom_filter_enabled=True, fpp=0.01, ndv=1_000
                    )
                ),
            }
            if use_bloom
            else None
        )
        writer_props = deltalake.WriterProperties(
            compression=compression,  # type: ignore[arg-type]
            compression_level=3 if compression == "ZSTD" else None,
            max_row_group_size=row_group_size,
            column_properties=col_props,
        )
        deltalake.write_deltalake(
            out_dir,
            df_to_write,
            mode="overwrite",
            writer_properties=writer_props,
        )
        write_sec = round(time.perf_counter() - t_w0, 2)

        pq_files = _dir_parquet_files(out_dir)
        size_mb = round(sum(f.stat().st_size for f in pq_files) / (1024 * 1024), 2)
        if naive_size_mb is None:
            naive_size_mb = max(size_mb, 0.01)

        total_rgs, pruned_pct = _measure_zone_map_pruning(pq_files, existing_probes)
        glob_str = (out_dir / "*.parquet").as_posix()
        exist_ms, miss_ms = _benchmark_duckdb_lookups(
            glob_str,
            existing_probes,
            missing_probes,
            memory_limit=memory_limit,
            threads=threads,
        )

        results.append(
            LayoutBenchmarkResult(
                layout_name=name,
                size_mb=size_mb,
                compression_ratio_vs_naive=round(naive_size_mb / max(size_mb, 0.01), 2),
                write_seconds=write_sec,
                row_groups_total=total_rgs,
                row_groups_pruned_pct=pruned_pct,
                existing_point_lookup_ms=exist_ms,
                missing_key_lookup_ms=miss_ms,
                has_bloom_filters=use_bloom,
            )
        )

    return [asdict(r) for r in results]
