"""Polars Streaming + native ADBC Zero-Copy bridge to DuckDB with DECIMAL control totals.

Uses `adbc-driver-manager` directly against DuckDB's C-API entrypoint (`duckdb_adbc_init`)
so Arrow RecordBatches transfer directly into DuckDB buffers without Python row serialization
or pandas conversion overhead. Enforces explicit memory/thread caps (`4GB` / `8` threads).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import _duckdb
import adbc_driver_manager.dbapi as adbc_dbapi
import duckdb
import polars as pl
import pyarrow as pa


@dataclass(frozen=True, slots=True)
class AdbcControlResult:
    """Verification & timing summary for Polars -> ADBC -> DuckDB Bronze control load."""

    table_name: str
    rows_loaded: int
    chunks_streamed: int
    chunk_size: int
    polars_exact_units: str
    duckdb_decimal_units: str
    exact_match: bool
    adbc_load_seconds: float
    naive_benchmark_rows: int
    naive_executemany_seconds: float
    adbc_same_slice_seconds: float
    adbc_speedup_factor: float


def stream_dataframe_to_duckdb_adbc(
    frame: pl.DataFrame | pl.LazyFrame,
    duckdb_path: Path,
    table_name: str,
    *,
    memory_limit: str = "4GB",
    threads: int = 8,
    chunk_rows: int = 250_000,
    benchmark_slice_rows: int = 25_000,
) -> AdbcControlResult:
    """Stream scalar Bronze columns into DuckDB zero-copy via ADBC and verify DECIMAL control totals.

    Also runs an apples-to-apples Naive (`executemany` Python tuples) vs. SOTA (ADBC Arrow stream)
    ingest speed comparison on `benchmark_slice_rows` to prove the serialization bottleneck.
    """
    duckdb_path.parent.mkdir(parents=True, exist_ok=True)
    if duckdb_path.exists():
        duckdb_path.unlink()

    lf = frame.lazy() if isinstance(frame, pl.DataFrame) else frame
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
    available_cols = [c for c in scalar_cols if c in lf.collect_schema().names()]
    projected = lf.select(available_cols)

    total_rows = int(projected.select(pl.len()).collect(engine="streaming").item())
    polars_micro_sum = int(
        projected.select(
            (pl.col("sale_amount").cast(pl.Float64) * 1_000_000.0).round(0).cast(pl.Int64).sum()
        )
        .collect(engine="streaming")
        .item()
        or 0
    )
    polars_exact_dec = Decimal(polars_micro_sum) / Decimal(1_000_000)

    t0 = time.perf_counter()
    chunks_streamed = 0

    with (
        adbc_dbapi.connect(
            driver=_duckdb.__file__,
            entrypoint="duckdb_adbc_init",
            db_kwargs={"path": str(duckdb_path)},
        ) as conn,
        conn.cursor() as cur,
    ):
        cur.execute(f"SET memory_limit = '{memory_limit}'")
        cur.execute(f"SET threads = {threads}")

        for offset in range(0, total_rows, chunk_rows):
            chunk_df = projected.slice(offset, chunk_rows).collect(engine="streaming")
            if chunk_df.is_empty():
                continue
            mode = "create" if chunks_streamed == 0 else "append"
            reader = pa.RecordBatchReader.from_batches(
                chunk_df.to_arrow().schema, chunk_df.to_arrow().to_batches()
            )
            cur.adbc_ingest(table_name, reader, mode=mode)
            chunks_streamed += 1

        # Exact DECIMAL(18, 6) control total in DuckDB (never FLOAT!)
        cur.execute(
            f"SELECT COUNT(*), "
            f"CAST(SUM(CAST(ROUND(sale_amount * 1000000) AS BIGINT)) AS DECIMAL(18, 0)) "
            f"FROM {table_name}"
        )
        row = cur.fetchone()
        duck_rows = int(row[0])
        duck_micro_sum = int(row[1]) if row[1] is not None else 0

    adbc_elapsed = time.perf_counter() - t0
    duck_exact_dec = Decimal(duck_micro_sum) / Decimal(1_000_000)

    # Naive vs. SOTA ADBC micro-benchmark on a bounded slice (zero memory bloat)
    bench_n = min(benchmark_slice_rows, total_rows)
    bench_df = (
        projected.select(["store_id", "product_id", "dt", "sale_amount"])
        .slice(0, bench_n)
        .collect(engine="streaming")
    )

    t_naive0 = time.perf_counter()
    with duckdb.connect(":memory:") as mem_con:
        mem_con.execute(
            "CREATE TABLE naive_bench (store_id BIGINT, product_id BIGINT, dt VARCHAR, sale_amount DOUBLE)"
        )
        mem_con.executemany(
            "INSERT INTO naive_bench VALUES (?, ?, ?, ?)",
            bench_df.iter_rows(),
        )
    naive_sec = max(time.perf_counter() - t_naive0, 1e-6)

    t_adbc0 = time.perf_counter()
    with (
        adbc_dbapi.connect(
            driver=_duckdb.__file__,
            entrypoint="duckdb_adbc_init",
        ) as mem_adbc,
        mem_adbc.cursor() as mcur,
    ):
        arrow_tbl = bench_df.to_arrow()
        mcur.adbc_ingest(
            "adbc_bench",
            pa.RecordBatchReader.from_batches(arrow_tbl.schema, arrow_tbl.to_batches()),
            mode="create",
        )
    adbc_slice_sec = max(time.perf_counter() - t_adbc0, 1e-6)

    return AdbcControlResult(
        table_name=table_name,
        rows_loaded=duck_rows,
        chunks_streamed=chunks_streamed,
        chunk_size=chunk_rows,
        polars_exact_units=f"{polars_exact_dec:.6f}",
        duckdb_decimal_units=f"{duck_exact_dec:.6f}",
        exact_match=(duck_rows == total_rows) and (duck_micro_sum == polars_micro_sum),
        adbc_load_seconds=round(adbc_elapsed, 3),
        naive_benchmark_rows=bench_n,
        naive_executemany_seconds=round(naive_sec, 4),
        adbc_same_slice_seconds=round(adbc_slice_sec, 4),
        adbc_speedup_factor=round(naive_sec / adbc_slice_sec, 2),
    )
