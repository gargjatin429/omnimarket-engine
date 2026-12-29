"""Stage Bronze Delta Lake 3.x (or toy Polars DataFrames) into DuckDB `bronze` schema.

Avoids requiring network-downloaded DuckDB extensions by reading Delta 3.x natively via
`deltalake` (DataFusion) and loading into DuckDB under strict memory/thread guardrails (`4GB`/`8`).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import deltalake
import duckdb
import polars as pl
import pyarrow as pa

from omnichannel.config import Settings

BRONZE_DAILY_COLUMNS: tuple[str, ...] = (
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
    "hours_stock_status",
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
)

BRONZE_QUARANTINE_COLUMNS: tuple[str, ...] = (
    "store_id",
    "product_id",
    "dt",
    "sale_amount",
    "discount",
    "_quarantine_reason",
    "_source_split",
)


@dataclass(frozen=True, slots=True)
class BronzeStageResult:
    duckdb_path: str
    daily_rows_staged: int
    quarantine_rows_staged: int
    elapsed_seconds: float


def stage_polars_to_duckdb_bronze(
    daily_df: pl.DataFrame,
    duckdb_path: Path,
    *,
    quarantine_df: pl.DataFrame | None = None,
    memory_limit: str = "4GB",
    threads: int = 8,
) -> BronzeStageResult:
    """Stage in-memory Polars DataFrames directly into DuckDB `bronze` schema (used by tests & leakage proof)."""
    t0 = time.perf_counter()
    duckdb_path.parent.mkdir(parents=True, exist_ok=True)

    daily_typed = daily_df.select(list(BRONZE_DAILY_COLUMNS)).with_columns(
        pl.col("hours_stock_status").cast(pl.List(pl.Int8))
    )

    if quarantine_df is None or quarantine_df.is_empty():
        q_typed = pl.DataFrame(
            schema={
                "store_id": pl.Int64,
                "product_id": pl.Int64,
                "dt": pl.String,
                "sale_amount": pl.Float64,
                "discount": pl.Float64,
                "_quarantine_reason": pl.String,
                "_source_split": pl.String,
            }
        )
    else:
        q_typed = quarantine_df.select(list(BRONZE_QUARANTINE_COLUMNS))

    with duckdb.connect(str(duckdb_path)) as con:
        con.execute(f"SET memory_limit = '{memory_limit}'")
        con.execute(f"SET threads = {threads}")
        con.execute("CREATE SCHEMA IF NOT EXISTS bronze")
        con.register("_tmp_daily", daily_typed.to_arrow())
        con.execute("CREATE OR REPLACE TABLE bronze.daily_sales AS SELECT * FROM _tmp_daily")
        con.unregister("_tmp_daily")

        con.register("_tmp_quarantine", q_typed.to_arrow())
        con.execute(
            "CREATE OR REPLACE TABLE bronze.quarantine_events AS SELECT * FROM _tmp_quarantine"
        )
        con.unregister("_tmp_quarantine")

        daily_cnt = int(con.execute("SELECT COUNT(*) FROM bronze.daily_sales").fetchone()[0])
        q_cnt = int(con.execute("SELECT COUNT(*) FROM bronze.quarantine_events").fetchone()[0])

    return BronzeStageResult(
        duckdb_path=str(duckdb_path),
        daily_rows_staged=daily_cnt,
        quarantine_rows_staged=q_cnt,
        elapsed_seconds=round(time.perf_counter() - t0, 2),
    )


def stage_delta_bronze_to_duckdb(
    settings: Settings,
    duckdb_path: Path | None = None,
) -> BronzeStageResult:
    """Stream Module 1 Delta 3.x Bronze & Quarantine into DuckDB `bronze` schema under 4GB cap."""
    t0 = time.perf_counter()
    db_path = (duckdb_path or (settings.warehouse_dir / "omnimarket.duckdb")).resolve()
    db_path.parent.mkdir(parents=True, exist_ok=True)

    bronze_delta_path = settings.bronze_dir / "freshretail_daily_delta"
    quarantine_delta_path = settings.bronze_dir / "bronze_quarantine_delta"
    if not bronze_delta_path.is_dir():
        raise FileNotFoundError(
            f"Missing Bronze Delta table at {bronze_delta_path}. "
            "Run `uv run python -m omnichannel.bronze.pipeline` first."
        )

    dt_bronze = deltalake.DeltaTable(bronze_delta_path)
    dt_quarantine = deltalake.DeltaTable(quarantine_delta_path)

    # Read partitioned monthly slices via DataFusion so RAM stays tightly bounded
    with duckdb.connect(str(db_path)) as con:
        con.execute(f"SET memory_limit = '{settings.duckdb_memory_limit}'")
        con.execute(f"SET threads = {settings.duckdb_threads}")
        con.execute("CREATE SCHEMA IF NOT EXISTS bronze")
        con.execute("DROP TABLE IF EXISTS bronze.daily_sales")

        months = sorted(
            pl.from_arrow(dt_bronze.to_pyarrow_table(columns=["dt_month"], engine="datafusion"))
            .unique()
            .to_series()
            .to_list()
        )
        first = True
        for month in months:
            arrow_tbl = pa.table(
                dt_bronze.to_pyarrow_table(
                    columns=list(BRONZE_DAILY_COLUMNS),
                    filters=[("dt_month", "=", month)],
                    engine="datafusion",
                )
            )
            pl_chunk = pl.from_arrow(arrow_tbl).with_columns(
                pl.col("hours_stock_status").cast(pl.List(pl.Int8))
            )
            con.register("_tmp_chunk", pl_chunk.to_arrow())
            if first:
                con.execute("CREATE TABLE bronze.daily_sales AS SELECT * FROM _tmp_chunk")
                first = False
            else:
                con.execute("INSERT INTO bronze.daily_sales SELECT * FROM _tmp_chunk")
            con.unregister("_tmp_chunk")

        q_tbl = pl.from_arrow(
            dt_quarantine.to_pyarrow_table(
                columns=list(BRONZE_QUARANTINE_COLUMNS),
                engine="datafusion",
            )
        )
        con.register("_tmp_q", q_tbl.to_arrow())
        con.execute("CREATE OR REPLACE TABLE bronze.quarantine_events AS SELECT * FROM _tmp_q")
        con.unregister("_tmp_q")

        daily_cnt = int(con.execute("SELECT COUNT(*) FROM bronze.daily_sales").fetchone()[0])
        q_cnt = int(con.execute("SELECT COUNT(*) FROM bronze.quarantine_events").fetchone()[0])

    return BronzeStageResult(
        duckdb_path=str(db_path),
        daily_rows_staged=daily_cnt,
        quarantine_rows_staged=q_cnt,
        elapsed_seconds=round(time.perf_counter() - t0, 2),
    )
