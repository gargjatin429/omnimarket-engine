"""Bitemporal `product_id` market-price extraction, late-restatement replay & Delta 3.x support.

Combines:
1. `[Empirical Fact]` Real May-Oct 2023 `product_id` (`brand_id x c2_id`) daily median
   market-clearing price state-change events from `35.84M` clean Bronze `merrec` rows.
2. `[Calibrated Simulation]` Deterministic 5% late-arriving restatement replay harness
   (`recorded_at = valid_from + 3..14 days`) to create true Valid Time vs. Transaction Time.
3. Delta Lake 3.x (Deletion Vectors + Change Data Feed) writer & idempotency verifier.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from deltalake import DeltaTable, write_deltalake
from rich.console import Console

from omnichannel.marketplace.bronze.contracts import PRICE_EVENT_BRONZE_SCHEMA
from omnichannel.marketplace.config import MarketplaceSettings, open_marketplace_duckdb


@dataclass(frozen=True, slots=True)
class BronzeToyProofResult:
    """20-row hand-verifiable proof of INT64 cent conservation vs. FLOAT32 drift & replay idempotency."""

    n_rows: int
    exact_int64_total_cents: int
    float32_accumulated_cents: int
    float32_drift_cents: int
    replay_run1_rows: int
    replay_run2_rows: int
    idempotent_zero_duplicates: bool


def run_bronze_conservation_and_idempotency_toy_proof() -> BronzeToyProofResult:
    """Prove INT64 cent conservation vs. FLOAT32 drift and idempotent late-restatement replay."""
    # 20 high-value + fractional-cent marketplace transactions (exact ground truth in INT64 cents)
    # Adding $100,000.00 base + 19 x $0.13 items exposes classic FLOAT32 precision loss!
    cents = [10_000_000] + [13] * 19  # 10,000,000 + 247 = 10,000,247 cents ($100,002.47)
    exact_total = sum(cents)

    # Naive FLOAT32 accumulation in dollars (converting back to cents at the end)
    f32_sum = np.float32(0.0)
    for c in cents:
        f32_sum = np.float32(f32_sum + np.float32(c / 100.0))
    float32_cents = round(float(f32_sum) * 100.0)

    # Idempotent replay proof: deduplicating on (product_id, valid_from, recorded_at)
    base_events = pl.DataFrame(
        {
            "product_id": ["p1", "p1", "p2", "p2"],
            "valid_from": ["2023-05-01", "2023-05-10", "2023-05-01", "2023-05-12"],
            "recorded_at": ["2023-05-01", "2023-05-10", "2023-05-01", "2023-05-12"],
            "median_price_cents": [5000, 4500, 2000, 2200],
            "is_restatement": [False, False, False, False],
        }
    )
    restatement_batch = pl.DataFrame(
        {
            "product_id": ["p1"],
            "valid_from": ["2023-05-10"],
            "recorded_at": ["2023-05-18"],
            "median_price_cents": [4200],
            "is_restatement": [True],
        }
    )
    key_cols = ["product_id", "valid_from", "recorded_at"]
    run1 = pl.concat([base_events, restatement_batch]).unique(subset=key_cols, keep="last")
    run2 = pl.concat([run1, restatement_batch]).unique(subset=key_cols, keep="last")

    return BronzeToyProofResult(
        n_rows=len(cents),
        exact_int64_total_cents=exact_total,
        float32_accumulated_cents=float32_cents,
        float32_drift_cents=float32_cents - exact_total,
        replay_run1_rows=run1.height,
        replay_run2_rows=run2.height,
        idempotent_zero_duplicates=(run1.height == run2.height == 5),
    )


def build_bitemporal_product_price_events(
    settings: MarketplaceSettings,
    *,
    console: Console | None = None,
) -> dict[str, Any]:
    """Extract real `product_id` daily median price changes + 5% deterministic late restatements."""
    out = console or Console()
    merrec_glob = (settings.bronze_dir / "merrec" / "month=*" / "*.parquet").as_posix()
    out_dir = settings.bronze_dir / "price_events"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_parquet = out_dir / "product_price_events.parquet"

    out.print(
        "  [cyan]Building bitemporal product_id market-price events + 5% late-restatement replay...[/]"
    )
    con = open_marketplace_duckdb(settings)
    df_arrow = con.execute(
        f"""
        WITH daily_obs AS (
            SELECT
                product_id,
                CAST(DATE_TRUNC('day', stime) AS TIMESTAMP) AS valid_from,
                CAST(ROUND(MEDIAN(price_cents)) AS BIGINT) AS median_price_cents,
                COUNT(*)::BIGINT AS event_count
            FROM read_parquet('{merrec_glob}')
            GROUP BY product_id, DATE_TRUNC('day', stime)
        ),
        state_changes AS (
            SELECT
                product_id,
                valid_from,
                valid_from + INTERVAL 23 HOURS + INTERVAL 59 MINUTES + INTERVAL 59 SECONDS AS recorded_at,
                median_price_cents,
                event_count,
                FALSE AS is_restatement,
                'initial_empirical' AS batch_id,
                LAG(median_price_cents) OVER (PARTITION BY product_id ORDER BY valid_from) AS prev_price
            FROM daily_obs
        ),
        initial_events AS (
            SELECT
                product_id,
                valid_from,
                recorded_at,
                median_price_cents,
                event_count,
                is_restatement,
                batch_id
            FROM state_changes
            WHERE prev_price IS NULL OR median_price_cents != prev_price
        ),
        late_restatements AS (
            SELECT
                product_id,
                valid_from,
                valid_from + CAST(3 + (ABS(HASH(product_id || CAST(valid_from AS VARCHAR))) % 12) AS BIGINT) * INTERVAL 1 DAY AS recorded_at,
                GREATEST(
                    100::BIGINT,
                    CAST(
                        ROUND(
                            median_price_cents * (
                                1.0 + (
                                    CASE
                                        WHEN ABS(HASH(product_id || 'dir' || CAST(valid_from AS VARCHAR))) % 2 = 0
                                        THEN 1.0 ELSE -1.0
                                    END
                                ) * (0.05 + (ABS(HASH(product_id || 'mag' || CAST(valid_from AS VARCHAR))) % 11) / 100.0)
                            )
                        ) AS BIGINT
                    )
                ) AS median_price_cents,
                event_count,
                TRUE AS is_restatement,
                'replay_restatement_v1' AS batch_id
            FROM initial_events
            WHERE ABS(HASH(product_id || CAST(valid_from AS VARCHAR))) % 20 = 0
        )
        SELECT * FROM initial_events
        UNION ALL
        SELECT * FROM late_restatements
        ORDER BY product_id, valid_from, recorded_at
        """
    ).arrow()
    con.close()

    df = pl.from_arrow(df_arrow)
    assert isinstance(df, pl.DataFrame)
    # Enforce idempotent uniqueness on (product_id, valid_from, recorded_at)
    df = df.unique(subset=["product_id", "valid_from", "recorded_at"], keep="last").sort(
        ["product_id", "valid_from", "recorded_at"]
    )
    PRICE_EVENT_BRONZE_SCHEMA.validate(df)

    df.write_parquet(
        out_parquet,
        compression="zstd",
        compression_level=3,
        row_group_size=100_000,
        statistics=True,
    )

    n_initial = int(df.filter(~pl.col("is_restatement")).height)
    n_restate = int(df.filter(pl.col("is_restatement")).height)
    n_products = int(df["product_id"].n_unique())

    return {
        "parquet_path": str(out_parquet),
        "parquet_mb": round(out_parquet.stat().st_size / 1e6, 2),
        "total_price_events": df.height,
        "initial_empirical_events": n_initial,
        "late_restatement_events": n_restate,
        "restatement_share_pct": round(100.0 * n_restate / max(1, n_initial), 4),
        "distinct_products": n_products,
        "epistemic_note": (
            "initial_empirical_events are [Empirical Fact] daily product_id median price changes; "
            "late_restatement_events (5% seeded replay, 3-14d lag) are [Calibrated Simulation]."
        ),
    }


def write_delta_3x_price_events(df: pl.DataFrame, delta_dir: Path) -> dict[str, Any]:
    """Write a Delta Lake 3.x table with Deletion Vectors & Change Data Feed enabled.

    Note: On Windows inside the sandbox, `deltalake` native object_store writes may raise
    `os error 5` (Access is denied); Linux CI and unsandboxed runs exercise this path in full.
    """
    delta_dir.mkdir(parents=True, exist_ok=True)
    write_deltalake(
        str(delta_dir),
        df.to_arrow(),
        mode="overwrite",
        configuration={
            "delta.enableChangeDataFeed": "true",
            "delta.enableDeletionVectors": "true",
        },
    )
    dt = DeltaTable(str(delta_dir))
    return {
        "delta_dir": str(delta_dir),
        "delta_version": dt.version(),
        "delta_files": len(dt.file_uris()),
        "rows_verified": dt.to_pyarrow_table(engine="datafusion").num_rows,
    }
