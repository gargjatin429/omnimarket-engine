"""Hand-verifiable ~20-row toy proofs for Pillar 3 P3-M0.

1. Naive Shard-Index Slicing vs. Fixed-Stratum Boundary Trimming (longitudinal completeness).
2. Naive Latest-Price Join vs. Point-in-Time Bitemporal ASOF JOIN (exact INT64-cent GMV).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

import duckdb
import polars as pl

from omnichannel.marketplace.config import UserStratum


@dataclass(frozen=True, slots=True)
class BoundaryTrimProofResult:
    """Summary of the 20-row longitudinal shard-slicing vs. fixed-stratum proof."""

    total_toy_rows: int
    naive_retained_rows: int
    naive_repeat_users: int
    naive_broken_boundary_users: int
    stratified_retained_rows: int
    stratified_repeat_users: int
    stratified_broken_boundary_users: int
    trimmed_edge_rows: int
    trimmed_boundary_users: list[int]


@dataclass(frozen=True, slots=True)
class BitemporalPriceProofResult:
    """Summary of the 20-row Naive Latest-Price vs. Bitemporal ASOF JOIN proof."""

    purchase_events: int
    ground_truth_gmv_cents: int
    naive_latest_gmv_cents: int
    naive_bias_cents: int
    naive_bias_pct: float
    bitemporal_asof_gmv_cents: int
    bitemporal_error_cents: int


def run_boundary_trim_toy_proof() -> BoundaryTrimProofResult:
    """Prove why raw shard-index slicing breaks longitudinal tracking across months.

    Setup (20 rows across Month 1 and Month 2):
      - Fixed stratum: user_id in [100, 104].
      - Because shard counts grow in Month 2, shard_idx=1 shifts in Month 2:
          Month 1 shard_idx=1 covers users [100..105] (105 is a right-edge boundary user).
          Month 2 shard_idx=1 drifts to users [90..99] (misses [100..104] completely!).
          Month 2 shard_idx=2 covers users [100..105] (found via Parquet-footer binary search).
    """
    rows: list[dict[str, Any]] = [
        # Month 1, shard_idx=1: users 100..104 (in stratum) + user 105 (boundary edge, split across shard 1 & 2)
        {"month": "202305", "shard_idx": 1, "user_id": 100, "event": "item_view"},
        {"month": "202305", "shard_idx": 1, "user_id": 100, "event": "buy_comp"},
        {"month": "202305", "shard_idx": 1, "user_id": 101, "event": "item_view"},
        {"month": "202305", "shard_idx": 1, "user_id": 102, "event": "item_view"},
        {"month": "202305", "shard_idx": 1, "user_id": 103, "event": "item_view"},
        {"month": "202305", "shard_idx": 1, "user_id": 104, "event": "item_view"},
        {"month": "202305", "shard_idx": 1, "user_id": 105, "event": "item_view"},  # boundary edge
        # Month 1, shard_idx=2: rest of user 105's session (not downloaded if only shard 1 pulled!)
        {"month": "202305", "shard_idx": 2, "user_id": 105, "event": "buy_comp"},
        # Month 2, shard_idx=1: drifted to users 90..94 (wrong users if using naive shard_idx=1!)
        {"month": "202306", "shard_idx": 1, "user_id": 90, "event": "item_view"},
        {"month": "202306", "shard_idx": 1, "user_id": 91, "event": "item_view"},
        {"month": "202306", "shard_idx": 1, "user_id": 92, "event": "item_view"},
        {"month": "202306", "shard_idx": 1, "user_id": 93, "event": "item_view"},
        {"month": "202306", "shard_idx": 1, "user_id": 94, "event": "item_view"},
        # Month 2, shard_idx=2: covering shard for fixed stratum [100, 104] + boundary edge 105
        {"month": "202306", "shard_idx": 2, "user_id": 100, "event": "item_view"},
        {"month": "202306", "shard_idx": 2, "user_id": 100, "event": "buy_comp"},
        {"month": "202306", "shard_idx": 2, "user_id": 101, "event": "item_view"},
        {"month": "202306", "shard_idx": 2, "user_id": 102, "event": "buy_comp"},
        {"month": "202306", "shard_idx": 2, "user_id": 103, "event": "item_view"},
        {"month": "202306", "shard_idx": 2, "user_id": 105, "event": "item_view"},  # boundary edge
        # Month 2, shard_idx=3: rest of user 105's Month 2 session
        {"month": "202306", "shard_idx": 3, "user_id": 105, "event": "buy_comp"},
    ]
    df = pl.DataFrame(rows)
    stratum = UserStratum(name="toy_mid", user_id_min=100, user_id_max=104)

    # Full-universe ground truth event counts per (month, user_id)
    truth_counts = df.group_by(["month", "user_id"]).agg(pl.len().alias("truth_n"))

    # Naive approach: pull shard_idx == 1 in both months without boundary trimming
    naive_df = df.filter(pl.col("shard_idx") == 1)
    naive_repeat = int(
        naive_df.group_by("user_id")
        .agg(pl.col("month").n_unique().alias("n_months"))
        .filter(pl.col("n_months") >= 2)
        .height
    )
    naive_broken = int(
        naive_df.group_by(["month", "user_id"])
        .agg(pl.len().alias("obs_n"))
        .join(truth_counts, on=["month", "user_id"], how="left")
        .filter(pl.col("obs_n") < pl.col("truth_n"))
        .select("user_id")
        .n_unique()
    )

    # SOTA approach: footer-resolved covering shards (M1 shard 1, M2 shard 2) + exact interval trim
    covering_df = df.filter(
        ((pl.col("month") == "202305") & (pl.col("shard_idx") == 1))
        | ((pl.col("month") == "202306") & (pl.col("shard_idx") == 2))
    )
    in_stratum = covering_df.filter(
        pl.col("user_id").is_between(stratum.user_id_min, stratum.user_id_max)
    )
    edge_trimmed = covering_df.filter(
        ~pl.col("user_id").is_between(stratum.user_id_min, stratum.user_id_max)
    )
    strat_repeat = int(
        in_stratum.group_by("user_id")
        .agg(pl.col("month").n_unique().alias("n_months"))
        .filter(pl.col("n_months") >= 2)
        .height
    )
    strat_broken = int(
        in_stratum.group_by(["month", "user_id"])
        .agg(pl.len().alias("obs_n"))
        .join(truth_counts, on=["month", "user_id"], how="left")
        .filter(pl.col("obs_n") < pl.col("truth_n"))
        .select("user_id")
        .n_unique()
    )

    return BoundaryTrimProofResult(
        total_toy_rows=df.height,
        naive_retained_rows=naive_df.height,
        naive_repeat_users=naive_repeat,
        naive_broken_boundary_users=naive_broken,
        stratified_retained_rows=in_stratum.height,
        stratified_repeat_users=strat_repeat,
        stratified_broken_boundary_users=strat_broken,
        trimmed_edge_rows=edge_trimmed.height,
        trimmed_boundary_users=sorted(edge_trimmed["user_id"].unique().to_list()),
    )


def run_bitemporal_price_toy_proof() -> BitemporalPriceProofResult:
    """Prove why Naive Latest-Price Join distorts GMV vs. Point-in-Time Bitemporal ASOF JOIN.

    Setup (20 rows total: 12 purchase events + 8 bitemporal price-history rows):
      - 3 items are repriced downward/upward over May 2023.
      - Item 10 also receives a late-arriving restatement (`recorded_at` after cutoff `2023-05-20`)
        so we prove BOTH Valid Time (`valid_from <= event_ts`) and Transaction Time
        (`recorded_at <= as_of_ts`) filtering using exact INT64 cents.
    """
    as_of_cutoff = datetime(2023, 5, 20, 23, 59, 59)

    price_history = pl.DataFrame(
        [
            # item 10: $100 -> $80 on May 10 -> $60 on May 18; plus late restatement recorded May 25
            {
                "item_id": 10,
                "valid_from": datetime(2023, 5, 1, 0, 0, 0),
                "recorded_at": datetime(2023, 5, 1, 0, 0, 5),
                "price_cents": 10_000,
            },
            {
                "item_id": 10,
                "valid_from": datetime(2023, 5, 10, 0, 0, 0),
                "recorded_at": datetime(2023, 5, 10, 0, 0, 5),
                "price_cents": 8_000,
            },
            {
                "item_id": 10,
                "valid_from": datetime(2023, 5, 18, 0, 0, 0),
                "recorded_at": datetime(2023, 5, 18, 0, 0, 5),
                "price_cents": 6_000,
            },
            {
                "item_id": 10,
                "valid_from": datetime(2023, 5, 10, 0, 0, 0),
                "recorded_at": datetime(2023, 5, 25, 12, 0, 0),  # AFTER as_of_cutoff!
                "price_cents": 7_500,
            },
            # item 20: $50 -> $40 on May 12
            {
                "item_id": 20,
                "valid_from": datetime(2023, 5, 1, 0, 0, 0),
                "recorded_at": datetime(2023, 5, 1, 0, 0, 5),
                "price_cents": 5_000,
            },
            {
                "item_id": 20,
                "valid_from": datetime(2023, 5, 12, 0, 0, 0),
                "recorded_at": datetime(2023, 5, 12, 0, 0, 5),
                "price_cents": 4_000,
            },
            # item 30: $25 -> $35 on May 15 (price increase)
            {
                "item_id": 30,
                "valid_from": datetime(2023, 5, 1, 0, 0, 0),
                "recorded_at": datetime(2023, 5, 1, 0, 0, 5),
                "price_cents": 2_500,
            },
            {
                "item_id": 30,
                "valid_from": datetime(2023, 5, 15, 0, 0, 0),
                "recorded_at": datetime(2023, 5, 15, 0, 0, 5),
                "price_cents": 3_500,
            },
        ]
    )

    purchases = pl.DataFrame(
        [
            {
                "order_id": 1,
                "item_id": 10,
                "event_ts": datetime(2023, 5, 3, 10, 0),
                "true_cents": 10_000,
            },
            {
                "order_id": 2,
                "item_id": 10,
                "event_ts": datetime(2023, 5, 5, 12, 0),
                "true_cents": 10_000,
            },
            {
                "order_id": 3,
                "item_id": 10,
                "event_ts": datetime(2023, 5, 11, 9, 0),
                "true_cents": 8_000,
            },
            {
                "order_id": 4,
                "item_id": 10,
                "event_ts": datetime(2023, 5, 15, 14, 0),
                "true_cents": 8_000,
            },
            {
                "order_id": 5,
                "item_id": 10,
                "event_ts": datetime(2023, 5, 19, 16, 0),
                "true_cents": 6_000,
            },
            {
                "order_id": 6,
                "item_id": 20,
                "event_ts": datetime(2023, 5, 2, 8, 0),
                "true_cents": 5_000,
            },
            {
                "order_id": 7,
                "item_id": 20,
                "event_ts": datetime(2023, 5, 8, 11, 0),
                "true_cents": 5_000,
            },
            {
                "order_id": 8,
                "item_id": 20,
                "event_ts": datetime(2023, 5, 14, 13, 0),
                "true_cents": 4_000,
            },
            {
                "order_id": 9,
                "item_id": 20,
                "event_ts": datetime(2023, 5, 18, 17, 0),
                "true_cents": 4_000,
            },
            {
                "order_id": 10,
                "item_id": 30,
                "event_ts": datetime(2023, 5, 4, 15, 0),
                "true_cents": 2_500,
            },
            {
                "order_id": 11,
                "item_id": 30,
                "event_ts": datetime(2023, 5, 10, 18, 0),
                "true_cents": 2_500,
            },
            {
                "order_id": 12,
                "item_id": 30,
                "event_ts": datetime(2023, 5, 17, 20, 0),
                "true_cents": 3_500,
            },
        ]
    )

    con = duckdb.connect(":memory:")
    con.register("price_history", price_history)
    con.register("purchases", purchases)

    row = con.execute(
        """
        WITH latest_price AS (
            SELECT item_id, price_cents
            FROM price_history
            QUALIFY ROW_NUMBER() OVER (PARTITION BY item_id ORDER BY valid_from DESC, recorded_at DESC) = 1
        ),
        known_prices AS (
            SELECT item_id, valid_from, price_cents
            FROM price_history
            WHERE recorded_at <= ?
            QUALIFY ROW_NUMBER() OVER (PARTITION BY item_id, valid_from ORDER BY recorded_at DESC) = 1
        ),
        naive_join AS (
            SELECT SUM(l.price_cents)::BIGINT AS naive_cents
            FROM purchases p
            JOIN latest_price l USING (item_id)
        ),
        asof_join AS (
            SELECT
                SUM(p.true_cents)::BIGINT AS truth_cents,
                SUM(k.price_cents)::BIGINT AS asof_cents
            FROM purchases p
            ASOF JOIN known_prices k
                ON p.item_id = k.item_id
               AND p.event_ts >= k.valid_from
        )
        SELECT truth_cents, naive_cents, asof_cents
        FROM asof_join, naive_join
        """,
        [as_of_cutoff],
    ).fetchone()
    con.close()

    assert row is not None
    truth_cents, naive_cents, asof_cents = int(row[0]), int(row[1]), int(row[2])
    bias_cents = naive_cents - truth_cents
    return BitemporalPriceProofResult(
        purchase_events=purchases.height,
        ground_truth_gmv_cents=truth_cents,
        naive_latest_gmv_cents=naive_cents,
        naive_bias_cents=bias_cents,
        naive_bias_pct=round(100.0 * bias_cents / truth_cents, 4),
        bitemporal_asof_gmv_cents=asof_cents,
        bitemporal_error_cents=asof_cents - truth_cents,
    )
