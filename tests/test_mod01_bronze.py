"""Module 1 (Layer 2 — Bronze Lakehouse) offline CI-safe unit tests & toy proofs.

Covers:
1. 20-row hand-verifiable Pandera quarantine + exact micro-unit conservation toy proof
2. 2D Hilbert curve 4x4 bijection & unit-Manhattan locality toy proof
3. 4-leaf SHA-256 Merkle Tree root determinism, O(log N) proof, and 1-bit tamper rejection
4. 20-row Delta Lake 3.x incremental replay (late restatement MERGE, delayed backfill + idempotent
   replay, compliance purge DELETE, CDF verification, time-travel, and chaos crash-recovery)
5. Polars streaming + ADBC zero-copy ingest into DuckDB with exact DECIMAL control totals
6. Streaming micro-batch hourly Pandera validation on exploded 24-hour arrays
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from omnichannel.bronze.adbc_bridge import stream_dataframe_to_duckdb_adbc
from omnichannel.bronze.benchmarks import hilbert_xy_to_d
from omnichannel.bronze.contracts import (
    exact_units_to_micro,
    split_valid_and_quarantine,
    validate_bronze_daily,
    validate_hourly_streaming_microbatches,
)
from omnichannel.bronze.merkle import (
    MerkleLeaf,
    build_merkle_manifest,
    verify_merkle_proof,
)
from omnichannel.bronze.replay_harness import run_incremental_replay_pipeline


def _make_toy_20_row_freshretail() -> pl.DataFrame:
    """Create a hand-verifiable 20-row FreshRetailNet-50K-shaped dataset across 4 days.

    - 16 valid rows across dates 2024-03-28..2024-03-31 (4 valid rows/day)
      sale_amount = 2.40 each -> exact 0.10 per hour across 24 hours -> total valid = 38.40
    - 4 corrupted rows:
      * 2 rows with discount == 0.0 (discount_zero_sentinel)
      * 1 row with discount == 1.088 (discount_gt_one)
      * 1 row with sale_amount == -1.5 (invalid_sale_amount)
    """
    dates = ["2024-03-28", "2024-03-29", "2024-03-30", "2024-03-31"]
    rows: list[dict[str, object]] = []
    idx = 0
    for d_i, dt_str in enumerate(dates):
        for s_i in range(4):
            idx += 1
            rows.append(
                {
                    "city_id": 1 if s_i < 2 else 2,
                    "store_id": 10 + s_i,
                    "management_group_id": 1,
                    "first_category_id": 3,
                    "second_category_id": 12,
                    "third_category_id": 45,
                    "product_id": 100 + d_i * 10 + s_i,
                    "dt": dt_str,
                    "sale_amount": 2.40,
                    "hours_sale": [0.10] * 24,
                    "stock_hour6_22_cnt": 2 if s_i % 2 == 0 else 0,
                    "hours_stock_status": [0] * 22 + [1, 1] if s_i % 2 == 0 else [0] * 24,
                    "discount": 1.00 if s_i < 2 else 0.80,
                    "holiday_flag": 0,
                    "activity_flag": 0 if s_i < 2 else 1,
                    "precpt": 1.5,
                    "avg_temperature": 21.0,
                    "avg_humidity": 65.0,
                    "avg_wind_level": 2.0,
                }
            )

    # 4 corrupted rows (distinct primary keys so each hits its exact domain rule)
    anomalies = [
        (501, 901, "2024-03-28", 14.0, 0.0),  # discount_zero_sentinel
        (502, 902, "2024-03-29", 15.0, 0.0),  # discount_zero_sentinel
        (503, 903, "2024-03-30", 3.0, 1.088),  # discount_gt_one
        (504, 904, "2024-03-31", -1.5, 0.90),  # invalid_sale_amount
    ]
    for sid, pid, dt_str, sale, disc in anomalies:
        rows.append(
            {
                "city_id": 1,
                "store_id": sid,
                "management_group_id": 1,
                "first_category_id": 3,
                "second_category_id": 12,
                "third_category_id": 45,
                "product_id": pid,
                "dt": dt_str,
                "sale_amount": sale,
                "hours_sale": [0.0] * 24,
                "stock_hour6_22_cnt": 0,
                "hours_stock_status": [0] * 24,
                "discount": disc,
                "holiday_flag": 0,
                "activity_flag": 0,
                "precpt": 0.0,
                "avg_temperature": 20.0,
                "avg_humidity": 60.0,
                "avg_wind_level": 1.0,
            }
        )

    assert len(rows) == 20
    return pl.DataFrame(rows)


def test_toy_20_row_pandera_quarantine_and_conservation() -> None:
    toy = _make_toy_20_row_freshretail()
    valid, quarantine = split_valid_and_quarantine(toy)

    assert valid.height == 16
    assert quarantine.height == 4
    assert valid.height + quarantine.height == toy.height

    # Exact micro-unit conservation
    raw_micro = exact_units_to_micro(toy["sale_amount"])
    assert (
        exact_units_to_micro(valid["sale_amount"]) + exact_units_to_micro(quarantine["sale_amount"])
        == raw_micro
    )
    assert exact_units_to_micro(valid["sale_amount"]) == 38_400_000  # 16 * 2.40

    validated = validate_bronze_daily(valid)
    assert validated.height == 16

    reasons = dict(
        quarantine.group_by("_quarantine_reason").len().sort("_quarantine_reason").iter_rows()
    )
    assert reasons == {
        "discount_gt_one": 1,
        "discount_zero_sentinel": 2,
        "invalid_sale_amount": 1,
    }


def test_hilbert_4x4_bijection_and_locality() -> None:
    """Prove 2D Hilbert curve maps 4x4 grid bijectively to 0..15 with unit-step locality."""
    coords = [(x, y) for x in range(4) for y in range(4)]
    xs = np.array([c[0] for c in coords], dtype=np.int64)
    ys = np.array([c[1] for c in coords], dtype=np.int64)
    ds = hilbert_xy_to_d(xs, ys, order=2)

    assert sorted(ds.tolist()) == list(range(16))

    ordered_coords = [coords[i] for i in np.argsort(ds)]
    for (x1, y1), (x2, y2) in itertools.pairwise(ordered_coords):
        manhattan = abs(x1 - x2) + abs(y1 - y2)
        assert manhattan == 1


def test_merkle_manifest_4_leaf_proof_and_tamper_rejection(tmp_path: Path) -> None:
    leaves = [
        MerkleLeaf.from_partition("2024-03", 100, 12_345_000, delta_version=5),
        MerkleLeaf.from_partition("2024-04", 200, 23_456_000, delta_version=5),
        MerkleLeaf.from_partition("2024-05", 150, 18_000_000, delta_version=5),
        MerkleLeaf.from_partition("2024-06", 175, 21_500_000, delta_version=5),
    ]
    m1 = build_merkle_manifest("bronze_toy", delta_version=5, leaves=leaves)
    m2 = build_merkle_manifest("bronze_toy", delta_version=5, leaves=list(reversed(leaves)))

    # Order-independent deterministic root
    assert m1.merkle_root == m2.merkle_root
    assert len(m1.merkle_root) == 64

    # Every leaf verifies in O(log2(4)) = 2 steps
    for leaf in m1.leaves:
        proof = m1.proofs[leaf.partition_key]
        assert len(proof) == 2
        assert verify_merkle_proof(leaf.leaf_hash, proof, m1.merkle_root)

    # Changing 1 single micro-unit invalidates the proof immediately
    tampered = MerkleLeaf.from_partition("2024-04", 200, 23_456_001, delta_version=5)
    assert not verify_merkle_proof(tampered.leaf_hash, m1.proofs["2024-04"], m1.merkle_root)

    manifest_file = tmp_path / "merkle.json"
    m1.save(manifest_file)
    assert manifest_file.is_file()


def test_streaming_hourly_microbatch_contracts(tmp_path: Path) -> None:
    toy = _make_toy_20_row_freshretail()
    pq_path = tmp_path / "toy.parquet"
    toy.write_parquet(pq_path)

    # Filter out negative sales too by passing only valid-discount positive rows in a small batch
    clean_only = toy.filter(
        (pl.col("discount") > 0.0) & (pl.col("discount") <= 1.0) & (pl.col("sale_amount") >= 0.0)
    )
    clean_pq = tmp_path / "toy_clean.parquet"
    clean_only.write_parquet(clean_pq)

    audit = validate_hourly_streaming_microbatches(
        [clean_pq],
        hourly_batch_rows=120,  # 5 daily rows per micro-batch -> 4 micro-batches for 16 rows
        filter_clean_discounts=True,
    )
    assert audit.passed is True
    assert audit.daily_rows_scanned == 16
    assert audit.total_hourly_rows_validated == 16 * 24
    assert audit.micro_batches_validated == 4
    assert audit.unit_conservation_diff_units == pytest.approx(0.0, abs=1e-6)


def test_adbc_zero_copy_duckdb_decimal_control(tmp_path: Path) -> None:
    toy = _make_toy_20_row_freshretail()
    valid, _ = split_valid_and_quarantine(toy)
    valid = valid.with_columns(
        pl.col("dt").str.slice(0, 7).alias("dt_month"),
        pl.lit("train").alias("_source_split"),
        pl.lit(1).alias("_replay_day"),
        pl.lit("initial_load").alias("_record_op"),
    )

    res = stream_dataframe_to_duckdb_adbc(
        valid,
        tmp_path / "control.duckdb",
        "bronze_daily_control",
        memory_limit="1GB",
        threads=2,
        chunk_rows=5,
        benchmark_slice_rows=16,
    )
    assert res.exact_match is True
    assert res.rows_loaded == 16
    assert res.chunks_streamed == 4
    assert res.polars_exact_units == "38.400000"
    assert res.duckdb_decimal_units == "38.400000"


def test_delta_3x_replay_cdf_time_travel_and_chaos_recovery(tmp_path: Path) -> None:
    """End-to-end 20-row toy proof of Delta 3.x replay, MERGE restatement, backfill, purge & chaos."""
    toy = _make_toy_20_row_freshretail()
    summary, manifest = run_incremental_replay_pipeline(
        train_df_or_path=toy,
        eval_df_or_path=None,
        bronze_root=tmp_path / "bronze",
        wave_days=2,
        restatement_sample_size=2,
        purge_synthetic_rows=3,
    )

    assert summary.delta_protocol["min_reader_version"] == 3
    assert summary.delta_protocol["min_writer_version"] == 7
    assert "deletionVectors" in summary.delta_protocol["reader_features"]
    assert "changeDataFeed" in summary.delta_protocol["writer_features"]

    assert summary.total_raw_rows_processed == 20
    assert summary.valid_bronze_rows == 16
    assert summary.quarantined_rows == 4
    assert summary.conservation_exact_row_match is True
    assert summary.conservation_exact_units_micro_match is True

    assert summary.restatement_rows_updated == 2
    assert summary.backfill_rows_inserted > 0
    assert summary.backfill_idempotent_duplicate_check_passed is True
    assert summary.purge_rows_deleted == 3

    # CDF logs updates from both the late restatement MERGE and the idempotent duplicate backfill replay
    expected_updates = summary.restatement_rows_updated + summary.backfill_rows_inserted
    assert summary.cdf_change_type_counts.get("insert", 0) > 0
    assert summary.cdf_change_type_counts.get("update_preimage", 0) == expected_updates
    assert summary.cdf_change_type_counts.get("update_postimage", 0) == expected_updates
    assert summary.cdf_change_type_counts.get("delete", 0) == 3

    assert summary.time_travel_verified is True
    assert summary.chaos_crash_recovery_passed is True
    assert summary.merkle_partitions_verified == len(manifest.leaves)
    assert summary.merkle_tamper_detection_passed is True
