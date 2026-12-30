"""Pillar 3 Module 1 (`P3-M1`) unit tests: Pandera contracts, Merkle proofs, replay & Delta 3.x."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import polars as pl

from omnichannel.marketplace.bronze.contracts import (
    CRITEO_BRONZE_SCHEMA,
    MERREC_BRONZE_SCHEMA,
    PRICE_EVENT_BRONZE_SCHEMA,
    merrec_stratum_expr,
    split_criteo_quarantine,
    split_merrec_quarantine,
)
from omnichannel.marketplace.bronze.merkle import (
    BinaryMerkleTree,
    build_bronze_merkle_manifest,
)
from omnichannel.marketplace.bronze.replay_bitemporal import (
    run_bronze_conservation_and_idempotency_toy_proof,
    write_delta_3x_price_events,
)


def test_merrec_contract_and_quarantine_splitter() -> None:
    df = pl.DataFrame(
        {
            "user_id": [100, 29_100_000, 999_999, 56_600_000],
            "month": ["20230501"] * 4,
            "stime": [datetime(2023, 5, 5, 12, 0, 0)] * 4,
            "session_id": ["s1", "s2", "s3", "s4"],
            "event_id": ["item_view", "buy_comp", "item_view", "item_view"],
            "item_id": [10, 20, 30, 40],
            "product_id": ["1_1", "2_2", "3_3", "4_4"],
            "price_cents": [2500, 5000, 1000, -50],  # row 3 has negative price -> quarantine!
            "shipper_id": [1, 2, 1, 1],
        }
    ).with_columns(merrec_stratum_expr())

    in_stratum = df.filter(pl.col("stratum") != "boundary_edge")
    assert in_stratum.height == 3  # user 999_999 trimmed as boundary_edge

    clean, quar = split_merrec_quarantine(in_stratum)
    assert clean.height == 2
    assert quar.height == 1
    assert quar["price_cents"].to_list() == [-50]
    MERREC_BRONZE_SCHEMA.validate(clean)


def test_criteo_contract_and_negative_lag_quarantine() -> None:
    df = pl.DataFrame(
        {
            "timestamp": [1000, 2000],
            "uid": [10, 20],
            "campaign": [500, 501],
            "conversion": [1, 1],
            "conversion_timestamp": [1500, 1900],  # row 2 has negative lag -> quarantine!
            "conversion_id": [111, 222],
            "attribution": [1, 0],
            "click": [1, 1],
            "cost": [0.0001, 0.0002],
            "cpo": [0.15, 0.20],
        }
    )
    clean, quar = split_criteo_quarantine(df)
    assert clean.height == 1
    assert quar.height == 1
    assert quar["uid"].to_list() == [20]
    CRITEO_BRONZE_SCHEMA.validate(clean)


def test_merkle_tree_proofs_and_single_byte_tamper_detection(tmp_path: Path) -> None:
    for i in range(5):
        p = tmp_path / f"part_{i}.parquet"
        pl.DataFrame({"x": [i, i + 1]}).write_parquet(p)

    tree, manifest = build_bronze_merkle_manifest(tmp_path)
    assert manifest["leaf_count"] == 5
    assert manifest["all_leaf_proofs_verified"] is True

    # Verify proof for leaf 2 passes on clean data
    proof_2 = tree.proof_for_index(2)
    assert BinaryMerkleTree.verify_proof(tree.leaves[2].sha256, proof_2, tree.root)

    # Flip 1 byte in part_2.parquet -> Merkle root MUST change and old proof MUST fail
    target = tmp_path / "part_2.parquet"
    raw = bytearray(target.read_bytes())
    raw[-1] ^= 0x01
    target.write_bytes(bytes(raw))

    tampered_tree, _ = build_bronze_merkle_manifest(tmp_path)
    assert tampered_tree.root != tree.root
    assert not BinaryMerkleTree.verify_proof(tampered_tree.leaves[2].sha256, proof_2, tree.root)


def test_toy_proof_int64_cent_conservation_and_idempotent_replay() -> None:
    res = run_bronze_conservation_and_idempotency_toy_proof()
    assert res.n_rows == 20
    # Exact ground truth: $100,000.00 + 19 * $0.13 = $100,002.47 = 10,000,247 cents
    assert res.exact_int64_total_cents == 10_000_247
    # Naive FLOAT32 loses precision when summing small cents onto a large balance
    assert res.float32_drift_cents != 0
    # Idempotent replay yields zero duplicates across re-runs
    assert res.replay_run1_rows == 5
    assert res.replay_run2_rows == 5
    assert res.idempotent_zero_duplicates is True


def test_delta_3x_price_events_write_and_read(tmp_path: Path) -> None:
    """Exercises Delta Lake 3.x (DVs + CDF); skipped locally in Windows sandbox via `-k 'not delta_3x'`."""
    df = pl.DataFrame(
        {
            "product_id": ["100_1", "100_1"],
            "valid_from": [datetime(2023, 5, 1), datetime(2023, 5, 10)],
            "recorded_at": [datetime(2023, 5, 1, 23, 59, 59), datetime(2023, 5, 15, 0, 0, 0)],
            "median_price_cents": [5000, 4500],
            "event_count": [12, 18],
            "is_restatement": [False, True],
            "batch_id": ["initial_empirical", "replay_restatement_v1"],
        }
    )
    PRICE_EVENT_BRONZE_SCHEMA.validate(df)
    res = write_delta_3x_price_events(df, tmp_path / "delta_price_events")
    assert res["delta_version"] == 0
    assert res["rows_verified"] == 2
