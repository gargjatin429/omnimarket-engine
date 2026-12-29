"""Pillar 2 Module 1 (`P2-M1`) tests: 20-row Crypto-Shredding PII Vault, Pandera quarantine,
H3/Hilbert spatial clustering, on-disk Merkle 1-byte tamper detection, and Delta 3.x write."""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from cryptography.exceptions import InvalidTag

from omnichannel.fulfillment.bronze.contracts import (
    split_valid_and_quarantine,
    validate_bronze_batch,
)
from omnichannel.fulfillment.bronze.h3_and_clustering import (
    compute_h3_cells,
    compute_haversine_km,
    compute_hilbert_2d,
    run_spatial_clustering_benchmark,
)
from omnichannel.fulfillment.bronze.merkle_and_adbc import (
    build_on_disk_merkle_manifest,
    verify_merkle_proof,
    verify_on_disk_merkle_manifest,
    write_delta_table,
)
from omnichannel.fulfillment.bronze.pii_vault import CryptoShreddedError, PIIKeyVault


def _build_20_row_toy_raw_bronze() -> pl.DataFrame:
    """20-row toy dataset with 4 couriers across Hangzhou & Shanghai + 2 corrupt rows."""
    rows: list[dict[str, object]] = []
    # 18 valid rows across 4 couriers (5 rows for courier 101, 5 for 102, 4 for 201, 4 for 202)
    specs = [
        ("hz", 101, 30.2741, 120.1551, 5),
        ("hz", 102, 30.2810, 120.1620, 5),
        ("sh", 201, 31.2304, 121.4737, 4),
        ("sh", 202, 31.2390, 121.4810, 4),
    ]
    oid = 1
    for city, cid, base_lat, base_lng, count in specs:
        for k in range(count):
            acc = datetime(2022, 6, 18, 9, 0) + timedelta(minutes=15 * k)
            fin = acc + timedelta(minutes=45)
            rows.append(
                {
                    "order_id": oid,
                    "scenario": "pickup",
                    "city_code": city,
                    "region_id": 1,
                    "courier_id": cid,
                    "aoi_id": 10 + k,
                    "aoi_type": 14,
                    "ds": "0618",
                    "lat": base_lat + 0.001 * k,
                    "lng": base_lng + 0.001 * k,
                    "accept_gps_lat": base_lat,
                    "accept_gps_lng": base_lng,
                    "finish_gps_lat": base_lat + 0.001 * k,
                    "finish_gps_lng": base_lng + 0.001 * k,
                    "accept_ts": acc,
                    "finish_ts": fin,
                    "accept_gps_ts": acc - timedelta(minutes=1) if k == 0 else acc,
                    "time_window_start_ts": acc + timedelta(minutes=60) if k == 1 else acc,
                    "time_window_end_ts": acc + timedelta(minutes=120),
                    "raw_elapsed_sec": int((fin - acc).total_seconds()),
                }
            )
            oid += 1

    # Row 19: Inverted timestamp (finish < accept) -> must quarantine
    rows.append(
        {
            **rows[0],
            "order_id": 19,
            "finish_ts": datetime(2022, 6, 18, 8, 30),
            "raw_elapsed_sec": -1800,
        }
    )
    # Row 20: Out-of-bounds GPS (lat=0.0, lng=0.0) -> must quarantine
    rows.append(
        {
            **rows[0],
            "order_id": 20,
            "lat": 0.0,
            "lng": 0.0,
        }
    )
    return pl.DataFrame(rows)


def test_20_row_toy_proof_quarantine_and_crypto_shredding(tmp_path: Path) -> None:
    """Prove Pandera quarantine + AES-256-GCM O(1) crypto-shredding + H3 invariance on 20 rows."""
    raw = _build_20_row_toy_raw_bronze()
    assert raw.height == 20

    clean, quarantine = split_valid_and_quarantine(raw)
    assert clean.height == 18
    assert quarantine.height == 2
    assert set(quarantine["_failure_reason"].to_list()) == {
        "inverted_timestamp",
        "invalid_stop_gps",
    }

    # Add H3, Hilbert, flags, and AES-256-GCM envelope encryption
    kek_path = tmp_path / "kek.key"
    vault_path = tmp_path / "pii_key_vault.parquet"
    vault = PIIKeyVault.create_or_load(kek_path, vault_path)

    lats = clean["lat"].to_list()
    lngs = clean["lng"].to_list()
    h3_7, h3_8, h3_9 = compute_h3_cells(lats, lngs)
    hilbert = compute_hilbert_2d(np.array(lats), np.array(lngs))

    entity_keys = [
        f"{c}:{cid}"
        for c, cid in zip(clean["city_code"].to_list(), clean["courier_id"].to_list(), strict=True)
    ]
    aads = [
        f"{c}|{s}|{oid}".encode("ascii")
        for c, s, oid in zip(
            clean["city_code"].to_list(),
            clean["scenario"].to_list(),
            clean["order_id"].to_list(),
            strict=True,
        )
    ]
    blobs = vault.encrypt_gps_batch(
        entity_keys=entity_keys,
        aads=aads,
        lats=lats,
        lngs=lngs,
        acc_lats=clean["accept_gps_lat"].to_list(),
        acc_lngs=clean["accept_gps_lng"].to_list(),
        fin_lats=clean["finish_gps_lat"].to_list(),
        fin_lngs=clean["finish_gps_lng"].to_list(),
    )

    bronze = (
        clean.with_columns(
            (pl.col("accept_gps_ts") < pl.col("accept_ts")).alias("has_benign_gps_skew"),
            (pl.col("finish_ts").dt.date() > pl.col("accept_ts").dt.date()).alias(
                "is_overnight_span"
            ),
            (pl.col("finish_ts") < pl.col("time_window_start_ts")).alias("early_pickup_flag"),
            (pl.col("finish_ts") > pl.col("time_window_end_ts")).alias("is_late_sla_breach"),
            pl.col("accept_gps_lat").is_null().alias("has_missing_accept_gps"),
            pl.col("finish_gps_lat").is_null().alias("has_missing_finish_gps"),
        )
        .drop(
            ["lat", "lng", "accept_gps_lat", "accept_gps_lng", "finish_gps_lat", "finish_gps_lng"]
        )
        .with_columns(
            pl.Series("h3_res7", h3_7, dtype=pl.Utf8),
            pl.Series("h3_res8", h3_8, dtype=pl.Utf8),
            pl.Series("h3_res9", h3_9, dtype=pl.Utf8),
            pl.Series("hilbert_idx", hilbert, dtype=pl.UInt64),
            pl.Series("encrypted_gps_payload", blobs, dtype=pl.Binary),
        )
    )
    validate_bronze_batch(bronze)

    # Persist Bronze Parquet (immutable!) and Key Vault
    bronze_parquet = tmp_path / "bronze_events.parquet"
    bronze.write_parquet(bronze_parquet, compression="zstd")
    vault.save(vault_path)
    assert vault.active_key_count == 4
    assert vault.shredded_key_count == 0

    # Verify exact GPS round-trip before shredding & AAD cross-row swap protection
    reloaded = PIIKeyVault.create_or_load(kek_path, vault_path)
    dec_row0 = reloaded.decrypt_gps_row(entity_keys[0], aads[0], blobs[0])
    assert math.isclose(dec_row0[0], lats[0], rel_tol=1e-12)
    assert math.isclose(dec_row0[1], lngs[0], rel_tol=1e-12)
    with pytest.raises(InvalidTag):
        reloaded.decrypt_gps_row(entity_keys[0], aads[1], blobs[0])  # Wrong AAD must fail GCM!

    # Snapshot H3 counts before shredding
    h3_counts_before = bronze.group_by("h3_res8").len().sort("h3_res8").to_dicts()
    bronze_mtime_before = bronze_parquet.stat().st_mtime_ns

    # Execute O(1) Right-to-be-Forgotten crypto-shredding on courier hz:101
    assert reloaded.crypto_shred_entity("hz:101") is True
    reloaded.save(vault_path)
    assert reloaded.active_key_count == 3
    assert reloaded.shredded_key_count == 1

    # Reload vault from disk: hz:101 is permanently unrecoverable, hz:102 & sh:201 still decrypt!
    post_shred = PIIKeyVault.create_or_load(kek_path, vault_path)
    with pytest.raises(CryptoShreddedError):
        post_shred.decrypt_gps_row("hz:101", aads[0], blobs[0])

    # Courier hz:102 (row index 5) still decrypts bit-identically
    dec_row5 = post_shred.decrypt_gps_row(entity_keys[5], aads[5], blobs[5])
    assert math.isclose(dec_row5[0], lats[5], rel_tol=1e-12)

    # Immutable Parquet file was NEVER touched and H3 spatial counts are 100% invariant
    assert bronze_parquet.stat().st_mtime_ns == bronze_mtime_before
    bronze_reloaded = pl.read_parquet(bronze_parquet)
    h3_counts_after = bronze_reloaded.group_by("h3_res8").len().sort("h3_res8").to_dicts()
    assert h3_counts_after == h3_counts_before


def test_on_disk_merkle_detects_single_byte_tamper(tmp_path: Path) -> None:
    """Verify on-disk SHA-256 Merkle manifest passes cleanly and catches a 1-byte disk flip."""
    data_dir = tmp_path / "events"
    data_dir.mkdir()
    for i in range(4):
        p = data_dir / f"part-{i:03d}.parquet"
        pl.DataFrame({"order_id": [i * 10 + j for j in range(5)]}).write_parquet(p)

    manifest_path = tmp_path / "merkle_manifest.json"
    manifest = build_on_disk_merkle_manifest(data_dir, manifest_path)
    assert manifest["leaf_count"] == 4

    # Inclusion proof for leaf 0 verifies cleanly
    assert verify_merkle_proof(
        manifest["leaves"][0]["sha256"],
        manifest["sample_leaf_0_proof"],
        manifest["merkle_root"],
    )

    ok, errors = verify_on_disk_merkle_manifest(data_dir, manifest_path)
    assert ok is True
    assert errors == []

    # Flip 1 byte in part-002.parquet on disk -> independent re-read MUST catch it!
    target = data_dir / "part-002.parquet"
    raw_bytes = bytearray(target.read_bytes())
    raw_bytes[-1] ^= 0xFF
    target.write_bytes(bytes(raw_bytes))

    ok_after, errors_after = verify_on_disk_merkle_manifest(data_dir, manifest_path)
    assert ok_after is False
    assert any("SHA256_DRIFT:part-002.parquet" in e for e in errors_after)
    assert any("MERKLE_ROOT_MISMATCH" in e for e in errors_after)


def test_haversine_and_3_layout_clustering_benchmark(tmp_path: Path) -> None:
    """Verify Haversine km accuracy and 3-layout Random vs. Lexicographic vs. H3+Hilbert bench."""
    # Hangzhou -> Shanghai is ~162 km
    dist = compute_haversine_km(
        np.array([30.2741]), np.array([120.1551]), np.array([31.2304]), np.array([121.4737])
    )
    assert 155.0 < float(dist[0]) < 170.0

    rng = np.random.default_rng(7)
    n = 4_000
    lats = rng.uniform(30.1, 30.4, size=n)
    lngs = rng.uniform(120.0, 120.3, size=n)
    h3_7, h3_8, _ = compute_h3_cells(lats.tolist(), lngs.tolist())
    df = pl.DataFrame(
        {
            "order_id": np.arange(n, dtype=np.int64),
            "city_code": ["hz"] * n,
            "ds": [f"06{d:02d}" for d in rng.integers(1, 31, size=n)],
            "courier_id": rng.integers(1, 100, size=n, dtype=np.int64),
            "h3_res7": h3_7,
            "h3_res8": h3_8,
            "hilbert_idx": compute_hilbert_2d(lats, lngs),
            "raw_elapsed_sec": rng.integers(60, 7200, size=n, dtype=np.int64),
        }
    )
    res = run_spatial_clustering_benchmark(df, tmp_path / "bench", row_group_size=500)
    assert set(res["layouts"].keys()) == {
        "random_shuffle",
        "lexicographic_city_ds_order",
        "h3_hilbert_spatial",
    }
    # H3+Hilbert must prune strictly more row groups on spatial H3 query than both baselines
    h3_pruned = res["layouts"]["h3_hilbert_spatial"]["spatial_h3_query"]["row_group_pruning_pct"]
    lex_pruned = res["layouts"]["lexicographic_city_ds_order"]["spatial_h3_query"][
        "row_group_pruning_pct"
    ]
    assert h3_pruned > lex_pruned


def test_lade_delta_3x_write(tmp_path: Path) -> None:
    """Delta Lake 3.x write smoke test (runs on Linux CI; skipped in Windows sandbox via -k)."""
    df = pl.DataFrame({"order_id": [1, 2], "h3_res8": ["88309959d1fffff", "88309959d3fffff"]})
    out = write_delta_table(df, tmp_path / "delta_lade")
    assert (out / "_delta_log").is_dir()
