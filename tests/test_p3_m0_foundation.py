"""Pillar 3 Module 0 (`P3-M0`) unit tests: config, binary-search resolver, manifests & toy proofs."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import pytest

from omnichannel.marketplace.config import (
    MERREC_MONTHS,
    MERREC_STRATA,
    MarketplaceSettings,
    UserStratum,
    stratum_case_sql,
    stratum_filter_sql,
)
from omnichannel.marketplace.data.download_marketplace import (
    ShardFooterMeta,
    compute_sha256,
    resolve_covering_shards_for_month,
    verify_manifest,
)
from omnichannel.marketplace.data.toy_proofs import (
    run_bitemporal_price_toy_proof,
    run_boundary_trim_toy_proof,
)


def test_pillar3_settings_strict_isolation(tmp_path: Path) -> None:
    cfg = MarketplaceSettings.from_env(repo_root=tmp_path, load_dotenv_file=False)
    assert cfg.raw_merrec_dir.name == "merrec_6mo_stratified"
    assert cfg.raw_criteo_dir.name == "criteo_attribution"
    assert cfg.warehouse_db_path.name == "marketplace.duckdb"
    assert "freshretail" not in str(cfg.warehouse_db_path)
    assert "lade" not in str(cfg.warehouse_db_path)
    assert len(MERREC_MONTHS) == 6
    assert len(MERREC_STRATA) == 3
    # Verify strata are strictly disjoint and ordered
    for left, right in itertools.pairwise(MERREC_STRATA):
        assert left.user_id_max < right.user_id_min


def test_stratum_sql_helpers() -> None:
    flt = stratum_filter_sql("user_id")
    case = stratum_case_sql("user_id")
    assert "0 AND 550000" in flt
    assert "29000000 AND 29550000" in flt
    assert "56500000 AND 57050000" in flt
    assert "'early'" in case
    assert "'mid'" in case
    assert "'late'" in case
    assert "'boundary_edge'" in case


def test_binary_search_resolver_includes_split_boundary_shards() -> None:
    # Simulate 6 sorted shards where user_id=200 sits on the exact boundary of shard 1 & 2
    # and user_id=350 sits on the exact boundary of shard 3 & 4.
    mock_shards = [
        ShardFooterMeta("20230501", 0, "20230501/0.parquet", 100, 10, 0, 100),
        ShardFooterMeta("20230501", 1, "20230501/1.parquet", 100, 10, 101, 200),
        ShardFooterMeta("20230501", 2, "20230501/2.parquet", 100, 10, 200, 280),
        ShardFooterMeta("20230501", 3, "20230501/3.parquet", 100, 10, 281, 350),
        ShardFooterMeta("20230501", 4, "20230501/4.parquet", 100, 10, 350, 450),
        ShardFooterMeta("20230501", 5, "20230501/5.parquet", 100, 10, 451, 600),
    ]
    strata = (UserStratum("mid_toy", 200, 350),)
    hits = resolve_covering_shards_for_month(
        month="20230501",
        shard_count=len(mock_shards),
        strata=strata,
        fetch_meta=lambda i: mock_shards[i],
        global_max_user_id=600,
        max_workers=1,
    )
    # Must include shards 1, 2, 3, AND 4 so neither endpoint user (200 nor 350) is truncated!
    assert [m.shard_idx for _, m in hits] == [1, 2, 3, 4]


def test_resolver_handles_out_of_order_swapped_shards() -> None:
    # Mirrors real 20231001 BigQuery export where shard 1 and shard 2 are locally swapped
    mock_shards = [
        ShardFooterMeta("20231001", 0, "20231001/0.parquet", 100, 10, 0, 100),
        ShardFooterMeta("20231001", 1, "20231001/1.parquet", 100, 10, 200, 300),
        ShardFooterMeta("20231001", 2, "20231001/2.parquet", 100, 10, 100, 200),
        ShardFooterMeta("20231001", 3, "20231001/3.parquet", 100, 10, 300, 450),
        ShardFooterMeta("20231001", 4, "20231001/4.parquet", 100, 10, 450, 600),
    ]
    strata = (UserStratum("early_toy", 0, 320),)
    hits = resolve_covering_shards_for_month(
        month="20231001",
        shard_count=len(mock_shards),
        strata=strata,
        fetch_meta=lambda i: mock_shards[i],
        global_max_user_id=600,
        max_workers=1,
    )
    assert [m.shard_idx for _, m in hits] == [0, 1, 2, 3]


def test_verify_manifest_pass_and_tamper_detection(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    sample = raw_dir / "20230501" / "000.parquet"
    sample.parent.mkdir(parents=True, exist_ok=True)
    sample.write_bytes(b"deterministic-parquet-payload")

    manifest_path = tmp_path / "manifest.sha256.json"
    manifest_path.write_text(
        json.dumps(
            {
                "files": [
                    {
                        "local_relpath": "20230501/000.parquet",
                        "size_bytes": sample.stat().st_size,
                        "sha256": compute_sha256(sample),
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    res = verify_manifest(manifest_path, raw_dir)
    assert res["verified_files"] == 1

    # Tamper 1 byte -> must raise ValueError
    sample.write_bytes(b"deterministic-parquet-payloaX")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_manifest(manifest_path, raw_dir)


def test_toy_proof_boundary_trim_longitudinal_integrity() -> None:
    res = run_boundary_trim_toy_proof()
    assert res.total_toy_rows == 20
    # Naive shard_idx=1 slicing loses ALL cross-month repeat users and breaks boundary user 105
    assert res.naive_repeat_users == 0
    assert res.naive_broken_boundary_users == 1
    # Fixed-stratum covering + boundary trim recovers all 4 repeat users with 0 broken users
    assert res.stratified_repeat_users == 4
    assert res.stratified_broken_boundary_users == 0
    assert res.trimmed_edge_rows == 2
    assert res.trimmed_boundary_users == [105]


def test_toy_proof_bitemporal_asof_vs_naive_latest_price() -> None:
    res = run_bitemporal_price_toy_proof()
    assert res.purchase_events == 12
    # Exact hand-calculated ground truth:
    # Item 10: 100+100+80+80+60 = $420 (42,000c)
    # Item 20: 50+50+40+40 = $180 (18,000c)
    # Item 30: 25+25+35 = $85 (8,500c) -> Total = $685.00 (68,500 cents)
    assert res.ground_truth_gmv_cents == 68_500
    # Naive latest price: 5*60 + 4*40 + 3*35 = 300+160+105 = $565.00 (56,500 cents) -> -$120 bias!
    assert res.naive_latest_gmv_cents == 56_500
    assert res.naive_bias_cents == -12_000
    # Bitemporal ASOF JOIN (respecting both valid_from <= event_ts & recorded_at <= cutoff) = 0 drift!
    assert res.bitemporal_asof_gmv_cents == 68_500
    assert res.bitemporal_error_cents == 0
