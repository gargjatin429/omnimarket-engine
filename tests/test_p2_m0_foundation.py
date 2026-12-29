"""Pillar 2 Module 0 (`P2-M0`) tests: LaDe manifest/config, SHA-256 integrity, and 20-row toy proof."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

import pytest

from omnichannel.config import Settings
from omnichannel.fulfillment.download_lade import (
    DATASET_FILES,
    FileChecksumRecord,
    IntegrityError,
    compute_file_sha256,
    load_pinned_manifest,
    verify_local_file,
    write_manifest,
)
from omnichannel.fulfillment.toy_proofs import (
    build_toy_lade_dataset,
    compute_business_hour_minutes,
    evaluate_toy_clock_skew_and_dwell,
)


def test_config_exposes_lade_raw_dir(tmp_path: Path) -> None:
    settings = Settings.from_env(repo_root=tmp_path, load_dotenv_file=False)
    assert settings.raw_lade_dir == (tmp_path / "data" / "raw" / "lade").resolve()


def test_lade_dataset_scope_has_13_non_redundant_files() -> None:
    assert len(DATASET_FILES) == 13
    names = [f[0] for f in DATASET_FILES]
    assert not any("five_cities" in n for n in names)
    assert sum(1 for _, _, g in DATASET_FILES if g == "delivery") == 5
    assert sum(1 for _, _, g in DATASET_FILES if g == "pickup") == 5
    assert sum(1 for _, _, g in DATASET_FILES if g == "road_network") == 1
    assert sum(1 for _, _, g in DATASET_FILES if g == "trajectory") == 2


def test_manifest_roundtrip_and_integrity_guard(tmp_path: Path) -> None:
    sample = tmp_path / "delivery_jl.csv"
    sample.write_text("order_id,city\n1,Jilin\n", encoding="utf-8")
    sha, size = compute_file_sha256(sample)

    manifest_path = tmp_path / "lade_10m.sha256.json"
    rec = FileChecksumRecord(
        filename="delivery/delivery_jl.csv",
        remote_path="delivery/delivery_jl.csv",
        group="delivery",
        url="https://example.invalid/delivery_jl.csv",
        size_bytes=size,
        sha256=sha,
    )
    write_manifest(manifest_path, [rec])
    loaded = load_pinned_manifest(manifest_path)
    assert loaded["delivery/delivery_jl.csv"] == rec

    # Passing verification
    v_sha, v_size = verify_local_file(sample, expected_sha256=sha, expected_size=size)
    assert (v_sha, v_size) == (sha, size)

    # Corrupt SHA-256 must fail loudly
    with pytest.raises(IntegrityError, match="SHA-256 mismatch"):
        verify_local_file(sample, expected_sha256="0" * 64, expected_size=size)


def test_business_hour_dwell_exact_math() -> None:
    # Overnight Mon 19:30 -> Tue 08:30: 30 min Mon + 30 min Tue = 60 min (naive = 780 min)
    assert compute_business_hour_minutes(
        datetime(2022, 9, 5, 19, 30), datetime(2022, 9, 6, 8, 30)
    ) == pytest.approx(60.0)

    # Weekend-spanning Fri 19:00 -> Mon 09:00: 60 min Fri + 60 min Mon = 120 min (naive = 3,720 min)
    assert compute_business_hour_minutes(
        datetime(2022, 9, 9, 19, 0), datetime(2022, 9, 12, 9, 0)
    ) == pytest.approx(120.0)

    # Holiday exclusion: Mon 2022-09-12 is Mid-Autumn Festival holiday -> only Fri 60 min counts
    assert compute_business_hour_minutes(
        datetime(2022, 9, 9, 19, 0),
        datetime(2022, 9, 12, 9, 0),
        holidays=frozenset({date(2022, 9, 12)}),
    ) == pytest.approx(60.0)

    # Inverted timestamp returns 0.0 (should be quarantined upstream)
    assert compute_business_hour_minutes(
        datetime(2022, 9, 6, 11, 0), datetime(2022, 9, 6, 10, 30)
    ) == pytest.approx(0.0)


def test_20_row_toy_proof_clock_skew_and_dwell_bias() -> None:
    df = build_toy_lade_dataset()
    assert df.height == 20

    res = evaluate_toy_clock_skew_and_dwell(df)
    assert res.total_rows == 20
    assert res.quarantined_inverted_rows == 1
    assert res.gps_skew_flagged_rows == 1
    assert res.early_pickup_rows == 2

    # Hand-verified exact numbers:
    # Raw elapsed across all 20 rows:
    #   10*60 + 4*780 + 2*3720 + (-30) + 60 + 2*30 = 600 + 3120 + 7440 - 30 + 60 + 60 = 11,250 / 20 = 562.5 min
    assert res.naive_mean_elapsed_min == pytest.approx(562.5)

    # Clean 19 valid rows raw elapsed: (11,250 + 30) / 19 = 11,280 / 19 = 593.6842...
    assert res.clean_raw_elapsed_min == pytest.approx(11280.0 / 19.0)

    # Clean 19 valid rows business-hour dwell:
    #   10*60 + 4*60 + 2*120 + 60 + 2*30 = 600 + 240 + 240 + 60 + 60 = 1,200 / 19 = 63.1579...
    assert res.clean_business_hour_dwell_min == pytest.approx(1200.0 / 19.0)

    # Overnight carry-over inflation is exactly 780 / 60 = 13.0x
    assert res.overnight_inflation_ratio == pytest.approx(13.0)

    # Naive out-of-window flags 4/19 (21.05%) because it falsely penalizes 2 early pickups;
    # True late SLA breach rate is strictly 2/19 (10.53%) — naive doubles the breach rate!
    assert res.naive_out_of_window_breach_rate == pytest.approx(4.0 / 19.0)
    assert res.true_late_sla_breach_rate == pytest.approx(2.0 / 19.0)


def test_p2_dependencies_importable() -> None:
    import cryptography
    import h3
    import pyvinecopulib

    assert h3.latlng_to_cell(31.2304, 121.4737, 8)
    assert cryptography.__version__
    assert pyvinecopulib.__version__
