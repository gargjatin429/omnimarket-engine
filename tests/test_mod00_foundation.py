"""Module 0 unit tests (100% offline, deterministic, CI-safe).

Includes:
- OS-agnostic `pathlib.Path` + `.env` settings verification
- SHA-256 determinism, avalanche sensitivity, and tampering detection
- Exact 20-row hand-verifiable toy proof of naive vs. quarantined discount bias
- Epistemic hygiene schema checks (zero price/COGS/margin/freshness columns)
- Dense MinT covariance RAM sizing proof
- Core Python 3.12 stack import verification (Polars, DuckDB, Delta Lake, Pandera, SQLMesh)
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from omnichannel.config import Settings
from omnichannel.data.audit_raw_freshretail import (
    EXPECTED_RAW_COLUMNS,
    FORBIDDEN_UNOBSERVED_COLUMNS,
    classify_discount_anomalies,
    dense_covariance_mb,
)
from omnichannel.data.download_freshretail import (
    FileChecksumRecord,
    IntegrityError,
    compute_file_sha256,
    load_pinned_manifest,
    verify_local_file,
    write_manifest,
)


def test_settings_os_agnostic_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OME_DATA_DIR", "custom_data")
    monkeypatch.setenv("OME_DUCKDB_MEMORY_LIMIT", "3GB")
    monkeypatch.setenv("OME_DUCKDB_THREADS", "4")

    settings = Settings.from_env(repo_root=tmp_path, load_dotenv_file=False)
    assert settings.repo_root == tmp_path.resolve()
    assert settings.data_dir == (tmp_path / "custom_data").resolve()
    assert (
        settings.raw_freshretail_dir
        == (tmp_path / "custom_data" / "raw" / "freshretailnet_50k").resolve()
    )
    assert settings.duckdb_memory_limit == "3GB"
    assert settings.duckdb_threads == 4


def test_sha256_determinism_and_avalanche(tmp_path: Path) -> None:
    file_a = tmp_path / "row_a.bin"
    file_b = tmp_path / "row_b.bin"
    file_a.write_bytes(b"freshretail-row-1")
    file_b.write_bytes(b"freshretail-row-2")

    sha_a1, size_a = compute_file_sha256(file_a)
    sha_a2, _ = compute_file_sha256(file_a)
    sha_b, size_b = compute_file_sha256(file_b)

    assert size_a == len(b"freshretail-row-1")
    assert size_b == len(b"freshretail-row-2")
    assert sha_a1 == sha_a2
    assert len(sha_a1) == 64
    assert sha_a1 != sha_b
    # Avalanche check: flipping 1 character changes the vast majority of hex positions
    matching_hex_chars = sum(c1 == c2 for c1, c2 in zip(sha_a1, sha_b, strict=True))
    assert matching_hex_chars < 16


def test_manifest_verification_detects_tampering(tmp_path: Path) -> None:
    sample = tmp_path / "train.parquet"
    sample.write_bytes(b"deterministic-parquet-payload")
    sha, size = compute_file_sha256(sample)

    manifest_path = tmp_path / "manifest.sha256.json"
    write_manifest(
        manifest_path,
        [
            FileChecksumRecord(
                filename="train.parquet",
                remote_path="data/train.parquet",
                url="https://example.invalid/train.parquet",
                size_bytes=size,
                sha256=sha,
            )
        ],
    )
    loaded = load_pinned_manifest(manifest_path)
    assert loaded["train.parquet"].sha256 == sha

    # Passes when untampered
    verified_sha, verified_size = verify_local_file(
        sample,
        expected_sha256=loaded["train.parquet"].sha256,
        expected_size=loaded["train.parquet"].size_bytes,
    )
    assert verified_sha == sha
    assert verified_size == size

    # Fails immediately if even 1 byte changes (same length)
    sample.write_bytes(b"deterministic-parquet-payloae")
    with pytest.raises(IntegrityError, match="SHA-256 mismatch"):
        verify_local_file(
            sample,
            expected_sha256=loaded["train.parquet"].sha256,
            expected_size=loaded["train.parquet"].size_bytes,
        )


def test_toy_20_row_quarantine_bias_proof() -> None:
    """Hand-verifiable 20-row toy proof documented in LEARNING_GUIDE.md (Concept 0.4).

    16 valid rows:
      - 8 rows @ discount = 1.00 (sum = 8.00)
      - 4 rows @ discount = 0.80 (sum = 3.20)
      - 4 rows @ discount = 0.60 (sum = 2.40)
      Clean sum = 13.60 -> clean mean = 13.60 / 16 = 0.8500

    4 corrupted rows:
      - 3 rows @ discount = 0.00
      - 1 row  @ discount = 1.088 (mirrors real FreshRetailNet-50K max anomaly)
      Raw sum = 14.688 -> naive raw mean = 14.688 / 20 = 0.7344

    Quantified naive bias = 0.7344 - 0.8500 = -0.1156 (-13.6% relative distortion).
    """
    toy_discounts = [1.00] * 8 + [0.80] * 4 + [0.60] * 4 + [0.00] * 3 + [1.088]
    assert len(toy_discounts) == 20

    toy_df = pl.DataFrame(
        {
            "store_id": list(range(1, 21)),
            "product_id": [101] * 20,
            "discount": toy_discounts,
        }
    )

    result = classify_discount_anomalies(toy_df)

    assert result.total_rows == 20
    assert result.clean_rows == 16
    assert result.quarantined_rows == 4
    assert result.zero_discount_rows == 3
    assert result.gt_one_discount_rows == 1
    assert result.negative_discount_rows == 0
    assert result.null_discount_rows == 0
    assert result.max_raw_discount == pytest.approx(1.088, abs=1e-9)
    assert result.clean_mean_discount == pytest.approx(0.8500, abs=1e-9)
    assert result.naive_mean_discount == pytest.approx(0.7344, abs=1e-9)
    assert result.naive_bias == pytest.approx(-0.1156, abs=1e-9)
    assert result.relative_bias_pct == pytest.approx(-13.6, abs=1e-6)


def test_epistemic_schema_blind_spots() -> None:
    """Verify FreshRetailNet-50K schema has exact 19 columns and zero price/margin/freshness fields."""
    assert len(EXPECTED_RAW_COLUMNS) == 19
    lower_cols = {c.lower() for c in EXPECTED_RAW_COLUMNS}
    for forbidden in FORBIDDEN_UNOBSERVED_COLUMNS:
        assert forbidden not in lower_cols


def test_dense_mint_memory_math() -> None:
    """Confirm Two-Tier Reconciliation memory math (why 50K dense MinT OOMs on 16 GB RAM)."""
    assert dense_covariance_mb(397) == pytest.approx(1.260872, rel=1e-4)
    assert dense_covariance_mb(3_041) == pytest.approx(73.981448, rel=1e-4)
    assert dense_covariance_mb(13_040) == pytest.approx(1_360.3328, rel=1e-4)
    assert dense_covariance_mb(50_000) == pytest.approx(20_000.0, rel=1e-6)


def test_core_python312_stack_imports() -> None:
    """Verify the locked-in lakehouse & SQLMesh core stack imports cleanly."""
    import deltalake
    import duckdb
    import pandera.polars as pa
    import pyarrow
    import sqlglot
    import sqlmesh

    assert duckdb.__version__
    assert pyarrow.__version__
    assert deltalake.__version__
    assert pa.__name__ == "pandera.polars"
    assert sqlglot.__version__
    assert sqlmesh.__version__
