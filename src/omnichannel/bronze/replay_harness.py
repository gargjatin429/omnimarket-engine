"""90-Day Incremental Replay Harness + Delta Lake 3.x Bronze + Quarantine + Chaos Recovery.

Exercises real production lakehouse mechanics on all 4,850,000 rows of FreshRetailNet-50K:
- Day-by-day logical replay across 90 training days + 7 eval days (configurable commit wave size)
- Pandera contract validation + deterministic routing of invalid rows into `bronze_quarantine_delta`
- Delta Lake 3.x (`min_reader_version=3`, `min_writer_version=7`) with `delta.enableDeletionVectors`,
  `delta.enableChangeDataFeed`, ZSTD compression, and Parquet Bloom filters on `store_id`/`product_id`
- Three injected adversarial operational events:
    1. Late Restatement (`MERGE` update): preliminary figure overwritten with true restated value
       (CDF records exact `update_preimage` -> `update_postimage`; final Bronze holds 100% real data)
    2. Delayed Backfill (`MERGE` insert + idempotent duplicate replay test): held-back real slice
       lands late with zero duplicate rows even when replayed twice
    3. Compliance Purge (`DELETE`): synthetic retraction batch (`store_id = -999`) purged cleanly
       (CDF records `delete` events; zero synthetic rows remain in final Bronze)
- Chaos Crash-Recovery test: writes uncommitted orphan parquet + partial staging file inside the
  table folder and proves Delta ACID log ignores them completely, while time-travel recovers prior
  committed versions deterministically.
"""

from __future__ import annotations

import shutil
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import deltalake
import polars as pl
import pyarrow as pa

from omnichannel.bronze.contracts import (
    exact_units_to_micro,
    split_valid_and_quarantine,
    validate_bronze_daily,
)
from omnichannel.bronze.merkle import (
    MerkleLeaf,
    MerkleManifest,
    build_merkle_manifest,
    verify_merkle_proof,
)

DELTA_TABLE_CONFIG: dict[str, str] = {
    "delta.enableDeletionVectors": "true",
    "delta.enableChangeDataFeed": "true",
}


def bronze_writer_properties() -> deltalake.WriterProperties:
    """Delta Lake Parquet writer config: ZSTD level 3 + Bloom filters on high-selectivity keys."""
    return deltalake.WriterProperties(
        compression="ZSTD",
        compression_level=3,
        max_row_group_size=250_000,
        column_properties={
            "store_id": deltalake.ColumnProperties(
                bloom_filter_properties=deltalake.BloomFilterProperties(
                    set_bloom_filter_enabled=True,
                    fpp=0.01,
                    ndv=1_000,
                )
            ),
            "product_id": deltalake.ColumnProperties(
                bloom_filter_properties=deltalake.BloomFilterProperties(
                    set_bloom_filter_enabled=True,
                    fpp=0.01,
                    ndv=1_000,
                )
            ),
        },
    )


def _read_delta_polars(
    table: deltalake.DeltaTable, columns: list[str] | None = None
) -> pl.DataFrame:
    """Read a Delta 3.x (deletionVectors-enabled) table via DataFusion engine into Polars."""
    return pl.from_arrow(table.to_pyarrow_table(columns=columns, engine="datafusion"))


def _read_cdf_polars(table: deltalake.DeltaTable, starting_version: int = 0) -> pl.DataFrame:
    """Convert Delta Change Data Feed `arro3` RecordBatchReader cleanly into a Polars DataFrame."""
    arrow_tbl = pa.table(table.load_cdf(starting_version=starting_version))
    return pl.from_arrow(arrow_tbl)


def _add_bronze_metadata(
    df: pl.DataFrame,
    *,
    batch_id: str,
    source_split: str,
    record_op: str,
    replay_day_map: dict[str, int],
) -> pl.DataFrame:
    ingest_ts = datetime.now(UTC).isoformat()
    return df.with_columns(
        pl.col("dt").cast(pl.String).str.slice(0, 7).alias("dt_month"),
        pl.col("dt")
        .cast(pl.String)
        .replace_strict(replay_day_map, default=0)
        .cast(pl.Int32)
        .alias("_replay_day"),
        pl.lit(batch_id).alias("_batch_id"),
        pl.lit(source_split).alias("_source_split"),
        pl.lit(record_op).alias("_record_op"),
        pl.lit(ingest_ts).alias("_ingest_ts_utc"),
    )


@dataclass(frozen=True, slots=True)
class ReplaySummary:
    """Audited metrics from the incremental replay harness, CDF, time-travel & chaos test."""

    bronze_table_path: str
    quarantine_table_path: str
    delta_protocol: dict[str, Any]
    final_delta_version: int
    total_raw_rows_processed: int
    valid_bronze_rows: int
    quarantined_rows: int
    quarantine_reason_breakdown: dict[str, int]
    conservation_exact_row_match: bool
    conservation_exact_units_micro_match: bool
    replay_waves_committed: int
    restatement_rows_updated: int
    backfill_rows_inserted: int
    backfill_idempotent_duplicate_check_passed: bool
    purge_rows_deleted: int
    cdf_change_type_counts: dict[str, int]
    time_travel_verified: bool
    chaos_crash_recovery_passed: bool
    merkle_root: str
    merkle_partitions_verified: int
    merkle_tamper_detection_passed: bool
    elapsed_seconds: float


def run_incremental_replay_pipeline(
    train_df_or_path: pl.DataFrame | Path,
    eval_df_or_path: pl.DataFrame | Path | None,
    bronze_root: Path,
    *,
    wave_days: int = 10,
    restatement_sample_size: int = 200,
    purge_synthetic_rows: int = 50,
) -> tuple[ReplaySummary, MerkleManifest]:
    """Execute the full incremental replay harness into Delta Lake 3.x Bronze + Quarantine.

    Works identically on a 20-row toy DataFrame (unit tests) and the full 4,850,000-row
    `FreshRetailNet-50K` dataset (full-scale local CPU pipeline).
    """
    t0 = time.perf_counter()
    bronze_path = bronze_root / "freshretail_daily_delta"
    quarantine_path = bronze_root / "bronze_quarantine_delta"
    for target in (bronze_path, quarantine_path):
        if target.exists():
            shutil.rmtree(target)
    bronze_root.mkdir(parents=True, exist_ok=True)

    train_lf = (
        train_df_or_path.lazy()
        if isinstance(train_df_or_path, pl.DataFrame)
        else pl.scan_parquet(train_df_or_path)
    )
    eval_lf = (
        None
        if eval_df_or_path is None
        else (
            eval_df_or_path.lazy()
            if isinstance(eval_df_or_path, pl.DataFrame)
            else pl.scan_parquet(eval_df_or_path)
        )
    )

    train_dates = sorted(
        train_lf.select(pl.col("dt").cast(pl.String).unique()).collect().to_series().to_list()
    )
    eval_dates = (
        sorted(
            eval_lf.select(pl.col("dt").cast(pl.String).unique()).collect().to_series().to_list()
        )
        if eval_lf is not None
        else []
    )
    all_dates = train_dates + eval_dates
    replay_day_map = {dt_str: idx + 1 for idx, dt_str in enumerate(all_dates)}

    # Pick deterministic operational event dates cleanly from the available date timeline
    restate_dt = train_dates[min(len(train_dates) - 1, max(0, len(train_dates) // 9))]
    backfill_dt = train_dates[min(len(train_dates) - 1, max(0, len(train_dates) // 4))]
    if backfill_dt == restate_dt and len(train_dates) > 1:
        backfill_dt = train_dates[-1]

    writer_props = bronze_writer_properties()
    quarantine_written = False
    bronze_written = False
    waves_committed = 0

    total_raw_rows = 0
    total_valid_rows = 0
    total_quarantine_rows = 0
    raw_valid_units_micro = 0

    held_back_restatement_true: pl.DataFrame | None = None
    held_back_backfill_df: pl.DataFrame | None = None
    preliminary_version: int | None = None
    restatement_rows_updated = 0
    backfill_rows_inserted = 0
    purge_rows_deleted = 0

    def _write_quarantine(q_df: pl.DataFrame) -> None:
        nonlocal quarantine_written
        if q_df.is_empty():
            return
        mode = "append" if quarantine_written else "overwrite"
        deltalake.write_deltalake(
            quarantine_path,
            q_df,
            mode=mode,
            partition_by=["_quarantine_reason"],
            configuration=DELTA_TABLE_CONFIG if not quarantine_written else None,
            writer_properties=writer_props,
        )
        quarantine_written = True

    def _append_bronze(v_df: pl.DataFrame) -> None:
        nonlocal bronze_written
        if v_df.is_empty():
            return
        mode = "append" if bronze_written else "overwrite"
        deltalake.write_deltalake(
            bronze_path,
            v_df,
            mode=mode,
            partition_by=["dt_month"],
            configuration=DELTA_TABLE_CONFIG if not bronze_written else None,
            writer_properties=writer_props,
        )
        bronze_written = True

    # 1. Incremental replay across all training dates in bounded day waves
    for wave_idx, start in enumerate(range(0, len(train_dates), max(1, wave_days)), start=1):
        wave_dts = train_dates[start : start + max(1, wave_days)]
        batch_id = f"train_wave_{wave_idx:03d}"

        raw_wave = (
            train_lf.filter(pl.col("dt").cast(pl.String).is_in(wave_dts))
            .with_columns(pl.col("dt").cast(pl.String))
            .collect(engine="streaming")
        )
        total_raw_rows += raw_wave.height
        valid_wave, quarantine_wave = split_valid_and_quarantine(raw_wave)
        valid_wave = validate_bronze_daily(valid_wave)

        total_valid_rows += valid_wave.height
        total_quarantine_rows += quarantine_wave.height
        raw_valid_units_micro += exact_units_to_micro(valid_wave["sale_amount"])

        if not quarantine_wave.is_empty():
            _write_quarantine(
                _add_bronze_metadata(
                    quarantine_wave,
                    batch_id=batch_id,
                    source_split="train",
                    record_op="quarantine",
                    replay_day_map=replay_day_map,
                )
            )

        # Hold back a deterministic slice on `backfill_dt` to simulate delayed backfill
        if backfill_dt in wave_dts and held_back_backfill_df is None:
            backfill_candidates = valid_wave.filter(pl.col("dt") == backfill_dt)
            if backfill_candidates.height > 0:
                target_city = int(backfill_candidates["city_id"].min())
                held_mask = (pl.col("dt") == backfill_dt) & (pl.col("city_id") == target_city)
                held_back_backfill_df = valid_wave.filter(held_mask)
                valid_wave = valid_wave.filter(~held_mask)

        # Inject a preliminary upstream value on `restate_dt` (restored to true value later via MERGE)
        ingest_wave = _add_bronze_metadata(
            valid_wave,
            batch_id=batch_id,
            source_split="train",
            record_op="initial_load",
            replay_day_map=replay_day_map,
        )
        if restate_dt in wave_dts and held_back_restatement_true is None:
            restate_candidates = ingest_wave.filter(pl.col("dt") == restate_dt).head(
                restatement_sample_size
            )
            if restate_candidates.height > 0:
                held_back_restatement_true = restate_candidates.with_columns(
                    pl.lit("late_restatement_001").alias("_batch_id"),
                    pl.lit("restatement").alias("_record_op"),
                )
                key_df = restate_candidates.select("store_id", "product_id", "dt").with_columns(
                    pl.lit(True).alias("_is_prelim")
                )
                ingest_wave = (
                    ingest_wave.join(key_df, on=["store_id", "product_id", "dt"], how="left")
                    .with_columns(
                        pl.when(pl.col("_is_prelim").fill_null(False))
                        .then(pl.col("sale_amount") + 0.5)
                        .otherwise(pl.col("sale_amount"))
                        .alias("sale_amount"),
                        pl.when(pl.col("_is_prelim").fill_null(False))
                        .then(pl.lit("preliminary"))
                        .otherwise(pl.col("_record_op"))
                        .alias("_record_op"),
                    )
                    .drop("_is_prelim")
                )

        _append_bronze(ingest_wave)
        waves_committed += 1

        if restate_dt in wave_dts and preliminary_version is None and bronze_written:
            preliminary_version = deltalake.DeltaTable(bronze_path).version()

    # 2. Adversarial Event #1: Late Restatement via Delta MERGE (restores exact ground truth)
    dt_bronze = deltalake.DeltaTable(bronze_path)
    if held_back_restatement_true is not None and not held_back_restatement_true.is_empty():
        merge_predicate = (
            "t.dt_month = s.dt_month AND t.store_id = s.store_id "
            "AND t.product_id = s.product_id AND t.dt = s.dt"
        )
        restate_metrics = (
            dt_bronze.merge(
                source=held_back_restatement_true,
                predicate=merge_predicate,
                source_alias="s",
                target_alias="t",
            )
            .when_matched_update_all()
            .when_not_matched_insert_all()
            .execute()
        )
        restatement_rows_updated = int(restate_metrics["num_target_rows_updated"])

    # 3. Adversarial Event #2: Delayed Backfill via Delta MERGE + Idempotent Duplicate Replay Test
    backfill_idempotent_ok = True
    if held_back_backfill_df is not None and not held_back_backfill_df.is_empty():
        backfill_enriched = _add_bronze_metadata(
            held_back_backfill_df,
            batch_id="delayed_backfill_001",
            source_split="train",
            record_op="backfill",
            replay_day_map=replay_day_map,
        )
        merge_predicate = (
            "t.dt_month = s.dt_month AND t.store_id = s.store_id "
            "AND t.product_id = s.product_id AND t.dt = s.dt"
        )
        bf_metrics_1 = (
            dt_bronze.merge(
                source=backfill_enriched,
                predicate=merge_predicate,
                source_alias="s",
                target_alias="t",
            )
            .when_matched_update_all()
            .when_not_matched_insert_all()
            .execute()
        )
        backfill_rows_inserted = int(bf_metrics_1["num_target_rows_inserted"])

        # Replay the exact same backfill batch a SECOND time -> must insert 0 duplicates!
        bf_metrics_2 = (
            dt_bronze.merge(
                source=backfill_enriched,
                predicate=merge_predicate,
                source_alias="s",
                target_alias="t",
            )
            .when_matched_update_all()
            .when_not_matched_insert_all()
            .execute()
        )
        backfill_idempotent_ok = int(bf_metrics_2["num_target_rows_inserted"]) == 0

    # 4. Adversarial Event #3: Compliance Purge / Delete Batch (uses synthetic store_id=-999)
    # Leaves 100% real FreshRetailNet-50K data completely unmodified after purge.
    sample_template = _read_delta_polars(dt_bronze).head(1)
    if not sample_template.is_empty() and purge_synthetic_rows > 0:
        synth_rows = pl.concat([sample_template] * purge_synthetic_rows).with_columns(
            pl.lit(-999, dtype=pl.Int64).alias("store_id"),
            pl.Series("product_id", list(range(1, purge_synthetic_rows + 1)), dtype=pl.Int64),
            pl.lit("purge_inject_001").alias("_batch_id"),
            pl.lit("purge_target").alias("_record_op"),
        )
        _append_bronze(synth_rows)
        dt_bronze.update_incremental()
        del_metrics = dt_bronze.delete("store_id = -999")
        purge_rows_deleted = int(del_metrics["num_deleted_rows"])

    # 5. Replay eval split (if provided) into Bronze + Quarantine
    if eval_lf is not None and eval_dates:
        raw_eval = eval_lf.with_columns(pl.col("dt").cast(pl.String)).collect(engine="streaming")
        total_raw_rows += raw_eval.height
        valid_eval, quarantine_eval = split_valid_and_quarantine(raw_eval)
        valid_eval = validate_bronze_daily(valid_eval)
        total_valid_rows += valid_eval.height
        total_quarantine_rows += quarantine_eval.height
        raw_valid_units_micro += exact_units_to_micro(valid_eval["sale_amount"])

        if not quarantine_eval.is_empty():
            _write_quarantine(
                _add_bronze_metadata(
                    quarantine_eval,
                    batch_id="eval_wave_001",
                    source_split="eval",
                    record_op="quarantine",
                    replay_day_map=replay_day_map,
                )
            )
        _append_bronze(
            _add_bronze_metadata(
                valid_eval,
                batch_id="eval_wave_001",
                source_split="eval",
                record_op="initial_load",
                replay_day_map=replay_day_map,
            )
        )
        waves_committed += 1

    dt_bronze.update_incremental()
    final_version = dt_bronze.version()

    # 6. Chaos Crash-Recovery Test: write uncommitted orphan parquet + partial staging artifact
    chaos_ok = _run_chaos_crash_recovery_check(bronze_path, dt_bronze)

    # 7. Time-travel check: verify preliminary version differs from final restated version
    time_travel_ok = True
    if preliminary_version is not None and restatement_rows_updated > 0:
        dt_prelim = deltalake.DeltaTable(bronze_path, version=preliminary_version)
        prelim_ops = (
            _read_delta_polars(dt_prelim, columns=["_record_op"])
            .filter(pl.col("_record_op") == "preliminary")
            .height
        )
        final_prelim_ops = (
            _read_delta_polars(dt_bronze, columns=["_record_op"])
            .filter(pl.col("_record_op") == "preliminary")
            .height
        )
        time_travel_ok = (prelim_ops == restatement_rows_updated) and (final_prelim_ops == 0)

    # 8. Change Data Feed verification across full version history
    cdf_counts: dict[str, int] = {}
    cdf_summary_df = (
        _read_cdf_polars(dt_bronze, starting_version=0)
        .group_by("_change_type")
        .len()
        .sort("_change_type")
    )
    for row in cdf_summary_df.iter_rows(named=True):
        cdf_counts[str(row["_change_type"])] = int(row["len"])

    # 9. Exact conservation check + SHA-256 Merkle Manifest over Bronze partitions
    bronze_scalars = _read_delta_polars(dt_bronze, columns=["dt_month", "sale_amount", "store_id"])
    final_bronze_rows = bronze_scalars.height
    final_bronze_units_micro = exact_units_to_micro(bronze_scalars["sale_amount"])
    no_synthetic_left = bronze_scalars.filter(pl.col("store_id") == -999).height == 0

    partition_agg = (
        bronze_scalars.group_by("dt_month")
        .agg(
            row_count=pl.len(),
            units_micro=(pl.col("sale_amount").cast(pl.Float64) * 1_000_000.0)
            .round(0)
            .cast(pl.Int64)
            .sum(),
        )
        .sort("dt_month")
    )
    merkle_leaves = [
        MerkleLeaf.from_partition(
            partition_key=str(r["dt_month"]),
            row_count=int(r["row_count"]),
            exact_units_micro=int(r["units_micro"]),
            delta_version=final_version,
        )
        for r in partition_agg.iter_rows(named=True)
    ]
    manifest = build_merkle_manifest(
        table_name="freshretail_daily_delta",
        delta_version=final_version,
        leaves=merkle_leaves,
    )
    manifest.save(bronze_root / "merkle_manifest.json")

    merkle_verified_count = sum(
        verify_merkle_proof(
            leaf.leaf_hash, manifest.proofs[leaf.partition_key], manifest.merkle_root
        )
        for leaf in manifest.leaves
    )
    # Tamper proof: alter 1 micro-unit on first leaf -> proof MUST fail
    tampered_leaf = MerkleLeaf.from_partition(
        partition_key=manifest.leaves[0].partition_key,
        row_count=manifest.leaves[0].row_count,
        exact_units_micro=manifest.leaves[0].exact_units_micro + 1,
        delta_version=final_version,
    )
    tamper_detected = not verify_merkle_proof(
        tampered_leaf.leaf_hash,
        manifest.proofs[tampered_leaf.partition_key],
        manifest.merkle_root,
    )

    # Quarantine breakdown
    q_breakdown: dict[str, int] = {}
    if quarantine_written:
        dt_q = deltalake.DeltaTable(quarantine_path)
        q_counts = (
            _read_delta_polars(dt_q, columns=["_quarantine_reason"])
            .group_by("_quarantine_reason")
            .len()
            .sort("_quarantine_reason")
        )
        for r in q_counts.iter_rows(named=True):
            q_breakdown[str(r["_quarantine_reason"])] = int(r["len"])

    protocol = dt_bronze.protocol()
    proto_dict = {
        "min_reader_version": protocol.min_reader_version,
        "min_writer_version": protocol.min_writer_version,
        "reader_features": list(protocol.reader_features or []),
        "writer_features": list(protocol.writer_features or []),
    }

    summary = ReplaySummary(
        bronze_table_path=str(bronze_path),
        quarantine_table_path=str(quarantine_path),
        delta_protocol=proto_dict,
        final_delta_version=final_version,
        total_raw_rows_processed=total_raw_rows,
        valid_bronze_rows=final_bronze_rows,
        quarantined_rows=total_quarantine_rows,
        quarantine_reason_breakdown=q_breakdown,
        conservation_exact_row_match=(
            no_synthetic_left
            and (final_bronze_rows == total_valid_rows)
            and (final_bronze_rows + total_quarantine_rows == total_raw_rows)
        ),
        conservation_exact_units_micro_match=(final_bronze_units_micro == raw_valid_units_micro),
        replay_waves_committed=waves_committed,
        restatement_rows_updated=restatement_rows_updated,
        backfill_rows_inserted=backfill_rows_inserted,
        backfill_idempotent_duplicate_check_passed=backfill_idempotent_ok,
        purge_rows_deleted=purge_rows_deleted,
        cdf_change_type_counts=cdf_counts,
        time_travel_verified=time_travel_ok,
        chaos_crash_recovery_passed=chaos_ok,
        merkle_root=manifest.merkle_root,
        merkle_partitions_verified=merkle_verified_count,
        merkle_tamper_detection_passed=tamper_detected,
        elapsed_seconds=round(time.perf_counter() - t0, 2),
    )
    return summary, manifest


def _run_chaos_crash_recovery_check(
    bronze_path: Path,
    dt_bronze: deltalake.DeltaTable,
) -> bool:
    """Inject an uncommitted orphan parquet + partial temp commit file and verify ACID isolation."""
    before_version = dt_bronze.version()
    before_rows = _read_delta_polars(dt_bronze, columns=["store_id"]).height

    # Simulate abrupt process crash mid-write: orphan data file & partial temp log file
    orphan_parquet = bronze_path / "part-00000-chaos-orphan-uncommitted.parquet"
    partial_log = bronze_path / "_delta_log" / "99999999999999999999.json.tmp"
    pl.DataFrame({"store_id": [-777], "sale_amount": [999999.0]}).write_parquet(orphan_parquet)
    partial_log.write_text('{"commitInfo": {"corrupted_incomplete": true', encoding="utf-8")

    try:
        dt_reloaded = deltalake.DeltaTable(bronze_path)
        after_version = dt_reloaded.version()
        after_df = _read_delta_polars(dt_reloaded, columns=["store_id"])
        after_rows = after_df.height
        orphan_invisible = after_df.filter(pl.col("store_id") == -777).height == 0
        return (
            (after_version == before_version) and (after_rows == before_rows) and orphan_invisible
        )
    finally:
        orphan_parquet.unlink(missing_ok=True)
        partial_log.unlink(missing_ok=True)


def summary_to_dict(summary: ReplaySummary) -> dict[str, Any]:
    return asdict(summary)
