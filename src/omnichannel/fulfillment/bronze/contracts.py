"""Pandera (Polars) schema contracts & dead-letter `bronze_quarantine` splitter for `Cainiao-AI/LaDe`.

Separates hard data-integrity violations into `bronze_quarantine` stamped with
`_failure_reason` and `_raw_payload`, while preserving benign operational flags
(such as `has_benign_gps_skew`, `is_overnight_span`, and `early_pickup_flag`) in clean Bronze.
"""

from __future__ import annotations

import json

import pandera.polars as pa
import polars as pl

# Valid China WGS-84 geographic bounding box (generous envelope covering all 5 cities)
LAT_MIN_CHINA: float = 18.0
LAT_MAX_CHINA: float = 55.0
LNG_MIN_CHINA: float = 73.0
LNG_MAX_CHINA: float = 136.0

VALID_SCENARIOS: tuple[str, ...] = ("delivery", "pickup")
VALID_CITY_CODES: tuple[str, ...] = ("hz", "sh", "cq", "yt", "jl")


class LadeBronzeSchema(pa.DataFrameModel):
    """Strict Pandera Polars contract for clean Bronze LaDe fulfillment records."""

    order_id: pl.Int64 = pa.Field(ge=0)
    scenario: pl.Utf8 = pa.Field(isin=VALID_SCENARIOS)
    city_code: pl.Utf8 = pa.Field(isin=VALID_CITY_CODES)
    region_id: pl.Int64 = pa.Field(nullable=True)
    courier_id: pl.Int64 = pa.Field(ge=0)
    aoi_id: pl.Int64 = pa.Field(nullable=True)
    aoi_type: pl.Int64 = pa.Field(nullable=True)
    ds: pl.Utf8 = pa.Field(str_matches=r"^\d{4}$")
    accept_ts: pl.Datetime("us") = pa.Field(nullable=False)
    finish_ts: pl.Datetime("us") = pa.Field(nullable=False)
    raw_elapsed_sec: pl.Int64 = pa.Field(ge=0)
    h3_res7: pl.Utf8 = pa.Field(nullable=False)
    h3_res8: pl.Utf8 = pa.Field(nullable=False)
    h3_res9: pl.Utf8 = pa.Field(nullable=False)
    hilbert_idx: pl.UInt64 = pa.Field(nullable=False)
    has_benign_gps_skew: pl.Boolean = pa.Field(nullable=False)
    is_overnight_span: pl.Boolean = pa.Field(nullable=False)
    early_pickup_flag: pl.Boolean = pa.Field(nullable=False)
    is_late_sla_breach: pl.Boolean = pa.Field(nullable=False)
    has_missing_accept_gps: pl.Boolean = pa.Field(nullable=False)
    has_missing_finish_gps: pl.Boolean = pa.Field(nullable=False)
    encrypted_gps_payload: pl.Binary = pa.Field(nullable=False)

    class Config:
        strict = False
        coerce = False


def split_valid_and_quarantine(df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Split a staged LaDe batch into `(clean_df, quarantine_df)`.

    Quarantine triggers (hard integrity failures):
      1. `missing_timestamp`: `accept_ts` or `finish_ts` failed to parse.
      2. `inverted_timestamp`: `finish_ts < accept_ts` (`raw_elapsed_sec < 0`).
      3. `invalid_stop_gps`: stop `lat`/`lng` is null or outside China WGS-84 bounds.
      4. `inverted_sla_window`: for `pickup`, `time_window_end_ts < time_window_start_ts`.
      5. `invalid_ds`: `ds` does not match 4-digit `MMDD`.
    """
    failure_expr = (
        pl.when(pl.col("accept_ts").is_null() | pl.col("finish_ts").is_null())
        .then(pl.lit("missing_timestamp"))
        .when(pl.col("raw_elapsed_sec") < 0)
        .then(pl.lit("inverted_timestamp"))
        .when(
            pl.col("lat").is_null()
            | pl.col("lng").is_null()
            | (pl.col("lat") < LAT_MIN_CHINA)
            | (pl.col("lat") > LAT_MAX_CHINA)
            | (pl.col("lng") < LNG_MIN_CHINA)
            | (pl.col("lng") > LNG_MAX_CHINA)
        )
        .then(pl.lit("invalid_stop_gps"))
        .when(
            (pl.col("scenario") == "pickup")
            & pl.col("time_window_start_ts").is_not_null()
            & pl.col("time_window_end_ts").is_not_null()
            & (pl.col("time_window_end_ts") < pl.col("time_window_start_ts"))
        )
        .then(pl.lit("inverted_sla_window"))
        .when(~pl.col("ds").str.contains(r"^\d{4}$").fill_null(False))
        .then(pl.lit("invalid_ds"))
        .otherwise(pl.lit(None, dtype=pl.Utf8))
    )

    tagged = df.with_columns(failure_expr.alias("_failure_reason"))
    clean_df = tagged.filter(pl.col("_failure_reason").is_null()).drop("_failure_reason")
    bad_df = tagged.filter(pl.col("_failure_reason").is_not_null())

    if bad_df.height == 0:
        empty_q = pl.DataFrame(
            schema={
                "order_id": pl.Int64,
                "scenario": pl.Utf8,
                "city_code": pl.Utf8,
                "ds": pl.Utf8,
                "_failure_reason": pl.Utf8,
                "_raw_payload": pl.Utf8,
            }
        )
        return clean_df, empty_q

    payloads = [
        json.dumps(
            {
                k: str(v) if v is not None else None
                for k, v in row.items()
                if k != "_failure_reason"
            },
            ensure_ascii=False,
        )
        for row in bad_df.iter_rows(named=True)
    ]
    quarantine_df = pl.DataFrame(
        {
            "order_id": bad_df["order_id"].cast(pl.Int64),
            "scenario": bad_df["scenario"].cast(pl.Utf8),
            "city_code": bad_df["city_code"].cast(pl.Utf8),
            "ds": bad_df["ds"].cast(pl.Utf8),
            "_failure_reason": bad_df["_failure_reason"].cast(pl.Utf8),
            "_raw_payload": pl.Series("_raw_payload", payloads, dtype=pl.Utf8),
        }
    )
    return clean_df, quarantine_df


def validate_bronze_batch(df: pl.DataFrame) -> pl.DataFrame:
    """Validate a clean Bronze batch against `LadeBronzeSchema`."""
    return LadeBronzeSchema.validate(df)
