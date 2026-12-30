"""Pandera Polars contracts and vectorized quarantine splitters for Pillar 3 Bronze."""

from __future__ import annotations

import pandera.polars as pa
import polars as pl

from omnichannel.marketplace.config import MERREC_STRATA

VALID_MERREC_EVENTS: tuple[str, ...] = (
    "item_view",
    "item_like",
    "item_add_to_cart_tap",
    "offer_make",
    "buy_start",
    "buy_comp",
)
VALID_STRATA: tuple[str, ...] = tuple(s.name for s in MERREC_STRATA)

MERREC_BRONZE_SCHEMA = pa.DataFrameSchema(
    {
        "user_id": pa.Column(pl.Int64, nullable=False, checks=pa.Check.ge(0)),
        "stratum": pa.Column(pl.String, nullable=False, checks=pa.Check.isin(VALID_STRATA)),
        "month": pa.Column(pl.String, nullable=False),
        "stime": pa.Column(pl.Datetime("us"), nullable=False),
        "session_id": pa.Column(pl.String, nullable=False),
        "event_id": pa.Column(pl.String, nullable=False, checks=pa.Check.isin(VALID_MERREC_EVENTS)),
        "item_id": pa.Column(pl.Int64, nullable=False, checks=pa.Check.gt(0)),
        "product_id": pa.Column(pl.String, nullable=False),
        "price_cents": pa.Column(pl.Int64, nullable=False, checks=pa.Check.gt(0)),
        "shipper_id": pa.Column(pl.Int64, nullable=False, checks=pa.Check.isin((1, 2))),
    },
    strict=False,
)

CRITEO_BRONZE_SCHEMA = pa.DataFrameSchema(
    {
        "timestamp": pa.Column(pl.Int64, nullable=False, checks=pa.Check.ge(0)),
        "uid": pa.Column(pl.Int64, nullable=False, checks=pa.Check.gt(0)),
        "campaign": pa.Column(pl.Int64, nullable=False, checks=pa.Check.gt(0)),
        "conversion": pa.Column(pl.Int64, nullable=False, checks=pa.Check.isin((0, 1))),
        "conversion_timestamp": pa.Column(pl.Int64, nullable=False),
        "conversion_id": pa.Column(pl.Int64, nullable=False),
        "attribution": pa.Column(pl.Int64, nullable=False, checks=pa.Check.isin((0, 1))),
        "click": pa.Column(pl.Int64, nullable=False, checks=pa.Check.isin((0, 1))),
        "cost": pa.Column(pl.Float64, nullable=False, checks=pa.Check.ge(0.0)),
        "cpo": pa.Column(pl.Float64, nullable=False, checks=pa.Check.ge(0.0)),
    },
    strict=False,
)

PRICE_EVENT_BRONZE_SCHEMA = pa.DataFrameSchema(
    {
        "product_id": pa.Column(pl.String, nullable=False),
        "valid_from": pa.Column(pl.Datetime("us"), nullable=False),
        "recorded_at": pa.Column(pl.Datetime("us"), nullable=False),
        "median_price_cents": pa.Column(pl.Int64, nullable=False, checks=pa.Check.gt(0)),
        "event_count": pa.Column(pl.Int64, nullable=False, checks=pa.Check.gt(0)),
        "is_restatement": pa.Column(pl.Boolean, nullable=False),
        "batch_id": pa.Column(pl.String, nullable=False),
    },
    strict=False,
)


def merrec_stratum_expr() -> pl.Expr:
    """Return a Polars expression mapping `user_id` to its fixed stratum or `'boundary_edge'`."""
    expr: pl.Expr = pl.lit("boundary_edge")
    for s in reversed(MERREC_STRATA):
        expr = (
            pl.when(pl.col("user_id").is_between(s.user_id_min, s.user_id_max))
            .then(pl.lit(s.name))
            .otherwise(expr)
        )
    return expr.alias("stratum")


def split_merrec_quarantine(df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Split in-stratum merrec rows into (clean, quarantine) using vectorized contract checks."""
    valid_mask = (
        pl.col("user_id").is_not_null()
        & (pl.col("user_id") >= 0)
        & pl.col("stratum").is_in(list(VALID_STRATA))
        & pl.col("stime").is_not_null()
        & pl.col("session_id").is_not_null()
        & pl.col("event_id").is_in(list(VALID_MERREC_EVENTS))
        & pl.col("item_id").is_not_null()
        & (pl.col("item_id") > 0)
        & pl.col("product_id").is_not_null()
        & pl.col("price_cents").is_not_null()
        & (pl.col("price_cents") > 0)
        & pl.col("shipper_id").is_in([1, 2])
    )
    clean = df.filter(valid_mask)
    quarantine = df.filter(~valid_mask)
    return clean, quarantine


def split_criteo_quarantine(df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Split Criteo rows into (clean, quarantine) enforcing zero negative-lag conversions."""
    valid_mask = (
        pl.col("timestamp").is_not_null()
        & (pl.col("timestamp") >= 0)
        & pl.col("uid").is_not_null()
        & (pl.col("uid") > 0)
        & pl.col("campaign").is_not_null()
        & (pl.col("campaign") > 0)
        & pl.col("conversion").is_in([0, 1])
        & pl.col("attribution").is_in([0, 1])
        & pl.col("click").is_in([0, 1])
        & pl.col("cost").is_not_null()
        & (pl.col("cost") >= 0.0)
        & pl.col("cpo").is_not_null()
        & (pl.col("cpo") >= 0.0)
        & (
            (pl.col("conversion") == 0)
            | (pl.col("conversion_timestamp") == -1)
            | (pl.col("conversion_timestamp") >= pl.col("timestamp"))
        )
    )
    clean = df.filter(valid_mask)
    quarantine = df.filter(~valid_mask)
    return clean, quarantine
