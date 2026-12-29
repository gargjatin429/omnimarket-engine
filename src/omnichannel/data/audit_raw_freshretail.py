"""Full-scale automated raw data audit for `Dingdong-Inc/FreshRetailNet-50K`.

Audits all 4,850,000 daily rows (116,400,000 exploded hourly slots) on local CPU
without sampling, verifies schema & epistemic blind spots, quantifies raw anomalies,
reproduces discount-stockout censoring diagnostics, and checks the April 18-23
Southern-city rainstorm exogenous shock.

Usage:
    uv run python -m omnichannel.data.audit_raw_freshretail
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import polars as pl
import pyarrow.parquet as pq
from rich.console import Console
from rich.table import Table

from omnichannel.config import Settings

EXPECTED_RAW_COLUMNS: Final[tuple[str, ...]] = (
    "city_id",
    "store_id",
    "management_group_id",
    "first_category_id",
    "second_category_id",
    "third_category_id",
    "product_id",
    "dt",
    "sale_amount",
    "hours_sale",
    "stock_hour6_22_cnt",
    "hours_stock_status",
    "discount",
    "holiday_flag",
    "activity_flag",
    "precpt",
    "avg_temperature",
    "avg_humidity",
    "avg_wind_level",
)

FORBIDDEN_UNOBSERVED_COLUMNS: Final[tuple[str, ...]] = (
    "price",
    "unit_price",
    "cogs",
    "cost",
    "margin",
    "profit",
    "expiry",
    "freshness",
)

RAINSTORM_TREATED_CITIES: Final[tuple[int, ...]] = (1, 7, 9, 13)
RAINSTORM_START: Final[str] = "2024-04-18"
RAINSTORM_END: Final[str] = "2024-04-23"


@dataclass(frozen=True, slots=True)
class DiscountQuarantineSummary:
    """Comparison of naive raw discount ingestion vs. quarantined clean records."""

    total_rows: int
    clean_rows: int
    quarantined_rows: int
    zero_discount_rows: int
    gt_one_discount_rows: int
    negative_discount_rows: int
    null_discount_rows: int
    max_raw_discount: float
    naive_mean_discount: float
    clean_mean_discount: float
    naive_bias: float
    relative_bias_pct: float


def classify_discount_anomalies(frame: pl.DataFrame | pl.LazyFrame) -> DiscountQuarantineSummary:
    """Quantify discount anomalies (`<= 0.0`, `> 1.0`, or `null`) and naive-vs-clean mean bias.

    Valid discount multipliers in FreshRetailNet-50K lie strictly in `(0.0, 1.0]`,
    where `1.0` represents full price (no discount) and smaller values represent deeper discounts.
    """
    lf = frame.lazy() if isinstance(frame, pl.DataFrame) else frame
    valid_expr = (
        pl.col("discount").is_not_null() & (pl.col("discount") > 0.0) & (pl.col("discount") <= 1.0)
    )
    stats = lf.select(
        total_rows=pl.len(),
        clean_rows=valid_expr.sum(),
        zero_discount_rows=(pl.col("discount") == 0.0).sum(),
        gt_one_discount_rows=(pl.col("discount") > 1.0).sum(),
        negative_discount_rows=(pl.col("discount") < 0.0).sum(),
        null_discount_rows=pl.col("discount").is_null().sum(),
        max_raw_discount=pl.col("discount").max(),
        naive_mean_discount=pl.col("discount").mean(),
        clean_mean_discount=pl.col("discount").filter(valid_expr).mean(),
    ).collect()

    row = stats.row(0, named=True)
    total_rows = int(row["total_rows"])
    clean_rows = int(row["clean_rows"])
    naive_mean = float(row["naive_mean_discount"])
    clean_mean = float(row["clean_mean_discount"])
    bias = naive_mean - clean_mean
    rel_bias_pct = (bias / clean_mean * 100.0) if clean_mean != 0.0 else 0.0

    return DiscountQuarantineSummary(
        total_rows=total_rows,
        clean_rows=clean_rows,
        quarantined_rows=total_rows - clean_rows,
        zero_discount_rows=int(row["zero_discount_rows"]),
        gt_one_discount_rows=int(row["gt_one_discount_rows"]),
        negative_discount_rows=int(row["negative_discount_rows"]),
        null_discount_rows=int(row["null_discount_rows"]),
        max_raw_discount=float(row["max_raw_discount"]),
        naive_mean_discount=naive_mean,
        clean_mean_discount=clean_mean,
        naive_bias=bias,
        relative_bias_pct=rel_bias_pct,
    )


def dense_covariance_mb(n_series: int) -> float:
    """Return dense `float64` covariance matrix RAM requirement (`N * N * 8` bytes) in MB (10^6)."""
    return (n_series * n_series * 8) / 1_000_000.0


def _audit_parquet_split(path: Path) -> dict[str, Any]:
    """Audit structural metadata, schema, dates, list lengths, and nulls for one parquet file."""
    pf = pq.ParquetFile(path)
    columns = tuple(pf.schema_arrow.names)
    schema_matches = columns == EXPECTED_RAW_COLUMNS
    present_forbidden = [c for c in columns if c.lower() in FORBIDDEN_UNOBSERVED_COLUMNS]

    lf = pl.scan_parquet(path)
    summary = lf.select(
        rows=pl.len(),
        min_dt=pl.col("dt").min(),
        max_dt=pl.col("dt").max(),
        distinct_days=pl.col("dt").n_unique(),
        hours_sale_min_len=pl.col("hours_sale").list.len().min(),
        hours_sale_max_len=pl.col("hours_sale").list.len().max(),
        hours_stock_min_len=pl.col("hours_stock_status").list.len().min(),
        hours_stock_max_len=pl.col("hours_stock_status").list.len().max(),
        negative_sales=(pl.col("sale_amount") < 0).sum(),
        total_nulls=pl.sum_horizontal(pl.all().null_count()),
    ).collect()
    row = summary.row(0, named=True)

    duplicate_keys = (
        lf.group_by(["store_id", "product_id", "dt"])
        .len()
        .filter(pl.col("len") > 1)
        .select(pl.len())
        .collect()
        .item()
    )

    quarantine = classify_discount_anomalies(lf)

    return {
        "file": path.name,
        "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
        "num_row_groups": pf.num_row_groups,
        "rows": int(row["rows"]),
        "exploded_hourly_slots": int(row["rows"]) * 24,
        "column_count": len(columns),
        "schema_matches_expected_19": schema_matches,
        "unexpected_price_or_freshness_columns": present_forbidden,
        "min_dt": str(row["min_dt"]),
        "max_dt": str(row["max_dt"]),
        "distinct_days": int(row["distinct_days"]),
        "hours_sale_len_range": [int(row["hours_sale_min_len"]), int(row["hours_sale_max_len"])],
        "hours_stock_len_range": [int(row["hours_stock_min_len"]), int(row["hours_stock_max_len"])],
        "negative_sale_rows": int(row["negative_sales"]),
        "total_null_cells": int(row["total_nulls"]),
        "duplicate_store_product_dt_keys": int(duplicate_keys),
        "discount_quarantine": asdict(quarantine),
    }


def _audit_train_empirical_signals(train_path: Path) -> dict[str, Any]:
    """Verify hierarchy cardinalities, censoring signals, activity stratification & weather shock."""
    lf = pl.scan_parquet(train_path)

    # 1. Hierarchy cardinalities
    single_card = (
        lf.select(
            cities=pl.col("city_id").n_unique(),
            stores=pl.col("store_id").n_unique(),
            management_groups=pl.col("management_group_id").n_unique(),
            cat1=pl.col("first_category_id").n_unique(),
            cat2=pl.col("second_category_id").n_unique(),
            cat3=pl.col("third_category_id").n_unique(),
            products=pl.col("product_id").n_unique(),
        )
        .collect()
        .row(0, named=True)
    )

    pair_card = {
        "city_cat1": lf.select(["city_id", "first_category_id"])
        .unique()
        .select(pl.len())
        .collect()
        .item(),
        "city_product": lf.select(["city_id", "product_id"])
        .unique()
        .select(pl.len())
        .collect()
        .item(),
        "store_cat1": lf.select(["store_id", "first_category_id"])
        .unique()
        .select(pl.len())
        .collect()
        .item(),
        "store_product": lf.select(["store_id", "product_id"])
        .unique()
        .select(pl.len())
        .collect()
        .item(),
    }

    cardinalities = {
        **{k: int(v) for k, v in single_card.items()},
        **{k: int(v) for k, v in pair_card.items()},
    }
    dense_cov_mb = {
        "city_cat1_mb": round(dense_covariance_mb(cardinalities["city_cat1"]), 2),
        "city_product_mb": round(dense_covariance_mb(cardinalities["city_product"]), 2),
        "store_cat1_mb": round(dense_covariance_mb(cardinalities["store_cat1"]), 2),
        "store_product_mb": round(dense_covariance_mb(cardinalities["store_product"]), 2),
    }

    # 2. Discount-stockout censoring & activity_flag structure (valid discount > 0 and <= 1)
    clean_lf = lf.filter((pl.col("discount") > 0.0) & (pl.col("discount") <= 1.0))

    overall_censoring = (
        lf.select(
            open_hour_stockout_rate=(pl.col("stock_hour6_22_cnt") > 0).mean(),
            mean_open_stockout_hours=pl.col("stock_hour6_22_cnt").mean(),
            corr_activity_discount=pl.corr("activity_flag", "discount"),
        )
        .collect()
        .row(0, named=True)
    )

    within_corr = (
        clean_lf.select(
            "store_id",
            "product_id",
            disc_depth=1.0 - pl.col("discount"),
            stockout_flag=(pl.col("stock_hour6_22_cnt") > 0).cast(pl.Float64),
        )
        .with_columns(
            disc_dm=pl.col("disc_depth")
            - pl.col("disc_depth").mean().over(["store_id", "product_id"]),
            so_dm=pl.col("stockout_flag")
            - pl.col("stockout_flag").mean().over(["store_id", "product_id"]),
        )
        .select(within_corr=pl.corr("disc_dm", "so_dm"))
        .collect()
        .item()
    )

    # Intraday stockout rates at 06:00, 12:00, 22:00 for discounted (<0.90) vs regular (>=0.90)
    intraday = (
        clean_lf.with_columns(is_discounted=pl.col("discount") < 0.90)
        .group_by("is_discounted")
        .agg(
            rows=pl.len(),
            stockout_h06=pl.col("hours_stock_status").list.get(6).mean(),
            stockout_h12=pl.col("hours_stock_status").list.get(12).mean(),
            stockout_h22=pl.col("hours_stock_status").list.get(22).mean(),
            any_open_stockout=(pl.col("stock_hour6_22_cnt") > 0).mean(),
        )
        .sort("is_discounted")
        .collect()
        .to_dicts()
    )

    # Deep discount (<0.50) vs moderate (0.50-0.89) vs minimal/none (>=0.90)
    buckets = (
        clean_lf.with_columns(
            discount_band=pl.when(pl.col("discount") < 0.50)
            .then(pl.lit("deep_<0.50"))
            .when(pl.col("discount") < 0.90)
            .then(pl.lit("moderate_0.50_0.89"))
            .otherwise(pl.lit("regular_>=0.90"))
        )
        .group_by("discount_band")
        .agg(
            rows=pl.len(),
            any_open_stockout=(pl.col("stock_hour6_22_cnt") > 0).mean(),
            activity_flag_share=pl.col("activity_flag").mean(),
        )
        .sort("discount_band")
        .collect()
        .to_dicts()
    )

    # 3. Exogenous rainstorm shock (2024-04-18 to 2024-04-23)
    dt_col = pl.col("dt").cast(pl.String)
    pre_days = lf.filter(dt_col < RAINSTORM_START).select(pl.col("dt").n_unique()).collect().item()
    storm_city_precpt = (
        lf.filter((dt_col >= RAINSTORM_START) & (dt_col <= RAINSTORM_END))
        .group_by("city_id")
        .agg(mean_precpt=pl.col("precpt").mean())
        .with_columns(is_treated=pl.col("city_id").is_in(list(RAINSTORM_TREATED_CITIES)))
        .collect()
    )
    treated = storm_city_precpt.filter(pl.col("is_treated"))
    donors = storm_city_precpt.filter(~pl.col("is_treated"))

    weather_shock = {
        "window": [RAINSTORM_START, RAINSTORM_END],
        "clean_pre_treatment_days": int(pre_days),
        "treated_cities": list(RAINSTORM_TREATED_CITIES),
        "treated_city_count": treated.height,
        "donor_city_count": donors.height,
        "treated_mean_precpt_range": [
            round(float(treated["mean_precpt"].min()), 2),
            round(float(treated["mean_precpt"].max()), 2),
        ],
        "donor_mean_precpt_range": [
            round(float(donors["mean_precpt"].min()), 2),
            round(float(donors["mean_precpt"].max()), 2),
        ],
    }

    return {
        "hierarchy_cardinalities": cardinalities,
        "dense_mint_covariance_mb": dense_cov_mb,
        "censoring_signals": {
            "open_hour_stockout_rate": round(
                float(overall_censoring["open_hour_stockout_rate"]), 4
            ),
            "mean_open_stockout_hours": round(
                float(overall_censoring["mean_open_stockout_hours"]), 4
            ),
            "corr_activity_discount": round(float(overall_censoring["corr_activity_discount"]), 4),
            "within_store_sku_corr_disc_depth_stockout": round(float(within_corr), 4),
            "intraday_stockout_curve": intraday,
            "discount_band_breakdown": buckets,
        },
        "rainstorm_exogenous_shock": weather_shock,
    }


def run_full_raw_audit(settings: Settings, *, console: Console | None = None) -> dict[str, Any]:
    """Run the full-scale Module 0 raw data audit and persist JSON report."""
    out = console or Console()
    t0 = time.perf_counter()

    train_path = settings.raw_freshretail_dir / "train.parquet"
    eval_path = settings.raw_freshretail_dir / "eval.parquet"
    for p in (train_path, eval_path):
        if not p.is_file():
            raise FileNotFoundError(
                f"Missing {p}. Run `uv run python -m omnichannel.data.download_freshretail` first."
            )

    train_audit = _audit_parquet_split(train_path)
    eval_audit = _audit_parquet_split(eval_path)
    signals = _audit_train_empirical_signals(train_path)
    elapsed_sec = round(time.perf_counter() - t0, 2)

    report: dict[str, Any] = {
        "audit_version": "mod00-v1",
        "generated_utc": datetime.now(UTC).isoformat(),
        "elapsed_seconds": elapsed_sec,
        "combined_daily_rows": train_audit["rows"] + eval_audit["rows"],
        "combined_hourly_slots": (
            train_audit["exploded_hourly_slots"] + eval_audit["exploded_hourly_slots"]
        ),
        "splits": {
            "train": train_audit,
            "eval": eval_audit,
        },
        "empirical_signals": signals,
    }

    settings.audits_dir.mkdir(parents=True, exist_ok=True)
    report_path = settings.audits_dir / "mod00_raw_freshretail_audit.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Pretty console summary
    table = Table(title="Module 0 Full-Scale Raw Audit — FreshRetailNet-50K [Empirical Facts]")
    table.add_column("Check", style="bold")
    table.add_column("Measured Result")

    table.add_row(
        "Scale (Train + Eval)",
        f"{report['combined_daily_rows']:,} daily rows -> {report['combined_hourly_slots']:,} hourly slots",
    )
    table.add_row(
        "Train Split",
        f"{train_audit['rows']:,} rows ({train_audit['num_row_groups']:,} row groups), "
        f"{train_audit['min_dt']}..{train_audit['max_dt']} ({train_audit['distinct_days']} days)",
    )
    table.add_row(
        "Eval Split",
        f"{eval_audit['rows']:,} rows ({eval_audit['num_row_groups']:,} row groups), "
        f"{eval_audit['min_dt']}..{eval_audit['max_dt']} ({eval_audit['distinct_days']} days)",
    )
    table.add_row(
        "Schema & Blind Spots",
        f"19 expected cols match={train_audit['schema_matches_expected_19'] & eval_audit['schema_matches_expected_19']}; "
        f"price/margin/freshness cols={train_audit['unexpected_price_or_freshness_columns']}",
    )
    tq = train_audit["discount_quarantine"]
    table.add_row(
        "Train Discount Anomalies",
        f"discount==0: {tq['zero_discount_rows']:,} | discount>1: {tq['gt_one_discount_rows']:,} "
        f"(max={tq['max_raw_discount']:.4f}) | naive mean={tq['naive_mean_discount']:.5f} vs clean={tq['clean_mean_discount']:.5f}",
    )
    card = signals["hierarchy_cardinalities"]
    cov = signals["dense_mint_covariance_mb"]
    table.add_row(
        "Hierarchy & MinT RAM",
        f"{card['cities']} cities, {card['stores']} stores, {card['products']} SKUs, "
        f"{card['store_product']:,} store-SKUs (dense cov={cov['store_product_mb']:,.1f} MB vs city-SKU={cov['city_product_mb']:.1f} MB)",
    )
    cs = signals["censoring_signals"]
    table.add_row(
        "Stockout Censoring",
        f"Open-hr stockout={cs['open_hour_stockout_rate'] * 100:.2f}% (mean {cs['mean_open_stockout_hours']:.2f} hrs/day) | "
        f"within corr(1-disc, SO)={cs['within_store_sku_corr_disc_depth_stockout']:+.4f} | "
        f"corr(activity, disc)={cs['corr_activity_discount']:+.4f}",
    )
    ws = signals["rainstorm_exogenous_shock"]
    table.add_row(
        "April 18-23 Rainstorm",
        f"{ws['clean_pre_treatment_days']} clean pre-days | treated {ws['treated_cities']} precpt="
        f"{ws['treated_mean_precpt_range'][0]}-{ws['treated_mean_precpt_range'][1]} vs "
        f"{ws['donor_city_count']} donors {ws['donor_mean_precpt_range'][0]}-{ws['donor_mean_precpt_range'][1]}",
    )
    table.add_row("Audit Runtime & Output", f"{elapsed_sec:.2f}s -> {report_path}")
    out.print(table)
    return report


def main() -> int:
    settings = Settings.from_env()
    run_full_raw_audit(settings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
