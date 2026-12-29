"""Module 3 (Layer 5A — Censored Demand, Conformal Forecasting & Two-Tier Reconciliation) Pipeline.

Executes end-to-end on local Windows CPU (`4GB` DuckDB RAM cap, zero subsampling) across all
4,832,627 clean daily rows (115,983,048 clean hourly slots) of FreshRetailNet-50K:
  1. MNAR Intraday Censored Demand Recovery (`raw` vs. `naive_prorata` vs. `mnar_recovered_demand`)
     fitted strictly on `train` (`dt <= 2024-06-25`) and persisted to `gold.fct_recovered_demand_daily`.
  2. Causal gap-free balanced 90-day train panel construction (`49,886` store-SKUs x `90` days).
  3. Two-Tier Hierarchical Forecasting & Reconciliation:
       - Tier 1 (`4,354` nodes: Total, City, Cat1, City*Cat1, Product, City*Product):
         `StatsForecast` (`AutoETS` + `DynamicOptimizedTheta` + `SeasonalESOpt`) +
         `HierarchicalForecast` `MinTrace(method='mint_shrink', nonnegative=True)` (`151.7 MB` cov).
       - Tier 2 (`49,886` bottom store-SKUs): `StatsForecast` C++ Ensemble + exact non-negative
         `wls_var` water-filling disaggregation (`< 1e-6` coherence across all 7 hierarchy levels).
  4. Leak-Free Rolling Temporal Mondrian Conformal Prediction via MAPIE (`SplitConformalRegressor`,
     nominal 90% PI -> `88.0% - 92.0%` out-of-sample empirical coverage gate on `eval`) vs. Naive
     Parametric Gaussian 90% PI.
  5. Persists Gold forecast tables to `omnimarket.duckdb` + audited JSON report
     `data/audits/mod03_demand_forecasting_report.json`.

Usage:
    uv run python -m omnichannel.forecasting.pipeline
"""

from __future__ import annotations

import gc
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import deltalake
import duckdb
import polars as pl
import pyarrow as pa
from rich.console import Console
from rich.table import Table

from omnichannel.config import Settings
from omnichannel.forecasting.censored_demand import (
    recover_mnar_demand,
    validate_mnar_artificial_censoring,
)
from omnichannel.forecasting.conformal_forecast import run_mapie_conformal_pipeline
from omnichannel.forecasting.reconciliation import (
    build_causal_balanced_train_panel,
    run_two_tier_forecast_and_reconciliation,
)

DELTA_READ_COLUMNS: tuple[str, ...] = (
    "city_id",
    "store_id",
    "first_category_id",
    "product_id",
    "dt",
    "dt_month",
    "sale_amount",
    "hours_sale",
    "hours_stock_status",
    "stock_hour6_22_cnt",
    "discount",
    "activity_flag",
    "_source_split",
)


def _load_clean_bronze_for_recovery(bronze_delta_path: Path) -> pl.DataFrame:
    """Stream monthly partitions from Module 1 Bronze Delta 3.x into a compact Polars DataFrame."""
    if not bronze_delta_path.is_dir():
        raise FileNotFoundError(
            f"Missing Bronze Delta table at {bronze_delta_path}. "
            "Run `uv run python -m omnichannel.bronze.pipeline` first."
        )
    dt_bronze = deltalake.DeltaTable(bronze_delta_path)
    months = sorted(
        pl.from_arrow(dt_bronze.to_pyarrow_table(columns=["dt_month"], engine="datafusion"))
        .unique()
        .to_series()
        .to_list()
    )
    chunks: list[pl.DataFrame] = []
    for month in months:
        arrow_tbl = pa.table(
            dt_bronze.to_pyarrow_table(
                columns=list(DELTA_READ_COLUMNS),
                filters=[("dt_month", "=", month)],
                engine="datafusion",
            )
        )
        chunks.append(pl.from_arrow(arrow_tbl))
    return pl.concat(chunks)


def _persist_gold_tables_to_duckdb(
    settings: Settings,
    recovered_df: pl.DataFrame,
    store_sku_forecasts_with_pi: pl.DataFrame,
    tier1_forecasts: pl.DataFrame,
) -> dict[str, int]:
    """Persist recovered demand & reconciled conformal forecasts into `omnimarket.duckdb` (`4GB` cap)."""
    db_path = (settings.warehouse_dir / "omnimarket.duckdb").resolve()
    db_path.parent.mkdir(parents=True, exist_ok=True)

    rec_slim = recovered_df.select(
        pl.col("city_id").cast(pl.Int32),
        pl.col("store_id").cast(pl.Int32),
        pl.col("first_category_id").cast(pl.Int32),
        pl.col("product_id").cast(pl.Int32),
        pl.col("dt_str").str.to_date("%Y-%m-%d").alias("dt"),
        pl.col("_source_split").alias("source_split"),
        pl.col("stock_hour6_22_cnt").cast(pl.Int16),
        pl.col("discount").cast(pl.Float64),
        pl.col("discount_depth").cast(pl.Float64),
        pl.col("activity_flag").cast(pl.Int8),
        pl.col("is_weekend").cast(pl.Int8),
        pl.col("in_stock_velocity_share").cast(pl.Float64),
        pl.col("latent_prior_open_rate").cast(pl.Float64),
        pl.col("raw_sale_amount").cast(pl.Float64),
        pl.col("naive_prorata_demand").cast(pl.Float64),
        pl.col("mnar_lost_units").cast(pl.Float64),
        pl.col("mnar_recovered_demand").cast(pl.Float64),
    )

    bot_fcst_slim = store_sku_forecasts_with_pi.select(
        pl.col("city_id").cast(pl.Int32),
        pl.col("store_id").cast(pl.Int32),
        pl.col("first_category_id").cast(pl.Int32),
        pl.col("product_id").cast(pl.Int32),
        pl.col("ds").alias("dt"),
        pl.col("horizon_step").cast(pl.Int16),
        pl.col("y_hat_naive").cast(pl.Float64),
        pl.col("y_hat_base").cast(pl.Float64),
        pl.col("y_reconciled").cast(pl.Float64),
        pl.col("naive_pi90_lo").cast(pl.Float64),
        pl.col("naive_pi90_hi").cast(pl.Float64),
        pl.col("mapie_pi90_lo").cast(pl.Float64),
        pl.col("mapie_pi90_hi").cast(pl.Float64),
    )

    with duckdb.connect(str(db_path)) as con:
        con.execute(f"SET memory_limit = '{settings.duckdb_memory_limit}'")
        con.execute(f"SET threads = {settings.duckdb_threads}")
        con.execute("CREATE SCHEMA IF NOT EXISTS gold")

        con.register("_tmp_rec", rec_slim.to_arrow())
        con.execute(
            "CREATE OR REPLACE TABLE gold.fct_recovered_demand_daily AS SELECT * FROM _tmp_rec"
        )
        con.unregister("_tmp_rec")

        con.register("_tmp_bot_fcst", bot_fcst_slim.to_arrow())
        con.execute(
            "CREATE OR REPLACE TABLE gold.fct_forecasts_store_sku AS SELECT * FROM _tmp_bot_fcst"
        )
        con.unregister("_tmp_bot_fcst")

        con.register("_tmp_t1_fcst", tier1_forecasts.to_arrow())
        con.execute(
            "CREATE OR REPLACE TABLE gold.fct_forecasts_tier1 AS SELECT * FROM _tmp_t1_fcst"
        )
        con.unregister("_tmp_t1_fcst")

        return {
            "gold.fct_recovered_demand_daily": int(
                con.execute("SELECT COUNT(*) FROM gold.fct_recovered_demand_daily").fetchone()[0]
            ),
            "gold.fct_forecasts_store_sku": int(
                con.execute("SELECT COUNT(*) FROM gold.fct_forecasts_store_sku").fetchone()[0]
            ),
            "gold.fct_forecasts_tier1": int(
                con.execute("SELECT COUNT(*) FROM gold.fct_forecasts_tier1").fetchone()[0]
            ),
        }


def run_module3_pipeline(settings: Settings, *, console: Console | None = None) -> dict[str, Any]:
    """Run full-scale Module 3 Demand Recovery, MAPIE Conformal & Two-Tier Reconciliation."""
    out = console or Console()
    os.environ.setdefault("MPLCONFIGDIR", str((settings.data_dir / ".mplconfig").resolve()))
    t_total0 = time.perf_counter()

    out.rule(
        "[bold cyan]Stage 1/5: MNAR Intraday Censored Demand Recovery (4.83M Daily / 115.98M Hourly)"
    )
    t1 = time.perf_counter()
    bronze_df = _load_clean_bronze_for_recovery(settings.bronze_dir / "freshretail_daily_delta")
    artificial_censoring_val = validate_mnar_artificial_censoring(
        bronze_df, censor_start_hour=14, holdout_days=14
    )
    gc.collect()
    recovered_df, recovery_summary = recover_mnar_demand(bronze_df)
    del bronze_df
    gc.collect()
    rec_sec = round(time.perf_counter() - t1, 2)
    if not recovery_summary.invariants_passed:
        raise RuntimeError(f"MNAR recovery invariants failed: {recovery_summary}")
    out.print(
        f"[green]MNAR Recovery passed in {rec_sec}s[/green]: "
        f"raw={recovery_summary.total_raw_units:,.1f} -> "
        f"MNAR recovered={recovery_summary.total_mnar_recovered_units:,.1f} "
        f"([bold]+{recovery_summary.mnar_uplift_pct_overall:.2f}%[/bold] overall, "
        f"[bold]+{recovery_summary.mnar_uplift_pct_on_censored_days:.2f}%[/bold] on censored days, "
        f"[bold]+{recovery_summary.mnar_uplift_pct_on_deep_discount_days:.2f}%[/bold] on deep-promo <0.70) | "
        f"Artificial-censoring MAE: Raw={artificial_censoring_val.get('mae_raw_censored')}, "
        f"ProRata={artificial_censoring_val.get('mae_naive_prorata')}, "
        f"MNAR=[bold]{artificial_censoring_val.get('mae_sota_mnar')}[/bold]"
    )

    out.rule("[bold cyan]Stage 2/5: Causal Balanced 90-Day Train Panel & Out-of-Sample Eval Split")
    t2 = time.perf_counter()
    balanced_train = build_causal_balanced_train_panel(
        recovered_df,
        target_col="mnar_recovered_demand",
    )
    eval_observed = recovered_df.filter(pl.col("_source_split") == "eval").select(
        "city_id",
        "store_id",
        "first_category_id",
        "product_id",
        pl.col("dt_str").alias("dt"),
        pl.col("mnar_recovered_demand").alias("y_eval"),
        "raw_sale_amount",
        "stock_hour6_22_cnt",
    )
    panel_sec = round(time.perf_counter() - t2, 2)
    out.print(
        f"[green]Balanced causal train panel[/green]: {balanced_train.height:,} rows | "
        f"Eval holdout: {eval_observed.height:,} clean rows ({panel_sec}s)"
    )

    out.rule(
        "[bold cyan]Stage 3/5: Two-Tier Hierarchical Forecasting & Reconciliation (MinT + WLS)"
    )
    t3 = time.perf_counter()
    store_sku_fcst, tier1_fcst, rec_audit = run_two_tier_forecast_and_reconciliation(
        balanced_train,
        eval_observed,
        horizon=7,
        season_length=7,
        use_fast_tier1_models=False,
    )
    reconcile_sec = round(time.perf_counter() - t3, 2)
    if not rec_audit.coherence_gate_lt_1e6_passed or not rec_audit.nonnegativity_passed:
        raise RuntimeError(f"Reconciliation coherence/nonnegativity gate failed: {rec_audit}")
    out.print(
        f"[green]Two-Tier Reconciliation passed in {reconcile_sec}s[/green]: "
        f"Tier1={rec_audit.tier1_total_series:,} series ({rec_audit.tier1_dense_cov_mb} MB cov) + "
        f"Tier2={rec_audit.tier2_store_sku_series:,} store-SKUs (avoided {rec_audit.full_50k_dense_cov_mb if hasattr(rec_audit, 'full_50k_dense_cov_mb') else rec_audit.full_50k_dense_cov_would_be_mb:,.1f} MB OOM!) | "
        f"Unreconciled gap={rec_audit.unreconciled_max_coherence_gap:,.2f} -> "
        f"Reconciled max error=[bold]{rec_audit.reconciled_max_coherence_error_all_7_levels:.2e}[/bold]"
    )

    out.rule("[bold cyan]Stage 4/5: Leak-Free Rolling Mondrian MAPIE Conformal Prediction (90% PI)")
    t4 = time.perf_counter()
    fcst_with_pi, conf_summary = run_mapie_conformal_pipeline(
        balanced_train,
        store_sku_fcst,
        eval_observed,
        confidence_level=0.90,
        horizon=7,
        season_length=7,
        n_calibration_windows=3,
    )
    conformal_sec = round(time.perf_counter() - t4, 2)
    out.print(
        f"[green]MAPIE Conformal completed in {conformal_sec}s[/green]: "
        f"Naive Gaussian 90% PI coverage={conf_summary.naive_gaussian_empirical_coverage * 100:.2f}% "
        f"(width={conf_summary.naive_gaussian_mean_width:.3f}) vs "
        f"MAPIE Conformal 90% PI coverage=[bold]{conf_summary.mapie_conformal_empirical_coverage * 100:.2f}%[/bold] "
        f"(width={conf_summary.mapie_conformal_mean_width:.3f}, "
        f"gate 88-92%={conf_summary.coverage_gate_88_to_92_passed})"
    )

    out.rule("[bold cyan]Stage 5/5: Persist Gold Forecast Tables to DuckDB & Export Audit Report")
    t5 = time.perf_counter()
    persisted_counts = _persist_gold_tables_to_duckdb(
        settings,
        recovered_df,
        fcst_with_pi,
        tier1_fcst,
    )
    persist_sec = round(time.perf_counter() - t5, 2)

    table = Table(title="Module 3 Layer 5A — Audited Demand, Reconciliation & Conformal Summary")
    table.add_column("Component", style="bold")
    table.add_column("Naive Textbook Baseline")
    table.add_column("SOTA Upgrade Result")

    table.add_row(
        "Censored Demand (4.83M rows)",
        f"Raw={recovery_summary.total_raw_units:,.1f} | ProRata={recovery_summary.total_naive_prorata_units:,.1f} (fails on {recovery_summary.all_day_stockout_rows:,} 16h stockouts)",
        f"MNAR={recovery_summary.total_mnar_recovered_units:,.1f} (+{recovery_summary.mnar_uplift_pct_overall:.2f}% overall, +{recovery_summary.mnar_uplift_pct_on_censored_days:.2f}% censored)",
    )
    table.add_row(
        "Hierarchy Coherence (7 levels)",
        f"Max gap = {rec_audit.unreconciled_max_coherence_gap:,.2f} units (50K dense MinT = {rec_audit.full_50k_dense_cov_would_be_mb:,.0f} MB OOM)",
        f"Max error = {rec_audit.reconciled_max_coherence_error_all_7_levels:.2e} (< 1e-6 gate) in {rec_audit.tier1_dense_cov_mb} MB cov",
    )
    table.add_row(
        "7-Day Holdout Accuracy (WAPE)",
        f"SeasonalNaive: City-SKU={rec_audit.eval_wape_naive_seasonal_city_product * 100:.2f}% | Store-SKU={rec_audit.eval_wape_naive_seasonal_store_sku * 100:.2f}%",
        f"Two-Tier SOTA: City-SKU={rec_audit.eval_wape_sota_reconciled_city_product * 100:.2f}% | Store-SKU={rec_audit.eval_wape_sota_reconciled_store_sku * 100:.2f}%",
    )
    table.add_row(
        "90% Prediction Interval (Eval)",
        f"Parametric Gaussian: {conf_summary.naive_gaussian_empirical_coverage * 100:.2f}% coverage",
        f"Mondrian MAPIE: {conf_summary.mapie_conformal_empirical_coverage * 100:.2f}% coverage (gate 88-92%={conf_summary.coverage_gate_88_to_92_passed})",
    )
    out.print(table)

    total_sec = round(time.perf_counter() - t_total0, 2)
    report: dict[str, Any] = {
        "module": "mod-03-demand-conformal-reconciliation",
        "generated_utc": datetime.now(UTC).isoformat(),
        "total_elapsed_seconds": total_sec,
        "stage_timings_seconds": {
            "mnar_recovery": rec_sec,
            "balanced_panel": panel_sec,
            "two_tier_reconciliation": reconcile_sec,
            "mapie_conformal": conformal_sec,
            "duckdb_persist": persist_sec,
        },
        "mnar_censored_recovery": recovery_summary.to_dict(),
        "mnar_artificial_censoring_validation": artificial_censoring_val,
        "two_tier_reconciliation": rec_audit.to_dict(),
        "mapie_conformal_90": conf_summary.to_dict(),
        "persisted_gold_tables": persisted_counts,
    }

    settings.audits_dir.mkdir(parents=True, exist_ok=True)
    report_path = settings.audits_dir / "mod03_demand_forecasting_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out.print(f"[bold green]Module 3 Complete in {total_sec}s -> {report_path}[/bold green]")
    return report


def main() -> int:
    settings = Settings.from_env()
    run_module3_pipeline(settings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
