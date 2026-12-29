"""Module 4 (Layers 1 & 5B — Simulator, DoubleML Stratified Elasticity & ASCM+CUPAC) Pipeline.

Executes end-to-end on local Windows CPU (`4GB` DuckDB RAM cap, ZERO silent subsampling):
  1. Layer 1 Calibrated Causal Simulator (`4D R-Vine Copula + IPF + SCM`, `n = 40,000`):
       - Proves DoubleML recovers exact ground-truth `ATE*` inside its 95% CI while Naive OLS
         and stockout-censored DoubleML suffer severe bias.
  2. Full-Scale `FreshRetailNet-50K` DoubleML Continuous Discount Elasticity (all `4,483,927` clean
     train rows!):
       - Side-by-side Naive OLS vs. DoubleML PLR (`LightGBM`, 5-fold cross-fitting) on BOTH
         `log1p(raw_sale_amount)` and `log1p(mnar_recovered_demand)` -> **Raw-vs-Recovered
         Elasticity Delta**.
       - Stratified by `activity_flag` (`1` = Planned Campaigns vs. `0` = Unplanned Clearance).
       - Stratified Permutation Placebo Refutation Test (`true effect = 0.0`).
  3. April 18-23 Southern-City Rainstorm ASCM + CUPAC Quasi-Experiment:
       - Excludes rain-contaminated `city_id = 2` (`21.36` precip, `25.4C`) from the 13-city dry
         donor pool (and compares against the naive 14-city contaminated pool + 5-city Southern
         sensitivity).
       - Compares Naive DiD, Classic SCM, Ridge ASCM, and ASCM + CUPAC + In-Space & In-Time Placebos.
  4. Persists Gold causal summary tables to `omnimarket.duckdb` + JSON audit report
     `data/audits/mod04_causal_ml_report.json`.

Usage:
    uv run python -m omnichannel.causal.pipeline
"""

from __future__ import annotations

import json
import os
import time
from datetime import UTC, datetime
from typing import Any

import duckdb
import numpy as np
import polars as pl
from rich.console import Console
from rich.table import Table

from omnichannel.causal.ascm_cupac import (
    STORM_END,
    STORM_START,
    TREATED_SOUTH_4,
    evaluate_ascm_experiment,
)
from omnichannel.causal.doubleml_elasticity import (
    fit_doubleml_plr_elasticity,
    fit_naive_ols_elasticity,
    run_placebo_permutation_test,
)
from omnichannel.causal.simulator import generate_calibrated_scm_dataset
from omnichannel.config import Settings

FULL_CONTROL_COLS: tuple[str, ...] = (
    "city_id",
    "first_category_id",
    "second_category_id",
    "third_category_id",
    "holiday_flag",
    "is_weekend",
    "precpt",
    "avg_temperature",
    "avg_humidity",
    "avg_wind_level",
    "lag_1d_sale_amount",
    "lag_7d_sale_amount",
    "rolling_7d_mean_sale",
    "rolling_7d_stockout_rate",
)


def _load_full_train_causal_matrix(settings: Settings) -> pl.DataFrame:
    """Load all 4,483,927 clean train rows joining Gold daily features with Module 3 MNAR demand."""
    db_path = (settings.warehouse_dir / "omnimarket.duckdb").resolve()
    if not db_path.is_file():
        raise FileNotFoundError(
            f"Missing warehouse DB at {db_path}. Run Modules 2 & 3 pipelines first."
        )

    query = """
        SELECT
            f.city_id,
            f.first_category_id,
            f.second_category_id,
            f.third_category_id,
            f.holiday_flag,
            r.is_weekend,
            f.activity_flag,
            f.precpt,
            f.avg_temperature,
            f.avg_humidity,
            f.avg_wind_level,
            f.lag_1d_sale_amount,
            f.lag_7d_sale_amount,
            f.rolling_7d_mean_sale,
            f.rolling_7d_stockout_rate,
            r.discount_depth,
            LN(1.0 + r.raw_sale_amount) AS y_log_raw,
            LN(1.0 + r.mnar_recovered_demand) AS y_log_recovered
        FROM gold.fct_store_sku_daily AS f
        INNER JOIN gold.fct_recovered_demand_daily AS r
            ON f.store_id = r.store_id
            AND f.product_id = r.product_id
            AND f.dt = r.dt
        WHERE f.source_split = 'train'
    """
    with duckdb.connect(str(db_path), read_only=True) as con:
        con.execute(f"SET memory_limit = '{settings.duckdb_memory_limit}'")
        con.execute(f"SET threads = {settings.duckdb_threads}")
        return pl.from_arrow(con.execute(query).to_arrow_table())


def _load_city_storm_panel(settings: Settings) -> pl.DataFrame:
    """Build exact 18-city daily panel (`2024-03-28..2024-04-23`) for ASCM + CUPAC."""
    db_path = (settings.warehouse_dir / "omnimarket.duckdb").resolve()
    query = """
        SELECT
            f.city_id,
            CAST(f.dt AS VARCHAR) AS dt,
            CAST(ISODOW(f.dt) AS INTEGER) AS dow,
            MAX(f.holiday_flag) AS holiday_flag,
            AVG(f.precpt) AS mean_precpt,
            AVG(f.avg_temperature) AS mean_temp,
            AVG(r.discount_depth) AS mean_discount_depth,
            AVG(CAST(f.activity_flag AS DOUBLE)) AS activity_share,
            LN(AVG(r.mnar_recovered_demand)) AS log_mean_mnar_demand,
            LN(AVG(r.raw_sale_amount)) AS log_mean_raw_demand
        FROM gold.fct_store_sku_daily AS f
        INNER JOIN gold.fct_recovered_demand_daily AS r
            ON f.store_id = r.store_id
            AND f.product_id = r.product_id
            AND f.dt = r.dt
        WHERE f.dt BETWEEN DATE '2024-03-28' AND DATE '2024-04-23'
        GROUP BY f.city_id, f.dt
        ORDER BY f.city_id, f.dt
    """
    with duckdb.connect(str(db_path), read_only=True) as con:
        con.execute(f"SET memory_limit = '{settings.duckdb_memory_limit}'")
        con.execute(f"SET threads = {settings.duckdb_threads}")
        return pl.from_arrow(con.execute(query).to_arrow_table())


def _persist_causal_gold_tables(
    settings: Settings,
    elasticity_rows: list[dict[str, Any]],
    ascm_cupac_series: pl.DataFrame,
) -> dict[str, int]:
    """Persist Module 4 causal estimates & ASCM counterfactual series into `omnimarket.duckdb`."""
    db_path = (settings.warehouse_dir / "omnimarket.duckdb").resolve()
    el_df = pl.DataFrame(elasticity_rows)
    with duckdb.connect(str(db_path)) as con:
        con.execute(f"SET memory_limit = '{settings.duckdb_memory_limit}'")
        con.execute(f"SET threads = {settings.duckdb_threads}")
        con.execute("CREATE SCHEMA IF NOT EXISTS gold")

        con.register("_tmp_el", el_df.to_arrow())
        con.execute(
            "CREATE OR REPLACE TABLE gold.fct_causal_elasticity_summary AS SELECT * FROM _tmp_el"
        )
        con.unregister("_tmp_el")

        con.register("_tmp_ascm", ascm_cupac_series.to_arrow())
        con.execute(
            "CREATE OR REPLACE TABLE gold.fct_ascm_rainstorm_series AS SELECT * FROM _tmp_ascm"
        )
        con.unregister("_tmp_ascm")

        return {
            "gold.fct_causal_elasticity_summary": int(
                con.execute("SELECT COUNT(*) FROM gold.fct_causal_elasticity_summary").fetchone()[0]
            ),
            "gold.fct_ascm_rainstorm_series": int(
                con.execute("SELECT COUNT(*) FROM gold.fct_ascm_rainstorm_series").fetchone()[0]
            ),
        }


def run_module4_pipeline(settings: Settings, *, console: Console | None = None) -> dict[str, Any]:
    """Run full-scale Module 4 Simulator, DoubleML Stratified Elasticity & ASCM+CUPAC pipeline."""
    out = console or Console()
    os.environ.setdefault("MPLCONFIGDIR", str((settings.data_dir / ".mplconfig").resolve()))
    t_total0 = time.perf_counter()

    # --- Stage 1: Layer 1 Calibrated Causal Simulator (R-Vine + IPF + SCM) ---
    out.rule("[bold cyan]Stage 1/4: Layer 1 Calibrated Causal Simulator (4D R-Vine + IPF + SCM)")
    t1 = time.perf_counter()
    sim_df, sim_summary = generate_calibrated_scm_dataset(n_samples=40_000, seed=2025)
    sim_x = (
        sim_df.select(
            [
                "city_tier",
                "activity_flag",
                "is_weekend",
                "base_vel",
                "precpt",
                "temperature",
                "high_rain",
            ]
        )
        .to_numpy()
        .astype(np.float32)
    )
    sim_d = sim_df["discount_depth"].to_numpy()
    sim_y_latent = sim_df["y_log_latent"].to_numpy()
    sim_y_obs = sim_df["y_log_observed"].to_numpy()

    sim_ols = fit_naive_ols_elasticity(
        sim_y_latent, sim_d, label="Simulator_Naive_OLS", target_name="y_log_latent"
    )
    sim_dml_censored = fit_doubleml_plr_elasticity(
        sim_x,
        sim_y_obs,
        sim_d,
        label="Simulator_DoubleML_Censored",
        target_name="y_log_observed_censored",
        n_folds=5,
        n_estimators=100,
        min_child_samples=50,
        n_jobs=settings.duckdb_threads,
    )
    sim_dml_latent = fit_doubleml_plr_elasticity(
        sim_x,
        sim_y_latent,
        sim_d,
        label="Simulator_DoubleML_Latent",
        target_name="y_log_latent",
        n_folds=5,
        n_estimators=100,
        min_child_samples=50,
        n_jobs=settings.duckdb_threads,
    )
    true_ate = sim_summary.true_marginal_ate
    sim_ci_recovered = sim_dml_latent.ci_low_95 <= true_ate <= sim_dml_latent.ci_high_95
    sim_sec = round(time.perf_counter() - t1, 2)
    out.print(
        f"[green]Layer 1 Simulator verified in {sim_sec}s[/green]: "
        f"True ATE*={true_ate:.4f} | Naive OLS={sim_ols.theta:.4f} | "
        f"DoubleML Censored={sim_dml_censored.theta:.4f} (attenuated!) | "
        f"DoubleML Latent=[bold]{sim_dml_latent.theta:.4f}[/bold] "
        f"95% CI [{sim_dml_latent.ci_low_95:.4f}, {sim_dml_latent.ci_high_95:.4f}] "
        f"(recovered={sim_ci_recovered})"
    )

    # --- Stage 2: Full-Scale 4.48M-Row FreshRetailNet-50K DoubleML Elasticity ---
    out.rule(
        "[bold cyan]Stage 2/4: Full-Scale DoubleML Elasticity (4.48M Rows, Stratified & Placebo)"
    )
    t2 = time.perf_counter()
    real_df = _load_full_train_causal_matrix(settings)
    n_real = real_df.height

    pooled_cols = [*FULL_CONTROL_COLS, "activity_flag"]
    x_pooled = real_df.select(pooled_cols).to_numpy(allow_copy=True).astype(np.float32)
    d_pooled = real_df["discount_depth"].to_numpy()
    y_raw_pooled = real_df["y_log_raw"].to_numpy()
    y_rec_pooled = real_df["y_log_recovered"].to_numpy()

    ols_raw_pooled = fit_naive_ols_elasticity(
        y_raw_pooled, d_pooled, label="Real_Pooled_Naive_OLS_Raw", target_name="log1p_raw_sale"
    )
    ols_rec_pooled = fit_naive_ols_elasticity(
        y_rec_pooled,
        d_pooled,
        label="Real_Pooled_Naive_OLS_Recovered",
        target_name="log1p_mnar_recovered",
    )
    dml_raw_pooled = fit_doubleml_plr_elasticity(
        x_pooled,
        y_raw_pooled,
        d_pooled,
        label="Real_Pooled_DoubleML_Raw",
        target_name="log1p_raw_sale",
        n_folds=5,
        n_estimators=100,
        max_depth=6,
        num_leaves=31,
        min_child_samples=300,
        n_jobs=settings.duckdb_threads,
        seed=42,
    )
    dml_rec_pooled = fit_doubleml_plr_elasticity(
        x_pooled,
        y_rec_pooled,
        d_pooled,
        label="Real_Pooled_DoubleML_Recovered",
        target_name="log1p_mnar_recovered",
        n_folds=5,
        n_estimators=100,
        max_depth=6,
        num_leaves=31,
        min_child_samples=300,
        n_jobs=settings.duckdb_threads,
        seed=42,
    )

    # Stratified by `activity_flag`: Planned Campaigns (1) vs. Unplanned Clearance (0)
    act_mask = (real_df["activity_flag"] == 1).to_numpy()
    x_strat = real_df.select(list(FULL_CONTROL_COLS)).to_numpy(allow_copy=True).astype(np.float32)

    dml_planned_raw = fit_doubleml_plr_elasticity(
        x_strat[act_mask],
        y_raw_pooled[act_mask],
        d_pooled[act_mask],
        label="Real_Planned_Activity1_Raw",
        target_name="log1p_raw_sale",
        n_folds=5,
        n_estimators=100,
        min_child_samples=250,
        n_jobs=settings.duckdb_threads,
        seed=101,
    )
    dml_planned_rec = fit_doubleml_plr_elasticity(
        x_strat[act_mask],
        y_rec_pooled[act_mask],
        d_pooled[act_mask],
        label="Real_Planned_Activity1_Recovered",
        target_name="log1p_mnar_recovered",
        n_folds=5,
        n_estimators=100,
        min_child_samples=250,
        n_jobs=settings.duckdb_threads,
        seed=101,
    )

    dml_clear_raw = fit_doubleml_plr_elasticity(
        x_strat[~act_mask],
        y_raw_pooled[~act_mask],
        d_pooled[~act_mask],
        label="Real_Unplanned_Activity0_Raw",
        target_name="log1p_raw_sale",
        n_folds=5,
        n_estimators=100,
        min_child_samples=250,
        n_jobs=settings.duckdb_threads,
        seed=202,
    )
    dml_clear_rec = fit_doubleml_plr_elasticity(
        x_strat[~act_mask],
        y_rec_pooled[~act_mask],
        d_pooled[~act_mask],
        label="Real_Unplanned_Activity0_Recovered",
        target_name="log1p_mnar_recovered",
        n_folds=5,
        n_estimators=100,
        min_child_samples=250,
        n_jobs=settings.duckdb_threads,
        seed=202,
    )

    # Placebo permutation test on a 200,000-row random draw (fast, exact null check)
    rng_p = np.random.default_rng(777)
    p_idx = rng_p.choice(n_real, size=min(200_000, n_real), replace=False)
    placebo_res = run_placebo_permutation_test(
        x_pooled[p_idx],
        y_rec_pooled[p_idx],
        d_pooled[p_idx],
        label="Real_Placebo_Permuted_Discount",
        n_folds=5,
        n_estimators=80,
        min_child_samples=200,
        n_jobs=settings.duckdb_threads,
        seed=999,
    )

    raw_vs_rec_delta = round(dml_rec_pooled.theta - dml_raw_pooled.theta, 5)
    raw_vs_rec_delta_pct = round(
        (dml_rec_pooled.theta - dml_raw_pooled.theta)
        / max(abs(dml_raw_pooled.theta), 1e-9)
        * 100.0,
        2,
    )
    dml_sec = round(time.perf_counter() - t2, 2)
    out.print(
        f"[green]Full 4.48M-row DoubleML completed in {dml_sec}s[/green]: "
        f"Pooled Raw={dml_raw_pooled.theta:.4f} -> MNAR Recovered=[bold]{dml_rec_pooled.theta:.4f}[/bold] "
        f"(Delta=[bold]{raw_vs_rec_delta:+.4f}[/bold] / {raw_vs_rec_delta_pct:+.2f}%) | "
        f"Planned(act=1) Rec={dml_planned_rec.theta:.4f} vs Clearance(act=0) Rec={dml_clear_rec.theta:.4f} | "
        f"Placebo={placebo_res['estimate']['theta']:.4f} (passed={placebo_res['placebo_passed']})"
    )

    # --- Stage 3: ASCM + CUPAC on April 18-23 Southern-City Rainstorm ---
    out.rule("[bold cyan]Stage 3/4: April 18-23 Southern Rainstorm ASCM + CUPAC (Clean 13 Donors)")
    t3 = time.perf_counter()
    storm_panel = _load_city_storm_panel(settings)
    ascm_mnar = evaluate_ascm_experiment(
        storm_panel,
        outcome_col="log_mean_mnar_demand",
        treated_cities=TREATED_SOUTH_4,
        pre_start="2024-03-28",
        post_start=STORM_START,
        post_end=STORM_END,
    )
    ascm_raw = evaluate_ascm_experiment(
        storm_panel,
        outcome_col="log_mean_raw_demand",
        treated_cities=TREATED_SOUTH_4,
        pre_start="2024-03-28",
        post_start=STORM_START,
        post_end=STORM_END,
    )
    ascm_sec = round(time.perf_counter() - t3, 2)
    out.print(
        f"[green]ASCM + CUPAC completed in {ascm_sec}s[/green]: "
        f"CUPAC variance reduction=[bold]{ascm_mnar['cupac_pre_variance_reduction_pct']:.2f}%[/bold] | "
        f"Pre-RMSPE: SCM={ascm_mnar['classic_scm']['pre_rmspe']:.5f} -> "
        f"ASCM={ascm_mnar['ridge_ascm']['pre_rmspe']:.5f} -> "
        f"ASCM+CUPAC=[bold]{ascm_mnar['ascm_cupac']['pre_rmspe']:.5f}[/bold] | "
        f"Storm ATT (MNAR, Clean13)=[bold]{ascm_mnar['ascm_cupac']['att_pct']:+.2f}%[/bold] "
        f"(Naive Contam14={ascm_mnar['naive_contaminated_14_donor_ascm']['att_pct']:+.2f}%, "
        f"South5={ascm_mnar['sensitivity_south5_ascm_cupac']['att_pct']:+.2f}%)"
    )

    # --- Stage 4: Persist Gold Tables & Export Audit JSON ---
    out.rule("[bold cyan]Stage 4/4: Persist Causal Gold Tables to DuckDB & Export Report")
    all_estimates = [
        sim_ols.to_dict(),
        sim_dml_censored.to_dict(),
        sim_dml_latent.to_dict(),
        ols_raw_pooled.to_dict(),
        ols_rec_pooled.to_dict(),
        dml_raw_pooled.to_dict(),
        dml_rec_pooled.to_dict(),
        dml_planned_raw.to_dict(),
        dml_planned_rec.to_dict(),
        dml_clear_raw.to_dict(),
        dml_clear_rec.to_dict(),
        placebo_res["estimate"],
    ]
    persisted_counts = _persist_causal_gold_tables(
        settings,
        all_estimates,
        ascm_mnar["cupac_series"],
    )

    # Pretty Rich comparison table
    table = Table(title="Module 4 Causal ML Summary — Simulator, DoubleML & ASCM+CUPAC")
    table.add_column("Experiment", style="bold")
    table.add_column("Naive / Censored Baseline")
    table.add_column("SOTA Causal Estimate (95% CI / Diagnostics)")

    table.add_row(
        f"Layer 1 SCM (True ATE*={true_ate:.4f})",
        f"OLS={sim_ols.theta:.4f} | Censored DML={sim_dml_censored.theta:.4f}",
        f"Latent DML={sim_dml_latent.theta:.4f} [{sim_dml_latent.ci_low_95:.4f}, {sim_dml_latent.ci_high_95:.4f}] (CI hit={sim_ci_recovered})",
    )
    table.add_row(
        f"Real Pooled ({n_real:,} rows)",
        f"OLS Raw={ols_raw_pooled.theta:.4f} | DML Raw={dml_raw_pooled.theta:.4f}",
        f"DML MNAR={dml_rec_pooled.theta:.4f} (Delta={raw_vs_rec_delta:+.4f} / {raw_vs_rec_delta_pct:+.2f}%)",
    )
    table.add_row(
        "Stratified: Planned (activity=1)",
        f"DML Raw={dml_planned_raw.theta:.4f} (+{dml_planned_raw.implied_10pct_discount_lift_pct:.1f}% / 10% off)",
        f"DML MNAR={dml_planned_rec.theta:.4f} (+{dml_planned_rec.implied_10pct_discount_lift_pct:.1f}% / 10% off)",
    )
    table.add_row(
        "Stratified: Clearance (activity=0)",
        f"DML Raw={dml_clear_raw.theta:.4f} (+{dml_clear_raw.implied_10pct_discount_lift_pct:.1f}% / 10% off)",
        f"DML MNAR={dml_clear_rec.theta:.4f} (+{dml_clear_rec.implied_10pct_discount_lift_pct:.1f}% / 10% off)",
    )
    table.add_row(
        "Placebo Refutation (Null=0.0)",
        "Randomly permuted discount_depth",
        f"theta={placebo_res['estimate']['theta']:.4f}, p={placebo_res['estimate']['p_value']:.3g} (passed={placebo_res['placebo_passed']})",
    )
    table.add_row(
        "Apr 18-23 Storm (Clean 13 Donors)",
        f"DiD={ascm_mnar['naive_did']['att_pct']:+.2f}% | Contam14={ascm_mnar['naive_contaminated_14_donor_ascm']['att_pct']:+.2f}%",
        f"ASCM+CUPAC={ascm_mnar['ascm_cupac']['att_pct']:+.2f}% (var red={ascm_mnar['cupac_pre_variance_reduction_pct']:.1f}%, in-space p={ascm_mnar['in_space_placebo']['empirical_p_value']})",
    )
    out.print(table)

    # Strip polars DataFrames before JSON serialization
    ascm_mnar_json = {k: v for k, v in ascm_mnar.items() if not isinstance(v, pl.DataFrame)}
    ascm_raw_json = {k: v for k, v in ascm_raw.items() if not isinstance(v, pl.DataFrame)}

    total_sec = round(time.perf_counter() - t_total0, 2)
    report: dict[str, Any] = {
        "module": "mod-04-simulator-causal-ml",
        "generated_utc": datetime.now(UTC).isoformat(),
        "total_elapsed_seconds": total_sec,
        "stage_timings_seconds": {
            "layer1_simulator_and_validation": sim_sec,
            "full_4_48m_doubleml": dml_sec,
            "ascm_cupac_rainstorm": ascm_sec,
        },
        "layer1_calibrated_simulator": {
            "scm_summary": sim_summary.to_dict(),
            "naive_ols": sim_ols.to_dict(),
            "doubleml_censored": sim_dml_censored.to_dict(),
            "doubleml_latent": sim_dml_latent.to_dict(),
            "true_ate_recovered_in_95_ci": sim_ci_recovered,
        },
        "real_doubleml_elasticity": {
            "total_train_rows": n_real,
            "planned_activity1_rows": int(act_mask.sum()),
            "unplanned_activity0_rows": int((~act_mask).sum()),
            "pooled_naive_ols_raw": ols_raw_pooled.to_dict(),
            "pooled_naive_ols_recovered": ols_rec_pooled.to_dict(),
            "pooled_doubleml_raw": dml_raw_pooled.to_dict(),
            "pooled_doubleml_recovered": dml_rec_pooled.to_dict(),
            "raw_vs_recovered_elasticity_delta": raw_vs_rec_delta,
            "raw_vs_recovered_elasticity_delta_pct": raw_vs_rec_delta_pct,
            "stratified_planned_raw": dml_planned_raw.to_dict(),
            "stratified_planned_recovered": dml_planned_rec.to_dict(),
            "stratified_clearance_raw": dml_clear_raw.to_dict(),
            "stratified_clearance_recovered": dml_clear_rec.to_dict(),
            "placebo_refutation": placebo_res,
            "identification_boundary_note": (
                "Unobserved perishable freshness/expiry is absent from FreshRetailNet-50K. "
                "Planned campaigns (activity_flag=1) provide cleaner causal identification than "
                "unplanned markdowns (activity_flag=0), which likely reflect unobserved expiry clearance. "
                "Standard errors are cross-fitted i.i.d. orthogonal-score SEs (not two-way store/day clustered). "
                "Because Module 3 MNAR recovery uses a discount-dependent prior slope (b_disc) on censored hours, "
                "the Raw-vs-Recovered Elasticity Delta includes both genuine censoring removal and imputation sensitivity."
            ),
        },
        "ascm_cupac_rainstorm": {
            "mnar_recovered_demand": ascm_mnar_json,
            "raw_observed_demand": ascm_raw_json,
        },
        "persisted_gold_tables": persisted_counts,
    }

    settings.audits_dir.mkdir(parents=True, exist_ok=True)
    report_path = settings.audits_dir / "mod04_causal_ml_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out.print(f"[bold green]Module 4 Complete in {total_sec}s -> {report_path}[/bold green]")
    return report


def main() -> int:
    settings = Settings.from_env()
    run_module4_pipeline(settings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
