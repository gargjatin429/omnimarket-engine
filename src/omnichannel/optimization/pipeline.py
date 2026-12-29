"""Module 5 (Layer 5C — HiGHS MILP Allocation, Empirical Bayes Shrinkage & Sobol QMC Risk) Pipeline.

Executes end-to-end on local Windows CPU (`4GB` DuckDB RAM cap, ZERO subsampling):
  1. HiGHS MILP Multi-Store Perishable Allocation (`highspy`) across ALL `348,700` clean `eval`
     store-SKU-days (`21,273` `(city_id, product_id, dt)` cohorts) vs. Naive Proportional Rule.
  2. Empirical Bayes Beta-Binomial Shrinkage on BOTH all `898` stores AND all `49,886` store-SKUs
     (train-fitted MMLE -> out-of-sample `eval` MSE benchmark vs. Naive MLE + chronic triage).
  3. 10,000-Trial Scrambled Sobol Quasi-Monte Carlo (QMC) Portfolio Margin Risk Bands (18 correlated
     cities, Student-t shocks, VaR/CVaR 95%) + 24-replicate PRNG vs. Sobol convergence proof.
  4. Persists Gold OR tables to `omnimarket.duckdb` + `data/audits/mod05_or_allocation_qmc_report.json`.

Usage:
    uv run python -m omnichannel.optimization.pipeline
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from typing import Any

import duckdb
import numpy as np
import polars as pl
from rich.console import Console
from rich.table import Table

from omnichannel.config import Settings
from omnichannel.optimization.empirical_bayes import score_empirical_bayes_shrinkage
from omnichannel.optimization.milp_allocation import (
    PerishableEconomics,
    run_milp_sensitivity_grid,
    run_multi_store_milp_allocation,
)
from omnichannel.optimization.sobol_qmc import (
    build_stratified_city_portfolio,
    run_sobol_qmc_margin_risk,
)


def _load_eval_allocation_inputs(settings: Settings) -> pl.DataFrame:
    """Load all 348,700 clean `eval` store-SKU-days with Module 3 reconciled forecasts & MAPIE PIs."""
    db_path = (settings.warehouse_dir / "omnimarket.duckdb").resolve()
    query = """
        SELECT
            f.city_id,
            f.store_id,
            f.first_category_id,
            f.product_id,
            CAST(f.dt AS VARCHAR) AS dt,
            f.y_reconciled,
            f.mapie_pi90_lo,
            f.mapie_pi90_hi,
            r.mnar_recovered_demand AS realized_demand,
            r.raw_sale_amount AS realized_raw_sale
        FROM gold.fct_forecasts_store_sku AS f
        INNER JOIN gold.fct_recovered_demand_daily AS r
            ON f.store_id = r.store_id
            AND f.product_id = r.product_id
            AND f.dt = r.dt
        WHERE r.source_split = 'eval'
        ORDER BY f.city_id, f.product_id, f.dt, f.store_id
    """
    with duckdb.connect(str(db_path), read_only=True) as con:
        con.execute(f"SET memory_limit = '{settings.duckdb_memory_limit}'")
        con.execute(f"SET threads = {settings.duckdb_threads}")
        return pl.from_arrow(con.execute(query).to_arrow_table())


def _load_stockout_counts_for_eb(
    settings: Settings,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Load exact train & eval open-hour stockout counts at Store (`898`) and Store-SKU (`49,886`) grains."""
    db_path = (settings.warehouse_dir / "omnimarket.duckdb").resolve()
    with duckdb.connect(str(db_path), read_only=True) as con:
        con.execute(f"SET memory_limit = '{settings.duckdb_memory_limit}'")
        con.execute(f"SET threads = {settings.duckdb_threads}")

        store_train = pl.from_arrow(
            con.execute(
                """
                SELECT
                    store_id,
                    MIN(city_id) AS city_id,
                    COUNT(*) AS n_days,
                    CAST(SUM(is_open_stockout) AS BIGINT) AS k_stockout_days
                FROM gold.fct_store_sku_daily
                WHERE source_split = 'train'
                GROUP BY store_id
                ORDER BY store_id
                """
            ).to_arrow_table()
        )
        store_eval = pl.from_arrow(
            con.execute(
                """
                SELECT
                    store_id,
                    COUNT(*) AS n_days,
                    CAST(SUM(is_open_stockout) AS BIGINT) AS k_stockout_days
                FROM gold.fct_store_sku_daily
                WHERE source_split = 'eval'
                GROUP BY store_id
                ORDER BY store_id
                """
            ).to_arrow_table()
        )
        sku_train = pl.from_arrow(
            con.execute(
                """
                SELECT
                    store_id,
                    product_id,
                    COUNT(*) AS n_days,
                    CAST(SUM(is_open_stockout) AS BIGINT) AS k_stockout_days
                FROM gold.fct_store_sku_daily
                WHERE source_split = 'train'
                GROUP BY store_id, product_id
                """
            ).to_arrow_table()
        )
        sku_eval = pl.from_arrow(
            con.execute(
                """
                SELECT
                    store_id,
                    product_id,
                    COUNT(*) AS n_days,
                    CAST(SUM(is_open_stockout) AS BIGINT) AS k_stockout_days
                FROM gold.fct_store_sku_daily
                WHERE source_split = 'eval'
                GROUP BY store_id, product_id
                """
            ).to_arrow_table()
        )
    return store_train, store_eval, sku_train, sku_eval


def _estimate_city_demand_correlation_and_cv(settings: Settings) -> tuple[np.ndarray, pl.DataFrame]:
    """Estimate empirical 18x18 city daily demand growth correlation & weekly CV strictly on `train`."""
    db_path = (settings.warehouse_dir / "omnimarket.duckdb").resolve()
    with duckdb.connect(str(db_path), read_only=True) as con:
        con.execute(f"SET memory_limit = '{settings.duckdb_memory_limit}'")
        con.execute(f"SET threads = {settings.duckdb_threads}")
        city_daily = pl.from_arrow(
            con.execute(
                """
                SELECT
                    city_id,
                    dt,
                    SUM(mnar_recovered_demand) AS city_demand
                FROM gold.fct_recovered_demand_daily
                WHERE source_split = 'train'
                GROUP BY city_id, dt
                ORDER BY dt, city_id
                """
            ).to_arrow_table()
        )

    piv = city_daily.pivot(on="city_id", index="dt", values="city_demand").sort("dt")
    city_ids = sorted(int(c) for c in piv.columns if c != "dt")
    mat = np.column_stack([piv[str(c)].to_numpy().astype(np.float64) for c in city_ids])

    # Detrend via 7-day log-return shocks (`log(y_t / y_{t-7})`) to capture true forecast uncertainty correlation
    shocks = np.log(np.maximum(mat[7:], 1e-6) / np.maximum(mat[:-7], 1e-6))
    corr_mat = np.corrcoef(shocks, rowvar=False)
    corr_mat = np.nan_to_num(corr_mat, nan=0.0)
    np.fill_diagonal(corr_mat, 1.0)

    # 7-day portfolio shock CV per city (scaled by 1/sqrt(7) for weekly aggregation of daily shocks,
    # capturing cross-day persistence via rolling 7-day sums!)
    rolling_7d = np.array(
        [mat[i : i + 7].sum(axis=0) for i in range(0, mat.shape[0] - 6, 7)],
        dtype=np.float64,
    )
    weekly_cv = np.std(rolling_7d, axis=0, ddof=1) / np.maximum(np.mean(rolling_7d, axis=0), 1e-6)

    cv_df = pl.DataFrame(
        {
            "city_id": city_ids,
            "demand_cv": weekly_cv.tolist(),
        }
    )
    return corr_mat, cv_df


def _persist_or_gold_tables(
    settings: Settings,
    milp_alloc_df: pl.DataFrame,
    store_eb_df: pl.DataFrame,
    qmc_ladder: list[dict[str, Any]],
) -> dict[str, int]:
    """Persist Module 5 Gold OR & Risk tables into `omnimarket.duckdb` (`4GB` RAM cap)."""
    db_path = (settings.warehouse_dir / "omnimarket.duckdb").resolve()
    ladder_df = pl.DataFrame(qmc_ladder)

    with duckdb.connect(str(db_path)) as con:
        con.execute(f"SET memory_limit = '{settings.duckdb_memory_limit}'")
        con.execute(f"SET threads = {settings.duckdb_threads}")
        con.execute("CREATE SCHEMA IF NOT EXISTS gold")

        con.register("_tmp_milp", milp_alloc_df.to_arrow())
        con.execute(
            "CREATE OR REPLACE TABLE gold.fct_milp_allocation_eval AS SELECT * FROM _tmp_milp"
        )
        con.unregister("_tmp_milp")

        con.register("_tmp_eb", store_eb_df.to_arrow())
        con.execute(
            "CREATE OR REPLACE TABLE gold.fct_store_chronic_stockout_eb AS SELECT * FROM _tmp_eb"
        )
        con.unregister("_tmp_eb")

        con.register("_tmp_qmc", ladder_df.to_arrow())
        con.execute(
            "CREATE OR REPLACE TABLE gold.fct_qmc_convergence_ladder AS SELECT * FROM _tmp_qmc"
        )
        con.unregister("_tmp_qmc")

        return {
            "gold.fct_milp_allocation_eval": int(
                con.execute("SELECT COUNT(*) FROM gold.fct_milp_allocation_eval").fetchone()[0]
            ),
            "gold.fct_store_chronic_stockout_eb": int(
                con.execute("SELECT COUNT(*) FROM gold.fct_store_chronic_stockout_eb").fetchone()[0]
            ),
            "gold.fct_qmc_convergence_ladder": int(
                con.execute("SELECT COUNT(*) FROM gold.fct_qmc_convergence_ladder").fetchone()[0]
            ),
        }


def run_module5_pipeline(settings: Settings, *, console: Console | None = None) -> dict[str, Any]:
    """Run full-scale Module 5 HiGHS MILP, Empirical Bayes Shrinkage & 10K Sobol QMC pipeline."""
    out = console or Console()
    t_total0 = time.perf_counter()
    econ = PerishableEconomics()

    # --- Stage 1: HiGHS MILP Multi-Store Perishable Allocation (All 348,700 Eval Store-SKU-Days) ---
    out.rule(
        "[bold cyan]Stage 1/4: HiGHS MILP Perishable Allocation (All 348,700 Eval Rows / 21K+ Cohorts)"
    )
    t1 = time.perf_counter()
    eval_inputs = _load_eval_allocation_inputs(settings)
    milp_alloc_df, milp_summary = run_multi_store_milp_allocation(eval_inputs, econ=econ)
    milp_sec = round(time.perf_counter() - t1, 2)
    t1b = time.perf_counter()
    milp_sensitivity_grid = run_milp_sensitivity_grid(
        eval_inputs,
        drop_costs=(1.50, 2.50, 3.20),
        pack_sizes=(0.50, 1.00),
        primary_summary=milp_summary,
        time_limit=0.4,
    )
    sens_sec = round(time.perf_counter() - t1b, 2)
    out.print(
        f"[green]HiGHS MILP solved {milp_summary['cohorts_solved']:,} cohorts in {milp_sec}s[/green] "
        f"(Optimal={milp_summary['highs_optimal_rate_pct']}%, fallbacks={milp_summary['highs_incumbent_fallback_cohorts']}, "
        f"budget violations={milp_summary['budget_constraint_violations']}): "
        f"Naive Margin=${milp_summary['naive_proportional']['realized_contribution_margin_sim_usd']:,.2f} -> "
        f"MILP Margin=[bold]${milp_summary['highs_milp']['realized_contribution_margin_sim_usd']:,.2f}[/bold] "
        f"([bold]{milp_summary['milp_vs_naive_margin_gain_sim_usd']:+,.2f} USD / {milp_summary['milp_vs_naive_margin_gain_pct']:+.2f}%[/bold], "
        f"dispatches avoided={milp_summary['dispatches_avoided']:,}, spoilage saved={milp_summary['spoilage_units_saved']:+,.1f} units) | "
        f"6-point sensitivity grid completed in {sens_sec}s"
    )

    # --- Stage 2: Empirical Bayes Beta-Binomial Shrinkage (898 Stores + 49,886 Store-SKUs) ---
    out.rule(
        "[bold cyan]Stage 2/4: Empirical Bayes Beta-Binomial Shrinkage (898 Stores & 49,886 Store-SKUs)"
    )
    t2 = time.perf_counter()
    store_tr, store_ev, sku_tr, sku_ev = _load_stockout_counts_for_eb(settings)
    store_eb_df, store_eb_summary = score_empirical_bayes_shrinkage(
        store_tr,
        entity_cols=["store_id"],
        eval_counts_df=store_ev,
        chronic_threshold=0.55,
    )
    _, sku_eb_summary = score_empirical_bayes_shrinkage(
        sku_tr,
        entity_cols=["store_id", "product_id"],
        eval_counts_df=sku_ev,
        chronic_threshold=0.65,
    )
    eb_sec = round(time.perf_counter() - t2, 2)
    out.print(
        f"[green]Empirical Bayes completed in {eb_sec}s[/green]: "
        f"Store prior Beta({store_eb_summary['prior']['alpha_0']}, {store_eb_summary['prior']['beta_0']}), "
        f"confirmed chronic stores (>55% @ 95% prob)=[bold]{store_eb_summary['confirmed_chronic_entities_95pct']}[/bold]/898 | "
        f"Store-SKU OOS MSE lift vs Naive MLE: [bold]+{sku_eb_summary['out_of_sample_validation']['oos_mse_improvement_pct']:.2f}%[/bold] "
        f"(sparse Q25: +{sku_eb_summary['out_of_sample_validation']['sparse_q25_mse_improvement_pct']:.2f}%)"
    )

    # --- Stage 3: 16,384-Trial (2^14) Scrambled Sobol QMC Portfolio Margin Risk & Convergence Proof ---
    out.rule(
        "[bold cyan]Stage 3/4: 16,384-Trial (2^14) Sobol QMC Margin Risk Bands & Convergence Proof"
    )
    t3 = time.perf_counter()
    corr_mat, city_cv_df = _estimate_city_demand_correlation_and_cv(settings)
    city_portfolio = (
        milp_alloc_df.group_by("city_id")
        .agg(
            naive_alloc_qty=pl.col("naive_allocated_qty").sum(),
            naive_dispatches=pl.col("naive_dispatched").sum(),
            milp_alloc_qty=pl.col("milp_allocated_qty").sum(),
            milp_dispatches=pl.col("milp_dispatched").sum(),
            expected_demand=pl.col("y_reconciled").sum(),
        )
        .join(city_cv_df, on="city_id", how="inner")
        .sort("city_id")
    )
    naive_strata, milp_strata, disp_totals = build_stratified_city_portfolio(
        milp_alloc_df, city_cv_df, n_ratio_bins=25
    )
    qmc_report = run_sobol_qmc_margin_risk(
        city_portfolio,
        corr_mat,
        econ,
        n_trials=16_384,
        convergence_replicates=24,
        seed=42,
        naive_strata_df=naive_strata,
        milp_strata_df=milp_strata,
        dispatch_totals=disp_totals,
    )
    qmc_sec = round(time.perf_counter() - t3, 2)
    conv = qmc_report["convergence_proof"]
    out.print(
        f"[green]16,384-Trial Sobol QMC completed in {qmc_sec}s[/green]: "
        f"MILP Expected 7d Margin=${qmc_report['highs_milp_risk_bands']['expected_margin_sim_usd']:,.0f} "
        f"(VaR95=${qmc_report['highs_milp_risk_bands']['p05_var95_sim_usd']:,.0f}, "
        f"CVaR95=${qmc_report['highs_milp_risk_bands']['cvar95_expected_shortfall_sim_usd']:,.0f}) | "
        f"P(MILP > Naive)=[bold]{qmc_report['prob_milp_beats_naive_pct']:.2f}%[/bold] | "
        f"Sobol vs PRNG variance reduction @ 8,192=[bold]{conv['variance_reduction_at_8192']:.1f}x[/bold] "
        f"(slope {conv['sobol_loglog_convergence_rate']:.3f} vs {conv['prng_loglog_convergence_rate']:.3f})"
    )

    # --- Stage 4: Persist Gold OR Tables & Export Audited JSON ---
    out.rule("[bold cyan]Stage 4/4: Persist Gold OR & Risk Tables to DuckDB & Export Report")
    persisted = _persist_or_gold_tables(
        settings,
        milp_alloc_df,
        store_eb_df,
        conv["ladder"],
    )

    table = Table(title="Module 5 Layer 5C — HiGHS MILP, Empirical Bayes & Sobol QMC Summary")
    table.add_column("Component", style="bold")
    table.add_column("Naive Baseline")
    table.add_column("SOTA OR / Risk Result")

    table.add_row(
        "Perishable Allocation [Calibrated Sim]",
        f"Proportional: ${milp_summary['naive_proportional']['realized_contribution_margin_sim_usd']:,.0f} "
        f"(spoilage {milp_summary['naive_proportional']['realized_spoilage_rate_pct']}%, "
        f"{milp_summary['naive_proportional']['total_dispatches']:,} drops)",
        f"HiGHS MILP ({milp_summary['highs_optimal_rate_pct']}% Opt): "
        f"${milp_summary['highs_milp']['realized_contribution_margin_sim_usd']:,.0f} "
        f"({milp_summary['milp_vs_naive_margin_gain_sim_usd']:+,.0f} USD / {milp_summary['milp_vs_naive_margin_gain_pct']:+.1f}%, "
        f"spoilage {milp_summary['highs_milp']['realized_spoilage_rate_pct']}%)",
    )
    table.add_row(
        "Chronic Stockout Shrinkage [Empirical]",
        f"Store-SKU Naive MLE OOS MSE = {sku_eb_summary['out_of_sample_validation']['oos_weighted_mse_naive_mle']:.5f}",
        f"Beta-Binomial EB OOS MSE = {sku_eb_summary['out_of_sample_validation']['oos_weighted_mse_empirical_bayes']:.5f} "
        f"(+{sku_eb_summary['out_of_sample_validation']['oos_mse_improvement_pct']:.2f}% lift; "
        f"{store_eb_summary['confirmed_chronic_entities_95pct']} chronic stores @ 95%)",
    )
    table.add_row(
        "10K Sobol QMC Risk [Calibrated Sim]",
        f"PRNG MC SE @ 8192 = ${conv['ladder'][-1]['prng_estimator_se']:,.1f} "
        f"(slope -{conv['prng_loglog_convergence_rate']:.2f})",
        f"Sobol QMC SE @ 8192 = ${conv['ladder'][-1]['sobol_estimator_se']:,.1f} "
        f"({conv['variance_reduction_at_8192']:.1f}x var reduction; P(MILP>Naive)={qmc_report['prob_milp_beats_naive_pct']:.1f}%)",
    )
    out.print(table)

    top_chronic_stores = store_eb_df.head(10).to_dicts()
    total_sec = round(time.perf_counter() - t_total0, 2)
    report: dict[str, Any] = {
        "module": "mod-05-or-allocation-qmc",
        "generated_utc": datetime.now(UTC).isoformat(),
        "total_elapsed_seconds": total_sec,
        "stage_timings_seconds": {
            "highs_milp_allocation": milp_sec,
            "highs_milp_sensitivity_grid": sens_sec,
            "empirical_bayes_shrinkage": eb_sec,
            "sobol_qmc_risk": qmc_sec,
        },
        "milp_allocation": milp_summary,
        "milp_sensitivity_grid": milp_sensitivity_grid,
        "empirical_bayes_stores": store_eb_summary,
        "empirical_bayes_store_skus": sku_eb_summary,
        "top_10_chronic_stockout_stores": top_chronic_stores,
        "sobol_qmc_margin_risk": qmc_report,
        "persisted_gold_tables": persisted,
    }

    settings.audits_dir.mkdir(parents=True, exist_ok=True)
    report_path = settings.audits_dir / "mod05_or_allocation_qmc_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out.print(f"[bold green]Module 5 Complete in {total_sec}s -> {report_path}[/bold green]")
    return report


def main() -> int:
    settings = Settings.from_env()
    run_module5_pipeline(settings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
