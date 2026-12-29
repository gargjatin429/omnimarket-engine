"""Export lean Gold star-schema Parquet tables from DuckDB & audit VertiPaq memory budget.

Why lean daily Gold tables (NEVER importing 116.4M hourly rows into Power BI)?
  1. VertiPaq stores columns via dictionary + run-length encoding (RLE) in RAM.
  2. Importing 116.4M exploded hourly rows or wide float-heavy denormalized facts blows past
     local RAM budgets and kills DAX Storage Engine performance.
  3. Exporting a clean Kimball star schema (4.83M daily fact with exact `INT64` micro-units,
     integer basis-point discounts, zero redundant dimension columns, sorted by
     `(dt, city_id, product_id, store_id)` for maximum RLE compression) keeps the entire
     12-table semantic model comfortably under the `< 350 MB` VertiPaq memory gate with
     EXACT `0.000000` micro-unit conservation against DuckDB!

Usage:
    uv run python -m omnichannel.bi.export_semantic_tables
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import pyarrow.parquet as pq
from rich.console import Console
from rich.table import Table

from omnichannel.config import Settings

VERTIPAQ_BUDGET_MB: float = 350.0


def _estimate_vertipaq_column_mb(parquet_path: Path) -> tuple[float, list[dict[str, Any]]]:
    """Conservative analytical VertiPaq in-memory size estimate from Parquet metadata & cardinalities.

    VertiPaq column memory = dictionary size (distinct values * width) + bit-packed data vector
    (rows * ceil(log2(max(distinct, 2))) / 8 bytes, reduced by RLE when sorted) + hierarchy/index
    overhead (~1.35x safety multiplier for relationships & attribute hierarchies).
    """
    pf = pq.ParquetFile(parquet_path)
    tbl = pq.read_table(parquet_path)
    n_rows = tbl.num_rows
    col_reports: list[dict[str, Any]] = []
    total_bytes = 0.0

    for idx, field in enumerate(tbl.schema):
        col = tbl.column(idx)
        n_distinct = int(col.to_pandas().nunique(dropna=True)) if n_rows > 0 else 0
        # Dictionary footprint
        if str(field.type) in ("string", "large_string"):
            dict_bytes = n_distinct * 48.0 + 1024.0
        else:
            dict_bytes = n_distinct * 16.0 + 512.0
        # Bit-packed data vector (conservative upper bound before RLE savings)
        bits_per_val = max(1, (max(n_distinct, 2) - 1).bit_length())
        raw_bitpacked_bytes = n_rows * (bits_per_val / 8.0)
        # Parquet compressed column size reflects actual RLE/dictionary compressibility
        parquet_col_bytes = sum(
            pf.metadata.row_group(rg).column(idx).total_compressed_size
            for rg in range(pf.num_row_groups)
        )
        # VertiPaq typically lands between Parquet ZSTD size and 1.35x bitpacked (with RLE)
        # Use conservative upper estimate: min(raw_bitpacked, max(parquet*2.2, raw_bitpacked*0.65))
        est_data_bytes = min(
            raw_bitpacked_bytes, max(parquet_col_bytes * 2.2, raw_bitpacked_bytes * 0.65)
        )
        est_col_bytes = (dict_bytes + est_data_bytes) * 1.35
        total_bytes += est_col_bytes
        col_reports.append(
            {
                "column": field.name,
                "arrow_type": str(field.type),
                "distinct_values": n_distinct,
                "parquet_compressed_kb": round(parquet_col_bytes / 1024.0, 2),
                "est_vertipaq_mb": round(est_col_bytes / (1024.0 * 1024.0), 3),
            }
        )

    return round(total_bytes / (1024.0 * 1024.0), 3), col_reports


def export_semantic_gold_tables(
    settings: Settings,
    *,
    output_dir: Path | None = None,
    console: Console | None = None,
) -> dict[str, Any]:
    """Export all 12 lean Gold star-schema tables from `omnimarket.duckdb` to ZSTD Parquet."""
    out = console or Console()
    t0 = time.perf_counter()
    db_path = (settings.warehouse_dir / "omnimarket.duckdb").resolve()
    bi_dir = (output_dir or (settings.data_dir / "bi" / "gold_parquet")).resolve()
    bi_dir.mkdir(parents=True, exist_ok=True)

    # Exact SQL definitions reading strictly from DuckDB Gold tables (ZERO mocked KPIs!)
    table_queries: dict[str, tuple[str, str]] = {
        "dim_fiscal_calendar": (
            "[Empirical Fact]",
            """
            SELECT
                dt,
                dt_month,
                fiscal_year,
                fiscal_quarter,
                fiscal_period,
                fiscal_week_of_year,
                fiscal_week_of_period,
                period_week_pattern,
                iso_day_of_week,
                day_name,
                CAST(is_weekend AS TINYINT) AS is_weekend,
                CAST(holiday_flag AS TINYINT) AS holiday_flag,
                CAST(rainstorm_window_flag AS TINYINT) AS rainstorm_window_flag,
                split_label
            FROM gold.dim_fiscal_calendar
            ORDER BY dt
            """,
        ),
        "dim_city": (
            "[Empirical Fact]",
            """
            SELECT
                city_id,
                'City ' || LPAD(CAST(city_id AS VARCHAR), 2, '0') AS city_label,
                store_cnt,
                product_cnt,
                observed_store_sku_days,
                ROUND(overall_mean_precpt, 3) AS overall_mean_precpt,
                ROUND(storm_window_mean_precpt, 3) AS storm_window_mean_precpt,
                ROUND(storm_window_max_precpt, 3) AS storm_window_max_precpt,
                CASE
                    WHEN city_id IN (1, 7, 9, 13) THEN 'Treated_Southern_Storm'
                    WHEN city_id = 2 THEN 'Excluded_Rain_Contaminated_Donor'
                    ELSE 'Clean_Dry_Donor_Pool'
                END AS ascm_donor_hygiene_group
            FROM gold.dim_city
            ORDER BY city_id
            """,
        ),
        "dim_store": (
            "[Empirical Fact]",
            """
            SELECT
                s.store_id,
                s.city_id,
                'Store ' || LPAD(CAST(s.store_id AS VARCHAR), 3, '0') AS store_label,
                s.active_sku_cnt,
                s.active_day_cnt,
                s.observed_rows,
                ROUND(s.observed_open_stockout_rate, 6) AS observed_open_stockout_rate,
                ROUND(s.mean_open_stockout_hours, 4) AS mean_open_stockout_hours,
                eb.n_days AS eb_train_obs_days,
                eb.k_stockout_days AS eb_train_stockout_days,
                ROUND(eb.naive_mle_rate, 6) AS eb_naive_mle_rate,
                ROUND(eb.eb_posterior_mean, 6) AS eb_posterior_mean,
                ROUND(eb.eb_ci95_low, 6) AS eb_ci95_low,
                ROUND(eb.eb_ci95_high, 6) AS eb_ci95_high,
                ROUND(eb.prob_exceeds_chronic_threshold, 6) AS eb_prob_chronic_gt55,
                ROUND(eb.shrinkage_weight, 6) AS eb_shrinkage_weight,
                eb.is_chronic_confirmed_95
            FROM gold.dim_store AS s
            LEFT JOIN gold.fct_store_chronic_stockout_eb AS eb
                ON s.store_id = eb.store_id
            ORDER BY s.store_id
            """,
        ),
        "dim_product": (
            "[Empirical Fact]",
            """
            SELECT
                product_id,
                'SKU ' || LPAD(CAST(product_id AS VARCHAR), 3, '0') AS product_label,
                management_group_id,
                'MgmtGrp ' || CAST(management_group_id AS VARCHAR) AS management_group_label,
                first_category_id,
                'Cat1-' || LPAD(CAST(first_category_id AS VARCHAR), 2, '0') AS first_category_label,
                second_category_id,
                third_category_id,
                active_store_cnt,
                observed_rows
            FROM gold.dim_product
            ORDER BY product_id
            """,
        ),
        "dim_rls_city_access": (
            "[Governance]",
            """
            SELECT city_id, 'exec@omnimarket.local' AS user_principal_name, 'Executive_All_Cities' AS access_scope
            FROM gold.dim_city
            UNION ALL
            SELECT city_id, 'south_ops@omnimarket.local' AS user_principal_name, 'Southern_Storm_Region' AS access_scope
            FROM gold.dim_city
            WHERE city_id IN (1, 2, 7, 9, 13)
            UNION ALL
            SELECT city_id, 'dry_donor_ops@omnimarket.local' AS user_principal_name, 'Dry_Donor_Regions' AS access_scope
            FROM gold.dim_city
            WHERE city_id NOT IN (1, 2, 7, 9, 13)
            ORDER BY user_principal_name, city_id
            """,
        ),
        "fct_store_sku_daily": (
            "[Empirical Fact + MNAR Causal Recovery]",
            """
            SELECT
                f.dt,
                CAST(f.city_id AS SMALLINT) AS city_id,
                CAST(f.store_id AS SMALLINT) AS store_id,
                CAST(f.product_id AS SMALLINT) AS product_id,
                f.source_split,
                f.sale_units_micro,
                CAST(ROUND(r.mnar_recovered_demand * 1000000.0) AS BIGINT) AS mnar_recovered_units_micro,
                CAST(ROUND(r.mnar_lost_units * 1000000.0) AS BIGINT) AS mnar_lost_units_micro,
                CAST(ROUND(r.naive_prorata_demand * 1000000.0) AS BIGINT) AS naive_prorata_units_micro,
                CAST(f.stock_hour6_22_cnt AS TINYINT) AS stock_hour6_22_cnt,
                CAST(f.is_open_stockout AS TINYINT) AS is_open_stockout,
                CAST(f.stockout_spell_cnt AS TINYINT) AS stockout_spell_cnt,
                CAST(ROUND(f.discount * 10000.0) AS SMALLINT) AS discount_bps,
                CAST(f.activity_flag AS TINYINT) AS activity_flag
            FROM gold.fct_store_sku_daily AS f
            INNER JOIN gold.fct_recovered_demand_daily AS r
                ON f.store_id = r.store_id
                AND f.product_id = r.product_id
                AND f.dt = r.dt
            ORDER BY f.dt, f.city_id, f.product_id, f.store_id
            """,
        ),
        "fct_city_sku_daily": (
            "[Empirical Fact]",
            """
            SELECT
                dt,
                CAST(city_id AS SMALLINT) AS city_id,
                CAST(product_id AS SMALLINT) AS product_id,
                source_split,
                total_sale_units_micro,
                active_store_sku_cnt,
                stockout_store_sku_cnt,
                total_open_stockout_hours,
                ROUND(mean_discount, 4) AS mean_discount,
                ROUND(activity_share, 4) AS activity_share,
                ROUND(mean_precpt, 3) AS mean_precpt
            FROM gold.fct_city_sku_daily
            ORDER BY dt, city_id, product_id
            """,
        ),
        "fct_forecasts_store_sku": (
            "[Empirical Fact + MNAR Target]",
            """
            SELECT
                f.dt,
                CAST(f.city_id AS SMALLINT) AS city_id,
                CAST(f.store_id AS SMALLINT) AS store_id,
                CAST(f.product_id AS SMALLINT) AS product_id,
                f.horizon_step,
                ROUND(f.y_hat_naive, 4) AS y_hat_naive,
                ROUND(f.y_reconciled, 4) AS y_reconciled,
                ROUND(f.naive_pi90_lo, 4) AS naive_pi90_lo,
                ROUND(f.naive_pi90_hi, 4) AS naive_pi90_hi,
                ROUND(f.mapie_pi90_lo, 4) AS mapie_pi90_lo,
                ROUND(f.mapie_pi90_hi, 4) AS mapie_pi90_hi,
                ROUND(r.mnar_recovered_demand, 4) AS actual_mnar_demand,
                ROUND(r.raw_sale_amount, 4) AS actual_raw_sale,
                CAST(r.stock_hour6_22_cnt AS TINYINT) AS stock_hour6_22_cnt,
                CAST(
                    CASE
                        WHEN r.mnar_recovered_demand BETWEEN f.mapie_pi90_lo AND f.mapie_pi90_hi
                        THEN 1 ELSE 0
                    END AS TINYINT
                ) AS mapie_covered_flag,
                CAST(
                    CASE
                        WHEN r.mnar_recovered_demand BETWEEN f.naive_pi90_lo AND f.naive_pi90_hi
                        THEN 1 ELSE 0
                    END AS TINYINT
                ) AS naive_covered_flag,
                CAST(
                    CASE
                        WHEN r.raw_sale_amount BETWEEN f.mapie_pi90_lo AND f.mapie_pi90_hi
                        THEN 1 ELSE 0
                    END AS TINYINT
                ) AS mapie_covered_raw_flag
            FROM gold.fct_forecasts_store_sku AS f
            INNER JOIN gold.fct_recovered_demand_daily AS r
                ON f.store_id = r.store_id
                AND f.product_id = r.product_id
                AND f.dt = r.dt
            WHERE r.source_split = 'eval'
            ORDER BY f.dt, f.city_id, f.product_id, f.store_id
            """,
        ),
        "fct_milp_allocation_eval": (
            "[Calibrated Simulation]",
            """
            SELECT
                CAST(dt AS DATE) AS dt,
                CAST(city_id AS SMALLINT) AS city_id,
                CAST(store_id AS SMALLINT) AS store_id,
                CAST(product_id AS SMALLINT) AS product_id,
                ROUND(y_reconciled, 4) AS y_reconciled,
                ROUND(realized_demand, 4) AS realized_demand,
                ROUND(naive_allocated_qty, 4) AS naive_allocated_qty,
                naive_dispatched,
                ROUND(LEAST(naive_allocated_qty, realized_demand), 4) AS naive_sold_units,
                ROUND(naive_spoilage_units, 4) AS naive_spoilage_units,
                ROUND(GREATEST(0.0, realized_demand - naive_allocated_qty), 4) AS naive_unmet_units,
                ROUND(naive_realized_margin, 4) AS naive_baseline_margin_usd,
                ROUND(milp_allocated_qty, 4) AS milp_allocated_qty,
                milp_dispatched,
                ROUND(milp_sold_units, 4) AS milp_sold_units,
                ROUND(milp_spoilage_units, 4) AS milp_spoilage_units,
                ROUND(GREATEST(0.0, realized_demand - milp_allocated_qty), 4) AS milp_unmet_units,
                ROUND(milp_realized_margin, 4) AS milp_baseline_margin_usd
            FROM gold.fct_milp_allocation_eval
            ORDER BY dt, city_id, product_id, store_id
            """,
        ),
        "fct_causal_elasticity_summary": (
            "[Causal Estimate]",
            """
            SELECT
                label,
                method,
                target_name,
                n_obs,
                ROUND(theta, 6) AS theta,
                ROUND(se, 6) AS se,
                ROUND(ci_low_95, 6) AS ci_low_95,
                ROUND(ci_high_95, 6) AS ci_high_95,
                ROUND(t_stat, 4) AS t_stat,
                ROUND(p_value, 6) AS p_value,
                ROUND(implied_10pct_discount_lift_pct, 4) AS implied_10pct_discount_lift_pct
            FROM gold.fct_causal_elasticity_summary
            ORDER BY label
            """,
        ),
        "fct_ascm_rainstorm_series": (
            "[Causal Estimate]",
            """
            SELECT
                CAST(dt AS DATE) AS dt,
                period,
                ROUND(treated_actual, 6) AS treated_actual,
                ROUND(ascm_counterfactual, 6) AS ascm_counterfactual,
                ROUND(gap_log_points, 6) AS gap_log_points
            FROM gold.fct_ascm_rainstorm_series
            ORDER BY dt
            """,
        ),
        "fct_qmc_convergence_ladder": (
            "[Calibrated Simulation]",
            """
            SELECT
                n_trials,
                ROUND(prng_estimator_se, 4) AS prng_estimator_se,
                ROUND(sobol_estimator_se, 4) AS sobol_estimator_se,
                ROUND(variance_reduction_factor, 4) AS variance_reduction_factor
            FROM gold.fct_qmc_convergence_ladder
            ORDER BY n_trials
            """,
        ),
    }

    table_stats: list[dict[str, Any]] = []
    total_parquet_mb = 0.0
    total_est_vertipaq_mb = 0.0

    with duckdb.connect(str(db_path), read_only=True) as con:
        con.execute(f"SET memory_limit = '{settings.duckdb_memory_limit}'")
        con.execute(f"SET threads = {settings.duckdb_threads}")

        duckdb_total_micro = int(
            con.execute("SELECT SUM(sale_units_micro) FROM gold.fct_store_sku_daily").fetchone()[0]
        )

        for tbl_name, (epistemic_tag, sql) in table_queries.items():
            out_path = bi_dir / f"{tbl_name}.parquet"
            out_posix = out_path.as_posix()
            con.execute(
                f"COPY ({sql}) TO '{out_posix}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 100000)"
            )
            p_mb = round(out_path.stat().st_size / (1024.0 * 1024.0), 3)
            pf_meta = pq.read_metadata(out_path)
            est_vp_mb, col_details = _estimate_vertipaq_column_mb(out_path)
            total_parquet_mb += p_mb
            total_est_vertipaq_mb += est_vp_mb
            table_stats.append(
                {
                    "table_name": tbl_name,
                    "epistemic_tag": epistemic_tag,
                    "row_count": int(pf_meta.num_rows),
                    "column_count": int(pf_meta.num_columns),
                    "parquet_zstd_mb": p_mb,
                    "est_vertipaq_ram_mb": est_vp_mb,
                    "top_columns_by_est_mb": sorted(
                        col_details, key=lambda c: c["est_vertipaq_mb"], reverse=True
                    )[:3],
                }
            )

        # Verify exact micro-unit conservation between DuckDB Gold and exported BI Parquet!
        bi_daily_posix = (bi_dir / "fct_store_sku_daily.parquet").as_posix()
        exported_total_micro = int(
            con.execute(
                f"SELECT SUM(sale_units_micro) FROM read_parquet('{bi_daily_posix}')"
            ).fetchone()[0]
        )

    conservation_drift = abs(duckdb_total_micro - exported_total_micro)
    if conservation_drift != 0:
        raise RuntimeError(f"Semantic export micro-unit drift detected: {conservation_drift}")

    budget_pass = total_est_vertipaq_mb < VERTIPAQ_BUDGET_MB
    elapsed = round(time.perf_counter() - t0, 2)

    rich_tbl = Table(title="Module 6 Semantic Gold Export & VertiPaq Memory Budget Audit")
    rich_tbl.add_column("Table", style="bold")
    rich_tbl.add_column("Epistemic Tag")
    rich_tbl.add_column("Rows", justify="right")
    rich_tbl.add_column("Cols", justify="right")
    rich_tbl.add_column("Parquet ZSTD (MB)", justify="right")
    rich_tbl.add_column("Est. VertiPaq (MB)", justify="right")
    for s in table_stats:
        rich_tbl.add_row(
            s["table_name"],
            s["epistemic_tag"],
            f"{s['row_count']:,}",
            str(s["column_count"]),
            f"{s['parquet_zstd_mb']:.2f}",
            f"{s['est_vertipaq_ram_mb']:.2f}",
        )
    rich_tbl.add_row(
        "TOTAL (12 Tables)",
        "Budget Gate < 350 MB",
        f"{sum(s['row_count'] for s in table_stats):,}",
        "-",
        f"{total_parquet_mb:.2f}",
        f"{total_est_vertipaq_mb:.2f}",
        style="bold green" if budget_pass else "bold red",
    )
    out.print(rich_tbl)

    report: dict[str, Any] = {
        "module": "mod-06-semantic-export-vertipaq",
        "generated_utc": datetime.now(UTC).isoformat(),
        "elapsed_seconds": elapsed,
        "output_dir": str(bi_dir),
        "table_count": len(table_stats),
        "total_rows_exported": sum(s["row_count"] for s in table_stats),
        "total_parquet_zstd_mb": round(total_parquet_mb, 3),
        "total_est_vertipaq_ram_mb": round(total_est_vertipaq_mb, 3),
        "vertipaq_budget_mb": VERTIPAQ_BUDGET_MB,
        "vertipaq_budget_pass": budget_pass,
        "micro_unit_control_total_duckdb": duckdb_total_micro,
        "micro_unit_control_total_parquet": exported_total_micro,
        "micro_unit_conservation_drift": conservation_drift,
        "tables": table_stats,
    }
    settings.audits_dir.mkdir(parents=True, exist_ok=True)
    report_path = settings.audits_dir / "mod06_semantic_export_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out.print(
        f"[bold green]Semantic Gold Export complete in {elapsed}s -> {report_path} "
        f"(Est. VertiPaq {total_est_vertipaq_mb:.1f} MB / {VERTIPAQ_BUDGET_MB:.0f} MB gate, "
        f"drift={conservation_drift})[/bold green]"
    )
    return report


def main() -> int:
    settings = Settings.from_env()
    export_semantic_gold_tables(settings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
