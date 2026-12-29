"""Dual Temporal Leakage Verification: Static SQLGlot AST Guard + Empirical Counterfactual Proof.

Ensures zero future dates leak into predictive features:
1. Static AST Guard (`audit_sql_models_for_temporal_leakage`): parses every SQLMesh `.sql` file
   with `sqlglot` (DuckDB dialect) and forbids `LEAD(...)` calls and window frames extending into
   future rows (`FOLLOWING` other than `0 FOLLOWING`).
2. Empirical Counterfactual Perturbation (`run_counterfactual_leakage_proof`): runs the real
   SQLMesh warehouse on a multi-day dataset TWICE—Baseline vs. Perturbed (multiplying future day
   `T+1` sales by `1,000x`!)—and asserts EVERY feature at day `T` changes by **exact `0.0`**.
"""

from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import duckdb
import polars as pl
import sqlglot
from sqlglot import exp
from sqlmesh.core.context import Context

from omnichannel.warehouse.stage_bronze import stage_polars_to_duckdb_bronze

_MODEL_HEADER_RE = re.compile(r"^\s*MODEL\s*\(.*?\)\s*;\s*", flags=re.IGNORECASE | re.DOTALL)


def strip_sqlmesh_header(sql_text: str) -> str:
    """Remove leading SQLMesh `MODEL (...);` declaration so standard SQL parsers see pure SQL."""
    return _MODEL_HEADER_RE.sub("", sql_text, count=1).strip()


@dataclass(frozen=True, slots=True)
class StaticLeakageAuditResult:
    files_scanned: int
    violations: list[str]
    passed: bool


def audit_sql_models_for_temporal_leakage(models_dir: Path) -> StaticLeakageAuditResult:
    """Parse every SQL model in `models_dir` with `sqlglot` and reject future-looking constructs."""
    sql_files = sorted(models_dir.rglob("*.sql"))
    violations: list[str] = []

    for sql_file in sql_files:
        body = strip_sqlmesh_header(sql_file.read_text(encoding="utf-8"))
        expressions = sqlglot.parse(body, read="duckdb")
        for ast in expressions:
            if ast is None:
                continue
            for lead_node in ast.find_all(exp.Lead):
                violations.append(
                    f"{sql_file.name}: forbidden future lookahead LEAD() -> {lead_node.sql('duckdb')}"
                )
            for frame_node in ast.find_all(exp.WindowSpec):
                end_side = frame_node.args.get("end_side")
                end_val = frame_node.args.get("end")
                if (
                    end_side
                    and str(end_side).upper() == "FOLLOWING"
                    and str(end_val).strip() != "0"
                ):
                    violations.append(
                        f"{sql_file.name}: forbidden future window FOLLOWING -> {frame_node.sql('duckdb')}"
                    )

    return StaticLeakageAuditResult(
        files_scanned=len(sql_files),
        violations=violations,
        passed=len(violations) == 0 and len(sql_files) > 0,
    )


def run_counterfactual_leakage_proof(
    warehouse_dir: Path,
    baseline_daily_df: pl.DataFrame,
    work_dir: Path,
    *,
    cutoff_dt: str,
) -> dict[str, Any]:
    """Prove zero empirical future leakage by perturbing `dt > cutoff_dt` by 1,000x and re-running SQLMesh."""
    perturbed_df = baseline_daily_df.with_columns(
        pl.when(pl.col("dt") > cutoff_dt)
        .then(pl.col("sale_amount") * 1000.0 + 999.0)
        .otherwise(pl.col("sale_amount"))
        .alias("sale_amount"),
        pl.when(pl.col("dt") > cutoff_dt)
        .then(pl.lit(16, dtype=pl.Int64))
        .otherwise(pl.col("stock_hour6_22_cnt"))
        .alias("stock_hour6_22_cnt"),
        pl.when(pl.col("dt") > cutoff_dt)
        .then(pl.lit([0] * 6 + [1] * 16 + [0, 0], dtype=pl.List(pl.Int8)))
        .otherwise(pl.col("hours_stock_status").cast(pl.List(pl.Int8)))
        .alias("hours_stock_status"),
    )

    feature_cols = [
        "store_id",
        "product_id",
        "dt",
        "sale_amount",
        "lag_1d_sale_amount",
        "lag_7d_sale_amount",
        "rolling_7d_mean_sale",
        "rolling_7d_stockout_rate",
        "stockout_spell_cnt",
        "max_stockout_spell_hours",
    ]

    def _run_case(name: str, df: pl.DataFrame) -> pl.DataFrame:
        db_path = (work_dir / f"{name}.duckdb").resolve()
        stage_polars_to_duckdb_bronze(df, db_path, memory_limit="1GB", threads=2)
        prev_override = os.environ.get("OME_WAREHOUSE_DB_PATH")
        os.environ["OME_WAREHOUSE_DB_PATH"] = str(db_path)
        try:
            ctx = Context(paths=str(warehouse_dir))
            ctx.plan(environment="prod", auto_apply=True, no_prompts=True, skip_tests=True)
            ctx.close()
        finally:
            if prev_override is None:
                os.environ.pop("OME_WAREHOUSE_DB_PATH", None)
            else:
                os.environ["OME_WAREHOUSE_DB_PATH"] = prev_override

        with duckdb.connect(str(db_path)) as con:
            query = (
                f"SELECT {', '.join(feature_cols)} "
                f"FROM gold.fct_store_sku_daily "
                f"WHERE dt <= DATE '{cutoff_dt}' "
                f"ORDER BY store_id, product_id, dt"
            )
            return pl.from_arrow(con.execute(query).to_arrow_table())

    base_out = _run_case("leakage_baseline", baseline_daily_df)
    pert_out = _run_case("leakage_perturbed", perturbed_df)

    max_abs_diff = 0.0
    mismatched_cols: list[str] = []
    for col in feature_cols[3:]:
        b_vals = base_out[col].fill_null(-999999.0).cast(pl.Float64)
        p_vals = pert_out[col].fill_null(-999999.0).cast(pl.Float64)
        diff = float((b_vals - p_vals).abs().max() or 0.0)
        max_abs_diff = max(max_abs_diff, diff)
        if diff > 0.0:
            mismatched_cols.append(col)

    return {
        "cutoff_dt": cutoff_dt,
        "rows_checked_at_or_before_cutoff": base_out.height,
        "max_abs_feature_diff": max_abs_diff,
        "mismatched_columns": mismatched_cols,
        "passed": (base_out.height == pert_out.height) and (max_abs_diff == 0.0),
    }


def static_audit_to_dict(result: StaticLeakageAuditResult) -> dict[str, Any]:
    return asdict(result)
