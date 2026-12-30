"""Build Git-native Power BI PBIP/TMDL semantic model, PBIR report & run real Tabular Editor 2 BPA.

Zero mocked data, zero hardcoded KPI literals, zero silent fallbacks:
  - Every table loads dynamically via Power Query M from `GoldDataRoot` pointing to the 12 lean
    DuckDB-exported Gold Parquet tables (`data/bi/gold_parquet`).
  - Compiles canonical TMDL via native `TabularEditor.exe` (`-S scripts/*.csx -TMDL definition`)
    and runs the real Best Practice Analyzer (`-AX bi/bpa/omnimarket_bpa_rules.json`) so every
    TMDL file is 100% parser-verified for Power BI Desktop PBIP compatibility.

Usage:
    uv run python -m omnichannel.bi.build_pbip_model
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rich.console import Console

from omnichannel.bi.build_pbir_visuals import write_p1_pbir_report
from omnichannel.config import Settings

PORTABLE_GOLD_DATA_ROOT = "<SET_LOCAL_DATA_ROOT>/data/bi/gold_parquet"


def resolve_p1_gold_data_root(settings: Settings, *, portable: bool = False) -> str:
    """Return POSIX absolute path for local Power BI Refresh, or an OS-agnostic placeholder."""
    if portable:
        return PORTABLE_GOLD_DATA_ROOT
    return (settings.data_dir / "bi" / "gold_parquet").resolve().as_posix()


def write_p1_expressions_tmdl(
    settings: Settings | None = None,
    *,
    data_root: str | None = None,
    portable: bool = False,
) -> str:
    """Write `expressions.tmdl` for `bi/omnimarket.SemanticModel/` with validated `GoldDataRoot`."""
    cfg = settings or Settings.from_env()
    sm_def = cfg.repo_root / "bi" / "omnimarket.SemanticModel" / "definition"
    resolved = data_root or resolve_p1_gold_data_root(cfg, portable=portable)
    normalized = resolved.strip().replace("\\", "/").rstrip("/")
    if not portable and not (
        normalized.startswith("/")
        or (len(normalized) >= 3 and normalized[0].isalpha() and normalized[1:3] == ":/")
    ):
        raise ValueError(
            f"Power BI File.Contents() requires an absolute GoldDataRoot path, got {normalized!r}"
        )

    expr_text = "\n".join(
        [
            "/// Parameterized directory containing lean DuckDB-exported Gold Parquet tables (data/bi/gold_parquet).",
            f'expression GoldDataRoot = "{normalized}" meta [IsParameterQuery=true, Type="Text", IsParameterQueryRequired=true]',
            "\tannotation PBI_ResultType = Text",
            "",
        ]
    )
    sm_def.mkdir(parents=True, exist_ok=True)
    (sm_def / "expressions.tmdl").write_text(expr_text, encoding="utf-8")
    return normalized


def _parquet_m_partition(table_name: str, columns: list[tuple[str, str]]) -> list[dict[str, Any]]:
    """Build Power Query M partition loading `<GoldDataRoot>/<table_name>.parquet` with explicit types."""
    m_type_map = {
        "int64": "Int64.Type",
        "double": "type number",
        "decimal": "Currency.Type",
        "string": "type text",
        "dateTime": "type date",
        "boolean": "type logical",
    }
    type_pairs = ", ".join(f'{{"{col}", {m_type_map[dtype]}}}' for col, dtype in columns)
    m_expr = [
        "let",
        '    RootClean = Text.TrimEnd(Text.Replace(Text.Trim(GoldDataRoot), "\\", "/"), "/"),',
        f'    Source = Parquet.Document(File.Contents(RootClean & "/{table_name}.parquet"), [Compression=null, LegacyColumnNameEncoding=false, MaxDepth=null]),',
        f"    Typed = Table.TransformColumnTypes(Source, {{{type_pairs}}})",
        "in",
        "    Typed",
    ]
    return [
        {
            "name": f"{table_name}-partition",
            "mode": "import",
            "source": {
                "type": "m",
                "expression": m_expr,
            },
        }
    ]


def _make_columns(
    cols: list[tuple[str, str]],
    *,
    key_col: str | None = None,
    hidden_cols: set[str] | None = None,
) -> list[dict[str, Any]]:
    hidden = hidden_cols or set()
    out: list[dict[str, Any]] = []
    for name, dtype in cols:
        c: dict[str, Any] = {
            "name": name,
            "dataType": dtype,
            "sourceColumn": name,
        }
        if name == key_col:
            c["isKey"] = True
        if name in hidden:
            c["isHidden"] = True
        if name.endswith("_id") or name in hidden:
            c["summarizeBy"] = "none"
        if dtype == "dateTime":
            c["formatString"] = "yyyy-mm-dd"
        out.append(c)
    return out


def _what_if_table(
    table_name: str,
    col_name: str,
    dax_series: str,
    dtype: str,
    fmt: str,
    description: str,
) -> dict[str, Any]:
    return {
        "name": table_name,
        "description": description,
        "columns": [
            {
                "type": "calculatedTableColumn",
                "name": col_name,
                "dataType": dtype,
                "sourceColumn": "[Value]",
                "summarizeBy": "none",
                "formatString": fmt,
                "extendedProperties": [
                    {
                        "type": "json",
                        "name": "ParameterMetadata",
                        "value": {"version": 0},
                    }
                ],
            }
        ],
        "partitions": [
            {
                "name": f"{table_name}-calc",
                "mode": "import",
                "source": {
                    "type": "calculated",
                    "expression": dax_series,
                },
            }
        ],
    }


def build_tmsl_model_dict(gold_data_root_default: str) -> dict[str, Any]:
    """Construct complete TMSL 1567 semantic model definition (strictly zero mocked data)."""
    # 1. All 12 Gold Parquet star-schema tables (exact columns exported from DuckDB)
    dim_fiscal_cols = [
        ("dt", "dateTime"),
        ("dt_month", "string"),
        ("fiscal_year", "int64"),
        ("fiscal_quarter", "int64"),
        ("fiscal_period", "int64"),
        ("fiscal_week_of_year", "int64"),
        ("fiscal_week_of_period", "int64"),
        ("period_week_pattern", "string"),
        ("iso_day_of_week", "int64"),
        ("day_name", "string"),
        ("is_weekend", "int64"),
        ("holiday_flag", "int64"),
        ("rainstorm_window_flag", "int64"),
        ("split_label", "string"),
    ]
    dim_city_cols = [
        ("city_id", "int64"),
        ("city_label", "string"),
        ("store_cnt", "int64"),
        ("product_cnt", "int64"),
        ("observed_store_sku_days", "int64"),
        ("overall_mean_precpt", "double"),
        ("storm_window_mean_precpt", "double"),
        ("storm_window_max_precpt", "double"),
        ("ascm_donor_hygiene_group", "string"),
    ]
    dim_store_cols = [
        ("store_id", "int64"),
        ("city_id", "int64"),
        ("store_label", "string"),
        ("active_sku_cnt", "int64"),
        ("active_day_cnt", "int64"),
        ("observed_rows", "int64"),
        ("observed_open_stockout_rate", "double"),
        ("mean_open_stockout_hours", "double"),
        ("eb_train_obs_days", "int64"),
        ("eb_train_stockout_days", "int64"),
        ("eb_naive_mle_rate", "double"),
        ("eb_posterior_mean", "double"),
        ("eb_ci95_low", "double"),
        ("eb_ci95_high", "double"),
        ("eb_prob_chronic_gt55", "double"),
        ("eb_shrinkage_weight", "double"),
        ("is_chronic_confirmed_95", "int64"),
    ]
    dim_product_cols = [
        ("product_id", "int64"),
        ("product_label", "string"),
        ("management_group_id", "int64"),
        ("management_group_label", "string"),
        ("first_category_id", "int64"),
        ("first_category_label", "string"),
        ("second_category_id", "int64"),
        ("third_category_id", "int64"),
        ("active_store_cnt", "int64"),
        ("observed_rows", "int64"),
    ]
    dim_rls_cols = [
        ("city_id", "int64"),
        ("user_principal_name", "string"),
        ("access_scope", "string"),
    ]
    fct_daily_cols = [
        ("dt", "dateTime"),
        ("city_id", "int64"),
        ("store_id", "int64"),
        ("product_id", "int64"),
        ("source_split", "string"),
        ("sale_units_micro", "int64"),
        ("mnar_recovered_units_micro", "int64"),
        ("mnar_lost_units_micro", "int64"),
        ("naive_prorata_units_micro", "int64"),
        ("stock_hour6_22_cnt", "int64"),
        ("is_open_stockout", "int64"),
        ("stockout_spell_cnt", "int64"),
        ("discount_bps", "int64"),
        ("activity_flag", "int64"),
    ]
    fct_city_sku_cols = [
        ("dt", "dateTime"),
        ("city_id", "int64"),
        ("product_id", "int64"),
        ("source_split", "string"),
        ("total_sale_units_micro", "int64"),
        ("active_store_sku_cnt", "int64"),
        ("stockout_store_sku_cnt", "int64"),
        ("total_open_stockout_hours", "int64"),
        ("mean_discount", "double"),
        ("activity_share", "double"),
        ("mean_precpt", "double"),
    ]
    fct_forecast_cols = [
        ("dt", "dateTime"),
        ("city_id", "int64"),
        ("store_id", "int64"),
        ("product_id", "int64"),
        ("horizon_step", "int64"),
        ("y_hat_naive", "double"),
        ("y_reconciled", "double"),
        ("naive_pi90_lo", "double"),
        ("naive_pi90_hi", "double"),
        ("mapie_pi90_lo", "double"),
        ("mapie_pi90_hi", "double"),
        ("actual_mnar_demand", "double"),
        ("actual_raw_sale", "double"),
        ("stock_hour6_22_cnt", "int64"),
        ("mapie_covered_flag", "int64"),
        ("naive_covered_flag", "int64"),
        ("mapie_covered_raw_flag", "int64"),
    ]
    fct_milp_cols = [
        ("dt", "dateTime"),
        ("city_id", "int64"),
        ("store_id", "int64"),
        ("product_id", "int64"),
        ("y_reconciled", "double"),
        ("realized_demand", "double"),
        ("naive_allocated_qty", "double"),
        ("naive_dispatched", "int64"),
        ("naive_sold_units", "double"),
        ("naive_spoilage_units", "double"),
        ("naive_unmet_units", "double"),
        ("naive_baseline_margin_usd", "double"),
        ("milp_allocated_qty", "double"),
        ("milp_dispatched", "int64"),
        ("milp_sold_units", "double"),
        ("milp_spoilage_units", "double"),
        ("milp_unmet_units", "double"),
        ("milp_baseline_margin_usd", "double"),
    ]
    fct_causal_cols = [
        ("label", "string"),
        ("method", "string"),
        ("target_name", "string"),
        ("n_obs", "int64"),
        ("theta", "double"),
        ("se", "double"),
        ("ci_low_95", "double"),
        ("ci_high_95", "double"),
        ("t_stat", "double"),
        ("p_value", "double"),
        ("implied_10pct_discount_lift_pct", "double"),
    ]
    fct_ascm_cols = [
        ("dt", "dateTime"),
        ("period", "string"),
        ("treated_actual", "double"),
        ("ascm_counterfactual", "double"),
        ("gap_log_points", "double"),
    ]
    fct_qmc_cols = [
        ("n_trials", "int64"),
        ("prng_estimator_se", "double"),
        ("sobol_estimator_se", "double"),
        ("variance_reduction_factor", "double"),
    ]

    # 2. Dedicated Governed Measures Table (ZERO hardcoded KPIs, strict Epistemic Tags)
    measures: list[dict[str, Any]] = [
        # --- 01_Empirical_Facts ---
        {
            "name": "Raw POS Sales Units",
            "displayFolder": "01_Empirical_Facts",
            "description": "[Empirical Fact] Exact sum of observed POS sales units computed from INT64 micro-units (zero FLOAT control-total drift).",
            "formatString": "#,##0.00",
            "expression": "DIVIDE(SUM(fct_store_sku_daily[sale_units_micro]), 1000000)",
        },
        {
            "name": "Open-Hour Stockout Rate %",
            "displayFolder": "01_Empirical_Facts",
            "description": "[Empirical Fact] Share of clean store-SKU-days experiencing >= 1 open-hour (06:00-22:00) stockout.",
            "formatString": "0.00%",
            "expression": "DIVIDE(SUM(fct_store_sku_daily[is_open_stockout]), COUNTROWS(fct_store_sku_daily))",
        },
        {
            "name": "Total Open Stockout Hours",
            "displayFolder": "01_Empirical_Facts",
            "description": "[Empirical Fact] Total open-hour (06:00-22:00) stockout hours across clean store-SKU-days.",
            "formatString": "#,##0",
            "expression": "SUM(fct_store_sku_daily[stock_hour6_22_cnt])",
        },
        {
            "name": "Mean Discount Factor",
            "displayFolder": "01_Empirical_Facts",
            "description": "[Empirical Fact] Average daily discount multiplier (1.00 = no discount, lower = deeper discount) from integer basis points.",
            "formatString": "0.000",
            "expression": "DIVIDE(AVERAGE(fct_store_sku_daily[discount_bps]), 10000)",
        },
        {
            "name": "Store-SKU Holdout WAPE vs Raw POS (SOTA)",
            "displayFolder": "01_Empirical_Facts",
            "description": "[Empirical Fact] Out-of-sample 7-day eval WAPE of Module 3 reconciled forecasts scored strictly against raw observed POS sales.",
            "formatString": "0.00%",
            "expression": "DIVIDE(SUMX(fct_forecasts_store_sku, ABS(fct_forecasts_store_sku[actual_raw_sale] - fct_forecasts_store_sku[y_reconciled])), SUM(fct_forecasts_store_sku[actual_raw_sale]))",
        },
        {
            "name": "MAPIE 90% PI Coverage vs Raw POS",
            "displayFolder": "01_Empirical_Facts",
            "description": "[Empirical Fact] Empirical out-of-sample coverage of Mondrian MAPIE 90% prediction intervals evaluated strictly against raw observed POS sales.",
            "formatString": "0.00%",
            "expression": "DIVIDE(SUM(fct_forecasts_store_sku[mapie_covered_raw_flag]), COUNTROWS(fct_forecasts_store_sku))",
        },
        {
            "name": "MAPIE 90% PI Coverage (Uncensored Eval)",
            "displayFolder": "01_Empirical_Facts",
            "description": "[Empirical Fact] Empirical coverage of Mondrian MAPIE 90% prediction intervals restricted to strictly uncensored eval rows (0 stockout hours, zero imputation).",
            "formatString": "0.00%",
            "expression": "CALCULATE(DIVIDE(SUM(fct_forecasts_store_sku[mapie_covered_raw_flag]), COUNTROWS(fct_forecasts_store_sku)), fct_forecasts_store_sku[stock_hour6_22_cnt] = 0)",
        },
        {
            "name": "EB Posterior Stockout Rate",
            "displayFolder": "01_Empirical_Facts",
            "description": "[Empirical Fact] Empirical Bayes Beta-Binomial shrunken store stockout rate fitted via MMLE on train (propagates dim_city via inactive store-to-city relationship).",
            "formatString": "0.00%",
            "expression": "CALCULATE(AVERAGE(dim_store[eb_posterior_mean]), USERELATIONSHIP(dim_store[city_id], dim_city[city_id]))",
        },
        {
            "name": "EB Confirmed Chronic Stores (95%)",
            "displayFolder": "01_Empirical_Facts",
            "description": "[Empirical Fact] Count of stores exceeding 55% stockout threshold with >= 95% Beta-Binomial posterior probability (propagates dim_city via inactive store-to-city relationship).",
            "formatString": "#,##0",
            "expression": "COALESCE(CALCULATE(COUNTROWS(dim_store), dim_store[is_chronic_confirmed_95] = 1, USERELATIONSHIP(dim_store[city_id], dim_city[city_id])), 0)",
        },
        # --- 02_Causal_Estimates ---
        {
            "name": "Store-SKU Holdout WAPE (SOTA)",
            "displayFolder": "02_Causal_Estimates",
            "description": "[Causal Estimate] Out-of-sample 7-day eval WAPE of Module 3 Two-Tier MinT + KKT WLS reconciled forecasts evaluated against MNAR-recovered latent demand.",
            "formatString": "0.00%",
            "expression": "DIVIDE(SUMX(fct_forecasts_store_sku, ABS(fct_forecasts_store_sku[actual_mnar_demand] - fct_forecasts_store_sku[y_reconciled])), SUM(fct_forecasts_store_sku[actual_mnar_demand]))",
        },
        {
            "name": "Store-SKU Holdout WAPE (Naive)",
            "displayFolder": "02_Causal_Estimates",
            "description": "[Causal Estimate] Out-of-sample 7-day eval WAPE of Naive SeasonalNaive baseline forecasts evaluated against MNAR-recovered latent demand.",
            "formatString": "0.00%",
            "expression": "DIVIDE(SUMX(fct_forecasts_store_sku, ABS(fct_forecasts_store_sku[actual_mnar_demand] - fct_forecasts_store_sku[y_hat_naive])), SUM(fct_forecasts_store_sku[actual_mnar_demand]))",
        },
        {
            "name": "MAPIE 90% PI Empirical Coverage",
            "displayFolder": "02_Causal_Estimates",
            "description": "[Causal Estimate] Out-of-sample coverage of Module 3 Mondrian MAPIE 90% prediction intervals evaluated against MNAR-recovered latent demand (target gate: 88%-92%).",
            "formatString": "0.00%",
            "expression": "DIVIDE(SUM(fct_forecasts_store_sku[mapie_covered_flag]), COUNTROWS(fct_forecasts_store_sku))",
        },
        {
            "name": "Naive Gaussian 90% PI Coverage",
            "displayFolder": "02_Causal_Estimates",
            "description": "[Causal Estimate] Out-of-sample coverage of unscaled Naive parametric Gaussian 90% prediction intervals evaluated against MNAR-recovered latent demand.",
            "formatString": "0.00%",
            "expression": "DIVIDE(SUM(fct_forecasts_store_sku[naive_covered_flag]), COUNTROWS(fct_forecasts_store_sku))",
        },
        {
            "name": "MNAR Recovered Demand Units",
            "displayFolder": "02_Causal_Estimates",
            "description": "[Causal Estimate] Latent unit demand recovered by Module 3 Gamma-Poisson MNAR intraday model (INT64 micro-units).",
            "formatString": "#,##0.00",
            "expression": "DIVIDE(SUM(fct_store_sku_daily[mnar_recovered_units_micro]), 1000000)",
        },
        {
            "name": "MNAR Censored Lost Units",
            "displayFolder": "02_Causal_Estimates",
            "description": "[Causal Estimate] Estimated latent demand lost to open-hour stockouts (MNAR recovered minus observed POS sales).",
            "formatString": "#,##0.00",
            "expression": "DIVIDE(SUM(fct_store_sku_daily[mnar_lost_units_micro]), 1000000)",
        },
        {
            "name": "MNAR Latent Demand Uplift %",
            "displayFolder": "02_Causal_Estimates",
            "description": "[Causal Estimate] Percentage latent demand uplift above observed POS sales due to MNAR stockout recovery.",
            "formatString": "0.00%",
            "expression": "DIVIDE([MNAR Censored Lost Units], [Raw POS Sales Units])",
        },
        {
            "name": "DoubleML Elasticity (MNAR Pooled)",
            "displayFolder": "02_Causal_Estimates",
            "description": "[Causal Estimate] 5-fold LightGBM DoubleML PLR semi-elasticity of continuous discount depth on MNAR-recovered demand (N=4.48M).",
            "formatString": "0.0000",
            "expression": 'CALCULATE(MAX(fct_causal_elasticity_summary[theta]), fct_causal_elasticity_summary[label] = "Real_Pooled_DoubleML_Recovered")',
        },
        {
            "name": "DoubleML Elasticity (Raw Pooled)",
            "displayFolder": "02_Causal_Estimates",
            "description": "[Causal Estimate] 5-fold LightGBM DoubleML PLR semi-elasticity on raw stockout-censored POS sales (shows attenuation bias).",
            "formatString": "0.0000",
            "expression": 'CALCULATE(MAX(fct_causal_elasticity_summary[theta]), fct_causal_elasticity_summary[label] = "Real_Pooled_DoubleML_Raw")',
        },
        {
            "name": "DoubleML Raw-vs-Recovered Delta",
            "displayFolder": "02_Causal_Estimates",
            "description": "[Causal Estimate] Centerpiece stockout attenuation bias recovered by MNAR imputation (MNAR DoubleML minus Raw DoubleML).",
            "formatString": "+0.0000;-0.0000;0.0000",
            "expression": "[DoubleML Elasticity (MNAR Pooled)] - [DoubleML Elasticity (Raw Pooled)]",
        },
        {
            "name": "DoubleML Placebo p-Value",
            "displayFolder": "02_Causal_Estimates",
            "description": "[Causal Estimate] Refutation p-value from 200k-row permuted-discount DoubleML placebo test (pass gate: p > 0.05).",
            "formatString": "0.0000",
            "expression": 'CALCULATE(MAX(fct_causal_elasticity_summary[p_value]), fct_causal_elasticity_summary[label] = "Real_Placebo_Permuted_Discount")',
        },
        {
            "name": "ASCM Rainstorm Demand Surge %",
            "displayFolder": "02_Causal_Estimates",
            "description": "[Causal Estimate] April 18-23 Southern rainstorm delivery demand surge estimated via Ridge ASCM + CUPAC on clean 13-city donor pool (fixed to Apr 18-23 window regardless of Period Display slicer).",
            "formatString": "+0.00%;-0.00%;0.00%",
            "expression": 'VAR _logLift = CALCULATE(AVERAGE(fct_ascm_rainstorm_series[gap_log_points]), REMOVEFILTERS(fct_ascm_rainstorm_series[period], fct_ascm_rainstorm_series[Period Display]), fct_ascm_rainstorm_series[period] = "storm") RETURN EXP(_logLift) - 1',
        },
        {
            "name": "MAPIE Coverage Status Hex",
            "displayFolder": "02_Causal_Estimates",
            "description": "[Causal Estimate] Conditional status hex color (#15803D Pass 88-92%, #B45309 Warning) for MAPIE 90% PI coverage card.",
            "formatString": "@",
            "expression": 'IF([MAPIE 90% PI Empirical Coverage] >= 0.88 && [MAPIE 90% PI Empirical Coverage] <= 0.92, "#15803D", "#B45309")',
        },
        {
            "name": "DoubleML Placebo Status Hex",
            "displayFolder": "02_Causal_Estimates",
            "description": "[Causal Estimate] Conditional status hex color (#15803D Pass p > 0.05, #B91C1C Fail) for DoubleML placebo refutation card.",
            "formatString": "@",
            "expression": 'IF([DoubleML Placebo p-Value] > 0.05, "#15803D", "#B91C1C")',
        },
        {
            "name": "Causal Elasticity Theta",
            "displayFolder": "02_Causal_Estimates",
            "description": "[Causal Estimate] Semi-elasticity point estimate theta across DoubleML PLR and Naive OLS specifications.",
            "formatString": "0.0000",
            "expression": "AVERAGE(fct_causal_elasticity_summary[theta])",
        },
        {
            "name": "Implied 10% Discount Lift %",
            "displayFolder": "02_Causal_Estimates",
            "description": "[Causal Estimate] Implied unit demand lift from a 10% price discount across DoubleML PLR and Naive OLS specifications.",
            "formatString": "+0.00%;-0.00%;0.00%",
            "expression": "DIVIDE(AVERAGE(fct_causal_elasticity_summary[implied_10pct_discount_lift_pct]), 100)",
        },
        {
            "name": "Causal p-Value",
            "displayFolder": "02_Causal_Estimates",
            "description": "[Causal Estimate] Statistical p-value across DoubleML PLR, Naive OLS, and placebo specifications.",
            "formatString": "0.0000",
            "expression": "AVERAGE(fct_causal_elasticity_summary[p_value])",
        },
        {
            "name": "ASCM Treated Actual",
            "displayFolder": "02_Causal_Estimates",
            "description": "[Causal Estimate] Observed daily log-demand series for treated Southern rainstorm cities.",
            "formatString": "#,##0.000",
            "expression": "AVERAGE(fct_ascm_rainstorm_series[treated_actual])",
        },
        {
            "name": "ASCM Synthetic Counterfactual",
            "displayFolder": "02_Causal_Estimates",
            "description": "[Causal Estimate] Ridge ASCM + CUPAC synthetic counterfactual daily log-demand series from clean 13-city donor pool.",
            "formatString": "#,##0.000",
            "expression": "AVERAGE(fct_ascm_rainstorm_series[ascm_counterfactual])",
        },
        # --- 03_Calibrated_Simulation_WhatIf ---
        {
            "name": "WhatIf Unit Price ($)",
            "displayFolder": "03_Calibrated_Simulation_WhatIf",
            "description": "[Calibrated Simulation] Active Power BI What-If slider for fresh perishable crate price (default $18.00).",
            "formatString": "$#,##0.00",
            "expression": "SELECTEDVALUE(Param_UnitPrice[Unit Price], 18.0)",
        },
        {
            "name": "WhatIf Gross Margin %",
            "displayFolder": "03_Calibrated_Simulation_WhatIf",
            "description": "[Calibrated Simulation] Active Power BI What-If slider for fresh perishable gross margin % (default 40%).",
            "formatString": "0.0%",
            "expression": "SELECTEDVALUE(Param_GrossMarginPct[Gross Margin Pct], 0.40)",
        },
        {
            "name": "WhatIf Spoilage Salvage %",
            "displayFolder": "03_Calibrated_Simulation_WhatIf",
            "description": "[Calibrated Simulation] Active Power BI What-If slider for end-of-day clearance salvage recovery % (default 15%).",
            "formatString": "0.0%",
            "expression": "SELECTEDVALUE(Param_SpoilageSalvagePct[Spoilage Salvage Pct], 0.15)",
        },
        {
            "name": "WhatIf Fixed Drop Cost ($)",
            "displayFolder": "03_Calibrated_Simulation_WhatIf",
            "description": "[Calibrated Simulation] Active Power BI What-If slider for cold-chain tote drop handling cost (default $3.20).",
            "formatString": "$#,##0.00",
            "expression": "SELECTEDVALUE(Param_FixedDropCost[Fixed Drop Cost], 3.20)",
        },
        {
            "name": "WhatIf Stockout Goodwill ($)",
            "displayFolder": "03_Calibrated_Simulation_WhatIf",
            "description": "[Calibrated Simulation] Active Power BI What-If slider for per-unit stockout goodwill penalty (default $1.80).",
            "formatString": "$#,##0.00",
            "expression": "SELECTEDVALUE(Param_GoodwillPenalty[Goodwill Penalty], 1.80)",
        },
        {
            "name": "Sim Dynamic MILP Margin ($)",
            "displayFolder": "03_Calibrated_Simulation_WhatIf",
            "description": "[Calibrated Simulation] Re-prices the static pre-solved 7-day HiGHS MILP allocation under active What-If slider economics via pure Storage Engine SUM scans (does not re-solve HiGHS MILP live).",
            "formatString": "$#,##0.00",
            "expression": (
                "VAR _price = [WhatIf Unit Price ($)] "
                "VAR _gm = [WhatIf Gross Margin %] "
                "VAR _salv = [WhatIf Spoilage Salvage %] "
                "VAR _drop = [WhatIf Fixed Drop Cost ($)] "
                "VAR _gw = [WhatIf Stockout Goodwill ($)] "
                "VAR _uMargin = _price * _gm "
                "VAR _uOverage = _price * (1 - _gm) * (1 - _salv) + 0.60 "
                "RETURN "
                "_uMargin * SUM(fct_milp_allocation_eval[milp_sold_units]) "
                "- _uOverage * SUM(fct_milp_allocation_eval[milp_spoilage_units]) "
                "- _gw * SUM(fct_milp_allocation_eval[milp_unmet_units]) "
                "- _drop * SUM(fct_milp_allocation_eval[milp_dispatched])"
            ),
        },
        {
            "name": "Sim Dynamic Naive Margin ($)",
            "displayFolder": "03_Calibrated_Simulation_WhatIf",
            "description": "[Calibrated Simulation] Re-prices the static 7-day Naive Proportional allocation under identical What-If slider economics for apples-to-apples sensitivity comparison.",
            "formatString": "$#,##0.00",
            "expression": (
                "VAR _price = [WhatIf Unit Price ($)] "
                "VAR _gm = [WhatIf Gross Margin %] "
                "VAR _salv = [WhatIf Spoilage Salvage %] "
                "VAR _drop = [WhatIf Fixed Drop Cost ($)] "
                "VAR _gw = [WhatIf Stockout Goodwill ($)] "
                "VAR _uMargin = _price * _gm "
                "VAR _uOverage = _price * (1 - _gm) * (1 - _salv) + 0.60 "
                "RETURN "
                "_uMargin * SUM(fct_milp_allocation_eval[naive_sold_units]) "
                "- _uOverage * SUM(fct_milp_allocation_eval[naive_spoilage_units]) "
                "- _gw * SUM(fct_milp_allocation_eval[naive_unmet_units]) "
                "- _drop * SUM(fct_milp_allocation_eval[naive_dispatched])"
            ),
        },
        {
            "name": "Sim Dynamic MILP Margin Uplift ($)",
            "displayFolder": "03_Calibrated_Simulation_WhatIf",
            "description": "[Calibrated Simulation] Live What-If dollar contribution margin gain of HiGHS MILP over Naive Proportional allocation.",
            "formatString": "+$#,##0.00;-$#,##0.00;$0.00",
            "expression": "[Sim Dynamic MILP Margin ($)] - [Sim Dynamic Naive Margin ($)]",
        },
        {
            "name": "Sim Dynamic MILP Uplift %",
            "displayFolder": "03_Calibrated_Simulation_WhatIf",
            "description": "[Calibrated Simulation] Live What-If percentage contribution margin gain of HiGHS MILP over Naive Proportional.",
            "formatString": "+0.00%;-0.00%;0.00%",
            "expression": "DIVIDE([Sim Dynamic MILP Margin Uplift ($)], ABS([Sim Dynamic Naive Margin ($)]))",
        },
        {
            "name": "Sim MILP Spoilage Units Saved",
            "displayFolder": "03_Calibrated_Simulation_WhatIf",
            "description": "[Calibrated Simulation] Perishable crate units saved from end-of-day spoilage by HiGHS MILP vs. Naive Proportional.",
            "formatString": "#,##0.0",
            "expression": "SUM(fct_milp_allocation_eval[naive_spoilage_units]) - SUM(fct_milp_allocation_eval[milp_spoilage_units])",
        },
        {
            "name": "Sim MILP Dispatches Avoided",
            "displayFolder": "03_Calibrated_Simulation_WhatIf",
            "description": "[Calibrated Simulation] Loss-making cold-chain tote micro-drops avoided by HiGHS MILP binary dispatch optimization.",
            "formatString": "#,##0",
            "expression": "SUM(fct_milp_allocation_eval[naive_dispatched]) - SUM(fct_milp_allocation_eval[milp_dispatched])",
        },
        {
            "name": "Sim Sobol QMC Variance Reduction (8192)",
            "displayFolder": "03_Calibrated_Simulation_WhatIf",
            "description": "[Calibrated Simulation] Audited variance reduction factor of Scrambled Sobol QMC vs. Naive PRNG MC at N=8,192 trials.",
            "formatString": '0.0"x"',
            "expression": "CALCULATE(MAX(fct_qmc_convergence_ladder[variance_reduction_factor]), fct_qmc_convergence_ladder[n_trials] = 8192)",
        },
        {
            "name": "Sobol QMC Standard Error",
            "displayFolder": "03_Calibrated_Simulation_WhatIf",
            "description": "[Calibrated Simulation] 24-replicate Scrambled Sobol QMC estimator standard error by trial count N.",
            "formatString": "$#,##0.00",
            "expression": "AVERAGE(fct_qmc_convergence_ladder[sobol_estimator_se])",
        },
        {
            "name": "PRNG MC Standard Error",
            "displayFolder": "03_Calibrated_Simulation_WhatIf",
            "description": "[Calibrated Simulation] 24-replicate Naive PRNG Monte Carlo estimator standard error by trial count N.",
            "formatString": "$#,##0.00",
            "expression": "AVERAGE(fct_qmc_convergence_ladder[prng_estimator_se])",
        },
        # --- 04_Inline_SVG_MicroVisuals ---
        {
            "name": "SVG Stockout Risk Bullet",
            "displayFolder": "04_Inline_SVG_MicroVisuals",
            "description": "[Empirical Fact] Inline DAX SVG bullet bar rendering Open-Hour Stockout Rate vs. 55% chronic threshold line (returns BLANK on empty filter context).",
            "dataCategory": "ImageUrl",
            "expression": (
                "VAR _raw = [Open-Hour Stockout Rate %] "
                "RETURN IF(ISBLANK(_raw), BLANK(), "
                "VAR _rate = MIN(MAX(_raw, 0), 1) "
                "VAR _barW = ROUND(_rate * 120, 1) "
                'VAR _fill = IF(_rate >= 0.55, "#DC2626", IF(_rate >= 0.45, "#D97706", "#059669")) '
                "RETURN "
                '"data:image/svg+xml;utf8," & '
                "\"<svg xmlns='http://www.w3.org/2000/svg' width='140' height='20' viewBox='0 0 140 20'>\" & "
                "\"<rect x='4' y='5' width='120' height='10' rx='2' fill='#E5E7EB'/>\" & "
                "\"<rect x='4' y='5' width='\" & _barW & \"' height='10' rx='2' fill='\" & _fill & \"'/>\" & "
                "\"<line x1='70' y1='2' x2='70' y2='18' stroke='#111827' stroke-width='1.5' stroke-dasharray='2,1'/>\" & "
                '"</svg>")'
            ),
        },
        {
            "name": "SVG EB Credible Interval Whisker",
            "displayFolder": "04_Inline_SVG_MicroVisuals",
            "description": "[Empirical Fact] Inline DAX SVG whisker plot comparing Empirical Bayes 95% credible interval against Naive MLE rate via inactive store-to-city relationship (returns BLANK on empty filter context).",
            "dataCategory": "ImageUrl",
            "expression": (
                "VAR _rawEb = CALCULATE(AVERAGE(dim_store[eb_posterior_mean]), USERELATIONSHIP(dim_store[city_id], dim_city[city_id])) "
                "RETURN IF(ISBLANK(_rawEb), BLANK(), "
                "VAR _lo = MIN(MAX(CALCULATE(AVERAGE(dim_store[eb_ci95_low]), USERELATIONSHIP(dim_store[city_id], dim_city[city_id])), 0), 1) "
                "VAR _hi = MIN(MAX(CALCULATE(AVERAGE(dim_store[eb_ci95_high]), USERELATIONSHIP(dim_store[city_id], dim_city[city_id])), 0), 1) "
                "VAR _eb = MIN(MAX(_rawEb, 0), 1) "
                "VAR _mle = MIN(MAX(CALCULATE(AVERAGE(dim_store[eb_naive_mle_rate]), USERELATIONSHIP(dim_store[city_id], dim_city[city_id])), 0), 1) "
                "VAR _xLo = ROUND(10 + _lo * 120, 1) "
                "VAR _xHi = ROUND(10 + _hi * 120, 1) "
                "VAR _xEb = ROUND(10 + _eb * 120, 1) "
                "VAR _xMle = ROUND(10 + _mle * 120, 1) "
                "RETURN "
                '"data:image/svg+xml;utf8," & '
                "\"<svg xmlns='http://www.w3.org/2000/svg' width='140' height='20' viewBox='0 0 140 20'>\" & "
                "\"<line x1='10' y1='10' x2='130' y2='10' stroke='#D1D5DB' stroke-width='2'/>\" & "
                "\"<line x1='76' y1='2' x2='76' y2='18' stroke='#EF4444' stroke-width='1' stroke-dasharray='2,2'/>\" & "
                "\"<line x1='\" & _xLo & \"' y1='10' x2='\" & _xHi & \"' y2='10' stroke='#1D4ED8' stroke-width='3'/>\" & "
                "\"<circle cx='\" & _xMle & \"' cy='10' r='3' fill='#FFFFFF' stroke='#6B7280' stroke-width='1.5'/>\" & "
                "\"<circle cx='\" & _xEb & \"' cy='10' r='4' fill='#1D4ED8'/>\" & "
                '"</svg>")'
            ),
        },
        {
            "name": "SVG MILP vs Naive Margin Bar",
            "displayFolder": "04_Inline_SVG_MicroVisuals",
            "description": "[Calibrated Simulation] Inline DAX SVG diverging uplift bar reacting live to What-If Margin and Spoilage sliders (returns BLANK on empty filter context).",
            "dataCategory": "ImageUrl",
            "expression": (
                "VAR _rawPct = [Sim Dynamic MILP Uplift %] "
                "RETURN IF(ISBLANK(_rawPct), BLANK(), "
                "VAR _pct = MIN(MAX(_rawPct, -0.25), 0.25) "
                "VAR _w = ROUND(ABS(_pct) * 240, 1) "
                "VAR _x = IF(_pct >= 0, 70, 70 - _w) "
                'VAR _col = IF(_pct >= 0, "#059669", "#DC2626") '
                "RETURN "
                '"data:image/svg+xml;utf8," & '
                "\"<svg xmlns='http://www.w3.org/2000/svg' width='140' height='20' viewBox='0 0 140 20'>\" & "
                "\"<rect x='10' y='5' width='120' height='10' rx='2' fill='#F3F4F6'/>\" & "
                "\"<rect x='\" & _x & \"' y='5' width='\" & _w & \"' height='10' rx='2' fill='\" & _col & \"'/>\" & "
                "\"<line x1='70' y1='2' x2='70' y2='18' stroke='#374151' stroke-width='1.5'/>\" & "
                '"</svg>")'
            ),
        },
    ]

    # 3. Assemble all Tables (12 Gold + _Measures + 5 What-If + 1 Calc Group + 1 Field Param = 20 tables)
    tables: list[dict[str, Any]] = [
        {
            "name": "dim_fiscal_calendar",
            "dataCategory": "Time",
            "description": "[Empirical Fact] Conformed Custom 4-4-5 Fiscal Calendar (FY start 2024-02-04, 97 contiguous days).",
            "columns": [
                *_make_columns(dim_fiscal_cols, key_col="dt"),
                {
                    "type": "calculated",
                    "name": "Split Display",
                    "dataType": "string",
                    "expression": 'SWITCH(dim_fiscal_calendar[split_label], "train", "Training Window", "eval", "7-Day Eval Window", dim_fiscal_calendar[split_label])',
                    "summarizeBy": "none",
                },
            ],
            "partitions": _parquet_m_partition("dim_fiscal_calendar", dim_fiscal_cols),
        },
        {
            "name": "dim_city",
            "description": "[Empirical Fact] 18 marketplace cities with Module 0/4 April 18-23 rainstorm donor hygiene classification.",
            "columns": _make_columns(dim_city_cols, key_col="city_id"),
            "partitions": _parquet_m_partition("dim_city", dim_city_cols),
        },
        {
            "name": "dim_store",
            "description": "[Empirical Fact] 898 dark stores enriched with Module 5 Empirical Bayes Beta-Binomial chronic stockout posteriors.",
            "columns": _make_columns(dim_store_cols, key_col="store_id", hidden_cols={"city_id"}),
            "partitions": _parquet_m_partition("dim_store", dim_store_cols),
        },
        {
            "name": "dim_product",
            "description": "[Empirical Fact] 865 fresh grocery SKUs with 4-level merchandising hierarchy.",
            "columns": [
                *_make_columns(dim_product_cols, key_col="product_id"),
                {
                    "type": "calculated",
                    "name": "Category Display",
                    "dataType": "string",
                    "expression": '"Category " & FORMAT(dim_product[first_category_id], "00")',
                    "sortByColumn": "first_category_id",
                    "summarizeBy": "none",
                },
            ],
            "hierarchies": [
                {
                    "name": "Product Hierarchy",
                    "levels": [
                        {
                            "name": "Management Group",
                            "ordinal": 0,
                            "column": "management_group_label",
                        },
                        {"name": "First Category", "ordinal": 1, "column": "first_category_label"},
                        {"name": "Product", "ordinal": 2, "column": "product_label"},
                    ],
                }
            ],
            "partitions": _parquet_m_partition("dim_product", dim_product_cols),
        },
        {
            "name": "dim_rls_city_access",
            "isHidden": True,
            "description": "[Governance] Dynamic Row-Level Security mapping user_principal_name to permitted city_id scopes.",
            "columns": _make_columns(dim_rls_cols, hidden_cols={"city_id"}),
            "partitions": _parquet_m_partition("dim_rls_city_access", dim_rls_cols),
        },
        {
            "name": "fct_store_sku_daily",
            "description": "[Empirical Fact + MNAR Causal Recovery] 4.83M lean store-SKU-days using INT64 micro-units for exact conservation & <350 MB VertiPaq RAM.",
            "columns": _make_columns(
                fct_daily_cols, hidden_cols={"dt", "city_id", "store_id", "product_id"}
            ),
            "partitions": _parquet_m_partition("fct_store_sku_daily", fct_daily_cols),
        },
        {
            "name": "fct_city_sku_daily",
            "description": "[Empirical Fact] 293.7K city-SKU-day aggregates matching Module 3 Tier 1 MinT reconciliation grain.",
            "columns": _make_columns(
                fct_city_sku_cols, hidden_cols={"dt", "city_id", "product_id"}
            ),
            "partitions": _parquet_m_partition("fct_city_sku_daily", fct_city_sku_cols),
        },
        {
            "name": "fct_forecasts_store_sku",
            "description": "[Empirical Fact] 348.7K out-of-sample 7-day eval forecasts comparing Two-Tier MinT+WLS & Mondrian MAPIE vs. Naive baselines.",
            "columns": _make_columns(
                fct_forecast_cols, hidden_cols={"dt", "city_id", "store_id", "product_id"}
            ),
            "partitions": _parquet_m_partition("fct_forecasts_store_sku", fct_forecast_cols),
        },
        {
            "name": "fct_milp_allocation_eval",
            "description": "[Calibrated Simulation] 348.7K out-of-sample 7-day eval store-SKU allocations comparing HiGHS MILP vs. Naive Proportional.",
            "columns": _make_columns(
                fct_milp_cols, hidden_cols={"dt", "city_id", "store_id", "product_id"}
            ),
            "partitions": _parquet_m_partition("fct_milp_allocation_eval", fct_milp_cols),
        },
        {
            "name": "fct_causal_elasticity_summary",
            "description": "[Causal Estimate] Module 4 DoubleML PLR & Naive OLS discount elasticity benchmarks across strata + placebo.",
            "columns": [
                *_make_columns(fct_causal_cols),
                {
                    "type": "calculated",
                    "name": "Specification Display",
                    "dataType": "string",
                    "expression": 'SWITCH(fct_causal_elasticity_summary[label], "Real_Pooled_DoubleML_Recovered", "DoubleML Pooled (MNAR Recovered)", "Real_Pooled_DoubleML_Raw", "DoubleML Pooled (Raw Censored)", "Real_Planned_Activity1_Recovered", "DoubleML Planned Promo (MNAR)", "Real_Planned_Activity1_Raw", "DoubleML Planned Promo (Raw)", "Real_Unplanned_Activity0_Recovered", "DoubleML Unplanned Disc (MNAR)", "Real_Unplanned_Activity0_Raw", "DoubleML Unplanned Disc (Raw)", "Real_Placebo_Permuted_Discount", "Placebo Permuted Discount (Null)", "Simulator_DoubleML_Latent", "Simulator DoubleML (Ground Truth)", "Simulator_Naive_OLS", "Simulator Naive OLS (Biased)", SUBSTITUTE(fct_causal_elasticity_summary[label], "_", " "))',
                    "summarizeBy": "none",
                },
                {
                    "type": "calculated",
                    "name": "Method Display",
                    "dataType": "string",
                    "expression": 'SWITCH(fct_causal_elasticity_summary[method], "DoubleML_PLR_LightGBM_5fold", "DoubleML PLR (5-Fold LightGBM)", "Naive_OLS_Unadjusted", "Naive OLS (Unadjusted)", SUBSTITUTE(fct_causal_elasticity_summary[method], "_", " "))',
                    "summarizeBy": "none",
                },
                {
                    "type": "calculated",
                    "name": "Target Display",
                    "dataType": "string",
                    "expression": 'SWITCH(fct_causal_elasticity_summary[target_name], "log1p_mnar_recovered", "MNAR Latent Demand", "log1p_raw_sale", "Raw Censored POS", "permuted_treatment_null", "Permuted Null Placebo", "y_log_latent", "Simulated Latent Demand", SUBSTITUTE(fct_causal_elasticity_summary[target_name], "_", " "))',
                    "summarizeBy": "none",
                },
            ],
            "partitions": _parquet_m_partition("fct_causal_elasticity_summary", fct_causal_cols),
        },
        {
            "name": "fct_ascm_rainstorm_series",
            "description": "[Causal Estimate] Module 4 April 18-23 Southern rainstorm actual vs. Ridge ASCM + CUPAC counterfactual series.",
            "columns": [
                *_make_columns(fct_ascm_cols, hidden_cols={"dt"}),
                {
                    "type": "calculated",
                    "name": "Period Display",
                    "dataType": "string",
                    "expression": 'SWITCH(fct_ascm_rainstorm_series[period], "pre", "Pre-Storm Baseline", "storm", "Rainstorm Window (Apr 18-23)", fct_ascm_rainstorm_series[period])',
                    "summarizeBy": "none",
                },
            ],
            "partitions": _parquet_m_partition("fct_ascm_rainstorm_series", fct_ascm_cols),
        },
        {
            "name": "fct_qmc_convergence_ladder",
            "description": "[Calibrated Simulation] Module 5 24-replicate Scrambled Sobol QMC vs. Naive PRNG variance convergence ladder.",
            "columns": _make_columns(fct_qmc_cols),
            "partitions": _parquet_m_partition("fct_qmc_convergence_ladder", fct_qmc_cols),
        },
        {
            "name": "_Measures",
            "description": "Dedicated KPI table organized strictly by Epistemic Hygiene folders.",
            "columns": [
                {
                    "type": "calculatedTableColumn",
                    "name": "Placeholder",
                    "dataType": "int64",
                    "isHidden": True,
                    "sourceColumn": "[Value]",
                    "summarizeBy": "none",
                }
            ],
            "measures": measures,
            "partitions": [
                {
                    "name": "_Measures-calc",
                    "mode": "import",
                    "source": {"type": "calculated", "expression": 'ROW("Value", 1)'},
                }
            ],
        },
        # --- 5 What-If Margin & Spoilage Parameter Tables ---
        _what_if_table(
            "Param_UnitPrice",
            "Unit Price",
            "GENERATESERIES(8, 30, 1)",
            "double",
            "$#,##0.00",
            "[Calibrated Simulation] What-If fresh crate unit price parameter ($8-$30, default $18).",
        ),
        _what_if_table(
            "Param_GrossMarginPct",
            "Gross Margin Pct",
            "GENERATESERIES(0.20, 0.60, 0.02)",
            "double",
            "0.0%",
            "[Calibrated Simulation] What-If gross margin percentage parameter (20%-60%, default 40%).",
        ),
        _what_if_table(
            "Param_SpoilageSalvagePct",
            "Spoilage Salvage Pct",
            "GENERATESERIES(0.00, 0.40, 0.05)",
            "double",
            "0.0%",
            "[Calibrated Simulation] What-If end-of-day clearance salvage recovery parameter (0%-40%, default 15%).",
        ),
        _what_if_table(
            "Param_FixedDropCost",
            "Fixed Drop Cost",
            "GENERATESERIES(0.50, 6.00, 0.05)",
            "double",
            "$#,##0.00",
            "[Calibrated Simulation] What-If cold-chain tote drop cost parameter ($0.50-$6.00 in $0.05 steps, default $3.20).",
        ),
        _what_if_table(
            "Param_GoodwillPenalty",
            "Goodwill Penalty",
            "GENERATESERIES(0.00, 5.00, 0.05)",
            "double",
            "$#,##0.00",
            "[Calibrated Simulation] What-If per-unit stockout goodwill penalty parameter ($0.00-$5.00 in $0.05 steps, default $1.80).",
        ),
        # --- 1 Calculation Group (clean single-precedence time intelligence; KPI switching via FP_ExecutiveKPI) ---
        {
            "name": "CG_TimeIntelligence",
            "description": "Calculation Group providing Current, Prior 7D, WoW Delta, and WoW % across any selected measure.",
            "calculationGroup": {
                "precedence": 10,
                "calculationItems": [
                    {"name": "Current", "ordinal": 0, "expression": "SELECTEDMEASURE()"},
                    {
                        "name": "Prior 7D",
                        "ordinal": 1,
                        "expression": "CALCULATE(SELECTEDMEASURE(), DATEADD(dim_fiscal_calendar[dt], -7, DAY))",
                    },
                    {
                        "name": "WoW Delta",
                        "ordinal": 2,
                        "expression": "SELECTEDMEASURE() - CALCULATE(SELECTEDMEASURE(), DATEADD(dim_fiscal_calendar[dt], -7, DAY))",
                    },
                    {
                        "name": "WoW %",
                        "ordinal": 3,
                        "expression": "VAR _cur = SELECTEDMEASURE() VAR _prev = CALCULATE(SELECTEDMEASURE(), DATEADD(dim_fiscal_calendar[dt], -7, DAY)) RETURN DIVIDE(_cur - _prev, ABS(_prev))",
                        "formatStringDefinition": {"expression": '"+0.0%;-0.0%;0.0%"'},
                    },
                ],
            },
            "columns": [
                {
                    "name": "Time Horizon",
                    "dataType": "string",
                    "sourceColumn": "Name",
                    "sortByColumn": "Ordinal",
                },
                {
                    "name": "Ordinal",
                    "dataType": "int64",
                    "isHidden": True,
                    "sourceColumn": "Ordinal",
                    "summarizeBy": "none",
                },
            ],
            "partitions": [
                {
                    "name": "CG_TimeIntelligence-partition",
                    "mode": "import",
                    "source": {"type": "calculationGroup"},
                }
            ],
        },
        # --- 1 Field Parameter ---
        {
            "name": "FP_ExecutiveKPI",
            "description": "Field Parameter enabling dynamic executive KPI switching with clear epistemic prefixes.",
            "columns": [
                {
                    "type": "calculatedTableColumn",
                    "name": "KPI Label",
                    "dataType": "string",
                    "sourceColumn": "[Value1]",
                    "sortByColumn": "KPI Order",
                    "relatedColumnDetails": {"groupByColumns": [{"groupingColumn": "KPI Fields"}]},
                },
                {
                    "type": "calculatedTableColumn",
                    "name": "KPI Fields",
                    "dataType": "string",
                    "isHidden": True,
                    "sourceColumn": "[Value2]",
                    "sortByColumn": "KPI Order",
                    "extendedProperties": [
                        {
                            "type": "json",
                            "name": "ParameterMetadata",
                            "value": {"version": 3, "kind": 2},
                        }
                    ],
                },
                {
                    "type": "calculatedTableColumn",
                    "name": "KPI Order",
                    "dataType": "int64",
                    "isHidden": True,
                    "sourceColumn": "[Value3]",
                    "summarizeBy": "none",
                },
            ],
            "partitions": [
                {
                    "name": "FP_ExecutiveKPI-calc",
                    "mode": "import",
                    "source": {
                        "type": "calculated",
                        "expression": (
                            "{\n"
                            "    (\"[Empirical] Raw POS Sales Units\", NAMEOF('_Measures'[Raw POS Sales Units]), 0),\n"
                            "    (\"[Empirical] Open-Hour Stockout Rate %\", NAMEOF('_Measures'[Open-Hour Stockout Rate %]), 1),\n"
                            "    (\"[Causal] MNAR Recovered Demand Units\", NAMEOF('_Measures'[MNAR Recovered Demand Units]), 2),\n"
                            "    (\"[Sim] Dynamic MILP Margin ($)\", NAMEOF('_Measures'[Sim Dynamic MILP Margin ($)]), 3),\n"
                            "    (\"[Sim] Dynamic MILP Uplift ($)\", NAMEOF('_Measures'[Sim Dynamic MILP Margin Uplift ($)]), 4)\n"
                            "}"
                        ),
                    },
                }
            ],
        },
    ]

    # 4. Clean 1:N Single-Direction Star-Schema Relationships
    def _rel(
        name: str,
        from_t: str,
        from_c: str,
        to_t: str,
        to_c: str,
        *,
        is_active: bool = True,
        cross_filter: str = "oneDirection",
        sec_filter: str | None = None,
    ) -> dict[str, Any]:
        r: dict[str, Any] = {
            "name": name,
            "fromTable": from_t,
            "fromColumn": from_c,
            "toTable": to_t,
            "toColumn": to_c,
            "crossFilteringBehavior": cross_filter,
        }
        if not is_active:
            r["isActive"] = False
        if sec_filter:
            r["securityFilteringBehavior"] = sec_filter
        return r

    relationships = [
        # dim_store -> dim_city (clean snowflake or direct; keep direct 1:N to facts & inactive store->city to avoid ambiguity)
        _rel("rel_store_to_city", "dim_store", "city_id", "dim_city", "city_id", is_active=False),
        # fct_store_sku_daily -> 4 conformed dimensions
        _rel("rel_daily_to_calendar", "fct_store_sku_daily", "dt", "dim_fiscal_calendar", "dt"),
        _rel("rel_daily_to_city", "fct_store_sku_daily", "city_id", "dim_city", "city_id"),
        _rel("rel_daily_to_store", "fct_store_sku_daily", "store_id", "dim_store", "store_id"),
        _rel(
            "rel_daily_to_product", "fct_store_sku_daily", "product_id", "dim_product", "product_id"
        ),
        # fct_city_sku_daily -> 3 conformed dimensions
        _rel("rel_citysku_to_calendar", "fct_city_sku_daily", "dt", "dim_fiscal_calendar", "dt"),
        _rel("rel_citysku_to_city", "fct_city_sku_daily", "city_id", "dim_city", "city_id"),
        _rel(
            "rel_citysku_to_product",
            "fct_city_sku_daily",
            "product_id",
            "dim_product",
            "product_id",
        ),
        # fct_forecasts_store_sku -> 4 conformed dimensions
        _rel("rel_fcst_to_calendar", "fct_forecasts_store_sku", "dt", "dim_fiscal_calendar", "dt"),
        _rel("rel_fcst_to_city", "fct_forecasts_store_sku", "city_id", "dim_city", "city_id"),
        _rel("rel_fcst_to_store", "fct_forecasts_store_sku", "store_id", "dim_store", "store_id"),
        _rel(
            "rel_fcst_to_product",
            "fct_forecasts_store_sku",
            "product_id",
            "dim_product",
            "product_id",
        ),
        # fct_milp_allocation_eval -> 4 conformed dimensions
        _rel("rel_milp_to_calendar", "fct_milp_allocation_eval", "dt", "dim_fiscal_calendar", "dt"),
        _rel("rel_milp_to_city", "fct_milp_allocation_eval", "city_id", "dim_city", "city_id"),
        _rel("rel_milp_to_store", "fct_milp_allocation_eval", "store_id", "dim_store", "store_id"),
        _rel(
            "rel_milp_to_product",
            "fct_milp_allocation_eval",
            "product_id",
            "dim_product",
            "product_id",
        ),
        # fct_ascm_rainstorm_series -> dim_fiscal_calendar
        _rel(
            "rel_ascm_to_calendar", "fct_ascm_rainstorm_series", "dt", "dim_fiscal_calendar", "dt"
        ),
        # Dynamic RLS security bridge: dim_rls_city_access (many) -> dim_city (one) with security filter propagation
        _rel(
            "rel_rls_to_city",
            "dim_rls_city_access",
            "city_id",
            "dim_city",
            "city_id",
            cross_filter="bothDirections",
            sec_filter="bothDirections",
        ),
    ]

    # 5. Dynamic Row-Level Security (RLS)
    roles = [
        {
            "name": "Regional_City_Manager",
            "description": "Dynamic RLS filtering cities and all downstream facts by logged-in USERPRINCIPALNAME() via dim_rls_city_access.",
            "modelPermission": "read",
            "tablePermissions": [
                {
                    "name": "dim_rls_city_access",
                    "filterExpression": "[user_principal_name] = USERPRINCIPALNAME()",
                }
            ],
        }
    ]

    return {
        "name": "omnimarket",
        "compatibilityLevel": 1567,
        "model": {
            "culture": "en-US",
            "discourageImplicitMeasures": True,
            "sourceQueryCulture": "en-US",
            "dataAccessOptions": {
                "legacyRedirects": True,
                "returnErrorValuesAsNull": True,
            },
            "defaultPowerBIDataSourceVersion": "powerBI_V3",
            "expressions": [
                {
                    "name": "GoldDataRoot",
                    "kind": "m",
                    "description": "Parameterized directory containing lean DuckDB-exported Gold Parquet tables (data/bi/gold_parquet).",
                    "expression": f'"{gold_data_root_default}" meta [IsParameterQuery=true, Type="Text", IsParameterQueryRequired=true]',
                    "annotations": [{"name": "PBI_ResultType", "value": "Text"}],
                }
            ],
            "tables": tables,
            "relationships": relationships,
            "roles": roles,
            "annotations": [
                {
                    "name": "PBI_QueryOrder",
                    "value": '["GoldDataRoot","dim_fiscal_calendar","dim_city","dim_store","dim_product","dim_rls_city_access","fct_store_sku_daily","fct_city_sku_daily","fct_forecasts_store_sku","fct_milp_allocation_eval","fct_causal_elasticity_summary","fct_ascm_rainstorm_series","fct_qmc_convergence_ladder"]',
                },
                {"name": "__PBI_TimeIntelligenceEnabled", "value": "0"},
                {
                    "name": "OME_EpistemicHygiene",
                    "value": "Strict_Empirical_Causal_Simulation_Separation",
                },
                {"name": "OME_VertiPaqBudgetMB", "value": "350"},
            ],
        },
    }


def _find_tabular_editor_exe() -> Path | None:
    """Locate Tabular Editor 2 CLI binary on Windows."""
    on_path = shutil.which("TabularEditor") or shutil.which("TabularEditor.exe")
    if on_path:
        return Path(on_path)
    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        winget_root = Path(local_app) / "Microsoft" / "WinGet" / "Packages"
        if winget_root.exists():
            matches = list(winget_root.rglob("TabularEditor.exe"))
            if matches:
                return matches[0]
    for candidate in [
        Path(r"C:\Program Files (x86)\Tabular Editor\TabularEditor.exe"),
        Path(r"C:\Program Files\Tabular Editor\TabularEditor.exe"),
    ]:
        if candidate.exists():
            return candidate
    return None


def _write_pbip_and_report_shell(bi_root: Path) -> None:
    """Write Git-native PBIP project descriptor, PBISM v4.0, and 4-page PBIR report shell."""
    sm_dir = bi_root / "omnimarket.SemanticModel"
    rep_dir = bi_root / "omnimarket.Report"
    sm_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)

    pbip = {
        "$schema": "https://developer.microsoft.com/json-schemas/fabric/pbip/pbipProperties/1.0.0/schema.json",
        "version": "1.0",
        "artifacts": [{"report": {"path": "omnimarket.Report"}}],
        "settings": {"enableAutoRecovery": True},
    }
    (bi_root / "omnimarket.pbip").write_text(json.dumps(pbip, indent=2) + "\n", encoding="utf-8")

    sm_platform = {
        "$schema": "https://developer.microsoft.com/json-schemas/fabric/gitIntegration/platformProperties/2.0.0/schema.json",
        "metadata": {"type": "SemanticModel", "displayName": "omnimarket"},
        "config": {"version": "2.0", "logicalId": "00000000-0000-0000-0000-000000000101"},
    }
    (sm_dir / ".platform").write_text(json.dumps(sm_platform, indent=2) + "\n", encoding="utf-8")

    pbism = {
        "$schema": "https://developer.microsoft.com/json-schemas/fabric/item/semanticModel/definitionProperties/1.0.0/schema.json",
        "version": "4.0",
        "settings": {},
    }
    (sm_dir / "definition.pbism").write_text(json.dumps(pbism, indent=2) + "\n", encoding="utf-8")

    write_p1_pbir_report(bi_root)


def build_pbip_and_run_bpa(
    settings: Settings,
    *,
    portable_dataroot: bool = True,
    console: Console | None = None,
) -> dict[str, Any]:
    """Compile PBIP/TMDL via real Tabular Editor 2 CLI, execute C# scripts & run BPA audit."""
    out = console or Console()
    t0 = time.perf_counter()
    bi_root = (settings.repo_root / "bi").resolve()
    tmdl_dir = bi_root / "omnimarket.SemanticModel" / "definition"
    bpa_rules = bi_root / "bpa" / "omnimarket_bpa_rules.json"
    scripts = [
        bi_root / "scripts" / "01_apply_bpa_fixes.csx",
        bi_root / "scripts" / "02_create_calc_groups_and_format.csx",
        bi_root / "scripts" / "03_audit_epistemic_tags.csx",
    ]

    _write_pbip_and_report_shell(bi_root)

    gold_parquet_dir = resolve_p1_gold_data_root(settings, portable=portable_dataroot)
    tmsl = build_tmsl_model_dict(gold_parquet_dir)

    te_exe = _find_tabular_editor_exe()
    if te_exe is None:
        raise RuntimeError(
            "TabularEditor.exe not found. Install via: "
            "winget install --exact --id TabularEditor.TabularEditor.2 --skip-dependencies"
        )

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_bim = Path(tmpdir) / "omnimarket.bim"
        tmp_bim.write_text(json.dumps(tmsl, indent=2), encoding="utf-8")

        if tmdl_dir.exists():
            shutil.rmtree(tmdl_dir)
        tmdl_dir.mkdir(parents=True, exist_ok=True)

        # Step 1: Execute all 3 C# automation/governance scripts + compile canonical TMDL!
        cmd_build = [
            str(te_exe),
            str(tmp_bim),
            "-S",
            *[str(s) for s in scripts],
            "-TMDL",
            str(tmdl_dir),
            "-V",
        ]
        res_build = subprocess.run(cmd_build, capture_output=True, text=True, check=False)
        out.print(f"[cyan]Tabular Editor 2 TMDL Build exit={res_build.returncode}[/cyan]")
        if res_build.stdout.strip():
            out.print(res_build.stdout.strip())
        if res_build.returncode != 0:
            raise RuntimeError(
                f"Tabular Editor 2 build failed (exit {res_build.returncode}):\n"
                f"STDOUT: {res_build.stdout}\nSTDERR: {res_build.stderr}"
            )

        # Step 2: Run REAL Best Practice Analyzer against the compiled TMDL semantic model!
        cmd_bpa = [
            str(te_exe),
            str(tmdl_dir),
            "-AX",
            str(bpa_rules),
            "-V",
        ]
        res_bpa = subprocess.run(cmd_bpa, capture_output=True, text=True, check=False)
        bpa_stdout = res_bpa.stdout.strip()
        bpa_stderr = res_bpa.stderr.strip()

    bpa_lines = [ln for ln in bpa_stdout.splitlines() if ln.strip()]
    violation_lines = [
        ln
        for ln in bpa_lines
        if "violates rule" in ln.lower() or "##vso[task.logissue" in ln.lower()
    ]
    critical_violations = [
        ln for ln in violation_lines if "type=error" in ln.lower() or "severity 3" in ln.lower()
    ]

    tmdl_files = sorted(p.relative_to(bi_root).as_posix() for p in tmdl_dir.rglob("*.tmdl"))
    elapsed = round(time.perf_counter() - t0, 2)

    report = {
        "module": "mod-06-pbip-tmdl-bpa",
        "generated_utc": datetime.now(UTC).isoformat(),
        "elapsed_seconds": elapsed,
        "tabular_editor_exe": str(te_exe),
        "pbip_path": str((bi_root / "omnimarket.pbip").relative_to(settings.repo_root).as_posix()),
        "tmdl_file_count": len(tmdl_files),
        "tmdl_files": tmdl_files,
        "bpa_exit_code": int(res_bpa.returncode),
        "bpa_total_violations": len(violation_lines),
        "bpa_critical_violations": len(critical_violations),
        "bpa_violation_lines": violation_lines,
        "bpa_raw_stdout": bpa_stdout,
        "bpa_raw_stderr": bpa_stderr,
        "bpa_pass": len(violation_lines) == 0 and res_bpa.returncode == 0,
    }
    settings.audits_dir.mkdir(parents=True, exist_ok=True)
    report_path = settings.audits_dir / "mod06_tabular_editor_bpa_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    out.print(
        f"[bold green]Compiled {len(tmdl_files)} TMDL files in {elapsed}s | "
        f"Real Tabular Editor 2 BPA violations={len(violation_lines)} "
        f"(critical={len(critical_violations)}) -> {report_path}[/bold green]"
    )
    if violation_lines:
        for vl in violation_lines:
            out.print(f"[yellow]{vl}[/yellow]")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build or configure local GoldDataRoot for bi/omnimarket.SemanticModel/."
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--set-local-dataroot",
        action="store_true",
        help="Write this machine's resolved POSIX Gold Parquet path into expressions.tmdl.",
    )
    group.add_argument(
        "--portable-dataroot",
        action="store_true",
        help="Write OS-agnostic placeholder token into expressions.tmdl (zero local paths).",
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default=None,
        help="Explicit absolute GoldDataRoot path to write when using --set-local-dataroot.",
    )
    args = parser.parse_args()
    settings = Settings.from_env()
    if args.set_local_dataroot:
        written = write_p1_expressions_tmdl(settings, data_root=args.data_root, portable=False)
        print(f"Updated expressions.tmdl GoldDataRoot -> {written}")
        return 0
    if args.portable_dataroot:
        written = write_p1_expressions_tmdl(settings, portable=True)
        print(f"Updated expressions.tmdl GoldDataRoot -> {written}")
        return 0
    build_pbip_and_run_bpa(settings, portable_dataroot=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
