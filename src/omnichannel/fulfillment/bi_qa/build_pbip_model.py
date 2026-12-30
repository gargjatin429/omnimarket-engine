"""Git-Native PBIP / TMDL Fulfillment Control Tower Builder & Tabular Editor 2 BPA Runner (`P2-M5`).

Creates a completely isolated Power BI Project under `bi/omnimarket_fulfillment/`:
  - `omnimarket_fulfillment.pbip` (opens natively in Power BI Desktop)
  - `omnimarket_fulfillment.SemanticModel/` (TMDL compiled via Tabular Editor 2.29.0 CLI)
  - `omnimarket_fulfillment.Report/` (honest empty 4-page PBIR report shell ready for visual authoring)
  - `dax/fulfillment_benchmark_queries.dax` (ready-to-run DAX Studio DMV & timing queries)

Built with every Pillar 1 BI audit lesson baked in:
  - 100% Epistemic Hygiene tags (`[Empirical Fact]` / `[Calibrated Simulation]`) on all measures.
  - Explicit `ISBLANK()` guards on all 3 inline DAX `<svg>` micro-visuals.
  - Zero conflicting `SELECTEDMEASURE()` calculation groups.
  - What-If sliders aligned to `$8/$12` (`GENERATESERIES(4, 20, 2)`) and `$5/$10/$20`
    (`GENERATESERIES(5, 25, 5)`), explicitly noting static re-pricing in descriptions.
  - All relationships single-direction 1:N, all fact FKs hidden, all `*_id` `SummarizeBy = None`,
    Auto Date/Time disabled, `DIVIDE()` used everywhere, and Dynamic RLS role `CityManagerRLS`.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import polars as pl

from omnichannel.config import Settings
from omnichannel.fulfillment.bi_qa.build_pbir_visuals import write_fulfillment_pbir_visuals

PORTABLE_SEMANTIC_EXPORT_ROOT = "<SET_LOCAL_DATA_ROOT>/data/gold/lade_semantic"


def resolve_p2_semantic_root(semantic_export_dir: Path, *, portable: bool = False) -> str:
    """Return POSIX absolute path for local Power BI Refresh, or an OS-agnostic placeholder."""
    if portable:
        return PORTABLE_SEMANTIC_EXPORT_ROOT
    return semantic_export_dir.resolve().as_posix()


def write_p2_expressions_tmdl(
    repo_root: Path | None = None,
    *,
    data_root: str | None = None,
    portable: bool = False,
) -> str:
    """Write `expressions.tmdl` for `bi/omnimarket_fulfillment/` with validated `SemanticExportRoot`."""
    root = repo_root or Settings.from_env().repo_root
    sm_def = (
        root
        / "bi"
        / "omnimarket_fulfillment"
        / "omnimarket_fulfillment.SemanticModel"
        / "definition"
    )
    default_dir = root / "data" / "gold" / "lade_semantic"
    resolved = data_root or resolve_p2_semantic_root(default_dir, portable=portable)
    normalized = resolved.strip().replace("\\", "/").rstrip("/")
    if not portable and not (
        normalized.startswith("/")
        or (len(normalized) >= 3 and normalized[0].isalpha() and normalized[1:3] == ":/")
    ):
        raise ValueError(
            f"Power BI File.Contents() requires an absolute SemanticExportRoot path, got {normalized!r}"
        )

    expr_text = "\n".join(
        [
            f'expression SemanticExportRoot = "{normalized}" meta [IsParameterQuery=true, Type="Text", IsParameterQueryRequired=true]',
            "\tannotation PBI_ResultType = Text",
            "",
        ]
    )
    sm_def.mkdir(parents=True, exist_ok=True)
    (sm_def / "expressions.tmdl").write_text(expr_text, encoding="utf-8")
    return normalized


def find_tabular_editor_exe() -> Path | None:
    """Locate local Windows Tabular Editor 2 CLI executable."""
    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        winget_dir = Path(local_app) / "Microsoft" / "WinGet" / "Packages"
        if winget_dir.is_dir():
            for match in winget_dir.rglob("TabularEditor.exe"):
                if match.is_file():
                    return match
    which_te = shutil.which("TabularEditor.exe")
    return Path(which_te) if which_te else None


def _polars_to_bim_dtype(dtype: pl.DataType) -> str:
    if dtype in (pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64):
        return "int64"
    if dtype in (pl.Float32, pl.Float64):
        return "double"
    if dtype == pl.Boolean:
        return "boolean"
    return "string"


def _build_parquet_table_bim(
    table_name: str,
    parquet_path: Path,
    *,
    hidden_cols: frozenset[str] = frozenset(),
    calculated_cols: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    schema = pl.read_parquet_schema(parquet_path)
    columns: list[dict[str, Any]] = []
    for col_name, dtype in schema.items():
        bim_type = _polars_to_bim_dtype(dtype)
        col_def: dict[str, Any] = {
            "name": col_name,
            "dataType": bim_type,
            "sourceColumn": col_name,
        }
        if col_name in hidden_cols:
            col_def["isHidden"] = True
        if col_name.endswith("_id") or col_name in ("accept_hour", "region_id"):
            col_def["summarizeBy"] = "none"
        columns.append(col_def)
    if calculated_cols:
        columns.extend(calculated_cols)

    m_expr = [
        "let",
        '    RootClean = Text.TrimEnd(Text.Replace(Text.Trim(SemanticExportRoot), "\\", "/"), "/"),',
        f'    Source = Parquet.Document(File.Contents(RootClean & "/{table_name}.parquet"), [Compression=null, LegacyColumnNameEncoding=false, MaxDepth=null])',
        "in",
        "    Source",
    ]
    return {
        "name": table_name,
        "columns": columns,
        "partitions": [
            {
                "name": f"{table_name}_parquet",
                "mode": "import",
                "source": {"type": "m", "expression": m_expr},
            }
        ],
    }


def _build_measures() -> list[dict[str, Any]]:
    """Return 21 epistemically tagged DAX measures (0 raw `/` divisions, ISBLANK-guarded SVGs)."""
    return [
        # --- [Empirical Fact] Fulfillment & Dwell Measures ---
        {
            "name": "Total Fulfillment Orders",
            "expression": "SUM(fact_h3_hourly_ops[order_count])",
            "formatString": "#,0",
            "displayFolder": "01 Fulfillment Ops",
            "description": "[Empirical Fact] Exact INT64 total clean orders across all 5 LaDe cities (10,650,805).",
        },
        {
            "name": "Mean Active Dwell (min)",
            "expression": "DIVIDE(SUM(fact_h3_hourly_ops[sum_active_dwell_sec]), SUM(fact_h3_hourly_ops[order_count]) * 60)",
            "formatString": "#,0.00",
            "displayFolder": "01 Fulfillment Ops",
            "description": "[Empirical Fact] Mean operating dwell minutes under the primary 08:00-20:00 7-day clock.",
        },
        {
            "name": "Mean Naive Raw Elapsed (min)",
            "expression": "DIVIDE(SUM(fact_h3_hourly_ops[sum_raw_elapsed_sec]), SUM(fact_h3_hourly_ops[order_count]) * 60)",
            "formatString": "#,0.00",
            "displayFolder": "01 Fulfillment Ops",
            "description": "[Empirical Fact] Naive wall-clock elapsed minutes including overnight sleep hours.",
        },
        {
            "name": "Naive vs Active Dwell Ratio",
            "expression": "DIVIDE([Mean Naive Raw Elapsed (min)], [Mean Active Dwell (min)])",
            "formatString": '0.00"x"',
            "displayFolder": "01 Fulfillment Ops",
            "description": "[Empirical Fact] Ratio of naive wall-clock elapsed time to primary 08:00-20:00 active dwell.",
        },
        {
            "name": "Pickup Late SLA Breach %",
            "expression": 'DIVIDE(CALCULATE(SUM(fact_h3_hourly_ops[late_breach_count]), fact_h3_hourly_ops[scenario] = "pickup"), CALCULATE(SUM(fact_h3_hourly_ops[order_count]), fact_h3_hourly_ops[scenario] = "pickup"))',
            "formatString": "0.00%",
            "displayFolder": "01 Fulfillment Ops",
            "description": "[Empirical Fact] True late pickup SLA breach rate (finish_ts > time_window_end_ts); early pickups excluded.",
        },
        {
            "name": "Pickup Early Completion %",
            "expression": 'DIVIDE(CALCULATE(SUM(fact_h3_hourly_ops[early_pickup_count]), fact_h3_hourly_ops[scenario] = "pickup"), CALCULATE(SUM(fact_h3_hourly_ops[order_count]), fact_h3_hourly_ops[scenario] = "pickup"))',
            "formatString": "0.00%",
            "displayFolder": "01 Fulfillment Ops",
            "description": "[Empirical Fact] Share of LaDe-P pickups completed prior to promised time_window_start_ts.",
        },
        {
            "name": "Order-Weighted OSM Road Coverage %",
            "expression": "DIVIDE(CALCULATE(SUM(dim_h3_zone[total_orders]), dim_h3_zone[road_segment_count] > 0), SUM(dim_h3_zone[total_orders]))",
            "formatString": "0.00%",
            "displayFolder": "01 Fulfillment Ops",
            "description": "[Empirical Fact] Share of orders located in H3 Res-8 hexagons matched to 5-city EPSG:3857 OSM road segments.",
        },
        {
            "name": "Trajectory Stationary Dwell %",
            "expression": "DIVIDE(AVERAGE(fact_trajectory_kinematics_summary[stationary_dwell_pct]), 100)",
            "formatString": "0.00%",
            "displayFolder": "01 Fulfillment Ops",
            "description": "[Empirical Fact] Independent 51.12M-ping 20s trajectory benchmark (Mar-Apr, zero fake joins): stationary share (< 0.5 m/s).",
        },
        # --- [Empirical Fact] Conformal ETA & R-Vine Tail Risk ---
        {
            "name": "Mondrian CQR Coverage %",
            "expression": 'DIVIDE(CALCULATE(SUMX(fact_conformal_eta_strata, fact_conformal_eta_strata[coverage_pct] * fact_conformal_eta_strata[n_test_orders]), fact_conformal_eta_strata[method_key] = "mondrian_cqr_sota"), CALCULATE(SUM(fact_conformal_eta_strata[n_test_orders]), fact_conformal_eta_strata[method_key] = "mondrian_cqr_sota") * 100)',
            "formatString": "0.00%",
            "displayFolder": "02 Conformal ETA & Tail Risk",
            "description": "[Empirical Fact] Order-weighted Out-of-Time October 90% Mondrian CQR coverage across 2.22M held-out orders.",
        },
        {
            "name": "Mondrian CQR Mean Width (min)",
            "expression": 'DIVIDE(CALCULATE(SUMX(fact_conformal_eta_strata, fact_conformal_eta_strata[mean_width_min] * fact_conformal_eta_strata[n_test_orders]), fact_conformal_eta_strata[method_key] = "mondrian_cqr_sota"), CALCULATE(SUM(fact_conformal_eta_strata[n_test_orders]), fact_conformal_eta_strata[method_key] = "mondrian_cqr_sota"))',
            "formatString": "#,0.0",
            "displayFolder": "02 Conformal ETA & Tail Risk",
            "description": "[Empirical Fact] Order-weighted mean 90% Mondrian CQR prediction interval width in minutes.",
        },
        {
            "name": "Mondrian CQR Winkler Score",
            "expression": 'CALCULATE(AVERAGE(fact_conformal_eta_strata[global_winkler_score_min]), fact_conformal_eta_strata[method_key] = "mondrian_cqr_sota")',
            "formatString": "#,0.0",
            "displayFolder": "02 Conformal ETA & Tail Risk",
            "description": "[Empirical Fact] Proper Winkler Interval Score (alpha=0.10, lower is better) on 2.22M Oct orders (5-city global benchmark; intentionally constant across city/leg slices).",
        },
        {
            "name": "R-Vine OOT Log-Likelihood",
            "expression": 'CALCULATE(MAX(fact_rvine_tail_risk[oot_loglik]), fact_rvine_tail_risk[model_name] = "SOTA R-Vine Pair-Copula")',
            "formatString": "#,0.0",
            "displayFolder": "02 Conformal ETA & Tail Risk",
            "description": "[Empirical Fact] Out-of-Time Log-Likelihood of 4D R-Vine Copula on 239,605 held-out Sept-Oct H3-hours.",
        },
        {
            "name": "EB Mean Courier Breach %",
            "expression": "AVERAGE(fact_eb_courier_sla[eb_posterior_rate])",
            "formatString": "0.00%",
            "displayFolder": "02 Conformal ETA & Tail Risk",
            "description": "[Empirical Fact] Mean unrounded Empirical Bayes Beta-Binomial posterior SLA breach rate across 14,292 couriers.",
        },
        {
            "name": "Conformal Mean Width (min)",
            "expression": "DIVIDE(SUMX(fact_conformal_eta_strata, fact_conformal_eta_strata[mean_width_min] * fact_conformal_eta_strata[n_test_orders]), SUM(fact_conformal_eta_strata[n_test_orders]))",
            "formatString": "#,0.0",
            "displayFolder": "02 Conformal ETA & Tail Risk",
            "description": "[Empirical Fact] Order-weighted mean 90% prediction interval width in minutes across selected conformal methods.",
        },
        {
            "name": "Conformal Winkler Score (min)",
            "expression": "AVERAGE(fact_conformal_eta_strata[global_winkler_score_min])",
            "formatString": "#,0.0",
            "displayFolder": "02 Conformal ETA & Tail Risk",
            "description": "[Empirical Fact] Proper Winkler Interval Score (alpha=0.10, lower is better) across selected conformal methods (5-city global benchmark; intentionally constant across city/leg slices).",
        },
        {
            "name": "ETA Ablation MAE (min)",
            "expression": "AVERAGE(fact_eta_ablation[mae_min])",
            "formatString": "#,0.0",
            "displayFolder": "02 Conformal ETA & Tail Risk",
            "description": "[Empirical Fact] Held-out October ETA Mean Absolute Error (minutes) by spatial/OSM feature tier.",
        },
        {
            "name": "ETA Ablation Median AE (min)",
            "expression": "AVERAGE(fact_eta_ablation[median_ae_min])",
            "formatString": "#,0.0",
            "displayFolder": "02 Conformal ETA & Tail Risk",
            "description": "[Empirical Fact] Held-out October ETA Median Absolute Error (minutes) by spatial/OSM feature tier.",
        },
        {
            "name": "R-Vine 3-Way Tail Prob %",
            "expression": "AVERAGE(fact_rvine_tail_risk[p_surge_load_dwell_3way])",
            "formatString": "0.000%",
            "displayFolder": "02 Conformal ETA & Tail Risk",
            "description": "[Empirical Fact] Joint 3-way extreme surge + load + dwell tail probability across R-Vine and baseline models.",
        },
        {
            "name": "R-Vine 4-Way Co-Crash Prob %",
            "expression": "AVERAGE(fact_rvine_tail_risk[p_all_4_co_crash])",
            "formatString": "0.0000%",
            "displayFolder": "02 Conformal ETA & Tail Risk",
            "description": "[Empirical Fact] Joint 4-way extreme co-crash tail probability across R-Vine and baseline models.",
        },
        {
            "name": "R-Vine Model OOT LogLik",
            "expression": "MAX(fact_rvine_tail_risk[oot_loglik])",
            "formatString": "#,0.0",
            "displayFolder": "02 Conformal ETA & Tail Risk",
            "description": "[Empirical Fact] Out-of-Time Log-Likelihood on 239,605 held-out Sept-Oct H3-hours by copula model.",
        },
        # --- [Calibrated Simulation] Erlang-X MILP Staffing & Static Re-Pricing Sliders ---
        {
            "name": "Selected Hourly Wage ($)",
            "expression": "SELECTEDVALUE(Param_HourlyWageUSD[HourlyWageUSD], 8)",
            "formatString": "$#,0",
            "displayFolder": "03 Erlang-X Staffing Simulator",
            "description": "[Calibrated Simulation] Disconnected What-If courier hourly wage slider (default $8/hr; step $2 covering $8/$12 grid).",
        },
        {
            "name": "Selected SLA Penalty ($)",
            "expression": "SELECTEDVALUE(Param_SlaPenaltyUSD[SlaPenaltyUSD], 10)",
            "formatString": "$#,0",
            "displayFolder": "03 Erlang-X Staffing Simulator",
            "description": "[Calibrated Simulation] Disconnected What-If per-breach SLA penalty slider (default $10; step $5 covering $5/$10/$20 grid).",
        },
        {
            "name": "What-If SOTA Total Cost ($)",
            "expression": "VAR _wage_mult = DIVIDE([Selected Hourly Wage ($)], 8) VAR _pen_mult = DIVIDE([Selected SLA Penalty ($)], 10) RETURN SUMX(fact_staffing_erlang_milp, fact_staffing_erlang_milp[sota_wage_cost] * _wage_mult + fact_staffing_erlang_milp[sota_penalty_cost] * _pen_mult)",
            "formatString": "$#,0",
            "displayFolder": "03 Erlang-X Staffing Simulator",
            "description": "[Calibrated Simulation] Static re-pricing of frozen base-case ($8/hr, $10/breach) Erlang-X MILP shifts at selected What-If sliders (for exact re-optimized schedules, slice fact_staffing_sensitivity_grid).",
        },
        {
            "name": "Base Case SOTA Total Cost ($)",
            "expression": "SUM(fact_staffing_erlang_milp[sota_total_cost])",
            "formatString": "$#,0",
            "displayFolder": "03 Erlang-X Staffing Simulator",
            "description": "[Calibrated Simulation] Out-of-Time October total cost (wage + SLA penalty) for SOTA Erlang-X MILP at base case ($8/hr, $10/breach).",
        },
        {
            "name": "Base Case Savings vs PSA Erlang-C ($)",
            "expression": "SUM(fact_staffing_erlang_milp[psa_total_cost]) - SUM(fact_staffing_erlang_milp[sota_total_cost])",
            "formatString": "$#,0",
            "displayFolder": "03 Erlang-X Staffing Simulator",
            "description": "[Calibrated Simulation] Out-of-Time October total cost savings of SOTA Erlang-X MILP over Pointwise Stationary Erlang-C at base case ($8/hr, $10/breach).",
        },
        {
            "name": "Base Case PSA Erlang-C Cost ($)",
            "expression": "SUM(fact_staffing_erlang_milp[psa_total_cost])",
            "formatString": "$#,0",
            "displayFolder": "03 Erlang-X Staffing Simulator",
            "description": "[Calibrated Simulation] Out-of-Time October total cost for Pointwise Stationary Approximation Erlang-C at base case ($8/hr, $10/breach).",
        },
        {
            "name": "Base Case Flat Erlang-C Cost ($)",
            "expression": "SUM(fact_staffing_erlang_milp[flat_total_cost])",
            "formatString": "$#,0",
            "displayFolder": "03 Erlang-X Staffing Simulator",
            "description": "[Calibrated Simulation] Out-of-Time October total cost for Flat Erlang-C baseline at base case ($8/hr, $10/breach).",
        },
        {
            "name": "Base Case SOTA SLA %",
            "expression": "DIVIDE(SUMX(fact_staffing_erlang_milp, fact_staffing_erlang_milp[sota_sla_pct] * fact_staffing_erlang_milp[oct_orders]), SUM(fact_staffing_erlang_milp[oct_orders]) * 100)",
            "formatString": "0.00%",
            "displayFolder": "03 Erlang-X Staffing Simulator",
            "description": "[Calibrated Simulation] Order-weighted Out-of-Time October SLA attainment for SOTA Erlang-X MILP at base case ($8/hr, $10/breach).",
        },
        {
            "name": "Grid SOTA Cost ($)",
            "expression": "SUM(fact_staffing_sensitivity_grid[sota_erlang_x_total_cost])",
            "formatString": "$#,0",
            "displayFolder": "03 Erlang-X Staffing Simulator",
            "description": "[Calibrated Simulation] Exact re-solved HiGHS MILP SOTA total cost across the 6-point wage/penalty sensitivity grid.",
        },
        {
            "name": "Grid Savings vs PSA ($)",
            "expression": "SUM(fact_staffing_sensitivity_grid[sota_savings_vs_psa_usd])",
            "formatString": "$#,0",
            "displayFolder": "03 Erlang-X Staffing Simulator",
            "description": "[Calibrated Simulation] Exact re-solved HiGHS MILP savings over PSA Erlang-C across the 6-point sensitivity grid.",
        },
        {
            "name": "Grid Savings vs PSA %",
            "expression": "DIVIDE(AVERAGE(fact_staffing_sensitivity_grid[sota_savings_vs_psa_pct]), 100)",
            "formatString": "0.00%",
            "displayFolder": "03 Erlang-X Staffing Simulator",
            "description": "[Calibrated Simulation] Exact re-solved HiGHS MILP percentage savings over PSA Erlang-C across the 6-point sensitivity grid.",
        },
        {
            "name": "Grid SOTA SLA %",
            "expression": "DIVIDE(AVERAGE(fact_staffing_sensitivity_grid[sota_erlang_x_sla_pct]), 100)",
            "formatString": "0.00%",
            "displayFolder": "03 Erlang-X Staffing Simulator",
            "description": "[Calibrated Simulation] Exact re-solved HiGHS MILP OOT SLA attainment across the 6-point sensitivity grid.",
        },
        # --- [Empirical Fact] Pillar 2 Governance & SLA Triage ---
        {
            "name": "P2 SLA Gates Passed",
            "expression": "SUM(fact_incident_triage_gates[passed_flag])",
            "formatString": "#,0",
            "displayFolder": "05 Privacy & Governance",
            "description": "[Empirical Fact] Count of Pillar 2 automated governance SLA gates passing across P2-M0 through P2-M5.",
        },
        {
            "name": "P2 SLA Pass Rate",
            "expression": "DIVIDE(SUM(fact_incident_triage_gates[passed_flag]), COUNTROWS(fact_incident_triage_gates))",
            "formatString": "0.0%",
            "displayFolder": "05 Privacy & Governance",
            "description": "[Empirical Fact] Share of Pillar 2 automated SLA governance gates passing across P2-M0 through P2-M5.",
        },
        {
            "name": "P2 SLA Status Color Hex",
            "expression": 'IF(MIN(fact_incident_triage_gates[passed_flag]) = 1, "#15803D", "#B91C1C")',
            "formatString": "@",
            "displayFolder": "05 Privacy & Governance",
            "description": "[Empirical Fact] Conditional status hex color (#15803D Pass, #B91C1C Fail) for Pillar 2 SLA KPI cards.",
        },
        # --- Inline DAX <svg> Micro-Visuals (ALL guarded with ISBLANK!) ---
        {
            "name": "SVG_Dwell_Bullet_Chart",
            "expression": (
                "VAR _eff = [Mean Active Dwell (min)] "
                "VAR _raw = [Mean Naive Raw Elapsed (min)] "
                "RETURN IF(ISBLANK(_eff) || ISBLANK(_raw) || _raw <= 0, BLANK(), "
                "VAR _w = INT(MIN(100, MAX(4, DIVIDE(_eff, _raw) * 100))) "
                'RETURN "data:image/svg+xml;utf8," & '
                "\"<svg xmlns='http://www.w3.org/2000/svg' width='120' height='18'>\" & "
                "\"<rect x='0' y='4' width='100' height='10' fill='#E2E8F0' rx='2'/>\" & "
                "\"<rect x='0' y='4' width='\" & _w & \"' height='10' fill='#2563EB' rx='2'/>\" & "
                "\"<line x1='100' y1='2' x2='100' y2='16' stroke='#DC2626' stroke-width='2'/>\" & "
                '"</svg>")'
            ),
            "dataCategory": "ImageUrl",
            "displayFolder": "04 Inline SVG Micro-Visuals",
            "description": "[Empirical Fact] ISBLANK-guarded inline SVG bullet chart comparing 08:00-20:00 active dwell (blue) vs. naive wall-clock elapsed (red marker).",
        },
        {
            "name": "SVG_Conformal_ETA_Bar",
            "expression": (
                "VAR _cov = [Mondrian CQR Coverage %] "
                "RETURN IF(ISBLANK(_cov), BLANK(), "
                "VAR _w = INT(MIN(100, MAX(2, _cov * 100))) "
                'VAR _col = IF(_cov >= 0.88 && _cov <= 0.92, "#16A34A", "#D97706") '
                'RETURN "data:image/svg+xml;utf8," & '
                "\"<svg xmlns='http://www.w3.org/2000/svg' width='120' height='18'>\" & "
                "\"<rect x='0' y='4' width='100' height='10' fill='#E2E8F0' rx='2'/>\" & "
                "\"<rect x='0' y='4' width='\" & _w & \"' height='10' fill='\" & _col & \"' rx='2'/>\" & "
                "\"<line x1='90' y1='1' x2='90' y2='17' stroke='#0F172A' stroke-width='2'/>\" & "
                '"</svg>")'
            ),
            "dataCategory": "ImageUrl",
            "displayFolder": "04 Inline SVG Micro-Visuals",
            "description": "[Empirical Fact] ISBLANK-guarded inline SVG coverage bar for 90% Mondrian CQR vs. 90% nominal target line.",
        },
        {
            "name": "SVG_EB_Shrinkage_CI_Bar",
            "expression": (
                "VAR _lo = AVERAGE(fact_eb_courier_sla[eb_ci90_low]) "
                "VAR _hi = AVERAGE(fact_eb_courier_sla[eb_ci90_high]) "
                "VAR _pt = AVERAGE(fact_eb_courier_sla[eb_posterior_rate]) "
                "RETURN IF(ISBLANK(_lo) || ISBLANK(_hi) || ISBLANK(_pt), BLANK(), "
                "VAR _x1 = INT(MIN(100, MAX(0, _lo * 500))) "
                "VAR _x2 = INT(MIN(100, MAX(_x1 + 2, _hi * 500))) "
                "VAR _cx = INT(MIN(100, MAX(0, _pt * 500))) "
                'RETURN "data:image/svg+xml;utf8," & '
                "\"<svg xmlns='http://www.w3.org/2000/svg' width='120' height='18'>\" & "
                "\"<line x1='\" & _x1 & \"' y1='9' x2='\" & _x2 & \"' y2='9' stroke='#64748B' stroke-width='3'/>\" & "
                "\"<circle cx='\" & _cx & \"' cy='9' r='4' fill='#2563EB'/>\" & "
                '"</svg>")'
            ),
            "dataCategory": "ImageUrl",
            "displayFolder": "04 Inline SVG Micro-Visuals",
            "description": "[Empirical Fact] ISBLANK-guarded inline SVG 90% Empirical Bayes Beta credible interval & posterior mean dot.",
        },
    ]


def build_fulfillment_bim(
    semantic_export_dir: Path,
    *,
    portable_dataroot: bool = True,
) -> dict[str, Any]:
    """Build complete Tabular Model BIM JSON for `omnimarket_fulfillment`."""
    tables: list[dict[str, Any]] = []

    hidden_fks: dict[str, frozenset[str]] = {
        "dim_city": frozenset(),
        "dim_h3_zone": frozenset({"city_code"}),
        "dim_courier": frozenset({"city_code"}),
        "fact_h3_hourly_ops": frozenset({"city_code"}),
        "fact_eta_ablation": frozenset(),
        "fact_conformal_eta_strata": frozenset({"city_code"}),
        "fact_rvine_tail_risk": frozenset(),
        "fact_staffing_erlang_milp": frozenset({"city_code"}),
        "fact_staffing_sensitivity_grid": frozenset(),
        "fact_eb_courier_sla": frozenset({"city_code"}),
        "fact_eb_h3_sla": frozenset({"city_code"}),
        "fact_trajectory_kinematics_summary": frozenset(),
        "fact_incident_triage_gates": frozenset(),
    }

    calculated_display_cols: dict[str, list[dict[str, Any]]] = {
        "fact_conformal_eta_strata": [
            {
                "type": "calculated",
                "name": "Scenario Display",
                "dataType": "string",
                "expression": 'SWITCH(fact_conformal_eta_strata[scenario], "pickup", "Pickup", "delivery", "Delivery", fact_conformal_eta_strata[scenario])',
                "summarizeBy": "none",
            }
        ],
        "fact_h3_hourly_ops": [
            {
                "type": "calculated",
                "name": "Scenario Display",
                "dataType": "string",
                "expression": 'SWITCH(fact_h3_hourly_ops[scenario], "pickup", "Pickup", "delivery", "Delivery", fact_h3_hourly_ops[scenario])',
                "summarizeBy": "none",
            }
        ],
        "fact_incident_triage_gates": [
            {
                "type": "calculated",
                "name": "Gate Display",
                "dataType": "string",
                "expression": 'SWITCH(fact_incident_triage_gates[gate_id], "P2_G01_SHA256_AND_RAW_SCALE", "G01: SHA-256 Manifest & 10.65M Raw Scale", "P2_G02_BRONZE_CONSERVATION_AND_PRIVACY", "G02: Bronze Conservation & Zero Plaintext GPS", "P2_G03_ONDISK_MERKLE_AND_5CITY_ROADS", "G03: On-Disk Merkle & 5-City OSM Roads", "P2_G04_SQLMESH_CONSERVATION_AUDITS", "G04: SQLMesh Warehouse Conservation Audits", "P2_G05_INDEPENDENT_TRAJECTORY_KINEMATICS", "G05: 51.12M-Ping Trajectory Kinematics", "P2_G06_MONDRIAN_CQR_AND_ABLATION_LIFT", "G06: Mondrian CQR & Spatial Ablation Lift", "P2_G07_RVINE_OOT_LOGLIK_LIFT", "G07: 4D R-Vine OOT Log-Likelihood Lift", "P2_G08_HIGHS_MILP_OPTIMALITY_AND_SAVINGS", "G08: HiGHS MILP Optimality & PSA Savings", "P2_G09_EMPIRICAL_BAYES_OOT_MSE_LIFT", "G09: Empirical Bayes OOT MSE Lift", "P2_G10_VERTIPAQ_TMDL_AND_BPA_ZERO_VIOLATIONS", "G10: VertiPaq Budget, TMDL & 0 BPA Violations", SUBSTITUTE(fact_incident_triage_gates[gate_id], "_", " "))',
                "sortByColumn": "gate_ordinal",
                "summarizeBy": "none",
            }
        ],
    }

    for tbl_name, fks in hidden_fks.items():
        pq = semantic_export_dir / f"{tbl_name}.parquet"
        if pq.is_file():
            tables.append(
                _build_parquet_table_bim(
                    tbl_name,
                    pq,
                    hidden_cols=fks,
                    calculated_cols=calculated_display_cols.get(tbl_name),
                )
            )

    # Disconnected What-If Parameter Tables (aligned cleanly to $8/$12 & $5/$10/$20 grid!)
    tables.append(
        {
            "name": "Param_HourlyWageUSD",
            "columns": [
                {
                    "name": "HourlyWageUSD",
                    "dataType": "int64",
                    "sourceColumn": "[Value]",
                    "summarizeBy": "none",
                }
            ],
            "partitions": [
                {
                    "name": "Param_HourlyWageUSD_calc",
                    "mode": "import",
                    "source": {"type": "calculated", "expression": "GENERATESERIES(4, 20, 2)"},
                }
            ],
        }
    )
    tables.append(
        {
            "name": "Param_SlaPenaltyUSD",
            "columns": [
                {
                    "name": "SlaPenaltyUSD",
                    "dataType": "int64",
                    "sourceColumn": "[Value]",
                    "summarizeBy": "none",
                }
            ],
            "partitions": [
                {
                    "name": "Param_SlaPenaltyUSD_calc",
                    "mode": "import",
                    "source": {"type": "calculated", "expression": "GENERATESERIES(5, 25, 5)"},
                }
            ],
        }
    )

    # Dedicated Measure Container Table
    tables.append(
        {
            "name": "_Measures",
            "columns": [
                {
                    "name": "MeasureGroupKey",
                    "dataType": "int64",
                    "sourceColumn": "[Value]",
                    "isHidden": True,
                    "summarizeBy": "none",
                }
            ],
            "partitions": [
                {
                    "name": "_Measures_calc",
                    "mode": "import",
                    "source": {
                        "type": "calculated",
                        "expression": 'DATATABLE("Value", INTEGER, {{1}})',
                    },
                }
            ],
            "measures": _build_measures(),
        }
    )

    # Single-direction 1:N Kimball relationships (zero bi-directional!)
    relationships = [
        {
            "name": f"rel_{from_tbl}_dim_city",
            "fromTable": from_tbl,
            "fromColumn": "city_code",
            "toTable": "dim_city",
            "toColumn": "city_code",
            "crossFilteringBehavior": "oneDirection",
        }
        for from_tbl in (
            "dim_h3_zone",
            "dim_courier",
            "fact_h3_hourly_ops",
            "fact_conformal_eta_strata",
            "fact_staffing_erlang_milp",
            "fact_eb_courier_sla",
            "fact_eb_h3_sla",
        )
    ]

    export_posix = resolve_p2_semantic_root(semantic_export_dir, portable=portable_dataroot)
    query_order = json.dumps(
        ["SemanticExportRoot", *[t["name"] for t in tables if t["name"] in hidden_fks]],
        separators=(",", ":"),
    )
    return {
        "name": "omnimarket_fulfillment",
        "compatibilityLevel": 1606,
        "model": {
            "culture": "en-US",
            "defaultPowerBIDataSourceVersion": "powerBI_V3",
            "discourageImplicitMeasures": True,
            "sourceQueryCulture": "en-US",
            "dataAccessOptions": {
                "legacyRedirects": True,
                "returnErrorValuesAsNull": True,
            },
            "expressions": [
                {
                    "name": "SemanticExportRoot",
                    "kind": "m",
                    "expression": f'"{export_posix}" meta [IsParameterQuery=true, Type="Text", IsParameterQueryRequired=true]',
                    "annotations": [{"name": "PBI_ResultType", "value": "Text"}],
                }
            ],
            "tables": tables,
            "relationships": relationships,
            "roles": [
                {
                    "name": "CityManagerRLS",
                    "modelPermission": "read",
                    "tablePermissions": [
                        {
                            "name": "dim_city",
                            "filterExpression": 'dim_city[city_code] = LOWER(LEFT(USERPRINCIPALNAME(), 2)) || USERPRINCIPALNAME() = ""',
                        }
                    ],
                }
            ],
            "annotations": [
                {"name": "PBI_ProTooling", "value": '["TabularEditor2","DevMode"]'},
                {"name": "__PBI_TimeIntelligenceEnabled", "value": "0"},
                {"name": "PBI_QueryOrder", "value": query_order},
            ],
        },
    }


def _write_pbip_and_pbir_shell(project_dir: Path) -> None:
    """Write Git-native `.pbip` manifest, complete 4-page PBIR v2.0.0 shell, and DAX templates."""
    project_dir.mkdir(parents=True, exist_ok=True)

    pbip_payload = {
        "$schema": "https://developer.microsoft.com/json-schemas/fabric/pbip/pbipProperties/1.0.0/schema.json",
        "version": "1.0",
        "artifacts": [{"report": {"path": "omnimarket_fulfillment.Report"}}],
        "settings": {"enableAutoRecovery": True},
    }
    (project_dir / "omnimarket_fulfillment.pbip").write_text(
        json.dumps(pbip_payload, indent=2) + "\n", encoding="utf-8"
    )

    sm_dir = project_dir / "omnimarket_fulfillment.SemanticModel"
    sm_dir.mkdir(parents=True, exist_ok=True)
    (sm_dir / ".platform").write_text(
        json.dumps(
            {
                "$schema": "https://developer.microsoft.com/json-schemas/fabric/gitIntegration/platformProperties/2.0.0/schema.json",
                "metadata": {"type": "SemanticModel", "displayName": "omnimarket_fulfillment"},
                "config": {
                    "version": "2.0",
                    "logicalId": "00000000-0000-0000-0000-000000000301",
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (sm_dir / "definition.pbism").write_text(
        json.dumps(
            {
                "version": "4.2",
                "settings": {},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # Complete 4-page PBIR v2.0.0 report with shared Light Executive theme & populated visuals
    rep_dir = project_dir / "omnimarket_fulfillment.Report"
    def_dir = rep_dir / "definition"
    pages_dir = def_dir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)

    theme_filename = "omnimarket_light_executive.json"
    shared_theme_src = project_dir.parent / "shared" / theme_filename
    reg_res_dir = rep_dir / "StaticResources" / "RegisteredResources"
    reg_res_dir.mkdir(parents=True, exist_ok=True)
    if shared_theme_src.is_file():
        shutil.copy2(shared_theme_src, reg_res_dir / theme_filename)

    (rep_dir / ".platform").write_text(
        json.dumps(
            {
                "$schema": "https://developer.microsoft.com/json-schemas/fabric/gitIntegration/platformProperties/2.0.0/schema.json",
                "metadata": {"type": "Report", "displayName": "omnimarket_fulfillment"},
                "config": {
                    "version": "2.0",
                    "logicalId": "00000000-0000-0000-0000-000000000302",
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (rep_dir / "definition.pbir").write_text(
        json.dumps(
            {
                "version": "4.0",
                "datasetReference": {
                    "byPath": {"path": "../omnimarket_fulfillment.SemanticModel"},
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (def_dir / "version.json").write_text(
        json.dumps(
            {
                "$schema": "https://developer.microsoft.com/json-schemas/fabric/item/report/definition/versionMetadata/1.0.0/schema.json",
                "version": "2.0.0",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (def_dir / "report.json").write_text(
        json.dumps(
            {
                "$schema": "https://developer.microsoft.com/json-schemas/fabric/item/report/definition/report/3.5.0/schema.json",
                "themeCollection": {
                    "baseTheme": {
                        "name": "CY24SU10",
                        "reportVersionAtImport": {
                            "visual": "2.16.0",
                            "report": "3.5.0",
                            "page": "2.4.0",
                        },
                        "type": "SharedResources",
                    },
                    "customTheme": {
                        "name": theme_filename,
                        "reportVersionAtImport": {
                            "visual": "2.16.0",
                            "report": "3.5.0",
                            "page": "2.4.0",
                        },
                        "type": "RegisteredResources",
                    },
                },
                "resourcePackages": [
                    {
                        "name": "SharedResources",
                        "type": "SharedResources",
                        "items": [
                            {
                                "name": "CY24SU10",
                                "path": "BaseThemes/CY24SU10.json",
                                "type": "BaseTheme",
                            }
                        ],
                    },
                    {
                        "name": "RegisteredResources",
                        "type": "RegisteredResources",
                        "items": [
                            {
                                "name": theme_filename,
                                "path": theme_filename,
                                "type": "CustomTheme",
                            }
                        ],
                    },
                ],
                "settings": {
                    "useStylableVisualContainerHeader": True,
                    "exportDataMode": "AllowSummarized",
                    "useEnhancedTooltips": False,
                },
                "linguisticSchemaSyncVersion": 2,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    pages = [
        ("p1_control_tower", "01 Fulfillment Control Tower"),
        ("p2_conformal_rvine", "02 Conformal ETA & Tail Risk"),
        ("p3_erlangx_staffing", "03 Erlang-X Staffing Simulator"),
        ("p4_privacy_governance", "04 Privacy & SLA Governance"),
    ]
    (pages_dir / "pages.json").write_text(
        json.dumps(
            {
                "$schema": "https://developer.microsoft.com/json-schemas/fabric/item/report/definition/pagesMetadata/1.1.0/schema.json",
                "pageOrder": [p[0] for p in pages],
                "activePageName": pages[0][0],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    for page_id, display_name in pages:
        p_dir = pages_dir / page_id
        p_dir.mkdir(parents=True, exist_ok=True)
        (p_dir / "page.json").write_text(
            json.dumps(
                {
                    "$schema": "https://developer.microsoft.com/json-schemas/fabric/item/report/definition/page/2.0.0/schema.json",
                    "name": page_id,
                    "displayName": display_name,
                    "displayOption": "FitToPage",
                    "height": 720,
                    "width": 1280,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    write_fulfillment_pbir_visuals(pages_dir)

    # Ready-to-run DAX Studio query & VertiPaq DMV templates
    dax_dir = project_dir / "dax"
    dax_dir.mkdir(parents=True, exist_ok=True)
    (dax_dir / "fulfillment_benchmark_queries.dax").write_text(
        """// Pillar 2 (Cainiao-AI/LaDe) — Ready-to-Run DAX Studio Benchmark & VertiPaq DMV Queries

// 1. City-Level Fulfillment Dwell & SLA Summary [Empirical Fact]
EVALUATE
SUMMARIZECOLUMNS(
    dim_city[city_name],
    "Total Orders", [Total Fulfillment Orders],
    "Active Dwell (min)", [Mean Active Dwell (min)],
    "Naive Elapsed (min)", [Mean Naive Raw Elapsed (min)],
    "Pickup Late Breach %", [Pickup Late SLA Breach %],
    "Pickup Early %", [Pickup Early Completion %],
    "Mondrian CQR Cov %", [Mondrian CQR Coverage %]
)
ORDER BY [Total Orders] DESC;

// 2. Erlang-X MILP 6-Point Sensitivity Grid [Calibrated Simulation]
EVALUATE
SELECTCOLUMNS(
    fact_staffing_sensitivity_grid,
    "Wage ($/h)", fact_staffing_sensitivity_grid[hourly_wage_usd],
    "Penalty ($)", fact_staffing_sensitivity_grid[sla_breach_penalty_usd],
    "SOTA Cost ($)", fact_staffing_sensitivity_grid[sota_erlang_x_total_cost],
    "Savings vs Flat %", fact_staffing_sensitivity_grid[sota_savings_vs_flat_pct],
    "Savings vs PSA %", fact_staffing_sensitivity_grid[sota_savings_vs_psa_pct]
);

// 3. VertiPaq Memory Profile DMV (run in DAX Studio connected to Power BI Desktop)
// SELECT DIMENSION_NAME, COLUMN_ID, DICTIONARY_SIZE FROM $SYSTEM.DISCOVER_STORAGE_TABLE_COLUMNS;
""",
        encoding="utf-8",
    )


def compile_pbip_with_tabular_editor(
    semantic_export_dir: Path,
    project_dir: Path,
    bpa_rules_path: Path,
    *,
    portable_dataroot: bool = True,
) -> dict[str, Any]:
    """Compile BIM -> TMDL via Tabular Editor 2 CLI and run Best Practice Analyzer."""
    _write_pbip_and_pbir_shell(project_dir)

    bim_dict = build_fulfillment_bim(semantic_export_dir, portable_dataroot=portable_dataroot)
    tmp_bim = semantic_export_dir / "_omnimarket_fulfillment_tmp.bim"
    tmp_bim.write_text(json.dumps(bim_dict, indent=2) + "\n", encoding="utf-8")

    te_exe = find_tabular_editor_exe()
    if te_exe is None:
        raise FileNotFoundError("TabularEditor.exe not found in WinGet Packages or PATH.")

    def_dir = project_dir / "omnimarket_fulfillment.SemanticModel" / "definition"
    if def_dir.exists():
        shutil.rmtree(def_dir)

    # 1. Compile BIM -> TMDL folder using Tabular Editor 2 CLI
    cmd_tmdl = [str(te_exe), str(tmp_bim), "-TMDL", str(def_dir)]
    res_tmdl = subprocess.run(cmd_tmdl, capture_output=True, text=True, check=False)
    if res_tmdl.returncode != 0:
        raise RuntimeError(
            f"Tabular Editor TMDL compile failed (rc={res_tmdl.returncode}):\n"
            f"{res_tmdl.stdout}\n{res_tmdl.stderr}"
        )

    # 2. Run Best Practice Analyzer (BPA) against Pillar 1's strict 8-rule JSON
    cmd_bpa = [str(te_exe), str(def_dir), "-A", str(bpa_rules_path)]
    res_bpa = subprocess.run(cmd_bpa, capture_output=True, text=True, check=False)
    bpa_lines = [
        ln.strip()
        for ln in (res_bpa.stdout + "\n" + res_bpa.stderr).splitlines()
        if "violates rule" in ln.lower()
    ]

    tmp_bim.unlink(missing_ok=True)
    tmdl_files = sorted(p.relative_to(project_dir).as_posix() for p in def_dir.rglob("*.tmdl"))

    return {
        "project_dir": project_dir.as_posix(),
        "tabular_editor_exe": te_exe.as_posix(),
        "tmdl_file_count": len(tmdl_files),
        "tmdl_files": tmdl_files,
        "bpa_rules_file": bpa_rules_path.as_posix(),
        "bpa_violation_count": len(bpa_lines),
        "bpa_violations": bpa_lines,
        "bpa_returncode": res_bpa.returncode,
    }


def _main() -> None:
    parser = argparse.ArgumentParser(
        description="Build or configure local SemanticExportRoot for bi/omnimarket_fulfillment/."
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--set-local-dataroot",
        action="store_true",
        help="Write this machine's resolved POSIX semantic path into expressions.tmdl.",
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
        help="Explicit absolute SemanticExportRoot path to write when using --set-local-dataroot.",
    )
    args = parser.parse_args()
    root = Settings.from_env().repo_root
    if args.set_local_dataroot:
        written = write_p2_expressions_tmdl(root, data_root=args.data_root, portable=False)
        print(f"Updated expressions.tmdl SemanticExportRoot -> {written}")
    elif args.portable_dataroot:
        written = write_p2_expressions_tmdl(root, portable=True)
        print(f"Updated expressions.tmdl SemanticExportRoot -> {written}")
    else:
        parser.print_help()


if __name__ == "__main__":
    _main()
