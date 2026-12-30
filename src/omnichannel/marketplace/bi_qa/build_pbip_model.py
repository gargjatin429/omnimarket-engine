"""Generate isolated Pillar 3 Power BI Project (`bi/omnimarket_marketplace/`) in PBIP/TMDL/PBIR.

Compiles a Git-native semantic model (14 TMDL tables, 22 epistemically tagged DAX measures,
3 ISBLANK-guarded inline <svg> micro-visuals, 3 What-If parameter tables, Dynamic RLS by
`stratum_key`, 4-page empty PBIR report shell, DAX Studio benchmark script) and validates
with Tabular Editor 2.29.0 Best Practice Analyzer (target: 0 BPA violations).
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
from rich.console import Console

from omnichannel.marketplace.bi_qa.build_pbir_visuals import write_marketplace_pbir_visuals
from omnichannel.marketplace.config import MarketplaceSettings

POLARS_TO_TMDL_TYPE = {
    pl.Int64: "int64",
    pl.Int32: "int64",
    pl.Float64: "double",
    pl.Float32: "double",
    pl.Boolean: "boolean",
    pl.String: "string",
    pl.Date: "dateTime",
}


def find_tabular_editor_exe() -> Path | None:
    """Locate Tabular Editor 2 CLI on native Windows via WinGet package directory."""
    local_app = os.environ.get("LOCALAPPDATA", "")
    if not local_app:
        return None
    pkg_root = Path(local_app) / "Microsoft" / "WinGet" / "Packages"
    if not pkg_root.is_dir():
        return None
    matches = sorted(pkg_root.glob("TabularEditor*/**/TabularEditor.exe"))
    return matches[0] if matches else None


def _tmdl_dtype(dtype: pl.DataType) -> str:
    return POLARS_TO_TMDL_TYPE.get(dtype, "string")


def _format_table_tmdl(
    table_name: str,
    df: pl.DataFrame,
    *,
    hidden_cols: set[str],
    is_dim: bool = False,
    calculated_cols: list[dict[str, str]] | None = None,
) -> str:
    lines = [f"table {table_name}"]
    for col in df.columns:
        dt = _tmdl_dtype(df[col].dtype)
        lines.append(f"\tcolumn {col}")
        lines.append(f"\t\tdataType: {dt}")
        if col in hidden_cols:
            lines.append("\t\tisHidden")
        if (
            col.endswith("_id")
            or col.endswith("_key")
            or is_dim
            or dt in ("string", "boolean", "dateTime")
        ):
            lines.append("\t\tsummarizeBy: none")
        else:
            lines.append("\t\tsummarizeBy: sum")
        lines.append(f"\t\tsourceColumn: {col}")
        lines.append("")

    for calc in calculated_cols or []:
        lines.append(f"\tcolumn '{calc['name']}' = {calc['expression']}")
        lines.append(f"\t\tdataType: {calc.get('dataType', 'string')}")
        if "sortByColumn" in calc:
            lines.append(f"\t\tsortByColumn: {calc['sortByColumn']}")
        lines.append(f"\t\tsummarizeBy: {calc.get('summarizeBy', 'none')}")
        lines.append("")

    lines.extend(
        [
            f"\tpartition {table_name} = m",
            "\t\tmode: import",
            "\t\tsource =",
            "\t\t\tlet",
            '\t\t\t\tRootClean = Text.TrimEnd(Text.Replace(Text.Trim(DataRoot), "\\", "/"), "/"),',
            f'\t\t\t\tSource = Parquet.Document(File.Contents(RootClean & "/{table_name}.parquet"), [Compression=null, LegacyColumnNameEncoding=false, MaxDepth=null])',
            "\t\t\tin",
            "\t\t\t\tSource",
            "",
        ]
    )
    return "\n".join(lines)


def _write_whatif_param_tmdl(
    table_name: str,
    col_name: str,
    start: float,
    end: float,
    step: float,
    default_val: float,
    measure_name: str,
    format_str: str,
    description: str,
) -> str:
    return "\n".join(
        [
            f"table {table_name}",
            f"\t/// {description}",
            f"\tmeasure '{measure_name}' = SELECTEDVALUE('{table_name}'[{col_name}], {default_val})",
            f"\t\tformatString: {format_str}",
            "",
            f"\tcolumn {col_name}",
            "\t\tdataType: double",
            "\t\tsummarizeBy: none",
            "\t\tsourceColumn: [Value]",
            "",
            f"\tpartition {table_name} = calculated",
            "\t\tmode: import",
            f"\t\tsource = GENERATESERIES({start}, {end}, {step})",
            "",
        ]
    )


def _build_measures_tmdl() -> str:
    measures: list[tuple[str, str, str, str, str | None]] = [
        # (name, expression, formatString, description, dataCategory)
        (
            "Observed Buy GMV ($)",
            "DIVIDE(SUM(fact_buy_comp_bitemporal[observed_gmv_cents]), 100)",
            "$#,0.00",
            "[Empirical Fact] Observed USD GMV across 31,490 real merrec buy_comp orders (exact INT64 cents / 100).",
            None,
        ),
        (
            "Observed Buy Orders",
            "COUNTROWS(fact_buy_comp_bitemporal)",
            "#,0",
            "[Empirical Fact] Count of real merrec buy_comp orders.",
            None,
        ),
        (
            "Bitemporal Initial Market Benchmark ($)",
            "DIVIDE(SUM(fact_buy_comp_bitemporal[bitemporal_initial_mkt_cents]), 100)",
            "$#,0.00",
            "[Empirical Fact] Point-in-time ASOF JOIN product_id market benchmark as initially recorded.",
            None,
        ),
        (
            "Naive Latest-Price Drift Abs ($)",
            "DIVIDE(SUMX(fact_buy_comp_bitemporal, ABS(fact_buy_comp_bitemporal[naive_vs_initial_drift_cents])), 100)",
            "$#,0.00",
            "[Empirical Fact] Total absolute dollar distortion introduced by Naive Latest-Price Join vs. Bitemporal ASOF JOIN.",
            None,
        ),
        (
            "Naive Latest Market Benchmark ($)",
            "DIVIDE(SUM(fact_buy_comp_bitemporal[naive_latest_price_cents]), 100)",
            "$#,0.00",
            "[Empirical Fact] Naive latest-price join benchmark across 31,490 real merrec buy_comp orders (look-ahead baseline).",
            None,
        ),
        (
            "Negative Payout Orders",
            'CALCULATE(DISTINCTCOUNT(fact_settlement_ledger[order_id]), fact_settlement_ledger[account_code] = "seller_receivable", fact_settlement_ledger[journal_type] = "SALE")',
            "#,0",
            "[Calibrated Simulation] Count of $1-$5 Seller-paid-shipping orders booked honestly to seller_receivable.",
            None,
        ),
        (
            "Ledger Total Debits ($)",
            'DIVIDE(CALCULATE(SUM(fact_settlement_ledger[amount_cents]), fact_settlement_ledger[entry_side] = "DEBIT"), 100)',
            "$#,0.00",
            "[Calibrated Simulation] Total double-entry ledger debits across all sales and 3% refund reversals.",
            None,
        ),
        (
            "Ledger Total Credits ($)",
            'DIVIDE(CALCULATE(SUM(fact_settlement_ledger[amount_cents]), fact_settlement_ledger[entry_side] = "CREDIT"), 100)',
            "$#,0.00",
            "[Calibrated Simulation] Total double-entry ledger credits across all sales and 3% refund reversals.",
            None,
        ),
        (
            "Ledger Imbalance (Cents)",
            'CALCULATE(SUM(fact_settlement_ledger[amount_cents]), fact_settlement_ledger[entry_side] = "DEBIT") - CALCULATE(SUM(fact_settlement_ledger[amount_cents]), fact_settlement_ledger[entry_side] = "CREDIT")',
            "#,0",
            "[Calibrated Simulation] Exact INT64-cent double-entry conservation check (must equal 0).",
            None,
        ),
        (
            "ASC 606 Net Commission Revenue ($)",
            'DIVIDE(CALCULATE(SUM(fact_settlement_ledger[amount_cents]), fact_settlement_ledger[account_code] = "platform_commission_revenue", fact_settlement_ledger[entry_side] = "CREDIT") - CALCULATE(SUM(fact_settlement_ledger[amount_cents]), fact_settlement_ledger[account_code] = "platform_commission_revenue", fact_settlement_ledger[entry_side] = "DEBIT"), 100)',
            "$#,0.00",
            "[Calibrated Simulation] ASC 606 / IFRS 15 agent (net) platform commission revenue net of 3% refund reversals.",
            None,
        ),
        (
            "Honest Seller Receivable ($)",
            'DIVIDE(CALCULATE(SUM(fact_settlement_ledger[amount_cents]), fact_settlement_ledger[account_code] = "seller_receivable", fact_settlement_ledger[entry_side] = "DEBIT") - CALCULATE(SUM(fact_settlement_ledger[amount_cents]), fact_settlement_ledger[account_code] = "seller_receivable", fact_settlement_ledger[entry_side] = "CREDIT"), 100)',
            "$#,0.00",
            "[Calibrated Simulation] Net seller receivable from $1-$5 Seller-paid-shipping negative payouts (zero clamping).",
            None,
        ),
        (
            "Non-Refundable Refund Fee Loss ($)",
            'DIVIDE(CALCULATE(SUM(fact_settlement_ledger[amount_cents]), fact_settlement_ledger[account_code] = "refund_processing_fee_expense", fact_settlement_ledger[entry_side] = "DEBIT"), 100)',
            "$#,0.00",
            "[Calibrated Simulation] Non-refundable 2.9% + $0.30 payment processing fee absorbed on 3% refund reversals.",
            None,
        ),
        (
            "Simulated What-If Net Revenue ($)",
            "[Observed Buy GMV ($)] * [Selected Take Rate Pct] * 0.97",
            "$#,0.00",
            "[Calibrated Simulation] Interactive What-If net commission revenue under user-selected Take Rate slider.",
            None,
        ),
        (
            "Hawkes Users Fitted",
            "COUNTROWS(fact_hawkes_user_scores)",
            "#,0",
            "[Empirical Fact] Ultra-active merrec users (>=2,000 events) fitted via exact O(N) Ogata Hawkes MLE.",
            None,
        ),
        (
            "Hawkes Burst Flagged Users",
            "CALCULATE(COUNTROWS(fact_hawkes_user_scores), fact_hawkes_user_scores[is_hawkes_burst_flagged] = TRUE())",
            "#,0",
            "[Empirical Fact] Extreme bursty accounts isolated by joint-tail Hawkes (n>=0.85, beta>=0.02/s, LLR>=1500).",
            None,
        ),
        (
            "Hawkes Median Branching Ratio",
            "MEDIAN(fact_hawkes_user_scores[hawkes_branching_ratio])",
            "0.000",
            "[Empirical Fact] Median self-excitation branching ratio n = alpha/beta across active-session clickstreams.",
            None,
        ),
        (
            "Naive P95 Volume Flagged Users",
            "CALCULATE(COUNTROWS(fact_hawkes_user_scores), fact_hawkes_user_scores[is_naive_p95_volume_flagged] = TRUE())",
            "#,0",
            "[Empirical Fact] Users flagged by naive top-5% total volume threshold (conflates steady power shoppers with burst bots).",
            None,
        ),
        (
            "LSH Near-Dup Match Rate",
            'CALCULATE(MAX(fact_forensics_benchmarks[sota_value]), fact_forensics_benchmarks[benchmark_key] = "lsh_near_dup_match_rate")',
            "0.0%",
            "[Empirical Fact] Share of 225,106 high-intent merrec listings matched by 64-perm MinHash LSH (vs. 14.5% exact).",
            None,
        ),
        (
            "Splink Catalog Compression",
            'CALCULATE(MAX(fact_forensics_benchmarks[sota_value]), fact_forensics_benchmarks[benchmark_key] = "splink_catalog_compression")',
            "0.0%",
            "[Empirical Fact] Canonical catalog compression achieved by Splink 5.0 EM linkage across 31,392 buy_comp items.",
            None,
        ),
        (
            "Forensics Naive Score",
            "AVERAGE(fact_forensics_benchmarks[naive_value])",
            "0.0%",
            "[Empirical Fact] Naive baseline score across MinHash LSH, Splink, Hawkes, and Temporal Motif benchmarks.",
            None,
        ),
        (
            "Forensics SOTA Score",
            "AVERAGE(fact_forensics_benchmarks[sota_value])",
            "0.0%",
            "[Empirical Fact] SOTA upgrade score across MinHash LSH, Splink EM, Ogata Hawkes MLE, and Temporal Motifs.",
            None,
        ),
        (
            "Criteo OOT Empirical Conversions",
            "SUM(fact_attribution_channels[oot_empirical_last_convs])",
            "#,0",
            "[Empirical Fact] Empirical out-of-time conversions observed in Criteo holdout split.",
            None,
        ),
        (
            "Criteo Last-Click Share",
            "SUM(fact_attribution_channels[last_click_share])",
            "0.00%",
            "[Empirical Fact] Naive Last-Click conversion credit share across Criteo cat9 channels.",
            None,
        ),
        (
            "Criteo DTMC Share",
            "SUM(fact_attribution_channels[dtmc_share])",
            "0.00%",
            "[Causal Estimate] Discrete-Time Absorbing Markov removal-effect conversion share across Criteo channels.",
            None,
        ),
        (
            "Criteo CTMC 24h Share",
            "SUM(fact_attribution_channels[ctmc_24h_share])",
            "0.00%",
            "[Causal Estimate] Continuous-Time Absorbing Markov (expm Q*24h) conversion share across Criteo channels.",
            None,
        ),
        (
            "Criteo CTMC 72h Share",
            "SUM(fact_attribution_channels[ctmc_72h_share])",
            "0.00%",
            "[Causal Estimate] Continuous-Time Absorbing Markov (expm Q*72h) removal-effect conversion share.",
            None,
        ),
        (
            "Criteo CTMC 168h Share",
            "SUM(fact_attribution_channels[ctmc_168h_share])",
            "0.00%",
            "[Causal Estimate] Continuous-Time Absorbing Markov (expm Q*168h) conversion share across Criteo channels.",
            None,
        ),
        (
            "Criteo Shapley Share",
            "SUM(fact_attribution_channels[shapley_share])",
            "0.00%",
            "[Causal Estimate] Exact 2^10 Shapley value conversion share across Criteo cat9 channels.",
            None,
        ),
        (
            "Criteo Owen Coalitional Share",
            "SUM(fact_attribution_channels[owen_share])",
            "0.00%",
            "[Causal Estimate] Exact 2^10 Owen two-level coalitional conversion share across 3 a priori channel unions.",
            None,
        ),
        (
            "Blended CTMC-Owen Share",
            "([Selected CTMC-Owen Blend] * [Criteo CTMC 72h Share]) + ((1 - [Selected CTMC-Owen Blend]) * [Criteo Owen Coalitional Share])",
            "0.00%",
            "[Causal Estimate] Interactive blend of Continuous-Time Markov (72h) and Exact Owen Coalitional shares.",
            None,
        ),
        (
            "CTMC 72h KPI Display",
            'IF(ISFILTERED(dim_channel), FORMAT([Criteo CTMC 72h Share], "0.00%"), "Top Ch: " & FORMAT(CALCULATE([Criteo CTMC 72h Share], dim_channel[channel_rank] = 1), "0.0%"))',
            "@",
            "[Causal Estimate] Contextual KPI display for CTMC 72h share: shows filtered union/channel share when dim_channel is sliced, or top-ranked channel share when unfiltered.",
            None,
        ),
        (
            "Owen Coalitional KPI Display",
            'IF(ISFILTERED(dim_channel), FORMAT([Criteo Owen Coalitional Share], "0.00%"), "Top Ch: " & FORMAT(CALCULATE([Criteo Owen Coalitional Share], dim_channel[channel_rank] = 1), "0.0%"))',
            "@",
            "[Causal Estimate] Contextual KPI display for Owen coalitional share: shows filtered union/channel share when dim_channel is sliced, or top-ranked channel share when unfiltered.",
            None,
        ),
        (
            "Simulated Blended OOT ROAS",
            "VAR budget_usd = 100000 VAR tot_cost = CALCULATE(SUM(fact_attribution_channels[oot_scaled_cost]), ALL(dim_channel)) VAR alloc_cost_usd = DIVIDE(SUM(fact_attribution_channels[oot_scaled_cost]), tot_cost) * budget_usd RETURN DIVIDE(SUM(fact_attribution_channels[oot_empirical_last_convs]) * [Selected Criteo AOV ($)], alloc_cost_usd)",
            "0.00x",
            "[Calibrated Simulation] Calibrated OOT ROAS under user-selected AOV slider divided by filtered allocated spend share of the normalized $100K test budget.",
            None,
        ),
        (
            "Simulated Channel OOT ROAS",
            "VAR tot_convs = CALCULATE(SUM(fact_attribution_channels[oot_empirical_last_convs]), ALL(dim_channel)) VAR tot_cost = CALCULATE(SUM(fact_attribution_channels[oot_scaled_cost]), ALL(dim_channel)) VAR ch_cost_usd = DIVIDE(SUM(fact_attribution_channels[oot_scaled_cost]), tot_cost) * 100000 RETURN DIVIDE([Blended CTMC-Owen Share] * tot_convs * [Selected Criteo AOV ($)], ch_cost_usd)",
            "0.00x",
            "[Calibrated Simulation] Channel-level calibrated OOT ROAS under interactive AOV and CTMC-Owen blend sliders.",
            None,
        ),
        (
            "SLA Gates Passed",
            "SUM(fact_incident_triage_gates[passed_flag])",
            "#,0",
            "[Empirical Fact] Count of Pillar 3 automated governance SLA gates passing across P3-M0 through P3-M5.",
            None,
        ),
        (
            "SLA Gates Total",
            "COUNTROWS(fact_incident_triage_gates)",
            "#,0",
            "[Empirical Fact] Total automated governance SLA gates evaluated across P3-M0 through P3-M5.",
            None,
        ),
        (
            "SLA Pass Rate",
            "DIVIDE([SLA Gates Passed], [SLA Gates Total])",
            "0.0%",
            "[Empirical Fact] Share of Pillar 3 automated SLA governance gates passing.",
            None,
        ),
        (
            "SLA Status Color Hex",
            'IF(MIN(fact_incident_triage_gates[passed_flag]) = 1, "#15803D", "#B91C1C")',
            "@",
            "[Empirical Fact] Conditional status hex color (#15803D Pass, #B91C1C Fail) for Pillar 3 SLA KPI cards.",
            None,
        ),
        # 3 ISBLANK-guarded inline <svg> micro-visuals
        (
            "SVG Ledger Balance Badge",
            "VAR imb = [Ledger Imbalance (Cents)] VAR is_acct_row = ISINSCOPE(fact_settlement_ledger[Account Display]) || ISINSCOPE(fact_settlement_ledger[account_code]) || HASONEVALUE(fact_settlement_ledger[account_code]) VAR pill_fill = IF(is_acct_row, \"%2364748b\", IF(imb = 0, \"%2316a34a\", \"%23dc2626\")) VAR pill_txt = IF(is_acct_row, IF(imb >= 0, \"NET DEBIT\", \"NET CREDIT\"), IF(imb = 0, \"BALANCED 0c\", \"DRIFT\")) RETURN IF(ISBLANK(imb), BLANK(), \"data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='120' height='24'><rect rx='4' width='120' height='24' fill='\" & pill_fill & \"'/><text x='60' y='16' font-size='11' fill='white' text-anchor='middle' font-family='Segoe UI'>\" & pill_txt & \"</text></svg>\")",
            "",
            "[Calibrated Simulation] Inline SVG conservation badge showing neutral normal balance side on individual accounts and 0-cent double-entry balance status on the Grand Total row.",
            "ImageUrl",
        ),
        (
            "SVG Hawkes Burst Bar",
            "VAR n_hat = [Hawkes Median Branching Ratio] RETURN IF(ISBLANK(n_hat), BLANK(), VAR w = INT(MIN(100, MAX(0, n_hat * 100))) RETURN \"data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='110' height='18'><rect width='100' height='12' y='3' rx='3' fill='%23e5e7eb'/><rect width='\" & w & \"' height='12' y='3' rx='3' fill='%23f59e0b'/></svg>\")",
            "",
            "[Empirical Fact] Inline SVG progress bar visualizing Hawkes self-excitation branching ratio n.",
            "ImageUrl",
        ),
        (
            "SVG Attribution Shift Pill",
            "VAR diff_pp = ([Criteo CTMC 72h Share] - [Criteo Last-Click Share]) * 100 RETURN IF(ISBLANK(diff_pp), BLANK(), \"data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='110' height='22'><rect rx='4' width='110' height='22' fill='\" & IF(diff_pp >= 0, \"%230284c7\", \"%2364748b\") & \"'/><text x='55' y='15' font-size='11' fill='white' text-anchor='middle' font-family='Segoe UI'>\" & FORMAT(diff_pp, \"+0.0;-0.0;0.0\") & \" pp</text></svg>\")",
            "",
            "[Causal Estimate] Inline SVG pill showing CTMC 72h vs. Naive Last-Click attribution shift in percentage points.",
            "ImageUrl",
        ),
    ]

    lines = ["table _Measures"]
    for name, expr, fmt, desc, dcat in measures:
        lines.append(f"\t/// {desc}")
        lines.append(f"\tmeasure '{name}' = {expr}")
        if fmt:
            lines.append(f"\t\tformatString: {fmt}")
        if dcat:
            lines.append(f"\t\tdataCategory: {dcat}")
        lines.append("")

    lines.extend(
        [
            "\tcolumn _placeholder",
            "\t\tdataType: int64",
            "\t\tisHidden",
            "\t\tsummarizeBy: none",
            "\t\tsourceColumn: [Value]",
            "",
            "\tpartition _Measures = calculated",
            "\t\tmode: import",
            '\t\tsource = ROW("Value", 1)',
            "",
        ]
    )
    return "\n".join(lines)


PORTABLE_DATAROOT_PLACEHOLDER = "<SET_LOCAL_DATA_ROOT>/data/gold/marketplace/semantic"


def resolve_marketplace_data_root(
    settings: MarketplaceSettings,
    *,
    portable: bool = False,
) -> str:
    """Return POSIX absolute path for local Power BI Refresh, or an OS-agnostic placeholder."""
    if portable:
        return PORTABLE_DATAROOT_PLACEHOLDER
    return (settings.gold_dir / "semantic").resolve().as_posix()


def write_marketplace_expressions_tmdl(
    settings: MarketplaceSettings | None = None,
    *,
    data_root: str | None = None,
    portable: bool = False,
) -> str:
    """Write `expressions.tmdl` for `bi/omnimarket_marketplace/` with validated `DataRoot`."""
    cfg = settings or MarketplaceSettings.from_env()
    sm_def = (
        cfg.repo_root
        / "bi"
        / "omnimarket_marketplace"
        / "omnimarket_marketplace.SemanticModel"
        / "definition"
    )
    resolved = data_root or resolve_marketplace_data_root(cfg, portable=portable)
    normalized = resolved.strip().replace("\\", "/").rstrip("/")
    if not portable and not (
        normalized.startswith("/")
        or (len(normalized) >= 3 and normalized[0].isalpha() and normalized[1:3] == ":/")
    ):
        raise ValueError(
            f"Power BI File.Contents() requires an absolute DataRoot path, got {normalized!r}"
        )

    expr_text = "\n".join(
        [
            f'expression DataRoot = "{normalized}" meta [IsParameterQuery=true, Type="Text", IsParameterQueryRequired=true]',
            "\tannotation PBI_ResultType = Text",
            "",
        ]
    )
    sm_def.mkdir(parents=True, exist_ok=True)
    (sm_def / "expressions.tmdl").write_text(expr_text, encoding="utf-8")
    return normalized


def build_marketplace_pbip_project(
    settings: MarketplaceSettings | None = None,
    *,
    portable_dataroot: bool = False,
    console: Console | None = None,
) -> dict[str, Any]:
    """Generate `bi/omnimarket_marketplace/` PBIP/TMDL/PBIR & run Tabular Editor 2.29.0 BPA."""
    cfg = settings or MarketplaceSettings.from_env()
    out = console or Console()
    bi_dir = cfg.repo_root / "bi" / "omnimarket_marketplace"
    sm_def = bi_dir / "omnimarket_marketplace.SemanticModel" / "definition"
    tables_dir = sm_def / "tables"
    roles_dir = sm_def / "roles"
    rpt_dir = bi_dir / "omnimarket_marketplace.Report" / "definition"
    pages_dir = rpt_dir / "pages"
    dax_dir = bi_dir / "dax"

    for d in (tables_dir, roles_dir, pages_dir, dax_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. PBIP root file
    (bi_dir / "omnimarket_marketplace.pbip").write_text(
        json.dumps(
            {
                "$schema": "https://developer.microsoft.com/json-schemas/fabric/pbip/pbipProperties/1.0.0/schema.json",
                "version": "1.0",
                "artifacts": [{"report": {"path": "omnimarket_marketplace.Report"}}],
                "settings": {"enableAutoRecovery": True},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # 2. SemanticModel .platform, definition.pbism & core TMDL files
    (sm_def.parent / ".platform").write_text(
        json.dumps(
            {
                "$schema": "https://developer.microsoft.com/json-schemas/fabric/gitIntegration/platformProperties/2.0.0/schema.json",
                "metadata": {"type": "SemanticModel", "displayName": "omnimarket_marketplace"},
                "config": {
                    "version": "2.0",
                    "logicalId": "00000000-0000-0000-0000-000000000401",
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (sm_def.parent / "definition.pbism").write_text(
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
    (sm_def / "database.tmdl").write_text(
        "database\n\tcompatibilityLevel: 1606\n",
        encoding="utf-8",
    )
    resolved_data_root = write_marketplace_expressions_tmdl(cfg, portable=portable_dataroot)

    data_tables = [
        "dim_month",
        "dim_stratum",
        "dim_channel",
        "fact_buy_comp_bitemporal",
        "fact_settlement_ledger",
        "fact_marketplace_rollups",
        "fact_hawkes_user_scores",
        "fact_benford_forensics",
        "fact_attribution_channels",
        "fact_roas_sensitivity",
        "fact_forensics_benchmarks",
        "fact_incident_triage_gates",
    ]
    table_order = [
        *data_tables,
        "Param_TakeRatePct",
        "Param_CriteoAovUSD",
        "Param_CtmcOwenBlend",
        "_Measures",
    ]
    query_order_json = json.dumps(["DataRoot", *data_tables], separators=(",", ":"))
    model_lines = [
        "model Model",
        "\tculture: en-US",
        "\tdefaultPowerBIDataSourceVersion: powerBI_V3",
        "\tsourceQueryCulture: en-US",
        "\tdataAccessOptions",
        "\t\tlegacyRedirects",
        "\t\treturnErrorValuesAsNull",
        "",
        "annotation __PBI_TimeIntelligenceEnabled = 0",
        "",
        f"annotation PBI_QueryOrder = {query_order_json}",
        "",
        'annotation PBI_ProTooling = ["DevMode"]',
        "",
    ]
    for t in table_order:
        model_lines.append(f"ref table {t}")
    model_lines.append("")
    model_lines.append("ref role StratumManagerRLS")
    model_lines.append("")
    (sm_def / "model.tmdl").write_text("\n".join(model_lines), encoding="utf-8")

    # 3. Single-direction 1:N Kimball relationships (zero bi-directional!)
    relationships = [
        ("rel_bitemp_month", "fact_buy_comp_bitemporal", "month_key", "dim_month", "month_key"),
        (
            "rel_bitemp_stratum",
            "fact_buy_comp_bitemporal",
            "stratum_key",
            "dim_stratum",
            "stratum_key",
        ),
        ("rel_ledger_month", "fact_settlement_ledger", "month_key", "dim_month", "month_key"),
        (
            "rel_ledger_stratum",
            "fact_settlement_ledger",
            "stratum_key",
            "dim_stratum",
            "stratum_key",
        ),
        ("rel_rollups_month", "fact_marketplace_rollups", "month_key", "dim_month", "month_key"),
        (
            "rel_rollups_stratum",
            "fact_marketplace_rollups",
            "stratum_key",
            "dim_stratum",
            "stratum_key",
        ),
        (
            "rel_hawkes_stratum",
            "fact_hawkes_user_scores",
            "stratum_key",
            "dim_stratum",
            "stratum_key",
        ),
        (
            "rel_attr_channel",
            "fact_attribution_channels",
            "channel_key",
            "dim_channel",
            "channel_key",
        ),
    ]
    rel_lines: list[str] = []
    hidden_fks: dict[str, set[str]] = {}
    for rid, ft, fc, tt, tc in relationships:
        hidden_fks.setdefault(ft, set()).add(fc)
        rel_lines.extend(
            [
                f"relationship {rid}",
                f"\tfromColumn: {ft}.{fc}",
                f"\ttoColumn: {tt}.{tc}",
                "",
            ]
        )
    (sm_def / "relationships.tmdl").write_text("\n".join(rel_lines), encoding="utf-8")

    # 4. Dynamic Row-Level Security role by `stratum_key`
    (roles_dir / "StratumManagerRLS.tmdl").write_text(
        "\n".join(
            [
                "role StratumManagerRLS",
                "\tmodelPermission: read",
                "",
                '\ttablePermission dim_stratum = dim_stratum[stratum_key] = LOWER(LEFT(USERPRINCIPALNAME(), FIND("@", USERPRINCIPALNAME() & "@") - 1)) || CONTAINSSTRING(LOWER(USERPRINCIPALNAME()), "admin")',
                "",
            ]
        ),
        encoding="utf-8",
    )

    # 5. Write all 12 dim/fact TMDL files from actual exported Parquet schemas
    calculated_display_cols: dict[str, list[dict[str, str]]] = {
        "dim_channel": [
            {
                "name": "Channel Display",
                "expression": 'IF(dim_channel[channel_key] = "CH_10_OTHER", "Other Channels (Long Tail)", "Channel " & FORMAT(dim_channel[channel_rank], "00") & " (cat9 " & MID(dim_channel[channel_key], 12, 20) & ")")',
                "dataType": "string",
                "sortByColumn": "channel_rank",
                "summarizeBy": "none",
            },
            {
                "name": "Union Display",
                "expression": 'SUBSTITUTE(dim_channel[owen_union], "_", " ")',
                "dataType": "string",
                "summarizeBy": "none",
            },
        ],
        "fact_benford_forensics": [
            {
                "name": "Series Display",
                "expression": 'SWITCH(fact_benford_forensics[series_name], "merrec_buy_comp_price_usd", "Mercari Order Prices (USD)", "merrec_product_price_deltas_usd", "Mercari Price Deltas (USD)", "criteo_scaled_cost_16m", "Criteo Ad Cost (16.5M)", "criteo_scaled_cpo_16m", "Criteo Cost Per Order (16.5M)", SUBSTITUTE(fact_benford_forensics[series_name], "_", " "))',
                "dataType": "string",
                "summarizeBy": "none",
            },
            {
                "name": "Conformity Display",
                "expression": 'SWITCH(fact_benford_forensics[first_two_digits_conformity], "non_conforming", "Non-Conforming", "close_conformity", "Close Conformity", "acceptable_conformity", "Acceptable Conformity", SUBSTITUTE(fact_benford_forensics[first_two_digits_conformity], "_", " "))',
                "dataType": "string",
                "summarizeBy": "none",
            },
        ],
        "fact_incident_triage_gates": [
            {
                "name": "Gate Display",
                "expression": 'SWITCH(fact_incident_triage_gates[gate_id], "P3_G01_STRATIFIED_COHORT_ZERO_NULL_PRICE", "G01: Stratified 6-Month Cohort & Zero Null Prices", "P3_G02_BRONZE_ZERO_DRIFT_AND_MERKLE", "G02: 52.31M Bronze Zero Drift & Merkle Proofs", "P3_G03_PARQUET_PRUNING_GT_90PCT", "G03: Parquet Row-Group Pruning (>90%)", "P3_G04_ASC606_DOUBLE_ENTRY_ZERO_IMBALANCE", "G04: ASC 606 Double-Entry Zero Imbalance", "P3_G05_BITEMPORAL_ZERO_LEAKAGE_AND_SQLFLUFF", "G05: Bitemporal Zero Leakage & SQLFluff Clean", "P3_G06_LSH_AND_SPLINK_EM_SUPERIORITY", "G06: MinHash LSH & Splink EM Superiority", "P3_G07_HAWKES_SYNTH_AUC_AND_TAIL_ISOLATION", "G07: Ogata Hawkes AUC & Tail Burst Isolation", "P3_G08_CTMC_AND_SHAPLEY_OWEN_CONSERVATION", "G08: CTMC Generator & 2^10 Shapley-Owen Conservation", "P3_G09_VERTIPAQ_UNDER_350MB_AND_EXPORT_ZERO_DRIFT", "G09: VertiPaq Under 350 MB & Export Zero Drift", "P3_G10_TMDL_EPISTEMIC_HYGIENE_AND_BPA_ZERO", "G10: TMDL Epistemic Hygiene & 0 BPA Violations", SUBSTITUTE(fact_incident_triage_gates[gate_id], "_", " "))',
                "dataType": "string",
                "sortByColumn": "gate_ordinal",
                "summarizeBy": "none",
            }
        ],
        "fact_settlement_ledger": [
            {
                "name": "Account Display",
                "expression": 'SWITCH(fact_settlement_ledger[account_code], "cash_clearing", "Cash Clearing", "platform_commission_revenue", "Platform Commission Revenue", "seller_payable", "Seller Payable", "seller_receivable", "Seller Receivable (Neg. Payout)", "payment_processor_payable", "Payment Processor Payable", "shipping_carrier_payable", "Shipping Carrier Payable", "refund_processing_fee_expense", "Refund Processing Fee Expense", SUBSTITUTE(fact_settlement_ledger[account_code], "_", " "))',
                "dataType": "string",
                "summarizeBy": "none",
            }
        ],
    }
    sem_dir = cfg.gold_dir / "semantic"
    for name in data_tables:
        df = pl.read_parquet(sem_dir / f"{name}.parquet")
        tmdl_text = _format_table_tmdl(
            name,
            df,
            hidden_cols=hidden_fks.get(name, set()),
            is_dim=name.startswith("dim_"),
            calculated_cols=calculated_display_cols.get(name),
        )
        (tables_dir / f"{name}.tmdl").write_text(tmdl_text, encoding="utf-8")

    # 6. Write 3 What-If Parameter tables + _Measures.tmdl
    (tables_dir / "Param_TakeRatePct.tmdl").write_text(
        _write_whatif_param_tmdl(
            "Param_TakeRatePct",
            "TakeRatePct",
            0.05,
            0.20,
            0.01,
            0.10,
            "Selected Take Rate Pct",
            "0.0%",
            "[Calibrated Simulation] What-If platform commission take-rate slider (5% to 20%).",
        ),
        encoding="utf-8",
    )
    (tables_dir / "Param_CriteoAovUSD.tmdl").write_text(
        _write_whatif_param_tmdl(
            "Param_CriteoAovUSD",
            "CriteoAovUSD",
            10.0,
            200.0,
            5.0,
            50.0,
            "Selected Criteo AOV ($)",
            "$#,0",
            "[Calibrated Simulation] What-If Criteo conversion AOV slider ($10 to $200).",
        ),
        encoding="utf-8",
    )
    (tables_dir / "Param_CtmcOwenBlend.tmdl").write_text(
        _write_whatif_param_tmdl(
            "Param_CtmcOwenBlend",
            "CtmcOwenBlend",
            0.0,
            1.0,
            0.1,
            0.5,
            "Selected CTMC-Owen Blend",
            "0.0",
            "[Causal Estimate] Interactive weight (0=100% Owen, 1=100% CTMC 72h) for attribution blend.",
        ),
        encoding="utf-8",
    )
    (tables_dir / "_Measures.tmdl").write_text(_build_measures_tmdl(), encoding="utf-8")

    # 7. Register shared Light Executive theme & build populated 4-page PBIR v2.0.0 report
    shared_theme_src = cfg.repo_root / "bi" / "shared" / "omnimarket_light_executive.json"
    reg_res_dir = rpt_dir.parent / "StaticResources" / "RegisteredResources"
    reg_res_dir.mkdir(parents=True, exist_ok=True)
    theme_filename = "omnimarket_light_executive.json"
    if shared_theme_src.is_file():
        shutil.copy2(shared_theme_src, reg_res_dir / theme_filename)

    (rpt_dir.parent / ".platform").write_text(
        json.dumps(
            {
                "$schema": "https://developer.microsoft.com/json-schemas/fabric/gitIntegration/platformProperties/2.0.0/schema.json",
                "metadata": {"type": "Report", "displayName": "omnimarket_marketplace"},
                "config": {
                    "version": "2.0",
                    "logicalId": "00000000-0000-0000-0000-000000000402",
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (rpt_dir.parent / "definition.pbir").write_text(
        json.dumps(
            {
                "version": "4.0",
                "datasetReference": {
                    "byPath": {"path": "../omnimarket_marketplace.SemanticModel"},
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (rpt_dir / "version.json").write_text(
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
    (rpt_dir / "report.json").write_text(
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
        ("p1_ledger_bitemporal", "1. ASC 606 Ledger & Bitemporal GMV"),
        ("p2_forensics_hawkes", "2. LSH, Splink & Hawkes Forensics"),
        ("p3_attribution_roas", "3. CTMC & Shapley-Owen ROAS"),
        ("p4_governance_triage", "4. Pillar 3 Governance & Triage"),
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
    for pid, display in pages:
        pdir = pages_dir / pid
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / "page.json").write_text(
            json.dumps(
                {
                    "$schema": "https://developer.microsoft.com/json-schemas/fabric/item/report/definition/page/2.0.0/schema.json",
                    "name": pid,
                    "displayName": display,
                    "displayOption": "FitToPage",
                    "width": 1280,
                    "height": 720,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    visual_summary = write_marketplace_pbir_visuals(pages_dir)

    # 8. Ready-to-run DAX Studio benchmark & trial-balance verification script
    (dax_dir / "marketplace_benchmark_queries.dax").write_text(
        "\n".join(
            [
                "// Pillar 3 Control Tower — DAX Studio Verification & VertiPaq DMV Queries",
                "",
                "// 1. Exact ASC 606 Double-Entry Trial Balance & 0-Cent Imbalance Check",
                "EVALUATE",
                "SUMMARIZECOLUMNS(",
                "    fact_settlement_ledger[account_code],",
                '    "Debits ($)", [Ledger Total Debits ($)],',
                '    "Credits ($)", [Ledger Total Credits ($)],',
                '    "Imbalance (Cents)", [Ledger Imbalance (Cents)]',
                ")",
                "",
                "// 2. Continuous-Time Markov (72h) vs. Owen vs. Last-Click Attribution by Union",
                "EVALUATE",
                "SUMMARIZECOLUMNS(",
                "    dim_channel[owen_union],",
                '    "Last-Click", [Criteo Last-Click Share],',
                '    "CTMC 72h", [Criteo CTMC 72h Share],',
                '    "Owen", [Criteo Owen Coalitional Share]',
                ")",
                "",
                "// 3. VertiPaq Memory Footprint DMV",
                "SELECT TABLE_ID, DIMENSION_NAME, DICTIONARY_SIZE, USED_SIZE",
                "FROM $SYSTEM.DISCOVER_STORAGE_TABLE_COLUMNS",
                "ORDER BY USED_SIZE DESC;",
                "",
            ]
        ),
        encoding="utf-8",
    )

    # 9. Run Tabular Editor 2.29.0 CLI Best Practice Analyzer (if installed on Windows host)
    te_exe = find_tabular_editor_exe()
    bpa_rules = cfg.repo_root / "bi" / "bpa" / "omnimarket_bpa_rules.json"
    bpa_result: dict[str, Any] = {
        "tabular_editor_found": te_exe is not None,
        "bpa_executed": False,
        "bpa_violation_count": None,
        "bpa_stdout_tail": "",
    }
    if te_exe is not None and bpa_rules.is_file():
        out.print(f"  [cyan]Running Tabular Editor 2 BPA on {sm_def}...[/]")
        proc = subprocess.run(
            [str(te_exe), str(sm_def), "-A", str(bpa_rules)],
            capture_output=True,
            text=True,
            check=False,
        )
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        viol_lines = [ln for ln in combined.splitlines() if "violates rule" in ln.lower()]
        bpa_result = {
            "tabular_editor_found": True,
            "tabular_editor_path": str(te_exe),
            "bpa_executed": proc.returncode == 0,
            "return_code": proc.returncode,
            "bpa_violation_count": len(viol_lines),
            "violations": viol_lines,
        }

    tmdl_files = sorted(sm_def.rglob("*.tmdl"))
    return {
        "pbip_dir": str(bi_dir),
        "data_root": resolved_data_root,
        "portable_dataroot": portable_dataroot,
        "tmdl_file_count": len(tmdl_files),
        "pbir_page_count": len(pages),
        "pbir_visuals": visual_summary,
        "tabular_editor_bpa": bpa_result,
    }


def _main() -> None:
    parser = argparse.ArgumentParser(
        description="Build or configure local DataRoot for bi/omnimarket_marketplace/."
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
        help="Explicit absolute DataRoot path to write when using --set-local-dataroot.",
    )
    args = parser.parse_args()
    cfg = MarketplaceSettings.from_env()
    if args.set_local_dataroot:
        written = write_marketplace_expressions_tmdl(cfg, data_root=args.data_root, portable=False)
        print(f"Updated expressions.tmdl DataRoot -> {written}")
    elif args.portable_dataroot:
        written = write_marketplace_expressions_tmdl(cfg, portable=True)
        print(f"Reset expressions.tmdl DataRoot -> {written}")
    else:
        print(json.dumps(build_marketplace_pbip_project(cfg), indent=2))


if __name__ == "__main__":
    _main()
