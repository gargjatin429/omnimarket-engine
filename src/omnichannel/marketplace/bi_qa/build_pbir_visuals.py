"""Programmatic PBIR v2.0.0 (`visualContainer/2.7.0`) visual builder for Pillar 3 dashboard.

Generates non-overlapping `1280x720` Light Executive visuals across all 4 pages of
`bi/omnimarket_marketplace/omnimarket_marketplace.Report/definition/pages/*/visuals/`.
Every field binding references real Pillar 3 TMDL tables, columns, and measures verbatim.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

VISUAL_CONTAINER_SCHEMA = (
    "https://developer.microsoft.com/json-schemas/fabric/item/report/"
    "definition/visualContainer/2.7.0/schema.json"
)


def _lit_str(val: str) -> dict[str, Any]:
    escaped = val.replace("'", "''")
    return {"expr": {"Literal": {"Value": f"'{escaped}'"}}}


def _lit_bool(val: bool) -> dict[str, Any]:
    return {"expr": {"Literal": {"Value": "true" if val else "false"}}}


def _lit_num(val: int | float, suffix: str = "D") -> dict[str, Any]:
    return {"expr": {"Literal": {"Value": f"{val}{suffix}"}}}


def _solid_color(hex_color: str) -> dict[str, Any]:
    return {"solid": {"color": _lit_str(hex_color)}}


def _col_field(table: str, col: str) -> dict[str, Any]:
    return {
        "Column": {
            "Expression": {"SourceRef": {"Entity": table}},
            "Property": col,
        }
    }


def _meas_field(table: str, measure: str) -> dict[str, Any]:
    return {
        "Measure": {
            "Expression": {"SourceRef": {"Entity": table}},
            "Property": measure,
        }
    }


def _proj_col(table: str, col: str, display_name: str | None = None) -> dict[str, Any]:
    ref = f"{table}.{col}"
    out: dict[str, Any] = {
        "field": _col_field(table, col),
        "queryRef": ref,
        "nativeQueryRef": col,
    }
    if display_name:
        out["displayName"] = display_name
    return out


def _proj_meas(table: str, measure: str, display_name: str | None = None) -> dict[str, Any]:
    ref = f"{table}.{measure}"
    out: dict[str, Any] = {
        "field": _meas_field(table, measure),
        "queryRef": ref,
        "nativeQueryRef": measure,
    }
    if display_name:
        out["displayName"] = display_name
    return out


def _container_objects(
    *,
    title: str | None = None,
    subtitle: str | None = None,
    show_border: bool = True,
    bg_hex: str = "#FFFFFF",
    border_hex: str = "#E2E8F0",
) -> dict[str, Any]:
    objs: dict[str, Any] = {
        "background": [
            {
                "properties": {
                    "show": _lit_bool(True),
                    "color": _solid_color(bg_hex),
                    "transparency": _lit_num(0),
                }
            }
        ],
        "border": [
            {
                "properties": {
                    "show": _lit_bool(show_border),
                    "color": _solid_color(border_hex),
                    "radius": _lit_num(6),
                }
            }
        ],
        "dropShadow": [{"properties": {"show": _lit_bool(False)}}],
    }
    if title is not None:
        objs["title"] = [
            {
                "properties": {
                    "show": _lit_bool(True),
                    "text": _lit_str(title),
                    "fontColor": _solid_color("#0F172A"),
                    "fontFamily": _lit_str("Segoe UI Semibold"),
                    "fontSize": _lit_num(11),
                }
            }
        ]
    else:
        objs["title"] = [{"properties": {"show": _lit_bool(False)}}]
    if subtitle is not None:
        objs["subTitle"] = [
            {
                "properties": {
                    "show": _lit_bool(True),
                    "text": _lit_str(subtitle),
                    "fontColor": _solid_color("#475569"),
                    "fontFamily": _lit_str("Segoe UI"),
                    "fontSize": _lit_num(9),
                }
            }
        ]
    return objs


def _wrap_visual(
    name: str,
    *,
    x: int,
    y: int,
    width: int,
    height: int,
    z: int,
    tab_order: int,
    visual_payload: dict[str, Any],
) -> dict[str, Any]:
    return {
        "$schema": VISUAL_CONTAINER_SCHEMA,
        "name": name,
        "position": {
            "x": x,
            "y": y,
            "z": z,
            "height": height,
            "width": width,
            "tabOrder": tab_order,
        },
        "visual": visual_payload,
    }


def _make_textbox(
    name: str,
    *,
    x: int,
    y: int,
    width: int,
    height: int,
    z: int,
    tab_order: int,
    paragraphs: list[list[dict[str, Any]]],
    bg_hex: str = "#FFFFFF",
    border_hex: str = "#E2E8F0",
) -> dict[str, Any]:
    return _wrap_visual(
        name,
        x=x,
        y=y,
        width=width,
        height=height,
        z=z,
        tab_order=tab_order,
        visual_payload={
            "visualType": "textbox",
            "objects": {
                "general": [
                    {
                        "properties": {
                            "paragraphs": [{"textRuns": runs} for runs in paragraphs],
                        }
                    }
                ]
            },
            "visualContainerObjects": _container_objects(bg_hex=bg_hex, border_hex=border_hex),
        },
    )


def _header_textbox(
    name: str,
    *,
    title: str,
    subtitle: str,
    width: int,
    z: int = 1000,
) -> dict[str, Any]:
    return _make_textbox(
        name,
        x=24,
        y=24,
        width=width,
        height=64,
        z=z,
        tab_order=1000,
        bg_hex="#EEF2FF",
        border_hex="#C7D2FE",
        paragraphs=[
            [
                {
                    "value": title,
                    "textStyle": {
                        "fontFamily": "Segoe UI Semibold",
                        "fontSize": "18pt",
                        "color": "#1E1B4B",
                    },
                }
            ],
            [
                {
                    "value": subtitle,
                    "textStyle": {
                        "fontFamily": "Segoe UI",
                        "fontSize": "9pt",
                        "color": "#4338CA",
                    },
                }
            ],
        ],
    )


def _make_slicer(
    name: str,
    *,
    x: int,
    y: int,
    width: int,
    height: int,
    z: int,
    tab_order: int,
    table: str,
    col: str,
    header_label: str,
    mode: str = "Dropdown",
    single_select: bool = False,
) -> dict[str, Any]:
    slicer_objects: dict[str, Any] = {
        "data": [{"properties": {"mode": _lit_str(mode)}}],
        "header": [
            {
                "properties": {
                    "show": _lit_bool(True),
                    "text": _lit_str(header_label),
                    "fontColor": _solid_color("#475569"),
                    "fontFamily": _lit_str("Segoe UI Semibold"),
                    "textSize": _lit_num(9),
                }
            }
        ],
    }
    if single_select:
        slicer_objects["selection"] = [
            {
                "properties": {
                    "singleSelect": _lit_bool(True),
                }
            }
        ]
    return _wrap_visual(
        name,
        x=x,
        y=y,
        width=width,
        height=height,
        z=z,
        tab_order=tab_order,
        visual_payload={
            "visualType": "slicer",
            "query": {
                "queryState": {
                    "Values": {"projections": [_proj_col(table, col, header_label)]},
                }
            },
            "objects": slicer_objects,
            "visualContainerObjects": _container_objects(),
            "drillFilterOtherVisuals": True,
        },
    )


def _make_card(
    name: str,
    *,
    x: int,
    y: int,
    width: int,
    height: int,
    z: int,
    tab_order: int,
    measure: str,
    label: str,
    value_color_hex: str = "#0F172A",
    border_hex: str = "#E2E8F0",
    conditional_color_measure: str | None = None,
) -> dict[str, Any]:
    if conditional_color_measure:
        color_expr: dict[str, Any] = {
            "solid": {"color": {"expr": _meas_field("_Measures", conditional_color_measure)}}
        }
    else:
        color_expr = _solid_color(value_color_hex)

    return _wrap_visual(
        name,
        x=x,
        y=y,
        width=width,
        height=height,
        z=z,
        tab_order=tab_order,
        visual_payload={
            "visualType": "card",
            "query": {
                "queryState": {
                    "Values": {"projections": [_proj_meas("_Measures", measure, label)]},
                }
            },
            "objects": {
                "labels": [
                    {
                        "properties": {
                            "color": color_expr,
                            "fontFamily": _lit_str("Segoe UI Semibold"),
                            "fontSize": _lit_num(24),
                        }
                    }
                ],
                "categoryLabels": [
                    {
                        "properties": {
                            "show": _lit_bool(True),
                            "color": _solid_color("#475569"),
                            "fontFamily": _lit_str("Segoe UI"),
                            "fontSize": _lit_num(9),
                        }
                    }
                ],
            },
            "visualContainerObjects": _container_objects(border_hex=border_hex),
            "drillFilterOtherVisuals": True,
        },
    )


def _make_chart(
    name: str,
    *,
    visual_type: str,
    x: int,
    y: int,
    width: int,
    height: int,
    z: int,
    tab_order: int,
    title: str,
    subtitle: str | None,
    cat_table: str,
    cat_col: str,
    cat_label: str,
    measures: list[tuple[str, str, str]],
) -> dict[str, Any]:
    """Create a `clusteredColumnChart` or `clusteredBarChart` with explicit series colors."""
    y_projs = [_proj_meas("_Measures", m, lbl) for m, lbl, _ in measures]
    data_points = [
        {
            "selector": {"metadata": f"_Measures.{m}"},
            "properties": {"fill": _solid_color(hex_c)},
        }
        for m, _, hex_c in measures
    ]
    return _wrap_visual(
        name,
        x=x,
        y=y,
        width=width,
        height=height,
        z=z,
        tab_order=tab_order,
        visual_payload={
            "visualType": visual_type,
            "query": {
                "queryState": {
                    "Category": {"projections": [_proj_col(cat_table, cat_col, cat_label)]},
                    "Y": {"projections": y_projs},
                }
            },
            "objects": {
                "dataPoint": data_points,
                "legend": [
                    {
                        "properties": {
                            "show": _lit_bool(True),
                            "position": _lit_str("Top"),
                        }
                    }
                ],
            },
            "visualContainerObjects": _container_objects(title=title, subtitle=subtitle),
            "drillFilterOtherVisuals": True,
        },
    )


def _make_table(
    name: str,
    *,
    x: int,
    y: int,
    width: int,
    height: int,
    z: int,
    tab_order: int,
    title: str,
    subtitle: str | None,
    columns: list[tuple[str, str, str, str]],
) -> dict[str, Any]:
    """Create a `tableEx` visual. Each column tuple is (kind='col'|'meas', table, field, label)."""
    projs = [
        _proj_col(t, f, lbl) if kind == "col" else _proj_meas(t, f, lbl)
        for kind, t, f, lbl in columns
    ]
    return _wrap_visual(
        name,
        x=x,
        y=y,
        width=width,
        height=height,
        z=z,
        tab_order=tab_order,
        visual_payload={
            "visualType": "tableEx",
            "query": {
                "queryState": {
                    "Values": {"projections": projs},
                }
            },
            "visualContainerObjects": _container_objects(title=title, subtitle=subtitle),
            "drillFilterOtherVisuals": True,
        },
    )


def build_all_page_visuals() -> dict[str, list[dict[str, Any]]]:
    """Return all PBIR visual definitions grouped by Pillar 3 page_id."""
    page1 = [
        _header_textbox(
            "p1_header",
            title="ASC 606 Double-Entry Ledger & Bitemporal GMV",
            subtitle="31,490 real merrec orders | Point-in-time ASOF pricing vs. Naive latest-price join | 0-cent ledger conservation",
            width=760,
        ),
        _make_slicer(
            "p1_slicer_month",
            x=800,
            y=24,
            width=144,
            height=64,
            z=1100,
            tab_order=1100,
            table="dim_month",
            col="month_label",
            header_label="Month",
            mode="Dropdown",
        ),
        _make_slicer(
            "p1_slicer_stratum",
            x=960,
            y=24,
            width=140,
            height=64,
            z=1200,
            tab_order=1200,
            table="dim_stratum",
            col="stratum_label",
            header_label="Cohort Stratum",
            mode="Dropdown",
        ),
        _make_slicer(
            "p1_slicer_takerate",
            x=1116,
            y=24,
            width=140,
            height=64,
            z=1300,
            tab_order=1300,
            table="Param_TakeRatePct",
            col="TakeRatePct",
            header_label="Take Rate % [Sim]",
            mode="Dropdown",
            single_select=True,
        ),
        _make_card(
            "p1_kpi_gmv",
            x=24,
            y=104,
            width=296,
            height=96,
            z=2000,
            tab_order=2000,
            measure="Observed Buy GMV ($)",
            label="Observed Buy GMV [Empirical]",
            value_color_hex="#2563EB",
            border_hex="#BFDBFE",
        ),
        _make_card(
            "p1_kpi_net_rev",
            x=336,
            y=104,
            width=296,
            height=96,
            z=2100,
            tab_order=2100,
            measure="ASC 606 Net Commission Revenue ($)",
            label="ASC 606 Net Revenue [Sim]",
            value_color_hex="#0D9488",
            border_hex="#99F6E4",
        ),
        _make_card(
            "p1_kpi_whatif_rev",
            x=648,
            y=104,
            width=296,
            height=96,
            z=2200,
            tab_order=2200,
            measure="Simulated What-If Net Revenue ($)",
            label="What-If Net Revenue [Sim]",
            value_color_hex="#D97706",
            border_hex="#FDE68A",
        ),
        _make_card(
            "p1_kpi_receivable",
            x=960,
            y=104,
            width=296,
            height=96,
            z=2300,
            tab_order=2300,
            measure="Honest Seller Receivable ($)",
            label="Seller Receivable (292 Neg. Orders)",
            value_color_hex="#E11D48",
            border_hex="#FECDD3",
        ),
        _make_chart(
            "p1_chart_bitemporal",
            visual_type="clusteredColumnChart",
            x=24,
            y=216,
            width=608,
            height=480,
            z=3000,
            tab_order=3000,
            title="Bitemporal ASOF Benchmark vs. Naive Latest-Price Join",
            subtitle="[Empirical Fact] Monthly USD benchmark & absolute drift from look-ahead leakage",
            cat_table="dim_month",
            cat_col="month_label",
            cat_label="Month",
            measures=[
                ("Bitemporal Initial Market Benchmark ($)", "Bitemporal ASOF ($)", "#3730A3"),
                ("Naive Latest Market Benchmark ($)", "Naive Latest ($)", "#64748B"),
                ("Naive Latest-Price Drift Abs ($)", "Abs Drift ($)", "#D97706"),
            ],
        ),
        _make_table(
            "p1_table_trial_balance",
            x=648,
            y=216,
            width=608,
            height=480,
            z=3100,
            tab_order=3100,
            title="ASC 606 Account-Level Trial Balance & Conservation Check",
            subtitle="[Calibrated Simulation] Exact INT64-cent double-entry ledger (162,480 entries, 0-cent drift)",
            columns=[
                ("col", "fact_settlement_ledger", "Account Display", "Ledger Account"),
                ("meas", "_Measures", "Ledger Total Debits ($)", "Debits ($)"),
                ("meas", "_Measures", "Ledger Total Credits ($)", "Credits ($)"),
                ("meas", "_Measures", "Ledger Imbalance (Cents)", "Drift (c)"),
                ("meas", "_Measures", "Negative Payout Orders", "Neg. Orders"),
                ("meas", "_Measures", "SVG Ledger Balance Badge", "Status"),
            ],
        ),
    ]

    page2 = [
        _header_textbox(
            "p2_header",
            title="LSH, Splink EM & Ogata Hawkes Forensics",
            subtitle="225K listings MinHash LSH | 31K Splink catalog linkage | 3,354 users Ogata Hawkes MLE | Nigrini Benford",
            width=916,
        ),
        _make_slicer(
            "p2_slicer_stratum",
            x=956,
            y=24,
            width=300,
            height=64,
            z=1100,
            tab_order=1100,
            table="dim_stratum",
            col="stratum_label",
            header_label="Cohort Stratum",
            mode="Dropdown",
        ),
        _make_card(
            "p2_kpi_lsh",
            x=24,
            y=104,
            width=296,
            height=96,
            z=2000,
            tab_order=2000,
            measure="LSH Near-Dup Match Rate",
            label="LSH Near-Dup Match Rate [Empirical]",
            value_color_hex="#3730A3",
            border_hex="#C7D2FE",
        ),
        _make_card(
            "p2_kpi_splink",
            x=336,
            y=104,
            width=296,
            height=96,
            z=2100,
            tab_order=2100,
            measure="Splink Catalog Compression",
            label="Splink Catalog Compression [Empirical]",
            value_color_hex="#0D9488",
            border_hex="#99F6E4",
        ),
        _make_card(
            "p2_kpi_hawkes_flagged",
            x=648,
            y=104,
            width=296,
            height=96,
            z=2200,
            tab_order=2200,
            measure="Hawkes Burst Flagged Users",
            label="Hawkes Burst Flagged Users [Empirical]",
            value_color_hex="#E11D48",
            border_hex="#FECDD3",
        ),
        _make_card(
            "p2_kpi_hawkes_n",
            x=960,
            y=104,
            width=296,
            height=96,
            z=2300,
            tab_order=2300,
            measure="Hawkes Median Branching Ratio",
            label="Median Branching Ratio n [Empirical]",
            value_color_hex="#D97706",
            border_hex="#FDE68A",
        ),
        _make_chart(
            "p2_chart_naive_vs_sota",
            visual_type="clusteredBarChart",
            x=24,
            y=216,
            width=608,
            height=232,
            z=3000,
            tab_order=3000,
            title="Naive Baseline vs. SOTA Forensics Lift",
            subtitle="MinHash LSH, Splink EM, Hawkes MLE & Temporal Motifs (0-100% scale)",
            cat_table="fact_forensics_benchmarks",
            cat_col="benchmark_label",
            cat_label="Benchmark",
            measures=[
                ("Forensics SOTA Score", "SOTA Upgrade", "#3730A3"),
                ("Forensics Naive Score", "Naive Baseline", "#64748B"),
            ],
        ),
        _make_chart(
            "p2_chart_hawkes_stratum",
            visual_type="clusteredColumnChart",
            x=648,
            y=216,
            width=608,
            height=232,
            z=3100,
            tab_order=3100,
            title="Hawkes Tail Burst Isolation vs. Naive P95 Volume Flag",
            subtitle="[Empirical Fact] Steady power shoppers falsely flagged by volume vs. Hawkes joint-tail filter",
            cat_table="dim_stratum",
            cat_col="stratum_label",
            cat_label="Cohort Stratum",
            measures=[
                ("Hawkes Burst Flagged Users", "Hawkes Flagged (SOTA)", "#E11D48"),
                ("Naive P95 Volume Flagged Users", "Naive P95 Volume", "#64748B"),
            ],
        ),
        _make_table(
            "p2_table_benford",
            x=24,
            y=464,
            width=608,
            height=232,
            z=4000,
            tab_order=4000,
            title="Nigrini 1st- & 2nd-Order Benford Forensics Suite",
            subtitle="[Empirical Fact] Price clustering & ad-cost digit diagnostics across Mercari & Criteo",
            columns=[
                ("col", "fact_benford_forensics", "Series Display", "Dataset Series"),
                ("col", "fact_benford_forensics", "n_values", "N"),
                ("col", "fact_benford_forensics", "first_digit_mad", "1st-Digit MAD"),
                ("col", "fact_benford_forensics", "second_order_mad", "2nd-Order MAD"),
                ("col", "fact_benford_forensics", "Conformity Display", "Conformity"),
            ],
        ),
        _make_table(
            "p2_table_hawkes_svg",
            x=648,
            y=464,
            width=608,
            height=232,
            z=4100,
            tab_order=4100,
            title="Hawkes Burst Intensity by Stratum",
            subtitle="[Empirical Fact] Fitted users (>=2,000 events), tail flags & inline branching-ratio bar",
            columns=[
                ("col", "dim_stratum", "stratum_label", "Stratum"),
                ("meas", "_Measures", "Hawkes Users Fitted", "Fitted Users"),
                ("meas", "_Measures", "Hawkes Burst Flagged Users", "Flagged"),
                ("meas", "_Measures", "Hawkes Median Branching Ratio", "Median n"),
                ("meas", "_Measures", "SVG Hawkes Burst Bar", "Burst Bar"),
            ],
        ),
    ]

    page3 = [
        _header_textbox(
            "p3_header",
            title="CTMC & Exact Shapley-Owen Attribution",
            subtitle="16.47M Criteo impressions | Criteo cat9 channel IDs are anonymized hashes | Dollar ROAS is [Calibrated Simulation]",
            width=612,
        ),
        _make_slicer(
            "p3_slicer_union",
            x=652,
            y=24,
            width=188,
            height=64,
            z=1100,
            tab_order=1100,
            table="dim_channel",
            col="Union Display",
            header_label="Channel Union",
            mode="Dropdown",
        ),
        _make_slicer(
            "p3_slicer_aov",
            x=856,
            y=24,
            width=192,
            height=64,
            z=1200,
            tab_order=1200,
            table="Param_CriteoAovUSD",
            col="CriteoAovUSD",
            header_label="Criteo AOV $ [Sim]",
            mode="Dropdown",
            single_select=True,
        ),
        _make_slicer(
            "p3_slicer_blend",
            x=1064,
            y=24,
            width=192,
            height=64,
            z=1300,
            tab_order=1300,
            table="Param_CtmcOwenBlend",
            col="CtmcOwenBlend",
            header_label="Table ROAS Blend (CTMC)",
            mode="Dropdown",
            single_select=True,
        ),
        _make_card(
            "p3_kpi_convs",
            x=24,
            y=104,
            width=296,
            height=96,
            z=2000,
            tab_order=2000,
            measure="Criteo OOT Empirical Conversions",
            label="OOT Empirical Conversions [Empirical]",
            value_color_hex="#2563EB",
            border_hex="#BFDBFE",
        ),
        _make_card(
            "p3_kpi_ctmc",
            x=336,
            y=104,
            width=296,
            height=96,
            z=2100,
            tab_order=2100,
            measure="CTMC 72h KPI Display",
            label="CTMC 72h Share (Top Ch / Filtered)",
            value_color_hex="#0D9488",
            border_hex="#99F6E4",
        ),
        _make_card(
            "p3_kpi_owen",
            x=648,
            y=104,
            width=296,
            height=96,
            z=2200,
            tab_order=2200,
            measure="Owen Coalitional KPI Display",
            label="Owen Share (Top Ch / Filtered)",
            value_color_hex="#7C3AED",
            border_hex="#DDD6FE",
        ),
        _make_card(
            "p3_kpi_roas",
            x=960,
            y=104,
            width=296,
            height=96,
            z=2300,
            tab_order=2300,
            measure="Simulated Blended OOT ROAS",
            label="Calibrated OOT ROAS [Calibrated Sim]",
            value_color_hex="#D97706",
            border_hex="#FDE68A",
        ),
        _make_chart(
            "p3_chart_attribution",
            visual_type="clusteredBarChart",
            x=24,
            y=216,
            width=608,
            height=480,
            z=3000,
            tab_order=3000,
            title="Channel Attribution Share Across 7 Models",
            subtitle="Last-Click vs. DTMC vs. CTMC (24h/72h/168h) vs. Exact Shapley & Owen",
            cat_table="dim_channel",
            cat_col="Channel Display",
            cat_label="Ad Channel (Anonymized)",
            measures=[
                ("Criteo CTMC 72h Share", "CTMC 72h", "#3730A3"),
                ("Criteo Owen Coalitional Share", "Owen Coalitional", "#0D9488"),
                ("Criteo Last-Click Share", "Last-Click (Naive)", "#64748B"),
                ("Criteo DTMC Share", "DTMC", "#94A3B8"),
                ("Criteo Shapley Share", "Exact Shapley", "#2563EB"),
                ("Criteo CTMC 24h Share", "CTMC 24h", "#7C3AED"),
                ("Criteo CTMC 168h Share", "CTMC 168h", "#D97706"),
            ],
        ),
        _make_table(
            "p3_table_channels",
            x=648,
            y=216,
            width=608,
            height=480,
            z=3100,
            tab_order=3100,
            title="Channel Attribution & Calibrated OOT ROAS [Calibrated Simulation]",
            subtitle="Shares are [Causal Estimate]; ROAS uses AOV, Blend & $100K allocated spend [Calibrated Simulation]",
            columns=[
                ("col", "dim_channel", "Channel Display", "Ad Channel"),
                ("col", "dim_channel", "Union Display", "Channel Union"),
                ("meas", "_Measures", "Criteo Last-Click Share", "Last-Click"),
                ("meas", "_Measures", "Criteo CTMC 72h Share", "CTMC 72h"),
                ("meas", "_Measures", "Criteo Owen Coalitional Share", "Owen"),
                ("meas", "_Measures", "Simulated Channel OOT ROAS", "ROAS [Sim]"),
                ("meas", "_Measures", "SVG Attribution Shift Pill", "CTMC Shift"),
            ],
        ),
    ]

    page4 = [
        _header_textbox(
            "p4_header",
            title="Pillar 3 Governance, SLA Triage & Epistemic Legend",
            subtitle="Automated 10-gate verification across P3-M0 to P3-M5 | Zero hardcoded KPIs | Tabular Editor 2 BPA = 0",
            width=916,
        ),
        _make_slicer(
            "p4_slicer_module",
            x=956,
            y=24,
            width=300,
            height=64,
            z=1100,
            tab_order=1100,
            table="fact_incident_triage_gates",
            col="module_name",
            header_label="Pillar 3 Module",
            mode="Dropdown",
        ),
        _make_card(
            "p4_kpi_passed",
            x=24,
            y=104,
            width=400,
            height=96,
            z=2000,
            tab_order=2000,
            measure="SLA Gates Passed",
            label="SLA Gates Passed [Empirical]",
            border_hex="#A7F3D0",
            conditional_color_measure="SLA Status Color Hex",
        ),
        _make_card(
            "p4_kpi_total",
            x=440,
            y=104,
            width=400,
            height=96,
            z=2100,
            tab_order=2100,
            measure="SLA Gates Total",
            label="Total Automated Gates [Empirical]",
            value_color_hex="#3730A3",
            border_hex="#C7D2FE",
        ),
        _make_card(
            "p4_kpi_rate",
            x=856,
            y=104,
            width=400,
            height=96,
            z=2200,
            tab_order=2200,
            measure="SLA Pass Rate",
            label="SLA Pass Rate [Empirical]",
            border_hex="#A7F3D0",
            conditional_color_measure="SLA Status Color Hex",
        ),
        _make_table(
            "p4_table_triage",
            x=24,
            y=216,
            width=1232,
            height=340,
            z=3000,
            tab_order=3000,
            title="Gate-by-Gate Automated Triage Matrix (P3-M0 through P3-M5)",
            subtitle="[Empirical Fact] Verbatim audit gate outcomes from local CPU runs and Tabular Editor 2.29.0 BPA",
            columns=[
                ("col", "fact_incident_triage_gates", "module_name", "Module"),
                ("col", "fact_incident_triage_gates", "Gate Display", "Governance Gate"),
                ("col", "fact_incident_triage_gates", "status_label", "Status"),
                ("col", "fact_incident_triage_gates", "evidence", "Verified Audit Evidence"),
            ],
        ),
        _make_textbox(
            "p4_legend_epistemic",
            x=24,
            y=572,
            width=1232,
            height=124,
            z=4000,
            tab_order=4000,
            paragraphs=[
                [
                    {
                        "value": "Epistemic Tagging Legend (Anti-Shortcut Contract)",
                        "textStyle": {
                            "fontFamily": "Segoe UI Semibold",
                            "fontSize": "11pt",
                            "color": "#0F172A",
                        },
                    }
                ],
                [
                    {
                        "value": "[Empirical Fact]: ",
                        "textStyle": {
                            "fontFamily": "Segoe UI Semibold",
                            "fontSize": "9pt",
                            "color": "#1E3A5F",
                        },
                    },
                    {
                        "value": "Directly observed in raw Mercari (35.84M rows) or Criteo (16.47M rows) data — e.g., GMV, bitemporal ASOF drift, LSH/Splink catalog matches, Hawkes burst flags, Benford MAD, and SLA gates.",
                        "textStyle": {
                            "fontFamily": "Segoe UI",
                            "fontSize": "9pt",
                            "color": "#475569",
                        },
                    },
                ],
                [
                    {
                        "value": "[Causal Estimate]: ",
                        "textStyle": {
                            "fontFamily": "Segoe UI Semibold",
                            "fontSize": "9pt",
                            "color": "#0D9488",
                        },
                    },
                    {
                        "value": "Estimated via formal attribution/identification math under explicit assumptions — e.g., Continuous-Time Absorbing Markov expm(Q*tau) and Exact 2^10 Shapley-Owen conversion shares.",
                        "textStyle": {
                            "fontFamily": "Segoe UI",
                            "fontSize": "9pt",
                            "color": "#475569",
                        },
                    },
                ],
                [
                    {
                        "value": "[Calibrated Simulation]: ",
                        "textStyle": {
                            "fontFamily": "Segoe UI Semibold",
                            "fontSize": "9pt",
                            "color": "#D97706",
                        },
                    },
                    {
                        "value": "Parameterized economic overlays where raw datasets lack fee/budget ledgers — e.g., ASC 606 10% take-rate / 3% refund ledger, Take Rate % slider, Criteo AOV $ slider, and calibrated OOT dollar ROAS.",
                        "textStyle": {
                            "fontFamily": "Segoe UI",
                            "fontSize": "9pt",
                            "color": "#475569",
                        },
                    },
                ],
            ],
        ),
    ]

    return {
        "p1_ledger_bitemporal": page1,
        "p2_forensics_hawkes": page2,
        "p3_attribution_roas": page3,
        "p4_governance_triage": page4,
    }


def write_marketplace_pbir_visuals(pages_dir: Path) -> dict[str, Any]:
    """Write all `visual.json` files cleanly under `pages/<page_id>/visuals/<visual_id>/`."""
    all_pages = build_all_page_visuals()
    counts: dict[str, int] = {}
    for page_id, visuals in all_pages.items():
        visuals_root = pages_dir / page_id / "visuals"
        if visuals_root.exists():
            shutil.rmtree(visuals_root)
        visuals_root.mkdir(parents=True, exist_ok=True)
        for vis in visuals:
            vdir = visuals_root / vis["name"]
            vdir.mkdir(parents=True, exist_ok=True)
            (vdir / "visual.json").write_text(
                json.dumps(vis, indent=2) + "\n",
                encoding="utf-8",
            )
        counts[page_id] = len(visuals)
    return {
        "pages_populated": len(counts),
        "total_visuals": sum(counts.values()),
        "visuals_per_page": counts,
    }
