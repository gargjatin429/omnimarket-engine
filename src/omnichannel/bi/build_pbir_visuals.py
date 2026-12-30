"""Programmatic PBIR v2.0.0 (`visualContainer/2.7.0`) visual builder for Pillar 1 dashboard.

Upgrades `bi/omnimarket.Report/` to the modern PBIR `definition/` layout matching Pillars 2 & 3,
registers the shared Light Executive theme (`bi/shared/omnimarket_light_executive.json`), and
populates 4 non-overlapping `1280x720` executive pages bound strictly to real Pillar 1 TMDL names.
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


def build_all_p1_page_visuals() -> dict[str, list[dict[str, Any]]]:
    """Return all PBIR visual definitions grouped by Pillar 1 page_id."""
    page1 = [
        _header_textbox(
            "p1_header",
            title="Executive Demand & Stockout Physics",
            subtitle="FreshRetailNet-50K (4.83M rows, 18 cities, 898 stores) | City & category IDs are anonymized in source data",
            width=760,
        ),
        _make_slicer(
            "p1_slicer_city",
            x=800,
            y=24,
            width=220,
            height=64,
            z=1100,
            tab_order=1100,
            table="dim_city",
            col="city_label",
            header_label="City (Anonymized)",
            mode="Dropdown",
        ),
        _make_slicer(
            "p1_slicer_category",
            x=1036,
            y=24,
            width=220,
            height=64,
            z=1200,
            tab_order=1200,
            table="dim_product",
            col="Category Display",
            header_label="Product Category",
            mode="Dropdown",
        ),
        _make_card(
            "p1_kpi_raw_sales",
            x=24,
            y=104,
            width=296,
            height=96,
            z=2000,
            tab_order=2000,
            measure="Raw POS Sales Units",
            label="Raw POS Sales Units [Empirical]",
            value_color_hex="#2563EB",
            border_hex="#BFDBFE",
        ),
        _make_card(
            "p1_kpi_mnar_rec",
            x=336,
            y=104,
            width=296,
            height=96,
            z=2100,
            tab_order=2100,
            measure="MNAR Recovered Demand Units",
            label="MNAR Recovered Demand [Causal]",
            value_color_hex="#0D9488",
            border_hex="#99F6E4",
        ),
        _make_card(
            "p1_kpi_stockout",
            x=648,
            y=104,
            width=296,
            height=96,
            z=2200,
            tab_order=2200,
            measure="Open-Hour Stockout Rate %",
            label="Open-Hour Stockout Rate [Empirical]",
            value_color_hex="#E11D48",
            border_hex="#FECDD3",
        ),
        _make_card(
            "p1_kpi_chronic",
            x=960,
            y=104,
            width=296,
            height=96,
            z=2300,
            tab_order=2300,
            measure="EB Confirmed Chronic Stores (95%)",
            label="EB Chronic Stores (95%) [Empirical]",
            value_color_hex="#D97706",
            border_hex="#FDE68A",
        ),
        _make_chart(
            "p1_chart_demand_city",
            visual_type="clusteredColumnChart",
            x=24,
            y=216,
            width=608,
            height=480,
            z=3000,
            tab_order=3000,
            title="MNAR Recovered Latent Demand vs. Raw POS Sales by City",
            subtitle="Gamma-Poisson intraday stockout recovery [Causal Estimate] vs. raw censored POS [Empirical Fact]",
            cat_table="dim_city",
            cat_col="city_label",
            cat_label="City",
            measures=[
                ("MNAR Recovered Demand Units", "MNAR Recovered (SOTA)", "#3730A3"),
                ("Raw POS Sales Units", "Raw POS Baseline", "#64748B"),
            ],
        ),
        _make_table(
            "p1_table_city_eb",
            x=648,
            y=216,
            width=608,
            height=480,
            z=3100,
            tab_order=3100,
            title="City Stockout Physics & Empirical Bayes Shrinkage (Inline SVGs)",
            subtitle="[Empirical Fact] Open-hour stockout bullet vs. 55% chronic threshold & EB 95% credible whisker",
            columns=[
                ("col", "dim_city", "city_label", "City"),
                ("meas", "_Measures", "Raw POS Sales Units", "Raw POS"),
                ("meas", "_Measures", "MNAR Latent Demand Uplift %", "MNAR Uplift"),
                ("meas", "_Measures", "Open-Hour Stockout Rate %", "Stockout %"),
                ("meas", "_Measures", "SVG Stockout Risk Bullet", "Risk Bullet"),
                ("meas", "_Measures", "EB Posterior Stockout Rate", "EB Post %"),
                ("meas", "_Measures", "SVG EB Credible Interval Whisker", "EB 95% CI"),
            ],
        ),
    ]

    page2 = [
        _header_textbox(
            "p2_header",
            title="Two-Tier Reconciliation & MAPIE Conformal Intervals",
            subtitle="348.7K 7-day holdout forecasts | City IDs are anonymized in source data | MinT + KKT WLS vs. SeasonalNaive",
            width=760,
        ),
        _make_slicer(
            "p2_slicer_city",
            x=800,
            y=24,
            width=220,
            height=64,
            z=1100,
            tab_order=1100,
            table="dim_city",
            col="city_label",
            header_label="City (Anonymized)",
            mode="Dropdown",
        ),
        _make_slicer(
            "p2_slicer_split",
            x=1036,
            y=24,
            width=220,
            height=64,
            z=1200,
            tab_order=1200,
            table="dim_fiscal_calendar",
            col="Split Display",
            header_label="Evaluation Split",
            mode="Dropdown",
        ),
        _make_card(
            "p2_kpi_wape_sota",
            x=24,
            y=104,
            width=296,
            height=96,
            z=2000,
            tab_order=2000,
            measure="Store-SKU Holdout WAPE (SOTA)",
            label="Holdout WAPE (SOTA) [Causal]",
            value_color_hex="#3730A3",
            border_hex="#C7D2FE",
        ),
        _make_card(
            "p2_kpi_wape_naive",
            x=336,
            y=104,
            width=296,
            height=96,
            z=2100,
            tab_order=2100,
            measure="Store-SKU Holdout WAPE (Naive)",
            label="Holdout WAPE (Naive Baseline)",
            value_color_hex="#64748B",
            border_hex="#CBD5E1",
        ),
        _make_card(
            "p2_kpi_mapie_cov",
            x=648,
            y=104,
            width=296,
            height=96,
            z=2200,
            tab_order=2200,
            measure="MAPIE 90% PI Empirical Coverage",
            label="MAPIE 90% PI Cov (Target 88-92%)",
            border_hex="#A7F3D0",
            conditional_color_measure="MAPIE Coverage Status Hex",
        ),
        _make_card(
            "p2_kpi_mapie_uncens",
            x=960,
            y=104,
            width=296,
            height=96,
            z=2300,
            tab_order=2300,
            measure="MAPIE 90% PI Coverage (Uncensored Eval)",
            label="MAPIE Cov (0-Stockout) [Empirical]",
            value_color_hex="#0D9488",
            border_hex="#99F6E4",
        ),
        _make_chart(
            "p2_chart_wape_city",
            visual_type="clusteredColumnChart",
            x=24,
            y=216,
            width=608,
            height=480,
            z=3000,
            tab_order=3000,
            title="Holdout WAPE by City: Two-Tier MinT + KKT WLS vs. SeasonalNaive",
            subtitle="Lower WAPE is better | Evaluated on 7-day held-out eval window",
            cat_table="dim_city",
            cat_col="city_label",
            cat_label="City",
            measures=[
                ("Store-SKU Holdout WAPE (SOTA)", "SOTA Reconciled WAPE", "#3730A3"),
                ("Store-SKU Holdout WAPE (Naive)", "Naive Baseline WAPE", "#64748B"),
                ("Store-SKU Holdout WAPE vs Raw POS (SOTA)", "SOTA vs Raw POS", "#0284C7"),
            ],
        ),
        _make_chart(
            "p2_chart_pi_coverage",
            visual_type="clusteredBarChart",
            x=648,
            y=216,
            width=608,
            height=480,
            z=3100,
            tab_order=3100,
            title="90% Prediction Interval Coverage: Mondrian MAPIE vs. Naive Gaussian",
            subtitle="Target nominal coverage: 90% (88%-92% gate) across all 18 cities",
            cat_table="dim_city",
            cat_col="city_label",
            cat_label="City",
            measures=[
                ("MAPIE 90% PI Empirical Coverage", "Mondrian MAPIE (MNAR)", "#0D9488"),
                ("Naive Gaussian 90% PI Coverage", "Naive Gaussian", "#64748B"),
                ("MAPIE 90% PI Coverage vs Raw POS", "MAPIE vs Raw POS", "#2563EB"),
            ],
        ),
    ]

    page3 = [
        _header_textbox(
            "p3_header",
            title="DoubleML Discount Elasticity & Rainstorm ASCM",
            subtitle="N=4.48M 5-fold LightGBM DoubleML PLR (MNAR vs. Raw attenuation) | Apr 18-23 Southern Rainstorm Ridge ASCM",
            width=916,
        ),
        _make_slicer(
            "p3_slicer_period",
            x=956,
            y=24,
            width=300,
            height=64,
            z=1100,
            tab_order=1100,
            table="fct_ascm_rainstorm_series",
            col="Period Display",
            header_label="Rainstorm Window",
            mode="Dropdown",
        ),
        _make_card(
            "p3_kpi_dml_mnar",
            x=24,
            y=104,
            width=296,
            height=96,
            z=2000,
            tab_order=2000,
            measure="DoubleML Elasticity (MNAR Pooled)",
            label="DoubleML Theta (MNAR) [Causal]",
            value_color_hex="#7C3AED",
            border_hex="#DDD6FE",
        ),
        _make_card(
            "p3_kpi_dml_delta",
            x=336,
            y=104,
            width=296,
            height=96,
            z=2100,
            tab_order=2100,
            measure="DoubleML Raw-vs-Recovered Delta",
            label="Attenuation Bias Recovered [Causal]",
            value_color_hex="#D97706",
            border_hex="#FDE68A",
        ),
        _make_card(
            "p3_kpi_placebo",
            x=648,
            y=104,
            width=296,
            height=96,
            z=2200,
            tab_order=2200,
            measure="DoubleML Placebo p-Value",
            label="Placebo p-Value (Pass > 0.05)",
            border_hex="#A7F3D0",
            conditional_color_measure="DoubleML Placebo Status Hex",
        ),
        _make_card(
            "p3_kpi_ascm",
            x=960,
            y=104,
            width=296,
            height=96,
            z=2300,
            tab_order=2300,
            measure="ASCM Rainstorm Demand Surge %",
            label="Apr 18-23 Storm Surge [Causal]",
            value_color_hex="#0D9488",
            border_hex="#99F6E4",
        ),
        _make_chart(
            "p3_chart_elasticity",
            visual_type="clusteredBarChart",
            x=24,
            y=216,
            width=608,
            height=232,
            z=3000,
            tab_order=3000,
            title="DoubleML PLR vs. Naive OLS Elasticity Benchmarks",
            subtitle="[Causal Estimate] Semi-elasticity theta across pooled, stratum & placebo specifications",
            cat_table="fct_causal_elasticity_summary",
            cat_col="Specification Display",
            cat_label="Causal Specification",
            measures=[
                ("Causal Elasticity Theta", "Semi-Elasticity Theta", "#7C3AED"),
            ],
        ),
        _make_chart(
            "p3_chart_ascm",
            visual_type="clusteredColumnChart",
            x=648,
            y=216,
            width=608,
            height=232,
            z=3100,
            tab_order=3100,
            title="Southern Rainstorm: Treated Actual vs. Ridge ASCM Counterfactual",
            subtitle="[Causal Estimate] Clean 13-city donor pool synthetic control series",
            cat_table="dim_fiscal_calendar",
            cat_col="dt",
            cat_label="Date",
            measures=[
                ("ASCM Treated Actual", "Treated Actual", "#2563EB"),
                ("ASCM Synthetic Counterfactual", "ASCM Counterfactual", "#64748B"),
            ],
        ),
        _make_table(
            "p3_table_causal",
            x=24,
            y=464,
            width=1232,
            height=232,
            z=4000,
            tab_order=4000,
            title="Causal Identification & Placebo Refutation Table (DoubleML PLR vs. Naive OLS)",
            subtitle="[Causal Estimate] Full stratum estimates, implied 10% discount lift & refutation p-values",
            columns=[
                ("col", "fct_causal_elasticity_summary", "Specification Display", "Specification"),
                ("col", "fct_causal_elasticity_summary", "Method Display", "Estimation Method"),
                ("col", "fct_causal_elasticity_summary", "Target Display", "Outcome Target"),
                ("meas", "_Measures", "Causal Elasticity Theta", "Theta"),
                ("meas", "_Measures", "Implied 10% Discount Lift %", "10% Discount Lift"),
                ("meas", "_Measures", "Causal p-Value", "p-Value"),
            ],
        ),
    ]

    page4 = [
        _header_textbox(
            "p4_header",
            title="HiGHS MILP What-If & Sobol QMC Risk",
            subtitle="348.7K eval store-SKUs | Live static re-pricing sliders & 8,192-trial Sobol QMC [Calibrated Simulation]",
            width=502,
        ),
        _make_slicer(
            "p4_slicer_price",
            x=542,
            y=24,
            width=130,
            height=64,
            z=1100,
            tab_order=1100,
            table="Param_UnitPrice",
            col="Unit Price",
            header_label="Unit Price $",
            mode="Dropdown",
            single_select=True,
        ),
        _make_slicer(
            "p4_slicer_margin",
            x=688,
            y=24,
            width=130,
            height=64,
            z=1200,
            tab_order=1200,
            table="Param_GrossMarginPct",
            col="Gross Margin Pct",
            header_label="Gross Margin",
            mode="Dropdown",
            single_select=True,
        ),
        _make_slicer(
            "p4_slicer_salvage",
            x=834,
            y=24,
            width=130,
            height=64,
            z=1300,
            tab_order=1300,
            table="Param_SpoilageSalvagePct",
            col="Spoilage Salvage Pct",
            header_label="Salvage %",
            mode="Dropdown",
            single_select=True,
        ),
        _make_slicer(
            "p4_slicer_drop",
            x=980,
            y=24,
            width=130,
            height=64,
            z=1400,
            tab_order=1400,
            table="Param_FixedDropCost",
            col="Fixed Drop Cost",
            header_label="Drop Cost $",
            mode="Dropdown",
            single_select=True,
        ),
        _make_slicer(
            "p4_slicer_goodwill",
            x=1126,
            y=24,
            width=130,
            height=64,
            z=1500,
            tab_order=1500,
            table="Param_GoodwillPenalty",
            col="Goodwill Penalty",
            header_label="Goodwill $",
            mode="Dropdown",
            single_select=True,
        ),
        _make_card(
            "p4_kpi_milp_margin",
            x=24,
            y=104,
            width=296,
            height=96,
            z=2000,
            tab_order=2000,
            measure="Sim Dynamic MILP Margin ($)",
            label="Dynamic MILP Margin [Calibrated Sim]",
            value_color_hex="#3730A3",
            border_hex="#C7D2FE",
        ),
        _make_card(
            "p4_kpi_uplift_usd",
            x=336,
            y=104,
            width=296,
            height=96,
            z=2100,
            tab_order=2100,
            measure="Sim Dynamic MILP Margin Uplift ($)",
            label="MILP Margin Uplift vs Naive [Sim]",
            value_color_hex="#059669",
            border_hex="#A7F3D0",
        ),
        _make_card(
            "p4_kpi_spoilage",
            x=648,
            y=104,
            width=296,
            height=96,
            z=2200,
            tab_order=2200,
            measure="Sim MILP Spoilage Units Saved",
            label="Spoilage Units Saved [Calibrated Sim]",
            value_color_hex="#0D9488",
            border_hex="#99F6E4",
        ),
        _make_card(
            "p4_kpi_qmc_vr",
            x=960,
            y=104,
            width=296,
            height=96,
            z=2300,
            tab_order=2300,
            measure="Sim Sobol QMC Variance Reduction (8192)",
            label="Sobol QMC Var Red (8192) [Sim]",
            value_color_hex="#D97706",
            border_hex="#FDE68A",
        ),
        _make_table(
            "p4_table_milp_city",
            x=24,
            y=216,
            width=608,
            height=340,
            z=3000,
            tab_order=3000,
            title="HiGHS MILP vs. Naive Proportional Allocation by City [Calibrated Sim]",
            subtitle="Reacts live to all 5 What-If dropdowns + inline diverging uplift SVG bar",
            columns=[
                ("col", "dim_city", "city_label", "City"),
                ("meas", "_Measures", "Sim Dynamic MILP Margin ($)", "MILP Margin ($)"),
                ("meas", "_Measures", "Sim Dynamic Naive Margin ($)", "Naive Margin ($)"),
                ("meas", "_Measures", "Sim Dynamic MILP Uplift %", "Uplift %"),
                ("meas", "_Measures", "Sim MILP Dispatches Avoided", "Drops Saved"),
                ("meas", "_Measures", "SVG MILP vs Naive Margin Bar", "Uplift Bar"),
            ],
        ),
        _make_chart(
            "p4_chart_qmc_ladder",
            visual_type="clusteredColumnChart",
            x=648,
            y=216,
            width=608,
            height=340,
            z=3100,
            tab_order=3100,
            title="Scrambled Sobol QMC vs. Naive PRNG Standard Error Ladder",
            subtitle="[Calibrated Simulation] 24-replicate margin risk estimator standard error by trial count",
            cat_table="fct_qmc_convergence_ladder",
            cat_col="n_trials",
            cat_label="Trials (N)",
            measures=[
                ("Sobol QMC Standard Error", "Sobol QMC SE (SOTA)", "#0D9488"),
                ("PRNG MC Standard Error", "Naive PRNG SE", "#64748B"),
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
                        "value": "Epistemic Hygiene Legend (Pillar 1 FreshRetailNet-50K Anti-Shortcut Contract)",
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
                        "value": "Directly observed in 4.83M clean FreshRetailNet-50K store-SKU-days (INT64 micro-units, 0 drift) — raw POS sales, open-hour stockouts, EB chronic stores, and uncensored MAPIE coverage.",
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
                        "value": "MNAR Gamma-Poisson intraday latent demand recovery, 5-fold LightGBM DoubleML discount elasticity (with placebo refutation), and April 18-23 Ridge ASCM + CUPAC rainstorm surge.",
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
                        "value": "Fresh perishable unit economics ($18 crate, 40% margin, 15% salvage, $3.20 drop, $1.80 goodwill). The 5 What-If dropdowns statically re-price the pre-solved HiGHS MILP schedule via Storage Engine SUM scans.",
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
        "p1_executive_demand": page1,
        "p2_forecasting_mapie": page2,
        "p3_causal_rainstorm": page3,
        "p4_milp_whatif_qmc": page4,
    }


def write_p1_pbir_report(bi_root: Path) -> dict[str, Any]:
    """Upgrade `bi/omnimarket.Report/` to PBIR v2.0.0 `definition/` with Light Executive theme & 4 pages."""
    rep_dir = bi_root / "omnimarket.Report"
    def_dir = rep_dir / "definition"
    pages_dir = def_dir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)

    # Remove legacy root report.json once migrated to modern PBIR definition/ layout
    legacy_report = rep_dir / "report.json"
    if legacy_report.is_file():
        legacy_report.unlink()

    theme_filename = "omnimarket_light_executive.json"
    shared_theme_src = bi_root / "shared" / theme_filename
    reg_res_dir = rep_dir / "StaticResources" / "RegisteredResources"
    reg_res_dir.mkdir(parents=True, exist_ok=True)
    if shared_theme_src.is_file():
        shutil.copy2(shared_theme_src, reg_res_dir / theme_filename)

    (rep_dir / ".platform").write_text(
        json.dumps(
            {
                "$schema": "https://developer.microsoft.com/json-schemas/fabric/gitIntegration/platformProperties/2.0.0/schema.json",
                "metadata": {"type": "Report", "displayName": "omnimarket"},
                "config": {
                    "version": "2.0",
                    "logicalId": "00000000-0000-0000-0000-000000000202",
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
                "$schema": "https://developer.microsoft.com/json-schemas/fabric/item/report/definitionProperties/2.0.0/schema.json",
                "version": "4.0",
                "datasetReference": {
                    "byPath": {"path": "../omnimarket.SemanticModel"},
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
        ("p1_executive_demand", "1. Executive Demand & Stockout Physics"),
        ("p2_forecasting_mapie", "2. Two-Tier Reconciliation & MAPIE Conformal"),
        ("p3_causal_rainstorm", "3. DoubleML Elasticity & Rainstorm ASCM"),
        ("p4_milp_whatif_qmc", "4. HiGHS MILP What-If Sliders & Sobol QMC"),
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

    all_pages = build_all_p1_page_visuals()
    counts: dict[str, int] = {}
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
                    "width": 1280,
                    "height": 720,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        visuals_root = p_dir / "visuals"
        if visuals_root.exists():
            shutil.rmtree(visuals_root)
        visuals_root.mkdir(parents=True, exist_ok=True)
        for vis in all_pages[page_id]:
            vdir = visuals_root / vis["name"]
            vdir.mkdir(parents=True, exist_ok=True)
            (vdir / "visual.json").write_text(
                json.dumps(vis, indent=2) + "\n",
                encoding="utf-8",
            )
        counts[page_id] = len(all_pages[page_id])

    return {
        "pages_populated": len(counts),
        "total_visuals": sum(counts.values()),
        "visuals_per_page": counts,
    }
