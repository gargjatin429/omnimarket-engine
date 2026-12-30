"""Programmatic PBIR v2.0.0 (`visualContainer/2.7.0`) visual builder for Pillar 2 dashboard.

Generates non-overlapping `1280x720` Light Executive visuals across all 4 pages of
`bi/omnimarket_fulfillment/omnimarket_fulfillment.Report/definition/pages/*/visuals/`.
Every field binding references real Pillar 2 TMDL tables, columns, and explicit measures verbatim.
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


def build_all_fulfillment_page_visuals() -> dict[str, list[dict[str, Any]]]:
    """Return all PBIR visual definitions grouped by Pillar 2 page_id."""
    page1 = [
        _header_textbox(
            "p1_header",
            title="Fulfillment Control Tower & Operating Dwell",
            subtitle="10.65M clean LaDe orders across 5 cities | 08:00-20:00 active dwell vs. naive wall-clock elapsed",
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
            col="city_name",
            header_label="City",
            mode="Dropdown",
        ),
        _make_slicer(
            "p1_slicer_scenario",
            x=1036,
            y=24,
            width=220,
            height=64,
            z=1200,
            tab_order=1200,
            table="fact_h3_hourly_ops",
            col="Scenario Display",
            header_label="Fulfillment Leg",
            mode="Dropdown",
        ),
        _make_card(
            "p1_kpi_orders",
            x=24,
            y=104,
            width=296,
            height=96,
            z=2000,
            tab_order=2000,
            measure="Total Fulfillment Orders",
            label="Total Clean Orders [Empirical]",
            value_color_hex="#2563EB",
            border_hex="#BFDBFE",
        ),
        _make_card(
            "p1_kpi_active_dwell",
            x=336,
            y=104,
            width=296,
            height=96,
            z=2100,
            tab_order=2100,
            measure="Mean Active Dwell (min)",
            label="Active Dwell 08-20h (min) [Empirical]",
            value_color_hex="#0D9488",
            border_hex="#99F6E4",
        ),
        _make_card(
            "p1_kpi_naive_ratio",
            x=648,
            y=104,
            width=296,
            height=96,
            z=2200,
            tab_order=2200,
            measure="Naive vs Active Dwell Ratio",
            label="Naive / Active Dwell Ratio [Empirical]",
            value_color_hex="#D97706",
            border_hex="#FDE68A",
        ),
        _make_card(
            "p1_kpi_late_breach",
            x=960,
            y=104,
            width=296,
            height=96,
            z=2300,
            tab_order=2300,
            measure="Pickup Late SLA Breach %",
            label="Pickup Late SLA Breach % [Empirical]",
            value_color_hex="#E11D48",
            border_hex="#FECDD3",
        ),
        _make_chart(
            "p1_chart_dwell_city",
            visual_type="clusteredColumnChart",
            x=24,
            y=216,
            width=608,
            height=480,
            z=3000,
            tab_order=3000,
            title="Active Operating Dwell vs. Naive Wall-Clock Elapsed by City",
            subtitle="[Empirical Fact] Overnight sleep inflation removed via 08:00-20:00 operating clock",
            cat_table="dim_city",
            cat_col="city_name",
            cat_label="City Name",
            measures=[
                ("Mean Active Dwell (min)", "Active Dwell (SOTA)", "#3730A3"),
                ("Mean Naive Raw Elapsed (min)", "Naive Wall-Clock", "#64748B"),
            ],
        ),
        _make_table(
            "p1_table_city_ops",
            x=648,
            y=216,
            width=608,
            height=480,
            z=3100,
            tab_order=3100,
            title="5-City Fulfillment Operations & Inline Dwell Bullet",
            subtitle="[Empirical Fact] Order totals, active dwell, pickup SLA, OSM road coverage & inline SVG bullet",
            columns=[
                ("col", "dim_city", "city_name", "City"),
                ("col", "dim_city", "tier_profile", "Profile"),
                ("meas", "_Measures", "Total Fulfillment Orders", "Orders"),
                ("meas", "_Measures", "Mean Active Dwell (min)", "Dwell (m)"),
                ("meas", "_Measures", "Pickup Late SLA Breach %", "Late %"),
                ("meas", "_Measures", "Order-Weighted OSM Road Coverage %", "OSM %"),
                ("meas", "_Measures", "SVG_Dwell_Bullet_Chart", "Dwell Bullet"),
            ],
        ),
    ]

    page2 = [
        _header_textbox(
            "p2_header",
            title="Conformal ETA, 4D R-Vine Tail Risk & Empirical Bayes SLA",
            subtitle="2.22M held-out Oct orders | Mondrian CQR vs. Global MAPIE | 4D R-Vine vs. Gaussian | Unrounded EB shrinkage",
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
            col="city_name",
            header_label="City",
            mode="Dropdown",
        ),
        _make_slicer(
            "p2_slicer_scenario",
            x=1036,
            y=24,
            width=220,
            height=64,
            z=1200,
            tab_order=1200,
            table="fact_conformal_eta_strata",
            col="Scenario Display",
            header_label="Fulfillment Leg",
            mode="Dropdown",
        ),
        _make_card(
            "p2_kpi_cqr_cov",
            x=24,
            y=104,
            width=296,
            height=96,
            z=2000,
            tab_order=2000,
            measure="Mondrian CQR Coverage %",
            label="Mondrian CQR 90% Cov [Empirical]",
            value_color_hex="#3730A3",
            border_hex="#C7D2FE",
        ),
        _make_card(
            "p2_kpi_cqr_winkler",
            x=336,
            y=104,
            width=296,
            height=96,
            z=2100,
            tab_order=2100,
            measure="Mondrian CQR Winkler Score",
            label="Global Winkler Score (5-City)",
            value_color_hex="#0D9488",
            border_hex="#99F6E4",
        ),
        _make_card(
            "p2_kpi_rvine_ll",
            x=648,
            y=104,
            width=296,
            height=96,
            z=2200,
            tab_order=2200,
            measure="R-Vine OOT Log-Likelihood",
            label="4D R-Vine OOT LogLik [Empirical]",
            value_color_hex="#7C3AED",
            border_hex="#DDD6FE",
        ),
        _make_card(
            "p2_kpi_eb_breach",
            x=960,
            y=104,
            width=296,
            height=96,
            z=2300,
            tab_order=2300,
            measure="EB Mean Courier Breach %",
            label="EB Courier Breach % [Empirical]",
            value_color_hex="#D97706",
            border_hex="#FDE68A",
        ),
        _make_chart(
            "p2_chart_conformal_compare",
            visual_type="clusteredBarChart",
            x=24,
            y=216,
            width=608,
            height=232,
            z=3000,
            tab_order=3000,
            title="Mondrian CQR vs. Global MAPIE & Naive Baselines",
            subtitle="[Empirical Fact] Lower Global 5-City Winkler & tighter city width at 90% coverage",
            cat_table="fact_conformal_eta_strata",
            cat_col="method_label",
            cat_label="Conformal Method",
            measures=[
                ("Conformal Mean Width (min)", "Mean Width (min)", "#3730A3"),
                ("Conformal Winkler Score (min)", "Global Winkler (5-City)", "#0284C7"),
            ],
        ),
        _make_chart(
            "p2_chart_eta_ablation",
            visual_type="clusteredBarChart",
            x=648,
            y=216,
            width=608,
            height=232,
            z=3100,
            tab_order=3100,
            title="3-Tier Spatial & OSM Feature Ablation (MAE vs. Median AE)",
            subtitle="[Empirical Fact] Held-out Oct ETA accuracy lift across H3 congestion & 5-city OSM features",
            cat_table="fact_eta_ablation",
            cat_col="tier",
            cat_label="Feature Tier",
            measures=[
                ("ETA Ablation MAE (min)", "MAE (min)", "#2563EB"),
                ("ETA Ablation Median AE (min)", "Median AE (min)", "#0D9488"),
            ],
        ),
        _make_table(
            "p2_table_city_conformal_eb",
            x=24,
            y=464,
            width=608,
            height=232,
            z=4000,
            tab_order=4000,
            title="City Conformal Coverage & Empirical Bayes Shrinkage (Inline SVGs)",
            subtitle="[Empirical Fact] 90% CQR coverage bar + 90% EB Beta credible interval per city",
            columns=[
                ("col", "dim_city", "city_name", "City"),
                ("meas", "_Measures", "Mondrian CQR Coverage %", "CQR Cov %"),
                ("meas", "_Measures", "SVG_Conformal_ETA_Bar", "CQR Bar"),
                ("meas", "_Measures", "EB Mean Courier Breach %", "EB Breach %"),
                ("meas", "_Measures", "SVG_EB_Shrinkage_CI_Bar", "EB 90% CI"),
            ],
        ),
        _make_table(
            "p2_table_rvine_tail",
            x=648,
            y=464,
            width=608,
            height=232,
            z=4100,
            tab_order=4100,
            title="4D R-Vine Pair-Copula vs. Fair Gaussian & Independence Tail Risk",
            subtitle="[Empirical Fact] Held-out Sept-Oct 239K H3-hours joint congestion tail probabilities",
            columns=[
                ("col", "fact_rvine_tail_risk", "model_name", "Model"),
                ("col", "fact_rvine_tail_risk", "quantile_threshold", "Quantile"),
                ("meas", "_Measures", "R-Vine 3-Way Tail Prob %", "3-Way Tail %"),
                ("meas", "_Measures", "R-Vine 4-Way Co-Crash Prob %", "4-Way Tail %"),
                ("meas", "_Measures", "R-Vine Model OOT LogLik", "OOT LogLik"),
            ],
        ),
    ]

    page3 = [
        _header_textbox(
            "p3_header",
            title="Erlang-X HiGHS MILP Staffing Simulator",
            subtitle="301 hubs OOT Oct | Erlang-X MILP vs. PSA & Flat Erlang-C | Dollar costs are [Calibrated Simulation]",
            width=612,
        ),
        _make_slicer(
            "p3_slicer_city",
            x=652,
            y=24,
            width=188,
            height=64,
            z=1100,
            tab_order=1100,
            table="dim_city",
            col="city_name",
            header_label="City",
            mode="Dropdown",
        ),
        _make_slicer(
            "p3_slicer_wage",
            x=856,
            y=24,
            width=192,
            height=64,
            z=1200,
            tab_order=1200,
            table="Param_HourlyWageUSD",
            col="HourlyWageUSD",
            header_label="Hourly Wage $ [Sim]",
            mode="Dropdown",
            single_select=True,
        ),
        _make_slicer(
            "p3_slicer_penalty",
            x=1064,
            y=24,
            width=192,
            height=64,
            z=1300,
            tab_order=1300,
            table="Param_SlaPenaltyUSD",
            col="SlaPenaltyUSD",
            header_label="SLA Penalty $ [Sim]",
            mode="Dropdown",
            single_select=True,
        ),
        _make_card(
            "p3_kpi_sota_cost",
            x=24,
            y=104,
            width=296,
            height=96,
            z=2000,
            tab_order=2000,
            measure="Base Case SOTA Total Cost ($)",
            label="Base SOTA Cost ($8/$10) [Sim]",
            value_color_hex="#3730A3",
            border_hex="#C7D2FE",
        ),
        _make_card(
            "p3_kpi_whatif_cost",
            x=336,
            y=104,
            width=296,
            height=96,
            z=2100,
            tab_order=2100,
            measure="What-If SOTA Total Cost ($)",
            label="What-If Re-Priced Cost [Sim]",
            value_color_hex="#D97706",
            border_hex="#FDE68A",
        ),
        _make_card(
            "p3_kpi_savings_psa",
            x=648,
            y=104,
            width=296,
            height=96,
            z=2200,
            tab_order=2200,
            measure="Base Case Savings vs PSA Erlang-C ($)",
            label="Savings vs PSA Erlang-C [Sim]",
            value_color_hex="#059669",
            border_hex="#A7F3D0",
        ),
        _make_card(
            "p3_kpi_sota_sla",
            x=960,
            y=104,
            width=296,
            height=96,
            z=2300,
            tab_order=2300,
            measure="Base Case SOTA SLA %",
            label="SOTA OOT SLA Attainment [Sim]",
            value_color_hex="#0D9488",
            border_hex="#99F6E4",
        ),
        _make_chart(
            "p3_chart_staffing_city",
            visual_type="clusteredColumnChart",
            x=24,
            y=216,
            width=608,
            height=480,
            z=3000,
            tab_order=3000,
            title="OOT October Staffing Cost: Erlang-X MILP vs. PSA & Flat Erlang-C",
            subtitle="[Calibrated Simulation] Base case ($8/hr, $10/breach) total wage + SLA penalty cost by city",
            cat_table="dim_city",
            cat_col="city_name",
            cat_label="City Name",
            measures=[
                ("Base Case SOTA Total Cost ($)", "SOTA Erlang-X MILP ($)", "#3730A3"),
                ("Base Case PSA Erlang-C Cost ($)", "PSA Erlang-C ($)", "#64748B"),
                ("Base Case Flat Erlang-C Cost ($)", "Flat Erlang-C ($)", "#94A3B8"),
            ],
        ),
        _make_table(
            "p3_table_sensitivity_grid",
            x=648,
            y=216,
            width=608,
            height=480,
            z=3100,
            tab_order=3100,
            title="6-Point Re-Optimized HiGHS MILP Sensitivity Grid [Calibrated Simulation]",
            subtitle="Exact re-solved 5,418/5,418 optimal HiGHS schedules across $8/$12 wage x $5/$10/$20 penalty",
            columns=[
                ("col", "fact_staffing_sensitivity_grid", "hourly_wage_usd", "Wage ($/h)"),
                ("col", "fact_staffing_sensitivity_grid", "sla_breach_penalty_usd", "Penalty ($)"),
                ("meas", "_Measures", "Grid SOTA Cost ($)", "SOTA Cost ($)"),
                ("meas", "_Measures", "Grid Savings vs PSA ($)", "vs PSA ($)"),
                ("meas", "_Measures", "Grid Savings vs PSA %", "vs PSA %"),
                ("meas", "_Measures", "Grid SOTA SLA %", "SOTA SLA %"),
            ],
        ),
    ]

    page4 = [
        _header_textbox(
            "p4_header",
            title="Privacy Vault, Trajectory Audit & 10-Gate SLA Governance",
            subtitle="AES-256-GCM crypto-shredding (0 plaintext GPS) | 51.12M-ping kinematics | 10/10 automated SLA gates",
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
            header_label="Pillar 2 Module",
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
            measure="P2 SLA Gates Passed",
            label="Pillar 2 SLA Gates Passed [Empirical]",
            border_hex="#A7F3D0",
            conditional_color_measure="P2 SLA Status Color Hex",
        ),
        _make_card(
            "p4_kpi_rate",
            x=440,
            y=104,
            width=400,
            height=96,
            z=2100,
            tab_order=2100,
            measure="P2 SLA Pass Rate",
            label="Pillar 2 SLA Pass Rate [Empirical]",
            border_hex="#A7F3D0",
            conditional_color_measure="P2 SLA Status Color Hex",
        ),
        _make_card(
            "p4_kpi_traj_dwell",
            x=856,
            y=104,
            width=400,
            height=96,
            z=2200,
            tab_order=2200,
            measure="Trajectory Stationary Dwell %",
            label="51.12M-Ping Stationary Dwell [Empirical]",
            value_color_hex="#3730A3",
            border_hex="#C7D2FE",
        ),
        _make_table(
            "p4_table_triage",
            x=24,
            y=216,
            width=1232,
            height=340,
            z=3000,
            tab_order=3000,
            title="Gate-by-Gate Automated Governance Matrix (P2-M0 through P2-M5)",
            subtitle="[Empirical Fact] Verbatim audit outcomes from 10.65M LaDe runs, HiGHS MILP & Tabular Editor 2.29.0 BPA",
            columns=[
                ("col", "fact_incident_triage_gates", "module_name", "Module"),
                ("col", "fact_incident_triage_gates", "Gate Display", "Governance Gate"),
                ("col", "fact_incident_triage_gates", "status_label", "Status"),
                ("col", "fact_incident_triage_gates", "diagnosis", "Verified Audit Evidence"),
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
                        "value": "Epistemic Hygiene & Privacy Legend (Pillar 2 Anti-Shortcut Contract)",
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
                        "value": "Directly observed in 10.65M Cainiao-AI/LaDe orders & 51.12M trajectory pings — active dwell, pickup SLA, OSM road coverage, Mondrian CQR intervals, 4D R-Vine log-likelihood, Empirical Bayes shrinkage, and 10 SLA gates.",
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
                        "value": "Parameterized labor/penalty cost overlays ($8/$12 wage, $5/$10/$20 SLA breach penalty). The What-If dropdowns statically re-price frozen base-case shifts; the 6-point grid shows exact re-solved HiGHS MILP optima.",
                        "textStyle": {
                            "fontFamily": "Segoe UI",
                            "fontSize": "9pt",
                            "color": "#475569",
                        },
                    },
                ],
                [
                    {
                        "value": "Privacy & Crypto-Shredding: ",
                        "textStyle": {
                            "fontFamily": "Segoe UI Semibold",
                            "fontSize": "9pt",
                            "color": "#15803D",
                        },
                    },
                    {
                        "value": "Zero plaintext GPS coordinates exist in Bronze/Silver/Gold or Power BI. Raw coordinates live in AES-256-GCM encrypted envelopes; spatial joins use privacy-safe H3 Res-8 hexagons.",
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
        "p1_control_tower": page1,
        "p2_conformal_rvine": page2,
        "p3_erlangx_staffing": page3,
        "p4_privacy_governance": page4,
    }


def write_fulfillment_pbir_visuals(pages_dir: Path) -> dict[str, Any]:
    """Write all `visual.json` files cleanly under `pages/<page_id>/visuals/<visual_id>/`."""
    all_pages = build_all_fulfillment_page_visuals()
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
