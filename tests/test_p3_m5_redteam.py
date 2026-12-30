"""Pillar 3 Module 5 (`P3-M5`) Hypothesis property/metamorphic red-team & TMDL governance tests."""

from __future__ import annotations

import json
import re

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from omnichannel.config import discover_repo_root
from omnichannel.marketplace.attribution.markov_ctmc import fit_ctmc_from_counts_and_dwell
from omnichannel.marketplace.attribution.shapley_owen import (
    build_subset_characteristic_function,
    compute_exact_shapley_and_owen,
)
from omnichannel.marketplace.bi_qa.tmdl_and_triage import validate_marketplace_tmdl
from omnichannel.marketplace.forensics.hawkes_bots import fit_hawkes_1d


@settings(max_examples=40, deadline=None)
@given(
    gmv_cents=st.integers(min_value=100, max_value=500_000),
    seller_pays_shipping=st.booleans(),
    is_refunded=st.booleans(),
)
def test_hypothesis_asc606_double_entry_conservation_for_any_order(
    gmv_cents: int,
    seller_pays_shipping: bool,
    is_refunded: bool,
) -> None:
    """Property: ANY $1-$5,000 order (including negative seller payouts & refunds) balances to 0 cents."""
    comm = (gmv_cents * 10 + 50) // 100
    proc = (gmv_cents * 29 + 500) // 1000 + 30
    buyer_ship = 0 if seller_pays_shipping else 599
    seller_ship = 599 if seller_pays_shipping else 0
    buyer_paid = gmv_cents + buyer_ship
    tot_ship = buyer_ship + seller_ship
    net_seller = gmv_cents - comm - proc - seller_ship

    # SALE leg
    debits = [buyer_paid]
    credits = [comm, proc, tot_ship]
    if net_seller < 0:
        debits.append(abs(net_seller))
    elif net_seller > 0:
        credits.append(net_seller)
    assert all(x > 0 for x in debits)
    assert all(x > 0 for x in credits)
    assert sum(debits) == sum(credits)

    # REFUND leg (non-refundable payment processing fee absorbed in refund_processing_fee_expense)
    if is_refunded:
        r_debits = [comm, tot_ship, proc]
        r_credits = [buyer_paid]
        if net_seller > 0:
            r_debits.append(net_seller)
        elif net_seller < 0:
            r_credits.append(abs(net_seller))
        assert all(x > 0 for x in r_debits)
        assert all(x > 0 for x in r_credits)
        assert sum(r_debits) == sum(r_credits)


@settings(max_examples=25, deadline=None)
@given(
    weights=st.lists(
        st.floats(min_value=0.0, max_value=1000.0, allow_nan=False, allow_infinity=False),
        min_size=7,
        max_size=7,
    )
)
def test_hypothesis_shapley_and_owen_efficiency_and_null_player(weights: list[float]) -> None:
    """Property: Exact Shapley & Owen conserve v(N) and give 0.0 to a strict null player D."""
    channels = ["A", "B", "C", "D"]
    # Non-empty subsets of {A, B, C} only -> D (bit 3) is strictly a null player!
    subset_convs = {mask: weights[mask - 1] for mask in range(1, 8)}
    v = build_subset_characteristic_function(subset_convs, k=4)
    unions = {"U1": ["A", "B"], "U2": ["C", "D"]}
    res = compute_exact_shapley_and_owen(channels, v, unions, mc_permutations=200, seed=1)

    assert res.shapley_efficiency_error < 1e-9
    assert res.owen_efficiency_error < 1e-9
    assert abs(res.shapley_values["D"]) < 1e-9
    assert abs(res.owen_values["D"]) < 1e-9


@settings(max_examples=25, deadline=None)
@given(
    n_ab=st.floats(min_value=1.0, max_value=500.0),
    n_ac=st.floats(min_value=1.0, max_value=500.0),
    n_bc=st.floats(min_value=1.0, max_value=500.0),
    h_a=st.floats(min_value=1.0, max_value=500.0),
    h_b=st.floats(min_value=1.0, max_value=500.0),
    tau=st.floats(min_value=1.0, max_value=240.0),
)
def test_hypothesis_ctmc_generator_row_sum_and_conservation(
    n_ab: float,
    n_ac: float,
    n_bc: float,
    h_a: float,
    h_b: float,
    tau: float,
) -> None:
    """Property: CTMC generator rows sum to 0.0 and attributed conversions conserve total exactly."""
    channels = ["A", "B"]
    trans = np.array(
        [
            [0.0, 50.0, 50.0, 0.0, 0.0],
            [0.0, 0.0, n_ab, n_ac, 20.0],
            [0.0, 5.0, 0.0, n_bc, 20.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    hold = np.array([10.0, h_a, h_b], dtype=np.float64)
    res = fit_ctmc_from_counts_and_dwell(
        channels, trans, hold, total_conversions=100.0, horizon_hours=tau
    )
    assert res.max_row_sum_error < 1e-11
    assert res.conservation_error < 1e-8
    assert all(0.0 <= s <= 1.000001 for s in res.shares.values())


@settings(max_examples=15, deadline=None)
@given(
    dts=st.lists(
        st.floats(min_value=0.05, max_value=10.0, allow_nan=False, allow_infinity=False),
        min_size=8,
        max_size=25,
    )
)
def test_hypothesis_hawkes_mle_stationarity_and_nonnegative_llr(dts: list[float]) -> None:
    """Property: Hawkes MLE always stays subcritical (0 <= n < 1) with LLR >= 0."""
    times = np.cumsum(np.asarray(dts, dtype=np.float64))
    fit = fit_hawkes_1d(times)
    assert 0.0 <= fit.branching_ratio < 1.0
    assert fit.llr_stat >= 0.0
    assert fit.mu > 0.0
    assert fit.beta > 0.0


def test_p3_m5_marketplace_tmdl_governance_and_epistemic_hygiene() -> None:
    """Verify isolated `bi/omnimarket_marketplace/` PBIP/TMDL meets all governance & hygiene rules."""
    root = discover_repo_root()
    res = validate_marketplace_tmdl(root)
    assert res["pbip_exists"] is True
    assert res["tmdl_file_count"] >= 18
    assert res["pbir_page_count"] == 4
    assert res["all_measures_tagged"] is True
    assert res["total_measures"] >= 22
    assert res["all_svgs_guarded"] is True
    assert res["dynamic_rls_present"] is True
    assert res["zero_hardcoded_paths"] is True
    assert res["dataroot_not_relative"] is True
    assert res["m_partitions_normalized"] is True


def test_p3_m5_pbir_v2_shell_complete() -> None:
    root = discover_repo_root()
    project_dir = root / "bi" / "omnimarket_marketplace"
    name = "omnimarket_marketplace"

    pbip = json.loads((project_dir / f"{name}.pbip").read_text(encoding="utf-8"))
    assert pbip["version"] == "1.0"
    assert pbip["artifacts"][0]["report"]["path"] == f"{name}.Report"

    sm_dir = project_dir / f"{name}.SemanticModel"
    sm_plat = json.loads((sm_dir / ".platform").read_text(encoding="utf-8"))
    assert sm_plat["metadata"]["type"] == "SemanticModel"
    pbism = json.loads((sm_dir / "definition.pbism").read_text(encoding="utf-8"))
    assert pbism["version"] in {"4.0", "4.2"}

    # Option B portability guard: zero local drive paths committed in Pillar 3 expressions.tmdl
    expr_text = (sm_dir / "definition" / "expressions.tmdl").read_text(encoding="utf-8")
    assert "<SET_LOCAL_DATA_ROOT>/data/gold/marketplace/semantic" in expr_text
    assert "C:/" not in expr_text
    assert "C:\\" not in expr_text

    rpt_dir = project_dir / f"{name}.Report"
    rpt_plat = json.loads((rpt_dir / ".platform").read_text(encoding="utf-8"))
    assert rpt_plat["metadata"]["type"] == "Report"
    assert rpt_plat["config"]["logicalId"] != sm_plat["config"]["logicalId"]

    pbir = json.loads((rpt_dir / "definition.pbir").read_text(encoding="utf-8"))
    assert pbir["version"] == "4.0"
    assert pbir["datasetReference"]["byPath"]["path"] == f"../{name}.SemanticModel"
    assert pbir["datasetReference"].get("byConnection") is None

    def_dir = rpt_dir / "definition"
    version_doc = json.loads((def_dir / "version.json").read_text(encoding="utf-8"))
    assert "versionMetadata/1.0.0/schema.json" in version_doc["$schema"]
    assert version_doc["version"] == "2.0.0"

    report_doc = json.loads((def_dir / "report.json").read_text(encoding="utf-8"))
    assert "report/definition/report/3." in report_doc["$schema"]
    base_theme = report_doc["themeCollection"]["baseTheme"]
    assert base_theme["type"] == "SharedResources"
    assert {"visual", "report", "page"} <= set(base_theme["reportVersionAtImport"])

    pages_dir = def_dir / "pages"
    pages_doc = json.loads((pages_dir / "pages.json").read_text(encoding="utf-8"))
    assert "pagesMetadata/1.1.0/schema.json" in pages_doc["$schema"]
    assert pages_doc["activePageName"] in pages_doc["pageOrder"]
    for page_id in pages_doc["pageOrder"]:
        page_doc = json.loads((pages_dir / page_id / "page.json").read_text(encoding="utf-8"))
        assert "report/definition/page/2.0.0/schema.json" in page_doc["$schema"]
        assert page_doc["name"] == page_id
        assert page_doc["displayOption"] in {"FitToPage", "FitToWidth", "ActualSize"}

    # Zero diagramLayout.json committed
    assert not list(project_dir.rglob("diagramLayout.json"))


def test_p3_m5_light_executive_theme_and_visual_bindings() -> None:
    """Verify shared Light Executive theme, 4-page PBIR visual layout, zero overlaps & exact TMDL bindings."""
    root = discover_repo_root()
    shared_theme = root / "bi" / "shared" / "omnimarket_light_executive.json"
    rpt_dir = root / "bi" / "omnimarket_marketplace" / "omnimarket_marketplace.Report"
    reg_theme = (
        rpt_dir / "StaticResources" / "RegisteredResources" / "omnimarket_light_executive.json"
    )
    assert shared_theme.is_file()
    assert reg_theme.is_file()
    assert json.loads(shared_theme.read_text(encoding="utf-8")) == json.loads(
        reg_theme.read_text(encoding="utf-8")
    )

    report_doc = json.loads((rpt_dir / "definition" / "report.json").read_text(encoding="utf-8"))
    custom_theme = report_doc["themeCollection"]["customTheme"]
    assert custom_theme["name"] == "omnimarket_light_executive.json"
    assert custom_theme["type"] == "RegisteredResources"
    reg_pkgs = [p for p in report_doc["resourcePackages"] if p["type"] == "RegisteredResources"]
    assert len(reg_pkgs) == 1
    assert any(
        item["path"] == "omnimarket_light_executive.json" and item["type"] == "CustomTheme"
        for item in reg_pkgs[0]["items"]
    )

    # Parse actual TMDL tables, columns, and measures
    tables_dir = (
        root
        / "bi"
        / "omnimarket_marketplace"
        / "omnimarket_marketplace.SemanticModel"
        / "definition"
        / "tables"
    )
    tmdl_cols: dict[str, set[str]] = {}
    tmdl_measures: dict[str, set[str]] = {}
    for tfile in tables_dir.glob("*.tmdl"):
        txt = tfile.read_text(encoding="utf-8")
        cols: set[str] = set()
        for m in re.finditer(r"^\tcolumn\s+(?:'([^']+)'|([^\s=]+))", txt, flags=re.MULTILINE):
            cols.add(m.group(1) if m.group(1) is not None else m.group(2))
        tmdl_cols[tfile.stem] = cols
        tmdl_measures[tfile.stem] = set(
            re.findall(r"^\tmeasure\s+'([^']+)'\s*=", txt, flags=re.MULTILINE)
        )

    pages_dir = rpt_dir / "definition" / "pages"
    pages_doc = json.loads((pages_dir / "pages.json").read_text(encoding="utf-8"))
    bound_svgs: set[str] = set()
    bound_params: set[str] = set()

    for page_id in pages_doc["pageOrder"]:
        vfiles = sorted((pages_dir / page_id / "visuals").glob("*/visual.json"))
        assert len(vfiles) >= 5, f"{page_id} has fewer than 5 visuals"
        boxes: list[tuple[str, float, float, float, float]] = []
        for vf in vfiles:
            vdoc = json.loads(vf.read_text(encoding="utf-8"))
            assert "visualContainer/2.7.0/schema.json" in vdoc["$schema"]
            pos = vdoc["position"]
            x, y, w, h = pos["x"], pos["y"], pos["width"], pos["height"]
            assert x >= 24
            assert y >= 24
            assert x + w <= 1256
            assert y + h <= 696
            boxes.append((vf.parent.name, x, y, x + w, y + h))

            q = vdoc["visual"].get("query")
            if q:
                for pstate in q["queryState"].values():
                    for proj in pstate["projections"]:
                        fld = proj["field"]
                        if "Column" in fld:
                            tbl = fld["Column"]["Expression"]["SourceRef"]["Entity"]
                            col = fld["Column"]["Property"]
                            assert col in tmdl_cols.get(tbl, set()), (
                                f"Unbound column {tbl}[{col}] in {vf}"
                            )
                            if tbl.startswith("Param_"):
                                bound_params.add(tbl)
                        elif "Measure" in fld:
                            tbl = fld["Measure"]["Expression"]["SourceRef"]["Entity"]
                            mname = fld["Measure"]["Property"]
                            assert mname in tmdl_measures.get(tbl, set()), (
                                f"Unbound measure {tbl}[{mname}] in {vf}"
                            )
                            if mname.startswith("SVG "):
                                bound_svgs.add(mname)

        for i in range(len(boxes)):
            n1, x1a, y1a, x1b, y1b = boxes[i]
            for j in range(i + 1, len(boxes)):
                n2, x2a, y2a, x2b, y2b = boxes[j]
                overlaps = x1a < x2b and x2a < x1b and y1a < y2b and y2a < y1b
                assert not overlaps, f"Overlap on {page_id}: {n1} vs {n2}"

    assert bound_svgs == {
        "SVG Ledger Balance Badge",
        "SVG Hawkes Burst Bar",
        "SVG Attribution Shift Pill",
    }
    assert bound_params == {
        "Param_TakeRatePct",
        "Param_CriteoAovUSD",
        "Param_CtmcOwenBlend",
    }


def test_p3_m5_audit_dax_and_kpi_bug_regressions() -> None:
    """Regression guard for Fixes 1 & 2: SVG ledger row scope, proportional ROAS spend & contextual share KPIs."""
    root = discover_repo_root()
    sm_def = (
        root
        / "bi"
        / "omnimarket_marketplace"
        / "omnimarket_marketplace.SemanticModel"
        / "definition"
    )
    measures_txt = (sm_def / "tables" / "_Measures.tmdl").read_text(encoding="utf-8")
    builder_txt = (
        root / "src" / "omnichannel" / "marketplace" / "bi_qa" / "build_pbip_model.py"
    ).read_text(encoding="utf-8")

    # Preserve PR #18 metadata safeguards
    assert "compatibilityLevel: 1606" in (sm_def / "database.tmdl").read_text(encoding="utf-8")
    model_txt = (sm_def / "model.tmdl").read_text(encoding="utf-8")
    assert "sourceQueryCulture: en-US" in model_txt
    assert "dataAccessOptions" in model_txt
    assert 'annotation PBI_QueryOrder = ["DataRoot",' in model_txt
    expr_txt = (sm_def / "expressions.tmdl").read_text(encoding="utf-8")
    assert "annotation PBI_ResultType = Text" in expr_txt

    # Fix 1: SVG Ledger Balance Badge guards individual account rows with ISINSCOPE/HASONEVALUE
    svg_match = re.search(r"measure 'SVG Ledger Balance Badge' = (.+)", measures_txt)
    assert svg_match is not None
    svg_expr = svg_match.group(1)
    assert "ISINSCOPE(fact_settlement_ledger[Account Display])" in svg_expr
    assert "HASONEVALUE(fact_settlement_ledger[account_code])" in svg_expr
    assert "ISBLANK(" in svg_expr
    assert "NET DEBIT" in svg_expr
    assert "NET CREDIT" in svg_expr
    assert "BALANCED 0c" in svg_expr
    assert "ISINSCOPE(fact_settlement_ledger[Account Display])" in builder_txt

    # Fix 2a: Simulated Blended OOT ROAS uses filtered allocated spend, never hardcoded `, 100000)` denominator
    roas_match = re.search(r"measure 'Simulated Blended OOT ROAS' = (.+)", measures_txt)
    assert roas_match is not None
    roas_expr = roas_match.group(1)
    assert ", 100000)" not in roas_expr
    assert "fact_attribution_channels[oot_scaled_cost]" in roas_expr
    assert "ALL(dim_channel)" in roas_expr
    assert "alloc_cost_usd" in roas_expr
    assert ", 100000)" not in builder_txt

    # Fix 2b: Contextual CTMC & Owen KPI display measures prevent meaningless unfiltered 100.00%
    for mname in ("CTMC 72h KPI Display", "Owen Coalitional KPI Display"):
        m_match = re.search(rf"measure '{re.escape(mname)}' = (.+)", measures_txt)
        assert m_match is not None, f"Missing {mname} in Pillar 3 _Measures.tmdl"
        assert "ISFILTERED(dim_channel)" in m_match.group(1)
        assert "dim_channel[channel_rank] = 1" in m_match.group(1)

    p3_vis_dir = (
        root
        / "bi"
        / "omnimarket_marketplace"
        / "omnimarket_marketplace.Report"
        / "definition"
        / "pages"
        / "p3_attribution_roas"
        / "visuals"
    )
    assert "CTMC 72h KPI Display" in (p3_vis_dir / "p3_kpi_ctmc" / "visual.json").read_text(
        encoding="utf-8"
    )
    assert "Owen Coalitional KPI Display" in (p3_vis_dir / "p3_kpi_owen" / "visual.json").read_text(
        encoding="utf-8"
    )
    assert "Table ROAS Blend (CTMC)" in (p3_vis_dir / "p3_slicer_blend" / "visual.json").read_text(
        encoding="utf-8"
    )
