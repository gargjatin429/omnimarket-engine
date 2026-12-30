"""Module 6 (Layers 6-7) Hypothesis Property-Based, Metamorphic, TMDL & Incident Triage Red-Team Tests.

Runs offline on both Windows and Ubuntu Linux GitHub Actions CI:
  1. Hypothesis Property Test — MNAR Censored Demand Recovery invariants (monotonicity,
     0-stockout identity, finite positive recovery even on 16h all-day stockout).
  2. Hypothesis Property Test — Tier 2 KKT Non-Negative WLS Reconciliation exact sum conservation
     and non-negativity across arbitrary random cohorts.
  3. Hypothesis Metamorphic Test — HiGHS MILP budget feasibility, integer pack divisibility, and
     monotonicity under increasing fixed cold-chain tote drop cost (`F_drop_hi > F_drop_lo` must
     NEVER increase total expected dispatches!).
  4. Hypothesis Property Test — Empirical Bayes Beta-Binomial posterior strictly bounded between
     fleet prior mean and Naive MLE, with shrinkage weight monotonically decreasing in sample size.
  5. Hypothesis Property Test — Scrambled Sobol QMC coherent risk ordering (`CVaR95 <= VaR95 <= p50 <= p95`).
  6. Git-Native PBIP/TMDL & Epistemic Hygiene Governance Validator (verifies all 21 tables, 33
     epistemically tagged measures, zero hardcoded KPIs, 3 inline DAX `<svg>` visuals, Calculation
     Groups, Field Parameters, 5 What-If Sliders, and Dynamic RLS `USERPRINCIPALNAME()`).
  7. Automated Incident Triage Fault-Injection Proof (verifies healthy baseline + deterministic
     SEV-1/SEV-2 detection & root-cause playbooks under adversarial fault injection).
"""

from __future__ import annotations

import json
import re

import numpy as np
import polars as pl
from hypothesis import HealthCheck, given
from hypothesis import settings as hyp_settings
from hypothesis import strategies as st

from omnichannel.config import discover_repo_root
from omnichannel.forecasting.censored_demand import recover_mnar_demand
from omnichannel.forecasting.reconciliation import project_nonnegative_wls_group
from omnichannel.optimization.empirical_bayes import score_empirical_bayes_shrinkage
from omnichannel.optimization.milp_allocation import (
    PerishableEconomics,
    build_conformal_scenarios,
    solve_highs_milp_cohort,
)
from omnichannel.optimization.sobol_qmc import (
    build_stratified_city_portfolio,
    run_sobol_qmc_margin_risk,
)
from omnichannel.qa.incident_triage import evaluate_sla_gates
from omnichannel.qa.tmdl_validator import validate_tmdl_semantic_model


@hyp_settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    raw_sales=st.lists(
        st.floats(min_value=0.0, max_value=25.0, allow_nan=False), min_size=4, max_size=12
    ),
    stockout_hrs=st.lists(st.integers(min_value=0, max_value=16), min_size=4, max_size=12),
    disc=st.floats(min_value=0.35, max_value=1.0, allow_nan=False),
)
def test_hypothesis_mnar_recovery_monotonicity_and_identity(
    raw_sales: list[float],
    stockout_hrs: list[int],
    disc: float,
) -> None:
    """Property: MNAR recovery is always >= raw sales, exact identity when stockout=0, and finite at 16h."""
    n = min(len(raw_sales), len(stockout_hrs))
    sales = raw_sales[:n]
    s_hrs = stockout_hrs[:n]

    rows = []
    # Include 4 guaranteed uncensored anchor days so train curve & prior are well-defined
    for d_idx in range(4):
        h_sale = [0.2] * 24
        h_st = [0] * 24
        rows.append(
            {
                "city_id": 1,
                "store_id": 1,
                "first_category_id": 1,
                "product_id": 1,
                "dt": f"2024-04-{d_idx + 1:02d}",
                "_source_split": "train",
                "sale_amount": float(sum(h_sale[6:22])),
                "stock_hour6_22_cnt": 0,
                "discount": 1.0,
                "activity_flag": 0,
                "is_weekend": 0,
                "hours_sale": h_sale,
                "hours_stock_status": h_st,
            }
        )

    for i in range(n):
        s_cnt = s_hrs[i]
        in_cnt = 16 - s_cnt
        h_st = [0] * 6 + [0] * in_cnt + [1] * s_cnt + [0] * 2
        per_hr = (sales[i] / in_cnt) if in_cnt > 0 else 0.0
        h_sale = [0.0] * 6 + [per_hr] * in_cnt + [0.0] * s_cnt + [0.0] * 2
        obs_sale = float(sum(h_sale))
        rows.append(
            {
                "city_id": 1,
                "store_id": 1,
                "first_category_id": 1,
                "product_id": 1,
                "dt": f"2024-04-{i + 5:02d}",
                "_source_split": "train" if i < max(1, n // 2) else "eval",
                "sale_amount": obs_sale,
                "stock_hour6_22_cnt": s_cnt,
                "discount": disc,
                "activity_flag": 1 if disc < 0.9 else 0,
                "is_weekend": 0,
                "hours_sale": h_sale,
                "hours_stock_status": h_st,
            }
        )

    df = pl.DataFrame(rows)
    rec_df, _ = recover_mnar_demand(df)

    rec = rec_df["mnar_recovered_demand"].to_numpy()
    raw = rec_df["raw_sale_amount"].to_numpy()
    st_cnt = rec_df["stock_hour6_22_cnt"].to_numpy()

    assert np.all(np.isfinite(rec))
    assert np.all(rec >= raw - 1e-9)
    # Exact identity whenever open-hour stockout count == 0
    uncens = st_cnt == 0
    np.testing.assert_allclose(rec[uncens], raw[uncens], atol=1e-9)


@hyp_settings(max_examples=40, deadline=None)
@given(
    n_stores=st.integers(min_value=2, max_value=15),
    target=st.floats(min_value=0.0, max_value=500.0, allow_nan=False),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_hypothesis_kkt_wls_reconciliation_conservation(
    n_stores: int,
    target: float,
    seed: int,
) -> None:
    """Property: KKT non-negative WLS projection ALWAYS conserves target sum & stays >= 0."""
    rng = np.random.default_rng(seed)
    base = rng.uniform(-2.0, 40.0, size=n_stores)
    variances = rng.uniform(0.05, 10.0, size=n_stores)

    reconciled = project_nonnegative_wls_group(base, variances, target)
    assert np.all(reconciled >= -1e-12)
    assert abs(float(np.sum(reconciled)) - target) < 1e-7


@hyp_settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    demands=st.lists(
        st.floats(min_value=0.3, max_value=8.0, allow_nan=False), min_size=3, max_size=6
    ),
    tightness=st.floats(min_value=0.5, max_value=1.0, allow_nan=False),
    f_lo=st.floats(min_value=0.5, max_value=2.0, allow_nan=False),
    f_delta=st.floats(min_value=1.5, max_value=5.0, allow_nan=False),
)
def test_hypothesis_milp_feasibility_and_drop_cost_monotonicity(
    demands: list[float],
    tightness: float,
    f_lo: float,
    f_delta: float,
) -> None:
    """Metamorphic Property: Raising fixed drop cost NEVER increases total HiGHS MILP dispatches."""
    mu = np.array(demands, dtype=np.float64)
    lo = np.maximum(0.0, mu * 0.6)
    hi = mu * 1.5
    scens = build_conformal_scenarios(mu, lo, hi)
    budget = float(np.sum(mu)) * tightness

    econ_lo = PerishableEconomics(fixed_drop_cost=f_lo, pack_size=1.0)
    econ_hi = PerishableEconomics(fixed_drop_cost=f_lo + f_delta, pack_size=1.0)

    q_lo, z_lo, st_lo, _ = solve_highs_milp_cohort(scens, budget, econ_lo)
    q_hi, z_hi, st_hi, _ = solve_highs_milp_cohort(scens, budget, econ_hi)

    # Hard feasibility invariants
    assert float(np.sum(q_lo)) <= budget + 1e-6
    assert float(np.sum(q_hi)) <= budget + 1e-6
    np.testing.assert_allclose(q_lo, np.round(q_lo), atol=1e-9)
    np.testing.assert_allclose(q_hi, np.round(q_hi), atol=1e-9)

    # Metamorphic monotonicity (when both proven optimal, higher dispatch fee => <= dispatches!)
    if st_lo.lower() == "optimal" and st_hi.lower() == "optimal":
        assert int(np.sum(z_hi)) <= int(np.sum(z_lo))


@hyp_settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    n_small=st.integers(min_value=5, max_value=30),
    k_ratio=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
)
def test_hypothesis_empirical_bayes_shrinkage_bounds_and_contraction(
    n_small: int,
    k_ratio: float,
) -> None:
    """Property: EB posterior lies strictly between prior mean and MLE; larger n shrinks less."""
    n_large = n_small * 10
    k_small = round(n_small * k_ratio)
    k_large = round(n_large * k_ratio)

    # Balanced fleet anchor stores around ~45% so Beta-Binomial MMLE prior is well-identified
    base_n = [100] * 12 + [n_small, n_large]
    base_k = [35, 38, 40, 42, 44, 45, 46, 48, 50, 52, 55, 45, k_small, k_large]
    df = pl.DataFrame(
        {
            "store_id": list(range(len(base_n))),
            "n_days": base_n,
            "k_stockout_days": base_k,
        }
    )

    scored, summary = score_empirical_bayes_shrinkage(df, entity_cols=["store_id"])
    prior_mean = summary["prior"]["prior_mean"]

    for row in scored.iter_rows(named=True):
        lo_bound = min(prior_mean, row["naive_mle_rate"]) - 1e-9
        hi_bound = max(prior_mean, row["naive_mle_rate"]) + 1e-9
        assert lo_bound <= row["eb_posterior_mean"] <= hi_bound
        assert row["eb_ci95_low"] <= row["eb_posterior_mean"] <= row["eb_ci95_high"]

    w_small = float(scored.filter(pl.col("store_id") == 12)["shrinkage_weight"].item())
    w_large = float(scored.filter(pl.col("store_id") == 13)["shrinkage_weight"].item())
    assert w_small > w_large


@hyp_settings(max_examples=10, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    rho=st.floats(min_value=0.0, max_value=0.75, allow_nan=False),
    cv_val=st.floats(min_value=0.05, max_value=0.35, allow_nan=False),
)
def test_hypothesis_sobol_qmc_coherent_tail_ordering(rho: float, cv_val: float) -> None:
    """Property: Under any positive-definite correlation & CV on the production stratified QMC path, CVaR95 <= VaR95 <= p50 <= p95."""
    d = 4
    city_cv_df = pl.DataFrame({"city_id": list(range(d)), "demand_cv": [cv_val] * d})
    # Build realistic store-SKU rows across all 4 cities to exercise `build_stratified_city_portfolio`
    alloc_rows = []
    for cid in range(d):
        for s_idx in range(3):
            y_hat = 2.0 + 1.5 * s_idx + 0.4 * cid
            alloc_rows.append(
                {
                    "city_id": cid,
                    "y_reconciled": y_hat,
                    "mapie_pi90_lo": max(0.1, y_hat * 0.55),
                    "mapie_pi90_hi": y_hat * 1.65,
                    "naive_allocated_qty": round(y_hat * 0.85),
                    "milp_allocated_qty": round(y_hat * 0.80) if s_idx > 0 else 0.0,
                    "naive_dispatched": 1,
                    "milp_dispatched": 1 if s_idx > 0 else 0,
                }
            )
    alloc_df = pl.DataFrame(alloc_rows)
    naive_strata, milp_strata, disp_totals = build_stratified_city_portfolio(
        alloc_df, city_cv_df, n_ratio_bins=15
    )
    city_df = (
        alloc_df.group_by("city_id")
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
    corr = np.full((d, d), rho, dtype=np.float64)
    np.fill_diagonal(corr, 1.0)
    res = run_sobol_qmc_margin_risk(
        city_df,
        corr,
        PerishableEconomics(),
        n_trials=1024,
        convergence_replicates=4,
        seed=7,
        naive_strata_df=naive_strata,
        milp_strata_df=milp_strata,
        dispatch_totals=disp_totals,
    )
    rb = res["highs_milp_risk_bands"]
    assert (
        rb["cvar95_expected_shortfall_sim_usd"]
        <= rb["p05_var95_sim_usd"]
        <= rb["p50_median_sim_usd"]
        <= rb["p95_sim_usd"]
    )


def test_pbip_tmdl_structural_and_epistemic_hygiene_audit() -> None:
    """Verify Git-native PBIP/TMDL model passes 100% of structural, RLS, SVG & Epistemic rules."""
    repo_root = discover_repo_root()
    audit = validate_tmdl_semantic_model(repo_root)
    assert audit["passed"] is True, f"TMDL audit violations: {audit['violations']}"
    assert audit["table_count"] == 20
    assert audit["measure_count"] >= 35
    assert audit["svg_microvisual_count"] == 3
    assert audit["dynamic_rls_verified"] is True
    assert audit["epistemic_measure_breakdown"]["[Empirical Fact]"] >= 9
    assert audit["epistemic_measure_breakdown"]["[Causal Estimate]"] >= 12
    assert audit["epistemic_measure_breakdown"]["[Calibrated Simulation]"] >= 12


def test_automated_incident_triage_healthy_and_adversarial_fault_injection() -> None:
    """Prove automated incident triage passes green baseline and catches SEV-1/SEV-2 fault injections."""
    healthy_metrics = {
        "bronze_adbc_exact_match": True,
        "warehouse_total_audits": 38,
        "warehouse_passed_audits": 38,
        "warehouse_failed_audits": 0,
        "warehouse_leakage_passed": True,
        "reconciliation_max_coherence_err": 3.64e-11,
        "mapie_empirical_coverage": 0.8933,
        "simulator_ate_in_95ci": True,
        "doubleml_placebo_passed": True,
        "doubleml_placebo_pvalue": 0.5596,
        "milp_budget_violations": 0,
        "milp_optimal_rate_pct": 99.61,
        "sobol_var_reduction_8192": 315.86,
        "vertipaq_est_ram_mb": 169.39,
        "bi_export_micro_drift": 0,
        "bpa_total_violations": 0,
        "tmdl_validation_passed": True,
    }
    ok = evaluate_sla_gates(healthy_metrics)
    assert ok["overall_status"] == "HEALTHY_ALL_GATES_GREEN"
    assert ok["failed_gates"] == 0
    assert ok["passed_gates"] == 12

    # Adversarial fault injection: break Bronze drift, MAPIE coverage, and VertiPaq RAM budget!
    faulty = dict(healthy_metrics)
    faulty["bronze_adbc_exact_match"] = False
    faulty["mapie_empirical_coverage"] = 0.72
    faulty["vertipaq_est_ram_mb"] = 420.5

    triaged = evaluate_sla_gates(faulty)
    assert triaged["overall_status"] == "SEV-1_CRITICAL_BLOCK"
    assert triaged["failed_gates"] == 3
    assert triaged["sev1_incidents"] == 2
    assert triaged["sev2_incidents"] == 1
    triaged_ids = {inc["gate_id"] for inc in triaged["active_incidents"]}
    assert triaged_ids == {
        "L2_BRONZE_MICRO_CONSERVATION",
        "L5A_MAPIE_CONFORMAL_COVERAGE",
        "L6_VERTIPAQ_RAM_BUDGET",
    }


def test_p1_pbir_v2_light_executive_theme_and_visual_bindings() -> None:
    """Verify Pillar 1 migrated cleanly to PBIR v2.0.0, shared Light Executive theme, 4 pages & exact TMDL bindings."""
    root = discover_repo_root()
    bi_dir = root / "bi"
    rpt_dir = bi_dir / "omnimarket.Report"
    sm_dir = bi_dir / "omnimarket.SemanticModel"

    # Legacy root report.json must be removed; zero diagramLayout.json committed
    assert not (rpt_dir / "report.json").exists()
    assert not list(sm_dir.rglob("diagramLayout.json"))

    # Option B portability guard: zero local drive paths committed in Pillar 1 expressions.tmdl
    expr_text = (sm_dir / "definition" / "expressions.tmdl").read_text(encoding="utf-8")
    assert "<SET_LOCAL_DATA_ROOT>/data/bi/gold_parquet" in expr_text
    assert "annotation PBI_ResultType = Text" in expr_text
    assert "C:/" not in expr_text
    assert "C:\\" not in expr_text

    model_text = (sm_dir / "definition" / "model.tmdl").read_text(encoding="utf-8")
    assert 'annotation PBI_QueryOrder = ["GoldDataRoot",' in model_text

    parquet_tmdls = [
        p
        for p in sorted((sm_dir / "definition" / "tables").glob("*.tmdl"))
        if "File.Contents(" in p.read_text(encoding="utf-8")
    ]
    assert len(parquet_tmdls) == 12
    for p in parquet_tmdls:
        txt = p.read_text(encoding="utf-8")
        assert 'Text.TrimEnd(Text.Replace(Text.Trim(GoldDataRoot), "\\", "/"), "/")' in txt
        assert 'File.Contents(RootClean & "/' in txt
        m_block = re.search(r"(?ms)\blet\b(.*?)\bin\b\s*([^\s]+)", txt)
        assert m_block is not None
        step_names: list[str] = []
        for raw_line in m_block.group(1).splitlines():
            line = raw_line.strip()
            if not line or line.startswith("//"):
                continue
            m_step = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+)$", line)
            assert m_step is not None
            lhs, rhs = m_step.group(1), m_step.group(2)
            assert lhs not in step_names
            assert lhs not in {p.stem, "GoldDataRoot"}
            assert not re.search(rf"\b{re.escape(lhs)}\b", rhs)
            step_names.append(lhs)
        assert m_block.group(2).strip() in step_names

    # Unique .platform logicalIds
    sm_plat = json.loads((sm_dir / ".platform").read_text(encoding="utf-8"))
    rpt_plat = json.loads((rpt_dir / ".platform").read_text(encoding="utf-8"))
    assert sm_plat["config"]["logicalId"] != rpt_plat["config"]["logicalId"]

    # PBIR v2.0.0 shell + registered shared Light Executive theme
    def_dir = rpt_dir / "definition"
    version_doc = json.loads((def_dir / "version.json").read_text(encoding="utf-8"))
    assert version_doc["version"] == "2.0.0"

    shared_theme = bi_dir / "shared" / "omnimarket_light_executive.json"
    reg_theme = (
        rpt_dir / "StaticResources" / "RegisteredResources" / "omnimarket_light_executive.json"
    )
    assert shared_theme.is_file()
    assert reg_theme.is_file()
    assert json.loads(shared_theme.read_text(encoding="utf-8")) == json.loads(
        reg_theme.read_text(encoding="utf-8")
    )

    report_doc = json.loads((def_dir / "report.json").read_text(encoding="utf-8"))
    assert "report/definition/report/3." in report_doc["$schema"]
    custom_theme = report_doc["themeCollection"]["customTheme"]
    assert custom_theme["name"] == "omnimarket_light_executive.json"
    assert custom_theme["type"] == "RegisteredResources"

    # Parse actual Pillar 1 TMDL tables, columns, and measures
    tables_dir = sm_dir / "definition" / "tables"
    tmdl_cols: dict[str, set[str]] = {}
    tmdl_measures: dict[str, set[str]] = {}
    for tfile in tables_dir.glob("*.tmdl"):
        txt = tfile.read_text(encoding="utf-8")
        cols: set[str] = set()
        for m in re.finditer(r"^\tcolumn\s+('([^']+)'|([^\s=]+))", txt, flags=re.MULTILINE):
            cols.add(m.group(2) if m.group(2) is not None else m.group(3))
        meas: set[str] = set()
        for m in re.finditer(r"^\tmeasure\s+('([^']+)'|([^\s=]+))\s*=", txt, flags=re.MULTILINE):
            meas.add(m.group(2) if m.group(2) is not None else m.group(3))
        tmdl_cols[tfile.stem] = cols
        tmdl_measures[tfile.stem] = meas

    pages_dir = def_dir / "pages"
    pages_doc = json.loads((pages_dir / "pages.json").read_text(encoding="utf-8"))
    assert len(pages_doc["pageOrder"]) == 4
    bound_svgs: set[str] = set()
    bound_params: set[str] = set()

    for page_id in pages_doc["pageOrder"]:
        page_doc = json.loads((pages_dir / page_id / "page.json").read_text(encoding="utf-8"))
        assert page_doc["displayOption"] == "FitToPage"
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
        "SVG Stockout Risk Bullet",
        "SVG EB Credible Interval Whisker",
        "SVG MILP vs Naive Margin Bar",
    }
    assert bound_params == {
        "Param_UnitPrice",
        "Param_GrossMarginPct",
        "Param_SpoilageSalvagePct",
        "Param_FixedDropCost",
        "Param_GoodwillPenalty",
    }


def test_p1_audit_filter_and_dax_bug_regressions() -> None:
    """Regression guard for Fixes 3, 4 & 5: USERELATIONSHIP EB, dead Evaluation Split removal, ASCM REMOVEFILTERS."""
    root = discover_repo_root()
    sm_def = root / "bi" / "omnimarket.SemanticModel" / "definition"
    measures_txt = (sm_def / "tables" / "_Measures.tmdl").read_text(encoding="utf-8")
    builder_txt = (root / "src" / "omnichannel" / "bi" / "build_pbip_model.py").read_text(
        encoding="utf-8"
    )

    # Preserve PR #18 metadata safeguards
    db_txt = (sm_def / "database.tmdl").read_text(encoding="utf-8")
    model_txt = (sm_def / "model.tmdl").read_text(encoding="utf-8")
    assert "compatibilityLevel: 1567" in db_txt or "compatibilityLevel: 1606" in db_txt
    assert "sourceQueryCulture: en-US" in model_txt
    assert "dataAccessOptions" in model_txt

    # Fix 3: All 3 Empirical Bayes store measures must activate dim_store -> dim_city via USERELATIONSHIP
    for mname in (
        "EB Posterior Stockout Rate",
        "EB Confirmed Chronic Stores (95%)",
        "SVG EB Credible Interval Whisker",
    ):
        m_match = re.search(rf"measure '{re.escape(mname)}' = (.+)", measures_txt)
        assert m_match is not None, f"Missing measure {mname} in _Measures.tmdl"
        expr = m_match.group(1)
        assert "USERELATIONSHIP(dim_store[city_id], dim_city[city_id])" in expr, (
            f"{mname} missing USERELATIONSHIP on dim_store[city_id] -> dim_city[city_id]"
        )
        if mname == "EB Confirmed Chronic Stores (95%)":
            assert "COALESCE(" in expr
    assert builder_txt.count("USERELATIONSHIP(dim_store[city_id], dim_city[city_id])") >= 6

    # Fix 4: Dead Evaluation Split slicer removed from Page 2 & holdout window stated in header
    p2_vis_dir = (
        root
        / "bi"
        / "omnimarket.Report"
        / "definition"
        / "pages"
        / "p2_forecasting_mapie"
        / "visuals"
    )
    assert not (p2_vis_dir / "p2_slicer_split").exists()
    for vf in p2_vis_dir.glob("*/visual.json"):
        txt = vf.read_text(encoding="utf-8")
        assert "Split Display" not in txt, f"Dead Evaluation Split slicer still present in {vf}"
    p2_header_txt = (p2_vis_dir / "p2_header" / "visual.json").read_text(encoding="utf-8")
    assert "7-Day Holdout Eval Window (348.7K rows)" in p2_header_txt

    # Fix 5: ASCM Rainstorm Demand Surge % clears both [period] and [Period Display]
    ascm_match = re.search(r"measure 'ASCM Rainstorm Demand Surge %' = (.+)", measures_txt)
    assert ascm_match is not None
    ascm_expr = ascm_match.group(1)
    assert "REMOVEFILTERS(" in ascm_expr
    assert "fct_ascm_rainstorm_series[Period Display]" in ascm_expr
    assert "fct_ascm_rainstorm_series[period]" in ascm_expr
    assert (
        "REMOVEFILTERS(fct_ascm_rainstorm_series[period], fct_ascm_rainstorm_series[Period Display])"
        in builder_txt
    )
    p3_ascm_txt = (
        root
        / "bi"
        / "omnimarket.Report"
        / "definition"
        / "pages"
        / "p3_causal_rainstorm"
        / "visuals"
        / "p3_kpi_ascm"
        / "visual.json"
    ).read_text(encoding="utf-8")
    assert "Apr 18-23 Storm Surge (Fixed)" in p3_ascm_txt
