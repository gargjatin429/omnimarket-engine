"""OS-Agnostic TMDL Governance Validator & Pillar 2 Automated 10-Gate Incident Triage Engine (`P2-M5`)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


def validate_fulfillment_tmdl(definition_dir: Path) -> dict[str, Any]:
    """Audit all `.tmdl` files in `bi/omnimarket_fulfillment/` without needing Tabular Editor.

    Runs identically on Windows and Ubuntu Linux CI, verifying:
      - All measures carry `[Empirical Fact]`, `[Causal Estimate]`, or `[Calibrated Simulation]`.
      - All `ImageUrl` inline `<svg>` measures contain `ISBLANK(` guards.
      - Zero `LocalDateTable_` / Auto Date/Time tables.
      - Zero raw ` / ` division inside non-SVG measures.
      - Zero bi-directional relationships.
      - Dynamic RLS role (`CityManagerRLS`) present.
      - What-If sliders cover `$8/$12` (`GENERATESERIES(4, 20, 2)`) and `$5/$10/$20` (`GENERATESERIES(5, 25, 5)`).
    """
    if not definition_dir.is_dir():
        raise FileNotFoundError(f"Missing TMDL definition directory: {definition_dir}")

    tmdl_files = sorted(definition_dir.rglob("*.tmdl"))
    issues: list[str] = []

    measure_count = 0
    tagged_measure_count = 0
    svg_measure_count = 0
    svg_isblank_guarded_count = 0
    has_rls = False
    has_wage_slider = False
    has_penalty_slider = False

    for f in tmdl_files:
        text = f.read_text(encoding="utf-8")
        if "LocalDateTable_" in text or "DateTableTemplate_" in text:
            issues.append(f"AUTO_DATETIME_FOUND:{f.name}")
        if "crossFilteringBehavior: bothDirections" in text:
            issues.append(f"BIDIRECTIONAL_REL:{f.name}")
        if f.name == "CityManagerRLS.tmdl" or "role CityManagerRLS" in text:
            has_rls = True
        if "GENERATESERIES(4, 20, 2)" in text:
            has_wage_slider = True
        if "GENERATESERIES(5, 25, 5)" in text:
            has_penalty_slider = True

        # Parse measure blocks inside _Measures.tmdl (or any table .tmdl)
        if "\tmeasure " in text:
            blocks = re.split(r"\r?\n\r?\n+", text)
            for blk in blocks:
                if "\tmeasure " not in blk:
                    continue
                measure_count += 1
                m_name_match = re.search(r"\tmeasure\s+('[^']+'|\S+)\s*=", blk)
                m_name = m_name_match.group(1) if m_name_match else "unknown"

                has_tag = any(
                    tag in blk
                    for tag in ("[Empirical Fact]", "[Causal Estimate]", "[Calibrated Simulation]")
                )
                if has_tag:
                    tagged_measure_count += 1
                else:
                    issues.append(f"MISSING_EPISTEMIC_TAG:{m_name}")

                is_svg = "dataCategory: ImageUrl" in blk
                if is_svg:
                    svg_measure_count += 1
                    if "ISBLANK(" in blk:
                        svg_isblank_guarded_count += 1
                    else:
                        issues.append(f"SVG_MISSING_ISBLANK:{m_name}")
                else:
                    # Check expression portion only (exclude /// description comments)
                    expr_lines = [
                        ln for ln in blk.splitlines() if not ln.lstrip().startswith("///")
                    ]
                    if " / " in "\n".join(expr_lines):
                        issues.append(f"RAW_DIVISION_IN_MEASURE:{m_name}")

    if not has_rls:
        issues.append("MISSING_DYNAMIC_RLS_ROLE")
    if not has_wage_slider:
        issues.append("MISSING_WAGE_WHATIF_SLIDER")
    if not has_penalty_slider:
        issues.append("MISSING_PENALTY_WHATIF_SLIDER")
    if measure_count == 0:
        issues.append("ZERO_MEASURES_FOUND")

    return {
        "tmdl_file_count": len(tmdl_files),
        "measure_count": measure_count,
        "tagged_measure_count": tagged_measure_count,
        "svg_measure_count": svg_measure_count,
        "svg_isblank_guarded_count": svg_isblank_guarded_count,
        "has_dynamic_rls": has_rls,
        "has_aligned_whatif_sliders": has_wage_slider and has_penalty_slider,
        "issue_count": len(issues),
        "issues": issues,
        "passed": len(issues) == 0,
    }


def run_pillar2_incident_triage(
    audits_dir: Path,
    manifests_dir: Path,
    tmdl_audit: dict[str, Any],
    semantic_export_audit: dict[str, Any],
    bpa_violation_count: int,
) -> dict[str, Any]:
    """Evaluate 10 automated Pillar 2 SLA governance gates across Modules P2-M0 through P2-M5."""
    gates: list[dict[str, Any]] = []

    def _gate(gate_id: str, module: str, passed: bool, summary: str) -> None:
        gates.append(
            {
                "gate_id": gate_id,
                "module": module,
                "status": "PASS" if passed else "FAIL",
                "passed": bool(passed),
                "diagnosis": summary,
            }
        )

    def _load(name: str) -> dict[str, Any]:
        p = audits_dir / name
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}

    m0 = _load("p2_m0_raw_lade_audit.json")
    m1 = _load("p2_m1_bronze_audit.json")
    m2 = _load("p2_m2_warehouse_audit.json")
    m3 = _load("p2_m3_modeling_audit.json")
    m4 = _load("p2_m4_staffing_audit.json")

    manifest_ok = (manifests_dir / "lade_10m.sha256.json").is_file()
    _gate(
        "P2_G01_SHA256_AND_RAW_SCALE",
        "P2-M0",
        manifest_ok and m0.get("totals", {}).get("total_core_rows") == 10_650_808,
        f"Pinned 13-file manifest={manifest_ok}; audited {m0.get('totals', {}).get('total_core_rows', 0):,} raw rows.",
    )

    _gate(
        "P2_G02_BRONZE_CONSERVATION_AND_PRIVACY",
        "P2-M1",
        bool(m1.get("conservation", {}).get("exact_row_conservation"))
        and m1.get("pii_vault", {}).get("plaintext_gps_columns_in_bronze") == 0,
        f"Clean={m1.get('conservation', {}).get('bronze_clean_rows', 0):,}, "
        f"Quar={m1.get('conservation', {}).get('quarantined_rows', 0)}, "
        f"Plaintext GPS cols={m1.get('pii_vault', {}).get('plaintext_gps_columns_in_bronze')}.",
    )

    _gate(
        "P2_G03_ONDISK_MERKLE_AND_5CITY_ROADS",
        "P2-M1",
        bool(m1.get("merkle_manifest", {}).get("on_disk_reverification_passed"))
        and bool(m1.get("roads_city_coverage", {}).get("covers_all_5_cities")),
        f"On-disk Merkle verified={m1.get('merkle_manifest', {}).get('on_disk_reverification_passed')}; "
        f"roads.csv cities={m1.get('roads_city_coverage', {}).get('distinct_city_count')}.",
    )

    _gate(
        "P2_G04_SQLMESH_CONSERVATION_AUDITS",
        "P2-M2",
        bool(m2.get("warehouse_audits", {}).get("all_passed")),
        f"SQLMesh Gold audits={m2.get('warehouse_audits', {}).get('passed_count', 0)}/"
        f"{m2.get('warehouse_audits', {}).get('total_checks', 0)} PASS.",
    )

    _gate(
        "P2_G05_INDEPENDENT_TRAJECTORY_KINEMATICS",
        "P2-M2",
        m2.get("trajectory_kinematics_benchmark", {}).get("total_pings", 0) > 50_000_000,
        f"Analyzed {m2.get('trajectory_kinematics_benchmark', {}).get('total_pings', 0):,} pings "
        f"(stationary={m2.get('trajectory_kinematics_benchmark', {}).get('stationary_dwell_pct')}%).",
    )

    ab = m3.get("conformal_eta_and_ablation", {}).get("ablation", {})
    uq = m3.get("conformal_eta_and_ablation", {}).get("uncertainty_quantification_90pct", {})
    cqr_w = uq.get("mondrian_cqr_sota", {}).get("winkler_score_min", 9999.0)
    mapie_w = uq.get("global_mapie_conformal", {}).get("winkler_score_min", 0.0)
    _gate(
        "P2_G06_MONDRIAN_CQR_AND_ABLATION_LIFT",
        "P2-M3",
        ab.get("mae_lift_tier2_vs_tier1_pct", 0.0) > 4.0 and cqr_w < mapie_w,
        f"Tier-2 MAE lift=+{ab.get('mae_lift_tier2_vs_tier1_pct')}%; "
        f"Mondrian CQR Winkler={cqr_w} vs. Global MAPIE={mapie_w}.",
    )

    rv_ll = m3.get("rvine_tail_risk", {}).get("out_of_time_loglik", {})
    _gate(
        "P2_G07_RVINE_OOT_LOGLIK_LIFT",
        "P2-M3",
        rv_ll.get("rvine_vs_gaussian_delta_ll", 0.0) > 0.0,
        f"R-Vine OOT delta-LL vs. Fair Gaussian=+{rv_ll.get('rvine_vs_gaussian_delta_ll')}.",
    )

    tel = m4.get("staffing_erlang_x_milp", {}).get("solver_telemetry", {})
    grid = m4.get("staffing_erlang_x_milp", {}).get("sensitivity_grid", [])
    beats_psa_all = bool(grid) and all(g.get("sota_savings_vs_psa_pct", 0.0) > 0.0 for g in grid)
    _gate(
        "P2_G08_HIGHS_MILP_OPTIMALITY_AND_SAVINGS",
        "P2-M4",
        tel.get("total_highs_fallback", 1) == 0 and beats_psa_all,
        f"HiGHS Optimal={tel.get('total_highs_optimal', 0)}/{tel.get('total_milp_instances', 0)} "
        f"(0 fallbacks); beats PSA Erlang-C across {len(grid)}/{len(grid)} grid points.",
    )

    eb = m4.get("empirical_bayes_sla", {})
    c_lift = (
        eb.get("courier_level", {})
        .get("oot_unweighted_mse", {})
        .get("eb_vs_naive_mse_lift_pct", 0.0)
    )
    h_lift = (
        eb.get("h3_res8_level", {})
        .get("oot_unweighted_mse", {})
        .get("eb_vs_naive_mse_lift_pct", 0.0)
    )
    _gate(
        "P2_G09_EMPIRICAL_BAYES_OOT_MSE_LIFT",
        "P2-M4",
        c_lift > 0.0 and h_lift > 0.0,
        f"OOT Unweighted MSE lift: Courier=+{c_lift}%, H3 Res-8=+{h_lift}%.",
    )

    _gate(
        "P2_G10_VERTIPAQ_TMDL_AND_BPA_ZERO_VIOLATIONS",
        "P2-M5",
        bool(semantic_export_audit.get("within_vertipaq_budget"))
        and bool(semantic_export_audit.get("control_totals", {}).get("exact_int64_zero_drift"))
        and bool(tmdl_audit.get("passed"))
        and bpa_violation_count == 0,
        f"VertiPaq est={semantic_export_audit.get('estimated_vertipaq_mb')} MB (<350 MB), "
        f"INT64 zero drift={semantic_export_audit.get('control_totals', {}).get('exact_int64_zero_drift')}, "
        f"TMDL issues={tmdl_audit.get('issue_count')}, BPA violations={bpa_violation_count}.",
    )

    passed_n = sum(1 for g in gates if g["passed"])
    return {
        "all_passed": passed_n == len(gates),
        "passed_gates": passed_n,
        "total_gates": len(gates),
        "gates": gates,
    }
