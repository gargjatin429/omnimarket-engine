"""Layer 7 Automated Incident Triage Engine across Modules 0-6 audited SLA gates.

Reads verified JSON audit outputs (never mocked KPIs!) and evaluates 12 deterministic SLA checks
covering Bronze ACID conservation, Silver/Gold leakage & audits, MAPIE conformal coverage, Two-Tier
reconciliation coherence, DoubleML placebo refutation, HiGHS MILP budget integrity, VertiPaq RAM
budget (< 350 MB), and Tabular Editor 2 BPA violations. Emits severity classification (`HEALTHY`,
`SEV-2`, `SEV-1`) + exact root-cause remediation playbooks when any gate breaches.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any

from rich.console import Console
from rich.table import Table

from omnichannel.config import Settings
from omnichannel.qa.tmdl_validator import validate_tmdl_semantic_model


@dataclass(frozen=True, slots=True)
class TriageCheck:
    gate_id: str
    layer: str
    severity_if_failed: str  # "SEV-1" or "SEV-2"
    passed: bool
    observed_value: str
    threshold: str
    root_cause_playbook: str


def evaluate_sla_gates(
    metrics: dict[str, Any],
) -> dict[str, Any]:
    """Pure deterministic SLA triage evaluator (unit-testable with fault injection!)."""
    checks: list[TriageCheck] = [
        TriageCheck(
            gate_id="L2_BRONZE_MICRO_CONSERVATION",
            layer="Layer 2 (Bronze)",
            severity_if_failed="SEV-1",
            passed=bool(metrics["bronze_adbc_exact_match"]),
            observed_value=str(metrics["bronze_adbc_exact_match"]),
            threshold="exact_match == True (0 micro-unit drift)",
            root_cause_playbook=(
                "Halt downstream Gold refresh. Inspect Delta Lake transaction log `_delta_log`, "
                "re-verify SHA-256 Merkle partition hashes, and check for DOUBLE truncation in ADBC load."
            ),
        ),
        TriageCheck(
            gate_id="L34_SQLMESH_WAP_AUDITS",
            layer="Layers 3-4 (Silver/Gold)",
            severity_if_failed="SEV-1",
            passed=int(metrics["warehouse_failed_audits"]) == 0
            and int(metrics["warehouse_passed_audits"]) >= 30,
            observed_value=f"{metrics['warehouse_passed_audits']}/{metrics['warehouse_total_audits']} passed",
            threshold="failed_audits == 0 and passed >= 30",
            root_cause_playbook=(
                "Block SQLMesh dev->prod promotion. Inspect failing WAP audit SQL in warehouse/audits/ "
                "and check temporal spine gap conservation or join fan-out."
            ),
        ),
        TriageCheck(
            gate_id="L34_TEMPORAL_LEAKAGE_GUARD",
            layer="Layers 3-4 (Silver/Gold)",
            severity_if_failed="SEV-1",
            passed=bool(metrics["warehouse_leakage_passed"]),
            observed_value=f"passed={metrics['warehouse_leakage_passed']}",
            threshold="0 static SQLGlot AST LEAD/FOLLOWING violations (toy counterfactual verified in pytest)",
            root_cause_playbook=(
                "Reject model PR immediately. Inspect SQLGlot AST report for forward window frames "
                "(`LEAD`, `FOLLOWING`, `UNBOUNDED FOLLOWING`) or unlagged target joins."
            ),
        ),
        TriageCheck(
            gate_id="L5A_RECONCILIATION_COHERENCE",
            layer="Layer 5A (Forecasting)",
            severity_if_failed="SEV-1",
            passed=float(metrics["reconciliation_max_coherence_err"]) < 1e-6,
            observed_value=f"{metrics['reconciliation_max_coherence_err']:.3e}",
            threshold="< 1.0e-6 units/day across all 7 hierarchy levels",
            root_cause_playbook=(
                "Verify Tier 1 S-matrix summation and Tier 2 KKT water-filling projection "
                "in src/omnichannel/forecasting/reconciliation.py."
            ),
        ),
        TriageCheck(
            gate_id="L5A_MAPIE_CONFORMAL_COVERAGE",
            layer="Layer 5A (Forecasting)",
            severity_if_failed="SEV-2",
            passed=0.88 <= float(metrics["mapie_empirical_coverage"]) <= 0.92,
            observed_value=f"{metrics['mapie_empirical_coverage'] * 100:.2f}%",
            threshold="88.00% <= coverage <= 92.00% (nominal 90% PI)",
            root_cause_playbook=(
                "Recalibrate Mondrian velocity-bin x horizon residuals using more recent rolling "
                "calibration windows; inspect for regime shift or promotion calendar shock."
            ),
        ),
        TriageCheck(
            gate_id="L5B_SIMULATOR_ATE_RECOVERY",
            layer="Layer 1/5B (Causal)",
            severity_if_failed="SEV-1",
            passed=bool(metrics["simulator_ate_in_95ci"]),
            observed_value=str(metrics["simulator_ate_in_95ci"]),
            threshold="True SCM ATE* inside DoubleML 95% CI",
            root_cause_playbook=(
                "Audit DoubleML PLR nuisance learners (`ml_l`, `ml_m`) and fold splitting for "
                "over-regularization or omitted confounding features."
            ),
        ),
        TriageCheck(
            gate_id="L5B_DOUBLEML_PLACEBO_NULL",
            layer="Layer 5B (Causal)",
            severity_if_failed="SEV-1",
            passed=bool(metrics["doubleml_placebo_passed"])
            and float(metrics["doubleml_placebo_pvalue"]) > 0.05,
            observed_value=f"p={metrics['doubleml_placebo_pvalue']:.4f}",
            threshold="p > 0.05 and 0.0 inside 95% CI",
            root_cause_playbook=(
                "STOP causal inference sign-off. Non-zero placebo indicates leakage between "
                "treatment permutation and outcome features or mis-specified cross-fitting."
            ),
        ),
        TriageCheck(
            gate_id="L5C_MILP_BUDGET_INTEGRITY",
            layer="Layer 5C (OR & Risk)",
            severity_if_failed="SEV-1",
            passed=int(metrics["milp_budget_violations"]) == 0
            and float(metrics["milp_optimal_rate_pct"]) >= 95.0,
            observed_value=(
                f"violations={metrics['milp_budget_violations']}, "
                f"optimal={metrics['milp_optimal_rate_pct']:.2f}%"
            ),
            threshold="budget_violations == 0 and optimal_rate >= 95%",
            root_cause_playbook=(
                "Inspect HiGHS MILP `max_packs_budget` row constraint and tighten valid-inequality "
                "big-M bounds or increase `time_limit` on >250-store city cohorts."
            ),
        ),
        TriageCheck(
            gate_id="L5C_SOBOL_VARIANCE_REDUCTION",
            layer="Layer 5C (OR & Risk)",
            severity_if_failed="SEV-2",
            passed=float(metrics["sobol_var_reduction_8192"]) >= 10.0,
            observed_value=f"{metrics['sobol_var_reduction_8192']:.1f}x",
            threshold=">= 10.0x variance reduction vs. Naive PRNG at N=8,192",
            root_cause_playbook=(
                "Confirm `scipy.stats.qmc.Sobol(scramble=True)` uses exact power-of-2 draws "
                "`random_base2(m)` and check for discontinuous payoff cliffs breaking QMC smoothness."
            ),
        ),
        TriageCheck(
            gate_id="L6_VERTIPAQ_RAM_BUDGET",
            layer="Layer 6 (Power BI)",
            severity_if_failed="SEV-1",
            passed=float(metrics["vertipaq_est_ram_mb"]) < 350.0
            and int(metrics["bi_export_micro_drift"]) == 0,
            observed_value=(
                f"{metrics['vertipaq_est_ram_mb']:.2f} MB "
                f"(drift={metrics['bi_export_micro_drift']})"
            ),
            threshold="< 350.0 MB VertiPaq RAM and 0 micro-unit drift",
            root_cause_playbook=(
                "Run VertiPaq Analyzer in DAX Studio, drop high-cardinality float columns or unused "
                "denormalized dimensions, and confirm 116.4M hourly slots are excluded from PBIP."
            ),
        ),
        TriageCheck(
            gate_id="L6_TABULAR_EDITOR_BPA",
            layer="Layer 6 (Power BI)",
            severity_if_failed="SEV-1",
            passed=int(metrics["bpa_total_violations"]) == 0,
            observed_value=f"{metrics['bpa_total_violations']} violations",
            threshold="0 Tabular Editor 2 Best Practice Analyzer violations",
            root_cause_playbook=(
                "Run `uv run python -m omnichannel.bi.build_pbip_model` to execute C# auto-fix "
                "scripts (`01_apply_bpa_fixes.csx`, `03_audit_epistemic_tags.csx`) and inspect BPA log."
            ),
        ),
        TriageCheck(
            gate_id="L7_TMDL_EPISTEMIC_HYGIENE",
            layer="Layer 7 (Red-Team QA)",
            severity_if_failed="SEV-1",
            passed=bool(metrics["tmdl_validation_passed"]),
            observed_value=f"passed={metrics['tmdl_validation_passed']}",
            threshold="100% measures tagged, zero hardcoded KPIs, Dynamic RLS + SVG + CG verified",
            root_cause_playbook=(
                "Run `validate_tmdl_semantic_model` to pinpoint untagged measures, missing RLS "
                "`USERPRINCIPALNAME()` filter, or illegal bi-directional relationships."
            ),
        ),
    ]

    failed = [c for c in checks if not c.passed]
    sev1 = [c for c in failed if c.severity_if_failed == "SEV-1"]
    sev2 = [c for c in failed if c.severity_if_failed == "SEV-2"]

    if sev1:
        overall_status = "SEV-1_CRITICAL_BLOCK"
    elif sev2:
        overall_status = "SEV-2_WARNING"
    else:
        overall_status = "HEALTHY_ALL_GATES_GREEN"

    return {
        "overall_status": overall_status,
        "total_gates": len(checks),
        "passed_gates": len(checks) - len(failed),
        "failed_gates": len(failed),
        "sev1_incidents": len(sev1),
        "sev2_incidents": len(sev2),
        "active_incidents": [asdict(c) for c in failed],
        "all_checks": [asdict(c) for c in checks],
    }


def run_incident_triage(
    settings: Settings,
    *,
    console: Console | None = None,
) -> dict[str, Any]:
    """Load all audited JSON reports (Modules 1-6) + TMDL validator and execute SLA triage."""
    out = console or Console()
    aud = settings.audits_dir

    def _load(name: str) -> dict[str, Any]:
        p = aud / name
        if not p.is_file():
            raise FileNotFoundError(f"Required audited report missing: {p}")
        return json.loads(p.read_text(encoding="utf-8"))

    m1 = _load("mod01_bronze_lakehouse_report.json")
    m2 = _load("mod02_sqlmesh_warehouse_report.json")
    m3 = _load("mod03_demand_forecasting_report.json")
    m4 = _load("mod04_causal_ml_report.json")
    m5 = _load("mod05_or_allocation_qmc_report.json")
    m6_exp = _load("mod06_semantic_export_report.json")
    m6_bpa = _load("mod06_tabular_editor_bpa_report.json")
    tmdl_audit = validate_tmdl_semantic_model(settings.repo_root)

    metrics = {
        "bronze_adbc_exact_match": m1["adbc_duckdb_control"]["exact_match"],
        "warehouse_total_audits": m2["audits"]["total_audits"],
        "warehouse_passed_audits": m2["audits"]["passed_audits"],
        "warehouse_failed_audits": m2["audits"]["failed_audits"],
        "warehouse_leakage_passed": m2["temporal_leakage_static"]["passed"],
        "reconciliation_max_coherence_err": m3["two_tier_reconciliation"][
            "reconciled_max_coherence_error_all_7_levels"
        ],
        "mapie_empirical_coverage": m3["mapie_conformal_90"]["mapie_conformal_empirical_coverage"],
        "simulator_ate_in_95ci": m4["layer1_calibrated_simulator"]["true_ate_recovered_in_95_ci"],
        "doubleml_placebo_passed": m4["real_doubleml_elasticity"]["placebo_refutation"][
            "placebo_passed"
        ],
        "doubleml_placebo_pvalue": m4["real_doubleml_elasticity"]["placebo_refutation"]["estimate"][
            "p_value"
        ],
        "milp_budget_violations": m5["milp_allocation"]["budget_constraint_violations"],
        "milp_optimal_rate_pct": m5["milp_allocation"]["highs_optimal_rate_pct"],
        "sobol_var_reduction_8192": m5["sobol_qmc_margin_risk"]["convergence_proof"][
            "variance_reduction_at_8192"
        ],
        "vertipaq_est_ram_mb": m6_exp["total_est_vertipaq_ram_mb"],
        "bi_export_micro_drift": m6_exp["micro_unit_conservation_drift"],
        "bpa_total_violations": m6_bpa["bpa_total_violations"],
        "tmdl_validation_passed": tmdl_audit["passed"],
    }

    triage = evaluate_sla_gates(metrics)
    report = {
        "module": "mod-06-incident-triage",
        "generated_utc": datetime.now(UTC).isoformat(),
        "tmdl_validator_summary": tmdl_audit,
        **triage,
    }

    tbl = Table(title="Layer 7 Automated Incident Triage — End-to-End SLA Gate Audit (Modules 0-6)")
    tbl.add_column("Gate ID", style="bold")
    tbl.add_column("Layer")
    tbl.add_column("Observed")
    tbl.add_column("Threshold")
    tbl.add_column("Status")
    for chk in triage["all_checks"]:
        status_txt = (
            "[green]PASS[/green]" if chk["passed"] else f"[red]{chk['severity_if_failed']}[/red]"
        )
        tbl.add_row(
            chk["gate_id"],
            chk["layer"],
            chk["observed_value"],
            chk["threshold"],
            status_txt,
        )
    out.print(tbl)

    out_path = aud / "mod06_incident_triage_report.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out.print(
        f"[bold green]Incident Triage Status: {triage['overall_status']} "
        f"({triage['passed_gates']}/{triage['total_gates']} gates green) -> {out_path}[/bold green]"
    )
    return report


def main() -> int:
    settings = Settings.from_env()
    res = run_incident_triage(settings)
    return 0 if res["failed_gates"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
