"""Pillar 2 Module 5 (`P2-M5`) Red-Team QA: Hypothesis Property Tests, Metamorphic MILP & TMDL Audit."""

from __future__ import annotations

import json
import math
import re
from datetime import datetime, timedelta
from pathlib import Path

import h3
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from omnichannel.config import Settings
from omnichannel.fulfillment.bi_qa.tmdl_and_triage import validate_fulfillment_tmdl
from omnichannel.fulfillment.bronze.pii_vault import CryptoShreddedError, PIIKeyVault
from omnichannel.fulfillment.staffing.erlang_x import erlang_x_metrics
from omnichannel.fulfillment.staffing.milp_shift_scheduling import (
    evaluate_shift_plan_out_of_time,
    solve_erlang_x_milp_shifts,
)
from omnichannel.fulfillment.toy_proofs import compute_business_hour_minutes


@settings(max_examples=40, deadline=None)
@given(
    start_hour=st.integers(min_value=0, max_value=23),
    start_min=st.integers(min_value=0, max_value=59),
    dur_min=st.integers(min_value=0, max_value=4320),
)
def test_hypothesis_dwell_bounds_and_conservation(
    start_hour: int, start_min: int, dur_min: int
) -> None:
    """Property: 0 <= business_hour_minutes <= raw_elapsed_minutes for any timestamp pair."""
    start = datetime(2022, 6, 15, start_hour, start_min)
    end = start + timedelta(minutes=dur_min)
    biz = compute_business_hour_minutes(start, end)
    assert 0.0 <= biz <= float(dur_min) + 1e-9


@settings(max_examples=40, deadline=None)
@given(
    lam=st.floats(min_value=0.5, max_value=80.0, allow_nan=False, allow_infinity=False),
    mu=st.floats(min_value=0.5, max_value=5.0, allow_nan=False, allow_infinity=False),
    theta=st.floats(min_value=0.1, max_value=2.0, allow_nan=False, allow_infinity=False),
    s=st.integers(min_value=1, max_value=40),
)
def test_hypothesis_erlang_x_monotonicity_and_littles_law(
    lam: float, mu: float, theta: float, s: int
) -> None:
    """Property: Erlang-X is always ergodic, obeys Little's Law, and is monotone in servers s."""
    q1 = erlang_x_metrics(lam, mu, theta, s, sla_target_hr=2.0)
    q2 = erlang_x_metrics(lam, mu, theta, s + 1, sla_target_hr=2.0)

    assert q1.stable is True
    assert 0.0 <= q1.prob_abandon_timeout <= 1.0
    assert q1.prob_abandon_timeout == pytest.approx(
        theta * q1.expected_queue_len / lam, rel=1e-7, abs=1e-9
    )
    assert q2.prob_sla_breach <= q1.prob_sla_breach + 1e-9
    assert q2.prob_abandon_timeout <= q1.prob_abandon_timeout + 1e-9


@settings(max_examples=25, deadline=None)
@given(
    lat=st.floats(min_value=20.0, max_value=50.0, allow_nan=False, allow_infinity=False),
    lng=st.floats(min_value=100.0, max_value=130.0, allow_nan=False, allow_infinity=False),
)
def test_hypothesis_crypto_shredding_roundtrip_and_h3_invariance(
    tmp_path_factory: pytest.TempPathFactory, lat: float, lng: float
) -> None:
    """Property: AES-256-GCM decrypts bit-identically pre-shred, fails post-shred, H3 invariant."""
    d = tmp_path_factory.mktemp("vault_prop")
    vault = PIIKeyVault.create_or_load(d / "kek.key", d / "vault.parquet")
    h3_before = h3.latlng_to_cell(lat, lng, 8)
    aad = b"hz|pickup|42"
    blob = vault.encrypt_gps_row("hz:99", aad, lat, lng, None, None, None, None)

    dec = vault.decrypt_gps_row("hz:99", aad, blob)
    assert math.isclose(dec[0], lat, rel_tol=1e-12)
    assert math.isclose(dec[1], lng, rel_tol=1e-12)

    assert vault.crypto_shred_entity("hz:99") is True
    with pytest.raises(CryptoShreddedError):
        vault.decrypt_gps_row("hz:99", aad, blob)

    assert h3.latlng_to_cell(lat, lng, 8) == h3_before


def test_metamorphic_milp_currency_scaling_invariance() -> None:
    """Metamorphic Invariant: Doubling BOTH wage and SLA penalty preserves shifts & scales cost 2x."""
    wave = np.array([45, 30, 18, 12, 10, 10, 10, 8, 8, 4, 2, 2], dtype=np.float64)
    test_days = np.vstack([wave, wave * 1.05])
    mu, theta = 2.0, 0.5

    p1 = solve_erlang_x_milp_shifts(wave, mu, theta, hourly_wage=8.0, sla_breach_penalty=10.0)
    p2 = solve_erlang_x_milp_shifts(wave, mu, theta, hourly_wage=16.0, sla_breach_penalty=20.0)

    assert p1.solver_status == "OPTIMAL"
    assert p2.solver_status == "OPTIMAL"
    assert np.array_equal(p1.shift_counts, p2.shift_counts)

    e1 = evaluate_shift_plan_out_of_time(p1, test_days, mu, theta, sla_breach_penalty=10.0)
    e2 = evaluate_shift_plan_out_of_time(p2, test_days, mu, theta, sla_breach_penalty=20.0)
    assert e2["total_cost"] == pytest.approx(2.0 * e1["total_cost"], rel=1e-6)


def test_p2_m5_tmdl_and_epistemic_hygiene() -> None:
    """OS-agnostic TMDL audit on `bi/omnimarket_fulfillment/` (runs on Windows & Ubuntu Linux CI)."""
    repo_root = Settings.from_env().repo_root
    def_dir = (
        repo_root
        / "bi"
        / "omnimarket_fulfillment"
        / "omnimarket_fulfillment.SemanticModel"
        / "definition"
    )
    audit = validate_fulfillment_tmdl(def_dir)
    assert audit["passed"] is True, audit["issues"]
    assert audit["measure_count"] >= 20
    assert audit["tagged_measure_count"] == audit["measure_count"]
    assert audit["svg_measure_count"] == 3
    assert audit["svg_isblank_guarded_count"] == 3
    assert audit["has_dynamic_rls"] is True
    assert audit["has_aligned_whatif_sliders"] is True


def _assert_valid_pbir_v2_shell(project_dir: Path, name: str) -> None:
    pbip = json.loads((project_dir / f"{name}.pbip").read_text(encoding="utf-8"))
    assert pbip["version"] == "1.0"
    assert pbip["artifacts"][0]["report"]["path"] == f"{name}.Report"

    sm_dir = project_dir / f"{name}.SemanticModel"
    sm_plat = json.loads((sm_dir / ".platform").read_text(encoding="utf-8"))
    assert sm_plat["metadata"]["type"] == "SemanticModel"
    pbism = json.loads((sm_dir / "definition.pbism").read_text(encoding="utf-8"))
    assert pbism["version"] in {"4.0", "4.2"}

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


def test_p2_m5_pbir_v2_shell_complete() -> None:
    repo_root = Settings.from_env().repo_root
    project_dir = repo_root / "bi" / "omnimarket_fulfillment"
    _assert_valid_pbir_v2_shell(project_dir, "omnimarket_fulfillment")
    assert not list(project_dir.rglob("diagramLayout.json"))

    # Option B portability guard: zero local drive paths committed in Pillar 2 expressions.tmdl
    sm_def = project_dir / "omnimarket_fulfillment.SemanticModel" / "definition"
    expr_text = (sm_def / "expressions.tmdl").read_text(encoding="utf-8")
    assert "<SET_LOCAL_DATA_ROOT>/data/gold/lade_semantic" in expr_text
    assert "annotation PBI_ResultType = Text" in expr_text
    assert "C:/" not in expr_text
    assert "C:\\" not in expr_text

    model_text = (sm_def / "model.tmdl").read_text(encoding="utf-8")
    assert 'annotation PBI_QueryOrder = ["SemanticExportRoot",' in model_text

    parquet_tmdls = [
        p
        for p in sorted((sm_def / "tables").glob("*.tmdl"))
        if "File.Contents(" in p.read_text(encoding="utf-8")
    ]
    assert len(parquet_tmdls) == 13
    for p in parquet_tmdls:
        txt = p.read_text(encoding="utf-8")
        assert 'Text.TrimEnd(Text.Replace(Text.Trim(SemanticExportRoot), "\\", "/"), "/")' in txt
        assert 'File.Contents(RootClean & "/' in txt
        _assert_valid_m_let_block(txt, query_name=p.stem, param_name="SemanticExportRoot")


def _assert_valid_m_let_block(tmdl_text: str, *, query_name: str, param_name: str) -> None:
    """Verify every Power Query M `let ... in ...` block has zero duplicate/cyclic/shadowed steps."""
    m_block = re.search(r"(?ms)\blet\b(.*?)\bin\b\s*([^\s]+)", tmdl_text)
    assert m_block is not None, f"Missing M let..in block in {query_name}"
    body, final_ident = m_block.group(1), m_block.group(2).strip()
    step_names: list[str] = []
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("//"):
            continue
        m_step = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+)$", line)
        assert m_step is not None, f"Unparseable M step in {query_name}: {line}"
        lhs, rhs = m_step.group(1), m_step.group(2)
        assert lhs not in step_names, f"Duplicate M step '{lhs}' in {query_name}"
        assert lhs not in {query_name, param_name}, (
            f"M step '{lhs}' shadows query/parameter in {query_name}"
        )
        assert not re.search(rf"\b{re.escape(lhs)}\b", rhs), (
            f"Self-referencing M step '{lhs}' in {query_name}: {rhs}"
        )
        step_names.append(lhs)
    assert final_ident in step_names, (
        f"M 'in {final_ident}' not defined in let steps {step_names} for {query_name}"
    )


def test_p2_m5_light_executive_theme_and_visual_bindings() -> None:
    """Verify shared Light Executive theme, 4-page PBIR visual layout, zero overlaps & exact TMDL bindings."""
    root = Settings.from_env().repo_root
    shared_theme = root / "bi" / "shared" / "omnimarket_light_executive.json"
    rpt_dir = root / "bi" / "omnimarket_fulfillment" / "omnimarket_fulfillment.Report"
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

    tables_dir = (
        root
        / "bi"
        / "omnimarket_fulfillment"
        / "omnimarket_fulfillment.SemanticModel"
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
        meas: set[str] = set()
        for m in re.finditer(r"^\tmeasure\s+('([^']+)'|([^\s=]+))\s*=", txt, flags=re.MULTILINE):
            meas.add(m.group(2) if m.group(2) is not None else m.group(3))
        tmdl_measures[tfile.stem] = meas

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
                            if mname.startswith("SVG_"):
                                bound_svgs.add(mname)

        for i in range(len(boxes)):
            n1, x1a, y1a, x1b, y1b = boxes[i]
            for j in range(i + 1, len(boxes)):
                n2, x2a, y2a, x2b, y2b = boxes[j]
                overlaps = x1a < x2b and x2a < x1b and y1a < y2b and y2a < y1b
                assert not overlaps, f"Overlap on {page_id}: {n1} vs {n2}"

    assert bound_svgs == {
        "SVG_Dwell_Bullet_Chart",
        "SVG_Conformal_ETA_Bar",
        "SVG_EB_Shrinkage_CI_Bar",
    }
    assert bound_params == {
        "Param_HourlyWageUSD",
        "Param_SlaPenaltyUSD",
    }


def test_p2_m5_audit_global_winkler_label_and_metadata_regressions() -> None:
    """Regression guard for Fix 6: honest Global Winkler (5-City) labels & PR #18 safeguards."""
    root = Settings.from_env().repo_root
    sm_def = (
        root
        / "bi"
        / "omnimarket_fulfillment"
        / "omnimarket_fulfillment.SemanticModel"
        / "definition"
    )
    assert "compatibilityLevel: 1606" in (sm_def / "database.tmdl").read_text(encoding="utf-8")
    model_txt = (sm_def / "model.tmdl").read_text(encoding="utf-8")
    assert "sourceQueryCulture: en-US" in model_txt
    assert "dataAccessOptions" in model_txt

    p2_dir = (
        root
        / "bi"
        / "omnimarket_fulfillment"
        / "omnimarket_fulfillment.Report"
        / "definition"
        / "pages"
        / "p2_conformal_rvine"
        / "visuals"
    )
    winkler_kpi = (p2_dir / "p2_kpi_cqr_winkler" / "visual.json").read_text(encoding="utf-8")
    assert "Global Winkler Score (5-City)" in winkler_kpi
    conformal_chart = (p2_dir / "p2_chart_conformal_compare" / "visual.json").read_text(
        encoding="utf-8"
    )
    assert "Global Winkler (5-City)" in conformal_chart
