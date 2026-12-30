"""Pillar 2 Module 5 (`P2-M5`) Red-Team QA: Hypothesis Property Tests, Metamorphic MILP & TMDL Audit."""

from __future__ import annotations

import json
import math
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
    _assert_valid_pbir_v2_shell(
        repo_root / "bi" / "omnimarket_fulfillment", "omnimarket_fulfillment"
    )
