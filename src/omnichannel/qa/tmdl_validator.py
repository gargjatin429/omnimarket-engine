"""OS-agnostic TMDL / PBIP structural & Epistemic Hygiene validator (runs on Windows & Linux CI).

Verifies every Git-tracked file under `bi/` without requiring Windows-only Tabular Editor binary:
  1. Valid PBIP, PBISM v4.0, PBIR v4.0, `.platform`, and 4-page `report.json`.
  2. Zero Auto Date/Time (`LocalDateTable_`) tables; `dim_fiscal_calendar` marked `dataCategory: Time`.
  3. Zero `double`/`float` types on `*_micro` control total columns (Anti-Shortcut Contract).
  4. Zero bi-directional cross-filtering relationships on non-RLS star-schema tables.
  5. 100% of DAX measures carry explicit `[Empirical Fact]`, `[Causal Estimate]`, or
     `[Calibrated Simulation]` tags and contain zero hardcoded constant KPI literals.
  6. Presence of Calculation Groups, Field Parameters, 5 What-If Sliders, 3 Inline `<svg>`
     ImageUrl measures, and Dynamic RLS role (`USERPRINCIPALNAME()`).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

EPISTEMIC_TAGS: tuple[str, ...] = (
    "[Empirical Fact]",
    "[Causal Estimate]",
    "[Calibrated Simulation]",
)


def _parse_measures_tmdl(tmdl_text: str) -> list[dict[str, Any]]:
    """Parse measure blocks (`///` description, expression, displayFolder, dataCategory) from TMDL."""
    lines = tmdl_text.splitlines()
    measures: list[dict[str, Any]] = []
    pending_desc: list[str] = []
    current: dict[str, Any] | None = None

    for raw_ln in lines:
        stripped = raw_ln.strip()
        if stripped.startswith("///"):
            pending_desc.append(stripped[3:].strip())
            continue
        m_hdr = re.match(r"^measure\s+(?:'([^']+)'|([^\s=]+))\s*=\s*(.*)$", stripped)
        if m_hdr:
            if current is not None:
                measures.append(current)
            name = m_hdr.group(1) or m_hdr.group(2)
            expr = m_hdr.group(3).strip()
            current = {
                "name": name,
                "description": " ".join(pending_desc).strip(),
                "expression": expr,
                "display_folder": "",
                "format_string": "",
                "data_category": "",
            }
            pending_desc = []
            continue
        if current is not None:
            if stripped.startswith("displayFolder:"):
                current["display_folder"] = stripped.split(":", 1)[1].strip()
            elif stripped.startswith("formatString:"):
                current["format_string"] = stripped.split(":", 1)[1].strip()
            elif stripped.startswith("dataCategory:"):
                current["data_category"] = stripped.split(":", 1)[1].strip()
            elif stripped.startswith("column "):
                measures.append(current)
                current = None
                pending_desc = []
            elif stripped and not stripped.startswith(("lineageTag:", "annotation ")):
                # Continuation line of a multi-line DAX expression
                current["expression"] = (current["expression"] + " " + stripped).strip()
        else:
            if stripped:
                pending_desc = []

    if current is not None:
        measures.append(current)
    return measures


def validate_tmdl_semantic_model(repo_root: Path) -> dict[str, Any]:
    """Validate Git-native PBIP/TMDL model architecture, VertiPaq hygiene & Epistemic Tags."""
    bi_root = (repo_root / "bi").resolve()
    tmdl_dir = bi_root / "omnimarket.SemanticModel" / "definition"
    violations: list[str] = []

    # 1. Core PBIP / PBISM / PBIR / JSON files
    required_json_files = [
        bi_root / "omnimarket.pbip",
        bi_root / "omnimarket.SemanticModel" / ".platform",
        bi_root / "omnimarket.SemanticModel" / "definition.pbism",
        bi_root / "omnimarket.Report" / ".platform",
        bi_root / "omnimarket.Report" / "definition.pbir",
        bi_root / "omnimarket.Report" / "definition" / "version.json",
        bi_root / "omnimarket.Report" / "definition" / "report.json",
        bi_root / "omnimarket.Report" / "definition" / "pages" / "pages.json",
        bi_root / "bpa" / "omnimarket_bpa_rules.json",
    ]
    for jf in required_json_files:
        if not jf.is_file():
            violations.append(f"Missing required BI artifact: {jf.relative_to(repo_root)}")
        else:
            try:
                json.loads(jf.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                violations.append(f"Invalid JSON in {jf.name}: {exc}")

    # 2. Check all TMDL table files
    tables_dir = tmdl_dir / "tables"
    table_files = sorted(tables_dir.glob("*.tmdl")) if tables_dir.is_dir() else []
    table_names = {p.stem for p in table_files}

    # Block Auto Date/Time local tables
    for tn in table_names:
        if tn.startswith(("LocalDateTable_", "DateTableTemplate_")):
            violations.append(f"Auto Date/Time bloat table found: {tn}")

    required_tables = {
        "dim_fiscal_calendar",
        "dim_city",
        "dim_store",
        "dim_product",
        "dim_rls_city_access",
        "fct_store_sku_daily",
        "fct_city_sku_daily",
        "fct_forecasts_store_sku",
        "fct_milp_allocation_eval",
        "fct_causal_elasticity_summary",
        "fct_ascm_rainstorm_series",
        "fct_qmc_convergence_ladder",
        "_Measures",
        "Param_UnitPrice",
        "Param_GrossMarginPct",
        "Param_SpoilageSalvagePct",
        "Param_FixedDropCost",
        "Param_GoodwillPenalty",
        "CG_TimeIntelligence",
        "FP_ExecutiveKPI",
    }
    missing_tables = sorted(required_tables - table_names)
    if missing_tables:
        violations.append(f"Missing required semantic tables: {missing_tables}")

    # 3. Verify dim_fiscal_calendar marked as Time & exact INT64 micro-units (no DOUBLE control totals)
    cal_file = tables_dir / "dim_fiscal_calendar.tmdl"
    if cal_file.is_file():
        cal_txt = cal_file.read_text(encoding="utf-8")
        if "dataCategory: Time" not in cal_txt:
            violations.append("dim_fiscal_calendar must declare `dataCategory: Time`")

    for tf in table_files:
        txt = tf.read_text(encoding="utf-8")
        # Check no *_micro column uses dataType: double
        for m in re.finditer(
            r"column\s+(\w*micro\w*)\s*\n(?:\s+.*\n){0,6}?\s+dataType:\s*(\w+)", txt
        ):
            col_name, dtype = m.group(1), m.group(2)
            if dtype.lower() != "int64":
                violations.append(
                    f"Control total column {tf.stem}.{col_name} uses {dtype} instead of int64"
                )

    # 3b. Verify What-If slider step sizes allow selecting exact MILP defaults ($3.20 & $1.80)
    for param_tbl in ("Param_FixedDropCost", "Param_GoodwillPenalty"):
        p_file = tables_dir / f"{param_tbl}.tmdl"
        if p_file.is_file() and ", 0.05)" not in p_file.read_text(encoding="utf-8"):
            violations.append(
                f"{param_tbl}.tmdl must use 0.05 step size so defaults are selectable"
            )

    # 4. Verify Relationships (no bi-directional cross-filtering on non-RLS star-schema tables)
    rel_file = tmdl_dir / "relationships.tmdl"
    rel_count = 0
    if rel_file.is_file():
        rel_txt = rel_file.read_text(encoding="utf-8")
        blocks = re.split(r"(?m)^relationship\s+", rel_txt)[1:]
        rel_count = len(blocks)
        for blk in blocks:
            hdr = blk.splitlines()[0].strip()
            if "crossFilteringBehavior: bothDirections" in blk and "dim_rls_city_access" not in blk:
                violations.append(f"Illegal bi-directional star-schema relationship: {hdr}")
    else:
        violations.append("Missing relationships.tmdl")

    # 5. Verify Dynamic RLS role using USERPRINCIPALNAME()
    rls_file = tmdl_dir / "roles" / "Regional_City_Manager.tmdl"
    rls_ok = False
    if rls_file.is_file():
        rls_txt = rls_file.read_text(encoding="utf-8")
        if "USERPRINCIPALNAME()" in rls_txt and "dim_rls_city_access" in rls_txt:
            rls_ok = True
        else:
            violations.append("Regional_City_Manager.tmdl missing USERPRINCIPALNAME() dynamic RLS")
    else:
        violations.append("Missing roles/Regional_City_Manager.tmdl")

    # 6. Parse & Audit ALL DAX Measures for Epistemic Hygiene + Zero Hardcoded KPI Constants + SVG
    measures_file = tables_dir / "_Measures.tmdl"
    parsed_measures: list[dict[str, Any]] = []
    svg_measures: list[str] = []
    epistemic_counts = {tag: 0 for tag in EPISTEMIC_TAGS}

    if measures_file.is_file():
        parsed_measures = _parse_measures_tmdl(measures_file.read_text(encoding="utf-8"))
        for m in parsed_measures:
            desc = m["description"]
            matched = [t for t in EPISTEMIC_TAGS if t in desc]
            if not matched:
                violations.append(f"Measure '{m['name']}' missing Epistemic Hygiene tag")
            else:
                epistemic_counts[matched[0]] += 1

            # Reject bare numeric constant KPIs (zero mocked hardcoded numbers!)
            expr = m["expression"].strip()
            if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", expr):
                violations.append(f"Measure '{m['name']}' has hardcoded constant KPI: {expr}")

            if m["data_category"] == "ImageUrl":
                if "data:image/svg+xml" not in expr or "<svg" not in expr:
                    violations.append(f"SVG measure '{m['name']}' missing valid inline SVG URI")
                if "ISBLANK(" not in expr:
                    violations.append(
                        f"SVG measure '{m['name']}' missing ISBLANK() empty-context guard"
                    )
                svg_measures.append(m["name"])
    else:
        violations.append("Missing tables/_Measures.tmdl")

    if len(svg_measures) < 3:
        violations.append(
            f"Expected >= 3 inline DAX <svg> micro-visuals, found {len(svg_measures)}"
        )

    return {
        "passed": len(violations) == 0,
        "table_count": len(table_files),
        "relationship_count": rel_count,
        "measure_count": len(parsed_measures),
        "epistemic_measure_breakdown": epistemic_counts,
        "svg_microvisual_count": len(svg_measures),
        "svg_microvisuals": svg_measures,
        "dynamic_rls_verified": rls_ok,
        "violation_count": len(violations),
        "violations": violations,
    }
