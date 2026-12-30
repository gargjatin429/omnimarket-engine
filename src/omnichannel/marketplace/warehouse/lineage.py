"""SQLGlot AST table/column lineage extractor & static temporal-leakage guard for P3-M2."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import sqlglot
from sqlglot import exp

MODEL_BLOCK_RE = re.compile(r"MODEL\s*\(.*?\)\s*;", flags=re.IGNORECASE | re.DOTALL)


def strip_sqlmesh_model_header(sql_text: str) -> str:
    """Remove the leading SQLMesh `MODEL (...);` declaration so pure DuckDB SQL remains."""
    return MODEL_BLOCK_RE.sub("", sql_text, count=1).strip()


def extract_model_name(sql_text: str, fallback: str) -> str:
    m = re.search(r"name\s+([a-zA-Z0-9_.]+)", sql_text)
    return m.group(1) if m else fallback


def extract_warehouse_ast_lineage(models_dir: Path) -> dict[str, Any]:
    """Parse every SQLMesh model via SQLGlot DuckDB AST to extract lineage & guard leakage."""
    sql_files = sorted(models_dir.rglob("*.sql"))
    if not sql_files:
        raise FileNotFoundError(f"No SQLMesh models found under {models_dir}")

    models_summary: list[dict[str, Any]] = []
    leakage_violations: list[str] = []

    for path in sql_files:
        raw_sql = path.read_text(encoding="utf-8")
        model_name = extract_model_name(raw_sql, fallback=path.stem)
        body = strip_sqlmesh_model_header(raw_sql)
        tree = sqlglot.parse_one(body, read="duckdb")

        cte_names = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE)}
        upstream_tables = sorted(
            {
                f"{t.db}.{t.name}" if t.db else t.name
                for t in tree.find_all(exp.Table)
                if t.name and (t.db or t.name.lower() not in cte_names)
            }
        )
        output_cols = [s.alias_or_name for s in tree.selects if s.alias_or_name]

        # Static temporal-leakage guard: LEAD() is ONLY permitted in SCD2 valid_to interval closing
        has_lead = any(isinstance(node, exp.Lead) for node in tree.find_all(exp.Lead))
        if has_lead and model_name != "silver.int_product_price_bitemporal":
            leakage_violations.append(f"Disallowed LEAD() window in {model_name}")

        uses_asof = "ASOF JOIN" in body.upper()
        models_summary.append(
            {
                "model": model_name,
                "file": path.name,
                "upstream_tables": upstream_tables,
                "output_columns_count": len(output_cols),
                "output_columns": output_cols,
                "uses_asof_join": uses_asof,
                "uses_lead_scd2_only": has_lead,
            }
        )

    if leakage_violations:
        raise AssertionError(f"Static AST temporal-leakage violations: {leakage_violations}")

    return {
        "model_count": len(models_summary),
        "static_ast_leakage_violations": leakage_violations,
        "models": models_summary,
    }
