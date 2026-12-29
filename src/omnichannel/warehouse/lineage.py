"""Programmatic SQLGlot AST Column-Level Lineage extractor over SQLMesh models.

Uses `sqlmesh.core.lineage.lineage` (backed by `sqlglot.lineage`) recursively across the
SQLMesh DAG to trace Gold KPI columns back through Silver models to exact Bronze source
columns—zero hand-maintained lineage YAML.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sqlglot import exp
from sqlmesh.core.context import Context
from sqlmesh.core.lineage import lineage as sm_lineage

KEY_GOLD_COLUMNS: tuple[tuple[str, str], ...] = (
    ("gold.fct_store_sku_daily", "sale_units_micro"),
    ("gold.fct_store_sku_daily", "lag_1d_sale_amount"),
    ("gold.fct_store_sku_daily", "rolling_7d_mean_sale"),
    ("gold.fct_store_sku_daily", "max_stockout_spell_hours"),
    ("gold.fct_store_sku_daily", "fiscal_period"),
    ("gold.fct_stockout_spells", "spell_duration_hours"),
    ("gold.fct_city_sku_daily", "total_sale_units_micro"),
    ("gold.fct_city_category_daily", "open_stockout_rate"),
)


def _resolve_model_fqn(context: Context, suffix_name: str) -> str:
    """Resolve a schema.table name (e.g. `gold.fct_store_sku_daily`) to the active catalog FQN."""
    clean_target = suffix_name.replace('"', "").lower()
    for fqn in context.models:
        if fqn.replace('"', "").lower().endswith(clean_target):
            return fqn
    raise KeyError(f"Model matching {suffix_name!r} not found in SQLMesh context.")


def _find_upstream_model_for_ref(context: Context, node_name: str) -> tuple[str, str] | None:
    """If `node_name` refers to `<model>.<col>` of an upstream SQLMesh model, return `(fqn, col)`."""
    clean = node_name.replace('"', "")
    if "." not in clean:
        return None
    table_part, col_part = clean.rsplit(".", 1)
    table_lower = table_part.lower()
    for fqn, model in context.models.items():
        if getattr(model, "kind", None) and model.kind.name == "EXTERNAL":
            continue
        fqn_clean = fqn.replace('"', "").lower()
        if fqn_clean == table_lower or fqn_clean.endswith("." + table_lower):
            return fqn, col_part
    return None


def _short_label(model_fqn: str, col_name: str) -> str:
    parts = [p.strip('"') for p in model_fqn.split(".")]
    schema_tbl = ".".join(parts[-2:]) if len(parts) >= 2 else parts[-1]
    return f"{schema_tbl}.{col_name}"


def _trace_column_recursive(
    context: Context,
    model_fqn: str,
    column_name: str,
) -> tuple[list[tuple[str, str]], list[str]]:
    """Trace a column recursively through SQLMesh models using `sqlmesh.core.lineage.lineage`."""
    edges: list[tuple[str, str]] = []
    leaves: list[str] = []
    visited: set[tuple[str, str]] = set()

    def _expand_model_col(fqn: str, col: str) -> None:
        state_key = (fqn, col.lower())
        if state_key in visited:
            return
        visited.add(state_key)

        model = context.models[fqn]
        root_node = sm_lineage(column=col, model=model)
        dst_label = _short_label(fqn, col)

        # Collect leaf references within this single model's SQLGlot AST
        model_inputs: list[str] = []

        def _walk_ast(cur: Any) -> None:
            downstream = getattr(cur, "downstream", None) or []
            if not downstream:
                raw_name = str(cur.name).replace('"', "")
                col_part = raw_name.rsplit(".", 1)[-1]
                src_expr = getattr(cur, "source", None)
                if isinstance(src_expr, exp.Table) and src_expr.name:
                    schema_part = src_expr.db or ""
                    full_ref = (
                        f"{schema_part}.{src_expr.name}.{col_part}"
                        if schema_part
                        else f"{src_expr.name}.{col_part}"
                    )
                    model_inputs.append(full_ref)
                elif "." in raw_name:
                    model_inputs.append(raw_name)
                return
            for child in downstream:
                _walk_ast(child)

        _walk_ast(root_node)

        if not model_inputs:
            leaves.append(dst_label)
            return

        for ref in dict.fromkeys(model_inputs):
            upstream = _find_upstream_model_for_ref(context, ref)
            if upstream is not None and upstream != (fqn, col):
                up_fqn, up_col = upstream
                src_label = _short_label(up_fqn, up_col)
                edges.append((src_label, dst_label))
                _expand_model_col(up_fqn, up_col)
            else:
                parts = ref.split(".")
                short_ref = ".".join(parts[-3:]) if len(parts) >= 3 else ref
                edges.append((short_ref, dst_label))
                leaves.append(short_ref)

    _expand_model_col(model_fqn, column_name)
    return list(dict.fromkeys(edges)), list(dict.fromkeys(leaves))


def extract_column_lineage(
    context: Context,
    targets: tuple[tuple[str, str], ...] | None = None,
) -> dict[str, Any]:
    """Extract multi-hop AST-verified column lineage for Gold columns and build a Mermaid graph."""
    pairs = targets or KEY_GOLD_COLUMNS

    traces: dict[str, Any] = {}
    all_edges: list[tuple[str, str]] = []

    for model_ref, column_name in pairs:
        fqn = _resolve_model_fqn(context, model_ref)
        edges, leaves = _trace_column_recursive(context, fqn, column_name)
        key = f"{model_ref}.{column_name}"
        traces[key] = {
            "model": fqn,
            "column": column_name,
            "leaf_sources": leaves,
            "edge_count": len(edges),
            "edges": [{"from": src, "to": dst} for src, dst in edges],
        }
        all_edges.extend(edges)

    unique_global_edges = list(dict.fromkeys(all_edges))
    mermaid_lines = ["flowchart LR"]
    node_ids: dict[str, str] = {}

    def _node_id(label: str) -> str:
        if label not in node_ids:
            node_ids[label] = f"N{len(node_ids) + 1}"
        return node_ids[label]

    for src, dst in unique_global_edges:
        s_id = _node_id(src)
        d_id = _node_id(dst)
        safe_s = src.replace('"', "'")
        safe_d = dst.replace('"', "'")
        mermaid_lines.append(f'    {s_id}["{safe_s}"] --> {d_id}["{safe_d}"]')

    return {
        "traced_columns_count": len(traces),
        "total_unique_lineage_edges": len(unique_global_edges),
        "traces": traces,
        "mermaid_flowchart": "\n".join(mermaid_lines),
    }


def export_column_lineage(context: Context, output_path: Path) -> dict[str, Any]:
    """Extract and persist column lineage JSON."""
    payload = extract_column_lineage(context)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload
