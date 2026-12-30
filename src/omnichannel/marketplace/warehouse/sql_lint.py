"""SQLFluff DuckDB linter for Pillar 3 `warehouse_marketplace/` SQLMesh models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sqlfluff.core import FluffConfig, Linter

from omnichannel.marketplace.warehouse.lineage import strip_sqlmesh_model_header


def lint_marketplace_sql(repo_root: Path) -> dict[str, Any]:
    """Lint every SQLMesh model in `warehouse_marketplace/models/` with repo `.sqlfluff`."""
    models_dir = repo_root / "warehouse_marketplace" / "models"
    sql_files = sorted(models_dir.rglob("*.sql"))
    if not sql_files:
        raise FileNotFoundError(f"No SQL files found under {models_dir}")

    cfg = FluffConfig.from_path(str(repo_root))
    linter = Linter(config=cfg)
    violations: list[dict[str, Any]] = []

    for path in sql_files:
        body = strip_sqlmesh_model_header(path.read_text(encoding="utf-8")) + "\n"
        # SQLFluff's DuckDB grammar does not yet recognize DuckDB's ASOF JOIN keyword cleanly;
        # normalize ASOF JOIN -> LEFT JOIN solely for SQLFluff formatting/style linting.
        lint_sql = body.replace("ASOF JOIN", "LEFT JOIN")
        result = linter.lint_string(lint_sql, fname=str(path))
        for v in result.get_violations():
            violations.append(
                {
                    "file": path.name,
                    "line": v.line_no,
                    "code": v.rule_code(),
                    "description": v.desc(),
                }
            )

    return {
        "files_linted": len(sql_files),
        "violation_count": len(violations),
        "violations": violations,
    }
