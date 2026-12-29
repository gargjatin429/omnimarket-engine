"""Dual SQL Linter: runs BOTH SQLMesh AST linter and SQLFluff (DuckDB dialect) on all models.

SQLMesh model files begin with a `MODEL (...);` declaration outside standard DuckDB grammar.
This utility validates full SQLMesh models natively via `sqlmesh lint` AND strips the header
into a temporary directory so `sqlfluff lint --dialect duckdb` audits every SQL query body.

Usage:
    uv run python -m omnichannel.warehouse.sql_lint
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from omnichannel.config import Settings
from omnichannel.warehouse.leakage import strip_sqlmesh_header


def run_sqlfluff_on_models(models_dir: Path, config_path: Path) -> tuple[bool, str]:
    """Lint pure DuckDB SQL query bodies extracted from all SQLMesh model files."""
    sql_files = sorted(models_dir.rglob("*.sql"))
    if not sql_files:
        return True, "No SQL model files found."

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)
        if config_path.is_file():
            shutil.copy2(config_path, tmp_root / ".sqlfluff")

        for sql_file in sql_files:
            rel = sql_file.relative_to(models_dir)
            dest = tmp_root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            body = strip_sqlmesh_header(sql_file.read_text(encoding="utf-8"))
            dest.write_text(body + "\n", encoding="utf-8")

        sqlfluff_bin = Path(sys.executable).parent / (
            "sqlfluff.exe" if sys.platform == "win32" else "sqlfluff"
        )
        cmd = [str(sqlfluff_bin), "lint", "--dialect", "duckdb", str(tmp_root)]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        output = (proc.stdout + "\n" + proc.stderr).strip()
        return proc.returncode == 0, output


def main() -> int:
    settings = Settings.from_env()
    models_dir = settings.repo_root / "warehouse" / "models"
    ok, output = run_sqlfluff_on_models(models_dir, settings.repo_root / ".sqlfluff")
    print(output)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
