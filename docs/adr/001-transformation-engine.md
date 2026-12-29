# ADR-001: Choose SQLMesh (`sqlmesh[duckdb]`) Over `dbt-duckdb` as the Transformation Engine

- **Status:** Accepted (Locked-In)
- **Date:** 2026-12-29
- **Scope:** Pillar 1–3 Silver & Gold Analytical Warehouse (Layers 3–4)

---

## Context

The Omnichannel Marketplace Engine requires a production-grade SQL transformation layer running locally on Windows over **DuckDB** (consuming Bronze Delta/Parquet tables and publishing Kimball Multi-Grain Gold facts for forecasting, causal ML, optimization, and Power BI).

Senior technical reviewers expect modern analytics engineering best practices:
- Zero-duplication dev/prod isolation (Virtual Data Environments).
- Native Write-Audit-Publish (WAP) data quality gates before tables promote to consumers.
- Automated, parse-verified column-level lineage (not hand-maintained YAML guesses).
- Deterministic incremental backfills over 90+ days of daily/hourly retail history.
- Conflict-free installation on **Python 3.12** alongside `polars`, `deltalake`, `pandera`, `doubleml`, `statsforecast`, `mapie`, and `hypothesis`.

---

## Decision

We adopt **`SQLMesh` (`sqlmesh[duckdb]`)** as our locked-in transformation engine.

---

## Options Considered

| Criterion | **SQLMesh (`sqlmesh[duckdb]`)** *(Selected)* | **`dbt-duckdb`** | **Raw DuckDB SQL Scripts** |
| :--- | :--- | :--- | :--- |
| **Virtual Data Environments (VDEs)** | **Native** — content-hashed snapshots + zero-copy views (`plan` / `apply`) | Manual schema cloning / full rebuilds in dev | None |
| **Write-Audit-Publish (WAP) Audits** | **Built-in blocking audits** run before virtual pointer swap | Post-build `dbt test` (bad data already materialized in target table) | Manual |
| **Column-Level Lineage** | **Native `sqlglot` AST parsing** across every SQL/Python model | Table-level DAG only (column lineage requires paid cloud or third-party parsers) | None |
| **Incremental State & Backfills** | **Engine-tracked intervals** — idempotent, gap-aware, automatic lookback | Hand-coded `{% if is_incremental() %}` Jinja macros prone to silent gaps | Manual |
| **Python 3.12 Stack Compatibility** | Verified conflict-free with `polars`, `deltalake`, `pandera`, `doubleml`, `statsforecast`, `mapie`, `hypothesis` | Occasional `protobuf` / `agate` / adapter pin friction | High, but zero governance |
| **SQL Dialects & Transpilation** | Native `sqlglot` AST validation + dialect enforcement (`duckdb`) | String-templated Jinja SQL (errors caught only at runtime) | Runtime only |

---

## Consequences

### Positive
1. **True WAP Safety on Local DuckDB:** Broken conservation totals, fanout joins, or temporal leakage audits fail *before* the Gold virtual layer pointer updates—preventing corrupted tables from ever reaching Module 3–6 consumers or Power BI.
2. **AST-Verified Column Lineage:** Because SQLMesh is built on `sqlglot`, we get programmatic column-level lineage graphs from Bronze → Silver → Gold directly in Python tests and documentation—zero drift.
3. **Faster Local Iteration on 16 GB RAM:** Content-hashed model snapshots mean changing a downstream Gold KPI never forces a redundant rebuild of upstream 116.4M-row hourly Bronze/Silver transformations.
4. **High Signal for Principal Reviewers:** Demonstrates command of next-generation analytics engineering semantics (stateful intervals, AST parsing, VDEs) rather than boilerplate Jinja macros.

### Trade-Offs & Mitigations
- **Smaller beginner tutorial ecosystem than dbt:** Mitigated by documenting every SQLMesh command, VDE workflow, and audit pattern in plain English inside `LEARNING_GUIDE.md` (Module 2).
- **Strict SQL syntax parsing by `sqlglot`:** Mitigated by running `sqlfluff` (DuckDB dialect) in GitHub Actions CI and testing models with `sqlmesh test` on small fixtures before full-scale `sqlmesh plan`.

---

## Verification Plan (Modules 0 & 2)

- **Module 0:** Confirm `sqlmesh[duckdb]` and `sqlglot` resolve and import cleanly in the locked Python 3.12 `uv` environment alongside `polars`, `deltalake`, `duckdb`, and `pandera`.
- **Module 2:** Stand up the full `warehouse/` SQLMesh project with dev/prod VDE promotion, 30+ blocking conservation/zero-fanout audits, automated temporal leakage tests, and exported `sqlglot` AST column lineage.
