"""Module 2 (Layers 3-4 — SQLMesh Silver & Gold Warehouse) offline CI-safe tests & toy proofs.

Covers:
1. 20-row hand-verifiable toy proof of Gap-and-Island intraday stockout spells
2. Temporal Spine vs. Naive Lag proof (proving missing/quarantined day does NOT shift LAG(1))
3. NRF 4-4-5 Fiscal Calendar invariants & rainstorm window tagging
4. SQLMesh Virtual Data Environment (`dev` -> zero-copy `prod`) + 38-check audit suite
5. Programmatic SQLGlot AST Column-Level Lineage tracing Gold -> Silver -> Bronze
6. Dual Temporal Leakage Proof: Static SQLGlot AST guard + 1,000x Empirical Future Perturbation
7. Semantic YAML governance & SQLFluff DuckDB lint check
"""

from __future__ import annotations

import os
from pathlib import Path

import duckdb
import polars as pl
import pytest
import yaml
from sqlmesh.core.context import Context

from omnichannel.config import discover_repo_root
from omnichannel.warehouse.audits import run_warehouse_audit_suite
from omnichannel.warehouse.leakage import (
    audit_sql_models_for_temporal_leakage,
    run_counterfactual_leakage_proof,
)
from omnichannel.warehouse.lineage import extract_column_lineage
from omnichannel.warehouse.sql_lint import run_sqlfluff_on_models
from omnichannel.warehouse.stage_bronze import stage_polars_to_duckdb_bronze


def _hours_from_stockout_list(stockout_hours: list[int]) -> list[int]:
    arr = [0] * 24
    for h in stockout_hours:
        arr[h] = 1
    return arr


def _make_toy_20_row_warehouse_bronze() -> pl.DataFrame:
    """Create a 20-row multi-day toy Bronze dataset designed for hand-verifiable proofs.

    2 store-SKU pairs across 10 calendar days (`2024-03-28`..`2024-04-07`), with 1 deliberate
    quarantined/missing gap on `2024-03-30` for `(store_id=10, product_id=100)` so we prove:
      - Temporal spine builds 2 * 11 = 22 spine rows (`20` observed + `2` missing slots)
      - On `2024-03-31`, `lag_1d_sale_amount` is NULL (NOT `2024-03-29`'s sale!)
      - Exact Gap-and-Island stockout spells:
        * `[7, 8, 9, 14, 15]` -> 2 spells: (7..9, dur=3, morning=1) & (14..15, dur=2, morning=0)
        * `[19, 20, 21]` -> 1 spell: (19..21, dur=3, evening_carryover=1)
    """
    dates = [
        "2024-03-28",
        "2024-03-29",
        "2024-03-30",
        "2024-03-31",
        "2024-04-01",
        "2024-04-02",
        "2024-04-03",
        "2024-04-04",
        "2024-04-05",
        "2024-04-06",
        "2024-04-07",
    ]
    rows: list[dict[str, object]] = []
    # Pair A: store 10, product 100 (skip 2024-03-30 -> 10 observed rows)
    for idx, dt_str in enumerate(dates):
        if dt_str == "2024-03-30":
            continue  # simulates quarantined day
        if dt_str == "2024-03-28":
            so_hours = [7, 8, 9, 14, 15]  # 2 spells: 3h morning + 2h afternoon = 5h
        elif dt_str == "2024-03-29":
            so_hours = [19, 20, 21]  # 1 evening carryover spell: 3h
        else:
            so_hours = []
        rows.append(
            {
                "city_id": 1,
                "store_id": 10,
                "management_group_id": 1,
                "first_category_id": 3,
                "second_category_id": 12,
                "third_category_id": 45,
                "product_id": 100,
                "dt": dt_str,
                "dt_month": dt_str[:7],
                "sale_amount": float(10 + idx),
                "hours_stock_status": _hours_from_stockout_list(so_hours),
                "stock_hour6_22_cnt": len(so_hours),
                "discount": 0.85 if idx % 2 == 0 else 1.0,
                "holiday_flag": 0,
                "activity_flag": 1 if idx % 2 == 0 else 0,
                "precpt": 2.0,
                "avg_temperature": 20.0,
                "avg_humidity": 65.0,
                "avg_wind_level": 2.0,
                "_source_split": "train",
                "_replay_day": idx + 1,
                "_record_op": "initial_load",
            }
        )

    # Pair B: store 20, product 200 (skip 2024-04-02 -> 10 observed rows; total = 20 rows)
    for idx, dt_str in enumerate(dates):
        if dt_str == "2024-04-02":
            continue
        so_hours = [6, 7] if dt_str == "2024-04-07" else []
        rows.append(
            {
                "city_id": 2,
                "store_id": 20,
                "management_group_id": 1,
                "first_category_id": 5,
                "second_category_id": 18,
                "third_category_id": 60,
                "product_id": 200,
                "dt": dt_str,
                "dt_month": dt_str[:7],
                "sale_amount": float(5 + idx * 0.5),
                "hours_stock_status": _hours_from_stockout_list(so_hours),
                "stock_hour6_22_cnt": len(so_hours),
                "discount": 0.90,
                "holiday_flag": 0,
                "activity_flag": 0,
                "precpt": 0.5,
                "avg_temperature": 22.0,
                "avg_humidity": 55.0,
                "avg_wind_level": 1.5,
                "_source_split": "train",
                "_replay_day": idx + 1,
                "_record_op": "initial_load",
            }
        )

    assert len(rows) == 20
    return pl.DataFrame(rows)


def test_sqlmesh_vde_gap_and_island_spine_445_audits_and_lineage(tmp_path: Path) -> None:
    """Full end-to-end 20-row toy proof of Module 2 warehouse, VDE promotion, 38 audits & AST lineage."""
    repo_root = discover_repo_root()
    warehouse_dir = repo_root / "warehouse"
    db_path = (tmp_path / "toy_warehouse.duckdb").resolve()

    toy_bronze = _make_toy_20_row_warehouse_bronze()
    stage_polars_to_duckdb_bronze(toy_bronze, db_path, memory_limit="1GB", threads=2)

    prev_override = os.environ.get("OME_WAREHOUSE_DB_PATH")
    os.environ["OME_WAREHOUSE_DB_PATH"] = str(db_path)
    try:
        ctx = Context(paths=str(warehouse_dir))
        # 1. Build Virtual Data Environment `dev` with blocking WAP audits
        ctx.plan(environment="dev", auto_apply=True, no_prompts=True, skip_tests=True)
        # 2. Zero-copy promote `dev` -> `prod`
        prod_plan = ctx.plan(environment="prod", auto_apply=True, no_prompts=True, skip_tests=True)
        assert prod_plan.requires_backfill is False

        # 3. Extract programmatic SQLGlot AST Column-Level Lineage
        lineage_payload = extract_column_lineage(ctx)
        assert lineage_payload["traced_columns_count"] == 8
        assert lineage_payload["total_unique_lineage_edges"] >= 10
        sale_leaves = lineage_payload["traces"]["gold.fct_store_sku_daily.sale_units_micro"][
            "leaf_sources"
        ]
        assert any("daily_sales.sale_amount" in leaf.lower() for leaf in sale_leaves)
        ctx.close()
    finally:
        if prev_override is None:
            os.environ.pop("OME_WAREHOUSE_DB_PATH", None)
        else:
            os.environ["OME_WAREHOUSE_DB_PATH"] = prev_override

    # 4. Run full 38-check warehouse audit suite
    audits = run_warehouse_audit_suite(
        db_path,
        warehouse_dir / "semantic" / "metrics.yml",
        memory_limit="1GB",
        threads=2,
    )
    assert audits["total_audits"] >= 35
    assert audits["all_passed"] is True, [c for c in audits["checks"] if not c["passed"]]

    # 5. Hand-verifiable assertions on Gap-and-Island, Temporal Spine Lag, and 4-4-5 Calendar
    with duckdb.connect(str(db_path), read_only=True) as con:
        # Gap-and-Island exact spells on 2024-03-28 for (10, 100): [7,8,9] + [14,15]
        spells_day1 = con.execute(
            """
            SELECT spell_seq_num, spell_start_hour, spell_end_hour, spell_duration_hours,
                   is_morning_spell, is_evening_carryover_spell
            FROM gold.fct_stockout_spells
            WHERE store_id = 10 AND product_id = 100 AND dt = DATE '2024-03-28'
            ORDER BY spell_seq_num
            """
        ).fetchall()
        assert spells_day1 == [
            (1, 7, 9, 3, 1, 0),
            (2, 14, 15, 2, 0, 0),
        ]

        # Evening carryover spell on 2024-03-29: [19,20,21]
        spells_day2 = con.execute(
            """
            SELECT spell_start_hour, spell_end_hour, spell_duration_hours, is_evening_carryover_spell
            FROM gold.fct_stockout_spells
            WHERE store_id = 10 AND product_id = 100 AND dt = DATE '2024-03-29'
            """
        ).fetchall()
        assert spells_day2 == [(19, 21, 3, 1)]

        # Temporal Spine proof: 2024-03-30 was missing/quarantined for (10, 100), so on
        # 2024-03-31 `lag_1d_sale_amount` MUST be NULL (NOT 2024-03-29's 11.0!)
        lag_after_gap = con.execute(
            """
            SELECT lag_1d_sale_amount, rolling_7d_mean_sale
            FROM gold.fct_store_sku_daily
            WHERE store_id = 10 AND product_id = 100 AND dt = DATE '2024-03-31'
            """
        ).fetchone()
        assert lag_after_gap[0] is None
        assert lag_after_gap[1] == pytest.approx(10.5, abs=1e-9)  # mean(10.0, 11.0)

        # 4-4-5 Fiscal Calendar check: 2024-03-28 (Q1 P2 W8, 4-week) & 2024-04-07 (Q1 P3 W10, 5-week)
        cal_rows = con.execute(
            """
            SELECT dt, fiscal_year, fiscal_quarter, fiscal_period,
                   fiscal_week_of_year, fiscal_week_of_period, period_week_pattern
            FROM gold.dim_fiscal_calendar
            WHERE dt IN (DATE '2024-03-28', DATE '2024-04-07')
            ORDER BY dt
            """
        ).fetchall()
        assert cal_rows[0][1:] == (2024, 1, 2, 8, 4, "4-week")
        assert cal_rows[1][1:] == (2024, 1, 3, 10, 2, "5-week")


def test_temporal_leakage_static_ast_and_empirical_counterfactual(tmp_path: Path) -> None:
    """Dual proof: zero future SQL constructs + 1,000x future perturbation causes 0.0 change at T<=cutoff."""
    repo_root = discover_repo_root()
    warehouse_dir = repo_root / "warehouse"

    static_res = audit_sql_models_for_temporal_leakage(warehouse_dir / "models")
    assert static_res.passed is True, static_res.violations
    assert static_res.files_scanned == 11

    toy_bronze = _make_toy_20_row_warehouse_bronze()
    counterfactual = run_counterfactual_leakage_proof(
        warehouse_dir=warehouse_dir,
        baseline_daily_df=toy_bronze,
        work_dir=tmp_path,
        cutoff_dt="2024-04-04",
    )
    assert counterfactual["passed"] is True, counterfactual
    assert counterfactual["max_abs_feature_diff"] == 0.0
    assert counterfactual["rows_checked_at_or_before_cutoff"] > 0


def test_semantic_yaml_and_sqlfluff_duckdb_lint() -> None:
    """Verify Semantic YAML governance and SQLFluff DuckDB linting across all 11 SQL models."""
    repo_root = discover_repo_root()
    sem = yaml.safe_load(
        (repo_root / "warehouse" / "semantic" / "metrics.yml").read_text(encoding="utf-8")
    )
    assert len(sem["metrics"]) >= 8
    assert any(m["epistemic_tag"] == "[Calibrated Simulation]" for m in sem["metrics"])

    ok, output = run_sqlfluff_on_models(
        repo_root / "warehouse" / "models",
        repo_root / ".sqlfluff",
    )
    assert ok is True, output
