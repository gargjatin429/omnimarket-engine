"""Pillar 3 Module 2 (`P3-M2`) unit tests: double-entry toy proof, session gaps, AST lineage & SQLFluff."""

from __future__ import annotations

from omnichannel.config import discover_repo_root
from omnichannel.marketplace.warehouse.audits import (
    run_double_entry_ledger_toy_proof,
    run_session_gap_toy_proof,
)
from omnichannel.marketplace.warehouse.lineage import extract_warehouse_ast_lineage
from omnichannel.marketplace.warehouse.sql_lint import lint_marketplace_sql


def test_double_entry_ledger_toy_proof_negative_payout_and_nonrefundable_fee() -> None:
    res = run_double_entry_ledger_toy_proof()
    assert res.orders_tested == 10
    # $2, $4, and $5 Seller-paid-shipping ($5.99) orders produce negative net seller payouts
    assert res.negative_payout_orders == 3
    assert res.refunded_orders == 2
    # Naive clamping to $0 breaks double-entry balance!
    assert res.naive_clamped_imbalance_cents > 0
    # SOTA ASC 606 Double-Entry Ledger balances to exact 0 cents
    assert res.sota_imbalance_cents == 0
    assert res.sota_total_debits_cents == res.sota_total_credits_cents
    # Net seller receivable remains strictly positive for the 2 un-refunded $2 & $4 Seller-ship orders
    assert res.net_seller_receivable_cents > 0
    # Non-refundable payment processing fee on the 2 refunded orders ($5 + $50):
    # $5 -> floor((500*29+500)/1000)+30 = 45c; $50 -> floor((5000*29+500)/1000)+30 = 175c -> 220c
    assert res.nonrefundable_proc_fee_expense_cents == 220


def test_gap_and_island_session_toy_proof() -> None:
    res = run_session_gap_toy_proof()
    assert res.total_events == 20
    assert res.raw_distinct_sessions == 3
    # Splits stale raw_s1 across 46-min gap, stitches raw_s1 + raw_s2 across 1-min gap -> 3 true sessions
    assert res.gap_island_sessions == 3
    assert res.max_raw_sessions_merged == 2


def test_warehouse_marketplace_ast_lineage_and_zero_leakage() -> None:
    root = discover_repo_root()
    lineage = extract_warehouse_ast_lineage(root / "warehouse_marketplace" / "models")
    assert lineage["model_count"] == 10
    assert lineage["static_ast_leakage_violations"] == []
    by_name = {m["model"]: m for m in lineage["models"]}
    assert by_name["gold.fact_buy_comp_bitemporal"]["uses_asof_join"] is True
    assert (
        "silver.int_product_price_bitemporal"
        in by_name["gold.fact_buy_comp_bitemporal"]["upstream_tables"]
    )
    assert (
        "gold.fact_buy_comp_bitemporal" in by_name["gold.fact_settlement_ledger"]["upstream_tables"]
    )


def test_warehouse_marketplace_sqlfluff_zero_violations() -> None:
    root = discover_repo_root()
    res = lint_marketplace_sql(root)
    assert res["files_linted"] == 10
    assert res["violation_count"] == 0, f"SQLFluff violations: {res['violations']}"
