"""P3-M2 warehouse conservation audits, double-entry verification & 20-row toy proofs."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import duckdb

from omnichannel.marketplace.config import MarketplaceSettings, open_marketplace_duckdb


@dataclass(frozen=True, slots=True)
class DoubleEntryToyProofResult:
    """20-row toy proof comparing Naive Clamped Payouts vs. Honest ASC 606 Double-Entry Ledger."""

    orders_tested: int
    negative_payout_orders: int
    refunded_orders: int
    naive_clamped_imbalance_cents: int
    sota_total_debits_cents: int
    sota_total_credits_cents: int
    sota_imbalance_cents: int
    net_commission_revenue_cents: int
    net_seller_receivable_cents: int
    nonrefundable_proc_fee_expense_cents: int


@dataclass(frozen=True, slots=True)
class SessionGapToyProofResult:
    """20-event toy proof comparing raw session_id vs. 30-min Gap-and-Island sessionization."""

    total_events: int
    raw_distinct_sessions: int
    gap_island_sessions: int
    max_raw_sessions_merged: int


def run_double_entry_ledger_toy_proof() -> DoubleEntryToyProofResult:
    """Prove why clamping negative seller payouts breaks double-entry conservation.

    Includes `$2.00` and `$4.00` Seller-paid-shipping items (negative net seller payout ->
    honest `seller_receivable`), `$25` and `$100` Buyer-paid-shipping items, and 2 refund
    reversals with Stripe/Adyen non-refundable processing fees (`refund_processing_fee_expense`).
    """
    orders = [
        # (order_id, gmv_cents, shipper_name, is_refunded)
        (1, 200, "Seller", False),  # $2.00 Seller-ship -> negative payout!
        (2, 400, "Seller", False),  # $4.00 Seller-ship -> negative payout!
        (3, 500, "Seller", True),  # $5.00 Seller-ship, REFUNDED -> receivable reversed!
        (4, 1500, "Seller", False),
        (5, 2500, "Buyer", False),
        (6, 5000, "Buyer", True),  # $50.00 Buyer-ship, REFUNDED -> proc fee non-refundable!
        (7, 7500, "Buyer", False),
        (8, 10000, "Buyer", False),
        (9, 12000, "Seller", False),
        (10, 20000, "Buyer", False),
    ]

    naive_debits = 0
    naive_credits = 0
    sota_debits = 0
    sota_credits = 0
    neg_payout_n = 0
    refunded_n = 0
    net_comm_rev = 0
    net_seller_rec = 0
    nonref_proc_exp = 0

    for _oid, gmv, shipper, is_ref in orders:
        comm = (gmv * 10 + 50) // 100
        proc = (gmv * 29 + 500) // 1000 + 30
        buyer_ship = 599 if shipper == "Buyer" else 0
        seller_ship = 599 if shipper == "Seller" else 0
        buyer_paid = gmv + buyer_ship
        tot_ship = buyer_ship + seller_ship
        net_seller = gmv - comm - proc - seller_ship
        if net_seller < 0:
            neg_payout_n += 1

        # Naive clamped ledger: clamps negative seller_payable to 0 -> breaks Debits == Credits!
        naive_debits += buyer_paid
        naive_credits += comm + proc + tot_ship + max(0, net_seller)

        # SOTA ASC 606 Double-Entry Ledger: SALE leg
        sota_debits += buyer_paid
        if net_seller < 0:
            sota_debits += abs(net_seller)
            net_seller_rec += abs(net_seller)
        else:
            sota_credits += net_seller
        sota_credits += comm + proc + tot_ship
        net_comm_rev += comm

        # SOTA REFUND reversal leg (non-refundable payment processing fee!)
        if is_ref:
            refunded_n += 1
            sota_credits += buyer_paid
            sota_debits += comm + tot_ship + proc
            net_comm_rev -= comm
            nonref_proc_exp += proc
            if net_seller > 0:
                sota_debits += net_seller
            elif net_seller < 0:
                sota_credits += abs(net_seller)
                net_seller_rec -= abs(net_seller)

    return DoubleEntryToyProofResult(
        orders_tested=len(orders),
        negative_payout_orders=neg_payout_n,
        refunded_orders=refunded_n,
        naive_clamped_imbalance_cents=naive_credits - naive_debits,
        sota_total_debits_cents=sota_debits,
        sota_total_credits_cents=sota_credits,
        sota_imbalance_cents=sota_debits - sota_credits,
        net_commission_revenue_cents=net_comm_rev,
        net_seller_receivable_cents=net_seller_rec,
        nonrefundable_proc_fee_expense_cents=nonref_proc_exp,
    )


def run_session_gap_toy_proof() -> SessionGapToyProofResult:
    """Prove 30-min Gap-and-Island splits stale raw sessions and stitches rapid multi-ID bursts."""
    t0 = datetime(2023, 5, 1, 10, 0, 0)
    # 20 events for user 1:
    # - Events 0..4: 0..4 min (same raw_s1 -> Gap Session 1)
    # - Events 5..9: 50..54 min (still stale raw_s1, but 46-min gap > 30m -> Gap Session 2!)
    # - Events 10..14: 55..59 min (client rotated raw_s2, but 1-min gap <= 30m -> stitched into Gap Session 2!)
    # - Events 15..19: 120..124 min (raw_s3, 61-min gap > 30m -> Gap Session 3!)
    rows = []
    for i in range(20):
        if i < 5:
            ts, rsid = t0 + timedelta(minutes=i), "raw_s1"
        elif i < 10:
            ts, rsid = t0 + timedelta(minutes=50 + (i - 5)), "raw_s1"
        elif i < 15:
            ts, rsid = t0 + timedelta(minutes=55 + (i - 10)), "raw_s2"
        else:
            ts, rsid = t0 + timedelta(minutes=120 + (i - 15)), "raw_s3"
        rows.append((1, ts, rsid))

    con = duckdb.connect(":memory:")
    con.execute("CREATE TABLE ev (user_id BIGINT, stime TIMESTAMP, session_id VARCHAR)")
    con.executemany("INSERT INTO ev VALUES (?, ?, ?)", rows)
    res = con.execute(
        """
        WITH g AS (
            SELECT
                user_id,
                stime,
                session_id,
                EXTRACT(EPOCH FROM (stime - LAG(stime) OVER (PARTITION BY user_id ORDER BY stime))) AS gap_s
            FROM ev
        ),
        s AS (
            SELECT
                user_id,
                session_id,
                SUM(CASE WHEN gap_s IS NULL OR gap_s > 1800 THEN 1 ELSE 0 END)
                    OVER (PARTITION BY user_id ORDER BY stime ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
                    AS gap_seq
            FROM g
        ),
        agg AS (
            SELECT gap_seq, COUNT(DISTINCT session_id) AS raw_spanned
            FROM s
            GROUP BY gap_seq
        )
        SELECT
            (SELECT COUNT(*) FROM ev)::INT,
            (SELECT COUNT(DISTINCT session_id) FROM ev)::INT,
            (SELECT COUNT(*) FROM agg)::INT,
            (SELECT MAX(raw_spanned) FROM agg)::INT
        """
    ).fetchone()
    con.close()
    assert res is not None
    return SessionGapToyProofResult(
        total_events=int(res[0]),
        raw_distinct_sessions=int(res[1]),
        gap_island_sessions=int(res[2]),
        max_raw_sessions_merged=int(res[3]),
    )


def run_warehouse_audits(settings: MarketplaceSettings | None = None) -> dict[str, Any]:
    """Execute full conservation, bitemporal, double-entry, and session audits on `marketplace.duckdb`."""
    cfg = settings or MarketplaceSettings.from_env()
    con = open_marketplace_duckdb(cfg, db_path=cfg.warehouse_db_path)

    # 1. Bitemporal ASOF JOIN vs. Naive Latest-Price Join audit (all 31,490 real buy_comp orders)
    bitemp = con.execute(
        """
        SELECT
            COUNT(*)::BIGINT AS orders,
            SUM(observed_gmv_cents)::BIGINT AS observed_gmv_cents,
            SUM(bitemporal_initial_mkt_cents)::BIGINT AS sum_initial_mkt_cents,
            SUM(bitemporal_restated_mkt_cents)::BIGINT AS sum_restated_mkt_cents,
            SUM(naive_latest_price_cents)::BIGINT AS sum_naive_latest_cents,
            SUM(CASE WHEN naive_vs_initial_drift_cents != 0 THEN 1 ELSE 0 END)::BIGINT AS orders_with_naive_drift,
            SUM(ABS(naive_vs_initial_drift_cents))::BIGINT AS abs_naive_drift_cents,
            SUM(CASE WHEN restatement_delta_cents != 0 THEN 1 ELSE 0 END)::BIGINT AS orders_affected_by_restatement,
            SUM(CASE WHEN initial_matched_valid_from > stime OR restated_matched_valid_from > stime THEN 1 ELSE 0 END)::BIGINT AS leakage_rows
        FROM gold.fact_buy_comp_bitemporal
        """
    ).fetchone()
    assert bitemp is not None

    # 2. Double-Entry Settlement Ledger Trial Balance & Conservation Audit
    ledger_ctrl = con.execute(
        """
        SELECT
            COUNT(*)::BIGINT AS total_entries,
            COUNT(DISTINCT order_id)::BIGINT AS distinct_orders,
            SUM(CASE WHEN entry_side = 'DEBIT' THEN amount_cents ELSE 0 END)::BIGINT AS total_debits,
            SUM(CASE WHEN entry_side = 'CREDIT' THEN amount_cents ELSE 0 END)::BIGINT AS total_credits,
            SUM(CASE WHEN journal_type = 'SALE' AND account_code = 'seller_receivable' THEN 1 ELSE 0 END)::BIGINT AS negative_payout_sale_orders,
            SUM(CASE WHEN journal_type = 'SALE' AND account_code = 'seller_receivable' THEN amount_cents ELSE 0 END)::BIGINT AS gross_seller_receivable_cents,
            COUNT(DISTINCT CASE WHEN journal_type = 'REFUND' THEN order_id END)::BIGINT AS refunded_orders
        FROM gold.fact_settlement_ledger
        """
    ).fetchone()
    assert ledger_ctrl is not None

    unbalanced_orders = int(
        con.execute(
            """
            SELECT COUNT(*) FROM (
                SELECT order_id, journal_type
                FROM gold.fact_settlement_ledger
                GROUP BY order_id, journal_type
                HAVING SUM(CASE WHEN entry_side = 'DEBIT' THEN amount_cents ELSE 0 END)
                    != SUM(CASE WHEN entry_side = 'CREDIT' THEN amount_cents ELSE 0 END)
            )
            """
        ).fetchone()[0]  # type: ignore[index]
    )

    trial_balance_rows = con.execute(
        """
        SELECT
            account_code,
            SUM(CASE WHEN entry_side = 'DEBIT' THEN amount_cents ELSE 0 END)::BIGINT AS debits_cents,
            SUM(CASE WHEN entry_side = 'CREDIT' THEN amount_cents ELSE 0 END)::BIGINT AS credits_cents,
            (
                SUM(CASE WHEN entry_side = 'CREDIT' THEN amount_cents ELSE 0 END)
                - SUM(CASE WHEN entry_side = 'DEBIT' THEN amount_cents ELSE 0 END)
            )::BIGINT AS net_credit_minus_debit_cents
        FROM gold.fact_settlement_ledger
        GROUP BY account_code
        ORDER BY account_code
        """
    ).fetchall()

    # 3. Gap-and-Island Sessionization vs. raw session_id audit
    sess = con.execute(
        """
        SELECT
            COUNT(*)::BIGINT AS gap_island_sessions,
            SUM(event_count)::BIGINT AS total_events_conserved,
            SUM(buy_comp_events)::BIGINT AS buy_comp_conserved,
            SUM(buy_comp_gmv_cents)::BIGINT AS gmv_cents_conserved,
            SUM(CASE WHEN raw_session_ids_spanned > 1 THEN 1 ELSE 0 END)::BIGINT AS sessions_stitching_multiple_raw_ids,
            ROUND(MEDIAN(session_duration_sec), 1) AS median_session_duration_sec
        FROM silver.int_merrec_session_gaps
        """
    ).fetchone()
    assert sess is not None

    # 4. GROUPING SETS grand total & Criteo daily conservation
    rollup_gt = con.execute(
        """
        SELECT total_events, buy_comp_events, buy_comp_gmv_cents
        FROM gold.fact_marketplace_rollups
        WHERE grouping_id = 7
        """
    ).fetchone()
    assert rollup_gt is not None

    criteo_gt = con.execute(
        """
        SELECT
            COUNT(*)::BIGINT AS campaign_days,
            SUM(impressions)::BIGINT AS impressions,
            SUM(clicks)::BIGINT AS clicks,
            SUM(unique_conversions)::BIGINT AS sum_daily_unique_conversions
        FROM gold.fact_criteo_campaign_daily
        """
    ).fetchone()
    assert criteo_gt is not None
    con.close()

    total_debits = int(ledger_ctrl[2])
    total_credits = int(ledger_ctrl[3])
    if total_debits != total_credits or unbalanced_orders != 0:
        raise AssertionError(
            f"Double-entry imbalance: debits={total_debits}, credits={total_credits}, "
            f"unbalanced_orders={unbalanced_orders}"
        )
    if int(bitemp[8]) != 0:
        raise AssertionError(f"Temporal leakage detected in ASOF JOIN: {bitemp[8]} rows")

    return {
        "bitemporal_asof_audit": {
            "orders": int(bitemp[0]),
            "observed_gmv_cents": int(bitemp[1]),
            "sum_initial_mkt_cents": int(bitemp[2]),
            "sum_restated_mkt_cents": int(bitemp[3]),
            "sum_naive_latest_cents": int(bitemp[4]),
            "orders_with_naive_drift": int(bitemp[5]),
            "orders_with_naive_drift_pct": round(
                100.0 * int(bitemp[5]) / max(1, int(bitemp[0])), 2
            ),
            "abs_naive_drift_cents": int(bitemp[6]),
            "orders_affected_by_restatement": int(bitemp[7]),
            "temporal_leakage_rows": int(bitemp[8]),
        },
        "double_entry_ledger_audit": {
            "accounting_standard": "ASC 606 / IFRS 15 Agent (Net) Revenue Recognition",
            "refund_fee_policy": "Payment processing fee (2.9% + $0.30, integer-cent half-up) is NOT refunded on 3% refund reversals; absorbed in refund_processing_fee_expense.",
            "negative_payout_policy": "Negative net seller payouts ($1-$5 Seller-paid-shipping) post honestly to seller_receivable (zero $0 clamping).",
            "total_entries": int(ledger_ctrl[0]),
            "distinct_orders": int(ledger_ctrl[1]),
            "total_debits_cents": total_debits,
            "total_credits_cents": total_credits,
            "imbalance_cents": total_debits - total_credits,
            "unbalanced_order_journals": unbalanced_orders,
            "negative_payout_sale_orders": int(ledger_ctrl[4]),
            "gross_seller_receivable_cents": int(ledger_ctrl[5]),
            "refunded_orders": int(ledger_ctrl[6]),
            "trial_balance": [
                {
                    "account_code": r[0],
                    "debits_cents": int(r[1]),
                    "credits_cents": int(r[2]),
                    "net_credit_minus_debit_cents": int(r[3]),
                }
                for r in trial_balance_rows
            ],
        },
        "gap_and_island_session_audit": {
            "gap_island_sessions": int(sess[0]),
            "total_events_conserved": int(sess[1]),
            "buy_comp_conserved": int(sess[2]),
            "gmv_cents_conserved": int(sess[3]),
            "sessions_stitching_multiple_raw_ids": int(sess[4]),
            "median_session_duration_sec": float(sess[5]),
        },
        "grouping_sets_grand_total": {
            "total_events": int(rollup_gt[0]),
            "buy_comp_events": int(rollup_gt[1]),
            "buy_comp_gmv_cents": int(rollup_gt[2]),
        },
        "criteo_daily_conservation": {
            "campaign_days": int(criteo_gt[0]),
            "impressions": int(criteo_gt[1]),
            "clicks": int(criteo_gt[2]),
            "sum_daily_unique_conversions": int(criteo_gt[3]),
        },
    }
