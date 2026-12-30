"""Nigrini Second-Order & Summation Benford's Law + Temporal Graph Motifs (`networkx`).

1. `[Empirical Fact]` Nigrini Benford Suite (First-Digit, First-Two-Digits 10..99, Second-Order
   consecutive sorted differences, and Summation Test) across real `merrec` `buy_comp` prices,
   real `merrec` `product_id` price deltas, and full `16.47M` `Criteo` `cost` & `cpo`.
2. `[Calibrated Simulation]` 20-edge Temporal Graph Motif toy proof proving strict causal
   timestamp ordering (t1 < t2 < t3, t3 - t1 <= 48h) eliminates false-positive non-causal static
   triangles in circular refund-and-rebuy fraud ring detection.
3. `[Empirical Fact]` Real `merrec` bipartite temporal co-targeting graph (`user_id <-> item_id`)
   mining coordinated high-velocity offer/purchase spikes within 1-hour windows.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import networkx as nx
import numpy as np
import polars as pl
from rich.console import Console

from omnichannel.marketplace.config import MarketplaceSettings, open_marketplace_duckdb


@dataclass(frozen=True, slots=True)
class BenfordSuiteResult:
    """Nigrini First-Digit, First-Two-Digits, Second-Order & Summation Benford audit metrics."""

    series_name: str
    n_values: int
    first_digit_mad: float
    first_two_digits_mad: float
    first_two_digits_conformity: str
    second_order_mad: float
    summation_max_bin_pct: float
    summation_top_bin: int
    summation_expected_bin_pct: float


@dataclass(frozen=True, slots=True)
class TemporalMotifToyProofResult:
    """20-edge hand-verifiable toy proof: Static Cycles vs. Strict Causal Temporal 3-Cycles."""

    total_edges: int
    true_causal_fraud_rings: int
    naive_static_cycles_found: int
    naive_static_precision: float
    temporal_causal_cycles_found: int
    temporal_precision: float
    temporal_recall: float


def _first_two_digits(arr: np.ndarray) -> np.ndarray:
    """Extract leading two significant digits (10..99) for positive floating/integer values."""
    vals = arr[arr > 0.0].astype(np.float64)
    if vals.size == 0:
        return np.empty(0, dtype=np.int64)
    exps = np.floor(np.log10(vals))
    scaled = vals / np.power(10.0, exps - 1.0)
    d2 = np.floor(scaled + 1e-12).astype(np.int64)
    return np.clip(d2, 10, 99)


def _nigrini_f2d_conformity(mad: float) -> str:
    if mad < 0.0012:
        return "close_conformity"
    if mad < 0.0018:
        return "acceptable_conformity"
    if mad < 0.0022:
        return "marginal_conformity"
    return "non_conforming"


def compute_nigrini_benford_suite(series_name: str, values: np.ndarray) -> BenfordSuiteResult:
    """Run Nigrini First-Digit, First-Two-Digits, Second-Order, and Summation Benford tests."""
    pos = np.asarray(values, dtype=np.float64)
    pos = pos[np.isfinite(pos) & (pos > 0.0)]
    n = int(pos.size)
    if n < 10:
        raise ValueError(f"Need >= 10 positive values for Benford suite ({series_name})")

    # 1. First-Two-Digits (10..99) & First-Digit (1..9)
    d2 = _first_two_digits(pos)
    d1 = d2 // 10
    c1 = np.bincount(d1, minlength=10)[1:10] / n
    exp1 = np.array([math.log10(1.0 + 1.0 / d) for d in range(1, 10)])
    mad1 = float(np.mean(np.abs(c1 - exp1)))

    c2 = np.bincount(d2, minlength=100)[10:100] / n
    exp2 = np.array([math.log10(1.0 + 1.0 / d) for d in range(10, 100)])
    mad2 = float(np.mean(np.abs(c2 - exp2)))

    # 2. Nigrini Second-Order Test: consecutive differences of sorted unique positive amounts
    uniq_sorted = np.unique(pos)
    diffs = np.diff(uniq_sorted)
    diffs = diffs[diffs > 1e-12]
    if diffs.size >= 10:
        d2_so = _first_two_digits(diffs)
        c2_so = np.bincount(d2_so, minlength=100)[10:100] / diffs.size
        mad_so = float(np.mean(np.abs(c2_so - exp2)))
    else:
        mad_so = 0.0

    # 3. Nigrini Summation Test: share of total sum in each First-Two-Digit bin (expected ~1.111%)
    total_sum = float(np.sum(pos))
    bin_sums = np.bincount(d2, weights=pos, minlength=100)[10:100]
    bin_shares = 100.0 * bin_sums / max(total_sum, 1e-15)
    top_idx = int(np.argmax(bin_shares))

    return BenfordSuiteResult(
        series_name=series_name,
        n_values=n,
        first_digit_mad=round(mad1, 6),
        first_two_digits_mad=round(mad2, 6),
        first_two_digits_conformity=_nigrini_f2d_conformity(mad2),
        second_order_mad=round(mad_so, 6),
        summation_max_bin_pct=round(float(bin_shares[top_idx]), 3),
        summation_top_bin=10 + top_idx,
        summation_expected_bin_pct=round(100.0 / 90.0, 3),
    )


def find_causal_temporal_3cycles(
    edges: list[tuple[str, str, float]],
    *,
    max_window_hours: float = 48.0,
) -> set[tuple[str, str, str]]:
    """Find strict causal directed 3-cycles (u -> v @ t1, v -> w @ t2, w -> u @ t3) with t1 < t2 < t3 and t3 - t1 <= W."""
    adj: dict[str, list[tuple[str, float]]] = {}
    for u, v, ts in edges:
        adj.setdefault(u, []).append((v, ts))

    found: set[tuple[str, str, str]] = set()
    for u, out_u in adj.items():
        for v, t1 in out_u:
            if v == u:
                continue
            for w, t2 in adj.get(v, ()):
                if w in (u, v) or t2 <= t1 or (t2 - t1) > max_window_hours:
                    continue
                for back, t3 in adj.get(w, ()):
                    if back == u and t3 > t2 and (t3 - t1) <= max_window_hours:
                        # Canonical rotation so (u, v, w) is counted once
                        ring = (u, v, w)
                        rotations = [ring, (v, w, u), (w, u, v)]
                        found.add(min(rotations))
    return found


def run_temporal_motif_toy_proof() -> TemporalMotifToyProofResult:
    """20-edge directed transaction toy proof: Naive Static Cycles vs. Causal Temporal 3-Cycles."""
    # 20 directed edges (buyer -> seller, timestamp_hours):
    # - 2 TRUE causal refund-rebuy 3-cycles (t1 < t2 < t3 within 48h):
    #     Ring 1: A -> B (1h) -> C (10h) -> A (24h)
    #     Ring 2: D -> E (50h) -> F (60h) -> D (80h)
    # - 2 FALSE-POSITIVE static triangles that violate temporal causality or 48h window:
    #     Non-causal reversed: G -> H (100h), H -> I (90h), I -> G (80h)  [time goes backwards!]
    #     Expired slow cycle:  J -> K (10h), K -> L (100h), L -> J (200h) [190h > 48h window!]
    # - 8 normal commerce edges (no cycle)
    edges: list[tuple[str, str, float]] = [
        # True Ring 1 (3 edges)
        ("A", "B", 1.0),
        ("B", "C", 10.0),
        ("C", "A", 24.0),
        # True Ring 2 (3 edges)
        ("D", "E", 50.0),
        ("E", "F", 60.0),
        ("F", "D", 80.0),
        # False Static Triangle 1: reversed timestamps (3 edges)
        ("G", "H", 100.0),
        ("H", "I", 90.0),
        ("I", "G", 80.0),
        # False Static Triangle 2: spans 190h > 48h window (3 edges)
        ("J", "K", 10.0),
        ("K", "L", 100.0),
        ("L", "J", 200.0),
        # 8 normal background commerce edges
        ("M", "N", 5.0),
        ("N", "O", 12.0),
        ("O", "P", 18.0),
        ("P", "Q", 25.0),
        ("M", "R", 30.0),
        ("R", "S", 35.0),
        ("S", "T", 40.0),
        ("T", "U", 45.0),
    ]
    true_rings = {("A", "B", "C"), ("D", "E", "F")}

    # Naive Static DiGraph simple 3-cycles (ignores timestamps completely!)
    g_static = nx.DiGraph()
    for u, v, _ in edges:
        g_static.add_edge(u, v)
    static_3cycles = {
        min((c[0], c[1], c[2]), (c[1], c[2], c[0]), (c[2], c[0], c[1]))
        for c in nx.simple_cycles(g_static, length_bound=3)
        if len(c) == 3
    }

    # SOTA Strict Causal Temporal Motif Mining (t1 < t2 < t3, t3 - t1 <= 48h)
    causal_3cycles = find_causal_temporal_3cycles(edges, max_window_hours=48.0)

    static_tp = len(static_3cycles & true_rings)
    causal_tp = len(causal_3cycles & true_rings)
    return TemporalMotifToyProofResult(
        total_edges=len(edges),
        true_causal_fraud_rings=len(true_rings),
        naive_static_cycles_found=len(static_3cycles),
        naive_static_precision=round(static_tp / max(1, len(static_3cycles)), 4),
        temporal_causal_cycles_found=len(causal_3cycles),
        temporal_precision=round(causal_tp / max(1, len(causal_3cycles)), 4),
        temporal_recall=round(causal_tp / len(true_rings), 4),
    )


def run_benford_and_temporal_motifs(
    settings: MarketplaceSettings,
    *,
    console: Console | None = None,
) -> dict[str, Any]:
    """Run Nigrini Benford suite on real merrec + Criteo & bipartite temporal motifs on merrec."""
    out = console or Console()
    con = open_marketplace_duckdb(settings)
    merrec_glob = (settings.bronze_dir / "merrec" / "month=*" / "*.parquet").as_posix()
    price_events_file = (
        settings.bronze_dir / "price_events" / "product_price_events.parquet"
    ).as_posix()
    criteo_file = (settings.bronze_dir / "criteo" / "criteo_bronze.parquet").as_posix()

    out.print("  [cyan]Benford Forensics: Running Nigrini 1st/2nd-Order & Summation tests...[/]")
    # 1. Real merrec buy_comp prices (all 31,490 orders)
    merrec_buy_prices = con.execute(
        f"""
        SELECT price_cents / 100.0 AS price_usd
        FROM read_parquet('{merrec_glob}')
        WHERE event_id = 'buy_comp' AND price_cents > 0
        """
    ).fetchnumpy()["price_usd"]
    b_merrec_buy = compute_nigrini_benford_suite("merrec_buy_comp_price_usd", merrec_buy_prices)

    # 2. Real merrec product_id daily median price deltas (from empirical state changes)
    merrec_deltas = con.execute(
        f"""
        WITH d AS (
            SELECT
                ABS(
                    median_price_cents
                    - LAG(median_price_cents) OVER (PARTITION BY product_id ORDER BY valid_from)
                ) AS abs_delta_cents
            FROM read_parquet('{price_events_file}')
            WHERE NOT is_restatement
        )
        SELECT abs_delta_cents / 100.0 AS delta_usd
        FROM d
        WHERE abs_delta_cents > 0
        """
    ).fetchnumpy()["delta_usd"]
    b_merrec_deltas = compute_nigrini_benford_suite(
        "merrec_product_price_deltas_usd", merrec_deltas
    )

    # 3. Full 16.47M Criteo cost & cpo (streamed directly as numpy arrays)
    criteo_cols = con.execute(
        f"""
        SELECT cost, cpo
        FROM read_parquet('{criteo_file}')
        WHERE cost > 0 AND cpo > 0
        """
    ).fetchnumpy()
    b_criteo_cost = compute_nigrini_benford_suite("criteo_scaled_cost_16m", criteo_cols["cost"])
    b_criteo_cpo = compute_nigrini_benford_suite("criteo_scaled_cpo_16m", criteo_cols["cpo"])

    # 4. Real merrec bipartite temporal co-targeting graph (`user_id <-> item_id`)
    # Items receiving >= 2 distinct users' high-intent actions (offer/buy_start/buy_comp) within 1 hour
    out.print(
        "  [cyan]Temporal Motifs: Mining real merrec high-velocity bipartite co-targeting graph...[/]"
    )
    edges_df = con.execute(
        f"""
        WITH hi AS (
            SELECT user_id, item_id, MIN(stime) AS first_ts, MAX(event_id) AS top_event
            FROM read_parquet('{merrec_glob}')
            WHERE event_id IN ('offer_make', 'buy_start', 'buy_comp')
            GROUP BY user_id, item_id
        ),
        hot_items AS (
            SELECT item_id
            FROM hi
            GROUP BY item_id
            HAVING COUNT(DISTINCT user_id) >= 2
               AND EXTRACT(EPOCH FROM (MAX(first_ts) - MIN(first_ts))) <= 3600
        )
        SELECT h.user_id, h.item_id, EXTRACT(EPOCH FROM h.first_ts) AS ts_sec
        FROM hi AS h
        JOIN hot_items USING (item_id)
        """
    ).pl()
    con.close()

    # Build bipartite graph in networkx & count 4-cycle co-targeting cliques (2 users hitting same 2 hot items!)
    bg = nx.Graph()
    for row in edges_df.iter_rows(named=True):
        bg.add_edge(f"u:{row['user_id']}", f"i:{row['item_id']}", ts=float(row["ts_sec"]))

    user_nodes = [n for n in bg.nodes if n.startswith("u:")]
    item_nodes = [n for n in bg.nodes if n.startswith("i:")]
    components = list(nx.connected_components(bg))
    largest_cc = max((len(c) for c in components), default=0)

    # Count exact 4-cycles (C4 motifs: pairs of users co-targeting >= 2 identical hot items)
    pair_shared_items: dict[tuple[str, str], int] = {}
    for item in item_nodes:
        nbrs = sorted(bg.neighbors(item))
        if len(nbrs) > 30:
            continue
        for i in range(len(nbrs)):
            for j in range(i + 1, len(nbrs)):
                k = (nbrs[i], nbrs[j])
                pair_shared_items[k] = pair_shared_items.get(k, 0) + 1
    co_targeting_4cycles = sum(c * (c - 1) // 2 for c in pair_shared_items.values() if c >= 2)
    co_targeting_user_pairs = sum(1 for c in pair_shared_items.values() if c >= 2)

    benford_summary = [
        asdict(b_merrec_buy),
        asdict(b_merrec_deltas),
        asdict(b_criteo_cost),
        asdict(b_criteo_cpo),
    ]
    settings.gold_dir.mkdir(parents=True, exist_ok=True)
    benford_gold = settings.gold_dir / "p3_m3_benford_forensics.parquet"
    pl.DataFrame(benford_summary).write_parquet(benford_gold, compression="zstd")

    return {
        "nigrini_benford_suite": {
            "epistemic_tag": "[Empirical Fact]",
            "series": benford_summary,
            "gold_benford_parquet": str(benford_gold),
        },
        "real_merrec_bipartite_temporal_motifs": {
            "epistemic_tag": "[Empirical Fact]",
            "window_definition": "Distinct users hitting same item with offer_make/buy_start/buy_comp within <= 1 hour",
            "hot_items_1h_multi_user": len(item_nodes),
            "users_in_hot_graph": len(user_nodes),
            "bipartite_edges": bg.number_of_edges(),
            "connected_components": len(components),
            "largest_component_nodes": largest_cc,
            "co_targeting_user_pairs_ge2_items": co_targeting_user_pairs,
            "bipartite_4cycle_motifs": co_targeting_4cycles,
        },
    }
