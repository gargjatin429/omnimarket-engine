"""Full-scale streaming raw empirical audit for Pillar 3 (`merrec` 6-month + full `Criteo`).

Executes strictly within DuckDB's 4GB memory / 8-thread cap. Zero silent subsampling.
Outputs `data/audits/marketplace/p3_m0_audit.json`.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from datetime import UTC, datetime
from typing import Any

from rich.console import Console

from omnichannel.marketplace.config import (
    CRITEO_FILENAME,
    MERREC_STRATA,
    MarketplaceSettings,
    open_marketplace_duckdb,
    stratum_case_sql,
    stratum_filter_sql,
)
from omnichannel.marketplace.data.toy_proofs import (
    run_bitemporal_price_toy_proof,
    run_boundary_trim_toy_proof,
)

BENFORD_EXPECTED = {d: math.log10(1.0 + 1.0 / d) for d in range(1, 10)}


def _benford_mad(digit_counts: dict[int, int]) -> float:
    total = sum(digit_counts.values())
    if total == 0:
        return 0.0
    return round(
        sum(abs((digit_counts.get(d, 0) / total) - BENFORD_EXPECTED[d]) for d in range(1, 10))
        / 9.0,
        6,
    )


def audit_raw_marketplace(
    settings: MarketplaceSettings | None = None,
    *,
    console: Console | None = None,
) -> dict[str, Any]:
    """Run full-scale streaming empirical audit of merrec 6-month cohort and full Criteo."""
    cfg = settings or MarketplaceSettings.from_env()
    out = console or Console()
    con = open_marketplace_duckdb(cfg)

    merrec_glob = (cfg.raw_merrec_dir / "*" / "*.parquet").as_posix()
    criteo_file = (cfg.raw_criteo_dir / CRITEO_FILENAME).as_posix()
    in_stratum_sql = stratum_filter_sql("user_id")
    stratum_label_sql = stratum_case_sql("user_id")

    out.print("[bold cyan]Auditing 6-month stratified merrec shards via DuckDB streaming...[/]")

    # 1. Raw vs. in-stratum vs. trimmed boundary-edge counts
    totals_row = con.execute(
        f"""
        SELECT
            COUNT(*)::BIGINT AS total_raw_rows,
            SUM(CASE WHEN {in_stratum_sql} THEN 1 ELSE 0 END)::BIGINT AS in_stratum_rows,
            SUM(CASE WHEN NOT {in_stratum_sql} THEN 1 ELSE 0 END)::BIGINT AS trimmed_edge_rows,
            COUNT(DISTINCT CASE WHEN {in_stratum_sql} THEN user_id END)::BIGINT AS in_stratum_users,
            COUNT(DISTINCT CASE WHEN NOT {in_stratum_sql} THEN user_id END)::BIGINT AS trimmed_edge_users,
            COUNT(DISTINCT CASE WHEN {in_stratum_sql} THEN item_id END)::BIGINT AS in_stratum_items,
            COUNT(DISTINCT CASE WHEN {in_stratum_sql} THEN session_id END)::BIGINT AS in_stratum_sessions,
            MIN(CASE WHEN {in_stratum_sql} THEN stime END) AS min_stime,
            MAX(CASE WHEN {in_stratum_sql} THEN stime END) AS max_stime,
            SUM(CASE WHEN {in_stratum_sql} AND price IS NULL THEN 1 ELSE 0 END)::BIGINT AS null_prices,
            SUM(CASE WHEN {in_stratum_sql} AND price <= 0 THEN 1 ELSE 0 END)::BIGINT AS nonpos_prices
        FROM read_parquet('{merrec_glob}')
        """
    ).fetchone()
    assert totals_row is not None

    # 2. Per-stratum summary (proves zero early-adopter tenure distortion across Early/Mid/Late)
    stratum_rows = con.execute(
        f"""
        SELECT
            {stratum_label_sql} AS stratum,
            COUNT(*)::BIGINT AS rows,
            COUNT(DISTINCT user_id)::BIGINT AS unique_users,
            COUNT(DISTINCT item_id)::BIGINT AS unique_items,
            ROUND(AVG(price), 2) AS avg_price_usd,
            ROUND(MEDIAN(price), 2) AS median_price_usd,
            SUM(CASE WHEN event_id = 'buy_comp' THEN 1 ELSE 0 END)::BIGINT AS buy_comp_events,
            SUM(CASE WHEN event_id = 'buy_comp' THEN CAST(ROUND(price * 100) AS BIGINT) ELSE 0 END)::BIGINT AS buy_comp_gmv_cents
        FROM read_parquet('{merrec_glob}')
        WHERE {in_stratum_sql}
        GROUP BY 1
        ORDER BY 1
        """
    ).fetchall()

    # 3. Per-month summary (proves full May-Oct 2023 seasonality)
    month_rows = con.execute(
        f"""
        SELECT
            strftime(stime, '%Y-%m') AS ym,
            COUNT(*)::BIGINT AS rows,
            COUNT(DISTINCT user_id)::BIGINT AS unique_users,
            SUM(CASE WHEN event_id = 'buy_comp' THEN 1 ELSE 0 END)::BIGINT AS buy_comp_events,
            SUM(CASE WHEN event_id = 'buy_comp' THEN CAST(ROUND(price * 100) AS BIGINT) ELSE 0 END)::BIGINT AS buy_comp_gmv_cents
        FROM read_parquet('{merrec_glob}')
        WHERE {in_stratum_sql}
        GROUP BY 1
        ORDER BY 1
        """
    ).fetchall()

    # 4. Longitudinal cross-month user retention histogram (1..6 active months)
    retention_rows = con.execute(
        f"""
        WITH u AS (
            SELECT user_id, COUNT(DISTINCT strftime(stime, '%Y-%m'))::INT AS active_months
            FROM read_parquet('{merrec_glob}')
            WHERE {in_stratum_sql}
            GROUP BY user_id
        )
        SELECT active_months, COUNT(*)::BIGINT AS users
        FROM u
        GROUP BY active_months
        ORDER BY active_months
        """
    ).fetchall()

    # 5. 6-event funnel & exact INT64-cent buy_comp GMV
    funnel_rows = con.execute(
        f"""
        SELECT
            event_id,
            COUNT(*)::BIGINT AS events,
            SUM(CAST(ROUND(price * 100) AS BIGINT))::BIGINT AS sum_price_cents
        FROM read_parquet('{merrec_glob}')
        WHERE {in_stratum_sql}
        GROUP BY event_id
        ORDER BY events DESC
        """
    ).fetchall()

    # 6. Real item_id repricing & near-duplicate title signals (validates P3-M2 ASOF JOIN & P3-M3 LSH)
    reprice_row = con.execute(
        f"""
        WITH item_prices AS (
            SELECT
                item_id,
                COUNT(DISTINCT CAST(ROUND(price * 100) AS BIGINT))::INT AS n_distinct_prices,
                MIN(CAST(ROUND(price * 100) AS BIGINT))::BIGINT AS min_cents,
                MAX(CAST(ROUND(price * 100) AS BIGINT))::BIGINT AS max_cents,
                COUNT(*)::BIGINT AS item_events
            FROM read_parquet('{merrec_glob}')
            WHERE {in_stratum_sql}
            GROUP BY item_id
        )
        SELECT
            COUNT(*)::BIGINT AS total_items,
            SUM(CASE WHEN n_distinct_prices > 1 THEN 1 ELSE 0 END)::BIGINT AS repriced_items,
            SUM(CASE WHEN n_distinct_prices > 1 THEN item_events ELSE 0 END)::BIGINT AS events_on_repriced_items,
            ROUND(AVG(CASE WHEN n_distinct_prices > 1 THEN (max_cents - min_cents) / 100.0 END), 2) AS avg_reprice_spread_usd,
            ROUND(MEDIAN(CASE WHEN n_distinct_prices > 1 THEN (max_cents - min_cents) / 100.0 END), 2) AS median_reprice_spread_usd
        FROM item_prices
        """
    ).fetchone()
    assert reprice_row is not None

    title_row = con.execute(
        f"""
        WITH items AS (
            SELECT item_id, LOWER(TRIM(COALESCE(name, ''))) AS norm_title
            FROM read_parquet('{merrec_glob}')
            WHERE {in_stratum_sql}
            GROUP BY item_id, norm_title
        )
        SELECT
            COUNT(DISTINCT item_id)::BIGINT AS distinct_items,
            COUNT(DISTINCT norm_title)::BIGINT AS distinct_norm_titles
        FROM items
        """
    ).fetchone()
    assert title_row is not None

    # 7. First-digit Benford MAD on merrec prices
    merrec_benford_rows = con.execute(
        f"""
        SELECT
            CAST(SUBSTR(CAST(CAST(ROUND(price * 100) AS BIGINT) AS VARCHAR), 1, 1) AS INT) AS d,
            COUNT(*)::BIGINT AS n
        FROM read_parquet('{merrec_glob}')
        WHERE {in_stratum_sql} AND price >= 1.0
        GROUP BY 1
        """
    ).fetchall()
    merrec_benford_counts = {int(d): int(n) for d, n in merrec_benford_rows if 1 <= int(d) <= 9}

    out.print(
        "[bold cyan]Auditing full 16.47M-row Criteo Attribution dataset via DuckDB streaming...[/]"
    )
    criteo_totals = con.execute(
        f"""
        SELECT
            COUNT(*)::BIGINT AS total_impressions,
            COUNT(DISTINCT uid)::BIGINT AS unique_users,
            COUNT(DISTINCT campaign)::BIGINT AS unique_campaigns,
            SUM(click)::BIGINT AS total_clicks,
            SUM(conversion)::BIGINT AS conversion_impressions,
            COUNT(DISTINCT CASE WHEN conversion_id != -1 THEN conversion_id END)::BIGINT AS unique_conversions,
            SUM(attribution)::BIGINT AS attributed_impressions,
            COUNT(DISTINCT CASE WHEN attribution = 1 AND conversion_id != -1 THEN conversion_id END)::BIGINT AS attributed_conversions,
            SUM(CASE WHEN conversion = 1 AND conversion_timestamp < timestamp THEN 1 ELSE 0 END)::BIGINT AS negative_lag_conversions,
            MIN(timestamp)::BIGINT AS min_ts,
            MAX(timestamp)::BIGINT AS max_ts,
            MIN(cost) AS min_cost,
            MEDIAN(cost) AS median_cost,
            MAX(cost) AS max_cost,
            MIN(cpo) AS min_cpo,
            MEDIAN(cpo) AS median_cpo,
            MAX(cpo) AS max_cpo
        FROM read_csv('{criteo_file}', delim='\t', header=true)
        """
    ).fetchone()
    assert criteo_totals is not None

    criteo_depth_rows = con.execute(
        f"""
        WITH conv_paths AS (
            SELECT
                conversion_id,
                COUNT(*)::INT AS touch_count,
                COUNT(DISTINCT campaign)::INT AS distinct_campaigns,
                MAX(conversion_timestamp - timestamp)::BIGINT AS max_lag_sec
            FROM read_csv('{criteo_file}', delim='\t', header=true)
            WHERE conversion_id != -1
            GROUP BY conversion_id
        )
        SELECT
            CASE
                WHEN touch_count = 1 THEN '1_touch'
                WHEN touch_count = 2 THEN '2_touches'
                WHEN touch_count BETWEEN 3 AND 5 THEN '3_to_5_touches'
                ELSE '6_plus_touches'
            END AS depth_bucket,
            COUNT(*)::BIGINT AS conversions,
            ROUND(AVG(distinct_campaigns), 3) AS avg_distinct_campaigns,
            ROUND(MEDIAN(max_lag_sec) / 3600.0, 2) AS median_journey_hours
        FROM conv_paths
        GROUP BY 1
        ORDER BY 1
        """
    ).fetchall()

    criteo_benford_rows = con.execute(
        f"""
        SELECT
            CAST(SUBSTR(REGEXP_REPLACE(PRINTF('%.10e', cost), '^0+\\.?', ''), 1, 1) AS INT) AS d,
            COUNT(*)::BIGINT AS n
        FROM read_csv('{criteo_file}', delim='\t', header=true)
        WHERE cost > 0
        GROUP BY 1
        """
    ).fetchall()
    criteo_benford_counts = {int(d): int(n) for d, n in criteo_benford_rows if 1 <= int(d) <= 9}

    con.close()

    # Run both 20-row toy proofs for audit inclusion
    boundary_proof = run_boundary_trim_toy_proof()
    bitemporal_proof = run_bitemporal_price_toy_proof()

    audit_payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "epistemic_tag": "[Empirical Fact]",
        "merrec_6mo_stratified": {
            "strata": [
                {"name": s.name, "user_id_min": s.user_id_min, "user_id_max": s.user_id_max}
                for s in MERREC_STRATA
            ],
            "total_raw_rows": int(totals_row[0]),
            "in_stratum_rows": int(totals_row[1]),
            "trimmed_edge_rows": int(totals_row[2]),
            "trimmed_edge_pct": round(100.0 * int(totals_row[2]) / max(1, int(totals_row[0])), 4),
            "in_stratum_users": int(totals_row[3]),
            "trimmed_edge_users": int(totals_row[4]),
            "in_stratum_items": int(totals_row[5]),
            "in_stratum_sessions": int(totals_row[6]),
            "min_stime": str(totals_row[7]),
            "max_stime": str(totals_row[8]),
            "null_prices": int(totals_row[9]),
            "nonpos_prices": int(totals_row[10]),
            "by_stratum": [
                {
                    "stratum": r[0],
                    "rows": int(r[1]),
                    "unique_users": int(r[2]),
                    "unique_items": int(r[3]),
                    "avg_price_usd": float(r[4]),
                    "median_price_usd": float(r[5]),
                    "buy_comp_events": int(r[6]),
                    "buy_comp_gmv_cents": int(r[7]),
                }
                for r in stratum_rows
            ],
            "by_month": [
                {
                    "ym": r[0],
                    "rows": int(r[1]),
                    "unique_users": int(r[2]),
                    "buy_comp_events": int(r[3]),
                    "buy_comp_gmv_cents": int(r[4]),
                }
                for r in month_rows
            ],
            "cross_month_user_retention": {str(int(m)): int(u) for m, u in retention_rows},
            "event_funnel": [
                {"event_id": r[0], "events": int(r[1]), "sum_price_cents": int(r[2])}
                for r in funnel_rows
            ],
            "repricing_signal": {
                "total_items": int(reprice_row[0]),
                "repriced_items": int(reprice_row[1]),
                "repriced_item_pct": round(
                    100.0 * int(reprice_row[1]) / max(1, int(reprice_row[0])), 4
                ),
                "events_on_repriced_items": int(reprice_row[2]),
                "avg_reprice_spread_usd": float(reprice_row[3] or 0.0),
                "median_reprice_spread_usd": float(reprice_row[4] or 0.0),
            },
            "title_duplication_signal": {
                "distinct_items": int(title_row[0]),
                "distinct_norm_titles": int(title_row[1]),
                "exact_title_collision_pct": round(
                    100.0 * (1.0 - int(title_row[1]) / max(1, int(title_row[0]))), 4
                ),
            },
            "price_benford_first_digit_mad": _benford_mad(merrec_benford_counts),
        },
        "criteo_attribution_full": {
            "total_impressions": int(criteo_totals[0]),
            "unique_users": int(criteo_totals[1]),
            "unique_campaigns": int(criteo_totals[2]),
            "total_clicks": int(criteo_totals[3]),
            "ctr_pct": round(100.0 * int(criteo_totals[3]) / max(1, int(criteo_totals[0])), 4),
            "conversion_impressions": int(criteo_totals[4]),
            "unique_conversions": int(criteo_totals[5]),
            "attributed_impressions": int(criteo_totals[6]),
            "attributed_conversions": int(criteo_totals[7]),
            "negative_lag_conversions": int(criteo_totals[8]),
            "min_ts": int(criteo_totals[9]),
            "max_ts": int(criteo_totals[10]),
            "span_days": round((int(criteo_totals[10]) - int(criteo_totals[9])) / 86400.0, 2),
            "cost_range": [
                float(criteo_totals[11]),
                float(criteo_totals[12]),
                float(criteo_totals[13]),
            ],
            "cpo_range": [
                float(criteo_totals[14]),
                float(criteo_totals[15]),
                float(criteo_totals[16]),
            ],
            "conversion_journey_depth": [
                {
                    "depth_bucket": r[0],
                    "conversions": int(r[1]),
                    "avg_distinct_campaigns": float(r[2]),
                    "median_journey_hours": float(r[3]),
                }
                for r in criteo_depth_rows
            ],
            "cost_benford_first_digit_mad": _benford_mad(criteo_benford_counts),
        },
        "toy_proofs": {
            "boundary_trim_proof": asdict(boundary_proof),
            "bitemporal_price_proof": asdict(bitemporal_proof),
        },
    }

    cfg.audits_dir.mkdir(parents=True, exist_ok=True)
    out_path = cfg.audits_dir / "p3_m0_audit.json"
    out_path.write_text(json.dumps(audit_payload, indent=2), encoding="utf-8")
    out.print(f"[bold green]Wrote Pillar 3 P3-M0 raw empirical audit -> {out_path}[/]")
    return audit_payload


if __name__ == "__main__":
    audit_raw_marketplace()
