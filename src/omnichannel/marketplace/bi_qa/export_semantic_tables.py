"""Export 10 lean Pillar 3 Gold Parquet tables & audit VertiPaq RAM (<350 MB) + INT64 conservation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import polars as pl
from rich.console import Console

from omnichannel.marketplace.config import (
    MERREC_MONTHS,
    MERREC_STRATA,
    MarketplaceSettings,
    open_marketplace_duckdb,
)


def _estimate_vertipaq_mb(df: pl.DataFrame) -> float:
    """Conservative analytical VertiPaq RAM estimate (dictionary + bitpacked columns + 1.5x overhead)."""
    if df.height == 0:
        return 0.01
    total_bytes = 0.0
    for col in df.columns:
        s = df[col]
        n_uniq = max(1, int(s.n_unique()))
        bits = max(1, (n_uniq - 1).bit_length())
        data_bytes = (df.height * bits) / 8.0
        # Dictionary size estimate
        avg_val_bytes = 24.0 if s.dtype == pl.String else 8.0
        dict_bytes = n_uniq * avg_val_bytes
        total_bytes += (data_bytes + dict_bytes) * 1.5
    return round(total_bytes / (1024.0 * 1024.0), 4)


def export_marketplace_semantic_tables(
    settings: MarketplaceSettings | None = None,
    *,
    console: Console | None = None,
) -> dict[str, Any]:
    """Export 10 conformed dim/fact Parquets to `data/gold/marketplace/semantic/` with 0-drift audit."""
    cfg = settings or MarketplaceSettings.from_env()
    out = console or Console()
    sem_dir = cfg.gold_dir / "semantic"
    sem_dir.mkdir(parents=True, exist_ok=True)

    out.print("  [cyan]Exporting 10 lean Gold semantic tables for Power BI (PBIP/TMDL)...[/]")
    con = open_marketplace_duckdb(cfg, db_path=cfg.warehouse_db_path)

    # 1. Conformed Dimensions
    dim_month = pl.DataFrame(
        {
            "month_key": list(MERREC_MONTHS),
            "month_label": ["2023-05", "2023-06", "2023-07", "2023-08", "2023-09", "2023-10"],
            "month_ordinal": list(range(1, 7)),
        }
    )
    dim_stratum = pl.DataFrame(
        {
            "stratum_key": [s.name for s in MERREC_STRATA],
            "stratum_label": ["Early [0..550K]", "Mid [29.00M..29.55M]", "Late [56.50M..57.05M]"],
            "user_id_min": [s.user_id_min for s in MERREC_STRATA],
            "user_id_max": [s.user_id_max for s in MERREC_STRATA],
        }
    )

    attr_ch_raw = pl.read_parquet(cfg.gold_dir / "p3_m4_attribution_channels.parquet")
    dim_channel = attr_ch_raw.select(
        pl.col("channel_name").alias("channel_key"),
        pl.col("channel_rank").cast(pl.Int64),
        pl.col("owen_union"),
    )

    # 2. Gold Facts from marketplace.duckdb (P3-M2) + Gold Parquets (P3-M3, P3-M4)
    fact_bitemporal = con.execute(
        """
        SELECT
            order_id,
            user_id,
            stratum AS stratum_key,
            CAST(month AS VARCHAR) AS month_key,
            CAST(stime AS DATE) AS order_date,
            product_id,
            c0_name,
            shipper_name,
            observed_gmv_cents,
            bitemporal_initial_mkt_cents,
            bitemporal_restated_mkt_cents,
            naive_latest_price_cents,
            naive_vs_initial_drift_cents,
            restatement_delta_cents
        FROM gold.fact_buy_comp_bitemporal
        """
    ).pl()

    fact_ledger = con.execute(
        """
        SELECT
            ledger_entry_id,
            order_id,
            journal_type,
            CAST(month AS VARCHAR) AS month_key,
            stratum AS stratum_key,
            CAST(valid_time AS DATE) AS valid_date,
            account_code,
            entry_side,
            amount_cents,
            currency
        FROM gold.fact_settlement_ledger
        """
    ).pl()

    fact_rollups = con.execute(
        """
        SELECT
            month_key,
            stratum AS stratum_key,
            c0_name,
            grouping_id,
            total_events,
            buy_comp_events,
            buy_comp_gmv_cents
        FROM gold.fact_marketplace_rollups
        WHERE grouping_id = 0
        """
    ).pl()
    con.close()

    fact_hawkes = pl.read_parquet(cfg.gold_dir / "p3_m3_hawkes_user_scores.parquet").rename(
        {"stratum": "stratum_key"}
    )
    fact_benford = pl.read_parquet(cfg.gold_dir / "p3_m3_benford_forensics.parquet")
    fact_attr_channels = attr_ch_raw.rename({"channel_name": "channel_key"})
    fact_roas_sens = pl.read_parquet(cfg.gold_dir / "p3_m4_roas_sensitivity.parquet")

    # 3. Lean Forensics Benchmarks & 10-Gate Triage Tables (verbatim from JSON audits)
    m3_audit = json.loads(
        (cfg.audits_dir / "p3_m3_forensics_audit.json").read_text(encoding="utf-8")
    )
    lsh_naive_pct = round(
        m3_audit["minhash_lsh"]["naive_exact_baseline"]["duplicate_items_pct"] / 100.0, 4
    )
    lsh_sota_pct = round(
        m3_audit["minhash_lsh"]["sota_minhash_lsh"]["items_with_lsh_match_pct"] / 100.0, 4
    )
    splink_tot = int(m3_audit["splink_real_catalog_linkage"]["total_buy_comp_items"])
    splink_exact_c = int(m3_audit["splink_real_catalog_linkage"]["naive_exact_title_clusters"])
    splink_naive_comp = round((splink_tot - splink_exact_c) / splink_tot, 4)
    splink_sota_comp = round(
        m3_audit["splink_real_catalog_linkage"]["catalog_compression_pct"] / 100.0, 4
    )
    splink_id = m3_audit["splink_controlled_identity_benchmark"]
    hawkes_toy = m3_audit["toy_proofs"]["hawkes_bot_toy"]
    motif_toy = m3_audit["toy_proofs"]["temporal_motif_toy"]

    fact_forensics_benchmarks = pl.DataFrame(
        {
            "benchmark_key": [
                "lsh_near_dup_match_rate",
                "splink_catalog_compression",
                "splink_identity_f1",
                "hawkes_vs_poisson_auc",
                "temporal_motif_precision",
            ],
            "benchmark_label": [
                "MinHash LSH Match Rate (225K)",
                "Splink Catalog Compression (31K)",
                "Splink Identity F1 [Calibrated Sim]",
                "Hawkes vs. Poisson AUC [Calibrated Sim]",
                "Temporal Motif Precision [Calibrated Sim]",
            ],
            "epistemic_tag": [
                "[Empirical Fact]",
                "[Empirical Fact]",
                "[Calibrated Simulation]",
                "[Calibrated Simulation]",
                "[Calibrated Simulation]",
            ],
            "naive_method": [
                "Exact Title Hash",
                "Exact Title Cluster",
                "Levenshtein Threshold",
                "Poisson Rate Baseline",
                "Static Undirected 4-Cycle",
            ],
            "sota_method": [
                "MinHash LSH (64-perm)",
                "Splink 5.0 EM (p>=0.85)",
                "Splink 5.0 Fellegi-Sunter",
                "Ogata Hawkes MLE (O(N))",
                "Causal Temporal 4-Cycle",
            ],
            "naive_value": [
                lsh_naive_pct,
                splink_naive_comp,
                float(splink_id["naive_levenshtein"]["f1"]),
                float(hawkes_toy["synthetic_benchmark_poisson_auc"]),
                float(motif_toy["naive_static_precision"]),
            ],
            "sota_value": [
                lsh_sota_pct,
                splink_sota_comp,
                float(splink_id["splink_em_fellegi_sunter"]["f1"]),
                float(hawkes_toy["synthetic_benchmark_hawkes_auc"]),
                float(motif_toy["temporal_precision"]),
            ],
            "lift_summary": [
                f"+{m3_audit['minhash_lsh']['sota_minhash_lsh']['additional_items_caught_beyond_exact']:,} items beyond exact",
                f"+{m3_audit['splink_real_catalog_linkage']['additional_merges_beyond_exact']:,} merges beyond exact",
                f"+{splink_id['splink_em_fellegi_sunter']['f1_lift_vs_naive_levenshtein']:.4f} F1 vs Levenshtein",
                f"{m3_audit['hawkes_bot_scoring']['hawkes_burst_flagged_users']} tail burst accounts isolated",
                f"{m3_audit['benford_and_temporal_motifs']['real_merrec_bipartite_temporal_motifs']['bipartite_4cycle_motifs']} real 1h 4-cycles found",
            ],
        }
    )

    m5_triage_path = cfg.audits_dir / "p3_m5_bi_triage_audit.json"
    if m5_triage_path.is_file():
        m5_gates = json.loads(m5_triage_path.read_text(encoding="utf-8"))["incident_triage"][
            "gates"
        ]
    else:
        from omnichannel.marketplace.bi_qa.tmdl_and_triage import run_pillar3_incident_triage

        m5_gates = run_pillar3_incident_triage(cfg)["gates"]

    fact_incident_triage_gates = pl.DataFrame(
        {
            "gate_ordinal": list(range(1, len(m5_gates) + 1)),
            "gate_id": [g["gate_id"] for g in m5_gates],
            "module_name": [g["module"] for g in m5_gates],
            "status_label": ["PASS" if g["passed"] else "FAIL" for g in m5_gates],
            "passed_flag": [1 if g["passed"] else 0 for g in m5_gates],
            "status_hex": ["#15803D" if g["passed"] else "#B91C1C" for g in m5_gates],
            "evidence": [g["evidence"] for g in m5_gates],
        }
    )

    tables: dict[str, pl.DataFrame] = {
        "dim_month": dim_month,
        "dim_stratum": dim_stratum,
        "dim_channel": dim_channel,
        "fact_buy_comp_bitemporal": fact_bitemporal,
        "fact_settlement_ledger": fact_ledger,
        "fact_marketplace_rollups": fact_rollups,
        "fact_hawkes_user_scores": fact_hawkes,
        "fact_benford_forensics": fact_benford,
        "fact_attribution_channels": fact_attr_channels,
        "fact_roas_sensitivity": fact_roas_sens,
        "fact_forensics_benchmarks": fact_forensics_benchmarks,
        "fact_incident_triage_gates": fact_incident_triage_gates,
    }

    table_stats: list[dict[str, Any]] = []
    total_vertipaq_mb = 0.0
    total_parquet_mb = 0.0

    for name, df in tables.items():
        dest = sem_dir / f"{name}.parquet"
        df.write_parquet(dest, compression="zstd")
        pq_mb = round(dest.stat().st_size / (1024.0 * 1024.0), 4)
        vp_mb = _estimate_vertipaq_mb(df)
        total_vertipaq_mb += vp_mb
        total_parquet_mb += pq_mb
        table_stats.append(
            {
                "table": name,
                "rows": df.height,
                "columns": len(df.columns),
                "parquet_mb": pq_mb,
                "est_vertipaq_mb": vp_mb,
            }
        )

    # Exact INT64 conservation check on exported semantic tables (0 cent drift!)
    exp_gmv_cents = int(fact_bitemporal["observed_gmv_cents"].sum())
    exp_debits = int(fact_ledger.filter(pl.col("entry_side") == "DEBIT")["amount_cents"].sum())
    exp_credits = int(fact_ledger.filter(pl.col("entry_side") == "CREDIT")["amount_cents"].sum())
    ledger_drift_cents = exp_debits - exp_credits
    if ledger_drift_cents != 0:
        raise AssertionError(f"Exported semantic ledger imbalance: {ledger_drift_cents} cents")

    return {
        "semantic_dir": str(sem_dir),
        "table_count": len(tables),
        "total_parquet_mb": round(total_parquet_mb, 3),
        "est_total_vertipaq_mb": round(total_vertipaq_mb, 3),
        "vertipaq_under_350mb_gate": total_vertipaq_mb < 350.0,
        "exported_buy_comp_gmv_cents": exp_gmv_cents,
        "exported_ledger_debits_cents": exp_debits,
        "exported_ledger_credits_cents": exp_credits,
        "exported_ledger_drift_cents": ledger_drift_cents,
        "tables": table_stats,
    }


def resolve_semantic_table_paths(settings: MarketplaceSettings) -> dict[str, Path]:
    """Return expected Parquet paths for all 10 semantic tables."""
    sem_dir = settings.gold_dir / "semantic"
    names = [
        "dim_month",
        "dim_stratum",
        "dim_channel",
        "fact_buy_comp_bitemporal",
        "fact_settlement_ledger",
        "fact_marketplace_rollups",
        "fact_hawkes_user_scores",
        "fact_benford_forensics",
        "fact_attribution_channels",
        "fact_roas_sensitivity",
        "fact_forensics_benchmarks",
        "fact_incident_triage_gates",
    ]
    return {n: sem_dir / f"{n}.parquet" for n in names}
