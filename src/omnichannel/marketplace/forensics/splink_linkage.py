"""Fellegi-Sunter Probabilistic Record Linkage (`splink==5.0.0` on DuckDB) for Pillar 3.

Two strictly separated, epistemically tagged evaluations:
  1. `[Empirical Fact]` Real-Data `merrec` Catalog Entity Resolution across all 31,392 real
     `buy_comp` listings using unsupervised EM Fellegi-Sunter on DuckDB vs. Naive Exact Title.
  2. `[Calibrated Simulation]` Controlled Fragmented-Identity Ground-Truth Benchmark (1,500
     seeded users -> 3,000 noisy cookie/email/name/zip records) comparing Naive Exact vs.
     Naive Levenshtein Fuzzy Join vs. Splink 5.0 Unsupervised EM on Precision, Recall, F1 & Brier.
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import polars as pl
import splink.comparison_library as cl
from rich.console import Console
from splink import DuckDBAPI, Linker, SettingsCreator, block_on

from omnichannel.marketplace.config import MarketplaceSettings, open_marketplace_duckdb
from omnichannel.marketplace.forensics.minhash_lsh import normalize_title

# Keep Splink's verbose SQL logging quiet during pipeline runs
logging.getLogger("splink").setLevel(logging.WARNING)


@dataclass(frozen=True, slots=True)
class SplinkToyProofResult:
    """20-record hand-verifiable toy proof: Naive Exact vs. Naive Levenshtein vs. Splink EM."""

    total_records: int
    true_match_pairs: int
    naive_exact_f1: float
    naive_levenshtein_f1: float
    splink_em_precision: float
    splink_em_recall: float
    splink_em_f1: float


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def _mutate_typo(s: str, rng: random.Random) -> str:
    if len(s) < 4:
        return s
    idx = rng.randint(1, len(s) - 2)
    op = rng.choice(["swap", "drop", "sub"])
    if op == "swap":
        return s[:idx] + s[idx + 1] + s[idx] + s[idx + 2 :]
    if op == "drop":
        return s[:idx] + s[idx + 1 :]
    alt = chr(((ord(s[idx]) - 97 + 1) % 26) + 97) if "a" <= s[idx] <= "z" else "x"
    return s[:idx] + alt + s[idx + 1 :]


def _build_synthetic_fragmented_identities(n_users: int, seed: int = 2023) -> pd.DataFrame:
    """Build deterministic fragmented cross-device identity dataset with known `true_cluster`."""
    rng = random.Random(seed)
    first_names = [
        "james",
        "mary",
        "robert",
        "patricia",
        "john",
        "jennifer",
        "michael",
        "linda",
        "david",
        "elizabeth",
        "william",
        "barbara",
        "richard",
        "susan",
        "joseph",
        "jessica",
        "thomas",
        "sarah",
        "charles",
        "karen",
        "daniel",
        "nancy",
        "matthew",
        "lisa",
        "anthony",
        "betty",
        "mark",
        "margaret",
        "donald",
        "sandra",
        "steven",
        "ashley",
    ]
    last_names = [
        "smith",
        "johnson",
        "williams",
        "brown",
        "jones",
        "garcia",
        "miller",
        "davis",
        "rodriguez",
        "martinez",
        "hernandez",
        "lopez",
        "gonzalez",
        "wilson",
        "anderson",
        "thomas",
        "taylor",
        "moore",
        "jackson",
        "martin",
        "lee",
        "perez",
        "thompson",
        "white",
    ]
    domains = ["gmail.com", "yahoo.com", "outlook.com", "icloud.com", "proton.me"]
    zips = [f"{10000 + i:05d}" for i in range(150)]
    cities = ["newyork", "austin", "seattle", "chicago", "boston", "denver", "miami", "dallas"]

    rows: list[dict[str, Any]] = []
    rec_id = 0
    for u in range(n_users):
        # Independent random draws per attribute (avoids artificial modular correlations)
        fn = rng.choice(first_names)
        ln = rng.choice(last_names)
        zp = rng.choice(zips)
        city = rng.choice(cities)
        dom = rng.choice(domains)
        email = f"{fn}.{ln}{u}@{dom}"
        birth_yr = rng.randint(1960, 2004)

        # Fragment 1 (clean primary web cookie)
        rows.append(
            {
                "unique_id": rec_id,
                "true_cluster": u,
                "first_name": fn,
                "last_name": ln,
                "email_local": email.split("@")[0],
                "zip_code": zp,
                "city": city,
                "birth_year": birth_yr,
            }
        )
        rec_id += 1

        # Fragment 2 (noisy mobile app record: realistic typos, cellular-IP city drift, or null email)
        fn2 = _mutate_typo(fn, rng) if rng.random() < 0.65 else fn
        ln2 = _mutate_typo(ln, rng) if rng.random() < 0.45 else ln
        em2 = (
            None
            if rng.random() < 0.25
            else (
                _mutate_typo(email.split("@")[0], rng)
                if rng.random() < 0.60
                else email.split("@")[0]
            )
        )
        zp2 = zp if rng.random() < 0.90 else f"{10000 + rng.randint(0, 59):05d}"
        city2 = city if rng.random() < 0.92 else cities[(u + 1) % len(cities)]
        by2 = birth_yr if rng.random() < 0.90 else None
        rows.append(
            {
                "unique_id": rec_id,
                "true_cluster": u,
                "first_name": fn2,
                "last_name": ln2,
                "email_local": em2,
                "zip_code": zp2,
                "city": city2,
                "birth_year": by2,
            }
        )
        rec_id += 1
    return pd.DataFrame(rows)


def _pair_metrics(
    pred_pairs: set[tuple[int, int]], true_pairs: set[tuple[int, int]]
) -> tuple[float, float, float]:
    tp = len(pred_pairs & true_pairs)
    prec = tp / max(1, len(pred_pairs))
    rec = tp / max(1, len(true_pairs))
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return round(prec, 4), round(rec, 4), round(f1, 4)


def run_splink_identity_benchmark(
    n_users: int = 1_000,
    seed: int = 2023,
) -> dict[str, Any]:
    """Run controlled fragmented-identity benchmark: Naive Exact vs. Naive Levenshtein vs. Splink 5 EM."""
    df = _build_synthetic_fragmented_identities(n_users=n_users, seed=seed)
    true_pairs: set[tuple[int, int]] = set()
    for _, grp in df.groupby("true_cluster"):
        ids = sorted(grp["unique_id"].tolist())
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                true_pairs.add((ids[i], ids[j]))

    # 1. Naive Deterministic Exact Match on (first_name, last_name, zip_code)
    exact_pairs: set[tuple[int, int]] = set()
    for _, grp in df.groupby(["first_name", "last_name", "zip_code"]):
        ids = sorted(grp["unique_id"].tolist())
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                exact_pairs.add((ids[i], ids[j]))
    ex_p, ex_r, ex_f1 = _pair_metrics(exact_pairs, true_pairs)

    # 2. Naive Levenshtein Fuzzy Join (blocked on zip_code + city, fullname Levenshtein <= 3)
    lev_pairs: set[tuple[int, int]] = set()
    for _, grp in df.groupby(["zip_code", "city"]):
        recs = grp[["unique_id", "first_name", "last_name"]].to_dict("records")
        for i in range(len(recs)):
            n1 = f"{recs[i]['first_name']} {recs[i]['last_name']}"
            for j in range(i + 1, len(recs)):
                n2 = f"{recs[j]['first_name']} {recs[j]['last_name']}"
                if _levenshtein(n1, n2) <= 3:
                    a, b = int(recs[i]["unique_id"]), int(recs[j]["unique_id"])
                    lev_pairs.add((min(a, b), max(a, b)))
    lv_p, lv_r, lv_f1 = _pair_metrics(lev_pairs, true_pairs)

    # 3. SOTA Splink 5.0 Unsupervised Fellegi-Sunter EM on DuckDB
    settings = SettingsCreator(
        link_type="dedupe_only",
        unique_id_column_name="unique_id",
        blocking_rules_to_generate_predictions=[
            block_on("zip_code", "city"),
            block_on("last_name", "birth_year"),
            block_on("email_local"),
        ],
        comparisons=[
            cl.JaroWinklerAtThresholds("first_name", [0.90, 0.75]),
            cl.JaroWinklerAtThresholds("last_name", [0.90, 0.75]),
            cl.JaroWinklerAtThresholds("email_local", [0.92, 0.80]),
            cl.ExactMatch("zip_code"),
            cl.ExactMatch("city"),
            cl.ExactMatch("birth_year"),
        ],
        retain_intermediate_calculation_columns=False,
    )
    con = duckdb.connect(":memory:")
    db_api = DuckDBAPI(con)
    sdf = db_api.register(df)
    linker = Linker(sdf, settings)
    linker.training.estimate_probability_two_random_records_match(
        [block_on("first_name", "last_name", "zip_code")], recall=0.20
    )
    linker.training.estimate_u_using_random_sampling(max_pairs=300_000, seed=seed)
    linker.training.estimate_parameters_using_expectation_maximisation(block_on("zip_code"))
    linker.training.estimate_parameters_using_expectation_maximisation(block_on("birth_year"))
    # Re-anchor global match prior after EM sessions so blocking-rule match density never inflates lambda
    linker.training.estimate_probability_two_random_records_match(
        [block_on("first_name", "last_name", "zip_code")], recall=0.20
    )

    preds_df = linker.inference.predict(threshold_match_probability=0.01).as_pandas_dataframe()
    con.close()

    # Evaluate calibrated Brier score across all scored candidate pairs + F1 at p >= 0.85
    if len(preds_df) > 0:
        cand_pairs = [
            (min(int(lhs), int(rhs)), max(int(lhs), int(rhs)))
            for lhs, rhs in zip(preds_df["unique_id_l"], preds_df["unique_id_r"], strict=False)
        ]
        y_true = np.array([1.0 if p in true_pairs else 0.0 for p in cand_pairs], dtype=np.float64)
        y_prob = preds_df["match_probability"].to_numpy(dtype=np.float64)
        brier = float(np.mean((y_prob - y_true) ** 2))
        splink_pairs = {p for p, pr in zip(cand_pairs, y_prob, strict=False) if pr >= 0.85}
    else:
        brier = 1.0
        splink_pairs = set()

    sp_p, sp_r, sp_f1 = _pair_metrics(splink_pairs, true_pairs)
    return {
        "epistemic_tag": "[Calibrated Simulation]",
        "n_true_users": n_users,
        "n_fragmented_records": len(df),
        "true_match_pairs": len(true_pairs),
        "naive_exact": {"precision": ex_p, "recall": ex_r, "f1": ex_f1, "pairs": len(exact_pairs)},
        "naive_levenshtein": {
            "precision": lv_p,
            "recall": lv_r,
            "f1": lv_f1,
            "pairs": len(lev_pairs),
        },
        "splink_em_fellegi_sunter": {
            "precision": sp_p,
            "recall": sp_r,
            "f1": sp_f1,
            "pairs": len(splink_pairs),
            "brier_calibration_score": round(brier, 6),
            "f1_lift_vs_naive_exact": round(sp_f1 - ex_f1, 4),
            "f1_lift_vs_naive_levenshtein": round(sp_f1 - lv_f1, 4),
        },
    }


def run_splink_toy_proof() -> SplinkToyProofResult:
    """20-record hand-verifiable Splink EM vs. Naive Exact & Naive Levenshtein toy proof."""
    res = run_splink_identity_benchmark(n_users=10, seed=7)
    return SplinkToyProofResult(
        total_records=int(res["n_fragmented_records"]),
        true_match_pairs=int(res["true_match_pairs"]),
        naive_exact_f1=float(res["naive_exact"]["f1"]),
        naive_levenshtein_f1=float(res["naive_levenshtein"]["f1"]),
        splink_em_precision=float(res["splink_em_fellegi_sunter"]["precision"]),
        splink_em_recall=float(res["splink_em_fellegi_sunter"]["recall"]),
        splink_em_f1=float(res["splink_em_fellegi_sunter"]["f1"]),
    )


def run_merrec_splink_catalog_linkage(
    settings: MarketplaceSettings,
    *,
    console: Console | None = None,
) -> dict[str, Any]:
    """Run Splink 5.0 Unsupervised Fellegi-Sunter EM on 100% of real 31,392 `buy_comp` listings."""
    out = console or Console()
    out.print("  [cyan]Splink EM: Linking all 31,392 real merrec buy_comp listings on DuckDB...[/]")

    con = open_marketplace_duckdb(settings)
    merrec_glob = (settings.bronze_dir / "merrec" / "month=*" / "*.parquet").as_posix()
    cat_df = con.execute(
        f"""
        SELECT
            item_id AS unique_id,
            ANY_VALUE(product_id) AS product_id,
            ANY_VALUE(name) AS raw_title,
            ANY_VALUE(brand_id)::BIGINT AS brand_id,
            ANY_VALUE(c2_id)::BIGINT AS c2_id,
            ANY_VALUE(item_condition_id)::BIGINT AS item_condition_id,
            ANY_VALUE(color) AS color,
            ANY_VALUE(size_id)::BIGINT AS size_id,
            CAST(ROUND(LN(GREATEST(ANY_VALUE(price_cents), 100)) * 4) AS BIGINT) AS log_price_bucket,
            ANY_VALUE(price_cents)::BIGINT AS price_cents
        FROM read_parquet('{merrec_glob}')
        WHERE event_id = 'buy_comp'
          AND name IS NOT NULL
        GROUP BY item_id
        ORDER BY item_id
        """
    ).df()
    con.close()

    cat_df["norm_title"] = [normalize_title(t) for t in cat_df["raw_title"].tolist()]
    cat_df["title_prefix_10"] = cat_df["norm_title"].str.slice(0, 10)
    cat_df["first_token"] = cat_df["norm_title"].str.split().str[0].fillna("")
    # Replace empty/unknown brand_id=0 with NULL so Splink does not treat missing brand as a match!
    cat_df["brand_id_clean"] = cat_df["brand_id"].where(cat_df["brand_id"] > 0, None)

    n_items = len(cat_df)
    naive_exact_clusters = int(cat_df["norm_title"].nunique())

    splink_settings = SettingsCreator(
        link_type="dedupe_only",
        unique_id_column_name="unique_id",
        blocking_rules_to_generate_predictions=[
            block_on("c2_id", "brand_id_clean", "first_token"),
            block_on("c2_id", "title_prefix_10"),
        ],
        comparisons=[
            cl.JaroWinklerAtThresholds("norm_title", [0.92, 0.80]),
            cl.ExactMatch("brand_id_clean"),
            cl.ExactMatch("c2_id"),
            cl.ExactMatch("item_condition_id"),
            cl.ExactMatch("color"),
            cl.ExactMatch("log_price_bucket"),
        ],
        retain_intermediate_calculation_columns=False,
    )

    s_con = open_marketplace_duckdb(settings)
    s_api = DuckDBAPI(s_con)
    cat_sdf = s_api.register(cat_df)
    linker = Linker(cat_sdf, splink_settings)
    linker.training.estimate_u_using_random_sampling(max_pairs=500_000, seed=42)
    linker.training.estimate_parameters_using_expectation_maximisation(
        block_on("c2_id", "title_prefix_10")
    )
    linker.training.estimate_parameters_using_expectation_maximisation(
        block_on("c2_id", "brand_id_clean", "first_token")
    )

    preds = linker.inference.predict(threshold_match_probability=0.80)
    clusters = linker.clustering.cluster_pairwise_predictions_at_threshold(
        preds, threshold_match_probability=0.85
    )
    preds_pd = preds.as_pandas_dataframe()
    clusters_pd = clusters.as_pandas_dataframe()
    s_con.close()

    n_canonical_clusters = int(clusters_pd["cluster_id"].nunique())
    n_high_prob_pairs = int((preds_pd["match_probability"] >= 0.85).sum()) if len(preds_pd) else 0
    n_non_exact_linked = (
        int(
            (
                (preds_pd["match_probability"] >= 0.85)
                & (preds_pd["norm_title_l"] != preds_pd["norm_title_r"])
            ).sum()
        )
        if len(preds_pd)
        else 0
    )

    # Save Gold cluster summary for P3-M5 BI
    settings.gold_dir.mkdir(parents=True, exist_ok=True)
    gold_path = settings.gold_dir / "p3_m3_splink_catalog_clusters.parquet"
    pl.from_pandas(
        clusters_pd[["cluster_id", "unique_id", "product_id", "c2_id", "price_cents"]]
    ).write_parquet(gold_path, compression="zstd")

    return {
        "epistemic_tag": "[Empirical Fact]",
        "population": "100% of real merrec buy_comp listings",
        "total_buy_comp_items": n_items,
        "naive_exact_title_clusters": naive_exact_clusters,
        "splink_em_canonical_clusters_p85": n_canonical_clusters,
        "additional_merges_beyond_exact": naive_exact_clusters - n_canonical_clusters,
        "linked_pairs_p_ge_085": n_high_prob_pairs,
        "non_exact_title_pairs_linked_p_ge_085": n_non_exact_linked,
        "catalog_compression_pct": round(100.0 * (1.0 - n_canonical_clusters / max(1, n_items)), 2),
        "gold_clusters_parquet": str(gold_path),
    }
