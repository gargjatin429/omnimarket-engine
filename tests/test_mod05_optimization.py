"""Module 5 (Layer 5C) offline CI-safe unit tests & hand-verifiable toy proofs.

Covers:
1. Hand-verifiable 4-store HiGHS MILP perishable allocation toy proof (integer pack sizes,
   binary dispatch skipping unprofitable micro-drops, strict DC supply cap, beats Naive Proportional).
2. 20-store Empirical Bayes Beta-Binomial shrinkage toy proof (shrinks noisy `n=5` stores toward
   prior while preserving `n=400` stores, beats Naive MLE on true-rate MSE).
3. 10,000-trial Scrambled Sobol QMC margin risk bands & PRNG vs. Sobol variance convergence proof.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from omnichannel.optimization.empirical_bayes import score_empirical_bayes_shrinkage
from omnichannel.optimization.milp_allocation import (
    PerishableEconomics,
    run_multi_store_milp_allocation,
)
from omnichannel.optimization.sobol_qmc import run_sobol_qmc_margin_risk


def test_toy_4_store_highs_milp_vs_naive_proportional() -> None:
    """Hand-verifiable 4-store cohort where MILP skips an unprofitable micro-drop and beats Naive."""
    econ = PerishableEconomics(
        unit_price=12.0,
        gross_margin_pct=0.35,  # unit margin = $4.20, COGS = $7.80
        spoilage_disposal_cost=0.60,  # overage = $8.40
        stockout_goodwill_penalty=1.80,  # underage = $6.00
        fixed_drop_cost=2.50,  # fixed drop cost makes a tiny 0.25-unit store unprofitable!
        pack_size=0.50,
        supply_tightness_ratio=0.85,
    )

    # Store 10: tiny demand (0.65) -> Naive Proportional ships 1 pack (0.50) paying $2.50 drop cost
    # for at most $2.10 gross margin (net loss!), whereas HiGHS MILP skips Store 10 (`z=0`) and
    # shifts that scarce pack to high-demand Store 13!
    toy_df = pl.DataFrame(
        {
            "city_id": [1, 1, 1, 1],
            "store_id": [10, 11, 12, 13],
            "product_id": [101, 101, 101, 101],
            "dt": ["2024-06-26"] * 4,
            "y_reconciled": [0.65, 4.0, 5.0, 6.0],
            "mapie_pi90_lo": [0.20, 3.0, 3.5, 4.5],
            "mapie_pi90_hi": [1.00, 5.5, 7.0, 8.5],
            "realized_demand": [0.50, 4.2, 5.3, 6.2],
        }
    )

    alloc_df, summary = run_multi_store_milp_allocation(toy_df, econ=econ)
    assert summary["cohorts_solved"] == 1
    assert summary["highs_optimal_cohorts"] == 1
    assert summary["budget_constraint_violations"] == 0

    # Check exact integer pack increments (`q % pack_size == 0`) & DC budget compliance
    milp_q = alloc_df["milp_allocated_qty"].to_numpy()
    milp_z = alloc_df["milp_dispatched"].to_numpy()
    budget = sum([0.65, 4.0, 5.0, 6.0]) * econ.supply_tightness_ratio
    assert float(milp_q.sum()) <= budget + 1e-9
    np.testing.assert_allclose(
        milp_q / econ.pack_size, np.round(milp_q / econ.pack_size), atol=1e-9
    )

    # HiGHS MILP MUST skip Store 10 (`z=0, q=0`) because its fixed drop cost exceeds max margin!
    row_s10 = alloc_df.filter(pl.col("store_id") == 10).row(0, named=True)
    assert row_s10["milp_dispatched"] == 0
    assert row_s10["milp_allocated_qty"] == 0.0
    assert int(milp_z.sum()) == 3

    # Realized margin of HiGHS MILP strictly beats Naive Proportional
    assert (
        summary["highs_milp"]["realized_contribution_margin_sim_usd"]
        > summary["naive_proportional"]["realized_contribution_margin_sim_usd"]
    )


def test_toy_20_store_empirical_bayes_shrinkage_beats_naive_mle() -> None:
    """20-store Beta-Binomial proof: shrinks noisy `n=5` stores heavily and beats Naive MLE."""
    rng = np.random.default_rng(42)
    true_rates = rng.beta(8.0, 12.0, size=20)  # true mean = 0.40
    n_obs = np.array([5] * 10 + [400] * 10, dtype=np.int64)
    k_obs = rng.binomial(n_obs, true_rates)

    train_df = pl.DataFrame(
        {
            "store_id": list(range(1, 21)),
            "n_days": n_obs,
            "k_stockout_days": k_obs,
        }
    )
    eval_k = rng.binomial(np.full(20, 100), true_rates)
    eval_df = pl.DataFrame(
        {
            "store_id": list(range(1, 21)),
            "n_days": [100] * 20,
            "k_stockout_days": eval_k,
        }
    )

    scored, summary = score_empirical_bayes_shrinkage(
        train_df,
        entity_cols=["store_id"],
        eval_counts_df=eval_df,
        chronic_threshold=0.55,
    )
    assert scored.height == 20
    # Valid 95% Bayesian Credible Interval ordering
    assert bool((scored["eb_ci95_low"] <= scored["eb_posterior_mean"]).all())
    assert bool((scored["eb_posterior_mean"] <= scored["eb_ci95_high"]).all())

    # Low-n (`n=5`) stores receive MUCH stronger shrinkage weight than high-n (`n=400`) stores!
    low_n_shrink = float(scored.filter(pl.col("n_days") == 5)["shrinkage_weight"].mean())
    high_n_shrink = float(scored.filter(pl.col("n_days") == 400)["shrinkage_weight"].mean())
    assert low_n_shrink > high_n_shrink * 5.0

    # Empirical Bayes strictly beats Naive MLE on true latent rates MSE (Stein's Paradox!)
    scored_sorted = scored.sort("store_id")
    mse_mle = float(np.mean((scored_sorted["naive_mle_rate"].to_numpy() - true_rates) ** 2))
    mse_eb = float(np.mean((scored_sorted["eb_posterior_mean"].to_numpy() - true_rates) ** 2))
    assert mse_eb < mse_mle
    assert summary["prior"]["prior_mean"] == pytest.approx(0.40, abs=0.12)


def test_sobol_qmc_16k_risk_bands_and_variance_convergence_proof() -> None:
    """Verify 16,384 (2^14) Sobol QMC risk ordering and >5x variance reduction vs. Pseudo-Random MC."""
    econ = PerishableEconomics()
    d = 6
    city_df = pl.DataFrame(
        {
            "city_id": list(range(d)),
            "naive_alloc_qty": [1000.0, 1200.0, 900.0, 1500.0, 800.0, 1100.0],
            "naive_dispatches": [500, 600, 450, 700, 400, 550],
            "milp_alloc_qty": [980.0, 1180.0, 880.0, 1480.0, 780.0, 1080.0],
            "milp_dispatches": [350, 420, 310, 500, 280, 390],
            "expected_demand": [1100.0, 1300.0, 1000.0, 1600.0, 900.0, 1200.0],
            "demand_cv": [0.15, 0.18, 0.12, 0.16, 0.20, 0.14],
        }
    )
    corr = np.full((d, d), 0.35, dtype=np.float64)
    np.fill_diagonal(corr, 1.0)

    res = run_sobol_qmc_margin_risk(
        city_df,
        corr,
        econ,
        n_trials=16_384,
        convergence_replicates=16,
        seed=42,
    )
    rb = res["highs_milp_risk_bands"]
    assert res["n_trials"] == 16_384
    assert (
        rb["cvar95_expected_shortfall_sim_usd"]
        <= rb["p05_var95_sim_usd"]
        <= rb["p10_sim_usd"]
        <= rb["p50_median_sim_usd"]
        <= rb["p90_sim_usd"]
        <= rb["p95_sim_usd"]
    )
    assert res["prob_milp_beats_naive_pct"] > 50.0

    conv = res["convergence_proof"]
    assert conv["sobol_beats_prng_variance"] is True
    assert conv["variance_reduction_at_8192"] > 5.0
    assert conv["sobol_loglog_convergence_rate"] > conv["prng_loglog_convergence_rate"]
