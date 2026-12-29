"""Pillar 2 Module 4 (`P2-M4`) tests:
1. Erlang-C vs. Erlang-X mathematical invariants (overload stability, monotonicity in servers,
   exact Little's Law identity `P(abandon) = theta * E[L_q] / lam`, limiting match as theta -> 0).
2. Modified Offered Load (MOL) wave carry-over physics.
3. 12-hour non-stationary wave HiGHS MILP toy proof (SOTA Erlang-X MILP beats Flat & PSA Erlang-C
   strictly Out-of-Time with OPTIMAL HiGHS status).
4. 20-courier unrounded Empirical Bayes Beta-Binomial MMLE toy proof (verifying unrounded
   float64 `alpha_0_raw`/`beta_0_raw` posterior math and positive OOT MSE lift vs. Naive MLE).
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from omnichannel.fulfillment.staffing.empirical_bayes_sla import (
    BetaBinomialPrior,
    compute_eb_posteriors,
    run_eb_20_courier_toy_proof,
)
from omnichannel.fulfillment.staffing.erlang_x import (
    compute_modified_offered_load,
    erlang_c_metrics,
    erlang_x_metrics,
)
from omnichannel.fulfillment.staffing.milp_shift_scheduling import run_staffing_toy_proof


def test_erlang_x_mathematical_invariants_and_overload_stability() -> None:
    # 1. Overload regime (lam=30, mu=2, s=10 => rho=1.5 >= 1):
    #    Erlang-C explodes (unstable, wait=inf); Erlang-X stays strictly ergodic & finite!
    ec_over = erlang_c_metrics(lam=30.0, mu=2.0, servers=10, sla_target_hr=2.0)
    ex_over = erlang_x_metrics(lam=30.0, mu=2.0, theta=0.5, servers=10, sla_target_hr=2.0)
    assert ec_over.stable is False
    assert np.isinf(ec_over.expected_wait_hr)
    assert ex_over.stable is True
    assert np.isfinite(ex_over.expected_wait_hr)
    assert 0.0 < ex_over.prob_abandon_timeout < 1.0
    # Exact Little's Law identity: P(abandon) == theta * E[L_q] / lam
    assert ex_over.prob_abandon_timeout == pytest.approx(
        0.5 * ex_over.expected_queue_len / 30.0, rel=1e-9
    )

    # 2. Strict monotonicity in server count s: adding servers never increases SLA breaches
    breaches = [
        erlang_x_metrics(lam=25.0, mu=2.0, theta=0.5, servers=s, sla_target_hr=2.0).prob_sla_breach
        for s in range(5, 25)
    ]
    for prev_b, next_b in itertools.pairwise(breaches):
        assert next_b <= prev_b + 1e-12

    # 3. Limiting behavior: as theta -> 1e-4 under stable load (rho < 1), Erlang-X approaches Erlang-C
    ec_sub = erlang_c_metrics(lam=14.0, mu=2.0, servers=10, sla_target_hr=2.0)
    ex_tiny = erlang_x_metrics(lam=14.0, mu=2.0, theta=1e-4, servers=10, sla_target_hr=2.0)
    assert ex_tiny.prob_wait == pytest.approx(ec_sub.prob_wait, abs=1e-3)


def test_modified_offered_load_carries_wave_into_following_hour() -> None:
    # Pure spike at hour 0 (`100` orders), zero arrivals afterward; with mu=1.0 (1hr avg service),
    # hour 1 must retain positive carry-over offered load (whereas PSA sees 0)!
    arr = np.array([100.0, 0.0, 0.0, 0.0], dtype=np.float64)
    mol = compute_modified_offered_load(arr, mu=1.0)
    assert mol[0] < 100.0  # Smooths instantaneous spike over finite service duration
    assert mol[1] > 20.0  # Significant real carry-over into hour 1
    assert mol[2] > 0.0
    assert mol[1] > mol[2] > mol[3]


def test_12_hour_nonstationary_highs_milp_toy_proof() -> None:
    """Prove Flat Erlang-C crashes on SLA, while SOTA Erlang-X MILP beats PSA Erlang-C on cost."""
    res = run_staffing_toy_proof()
    flat = res["stationary_flat_erlang_c"]
    psa = res["psa_erlang_c_shifts"]
    sota = res["sota_erlang_x_milp"]

    assert sota["status"] == "OPTIMAL"
    # Stationary Flat Erlang-C suffers severe morning-wave SLA failure (< 75%)
    assert flat["realized_sla_attainment_pct"] < 75.0
    # SOTA Erlang-X MILP achieves high Out-of-Time SLA (>= 93%) AND strictly beats PSA Erlang-C on cost
    assert sota["realized_sla_attainment_pct"] >= 93.0
    assert sota["total_cost"] < psa["total_cost"]


def test_empirical_bayes_unrounded_posterior_and_20_courier_toy_proof() -> None:
    """Verify unrounded float64 `(alpha_0_raw, beta_0_raw)` precision & positive OOT MSE lift."""
    # Exact check that unrounded alpha_0_raw & beta_0_raw are used without integer/2-dec rounding
    prior = BetaBinomialPrior(
        alpha_0_raw=1.23456789,
        beta_0_raw=54.32109876,
        prior_mean=1.23456789 / (1.23456789 + 54.32109876),
        prior_strength=1.23456789 + 54.32109876,
        converged=True,
    )
    post_mean, ci_lo, ci_hi = compute_eb_posteriors(np.array([5.0]), np.array([1.0]), prior)
    expected_exact = (1.0 + 1.23456789) / (5.0 + 1.23456789 + 54.32109876)
    assert float(post_mean[0]) == pytest.approx(expected_exact, rel=1e-12)
    assert float(ci_lo[0]) < float(post_mean[0]) < float(ci_hi[0])

    # 20-courier toy proof: EB must beat Naive MLE on OOT unweighted MSE & low-volume MSE
    toy = run_eb_20_courier_toy_proof(seed=42)
    assert toy["prior_mmle"]["mmle_converged"] is True
    assert toy["oot_unweighted_mse"]["empirical_bayes"] < toy["oot_unweighted_mse"]["naive_mle"]
    assert toy["oot_low_volume_stratum"]["eb_vs_naive_mse_lift_pct"] > 50.0
