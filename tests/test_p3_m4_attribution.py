"""Pillar 3 Module 4 (`P3-M4`) unit tests: CTMC generator/expm, asymptotic DTMC limit, Shapley & Owen axioms."""

from __future__ import annotations

import numpy as np

from omnichannel.marketplace.attribution.markov_ctmc import (
    fit_ctmc_from_counts_and_dwell,
    fit_dtmc_from_counts,
    run_markov_ctmc_toy_proof,
)
from omnichannel.marketplace.attribution.shapley_owen import (
    build_subset_characteristic_function,
    compute_exact_shapley_and_owen,
)


def test_p3_m4_markov_ctmc_20_journey_toy_proof_and_asymptotic_dtmc_limit() -> None:
    res = run_markov_ctmc_toy_proof()
    assert res.total_journeys == 20
    assert res.total_conversions == 12
    # Naive Last-Click completely blinds itself to Upper-Funnel Awareness (0% credit!)
    assert res.last_click_aware_share == 0.0
    # Both DTMC and CTMC credit CH_AWARE substantially for opening 6/12 converting journeys
    assert res.dtmc_aware_share > 0.25
    assert res.ctmc_24h_aware_share > 0.35
    # Timeless DTMC treats CH_FAST and CH_SLOW identically (ratio ~ 1.0), whereas
    # Continuous-Time Markov at tau=24h strongly rewards fast-converting CH_FAST over 96h CH_SLOW!
    assert abs(res.dtmc_fast_vs_slow_ratio - 1.0) < 0.05
    assert res.ctmc_24h_fast_vs_slow_ratio > 2.5
    # Fundamental theorem: as tau -> infinity, CTMC converges asymptotically to DTMC!
    assert res.ctmc_inf_matches_dtmc_max_diff < 1e-4


def test_p3_m4_ctmc_and_dtmc_exact_conservation_and_row_invariants() -> None:
    channels = ["A", "B"]
    trans = np.array(
        [
            [0.0, 60.0, 40.0, 0.0, 0.0],  # START
            [0.0, 0.0, 20.0, 25.0, 15.0],  # A
            [0.0, 5.0, 0.0, 30.0, 25.0],  # B
            [0.0, 0.0, 0.0, 0.0, 0.0],  # CONV
            [0.0, 0.0, 0.0, 0.0, 0.0],  # NULL
        ],
        dtype=np.float64,
    )
    hold = np.array([10.0, 120.0, 240.0], dtype=np.float64)

    dtmc = fit_dtmc_from_counts(channels, trans, total_conversions=55.0)
    ctmc = fit_ctmc_from_counts_and_dwell(
        channels, trans, hold, total_conversions=55.0, horizon_hours=24.0
    )

    assert dtmc.max_row_sum_error < 1e-12
    assert ctmc.max_row_sum_error < 1e-12
    assert dtmc.conservation_error < 1e-9
    assert ctmc.conservation_error < 1e-9
    assert abs(sum(dtmc.shares.values()) - 1.0) < 1e-6
    assert abs(sum(ctmc.shares.values()) - 1.0) < 1e-6


def test_p3_m4_shapley_and_owen_exact_axioms_efficiency_symmetry_null_player() -> None:
    # 4-player coalitional game:
    #   - A and B are symmetric complementary players (v({A})=10, v({B})=10, v({A,B})=30)
    #   - C is a synergistic partner (v({C})=5, adds +15 with A or B)
    #   - D is a strict NULL PLAYER (adds 0 to EVERY coalition!)
    channels = ["A", "B", "C", "D"]
    subset_convs = {
        0b0001: 10.0,  # {A}
        0b0010: 10.0,  # {B}
        0b0100: 5.0,  # {C}
        0b0011: 10.0,  # synergy {A, B} -> v({A,B}) = 30
        0b0101: 15.0,  # synergy {A, C}
        0b0110: 15.0,  # synergy {B, C}
        0b0111: 20.0,  # 3-way synergy {A, B, C}
    }
    v = build_subset_characteristic_function(subset_convs, k=4)
    unions = {"Core": ["A", "B"], "Support": ["C", "D"]}

    res = compute_exact_shapley_and_owen(channels, v, unions, mc_permutations=20_000, seed=99)

    # 1. Exact Efficiency Axiom (sum == v(N) = 85.0 to < 1e-10)
    assert res.grand_coalition_value == 85.0
    assert res.shapley_efficiency_error < 1e-10
    assert res.owen_efficiency_error < 1e-10

    # 2. Exact Null-Player Axiom (D must receive exactly 0.0 under BOTH Shapley and Owen!)
    assert abs(res.shapley_values["D"]) < 1e-10
    assert abs(res.owen_values["D"]) < 1e-10

    # 3. Exact Symmetry Axiom (symmetric players A and B must receive identical values!)
    assert abs(res.shapley_values["A"] - res.shapley_values["B"]) < 1e-10
    assert abs(res.owen_values["A"] - res.owen_values["B"]) < 1e-10

    # 4. Monte Carlo 20,000-perm check agrees closely with exact Shapley
    assert res.mc_max_abs_diff_vs_exact_shapley < 0.01
