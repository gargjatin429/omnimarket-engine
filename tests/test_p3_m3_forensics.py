"""Pillar 3 Module 3 (`P3-M3`) unit tests: MinHash LSH, Splink 5 EM, Hawkes gradient/MLE, Benford & Motifs."""

from __future__ import annotations

import numpy as np

from omnichannel.marketplace.forensics.benford_and_motifs import (
    compute_nigrini_benford_suite,
    run_temporal_motif_toy_proof,
)
from omnichannel.marketplace.forensics.hawkes_bots import (
    hawkes_nll_and_grad_logparams,
    run_hawkes_toy_proof_and_synthetic_benchmark,
)
from omnichannel.marketplace.forensics.minhash_lsh import run_minhash_lsh_toy_proof
from omnichannel.marketplace.forensics.splink_linkage import run_splink_toy_proof


def test_p3_m3_minhash_lsh_20_row_toy_proof() -> None:
    res = run_minhash_lsh_toy_proof()
    assert res.total_listings == 20
    assert res.true_duplicate_pairs == 8
    assert res.true_near_dup_pairs == 4
    # Naive exact misses 100% of near-duplicate typos/word-swaps
    assert res.naive_exact_pairs_found == 4
    assert res.naive_near_dup_recall == 0.0
    # 128-perm MinHash LSH recovers all near-duplicates with high precision
    assert res.lsh_near_dup_recall == 1.0
    assert res.lsh_precision >= 0.90


def test_p3_m3_splink_em_20_record_toy_proof() -> None:
    res = run_splink_toy_proof()
    assert res.total_records == 20
    assert res.true_match_pairs == 10
    # Splink 5.0 EM Fellegi-Sunter outperforms Naive Exact on fragmented noisy records
    assert res.splink_em_f1 > res.naive_exact_f1
    assert res.splink_em_precision >= 0.90
    assert res.splink_em_f1 >= 0.85


def test_p3_m3_hawkes_analytical_gradient_matches_finite_difference() -> None:
    times = np.array([0.0, 0.3, 0.5, 0.8, 3.2, 3.4, 3.7, 9.0, 15.0], dtype=np.float64)
    horizon = 20.0
    theta = np.array([-1.2, 0.4, -0.3], dtype=np.float64)
    _, analytic_grad = hawkes_nll_and_grad_logparams(theta, times, horizon)

    eps = 1e-6
    fd_grad = np.zeros_like(theta)
    for k in range(3):
        p = theta.copy()
        m = theta.copy()
        p[k] += eps
        m[k] -= eps
        fp, _ = hawkes_nll_and_grad_logparams(p, times, horizon)
        fm, _ = hawkes_nll_and_grad_logparams(m, times, horizon)
        fd_grad[k] = (fp - fm) / (2.0 * eps)

    np.testing.assert_allclose(analytic_grad, fd_grad, rtol=1e-4, atol=1e-5)


def test_p3_m3_hawkes_20_event_toy_proof_and_rate_matched_auc() -> None:
    res = run_hawkes_toy_proof_and_synthetic_benchmark()
    assert res.n_events == 20
    # Identical Naive Poisson rate on both sequences -> Naive rate cannot distinguish!
    assert res.poisson_seq_naive_rate == res.burst_seq_naive_rate == 0.20
    # Hawkes branching ratio cleanly separates bursty cascade from steady human pacing
    assert res.burst_seq_branching_ratio >= 0.65
    assert res.poisson_seq_branching_ratio < 0.20
    assert res.burst_seq_llr_stat >= 20.0
    # On 60 rate-matched synthetic sequences, Hawkes dominates Naive Poisson AUC (~0.50)
    assert res.synthetic_benchmark_hawkes_auc >= 0.90
    assert res.synthetic_benchmark_hawkes_auc > res.synthetic_benchmark_poisson_auc + 0.25


def test_p3_m3_nigrini_benford_lognormal_vs_fixed_quantized() -> None:
    rng = np.random.default_rng(123)
    # True scale-invariant log-uniform data conforms closely to Benford's Law
    benford_vals = np.power(10.0, rng.uniform(0.0, 4.0, size=20_000))
    b_natural = compute_nigrini_benford_suite("natural_log_uniform", benford_vals)
    assert b_natural.first_digit_mad < 0.006
    assert b_natural.first_two_digits_mad < 0.0020

    # Artificially quantized psychological prices ($9.99, $19.99, $24.99, $49.99) violate Benford!
    fake_prices = rng.choice([9.99, 19.99, 24.99, 49.99], size=5_000)
    b_fake = compute_nigrini_benford_suite("psych_quantized", fake_prices)
    assert b_fake.first_two_digits_conformity == "non_conforming"
    assert b_fake.summation_max_bin_pct > 20.0


def test_p3_m3_temporal_graph_motif_20_edge_toy_proof() -> None:
    res = run_temporal_motif_toy_proof()
    assert res.total_edges == 20
    assert res.true_causal_fraud_rings == 2
    # Naive static cycle detection produces 2 false positives (reversed + expired triangles)
    assert res.naive_static_cycles_found == 4
    assert res.naive_static_precision == 0.50
    # Strict causal temporal motif mining achieves 100% precision and 100% recall
    assert res.temporal_causal_cycles_found == 2
    assert res.temporal_precision == 1.0
    assert res.temporal_recall == 1.0
