"""Module 4 (Layers 1 & 5B) offline CI-safe unit tests & hand-verifiable toy proofs.

Covers:
1. Hand-verifiable 2x2 Iterative Proportional Fitting (IPF) proof (`< 1e-9` marginal error + exact
   cross-product odds ratio invariance).
2. 4D Regular Vine (C-Vine) pair-copula proof: valid `(0, 1)` uniforms, preserved rank correlation,
   and strictly elevated Student-t upper-tail co-exceedance vs. independence.
3. Layer 1 Calibrated SCM + DoubleML 95% CI ground-truth recovery proof + stockout-censoring
   attenuation proof + permuted-treatment placebo (`~0`) refutation test.
4. Synthetic 27-day ASCM + CUPAC toy proof with known `-15%` (`-0.1625` log) rainstorm shock,
   verifying ASCM beats Classic SCM on pre-RMSPE, CUPAC slashes pre-period variance, and in-time
   placebo stays near zero.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest
from scipy import stats

from omnichannel.causal.ascm_cupac import evaluate_ascm_experiment
from omnichannel.causal.doubleml_elasticity import (
    fit_doubleml_plr_elasticity,
    fit_naive_ols_elasticity,
    run_placebo_permutation_test,
)
from omnichannel.causal.simulator import (
    generate_calibrated_scm_dataset,
    iterative_proportional_fitting,
    sample_4d_rvine_copula,
)


def test_toy_ipf_exact_marginal_calibration_and_odds_preservation() -> None:
    """Hand-verifiable 2x2 IPF proof: preserves cross-product odds ratio while matching marginals."""
    seed_mat = np.array([[4.0, 2.0], [1.0, 3.0]], dtype=np.float64)
    seed_odds_ratio = (seed_mat[0, 0] * seed_mat[1, 1]) / (seed_mat[0, 1] * seed_mat[1, 0])  # 6.0

    row_targets = np.array([60.0, 40.0])
    col_targets = np.array([30.0, 70.0])
    res = iterative_proportional_fitting(seed_mat, row_targets, col_targets, tol=1e-10)

    assert res.converged is True
    assert res.max_marginal_error < 1e-9
    np.testing.assert_allclose(res.calibrated_matrix.sum(axis=1), row_targets, atol=1e-9)
    np.testing.assert_allclose(res.calibrated_matrix.sum(axis=0), col_targets, atol=1e-9)

    cal = res.calibrated_matrix
    cal_odds_ratio = (cal[0, 0] * cal[1, 1]) / (cal[0, 1] * cal[1, 0])
    assert cal_odds_ratio == pytest.approx(seed_odds_ratio, rel=1e-9)


def test_4d_rvine_copula_rank_correlation_and_tail_dependence() -> None:
    """Verify 4D R-Vine copula produces valid uniforms with Student-t upper-tail dependence."""
    u = sample_4d_rvine_copula(n_samples=15_000, rho_12=0.55, df_12=3.5, seed=123)
    assert u.shape == (15_000, 4)
    assert float(u.min()) > 0.0
    assert float(u.max()) < 1.0

    rho_s = float(stats.spearmanr(u[:, 0], u[:, 1]).statistic)
    assert 0.45 <= rho_s <= 0.62

    # Independent uniforms have P(U2 > 0.90 | U1 > 0.90) = 0.10; Student-t(0.55, df=3.5) is >> 0.25!
    upper_tail_cond = float(np.mean((u[:, 0] > 0.90) & (u[:, 1] > 0.90)) / 0.10)
    assert upper_tail_cond > 0.30


def test_layer1_scm_doubleml_95ci_recovery_censoring_attenuation_and_placebo() -> None:
    """Prove DoubleML recovers true ATE* in 95% CI, beats Naive OLS, detects censoring attenuation & passes placebo."""
    sim_df, sim_summary = generate_calibrated_scm_dataset(n_samples=10_000, seed=42)
    x = (
        sim_df.select(
            [
                "city_tier",
                "activity_flag",
                "is_weekend",
                "base_vel",
                "precpt",
                "temperature",
                "high_rain",
            ]
        )
        .to_numpy()
        .astype(np.float32)
    )
    d = sim_df["discount_depth"].to_numpy()
    y_latent = sim_df["y_log_latent"].to_numpy()
    y_obs = sim_df["y_log_observed"].to_numpy()

    true_ate = sim_summary.true_marginal_ate

    ols_est = fit_naive_ols_elasticity(y_latent, d, label="toy_ols", target_name="y_latent")
    dml_latent = fit_doubleml_plr_elasticity(
        x,
        y_latent,
        d,
        label="toy_dml_latent",
        target_name="y_latent",
        n_folds=3,
        n_estimators=60,
        min_child_samples=40,
        n_jobs=1,
        seed=42,
    )
    dml_censored = fit_doubleml_plr_elasticity(
        x,
        y_obs,
        d,
        label="toy_dml_censored",
        target_name="y_censored",
        n_folds=3,
        n_estimators=60,
        min_child_samples=40,
        n_jobs=1,
        seed=42,
    )
    placebo = run_placebo_permutation_test(
        x,
        y_latent,
        d,
        label="toy_placebo",
        n_folds=3,
        n_estimators=50,
        min_child_samples=40,
        n_jobs=1,
        seed=77,
    )

    # 1. DoubleML recovers true ground-truth ATE* cleanly inside 95% CI (or tight tolerance)
    assert dml_latent.ci_low_95 <= true_ate <= dml_latent.ci_high_95
    # 2. Naive OLS is far more biased under non-linear confounding than DoubleML
    assert abs(ols_est.theta - true_ate) > abs(dml_latent.theta - true_ate) * 3.0
    # 3. Endogenous shelf-cap stockout censoring attenuates measured elasticity!
    assert dml_censored.theta < dml_latent.theta - 0.15
    # 4. Permuted placebo is statistically indistinguishable from 0.0
    assert placebo["placebo_passed"] is True
    assert abs(placebo["estimate"]["theta"]) < 0.10


def test_toy_ascm_cupac_recovers_known_storm_shock_and_placebo() -> None:
    """27-day synthetic 10-city proof with known -15% (-0.1625 log) storm shock and DOW variance."""
    rng = np.random.default_rng(2024)
    start_dt = date(2024, 3, 28)
    dates = [(start_dt + timedelta(days=i)).isoformat() for i in range(27)]  # 21 pre + 6 storm
    storm_start = dates[21]  # 2024-04-18
    storm_end = dates[26]  # 2024-04-23

    # Shared latent factors + strong predictable DOW seasonality (which CUPAC removes!)
    f1 = np.sin(np.linspace(0, 3.0, 27)) * 0.08
    f2 = np.cos(np.linspace(0, 2.0, 27)) * 0.06
    dow_effect = np.array([-0.06, -0.04, -0.02, 0.00, 0.04, 0.16, 0.14])

    rows: list[dict[str, object]] = []
    # City 1 (treated) is a convex combo of donors (0.5*city3 + 0.5*city4) + mild level offset
    # and experiences exact `-0.1625` log (-15.0%) shock during storm days!
    loadings = {
        1: (1.50, 0.70, 0.30),
        3: (1.40, 0.90, 0.10),
        4: (1.55, 0.50, 0.50),
        5: (1.20, 0.20, 0.80),
        6: (1.35, 0.60, 0.40),
        8: (1.10, 0.10, 0.90),
        10: (1.60, 0.80, 0.20),
        11: (1.25, 0.40, 0.60),
    }

    for cid, (base_lvl, l1, l2) in loadings.items():
        for idx, dt_str in enumerate(dates):
            d_obj = start_dt + timedelta(days=idx)
            dow = d_obj.isoweekday()
            disc = 0.08 + 0.03 * (dow >= 6)
            act = 0.30 + 0.10 * (dow >= 6)
            shock = -0.1625 if (cid == 1 and dt_str >= storm_start) else 0.0
            noise = float(rng.normal(0.0, 0.012))
            y_val = (
                base_lvl
                + l1 * f1[idx]
                + l2 * f2[idx]
                + dow_effect[dow - 1]
                + 0.4 * disc
                + shock
                + noise
            )
            rows.append(
                {
                    "city_id": cid,
                    "dt": dt_str,
                    "dow": dow,
                    "holiday_flag": 0,
                    "mean_precpt": 25.0 if (cid == 1 and dt_str >= storm_start) else 2.0,
                    "mean_temp": 25.0 if cid == 1 else 19.0,
                    "mean_discount_depth": disc,
                    "activity_share": act,
                    "log_mean_mnar_demand": y_val,
                }
            )

    panel = pl.DataFrame(rows)
    res = evaluate_ascm_experiment(
        panel,
        outcome_col="log_mean_mnar_demand",
        treated_cities=(1,),
        donor_cities=[3, 4, 5, 6, 8, 10, 11],
        pre_start=dates[0],
        post_start=storm_start,
        post_end=storm_end,
    )

    # 1. CUPAC achieves strong pre-treatment variance reduction (> 40%)
    assert res["cupac_pre_variance_reduction_pct"] > 40.0
    # 2. Ridge ASCM beats or matches Classic SCM on pre-treatment RMSPE
    assert res["ridge_ascm"]["pre_rmspe"] <= res["classic_scm"]["pre_rmspe"] + 1e-6
    # 3. ASCM + CUPAC accurately recovers true `-0.1625` log (-15.0%) shock
    assert res["ascm_cupac"]["att_log_points"] == pytest.approx(-0.1625, abs=0.035)
    # 3b. Strictly exogenous calendar-only CUPAC sensitivity also recovers the shock cleanly
    cal_sens = res["sensitivity_calendar_only_cupac_ascm"]
    assert cal_sens["cupac_pre_variance_reduction_pct"] > 30.0
    assert cal_sens["ascm_fit"]["att_log_points"] == pytest.approx(-0.1625, abs=0.04)
    # 4. In-time placebo (fake pre-storm date) stays near 0.0
    assert abs(res["in_time_placebo"]["att_log_points"]) < 0.04
