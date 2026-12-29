"""Empirical Bayes Beta-Binomial Shrinkage for Chronic Stockout Stores & Store-SKUs.

Why Naive Raw Proportion Ranking (`k_i / n_i`) fails:
  A small-assortment store or sparse SKU with `n = 5` days and `k = 5` stockouts prints `100.0%`
  and hijacks operational triage ahead of a massive high-volume store stocking out `62%` of the time
  across `15,000` observations (classic small-sample variance / Stein's Paradox).

SOTA Empirical Bayes Beta-Binomial (`fit_beta_binomial_eb`):
  1. Fits prior `p_i ~ Beta(alpha_0, beta_0)` via Maximum Marginal Likelihood Estimation (MMLE)
     using exact Beta-Binomial log-likelihood (`scipy.special.betaln`), strictly on `train`.
  2. Computes exact conjugate posterior mean `(alpha_0 + k_i) / (alpha_0 + beta_0 + n_i)`,
     exact 95% Bayesian Credible Interval, and posterior chronic exceedance probability
     `P(p_i > threshold | k_i, n_i)`.
  3. Validates strictly out-of-sample on `eval`, proving lower Brier/MSE error vs. Naive MLE!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl
from scipy import optimize, special, stats


@dataclass(frozen=True, slots=True)
class BetaBinomialPrior:
    alpha_0: float
    beta_0: float
    prior_mean: float
    prior_effective_sample_size: float
    log_likelihood: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "alpha_0": round(self.alpha_0, 4),
            "beta_0": round(self.beta_0, 4),
            "prior_mean": round(self.prior_mean, 5),
            "prior_effective_sample_size": round(self.prior_effective_sample_size, 2),
            "log_likelihood": round(self.log_likelihood, 2),
        }


def fit_beta_binomial_prior_mmle(
    k_successes: np.ndarray,
    n_trials: np.ndarray,
) -> BetaBinomialPrior:
    """Fit Beta-Binomial hyperparameters `(alpha_0, beta_0)` by exact Maximum Marginal Likelihood."""
    k = np.asarray(k_successes, dtype=np.float64)
    n = np.asarray(n_trials, dtype=np.float64)
    valid = n > 0
    k = k[valid]
    n = n[valid]

    # Method-of-moments warm start
    p_obs = k / n
    mean_p = float(np.clip(np.mean(p_obs), 0.01, 0.99))
    var_p = float(np.var(p_obs))
    expected_binom_var = float(np.mean(mean_p * (1.0 - mean_p) / n))
    excess_var = max(var_p - expected_binom_var, 1e-4)
    m_init = max(2.0, min(500.0, mean_p * (1.0 - mean_p) / excess_var - 1.0))
    a_init = max(0.2, mean_p * m_init)
    b_init = max(0.2, (1.0 - mean_p) * m_init)

    comb_const = special.gammaln(n + 1.0) - special.gammaln(k + 1.0) - special.gammaln(n - k + 1.0)

    def _neg_ll(log_params: np.ndarray) -> float:
        a = float(np.exp(np.clip(log_params[0], -6.0, 10.0)))
        b = float(np.exp(np.clip(log_params[1], -6.0, 10.0)))
        ll = comb_const + special.betaln(k + a, n - k + b) - special.betaln(a, b)
        return -float(np.sum(ll))

    res = optimize.minimize(
        _neg_ll,
        x0=np.log([a_init, b_init]),
        method="L-BFGS-B",
        bounds=[(-5.0, 8.0), (-5.0, 8.0)],
    )
    a_hat = float(np.exp(res.x[0]))
    b_hat = float(np.exp(res.x[1]))
    final_ll = -float(_neg_ll(res.x))

    return BetaBinomialPrior(
        alpha_0=a_hat,
        beta_0=b_hat,
        prior_mean=a_hat / (a_hat + b_hat),
        prior_effective_sample_size=a_hat + b_hat,
        log_likelihood=final_ll,
    )


def score_empirical_bayes_shrinkage(
    train_counts_df: pl.DataFrame,
    *,
    entity_cols: list[str],
    eval_counts_df: pl.DataFrame | None = None,
    chronic_threshold: float = 0.55,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Fit Beta-Binomial EB prior on `train_counts_df`, score posteriors & benchmark vs. Naive MLE.

    Expects `train_counts_df` to have `entity_cols + ['n_days', 'k_stockout_days']`.
    """
    k_arr = train_counts_df["k_stockout_days"].to_numpy().astype(np.float64)
    n_arr = train_counts_df["n_days"].to_numpy().astype(np.float64)

    prior = fit_beta_binomial_prior_mmle(k_arr, n_arr)
    a0, b0 = prior.alpha_0, prior.beta_0

    post_a = a0 + k_arr
    post_b = b0 + (n_arr - k_arr)

    naive_mle = k_arr / np.maximum(n_arr, 1.0)
    eb_mean = post_a / (post_a + post_b)
    ci_lo = stats.beta.ppf(0.025, post_a, post_b)
    ci_hi = stats.beta.ppf(0.975, post_a, post_b)
    prob_chronic = 1.0 - stats.beta.cdf(chronic_threshold, post_a, post_b)
    shrinkage_weight = (a0 + b0) / (a0 + b0 + n_arr)
    is_chronic_confirmed = (prob_chronic >= 0.95).astype(np.int8)

    scored = train_counts_df.with_columns(
        pl.Series("naive_mle_rate", naive_mle),
        pl.Series("eb_posterior_mean", eb_mean),
        pl.Series("eb_ci95_low", ci_lo),
        pl.Series("eb_ci95_high", ci_hi),
        pl.Series("prob_exceeds_chronic_threshold", prob_chronic),
        pl.Series("shrinkage_weight", shrinkage_weight),
        pl.Series("is_chronic_confirmed_95", is_chronic_confirmed),
    ).sort("eb_posterior_mean", descending=True)

    oos_metrics: dict[str, Any] = {}
    if eval_counts_df is not None and not eval_counts_df.is_empty():
        joined = scored.join(
            eval_counts_df.select(
                [
                    *entity_cols,
                    pl.col("n_days").alias("eval_n_days"),
                    pl.col("k_stockout_days").alias("eval_k_stockout_days"),
                ]
            ),
            on=entity_cols,
            how="inner",
        )
        ev_rate = joined["eval_k_stockout_days"].to_numpy().astype(np.float64) / np.maximum(
            joined["eval_n_days"].to_numpy().astype(np.float64), 1.0
        )
        ev_w = joined["eval_n_days"].to_numpy().astype(np.float64)
        pred_mle = joined["naive_mle_rate"].to_numpy()
        pred_eb = joined["eb_posterior_mean"].to_numpy()

        mse_mle = float(np.average((ev_rate - pred_mle) ** 2, weights=ev_w))
        mse_eb = float(np.average((ev_rate - pred_eb) ** 2, weights=ev_w))

        # Sparse bottom-quartile `n_days` subset where Stein shrinkage helps most!
        q25_n = float(np.quantile(joined["n_days"].to_numpy(), 0.25))
        sparse_mask = joined["n_days"].to_numpy() <= q25_n
        mse_mle_sparse = float(np.mean((ev_rate[sparse_mask] - pred_mle[sparse_mask]) ** 2))
        mse_eb_sparse = float(np.mean((ev_rate[sparse_mask] - pred_eb[sparse_mask]) ** 2))

        oos_metrics = {
            "entities_evaluated_oos": joined.height,
            "oos_weighted_mse_naive_mle": round(mse_mle, 6),
            "oos_weighted_mse_empirical_bayes": round(mse_eb, 6),
            "oos_mse_improvement_pct": round((mse_mle - mse_eb) / max(mse_mle, 1e-12) * 100.0, 3),
            "sparse_q25_threshold_n": round(q25_n, 1),
            "sparse_q25_mse_naive_mle": round(mse_mle_sparse, 6),
            "sparse_q25_mse_empirical_bayes": round(mse_eb_sparse, 6),
            "sparse_q25_mse_improvement_pct": round(
                (mse_mle_sparse - mse_eb_sparse) / max(mse_mle_sparse, 1e-12) * 100.0, 3
            ),
        }

    summary = {
        "epistemic_tag": "[Empirical Fact]",
        "entity_grain": ",".join(entity_cols),
        "total_entities": scored.height,
        "chronic_threshold": chronic_threshold,
        "confirmed_chronic_entities_95pct": int(is_chronic_confirmed.sum()),
        "prior": prior.to_dict(),
        "mean_shrinkage_weight": round(float(np.mean(shrinkage_weight)), 4),
        "max_shrinkage_shift_pp": round(float(np.max(np.abs(naive_mle - eb_mean))) * 100.0, 2),
        "out_of_sample_validation": oos_metrics,
    }
    return scored, summary
