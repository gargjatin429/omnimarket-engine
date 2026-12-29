"""Unrounded Empirical Bayes Beta-Binomial MMLE Shrinkage for Noisy Courier & H3 SLA Breach Rates.

Fits hierarchical Beta(alpha_0, beta_0) priors via exact marginal maximum likelihood (MMLE)
strictly on historical `LaDe-P` data (`0501-0930`), keeping `(alpha_0_raw, beta_0_raw)` strictly
UNROUNDED (`float64` full precision) throughout all posterior mean & 90% credible-interval math.
Evaluates strictly Out-of-Time on October (`1001-1031`) realized SLA breach rates!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import betaln
from scipy.stats import beta as beta_dist


@dataclass(frozen=True, slots=True)
class BetaBinomialPrior:
    alpha_0_raw: float  # Kept strictly unrounded (float64) during posterior math
    beta_0_raw: float  # Kept strictly unrounded (float64) during posterior math
    prior_mean: float
    prior_strength: float
    converged: bool


def fit_beta_binomial_mmle(
    n_trials: np.ndarray,
    k_events: np.ndarray,
) -> BetaBinomialPrior:
    """Estimate `(alpha_0_raw, beta_0_raw)` by exact Beta-Binomial marginal MLE in float64."""
    n = np.asarray(n_trials, dtype=np.float64)
    k = np.asarray(k_events, dtype=np.float64)
    mask = n > 0
    n = n[mask]
    k = k[mask]

    p_bar = float(np.clip(np.sum(k) / max(1.0, float(np.sum(n))), 1e-5, 1.0 - 1e-5))
    # Method-of-moments initializer (robust even under low overdispersion)
    p_hat = k / n
    emp_var = float(np.var(p_hat))
    mean_inv_n = float(np.mean(1.0 / n))
    denom = max(1e-6, emp_var - p_bar * (1.0 - p_bar) * mean_inv_n)
    m_init = float(np.clip(p_bar * (1.0 - p_bar) / denom, 2.0, 500.0))
    a_init = max(1e-3, p_bar * m_init)
    b_init = max(1e-3, (1.0 - p_bar) * m_init)

    def _neg_loglik(params: np.ndarray) -> float:
        a = math.exp(float(params[0]))
        b = math.exp(float(params[1]))
        ll = float(np.sum(betaln(k + a, n - k + b) - betaln(a, b)))
        return -ll

    res = minimize(
        _neg_loglik,
        x0=np.array([math.log(a_init), math.log(b_init)], dtype=np.float64),
        method="L-BFGS-B",
        bounds=[(-8.0, 10.0), (-8.0, 12.0)],
    )

    if res.success and np.all(np.isfinite(res.x)):
        alpha_raw = math.exp(float(res.x[0]))
        beta_raw = math.exp(float(res.x[1]))
        converged = True
    else:
        alpha_raw = a_init
        beta_raw = b_init
        converged = False

    strength = alpha_raw + beta_raw
    return BetaBinomialPrior(
        alpha_0_raw=alpha_raw,
        beta_0_raw=beta_raw,
        prior_mean=alpha_raw / strength,
        prior_strength=strength,
        converged=converged,
    )


def compute_eb_posteriors(
    n_train: np.ndarray,
    k_train: np.ndarray,
    prior: BetaBinomialPrior,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact unrounded posterior mean & 90% credible interval `[p05, p95]`."""
    n = np.asarray(n_train, dtype=np.float64)
    k = np.asarray(k_train, dtype=np.float64)
    # Strictly use unrounded float64 alpha_0_raw and beta_0_raw!
    a_post = k + prior.alpha_0_raw
    b_post = (n - k) + prior.beta_0_raw
    post_mean = a_post / (a_post + b_post)
    ci_lo = beta_dist.ppf(0.05, a_post, b_post)
    ci_hi = beta_dist.ppf(0.95, a_post, b_post)
    return post_mean, ci_lo, ci_hi


def evaluate_eb_shrinkage_out_of_time(
    df: pl.DataFrame,
    *,
    entity_col: str,
    low_vol_threshold: int = 20,
) -> tuple[dict[str, Any], pl.DataFrame]:
    """Fit Beta-Binomial MMLE on `n_train, k_train` and evaluate strictly on `n_oct, k_oct`.

    Expects `df` with columns `[entity_col, 'n_train', 'k_train', 'n_oct', 'k_oct']` where
    `n_train > 0`. Entities with `n_oct > 0` form the strict Out-of-Time evaluation cohort.
    """
    n_tr = df["n_train"].to_numpy().astype(np.float64)
    k_tr = df["k_train"].to_numpy().astype(np.float64)
    n_oct = df["n_oct"].to_numpy().astype(np.float64)
    k_oct = df["k_oct"].to_numpy().astype(np.float64)

    prior = fit_beta_binomial_mmle(n_tr, k_tr)
    eb_mean, eb_lo, eb_hi = compute_eb_posteriors(n_tr, k_tr, prior)
    naive_mle = k_tr / np.maximum(1.0, n_tr)
    global_mean = float(np.sum(k_tr) / max(1.0, float(np.sum(n_tr))))

    scored_df = df.with_columns(
        pl.Series("naive_mle_rate", naive_mle),
        pl.Series("eb_posterior_rate", eb_mean),
        pl.Series("eb_ci90_low", eb_lo),
        pl.Series("eb_ci90_high", eb_hi),
        pl.Series("shrinkage_weight", prior.prior_strength / (n_tr + prior.prior_strength)),
    )

    # Strict Out-of-Time October evaluation on entities active in BOTH Train and Oct
    oot_mask = n_oct > 0
    y_oct = k_oct[oot_mask] / n_oct[oot_mask]
    w_oct = n_oct[oot_mask]
    p_naive = naive_mle[oot_mask]
    p_eb = eb_mean[oot_mask]
    p_glob = np.full_like(y_oct, global_mean)

    mse_naive = float(np.mean((p_naive - y_oct) ** 2))
    mse_eb = float(np.mean((p_eb - y_oct) ** 2))
    mse_glob = float(np.mean((p_glob - y_oct) ** 2))

    # Order-weighted October MSE (weighting by actual October volume)
    wmse_naive = float(np.average((p_naive - y_oct) ** 2, weights=w_oct))
    wmse_eb = float(np.average((p_eb - y_oct) ** 2, weights=w_oct))

    # Low-volume stratum (n_train <= low_vol_threshold) where naive MLE explodes!
    low_mask = oot_mask & (n_tr <= low_vol_threshold)
    if int(np.sum(low_mask)) > 0:
        y_low = k_oct[low_mask] / n_oct[low_mask]
        low_mse_naive = float(np.mean((naive_mle[low_mask] - y_low) ** 2))
        low_mse_eb = float(np.mean((eb_mean[low_mask] - y_low) ** 2))
        low_mse_lift_pct = (
            round((1.0 - low_mse_eb / low_mse_naive) * 100.0, 2) if low_mse_naive > 0 else 0.0
        )
    else:
        low_mse_naive = 0.0
        low_mse_eb = 0.0
        low_mse_lift_pct = 0.0

    # Order-level October Brier score: mean over all Oct orders of (p_hat - 1_breach)^2
    # Exact algebraic decomposition: sum_i [ k_i*(1 - p_i)^2 + (n_i - k_i)*p_i^2 ] / sum_i n_i
    total_oct_orders = float(np.sum(w_oct))
    brier_naive = float(
        np.sum(k_oct[oot_mask] * (1.0 - p_naive) ** 2 + (w_oct - k_oct[oot_mask]) * p_naive**2)
        / max(1.0, total_oct_orders)
    )
    brier_eb = float(
        np.sum(k_oct[oot_mask] * (1.0 - p_eb) ** 2 + (w_oct - k_oct[oot_mask]) * p_eb**2)
        / max(1.0, total_oct_orders)
    )

    metrics = {
        "entity_level": entity_col,
        "train_entities": int(df.height),
        "oot_evaluated_entities": int(np.sum(oot_mask)),
        "oot_total_oct_orders": round(total_oct_orders),
        "prior_mmle": {
            "alpha_0_raw": prior.alpha_0_raw,
            "beta_0_raw": prior.beta_0_raw,
            "prior_mean_pct": round(prior.prior_mean * 100.0, 4),
            "effective_prior_strength_orders": round(prior.prior_strength, 2),
            "mmle_converged": prior.converged,
        },
        "oot_unweighted_mse": {
            "naive_mle": round(mse_naive, 8),
            "global_mean": round(mse_glob, 8),
            "empirical_bayes": round(mse_eb, 8),
            "eb_vs_naive_mse_lift_pct": round((1.0 - mse_eb / mse_naive) * 100.0, 2)
            if mse_naive > 0
            else 0.0,
        },
        "oot_order_weighted_mse": {
            "naive_mle": round(wmse_naive, 8),
            "empirical_bayes": round(wmse_eb, 8),
            "eb_vs_naive_wmse_lift_pct": round((1.0 - wmse_eb / wmse_naive) * 100.0, 2)
            if wmse_naive > 0
            else 0.0,
        },
        "oot_low_volume_stratum": {
            "threshold_n_train_le": low_vol_threshold,
            "n_entities": int(np.sum(low_mask)),
            "naive_mle_mse": round(low_mse_naive, 8),
            "empirical_bayes_mse": round(low_mse_eb, 8),
            "eb_vs_naive_mse_lift_pct": low_mse_lift_pct,
        },
        "oot_order_brier_score": {
            "naive_mle": round(brier_naive, 8),
            "empirical_bayes": round(brier_eb, 8),
            "eb_vs_naive_brier_lift_pct": round((1.0 - brier_eb / brier_naive) * 100.0, 4)
            if brier_naive > 0
            else 0.0,
        },
    }
    return metrics, scored_df


def run_eb_20_courier_toy_proof(seed: int = 42) -> dict[str, Any]:
    """20-courier Beta-Binomial toy proof showing severe Naive MLE noise on low-volume couriers."""
    rng = np.random.default_rng(seed)
    true_p = rng.beta(1.8, 88.2, size=20)  # True mean = 2.0%, realistic courier heterogeneity
    # 10 low-volume couriers (n=3..8) + 10 high-volume couriers (n=150..400)
    n_train = np.concatenate([rng.integers(3, 9, size=10), rng.integers(150, 401, size=10)])
    k_train = rng.binomial(n_train, true_p)
    n_oct = np.full(20, 200, dtype=np.int64)
    k_oct = rng.binomial(n_oct, true_p)

    toy_df = pl.DataFrame(
        {
            "courier_key": [f"c_{i:02d}" for i in range(20)],
            "n_train": n_train,
            "k_train": k_train,
            "n_oct": n_oct,
            "k_oct": k_oct,
        }
    )
    metrics, _ = evaluate_eb_shrinkage_out_of_time(
        toy_df, entity_col="courier_key", low_vol_threshold=20
    )
    return metrics
