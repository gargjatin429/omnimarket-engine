"""Layer 1 Calibrated Causal Simulator: 4D R-Vine Copula + Iterative Proportional Fitting (IPF) + SCM.

Why build a calibrated ground-truth causal simulator before trusting observational DoubleML?
- On real observational retail data, true causal discount elasticity `theta*` is never observed.
- A Structural Causal Model (SCM) calibrated to empirical `FreshRetailNet-50K` marginals (via IPF)
  and non-Gaussian tail dependence (via a 4D Regular Vine pair-copula construction) provides an
  exact ground-truth benchmark where we know `theta_planned*`, `theta_clearance*`, and marginal
  `ATE*` analytically—enabling rigorous proof that:
    1. Naive OLS fails badly under non-linear confounding.
    2. DoubleML on stockout-censored raw sales suffers systematic attenuation bias.
    3. DoubleML on uncensored / recovered latent demand recovers `ATE*` inside its 95% CI.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import polars as pl
from scipy import stats


@dataclass(frozen=True, slots=True)
class IPFResult:
    """Result of Iterative Proportional Fitting (raking) onto target row/column marginals."""

    calibrated_matrix: np.ndarray
    max_marginal_error: float
    iterations: int
    converged: bool


def iterative_proportional_fitting(
    seed_matrix: np.ndarray,
    target_row_sums: np.ndarray,
    target_col_sums: np.ndarray,
    *,
    tol: float = 1e-9,
    max_iter: int = 500,
) -> IPFResult:
    """Calibrate a positive 2D contingency table to exact row & column marginals via IPF (raking).

    Preserves the exact cross-product odds ratios of `seed_matrix` while converging to target
    empirical marginals (`max(|row_sum - target_row|, |col_sum - target_col|) < tol`).
    """
    mat = np.asarray(seed_matrix, dtype=np.float64).copy()
    r_tgt = np.asarray(target_row_sums, dtype=np.float64)
    c_tgt = np.asarray(target_col_sums, dtype=np.float64)

    if np.any(mat < 0):
        raise ValueError("IPF seed matrix must be non-negative.")
    if abs(float(r_tgt.sum()) - float(c_tgt.sum())) > 1e-6 * max(float(r_tgt.sum()), 1.0):
        raise ValueError("Target row sums and column sums must share the same grand total.")

    # Guard against exact zeros blocking scaling while keeping structure intact
    mat = np.maximum(mat, 1e-12)
    err = float("inf")
    iters = 0

    for it in range(1, max_iter + 1):
        iters = it
        row_sums = mat.sum(axis=1, keepdims=True)
        mat *= np.where(row_sums > 0, r_tgt[:, None] / row_sums, 0.0)

        col_sums = mat.sum(axis=0, keepdims=True)
        mat *= np.where(col_sums > 0, c_tgt[None, :] / col_sums, 0.0)

        row_err = float(np.max(np.abs(mat.sum(axis=1) - r_tgt)))
        col_err = float(np.max(np.abs(mat.sum(axis=0) - c_tgt)))
        err = max(row_err, col_err)
        if err <= tol:
            return IPFResult(
                calibrated_matrix=mat,
                max_marginal_error=err,
                iterations=iters,
                converged=True,
            )

    return IPFResult(
        calibrated_matrix=mat,
        max_marginal_error=err,
        iterations=iters,
        converged=err <= tol,
    )


def _student_t_h_inv(w: np.ndarray, v: np.ndarray, rho: float, df: float) -> np.ndarray:
    """Inverse conditional CDF `h^{-1}(w | v)` for bivariate Student-t copula (exact tail dependence)."""
    w_c = np.clip(w, 1e-7, 1.0 - 1e-7)
    v_c = np.clip(v, 1e-7, 1.0 - 1e-7)
    t_v = stats.t.ppf(v_c, df=df)
    t_w = stats.t.ppf(w_c, df=df + 1.0)
    scale = np.sqrt(((df + t_v * t_v) * (1.0 - rho * rho)) / (df + 1.0))
    t_u = rho * t_v + scale * t_w
    return np.clip(stats.t.cdf(t_u, df=df), 1e-7, 1.0 - 1e-7)


def _student_t_h(u: np.ndarray, v: np.ndarray, rho: float, df: float) -> np.ndarray:
    """Conditional CDF `h(u | v) = P(U <= u | V = v)` for bivariate Student-t copula."""
    u_c = np.clip(u, 1e-7, 1.0 - 1e-7)
    v_c = np.clip(v, 1e-7, 1.0 - 1e-7)
    t_u = stats.t.ppf(u_c, df=df)
    t_v = stats.t.ppf(v_c, df=df)
    scale = np.sqrt(((df + t_v * t_v) * (1.0 - rho * rho)) / (df + 1.0))
    arg = (t_u - rho * t_v) / np.maximum(scale, 1e-9)
    return np.clip(stats.t.cdf(arg, df=df + 1.0), 1e-7, 1.0 - 1e-7)


def _clayton_h_inv(w: np.ndarray, v: np.ndarray, theta: float) -> np.ndarray:
    """Inverse conditional CDF `h^{-1}(w | v)` for bivariate Clayton copula (lower-tail dependence)."""
    if theta <= 1e-4:
        return np.clip(w, 1e-7, 1.0 - 1e-7)
    w_c = np.clip(w, 1e-7, 1.0 - 1e-7)
    v_c = np.clip(v, 1e-7, 1.0 - 1e-7)
    term = np.power(w_c, -theta / (1.0 + theta)) - 1.0
    u = np.power(np.maximum(np.power(v_c, -theta) * term + 1.0, 1e-12), -1.0 / theta)
    return np.clip(u, 1e-7, 1.0 - 1e-7)


def _gaussian_h_inv(w: np.ndarray, v: np.ndarray, rho: float) -> np.ndarray:
    """Inverse conditional CDF `h^{-1}(w | v)` for bivariate Gaussian pair copula."""
    w_c = np.clip(w, 1e-7, 1.0 - 1e-7)
    v_c = np.clip(v, 1e-7, 1.0 - 1e-7)
    z_v = stats.norm.ppf(v_c)
    z_w = stats.norm.ppf(w_c)
    z_u = rho * z_v + np.sqrt(max(1.0 - rho * rho, 1e-9)) * z_w
    return np.clip(stats.norm.cdf(z_u), 1e-7, 1.0 - 1e-7)


def _gaussian_h(u: np.ndarray, v: np.ndarray, rho: float) -> np.ndarray:
    """Conditional CDF `h(u | v)` for bivariate Gaussian pair copula."""
    u_c = np.clip(u, 1e-7, 1.0 - 1e-7)
    v_c = np.clip(v, 1e-7, 1.0 - 1e-7)
    z_u = stats.norm.ppf(u_c)
    z_v = stats.norm.ppf(v_c)
    arg = (z_u - rho * z_v) / np.sqrt(max(1.0 - rho * rho, 1e-9))
    return np.clip(stats.norm.cdf(arg), 1e-7, 1.0 - 1e-7)


def sample_4d_rvine_copula(
    n_samples: int,
    *,
    rho_12: float = 0.45,
    df_12: float = 4.0,
    clayton_theta_13: float = 1.2,
    rho_14: float = -0.35,
    rho_23_given_1: float = 0.30,
    rho_24_given_1: float = 0.25,
    rho_34_given_12: float = -0.20,
    seed: int = 42,
) -> np.ndarray:
    """Sample `n_samples x 4` uniform copula draws from a 4D Regular Vine (C-Vine) pair-copula model.

    Vine Structure (3 trees, 6 pair copulas — Rosenblatt inverse transform):
      - Tree 1 (root node U1 = baseline velocity):
          * C_{1,2}: Student-t(rho_12, df_12) — symmetric heavy tail dependence (e.g., storm spikes)
          * C_{1,3}: Clayton(theta_13)        — lower-tail dependence (slow SKU co-movement)
          * C_{1,4}: Gaussian(rho_14)         — baseline correlation with promo propensity
      - Tree 2 (conditioned on U1):
          * C_{2,3|1}: Student-t(rho_23_given_1, df=6)
          * C_{2,4|1}: Gaussian(rho_24_given_1)
      - Tree 3 (conditioned on U1, U2):
          * C_{3,4|12}: Gaussian(rho_34_given_12)
    """
    rng = np.random.default_rng(seed)
    w = rng.uniform(1e-6, 1.0 - 1e-6, size=(n_samples, 4))

    # U1 directly from independent uniform W1
    u1 = w[:, 0]

    # U2 = h^{-1}_{2|1}(W2 | U1) via Student-t copula
    u2 = _student_t_h_inv(w[:, 1], u1, rho=rho_12, df=df_12)
    v2_given_1 = _student_t_h(u2, u1, rho=rho_12, df=df_12)

    # U3 via Tree 2 (C_{2,3|1}) then Tree 1 (Clayton C_{1,3})
    v3_given_1 = _student_t_h_inv(w[:, 2], v2_given_1, rho=rho_23_given_1, df=6.0)
    u3 = _clayton_h_inv(v3_given_1, u1, theta=clayton_theta_13)

    # U4 via Tree 3 (C_{3,4|12}), Tree 2 (C_{2,4|1}), then Tree 1 (C_{1,4})
    v3_given_12 = _student_t_h(v3_given_1, v2_given_1, rho=rho_23_given_1, df=6.0)
    v4_given_12 = _gaussian_h_inv(w[:, 3], v3_given_12, rho=rho_34_given_12)
    v4_given_1 = _gaussian_h_inv(v4_given_12, v2_given_1, rho=rho_24_given_1)
    u4 = _gaussian_h_inv(v4_given_1, u1, rho=rho_14)

    return np.column_stack([u1, u2, u3, u4])


@dataclass(frozen=True, slots=True)
class CalibratedSCMSummary:
    """Ground-truth parameters and calibration quality of the Layer 1 Causal Simulator."""

    n_rows: int
    ipf_max_marginal_error: float
    ipf_iterations: int
    rvine_spearman_u1_u2: float
    rvine_upper_tail_co_exceedance_90: float
    true_theta_planned: float
    true_theta_clearance: float
    true_theta_rain_interaction: float
    true_marginal_ate: float
    simulated_stockout_rate: float
    simulated_planned_share: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def generate_calibrated_scm_dataset(
    n_samples: int = 40_000,
    *,
    true_theta_planned: float = 1.80,
    true_theta_clearance: float = 1.15,
    true_theta_rain_interaction: float = 0.25,
    target_planned_share: float = 0.36,
    target_city_shares: tuple[float, float, float] = (0.25, 0.45, 0.30),
    seed: int = 2025,
) -> tuple[pl.DataFrame, CalibratedSCMSummary]:
    """Generate a calibrated R-Vine + IPF + SCM retail dataset with exact ground-truth ATE/CATE.

    Features realistic:
      1. 4D R-Vine copula continuous covariates (heavy-tailed weather & velocity dependence).
      2. IPF-calibrated discrete `(city_tier x activity_flag)` joint counts matching target marginals.
      3. Strong non-linear treatment confounding `D = m0(X) + v` so Naive OLS is severely biased.
      4. Heterogeneous CATE `theta*(X)` varying by `activity_flag` and heavy rainfall.
      5. Endogenous shelf inventory cap causing MNAR stockout censoring (`y_obs <= y_true_latent`)
         preferentially on deep-discount surge days!
    """
    rng = np.random.default_rng(seed)

    # 1. Calibrate discrete `(3 city tiers x 2 activity flags)` table via IPF
    seed_joint = np.array(
        [
            [0.62, 0.38],
            [0.68, 0.32],
            [0.60, 0.40],
        ],
        dtype=np.float64,
    )
    row_targets = np.array(target_city_shares, dtype=np.float64) * n_samples
    col_targets = np.array([1.0 - target_planned_share, target_planned_share]) * n_samples
    ipf = iterative_proportional_fitting(seed_joint, row_targets, col_targets)
    probs = ipf.calibrated_matrix / float(ipf.calibrated_matrix.sum())

    cell_indices = rng.choice(6, size=n_samples, p=probs.ravel())
    city_tier = (cell_indices // 2).astype(np.int64)
    activity_flag = (cell_indices % 2).astype(np.int64)

    # 2. Sample 4D R-Vine copula uniforms (u1=base_vel, u2=precpt, u3=temp, u4=promo_latent)
    u = sample_4d_rvine_copula(n_samples, seed=seed)
    base_vel = stats.norm.ppf(u[:, 0])  # standard normal latent store-SKU popularity
    precpt = stats.gamma.ppf(u[:, 1], a=1.5, scale=4.0)  # right-skewed rainfall
    temperature = 14.0 + 14.0 * u[:, 2]  # 14C..28C
    promo_shock = stats.norm.ppf(u[:, 3])
    is_weekend = rng.binomial(1, 2.0 / 7.0, size=n_samples).astype(np.int64)
    high_rain = (precpt > np.quantile(precpt, 0.80)).astype(np.float64)

    # 3. Non-linear confounded treatment `discount_depth` (0.0 .. 0.55)
    # High-velocity & warm-weather SKUs receive systematically different discounts (non-linear!)
    propensity_mean = (
        0.05
        + 0.14 * activity_flag
        + 0.04 * np.tanh(base_vel)
        + 0.03 * np.sin((temperature - 14.0) / 4.0)
        + 0.025 * (base_vel**2 - 1.0) * 0.25
        + 0.02 * is_weekend
    )
    # Exogenous pricing variation `v` independent of outcome error `eps`
    v_exog = 0.06 * promo_shock + rng.normal(0.0, 0.04, size=n_samples)
    discount_depth = np.clip(propensity_mean + v_exog, 0.0, 0.55)

    # 4. Structural Causal Model for True Latent Demand `log1p(D*)`
    # Strong non-linear confounding `g0(X)` sharing `base_vel`, `temperature`, `activity_flag`
    g0_x = (
        0.95
        + 0.55 * base_vel
        + 0.22 * np.tanh(base_vel)
        + 0.18 * (base_vel**2 - 1.0) * 0.35
        + 0.15 * np.sin((temperature - 14.0) / 4.0)
        + 0.12 * is_weekend
        - 0.015 * np.minimum(precpt, 30.0)
        + 0.10 * (city_tier == 2).astype(np.float64)
        + 0.08 * activity_flag
    )
    theta_i = (
        true_theta_planned * activity_flag
        + true_theta_clearance * (1.0 - activity_flag)
        + true_theta_rain_interaction * high_rain
    )
    eps = rng.normal(0.0, 0.35, size=n_samples)
    y_log_latent = np.maximum(0.0, g0_x + theta_i * discount_depth + eps)
    latent_units = np.expm1(y_log_latent)

    # 5. Endogenous shelf inventory cap (causes MNAR stockout censoring on promo surge days!)
    # Shelf stock is planned using baseline g0(X), NOT fully anticipating deep-promo surges!
    shelf_cap = np.expm1(g0_x + 0.28 + rng.normal(0.0, 0.22, size=n_samples))
    observed_units = np.minimum(latent_units, np.maximum(shelf_cap, 0.05))
    is_stockout = (latent_units > shelf_cap).astype(np.int64)
    y_log_observed = np.log1p(observed_units)

    spearman_12 = float(stats.spearmanr(u[:, 0], u[:, 1]).statistic)
    upper_tail_90 = float(np.mean((u[:, 0] > 0.90) & (u[:, 1] > 0.90)) / 0.10)

    df = pl.DataFrame(
        {
            "city_tier": city_tier,
            "activity_flag": activity_flag,
            "is_weekend": is_weekend,
            "base_vel": base_vel,
            "precpt": precpt,
            "temperature": temperature,
            "high_rain": high_rain,
            "discount_depth": discount_depth,
            "true_theta_i": theta_i,
            "latent_units": latent_units,
            "observed_units": observed_units,
            "y_log_latent": y_log_latent,
            "y_log_observed": y_log_observed,
            "is_stockout": is_stockout,
        }
    )

    summary = CalibratedSCMSummary(
        n_rows=n_samples,
        ipf_max_marginal_error=float(ipf.max_marginal_error),
        ipf_iterations=ipf.iterations,
        rvine_spearman_u1_u2=round(spearman_12, 4),
        rvine_upper_tail_co_exceedance_90=round(upper_tail_90, 4),
        true_theta_planned=true_theta_planned,
        true_theta_clearance=true_theta_clearance,
        true_theta_rain_interaction=true_theta_rain_interaction,
        true_marginal_ate=round(float(np.mean(theta_i)), 6),
        simulated_stockout_rate=round(float(np.mean(is_stockout)), 4),
        simulated_planned_share=round(float(np.mean(activity_flag)), 4),
    )
    return df, summary
