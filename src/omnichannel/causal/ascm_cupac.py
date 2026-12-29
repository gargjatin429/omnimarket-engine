"""Augmented Synthetic Control Method (ASCM) + CUPAC on the April 18-23 Southern Rainstorm Shock.

Honors Module 0's empirical donor-pool hygiene discovery:
  - Southern subtropical rainstorm cities (`city_id` in `{1, 7, 9, 13}`, precip `19.25-26.72`,
    temp `24.6-25.8C`) AND `city_id = 2` (`21.36` precip, `25.4C`) were ALL hit by the April 18-23
    2024 storm!
  - All 13 remaining cities (`{0, 3, 4, 5, 6, 8, 10, 11, 12, 14, 15, 16, 17}`) stayed cool & dry
    (`0.41-6.03` precip, `18.8-20.6C`).
  - Compares Naive 14-city contaminated donor pool (including `city_id = 2`) vs. Clean 13-city dry
    donor pool (excluding `city_id = 2`) AND tests both 4-city (`{1,7,9,13}`) and 5-city
    (`{1,2,7,9,13}`) treated definitions!

Estimators benchmarked side-by-side:
  1. Naive Difference-in-Differences (equal donor weights, ignores pre-trend mismatch)
  2. Classic Synthetic Control (SCM — convex simplex weights `w >= 0, sum(w) = 1`)
  3. Ridge-Augmented Synthetic Control (ASCM — Ben-Michael, Feller & Rothstein 2021)
  4. ASCM + CUPAC (Control Using Predictions As Covariates — partials out weather-free ML demand
     predictions fitted strictly pre-storm to slash pre-treatment variance!)
Plus In-Space (donor permutation) and In-Time (fake pre-storm date) placebo refutation checks.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import polars as pl
from scipy.optimize import minimize
from sklearn.linear_model import Ridge

TREATED_SOUTH_4: tuple[int, ...] = (1, 7, 9, 13)
TREATED_SOUTH_5: tuple[int, ...] = (1, 2, 7, 9, 13)
RAIN_CONTAMINATED_CITY: int = 2
STORM_START: str = "2024-04-18"
STORM_END: str = "2024-04-23"


@dataclass(frozen=True, slots=True)
class SyntheticControlFit:
    """Fitted SCM / ASCM weights, pre-treatment fit quality, and estimated storm ATT."""

    method: str
    treated_cities: list[int]
    donor_cities: list[int]
    pre_days: int
    post_days: int
    pre_rmspe: float
    post_rmspe: float
    post_to_pre_rmspe_ratio: float
    att_log_points: float
    att_pct: float
    ridge_lambda: float
    top_donor_weights: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def fit_classic_scm_weights(
    y_treated_pre: np.ndarray,
    y_donors_pre: np.ndarray,
) -> np.ndarray:
    """Solve convex simplex SCM: `min_{w >= 0, sum(w) = 1} || y_tr - Y_don @ w ||_2^2`.

    `y_donors_pre` has shape `(T_pre, J_donors)`.
    """
    n_donors = y_donors_pre.shape[1]
    w0 = np.full(n_donors, 1.0 / n_donors, dtype=np.float64)

    def _loss(w: np.ndarray) -> float:
        diff = y_treated_pre - y_donors_pre @ w
        return float(np.dot(diff, diff))

    def _grad(w: np.ndarray) -> np.ndarray:
        diff = y_donors_pre @ w - y_treated_pre
        return 2.0 * (y_donors_pre.T @ diff)

    res = minimize(
        _loss,
        w0,
        jac=_grad,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n_donors,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
        options={"ftol": 1e-12, "maxiter": 500},
    )
    w = np.clip(res.x, 0.0, 1.0)
    w_sum = float(w.sum())
    return w / w_sum if w_sum > 0 else w0


def fit_ridge_ascm_weights(
    y_treated_pre: np.ndarray,
    y_donors_pre: np.ndarray,
    *,
    lambda_grid: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 5e-2, 0.1, 0.5, 1.0, 5.0, 10.0),
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit Ridge-Augmented Synthetic Control (Ben-Michael, Feller & Rothstein 2021).

    Given simplex SCM weights `w_scm`, Ridge ASCM adds a ridge-regularized bias correction:
        `w_ascm = w_scm + Y_don^T (Y_don Y_don^T + lambda I)^{-1} (y_tr - Y_don @ w_scm)`
    choosing `lambda` via leave-one-time-period-out (LOTO) cross-validation over pre-treatment days.
    """
    w_scm = fit_classic_scm_weights(y_treated_pre, y_donors_pre)
    t_pre = y_donors_pre.shape[0]

    best_lam = lambda_grid[len(lambda_grid) // 2]
    best_cv_mse = float("inf")

    for lam in lambda_grid:
        sq_errs: list[float] = []
        for t_out in range(t_pre):
            mask = np.ones(t_pre, dtype=bool)
            mask[t_out] = False
            yd_sub = y_donors_pre[mask]
            yt_sub = y_treated_pre[mask]
            # Demean across rows to avoid intercept bias in ridge augmentation
            resid_sub = yt_sub - yd_sub @ w_scm
            # Dual ridge form: `(J x T_sub)` -> `(T_sub x T_sub)` system
            gram = yd_sub @ yd_sub.T + lam * np.eye(t_pre - 1, dtype=np.float64)
            delta_w = yd_sub.T @ np.linalg.solve(gram, resid_sub)
            w_cv = w_scm + delta_w
            pred_out = float(y_donors_pre[t_out] @ w_cv)
            sq_errs.append((float(y_treated_pre[t_out]) - pred_out) ** 2)
        cv_mse = float(np.mean(sq_errs))
        if cv_mse < best_cv_mse:
            best_cv_mse = cv_mse
            best_lam = lam

    # Fit final Ridge ASCM weights on full pre-period using CV-selected lambda
    resid_full = y_treated_pre - y_donors_pre @ w_scm
    gram_full = y_donors_pre @ y_donors_pre.T + best_lam * np.eye(t_pre, dtype=np.float64)
    delta_w_full = y_donors_pre.T @ np.linalg.solve(gram_full, resid_full)
    w_ascm = w_scm + delta_w_full
    return w_scm, w_ascm, float(best_lam)


def apply_cupac_variance_reduction(
    panel_df: pl.DataFrame,
    *,
    outcome_col: str,
    storm_start: str = STORM_START,
    include_promo_covariates: bool = True,
) -> tuple[pl.DataFrame, float, float]:
    """Apply CUPAC (Control Using Predictions As Covariates) using strictly weather-free covariates.

    Fits a Ridge ML outcome predictor strictly on pre-storm days (`dt < storm_start`).
    When `include_promo_covariates=True` (default), uses `city_id` one-hot, `day_of_week`,
    `holiday_flag`, `mean_discount_depth`, and `activity_share` (ZERO rainfall/temperature).
    When `include_promo_covariates=False` (strictly exogenous calendar-only sensitivity), excludes
    contemporaneous storm-window `mean_discount_depth` and `activity_share` so post-treatment
    pricing responses cannot enter the covariate adjustment.
    Computes optimal CUPED/CUPAC slope `gamma = Cov(Y_pre, Y_hat_pre) / Var(Y_hat_pre)` and returns
    CUPAC-adjusted outcomes `Y_cupac = Y - gamma * (Y_hat - mean(Y_hat_pre))` plus variance reduction %.
    """
    ordered = panel_df.sort(["city_id", "dt"])
    cities = sorted(ordered["city_id"].unique().to_list())
    city_map = {c: idx for idx, c in enumerate(cities)}

    def _design_matrix(df: pl.DataFrame) -> np.ndarray:
        n = df.height
        c_oh = np.zeros((n, len(cities)), dtype=np.float64)
        for i, cid in enumerate(df["city_id"].to_list()):
            c_oh[i, city_map[int(cid)]] = 1.0
        dow = df["dow"].to_numpy()
        dow_oh = np.zeros((n, 7), dtype=np.float64)
        for i, d_val in enumerate(dow):
            dow_oh[i, int(d_val) % 7] = 1.0
        if include_promo_covariates:
            extra = np.column_stack(
                [
                    df["holiday_flag"].to_numpy().astype(np.float64),
                    df["mean_discount_depth"].to_numpy().astype(np.float64),
                    df["activity_share"].to_numpy().astype(np.float64),
                ]
            )
        else:
            extra = df["holiday_flag"].to_numpy().astype(np.float64)[:, None]
        return np.hstack([c_oh, dow_oh, extra])

    pre_mask = (ordered["dt"] < storm_start).to_numpy()
    x_all = _design_matrix(ordered)
    y_all = ordered[outcome_col].to_numpy().astype(np.float64)

    # Fit strictly on pre-storm days (`dt < storm_start`) with zero lookahead into storm!
    model = Ridge(alpha=1.0)
    model.fit(x_all[pre_mask], y_all[pre_mask])
    y_pred_all = model.predict(x_all)

    # Demean within city on pre-period so CUPAC removes predictable daily volatility (DOW/promo)
    # without erasing static city levels needed by SCM/ASCM matching
    y_pred_df = ordered.with_columns(pl.Series("_cupac_pred", y_pred_all))
    city_pre_pred_mean = (
        y_pred_df.filter(pl.col("dt") < storm_start)
        .group_by("city_id")
        .agg(_city_pred_mean=pl.col("_cupac_pred").mean())
    )
    y_pred_df = y_pred_df.join(city_pre_pred_mean, on="city_id", how="left").with_columns(
        _pred_centered=pl.col("_cupac_pred") - pl.col("_city_pred_mean")
    )

    pre_sub = y_pred_df.filter(pl.col("dt") < storm_start)
    y_pre_dm = (
        pre_sub.select(pl.col(outcome_col) - pl.col(outcome_col).mean().over("city_id"))
        .to_series()
        .to_numpy()
    )
    p_pre = pre_sub["_pred_centered"].to_numpy()

    var_p = float(np.var(p_pre))
    gamma = float(np.cov(y_pre_dm, p_pre, ddof=0)[0, 1] / var_p) if var_p > 1e-12 else 0.0
    gamma = float(np.clip(gamma, 0.0, 1.5))

    y_cupac_pre_dm = y_pre_dm - gamma * p_pre
    var_before = max(float(np.var(y_pre_dm)), 1e-12)
    var_after = float(np.var(y_cupac_pre_dm))
    var_reduction_pct = max(0.0, (1.0 - var_after / var_before) * 100.0)

    out_df = y_pred_df.with_columns(
        (pl.col(outcome_col) - gamma * pl.col("_pred_centered")).alias(f"{outcome_col}_cupac")
    ).drop(["_cupac_pred", "_city_pred_mean", "_pred_centered"])

    return out_df, round(gamma, 4), round(var_reduction_pct, 2)


def _extract_panel_matrices(
    city_panel: pl.DataFrame,
    *,
    outcome_col: str,
    treated_cities: list[int],
    donor_cities: list[int],
    pre_start: str,
    post_start: str,
    post_end: str,
) -> tuple[list[str], list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pivot city-day panel into aligned `(pre_dates, post_dates, y_tr_pre, Y_don_pre, y_tr_post, Y_don_post)`."""
    window_df = city_panel.filter((pl.col("dt") >= pre_start) & (pl.col("dt") <= post_end))
    pre_dates = sorted(
        window_df.filter(pl.col("dt") < post_start).select("dt").unique()["dt"].to_list()
    )
    post_dates = sorted(
        window_df.filter(pl.col("dt") >= post_start).select("dt").unique()["dt"].to_list()
    )
    all_dates = pre_dates + post_dates

    # Equal-weighted mean across treated cities (in log space -> geometric mean city trajectory)
    tr_series = (
        window_df.filter(pl.col("city_id").is_in(treated_cities))
        .group_by("dt")
        .agg(y=pl.col(outcome_col).mean())
        .sort("dt")
    )
    tr_map = dict(zip(tr_series["dt"].to_list(), tr_series["y"].to_list(), strict=True))
    y_tr_all = np.array([tr_map[d] for d in all_dates], dtype=np.float64)

    don_cols: list[np.ndarray] = []
    for cid in donor_cities:
        sub = window_df.filter(pl.col("city_id") == cid).sort("dt")
        d_map = dict(zip(sub["dt"].to_list(), sub[outcome_col].to_list(), strict=True))
        don_cols.append(np.array([d_map[d] for d in all_dates], dtype=np.float64))
    y_don_all = np.column_stack(don_cols)

    n_pre = len(pre_dates)
    return (
        pre_dates,
        post_dates,
        y_tr_all[:n_pre],
        y_don_all[:n_pre],
        y_tr_all[n_pre:],
        y_don_all[n_pre:],
    )


def evaluate_ascm_experiment(
    city_panel: pl.DataFrame,
    *,
    outcome_col: str = "log_mean_mnar_demand",
    treated_cities: tuple[int, ...] = TREATED_SOUTH_4,
    donor_cities: list[int] | None = None,
    pre_start: str = "2024-03-28",
    post_start: str = STORM_START,
    post_end: str = STORM_END,
) -> dict[str, Any]:
    """Run Naive DiD, Classic SCM, Ridge ASCM, ASCM+CUPAC, and In-Space / In-Time Placebo tests."""
    all_cities = sorted(int(c) for c in city_panel["city_id"].unique().to_list())
    treated_list = [int(c) for c in treated_cities]
    if donor_cities is None:
        # Clean donor pool: exclude treated cities AND rain-contaminated city_id=2!
        clean_donors = [
            c for c in all_cities if c not in treated_list and c != RAIN_CONTAMINATED_CITY
        ]
    else:
        clean_donors = [int(c) for c in donor_cities]

    # 1. CUPAC adjustment (strictly fitted pre-storm on weather-free covariates)
    panel_cupac, cupac_gamma, cupac_var_red_pct = apply_cupac_variance_reduction(
        city_panel,
        outcome_col=outcome_col,
        storm_start=post_start,
        include_promo_covariates=True,
    )
    cupac_col = f"{outcome_col}_cupac"

    # 1b. Strictly exogenous calendar-only CUPAC sensitivity (excludes storm-window discount/activity)
    panel_cal_cupac, cal_cupac_gamma, cal_cupac_var_red_pct = apply_cupac_variance_reduction(
        city_panel,
        outcome_col=outcome_col,
        storm_start=post_start,
        include_promo_covariates=False,
    )

    def _run_spec(
        df_src: pl.DataFrame,
        col: str,
        tr_list: list[int],
        don_list: list[int],
        p_start: str,
        s_start: str,
        s_end: str,
        label_prefix: str,
    ) -> tuple[SyntheticControlFit, SyntheticControlFit, SyntheticControlFit, pl.DataFrame]:
        pre_dts, post_dts, yt_pre, yd_pre, yt_post, yd_post = _extract_panel_matrices(
            df_src,
            outcome_col=col,
            treated_cities=tr_list,
            donor_cities=don_list,
            pre_start=p_start,
            post_start=s_start,
            post_end=s_end,
        )
        # Baseline 1: Naive DiD (equal weights + pre-period level shift)
        did_don_pre = yd_pre.mean(axis=1)
        did_don_post = yd_post.mean(axis=1)
        did_level_shift = float(np.mean(yt_pre - did_don_pre))
        did_cf_pre = did_don_pre + did_level_shift
        did_cf_post = did_don_post + did_level_shift
        did_pre_rmspe = float(np.sqrt(np.mean((yt_pre - did_cf_pre) ** 2)))
        did_post_rmspe = float(np.sqrt(np.mean((yt_post - did_cf_post) ** 2)))
        did_att = float(np.mean(yt_post - did_cf_post))

        did_fit = SyntheticControlFit(
            method=f"{label_prefix}_Naive_DiD",
            treated_cities=tr_list,
            donor_cities=don_list,
            pre_days=len(pre_dts),
            post_days=len(post_dts),
            pre_rmspe=round(did_pre_rmspe, 5),
            post_rmspe=round(did_post_rmspe, 5),
            post_to_pre_rmspe_ratio=round(did_post_rmspe / max(did_pre_rmspe, 1e-9), 3),
            att_log_points=round(did_att, 5),
            att_pct=round(float(np.expm1(did_att) * 100.0), 2),
            ridge_lambda=0.0,
            top_donor_weights={"equal_weight": round(1.0 / len(don_list), 4)},
        )

        # Baseline 2 & SOTA: Classic SCM + Ridge ASCM
        w_scm, w_ascm, lam = fit_ridge_ascm_weights(yt_pre, yd_pre)

        def _summarize(
            method_name: str, w: np.ndarray, lam_used: float
        ) -> tuple[SyntheticControlFit, np.ndarray, np.ndarray]:
            cf_pre = yd_pre @ w
            cf_post = yd_post @ w
            pre_r = float(np.sqrt(np.mean((yt_pre - cf_pre) ** 2)))
            post_r = float(np.sqrt(np.mean((yt_post - cf_post) ** 2)))
            att_log = float(np.mean(yt_post - cf_post))
            top_w = {
                f"city_{don_list[i]}": round(float(w[i]), 4)
                for i in np.argsort(-np.abs(w))[:5]
                if abs(float(w[i])) >= 0.01
            }
            return (
                SyntheticControlFit(
                    method=method_name,
                    treated_cities=tr_list,
                    donor_cities=don_list,
                    pre_days=len(pre_dts),
                    post_days=len(post_dts),
                    pre_rmspe=round(pre_r, 5),
                    post_rmspe=round(post_r, 5),
                    post_to_pre_rmspe_ratio=round(post_r / max(pre_r, 1e-9), 3),
                    att_log_points=round(att_log, 5),
                    att_pct=round(float(np.expm1(att_log) * 100.0), 2),
                    ridge_lambda=lam_used,
                    top_donor_weights=top_w,
                ),
                cf_pre,
                cf_post,
            )

        scm_fit, _, _ = _summarize(f"{label_prefix}_Classic_SCM", w_scm, 0.0)
        ascm_fit, ascm_cf_pre, ascm_cf_post = _summarize(f"{label_prefix}_Ridge_ASCM", w_ascm, lam)

        series_df = pl.DataFrame(
            {
                "dt": pre_dts + post_dts,
                "period": ["pre"] * len(pre_dts) + ["storm"] * len(post_dts),
                "treated_actual": np.concatenate([yt_pre, yt_post]),
                "ascm_counterfactual": np.concatenate([ascm_cf_pre, ascm_cf_post]),
                "gap_log_points": np.concatenate([yt_pre - ascm_cf_pre, yt_post - ascm_cf_post]),
            }
        )
        return did_fit, scm_fit, ascm_fit, series_df

    # Primary Clean 13-city donor pool (unadjusted & CUPAC-adjusted)
    did_raw, scm_raw, ascm_raw, raw_series = _run_spec(
        panel_cupac,
        outcome_col,
        treated_list,
        clean_donors,
        pre_start,
        post_start,
        post_end,
        "Clean13",
    )
    _, scm_cupac, ascm_cupac, cupac_series = _run_spec(
        panel_cupac,
        cupac_col,
        treated_list,
        clean_donors,
        pre_start,
        post_start,
        post_end,
        "Clean13_CUPAC",
    )
    _, _, ascm_cal_cupac, _ = _run_spec(
        panel_cal_cupac,
        cupac_col,
        treated_list,
        clean_donors,
        pre_start,
        post_start,
        post_end,
        "Clean13_CalendarOnly_CUPAC",
    )

    # Naive Contaminated 14-city donor pool check (when city_id=2 exists in panel)
    contaminated_fit: dict[str, Any] | None = None
    if RAIN_CONTAMINATED_CITY in all_cities and RAIN_CONTAMINATED_CITY not in treated_list:
        contam_donors = sorted([*clean_donors, RAIN_CONTAMINATED_CITY])
        _, _, ascm_contam, _ = _run_spec(
            panel_cupac,
            outcome_col,
            treated_list,
            contam_donors,
            pre_start,
            post_start,
            post_end,
            "NaiveContam14",
        )
        contaminated_fit = ascm_contam.to_dict()

    # Sensitivity: All 5 Southern storm cities `{1, 2, 7, 9, 13}` vs Clean 13 dry donors
    south5_fit: dict[str, Any] | None = None
    if all(c in all_cities for c in TREATED_SOUTH_5):
        _, _, ascm_s5, _ = _run_spec(
            panel_cupac,
            cupac_col,
            list(TREATED_SOUTH_5),
            clean_donors,
            pre_start,
            post_start,
            post_end,
            "South5_CUPAC",
        )
        south5_fit = ascm_s5.to_dict()

    # In-Space Placebo Test: treat each dry donor city as fake treated unit
    placebo_ratios: list[float] = []
    for fake_city in clean_donors:
        other_donors = [c for c in clean_donors if c != fake_city]
        if len(other_donors) < 2:
            continue
        _, _, fake_fit, _ = _run_spec(
            panel_cupac,
            cupac_col,
            [fake_city],
            other_donors,
            pre_start,
            post_start,
            post_end,
            f"Placebo_{fake_city}",
        )
        placebo_ratios.append(fake_fit.post_to_pre_rmspe_ratio)

    treated_ratio = ascm_cupac.post_to_pre_rmspe_ratio
    in_space_p_value = (
        (1 + sum(1 for r in placebo_ratios if r >= treated_ratio)) / (1 + len(placebo_ratios))
        if placebo_ratios
        else 1.0
    )

    # In-Time Placebo Test: fake storm 7 days early inside pre-period
    pre_dates_all = sorted(
        panel_cupac.filter((pl.col("dt") >= pre_start) & (pl.col("dt") < post_start))
        .select("dt")
        .unique()["dt"]
        .to_list()
    )
    in_time_placebo: dict[str, Any] | None = None
    if len(pre_dates_all) >= 14:
        fake_post_start = pre_dates_all[-5]
        fake_post_end = pre_dates_all[-1]
        _, _, fake_time_fit, _ = _run_spec(
            panel_cupac,
            cupac_col,
            treated_list,
            clean_donors,
            pre_start,
            fake_post_start,
            fake_post_end,
            "InTime_Placebo",
        )
        in_time_placebo = fake_time_fit.to_dict()

    return {
        "outcome_col": outcome_col,
        "cupac_gamma": cupac_gamma,
        "cupac_pre_variance_reduction_pct": cupac_var_red_pct,
        "naive_did": did_raw.to_dict(),
        "classic_scm": scm_raw.to_dict(),
        "ridge_ascm": ascm_raw.to_dict(),
        "scm_cupac": scm_cupac.to_dict(),
        "ascm_cupac": ascm_cupac.to_dict(),
        "sensitivity_calendar_only_cupac_ascm": {
            "cupac_gamma": cal_cupac_gamma,
            "cupac_pre_variance_reduction_pct": cal_cupac_var_red_pct,
            "covariates": ["city_id_onehot", "day_of_week_onehot", "holiday_flag"],
            "ascm_fit": ascm_cal_cupac.to_dict(),
        },
        "naive_contaminated_14_donor_ascm": contaminated_fit,
        "sensitivity_south5_ascm_cupac": south5_fit,
        "in_space_placebo": {
            "donor_placebos_run": len(placebo_ratios),
            "treated_post_pre_ratio": treated_ratio,
            "median_placebo_ratio": round(float(np.median(placebo_ratios)), 3)
            if placebo_ratios
            else 0.0,
            "empirical_p_value": round(float(in_space_p_value), 4),
        },
        "in_time_placebo": in_time_placebo,
        "raw_series": raw_series,
        "cupac_series": cupac_series,
    }
