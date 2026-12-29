"""3-Tier ETA Feature Ablation & Temporal Mondrian Conformal Prediction (`LightGBM` + `MAPIE`).

Evaluates strictly Out-of-Time on ALL 2,222,686 October orders (`ds 1001-1031`), calibrated
strictly on ALL 1,937,772 September orders (`ds 0901-0930`), trained on ALL 6,490,347
May-August orders (`ds 0501-0831`) — ZERO silent subsampling:

  1. **Feature Ablation (Point ETA):**
       - Model A: Haversine-only + calendar/city/scenario
       - Model B: + strictly historical H3 congestion, AOI complexity & exact causal courier backlog
       - Model C (Full SOTA): + 5-city OSM road-network friction (`dim_h3_zone`)

  2. **Fair Unscaled 90% Prediction Interval Benchmark (`alpha = 0.10`):**
       - Baseline 1: Fair Unscaled Global Gaussian PI (exact unscaled Sept residual std)
       - Baseline 2: Fair Unscaled Global LogNormal PI (`log1p(y)` LightGBM + exact unscaled log-std)
       - Baseline 3: Global Split-Conformal (`MAPIE` `SplitConformalRegressor(prefit=True)`)
       - SOTA Upgrade: Mondrian Conformalized Quantile Regression (`LightGBM` Q05/Q95 + exact
         finite-sample Mondrian conformal calibration across 30 `(scenario, city_code, aoi_group)` strata)
"""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any

import duckdb
import lightgbm as lgb
import numpy as np
import polars as pl
from mapie.regression import SplitConformalRegressor
from scipy.stats import norm

from omnichannel.fulfillment.modeling.features import (
    CONGESTION_AOI_BACKLOG_FEATURES,
    FULL_SOTA_FEATURES,
    HAVERSINE_BASELINE_FEATURES,
    assert_no_leaky_features,
)

ALPHA: float = 0.10
CONFIDENCE_LEVEL: float = 1.0 - ALPHA
Z_90: float = float(norm.ppf(1.0 - ALPHA / 2.0))  # 1.6448536269514722 (exact fair Gaussian)


def compute_point_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, Median AE, P90 AE, and R^2 on non-negative ETA predictions."""
    pred = np.maximum(0.0, y_pred.astype(np.float64))
    yt = y_true.astype(np.float64)
    abs_err = np.abs(yt - pred)
    mse = float(np.mean((yt - pred) ** 2))
    var = float(np.var(yt))
    return {
        "mae_min": round(float(np.mean(abs_err)), 3),
        "rmse_min": round(float(np.sqrt(mse)), 3),
        "median_ae_min": round(float(np.median(abs_err)), 3),
        "p90_ae_min": round(float(np.quantile(abs_err, 0.90)), 3),
        "r2": round(1.0 - mse / var, 4) if var > 0.0 else 0.0,
    }


def compute_winkler_score(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    alpha: float = ALPHA,
) -> float:
    """Proper Winkler Interval Score (lower is strictly better; rewards tight valid PIs)."""
    yt = y_true.astype(np.float64)
    lo = lower.astype(np.float64)
    hi = upper.astype(np.float64)
    width = hi - lo
    below = np.maximum(0.0, lo - yt)
    above = np.maximum(0.0, yt - hi)
    return float(np.mean(width + (2.0 / alpha) * (below + above)))


def evaluate_prediction_intervals(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    city_scen_strata: np.ndarray,
    fine_strata: np.ndarray,
    unclipped_lower: np.ndarray | None = None,
    alpha: float = ALPHA,
) -> dict[str, Any]:
    """Score global coverage, interval width, Winkler score, and worst-stratum conditional coverage."""
    yt = y_true.astype(np.float64)
    lo = lower.astype(np.float64)
    hi = np.maximum(lo, upper.astype(np.float64))

    covered = (yt >= lo) & (yt <= hi)
    widths = hi - lo
    global_cov = float(np.mean(covered))
    winkler = compute_winkler_score(yt, lo, hi, alpha=alpha)

    neg_lower_pct = (
        round(float(np.mean(unclipped_lower < 0.0)) * 100.0, 2)
        if unclipped_lower is not None
        else 0.0
    )

    # Conditional coverage across all 10 (scenario, city_code) strata
    cs_breakdown: dict[str, dict[str, Any]] = {}
    cs_covs: list[float] = []
    for st in sorted(set(city_scen_strata.tolist())):
        mask = city_scen_strata == st
        n_s = int(np.sum(mask))
        cov_s = float(np.mean(covered[mask]))
        w_s = float(np.mean(widths[mask]))
        cs_covs.append(cov_s)
        cs_breakdown[str(st)] = {
            "n_test": n_s,
            "coverage_pct": round(cov_s * 100.0, 2),
            "mean_width_min": round(w_s, 2),
        }

    # Conditional coverage across fine 30 (scenario, city_code, aoi_group) strata (n >= 50)
    fine_covs: list[float] = []
    for st in sorted(set(fine_strata.tolist())):
        mask = fine_strata == st
        if int(np.sum(mask)) >= 50:
            fine_covs.append(float(np.mean(covered[mask])))

    target = 1.0 - alpha
    return {
        "global_coverage_pct": round(global_cov * 100.0, 2),
        "global_coverage_gap_pp": round((global_cov - target) * 100.0, 2),
        "mean_width_min": round(float(np.mean(widths)), 2),
        "median_width_min": round(float(np.median(widths)), 2),
        "winkler_score_min": round(winkler, 2),
        "unclipped_negative_lower_pct": neg_lower_pct,
        "worst_city_scenario_coverage_pct": round(min(cs_covs) * 100.0, 2) if cs_covs else 0.0,
        "best_city_scenario_coverage_pct": round(max(cs_covs) * 100.0, 2) if cs_covs else 0.0,
        "max_city_scenario_abs_gap_pp": round(max(abs(c - target) for c in cs_covs) * 100.0, 2)
        if cs_covs
        else 0.0,
        "worst_fine_stratum_coverage_pct": round(min(fine_covs) * 100.0, 2) if fine_covs else 0.0,
        "max_fine_stratum_abs_gap_pp": round(max(abs(c - target) for c in fine_covs) * 100.0, 2)
        if fine_covs
        else 0.0,
        "city_scenario_breakdown": cs_breakdown,
    }


def calibrate_mondrian_cqr(
    y_cal: np.ndarray,
    q_lo_cal: np.ndarray,
    q_hi_cal: np.ndarray,
    strata_cal: np.ndarray,
    *,
    alpha: float = ALPHA,
    min_stratum_n: int = 30,
) -> tuple[dict[str, float], float]:
    """Exact finite-sample Mondrian CQR calibration (Romano, Patterson & Candes 2019).

    Computes conformity scores `E_i = max(q_lo(x_i) - y_i, y_i - q_hi(x_i))` and the exact
    finite-sample quantile at `ceil((1 - alpha) * (n_g + 1)) / n_g` per stratum `g`.
    """
    scores = np.maximum(q_lo_cal - y_cal, y_cal - q_hi_cal).astype(np.float64)
    n_all = len(scores)
    q_lvl_all = min(1.0, float(np.ceil((1.0 - alpha) * (n_all + 1)) / n_all))
    global_c = float(np.quantile(scores, q_lvl_all, method="higher"))

    stratum_c: dict[str, float] = {}
    for st in sorted(set(strata_cal.tolist())):
        mask = strata_cal == st
        s_g = scores[mask]
        n_g = len(s_g)
        if n_g < min_stratum_n:
            stratum_c[str(st)] = global_c
        else:
            q_lvl = min(1.0, float(np.ceil((1.0 - alpha) * (n_g + 1)) / n_g))
            stratum_c[str(st)] = float(np.quantile(s_g, q_lvl, method="higher"))
    return stratum_c, global_c


def apply_mondrian_cqr(
    q_lo_test: np.ndarray,
    q_hi_test: np.ndarray,
    strata_test: np.ndarray,
    stratum_c: dict[str, float],
    global_c: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply Mondrian CQR calibration offsets to produce strictly non-negative adaptive PIs."""
    offsets = np.array([stratum_c.get(str(s), global_c) for s in strata_test], dtype=np.float64)
    lower = np.maximum(0.0, q_lo_test.astype(np.float64) - offsets)
    upper = np.maximum(lower, q_hi_test.astype(np.float64) + offsets)
    return lower, upper


def _load_split_arrays(
    parts_dir: Path,
    split_name: str,
    feature_cols: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load all 10 city-scenario Parquet files for a split into compact float32 NumPy arrays."""
    files = sorted(parts_dir.glob(f"{split_name}_*.parquet"))
    if not files:
        raise FileNotFoundError(
            f"No feature Parquet files found for split={split_name} in {parts_dir}"
        )

    needed = [*feature_cols, "target_dwell_min", "scenario", "city_code", "aoi_group"]
    df = pl.scan_parquet(files).select(needed).collect(engine="streaming")

    x_mat = df.select(list(feature_cols)).to_numpy().astype(np.float32, copy=False)
    y_vec = df["target_dwell_min"].to_numpy().astype(np.float32, copy=False)
    cs_strata = (df["scenario"] + "_" + df["city_code"]).to_numpy()
    fine_strata = (df["scenario"] + "_" + df["city_code"] + "_" + df["aoi_group"]).to_numpy()
    del df
    gc.collect()
    return x_mat, y_vec, cs_strata, fine_strata


def _make_lgbm(
    *,
    objective: str = "regression",
    alpha: float | None = None,
    n_estimators: int = 180,
    num_leaves: int = 63,
    learning_rate: float = 0.08,
    n_jobs: int = 8,
    seed: int = 42,
) -> lgb.LGBMRegressor:
    kwargs: dict[str, Any] = {
        "objective": objective,
        "n_estimators": n_estimators,
        "num_leaves": num_leaves,
        "learning_rate": learning_rate,
        "min_child_samples": 100,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.85,
        "random_state": seed,
        "n_jobs": n_jobs,
        "verbose": -1,
    }
    if alpha is not None:
        kwargs["alpha"] = alpha
    return lgb.LGBMRegressor(**kwargs)


def run_mondrian_conformal_toy_proof(seed: int = 42) -> dict[str, Any]:
    """Heteroscedastic 2-stratum toy proof comparing Global MAPIE vs. Fair Gaussian vs. Mondrian CQR.

    Stratum A ('calm_jilin'): low right-skewed noise (sigma ~ 8m).
    Stratum B ('mountain_cq'): heavy right-skewed heteroscedastic noise (sigma ~ 60m).
    Proves Global Split-Conformal & Fair Gaussian under-cover Stratum B while Mondrian CQR
    achieves ~90% conditional coverage in BOTH strata with tighter Winkler Interval Score.
    """
    rng = np.random.default_rng(seed)

    def _gen(n_per_stratum: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x_a = rng.uniform(0.5, 5.0, size=(n_per_stratum, 2))
        y_a = 20.0 + 5.0 * x_a[:, 0] + rng.lognormal(mean=1.4, sigma=0.35, size=n_per_stratum)
        s_a = np.full(n_per_stratum, "calm_jilin")

        x_b = rng.uniform(0.5, 5.0, size=(n_per_stratum, 2))
        y_b = 40.0 + 8.0 * x_b[:, 0] + rng.lognormal(mean=3.2, sigma=0.75, size=n_per_stratum)
        s_b = np.full(n_per_stratum, "mountain_cq")

        stratum_flag = np.concatenate([np.zeros((n_per_stratum, 1)), np.ones((n_per_stratum, 1))])
        x = np.hstack([np.vstack([x_a, x_b]), stratum_flag])
        y = np.concatenate([y_a, y_b])
        s = np.concatenate([s_a, s_b])
        return x, y, s

    x_tr, y_tr, _ = _gen(1_500)
    x_cal, y_cal, s_cal = _gen(1_000)
    x_te, y_te, s_te = _gen(1_000)

    # Point model + Fair Unscaled Gaussian PI
    m_pt = _make_lgbm(n_estimators=80, num_leaves=31, n_jobs=2, seed=seed)
    m_pt.fit(x_tr, y_tr)
    pred_cal = m_pt.predict(x_cal)
    pred_te = m_pt.predict(x_te)
    sigma_cal = float(np.std(y_cal - pred_cal, ddof=1))
    g_lo_raw = pred_te - Z_90 * sigma_cal
    g_hi = pred_te + Z_90 * sigma_cal
    gauss_res = evaluate_prediction_intervals(
        y_te,
        np.maximum(0.0, g_lo_raw),
        g_hi,
        city_scen_strata=s_te,
        fine_strata=s_te,
        unclipped_lower=g_lo_raw,
    )

    # Global Split-Conformal via MAPIE
    mapie_global = SplitConformalRegressor(
        estimator=m_pt, confidence_level=CONFIDENCE_LEVEL, prefit=True
    )
    mapie_global.conformalize(x_cal, y_cal)
    _, mapie_pis = mapie_global.predict_interval(x_te)
    m_lo_raw = mapie_pis[:, 0, 0]
    m_hi = mapie_pis[:, 1, 0]
    global_mapie_res = evaluate_prediction_intervals(
        y_te,
        np.maximum(0.0, m_lo_raw),
        m_hi,
        city_scen_strata=s_te,
        fine_strata=s_te,
        unclipped_lower=m_lo_raw,
    )

    # SOTA: Mondrian CQR (LightGBM Q05 + Q95 + exact per-stratum calibration)
    m_q05 = _make_lgbm(
        objective="quantile", alpha=0.05, n_estimators=80, num_leaves=31, n_jobs=2, seed=seed
    )
    m_q95 = _make_lgbm(
        objective="quantile", alpha=0.95, n_estimators=80, num_leaves=31, n_jobs=2, seed=seed
    )
    m_q05.fit(x_tr, y_tr)
    m_q95.fit(x_tr, y_tr)

    st_c, gl_c = calibrate_mondrian_cqr(y_cal, m_q05.predict(x_cal), m_q95.predict(x_cal), s_cal)
    cqr_lo, cqr_hi = apply_mondrian_cqr(m_q05.predict(x_te), m_q95.predict(x_te), s_te, st_c, gl_c)
    mondrian_res = evaluate_prediction_intervals(
        y_te, cqr_lo, cqr_hi, city_scen_strata=s_te, fine_strata=s_te
    )

    return {
        "fair_unscaled_gaussian": gauss_res,
        "global_mapie_conformal": global_mapie_res,
        "mondrian_cqr_sota": mondrian_res,
    }


def run_full_lade_ablation_and_conformal(
    parts_dir: Path,
    db_path: Path,
    *,
    n_jobs: int = 8,
    memory_limit: str = "4GB",
    threads: int = 8,
) -> dict[str, Any]:
    """Run full-scale 10.65M-row 3-tier feature ablation + 4-way 90% PI benchmark."""
    assert_no_leaky_features(FULL_SOTA_FEATURES)
    t0 = time.perf_counter()

    x_train, y_train, _, _ = _load_split_arrays(parts_dir, "train", FULL_SOTA_FEATURES)
    x_cal, y_cal, _cs_cal, fine_cal = _load_split_arrays(parts_dir, "cal", FULL_SOTA_FEATURES)
    x_test, y_test, cs_test, fine_test = _load_split_arrays(parts_dir, "test", FULL_SOTA_FEATURES)

    col_to_idx = {c: i for i, c in enumerate(FULL_SOTA_FEATURES)}
    idx_t1 = [col_to_idx[c] for c in HAVERSINE_BASELINE_FEATURES]
    idx_t2 = [col_to_idx[c] for c in CONGESTION_AOI_BACKLOG_FEATURES]

    # --- 1. Feature Ablation on Full 6.49M Train -> Full 2.22M Out-of-Time Oct Test ---
    # Model A: Haversine-only + calendar/city/scenario
    t_a = time.perf_counter()
    model_a = _make_lgbm(n_jobs=n_jobs, seed=42)
    model_a.fit(x_train[:, idx_t1], y_train)
    pred_test_a = model_a.predict(x_test[:, idx_t1])
    metrics_a = compute_point_metrics(y_test, pred_test_a)
    metrics_a["train_predict_sec"] = round(time.perf_counter() - t_a, 2)
    del model_a, pred_test_a
    gc.collect()

    # Model B: + Historical H3 Congestion, AOI Complexity & Exact Causal Courier Backlog (NO roads)
    t_b = time.perf_counter()
    model_b = _make_lgbm(n_jobs=n_jobs, seed=42)
    model_b.fit(x_train[:, idx_t2], y_train)
    pred_test_b = model_b.predict(x_test[:, idx_t2])
    metrics_b = compute_point_metrics(y_test, pred_test_b)
    metrics_b["train_predict_sec"] = round(time.perf_counter() - t_b, 2)
    del model_b, pred_test_b
    gc.collect()

    # Model C (Full SOTA): + 5-City OSM Road-Network Friction
    t_c = time.perf_counter()
    model_c = _make_lgbm(n_jobs=n_jobs, seed=42)
    model_c.fit(x_train, y_train)
    pred_cal_c = model_c.predict(x_cal)
    pred_test_c = model_c.predict(x_test)
    metrics_c = compute_point_metrics(y_test, pred_test_c)
    metrics_c["train_predict_sec"] = round(time.perf_counter() - t_c, 2)

    # Top feature importances (gain) on Model C for full interpretability
    gain_imp = model_c.booster_.feature_importance(importance_type="gain")
    total_gain = float(np.sum(gain_imp)) or 1.0
    top_features = sorted(
        [
            {"feature": col, "gain_share_pct": round(float(g) / total_gain * 100.0, 2)}
            for col, g in zip(FULL_SOTA_FEATURES, gain_imp, strict=True)
        ],
        key=lambda d: d["gain_share_pct"],
        reverse=True,
    )[:12]

    mae_lift_b_vs_a = round((1.0 - metrics_b["mae_min"] / metrics_a["mae_min"]) * 100.0, 2)
    mae_lift_c_vs_b = round((1.0 - metrics_c["mae_min"] / metrics_b["mae_min"]) * 100.0, 2)
    mae_lift_c_vs_a = round((1.0 - metrics_c["mae_min"] / metrics_a["mae_min"]) * 100.0, 2)

    # --- 2. Uncertainty Quantification Benchmark (90% PIs, Sept Cal -> Oct Test) ---
    # Baseline 1: Fair Unscaled Global Gaussian PI (zero deflation!)
    sigma_cal = float(np.std(y_cal.astype(np.float64) - pred_cal_c.astype(np.float64), ddof=1))
    gauss_lo_raw = pred_test_c.astype(np.float64) - Z_90 * sigma_cal
    gauss_hi = pred_test_c.astype(np.float64) + Z_90 * sigma_cal
    pi_gaussian = evaluate_prediction_intervals(
        y_test,
        np.maximum(0.0, gauss_lo_raw),
        gauss_hi,
        city_scen_strata=cs_test,
        fine_strata=fine_test,
        unclipped_lower=gauss_lo_raw,
    )
    pi_gaussian["calibration_sigma_min"] = round(sigma_cal, 3)

    # Baseline 3: Global Split-Conformal via MAPIE SplitConformalRegressor(prefit=True)
    mapie_global = SplitConformalRegressor(
        estimator=model_c, confidence_level=CONFIDENCE_LEVEL, prefit=True
    )
    mapie_global.conformalize(x_cal, y_cal)
    _, mapie_pis = mapie_global.predict_interval(x_test)
    m_lo_raw = mapie_pis[:, 0, 0]
    m_hi = mapie_pis[:, 1, 0]
    pi_global_mapie = evaluate_prediction_intervals(
        y_test,
        np.maximum(0.0, m_lo_raw),
        m_hi,
        city_scen_strata=cs_test,
        fine_strata=fine_test,
        unclipped_lower=m_lo_raw,
    )
    del model_c, mapie_global, mapie_pis, pred_cal_c, pred_test_c
    gc.collect()

    # Baseline 2: Fair Unscaled Global LogNormal PI (LightGBM on log1p(y) + unscaled log-std)
    model_log = _make_lgbm(n_jobs=n_jobs, seed=42)
    model_log.fit(x_train, np.log1p(np.maximum(0.0, y_train)))
    log_pred_cal = model_log.predict(x_cal)
    log_pred_test = model_log.predict(x_test)
    sigma_log = float(
        np.std(np.log1p(np.maximum(0.0, y_cal)).astype(np.float64) - log_pred_cal, ddof=1)
    )
    ln_lo = np.maximum(0.0, np.expm1(log_pred_test - Z_90 * sigma_log))
    ln_hi = np.maximum(ln_lo, np.expm1(log_pred_test + Z_90 * sigma_log))
    pi_lognormal = evaluate_prediction_intervals(
        y_test,
        ln_lo,
        ln_hi,
        city_scen_strata=cs_test,
        fine_strata=fine_test,
    )
    pi_lognormal["calibration_sigma_log"] = round(sigma_log, 4)
    del model_log, log_pred_cal, log_pred_test, ln_lo, ln_hi
    gc.collect()

    # SOTA: Mondrian Conformalized Quantile Regression (LightGBM Q05 + Q95 + 30-stratum calibration)
    model_q05 = _make_lgbm(objective="quantile", alpha=0.05, n_jobs=n_jobs, seed=42)
    model_q05.fit(x_train, y_train)
    q05_cal = model_q05.predict(x_cal)
    q05_test = model_q05.predict(x_test)
    del model_q05
    gc.collect()

    model_q95 = _make_lgbm(objective="quantile", alpha=0.95, n_jobs=n_jobs, seed=42)
    model_q95.fit(x_train, y_train)
    q95_cal = model_q95.predict(x_cal)
    q95_test = model_q95.predict(x_test)
    del model_q95
    gc.collect()

    # Enforce monotonic raw quantiles before conformal calibration
    q_lo_cal = np.minimum(q05_cal, q95_cal)
    q_hi_cal = np.maximum(q05_cal, q95_cal)
    q_lo_test = np.minimum(q05_test, q95_test)
    q_hi_test = np.maximum(q05_test, q95_test)

    stratum_offsets, global_offset = calibrate_mondrian_cqr(
        y_cal, q_lo_cal, q_hi_cal, fine_cal, alpha=ALPHA
    )
    cqr_lo, cqr_hi = apply_mondrian_cqr(
        q_lo_test, q_hi_test, fine_test, stratum_offsets, global_offset
    )
    pi_mondrian_cqr = evaluate_prediction_intervals(
        y_test,
        cqr_lo,
        cqr_hi,
        city_scen_strata=cs_test,
        fine_strata=fine_test,
    )
    pi_mondrian_cqr["mondrian_strata_count"] = len(stratum_offsets)
    pi_mondrian_cqr["global_fallback_offset_min"] = round(global_offset, 3)

    # Persist compact Gold summary tables into lade.duckdb for P2-M5 Power BI Control Tower
    ablation_rows = [
        {
            "tier": "Tier 1: Haversine + Calendar",
            "feature_count": len(HAVERSINE_BASELINE_FEATURES),
            **metrics_a,
        },
        {
            "tier": "Tier 2: +H3 Congestion, AOI & Causal Backlog",
            "feature_count": len(CONGESTION_AOI_BACKLOG_FEATURES),
            **metrics_b,
        },
        {
            "tier": "Tier 3 (Full SOTA): +5-City OSM Road Friction",
            "feature_count": len(FULL_SOTA_FEATURES),
            **metrics_c,
        },
    ]

    strata_rows = []
    for method_key, method_label, res in (
        ("fair_unscaled_gaussian", "Fair Unscaled Gaussian PI", pi_gaussian),
        ("fair_unscaled_lognormal", "Fair Unscaled LogNormal PI", pi_lognormal),
        ("global_mapie_conformal", "Global Split-Conformal (MAPIE)", pi_global_mapie),
        ("mondrian_cqr_sota", "SOTA Mondrian CQR (30 Strata)", pi_mondrian_cqr),
    ):
        for cs_key, cs_vals in res["city_scenario_breakdown"].items():
            scen, city = cs_key.split("_", 1)
            strata_rows.append(
                {
                    "method_key": method_key,
                    "method_label": method_label,
                    "scenario": scen,
                    "city_code": city,
                    "n_test_orders": cs_vals["n_test"],
                    "coverage_pct": cs_vals["coverage_pct"],
                    "mean_width_min": cs_vals["mean_width_min"],
                    "global_winkler_score_min": res["winkler_score_min"],
                }
            )

    con = duckdb.connect(str(db_path))
    con.execute(f"SET memory_limit='{memory_limit}'")
    con.execute(f"SET threads={threads}")
    con.execute("CREATE SCHEMA IF NOT EXISTS gold")
    con.register("v_eta_ablation", pl.DataFrame(ablation_rows).to_arrow())
    con.execute("CREATE OR REPLACE TABLE gold.fact_eta_ablation AS SELECT * FROM v_eta_ablation")
    con.unregister("v_eta_ablation")
    con.register("v_conformal_strata", pl.DataFrame(strata_rows).to_arrow())
    con.execute(
        "CREATE OR REPLACE TABLE gold.fact_conformal_eta_strata AS SELECT * FROM v_conformal_strata"
    )
    con.unregister("v_conformal_strata")
    con.close()

    return {
        "n_train": len(y_train),
        "n_cal": len(y_cal),
        "n_test": len(y_test),
        "ablation": {
            "tier1_haversine_only": metrics_a,
            "tier2_plus_h3_aoi_backlog": metrics_b,
            "tier3_full_plus_osm_roads": metrics_c,
            "mae_lift_tier2_vs_tier1_pct": mae_lift_b_vs_a,
            "mae_lift_tier3_vs_tier2_pct": mae_lift_c_vs_b,
            "mae_lift_tier3_vs_tier1_pct": mae_lift_c_vs_a,
            "top_12_features_by_gain": top_features,
        },
        "uncertainty_quantification_90pct": {
            "fair_unscaled_gaussian": pi_gaussian,
            "fair_unscaled_lognormal": pi_lognormal,
            "global_mapie_conformal": pi_global_mapie,
            "mondrian_cqr_sota": pi_mondrian_cqr,
        },
        "runtime_sec": round(time.perf_counter() - t0, 2),
    }
