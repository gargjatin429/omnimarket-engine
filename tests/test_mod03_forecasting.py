"""Module 3 (Layer 5A) offline CI-safe unit tests & 20-row hand-verifiable toy proofs.

Covers:
1. 20-row hand-verifiable MNAR censored demand recovery proof against known latent ground-truth
   demand (proving uncensored identity, monotonicity, all-day 16h stockout recovery where naive
   pro-rata collapses to 0, and strictly lower MAE vs. both Raw Sales and Naive Pro-Rata).
2. Exact KKT non-negative WLS (`wls_var`) water-filling simplex projection proof (`< 1e-12` sum).
3. Two-Tier Hierarchical Reconciliation (`MinTrace(mint_shrink)` + `wls_var`) achieving `< 1e-6`
   coherence across all 7 hierarchy levels + causal gap-filling zero-leakage check.
4. Leak-free rolling temporal Mondrian MAPIE `SplitConformalRegressor` (90% PI) empirical coverage
   verification vs. under-dispersed Naive Parametric Gaussian 90% PI.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from omnichannel.forecasting.censored_demand import (
    recover_mnar_demand,
    validate_mnar_artificial_censoring,
)
from omnichannel.forecasting.conformal_forecast import run_mapie_conformal_pipeline
from omnichannel.forecasting.reconciliation import (
    build_causal_balanced_train_panel,
    project_nonnegative_wls_group,
    run_two_tier_forecast_and_reconciliation,
)


def test_toy_20_row_mnar_censored_demand_recovery() -> None:
    """20-row hand-verifiable MNAR proof with non-uniform dinner-rush intraday curve & shelf cap.

    Intraday open-hour profile (16 open hours 6..21):
      - Morning 8 hours (6..13): 0.25 unit/hr = 2.0 units (20% of daily 10.0-unit baseline!)
      - Evening rush 8 hours (14..21): 1.00 unit/hr = 8.0 units (80% of daily 10.0-unit baseline!)
      Notice why Naive Uniform Pro-Rata (`16 / 8 = 2.0x`) fails catastrophically when a SKU stocks
      out at 14:00 (8 evening hours stocked out):
        - Observed morning sales = 2.0 units (or 4.0 units on a 2x promo day!)
        - Naive Pro-Rata multiplies by `16 / 8 = 2.0x` -> predicts `4.0` (or `8.0` on promo) instead
          of true `10.0` (or `20.0` on promo) — missing 60% of true demand because it assumes
          evening hours had the same tiny 1/16 weight as morning hours!
        - And on an all-day 16h stockout promo day, Naive Pro-Rata predicts `0.0` (`0/0` fallback),
          whereas SOTA MNAR recovers positive promo-adjusted latent demand!
    """
    rows: list[dict[str, object]] = []
    true_latent: list[float] = []
    base_dt = date(2024, 4, 1)

    # 16 uncensored training days establishing the true intraday profile & promo lift
    for i in range(16):
        is_promo = i % 4 == 3  # every 4th day is a promo day (`discount=0.60, activity_flag=1`)
        mult = 2.0 if is_promo else 1.0
        h_sales = [0.0] * 6 + [0.25 * mult] * 8 + [1.00 * mult] * 8 + [0.0] * 2
        h_so = [0] * 24
        tot = float(sum(h_sales))
        true_latent.append(tot)
        rows.append(
            {
                "city_id": 1,
                "store_id": 10,
                "first_category_id": 3,
                "product_id": 101 if i < 8 else 102,
                "dt": (base_dt + timedelta(days=i)).isoformat(),
                "sale_amount": tot,
                "hours_sale": h_sales,
                "hours_stock_status": h_so,
                "stock_hour6_22_cnt": 0,
                "discount": 0.60 if is_promo else 1.00,
                "activity_flag": 1 if is_promo else 0,
                "_source_split": "train",
            }
        )

    # 3 evening-rush stockout-censored days (stocked out hours 14..21 = 8 hours!)
    for j, is_promo in enumerate([False, True, True], start=16):
        mult = 2.0 if is_promo else 1.0
        latent_tot = 10.0 * mult
        true_latent.append(latent_tot)
        # Only morning hours 6..13 observed; evening rush 14..21 stocked out!
        h_sales = [0.0] * 6 + [0.25 * mult] * 8 + [0.0] * 8 + [0.0] * 2
        h_so = [0] * 6 + [0] * 8 + [1] * 8 + [0] * 2
        rows.append(
            {
                "city_id": 1,
                "store_id": 10,
                "first_category_id": 3,
                "product_id": 101 if j % 2 == 0 else 102,
                "dt": (base_dt + timedelta(days=j)).isoformat(),
                "sale_amount": float(sum(h_sales)),
                "hours_sale": h_sales,
                "hours_stock_status": h_so,
                "stock_hour6_22_cnt": 8,
                "discount": 0.60 if is_promo else 1.00,
                "activity_flag": 1 if is_promo else 0,
                "_source_split": "train" if j < 18 else "eval",
            }
        )

    # Row 20: All-day 16h stockout on a promo eval day (`stock_hour6_22_cnt == 16`)
    true_latent.append(20.0)
    rows.append(
        {
            "city_id": 1,
            "store_id": 10,
            "first_category_id": 3,
            "product_id": 101,
            "dt": (base_dt + timedelta(days=19)).isoformat(),
            "sale_amount": 0.0,
            "hours_sale": [0.0] * 24,
            "hours_stock_status": [0] * 6 + [1] * 16 + [0] * 2,
            "stock_hour6_22_cnt": 16,
            "discount": 0.60,
            "activity_flag": 1,
            "_source_split": "eval",
        }
    )

    assert len(rows) == 20
    toy_df = pl.DataFrame(rows)
    rec_df, summary = recover_mnar_demand(toy_df)

    assert summary.total_rows == 20
    assert summary.censored_rows == 4
    assert summary.all_day_stockout_rows == 1
    assert summary.invariants_passed is True
    assert summary.uncensored_identity_max_diff == 0.0
    assert summary.monotonicity_min_lost_units >= 0.0

    # All-day stockout row (row index 19): Naive Pro-Rata collapses to 0.0, MNAR recovers > 12.0!
    row20 = rec_df.row(19, named=True)
    assert row20["naive_prorata_demand"] == 0.0
    assert row20["mnar_recovered_demand"] > 12.0

    # Compare MAE on the 4 censored rows against known true latent demand D*
    true_arr = np.array(true_latent[16:], dtype=np.float64)
    raw_arr = rec_df["raw_sale_amount"].to_numpy()[16:]
    prorata_arr = rec_df["naive_prorata_demand"].to_numpy()[16:]
    mnar_arr = rec_df["mnar_recovered_demand"].to_numpy()[16:]

    mae_raw = float(np.mean(np.abs(true_arr - raw_arr)))
    mae_prorata = float(np.mean(np.abs(true_arr - prorata_arr)))
    mae_mnar = float(np.mean(np.abs(true_arr - mnar_arr)))

    assert mae_mnar < mae_prorata < mae_raw


def test_mnar_artificial_censoring_validation() -> None:
    """Verify artificial evening censoring validation fits train-only and beats raw & pro-rata."""
    rows: list[dict[str, object]] = []
    base_dt = date(2024, 4, 1)
    # 20 uncensored train days with 20% morning (6..13) and 80% evening rush (14..21)
    for d_idx in range(20):
        is_promo = d_idx % 3 == 0
        mult = 1.6 if is_promo else 1.0
        h_sales = [0.0] * 6 + [0.25 * mult] * 8 + [1.00 * mult] * 8 + [0.0] * 2
        rows.append(
            {
                "city_id": 1,
                "store_id": 10,
                "first_category_id": 3,
                "product_id": 101,
                "dt": (base_dt + timedelta(days=d_idx)).isoformat(),
                "sale_amount": float(sum(h_sales)),
                "hours_sale": h_sales,
                "hours_stock_status": [0] * 24,
                "stock_hour6_22_cnt": 0,
                "discount": 0.70 if is_promo else 1.00,
                "activity_flag": 1 if is_promo else 0,
                "_source_split": "train",
            }
        )
    df = pl.DataFrame(rows)
    val = validate_mnar_artificial_censoring(df, censor_start_hour=14, holdout_days=5)
    assert val["validated"] is True
    assert val["uncensored_holdout_rows_masked"] == 5
    assert val["mae_sota_mnar"] < val["mae_naive_prorata"] < val["mae_raw_censored"]
    assert val["wape_sota_mnar"] < val["wape_naive_prorata"] < val["wape_raw_censored"]


def test_exact_nonnegative_wls_water_filling_projection() -> None:
    """Hand-verifiable 4-store WLS projection where unconstrained WLS would go negative."""
    # Unconstrained adjustment: target = 10.0, sum(y_hat) = 14.0 -> deficit = -4.0
    # Store 0 has small y_hat=0.5 and high variance w=4.0 -> unconstrained = 0.5 - 4*(4/8) = -1.5 (< 0!)
    y_hat = np.array([0.5, 4.5, 4.5, 4.5], dtype=np.float64)
    variances = np.array([4.0, 1.0, 1.0, 2.0], dtype=np.float64)
    projected = project_nonnegative_wls_group(y_hat, variances, target_sum=10.0)

    assert projected[0] == 0.0
    assert np.all(projected >= 0.0)
    assert float(projected.sum()) == pytest.approx(10.0, abs=1e-12)
    # Remaining 3 stores absorb remaining deficit (-3.5) proportionally to weights [1, 1, 2] (sum=4):
    # Store 1 & 2: 4.5 - 3.5*(1/4) = 3.625; Store 3: 4.5 - 3.5*(2/4) = 2.75 -> 3.625+3.625+2.75 = 10.0!
    assert projected[1] == pytest.approx(3.625, abs=1e-12)
    assert projected[2] == pytest.approx(3.625, abs=1e-12)
    assert projected[3] == pytest.approx(2.750, abs=1e-12)


def _make_synthetic_hierarchy_panel(
    n_train_days: int = 42,
    n_eval_days: int = 7,
    seed: int = 123,
) -> pl.DataFrame:
    """Build a multi-city, multi-category, multi-store seasonal panel for reconciliation & MAPIE tests."""
    rng = np.random.default_rng(seed)
    start_dt = date(2024, 5, 1)
    total_days = n_train_days + n_eval_days

    # 2 cities x 4 stores/city = 8 stores; 2 categories x 3 products/cat = 6 products -> 48 bottom series
    rows: list[dict[str, object]] = []
    for city_id in (1, 2):
        for s_offset in range(4):
            store_id = city_id * 10 + s_offset
            for cat_id in (1, 2):
                for p_offset in range(3):
                    product_id = cat_id * 100 + p_offset
                    base_level = float(rng.uniform(2.0, 12.0))
                    dow_pattern = np.array([0.85, 0.90, 0.95, 1.00, 1.05, 1.30, 1.25])
                    for d_idx in range(total_days):
                        cur_dt = start_dt + timedelta(days=d_idx)
                        split = "train" if d_idx < n_train_days else "eval"
                        # Inject a deliberate mid-train gap on day 10 for store 10, product 100
                        if (
                            split == "train"
                            and d_idx == 10
                            and store_id == 10
                            and product_id == 100
                        ):
                            continue
                        noise = float(rng.normal(0.0, 0.25 * np.sqrt(base_level)))
                        y_val = max(0.05, base_level * dow_pattern[cur_dt.weekday()] + noise)
                        rows.append(
                            {
                                "city_id": city_id,
                                "store_id": store_id,
                                "first_category_id": cat_id,
                                "product_id": product_id,
                                "dt": cur_dt.isoformat(),
                                "mnar_recovered_demand": y_val,
                                "_source_split": split,
                            }
                        )
    return pl.DataFrame(rows)


def test_two_tier_reconciliation_coherence_and_mapie_conformal_gate() -> None:
    """Verify `< 1e-6` 7-level coherence and MAPIE 90% PI empirical coverage calibration."""
    panel_df = _make_synthetic_hierarchy_panel(n_train_days=49, n_eval_days=7, seed=77)

    # 1. Causal balanced train panel fills the injected day-10 gap strictly from day 9 (not day 11!)
    balanced_train = build_causal_balanced_train_panel(panel_df)
    assert balanced_train.height == 48 * 49

    s10_p100 = balanced_train.filter(
        (pl.col("store_id") == 10) & (pl.col("product_id") == 100)
    ).sort("ds")
    assert float(s10_p100["y"][10]) == pytest.approx(float(s10_p100["y"][9]), abs=1e-12)

    eval_obs = panel_df.filter(pl.col("_source_split") == "eval").select(
        "city_id",
        "store_id",
        "first_category_id",
        "product_id",
        "dt",
        pl.col("mnar_recovered_demand").alias("y_eval"),
    )

    # 2. Two-Tier Reconciliation (`MinTrace(mint_shrink)` + `wls_var`)
    bot_fcst, t1_fcst, rec_summary = run_two_tier_forecast_and_reconciliation(
        balanced_train,
        eval_obs,
        horizon=7,
        season_length=7,
        use_fast_tier1_models=True,
    )
    assert t1_fcst.height > 0
    assert rec_summary.coherence_gate_lt_1e6_passed is True
    assert rec_summary.reconciled_max_coherence_error_all_7_levels < 1e-6
    assert rec_summary.nonnegativity_passed is True
    assert rec_summary.eval_wape_unreconciled_base_store_sku > 0.0
    assert rec_summary.eval_wape_unreconciled_base_city_product > 0.0

    # 3. Rolling Temporal Mondrian MAPIE Conformal Prediction (`confidence_level=0.90`)
    fcst_pi, conf_summary = run_mapie_conformal_pipeline(
        balanced_train,
        bot_fcst,
        eval_obs,
        confidence_level=0.90,
        horizon=7,
        season_length=7,
        n_calibration_windows=3,
    )
    assert fcst_pi.height == 48 * 7
    assert float(fcst_pi["mapie_pi90_lo"].min()) >= 0.0
    assert bool((fcst_pi["mapie_pi90_hi"] >= fcst_pi["mapie_pi90_lo"]).all())
    # Fair unscaled Naive Gaussian miscalibrates (over-covers or under-covers); MAPIE lands closer to 0.90
    assert abs(conf_summary.mapie_conformal_empirical_coverage - 0.90) < abs(
        conf_summary.naive_gaussian_empirical_coverage - 0.90
    )
    assert 0.85 <= conf_summary.mapie_conformal_empirical_coverage <= 0.96
