"""MNAR Intraday Censored Demand Recovery (Naive Pro-Rata vs. SOTA Gamma-Poisson Hazard Recovery).

Why naive approaches fail on perishable retail stockouts:
1. Raw observed sales (`sale_amount`) treat empty shelves (`hours_stock_status[h] == 1`) as zero
   shopper interest—systematically under-forecasting velocity and attenuating promo elasticity.
2. Naive uniform pro-rata scaling (`sale_open * 16 / (16 - stockout_hours)`) assumes 06:00 AM and
   18:00 PM dinner rush carry equal 1/16 demand, explodes into high-variance noise when only 1-2
   morning hours were in stock, and fails completely (`0/0`) on all-day stockouts (`16/16` hours).

SOTA Upgrade (`recover_mnar_demand`):
- Fits all parameters strictly on the `train` split (`_source_split == 'train'`, zero eval leakage):
  (a) Uncensored hierarchical intraday open-hour (`06:00..21:59`) velocity shares `w_{g,h}` across
      `(first_category_id, activity_flag, is_weekend)` with Empirical Bayes shrinkage.
  (b) Exposure-adjusted store-SKU baseline rate `mu_i` + within-SKU demeaned log-rate covariate
      multipliers `(discount_depth, activity_flag, is_weekend)` capturing MNAR promo surges.
  (c) Exact Gamma-Poisson conjugate posterior imputation over stocked-out velocity weight
      `W_out = 1 - W_in`, guaranteeing:
        - Exact identity (`D_hat == Y`) whenever `stock_hour6_22_cnt == 0`
        - Strict monotonicity (`D_hat >= Y`) across every row
        - Finite, positive promo-sensitive recovery on all-day (`16h`) stockouts.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import polars as pl

OPEN_HOUR_INDICES: tuple[int, ...] = tuple(range(6, 22))  # 16 open hours: [06:00, 22:00)


@dataclass(frozen=True, slots=True)
class CensoredRecoverySummary:
    """Audited summary comparing Raw vs. Naive Pro-Rata vs. SOTA MNAR Recovered Demand."""

    total_rows: int
    train_rows: int
    eval_rows: int
    censored_rows: int
    all_day_stockout_rows: int
    censored_share: float
    fitted_beta_discount_depth: float
    fitted_beta_activity_flag: float
    fitted_beta_weekend: float
    peak_open_hour: int
    peak_to_trough_intraday_ratio: float
    total_raw_units: float
    total_naive_prorata_units: float
    total_mnar_recovered_units: float
    mnar_uplift_pct_overall: float
    mnar_uplift_pct_on_censored_days: float
    mnar_uplift_pct_on_deep_discount_days: float
    uncensored_identity_max_diff: float
    monotonicity_min_lost_units: float
    invariants_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _add_weekend_and_open_sales(df: pl.DataFrame) -> pl.DataFrame:
    """Extract 16 open-hour sales/status arrays (`hours 6..21`) and weekend indicator."""
    open_sale_exprs = [
        pl.col("hours_sale").list.get(h).cast(pl.Float64).alias(f"_hs_{h}")
        for h in OPEN_HOUR_INDICES
    ]
    open_so_exprs = [
        pl.col("hours_stock_status").list.get(h).cast(pl.Float64).alias(f"_hso_{h}")
        for h in OPEN_HOUR_INDICES
    ]
    dt_parsed = pl.col("dt").cast(pl.String).str.to_date("%Y-%m-%d", strict=False)
    return (
        df.with_columns(
            *open_sale_exprs,
            *open_so_exprs,
            dt_str=pl.col("dt").cast(pl.String),
            discount_depth=(1.0 - pl.col("discount").cast(pl.Float64)),
            is_weekend=(dt_parsed.dt.weekday().is_in([6, 7])).cast(pl.Int8),
        )
        .with_columns(
            open_sale_amount=pl.sum_horizontal([f"_hs_{h}" for h in OPEN_HOUR_INDICES]),
        )
        .with_columns(
            off_hour_sale_amount=(
                pl.col("sale_amount").cast(pl.Float64) - pl.col("open_sale_amount")
            ).clip(lower_bound=0.0)
        )
    )


def _fit_intraday_open_profiles(
    train_uncensored: pl.DataFrame,
    *,
    eb_prior_units: float = 250.0,
) -> tuple[pl.DataFrame, np.ndarray]:
    """Estimate 16-hour open velocity shares `w_{g,h}` strictly on uncensored train days."""
    sale_cols = [f"_hs_{h}" for h in OPEN_HOUR_INDICES]
    if train_uncensored.is_empty():
        uniform = np.full(16, 1.0 / 16.0, dtype=np.float64)
        empty_tbl = pl.DataFrame(
            schema={
                "first_category_id": pl.Int64,
                "activity_flag": pl.Int64,
                "is_weekend": pl.Int8,
                **{f"_w_{h}": pl.Float64 for h in OPEN_HOUR_INDICES},
            }
        )
        return empty_tbl, uniform

    global_sums = np.array(
        [float(train_uncensored[c].sum() or 0.0) for c in sale_cols],
        dtype=np.float64,
    )
    global_total = float(global_sums.sum())
    if global_total <= 1e-9:
        global_w = np.full(16, 1.0 / 16.0, dtype=np.float64)
    else:
        global_w = np.maximum(global_sums / global_total, 1e-4)
        global_w = global_w / global_w.sum()

    # Category-level shrunk profile
    cat_agg = train_uncensored.group_by("first_category_id").agg(
        [pl.col(c).sum().alias(c) for c in sale_cols]
    )
    cat_profiles: dict[int, np.ndarray] = {}
    for row in cat_agg.iter_rows(named=True):
        vals = np.array([float(row[c] or 0.0) for c in sale_cols], dtype=np.float64)
        shrunk = vals + eb_prior_units * global_w
        cat_profiles[int(row["first_category_id"])] = shrunk / shrunk.sum()

    # Stratum-level `(first_category_id, activity_flag, is_weekend)` shrunk toward category profile
    grp_cols = ["first_category_id", "activity_flag", "is_weekend"]
    stratum_agg = train_uncensored.group_by(grp_cols).agg(
        [pl.col(c).sum().alias(c) for c in sale_cols]
    )
    records: list[dict[str, Any]] = []
    for row in stratum_agg.iter_rows(named=True):
        cid = int(row["first_category_id"])
        parent_w = cat_profiles.get(cid, global_w)
        vals = np.array([float(row[c] or 0.0) for c in sale_cols], dtype=np.float64)
        shrunk = vals + (eb_prior_units * 0.5) * parent_w
        w = shrunk / shrunk.sum()
        rec: dict[str, Any] = {
            "first_category_id": cid,
            "activity_flag": int(row["activity_flag"]),
            "is_weekend": int(row["is_weekend"]),
        }
        for idx, h in enumerate(OPEN_HOUR_INDICES):
            rec[f"_w_{h}"] = float(w[idx])
        records.append(rec)

    profile_df = pl.DataFrame(records).with_columns(
        pl.col("first_category_id").cast(pl.Int64),
        pl.col("activity_flag").cast(pl.Int64),
        pl.col("is_weekend").cast(pl.Int8),
    )
    return profile_df, global_w


def _fit_within_sku_covariate_betas(train_df: pl.DataFrame) -> tuple[float, float, float]:
    """Fit exposure-weighted within-(store, SKU) log-rate slopes for MNAR promo/weekend lift."""
    usable = train_df.filter(pl.col("in_stock_velocity_share") >= 0.25)
    if usable.height < 10:
        return 1.2, 0.25, 0.08

    dm = usable.with_columns(
        log_rate=((pl.col("open_sale_amount") / pl.col("in_stock_velocity_share")) + 0.5).log(),
        x_disc=pl.col("discount_depth").cast(pl.Float64),
        x_act=pl.col("activity_flag").cast(pl.Float64),
        x_wknd=pl.col("is_weekend").cast(pl.Float64),
    ).with_columns(
        y_dm=pl.col("log_rate") - pl.col("log_rate").mean().over(["store_id", "product_id"]),
        d_dm=pl.col("x_disc") - pl.col("x_disc").mean().over(["store_id", "product_id"]),
        a_dm=pl.col("x_act") - pl.col("x_act").mean().over(["store_id", "product_id"]),
        w_dm=pl.col("x_wknd") - pl.col("x_wknd").mean().over(["store_id", "product_id"]),
    )

    x_mat = np.column_stack(
        [
            dm["d_dm"].to_numpy(),
            dm["a_dm"].to_numpy(),
            dm["w_dm"].to_numpy(),
        ]
    )
    y_vec = dm["y_dm"].to_numpy()
    weights = dm["in_stock_velocity_share"].to_numpy()

    # Ridge-stabilized exposure-weighted least squares (`X^T W X + lambda I`)
    xw = x_mat * weights[:, None]
    xtwx = xw.T @ x_mat + np.eye(3, dtype=np.float64) * 1.0
    xtwy = xw.T @ y_vec
    betas = np.linalg.solve(xtwx, xtwy)

    # Economic sign & magnitude guardrails against tiny degenerate toy samples
    b_disc = float(np.clip(betas[0], 0.0, 4.0))
    b_act = float(np.clip(betas[1], -0.5, 2.0))
    b_wknd = float(np.clip(betas[2], -0.5, 1.0))
    return b_disc, b_act, b_wknd


def recover_mnar_demand(
    df: pl.DataFrame,
    *,
    prior_strength_days: float = 1.0,
    sku_eb_tau_days: float = 3.0,
) -> tuple[pl.DataFrame, CensoredRecoverySummary]:
    """Run Naive Pro-Rata and SOTA Gamma-Poisson MNAR Demand Recovery across all rows.

    Expects clean daily rows with columns:
    `city_id`, `store_id`, `first_category_id`, `product_id`, `dt`, `sale_amount`,
    `hours_sale`, `hours_stock_status`, `stock_hour6_22_cnt`, `discount`, `activity_flag`,
    and `_source_split` (or `source_split`, defaults to `'train'` if absent).
    """
    split_col = "_source_split" if "_source_split" in df.columns else "source_split"
    work = (
        df if split_col in df.columns else df.with_columns(pl.lit("train").alias("_source_split"))
    )
    if split_col != "_source_split":
        work = work.with_columns(pl.col(split_col).alias("_source_split"))

    work = work.with_columns(
        pl.col("first_category_id").cast(pl.Int64),
        pl.col("store_id").cast(pl.Int64),
        pl.col("product_id").cast(pl.Int64),
        pl.col("activity_flag").cast(pl.Int64),
        pl.col("stock_hour6_22_cnt").cast(pl.Int64),
        pl.col("sale_amount").cast(pl.Float64),
        pl.col("discount").cast(pl.Float64),
    )
    enriched = _add_weekend_and_open_sales(work)

    # 1. Fit intraday open-hour profile strictly on uncensored train rows
    train_uncensored = enriched.filter(
        (pl.col("_source_split") == "train") & (pl.col("stock_hour6_22_cnt") == 0)
    )
    profile_df, global_w = _fit_intraday_open_profiles(train_uncensored)

    joined = enriched.join(
        profile_df,
        on=["first_category_id", "activity_flag", "is_weekend"],
        how="left",
    )
    # Fallback to global profile for any unseen (category, activity, weekend) cell in eval
    fill_w_exprs = [
        pl.col(f"_w_{h}").fill_null(float(global_w[idx])).alias(f"_w_{h}")
        for idx, h in enumerate(OPEN_HOUR_INDICES)
    ]
    joined = joined.with_columns(*fill_w_exprs)

    # Compute active in-stock velocity weight W_in = sum_{h=6..21} (1 - stockout_h) * w_h
    in_stock_terms = [(1.0 - pl.col(f"_hso_{h}")) * pl.col(f"_w_{h}") for h in OPEN_HOUR_INDICES]
    joined = joined.with_columns(
        in_stock_velocity_share=pl.when(pl.col("stock_hour6_22_cnt") == 0)
        .then(pl.lit(1.0))
        .when(pl.col("stock_hour6_22_cnt") >= 16)
        .then(pl.lit(0.0))
        .otherwise(pl.sum_horizontal(in_stock_terms).clip(0.0, 1.0))
    ).with_columns(stockout_velocity_share=(1.0 - pl.col("in_stock_velocity_share")).clip(0.0, 1.0))

    # 2. Fit exposure-adjusted store-SKU baseline & MNAR covariate slopes strictly on train
    train_only = joined.filter(pl.col("_source_split") == "train")
    b_disc, b_act, b_wknd = _fit_within_sku_covariate_betas(train_only)

    global_open_rate = float(
        (train_only["open_sale_amount"].sum() or 1.0)
        / max(float(train_only["in_stock_velocity_share"].sum() or 1.0), 1.0)
    )
    cat_rates = (
        train_only.group_by("first_category_id")
        .agg(
            cat_open_sum=pl.col("open_sale_amount").sum(),
            cat_exp_sum=pl.col("in_stock_velocity_share").sum(),
        )
        .with_columns(
            cat_prior_rate=(pl.col("cat_open_sum") + 10.0 * global_open_rate)
            / (pl.col("cat_exp_sum") + 10.0)
        )
        .select(["first_category_id", "cat_prior_rate"])
    )

    sku_priors = (
        train_only.group_by(["store_id", "product_id", "first_category_id"])
        .agg(
            sku_open_sum=pl.col("open_sale_amount").sum(),
            sku_exp_sum=pl.col("in_stock_velocity_share").sum(),
            sku_mean_disc_depth=pl.col("discount_depth").mean(),
            sku_mean_act=pl.col("activity_flag").cast(pl.Float64).mean(),
            sku_mean_wknd=pl.col("is_weekend").cast(pl.Float64).mean(),
        )
        .join(cat_rates, on="first_category_id", how="left")
        .with_columns(pl.col("cat_prior_rate").fill_null(global_open_rate))
        .with_columns(
            sku_base_open_rate=(pl.col("sku_open_sum") + sku_eb_tau_days * pl.col("cat_prior_rate"))
            / (pl.col("sku_exp_sum") + sku_eb_tau_days)
        )
        .select(
            [
                "store_id",
                "product_id",
                "sku_base_open_rate",
                "sku_mean_disc_depth",
                "sku_mean_act",
                "sku_mean_wknd",
            ]
        )
    )

    # 3. Compute Naive Pro-Rata and SOTA Gamma-Poisson MNAR Recovered Demand across all rows
    scored = (
        joined.join(sku_priors, on=["store_id", "product_id"], how="left")
        .join(cat_rates, on="first_category_id", how="left")
        .with_columns(
            sku_base_open_rate=pl.col("sku_base_open_rate").fill_null(
                pl.col("cat_prior_rate").fill_null(global_open_rate)
            ),
            sku_mean_disc_depth=pl.col("sku_mean_disc_depth").fill_null(0.0),
            sku_mean_act=pl.col("sku_mean_act").fill_null(0.0),
            sku_mean_wknd=pl.col("sku_mean_wknd").fill_null(0.2857),
        )
        .with_columns(
            log_cov_lift=(
                b_disc * (pl.col("discount_depth") - pl.col("sku_mean_disc_depth"))
                + b_act * (pl.col("activity_flag").cast(pl.Float64) - pl.col("sku_mean_act"))
                + b_wknd * (pl.col("is_weekend").cast(pl.Float64) - pl.col("sku_mean_wknd"))
            ).clip(-1.5, 1.5)
        )
        .with_columns(
            latent_prior_open_rate=(
                pl.col("sku_base_open_rate") * pl.col("log_cov_lift").exp()
            ).clip(lower_bound=0.0)
        )
        .with_columns(
            raw_sale_amount=pl.col("sale_amount"),
            naive_prorata_demand=pl.when(pl.col("stock_hour6_22_cnt") == 0)
            .then(pl.col("sale_amount"))
            .when(pl.col("stock_hour6_22_cnt") >= 16)
            .then(pl.col("sale_amount"))  # naive pro-rata fails (0/0) on all-day stockout!
            .otherwise(
                pl.col("off_hour_sale_amount")
                + pl.col("open_sale_amount")
                * (16.0 / (16.0 - pl.col("stock_hour6_22_cnt").cast(pl.Float64)))
            ),
            mnar_lost_units=pl.when(pl.col("stock_hour6_22_cnt") == 0)
            .then(pl.lit(0.0))
            .otherwise(
                pl.col("stockout_velocity_share")
                * (
                    prior_strength_days * pl.col("latent_prior_open_rate")
                    + pl.col("open_sale_amount")
                )
                / (prior_strength_days + pl.col("in_stock_velocity_share"))
            ),
        )
        .with_columns(mnar_recovered_demand=(pl.col("raw_sale_amount") + pl.col("mnar_lost_units")))
    )

    drop_temp = [
        *[f"_hs_{h}" for h in OPEN_HOUR_INDICES],
        *[f"_hso_{h}" for h in OPEN_HOUR_INDICES],
        *[f"_w_{h}" for h in OPEN_HOUR_INDICES],
        "cat_prior_rate",
        "sku_mean_disc_depth",
        "sku_mean_act",
        "sku_mean_wknd",
        "log_cov_lift",
    ]
    existing_drop = [c for c in drop_temp if c in scored.columns]
    result_df = scored.drop(existing_drop)

    # 4. Audit invariants & summary statistics
    agg = result_df.select(
        total_rows=pl.len(),
        train_rows=(pl.col("_source_split") == "train").sum(),
        eval_rows=(pl.col("_source_split") == "eval").sum(),
        censored_rows=(pl.col("stock_hour6_22_cnt") > 0).sum(),
        all_day_so=(pl.col("stock_hour6_22_cnt") >= 16).sum(),
        raw_sum=pl.col("raw_sale_amount").sum(),
        naive_sum=pl.col("naive_prorata_demand").sum(),
        mnar_sum=pl.col("mnar_recovered_demand").sum(),
        cens_raw_sum=pl.col("raw_sale_amount").filter(pl.col("stock_hour6_22_cnt") > 0).sum(),
        cens_mnar_sum=pl.col("mnar_recovered_demand")
        .filter(pl.col("stock_hour6_22_cnt") > 0)
        .sum(),
        deep_raw_sum=pl.col("raw_sale_amount").filter(pl.col("discount") < 0.70).sum(),
        deep_mnar_sum=pl.col("mnar_recovered_demand").filter(pl.col("discount") < 0.70).sum(),
        uncens_max_diff=(pl.col("mnar_recovered_demand") - pl.col("raw_sale_amount"))
        .abs()
        .filter(pl.col("stock_hour6_22_cnt") == 0)
        .max(),
        min_lost=pl.col("mnar_lost_units").min(),
        null_or_nan_cnt=pl.col("mnar_recovered_demand").is_null().sum()
        + pl.col("mnar_recovered_demand").is_nan().sum(),
    ).row(0, named=True)

    total_rows = int(agg["total_rows"])
    censored_rows = int(agg["censored_rows"])
    raw_sum = float(agg["raw_sum"] or 0.0)
    naive_sum = float(agg["naive_sum"] or 0.0)
    mnar_sum = float(agg["mnar_sum"] or 0.0)
    cens_raw = float(agg["cens_raw_sum"] or 0.0)
    cens_mnar = float(agg["cens_mnar_sum"] or 0.0)
    deep_raw = float(agg["deep_raw_sum"] or 0.0)
    deep_mnar = float(agg["deep_mnar_sum"] or 0.0)
    uncens_diff = float(agg["uncens_max_diff"] or 0.0)
    min_lost = float(agg["min_lost"] or 0.0)
    bad_cnt = int(agg["null_or_nan_cnt"] or 0)

    peak_idx = int(np.argmax(global_w))
    peak_hour = OPEN_HOUR_INDICES[peak_idx]
    peak_trough_ratio = float(global_w.max() / max(float(global_w.min()), 1e-6))

    invariants_ok = (uncens_diff <= 1e-12) and (min_lost >= -1e-12) and (bad_cnt == 0)

    summary = CensoredRecoverySummary(
        total_rows=total_rows,
        train_rows=int(agg["train_rows"]),
        eval_rows=int(agg["eval_rows"]),
        censored_rows=censored_rows,
        all_day_stockout_rows=int(agg["all_day_so"]),
        censored_share=round(censored_rows / max(total_rows, 1), 4),
        fitted_beta_discount_depth=round(b_disc, 4),
        fitted_beta_activity_flag=round(b_act, 4),
        fitted_beta_weekend=round(b_wknd, 4),
        peak_open_hour=peak_hour,
        peak_to_trough_intraday_ratio=round(peak_trough_ratio, 3),
        total_raw_units=round(raw_sum, 3),
        total_naive_prorata_units=round(naive_sum, 3),
        total_mnar_recovered_units=round(mnar_sum, 3),
        mnar_uplift_pct_overall=round((mnar_sum - raw_sum) / max(raw_sum, 1e-9) * 100.0, 2),
        mnar_uplift_pct_on_censored_days=round(
            (cens_mnar - cens_raw) / max(cens_raw, 1e-9) * 100.0, 2
        ),
        mnar_uplift_pct_on_deep_discount_days=round(
            (deep_mnar - deep_raw) / max(deep_raw, 1e-9) * 100.0, 2
        ),
        uncensored_identity_max_diff=uncens_diff,
        monotonicity_min_lost_units=min_lost,
        invariants_passed=invariants_ok,
    )
    return result_df, summary


def validate_mnar_artificial_censoring(
    bronze_df: pl.DataFrame,
    *,
    censor_start_hour: int = 14,
    holdout_days: int = 14,
) -> dict[str, Any]:
    """Empirically validate MNAR recovery against 100% real uncensored ground truth via artificial masking.

    Takes strictly uncensored `train` rows (`stock_hour6_22_cnt == 0`) from the final `holdout_days`
    of `train`, fits the MNAR recovery model strictly on earlier `train` days (`dt < cutoff`),
    artificially censors evening hours `[censor_start_hour, 22:00)` (mirroring the real 86.83%
    evening carryover stockout regime), and compares Raw Censored vs. Naive Uniform Pro-Rata vs.
    SOTA Gamma-Poisson MNAR against exact unmasked ground-truth sales!
    """
    split_col = "_source_split" if "_source_split" in bronze_df.columns else "source_split"
    train_all = bronze_df.filter(pl.col(split_col) == "train").with_columns(
        pl.col("dt").cast(pl.String).alias("_dt_s")
    )
    unique_dts = sorted(train_all.select("_dt_s").unique()["_dt_s"].to_list())
    if len(unique_dts) <= holdout_days + 7:
        return {"validated": False, "reason": "insufficient_train_days"}

    cutoff_dt = unique_dts[-holdout_days]
    fit_rows = train_all.filter(pl.col("_dt_s") < cutoff_dt).with_columns(
        pl.lit("train").alias("_source_split")
    )
    uncens_holdout = train_all.filter(
        (pl.col("_dt_s") >= cutoff_dt) & (pl.col("stock_hour6_22_cnt") == 0)
    )
    del train_all
    if uncens_holdout.is_empty():
        return {"validated": False, "reason": "no_uncensored_holdout_rows"}

    n_cens_hours = 22 - censor_start_hour  # e.g., hours 14..21 = 8 hours
    # Mask hours [censor_start_hour..21] to 0 sales and stock_status = 1 while keeping true sale_amount!
    masked_sale_exprs = [
        pl.lit(0.0)
        if censor_start_hour <= h < 22
        else pl.col("hours_sale").list.get(h).cast(pl.Float64)
        for h in range(24)
    ]
    masked_st_exprs = [
        pl.lit(1, dtype=pl.Int8)
        if censor_start_hour <= h < 22
        else pl.col("hours_stock_status").list.get(h).cast(pl.Int8)
        for h in range(24)
    ]
    eval_masked = uncens_holdout.with_columns(
        pl.col("sale_amount").cast(pl.Float64).alias("_true_uncensored_sale"),
        pl.concat_list(masked_sale_exprs).alias("hours_sale"),
        pl.concat_list(masked_st_exprs).alias("hours_stock_status"),
        pl.lit(n_cens_hours, dtype=pl.Int64).alias("stock_hour6_22_cnt"),
        pl.lit("eval").alias("_source_split"),
    ).with_columns(
        pl.col("hours_sale").list.sum().cast(pl.Float64).alias("sale_amount"),
    )

    keep_cols = [
        "city_id",
        "store_id",
        "first_category_id",
        "product_id",
        "dt",
        "sale_amount",
        "hours_sale",
        "hours_stock_status",
        "stock_hour6_22_cnt",
        "discount",
        "activity_flag",
        "_source_split",
    ]
    combined = pl.concat(
        [
            fit_rows.select(keep_cols).with_columns(
                pl.col("hours_sale").cast(pl.List(pl.Float64)),
                pl.col("hours_stock_status").cast(pl.List(pl.Int8)),
            ),
            eval_masked.select(keep_cols).with_columns(
                pl.col("hours_sale").cast(pl.List(pl.Float64)),
                pl.col("hours_stock_status").cast(pl.List(pl.Int8)),
            ),
        ]
    )

    rec_val, _ = recover_mnar_demand(combined)
    scored_val = rec_val.filter(pl.col("_source_split") == "eval").join(
        eval_masked.select(
            pl.col("store_id").cast(pl.Int64),
            pl.col("product_id").cast(pl.Int64),
            pl.col("dt").cast(pl.String).alias("dt_str"),
            "_true_uncensored_sale",
        ),
        on=["store_id", "product_id", "dt_str"],
        how="inner",
    )

    y_true = scored_val["_true_uncensored_sale"].to_numpy()
    y_raw = scored_val["raw_sale_amount"].to_numpy()
    y_pro = scored_val["naive_prorata_demand"].to_numpy()
    y_mnar = scored_val["mnar_recovered_demand"].to_numpy()

    denom = max(float(np.sum(np.abs(y_true))), 1e-9)
    mae_raw = float(np.mean(np.abs(y_true - y_raw)))
    mae_pro = float(np.mean(np.abs(y_true - y_pro)))
    mae_mnar = float(np.mean(np.abs(y_true - y_mnar)))

    return {
        "validated": True,
        "epistemic_tag": "[Empirical Fact]",
        "fit_cutoff_dt": cutoff_dt,
        "holdout_days": holdout_days,
        "censor_window_hours": f"{censor_start_hour:02d}:00-22:00 ({n_cens_hours}h evening mask)",
        "uncensored_holdout_rows_masked": int(scored_val.height),
        "true_total_units": round(float(np.sum(y_true)), 2),
        "raw_censored_total_units": round(float(np.sum(y_raw)), 2),
        "naive_prorata_total_units": round(float(np.sum(y_pro)), 2),
        "mnar_recovered_total_units": round(float(np.sum(y_mnar)), 2),
        "mae_raw_censored": round(mae_raw, 4),
        "mae_naive_prorata": round(mae_pro, 4),
        "mae_sota_mnar": round(mae_mnar, 4),
        "wape_raw_censored": round(float(np.sum(np.abs(y_true - y_raw))) / denom, 4),
        "wape_naive_prorata": round(float(np.sum(np.abs(y_true - y_pro))) / denom, 4),
        "wape_sota_mnar": round(float(np.sum(np.abs(y_true - y_mnar))) / denom, 4),
        "bias_pct_naive_prorata": round((float(np.sum(y_pro)) - denom) / denom * 100.0, 2),
        "bias_pct_sota_mnar": round((float(np.sum(y_mnar)) - denom) / denom * 100.0, 2),
        "mnar_beats_prorata_mae": mae_mnar < mae_pro,
        "mnar_beats_raw_mae": mae_mnar < mae_raw,
    }
