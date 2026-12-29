"""HiGHS MILP Multi-Store Perishable Allocation vs. Naive Proportional Rule (`[Calibrated Simulation]`).

Epistemic Hygiene Note:
  `FreshRetailNet-50K` contains observed units and stockout hours only (zero price/COGS/spoilage
  ledgers). All currency economics below (`PerishableEconomics`) are explicitly tagged
  `[Calibrated Simulation]` and mirror Module 6's interactive Power BI What-If Margin/Spoilage sliders.

Why Naive Proportional Allocation fails:
  Splitting constrained city DC perishable supply proportional to point forecasts `y_hat` ignores:
    1. Asymmetric Newsvendor economics (underage margin + goodwill vs. overage COGS + disposal).
    2. Heterogeneous store-SKU uncertainty from Module 3's MAPIE 90% conformal intervals.
    3. Discrete replenishment pack sizes (`n_s in Z_+`) and fixed tote-dispatch costs (`z_s in {0,1}`).

SOTA HiGHS MILP Formulation (native `highspy.Highs()`):
  Solves exact stochastic Newsvendor MILP over `K = 10` smooth equal-weight conformal decile
  scenarios (`p05, p15, ..., p95`, 10% weight each) per `(city_id, product_id, dt)` cohort,
  maximizing expected contribution margin subject to integer pack sizes, binary dispatch linking,
  and the city DC supply budget cap. Using 10 smooth deciles avoids the degenerate central step
  cliff of coarse 5-point quadrature and enforces smooth concave KKT marginal fill equalization.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from typing import Any

import highspy
import numpy as np
import polars as pl
from scipy.stats import norm


@dataclass(frozen=True, slots=True)
class PerishableEconomics:
    """Explicit `[Calibrated Simulation]` fresh cold-chain crate economics (Power BI What-If sliders)."""

    unit_price: float = 18.00
    gross_margin_pct: float = 0.40
    end_of_day_salvage_pct: float = 0.15
    spoilage_disposal_cost: float = 0.60
    stockout_goodwill_penalty: float = 1.80
    fixed_drop_cost: float = 3.20
    pack_size: float = 1.00
    supply_tightness_ratio: float = 0.85

    @property
    def unit_cogs(self) -> float:
        return self.unit_price * (1.0 - self.gross_margin_pct)

    @property
    def unit_margin(self) -> float:
        return self.unit_price * self.gross_margin_pct

    @property
    def overage_cost(self) -> float:
        """Net per-unit cost of unsold perishable stock after end-of-day clearance salvage."""
        return self.unit_cogs * (1.0 - self.end_of_day_salvage_pct) + self.spoilage_disposal_cost

    @property
    def underage_cost(self) -> float:
        return self.unit_margin + self.stockout_goodwill_penalty

    @property
    def critical_fractile(self) -> float:
        return self.underage_cost / (self.underage_cost + self.overage_cost)

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "unit_cogs": round(self.unit_cogs, 4),
            "unit_margin": round(self.unit_margin, 4),
            "overage_cost": round(self.overage_cost, 4),
            "underage_cost": round(self.underage_cost, 4),
            "newsvendor_critical_fractile": round(self.critical_fractile, 4),
        }


# Smooth 10-decile equal-weight conformal quadrature (`p05, p15, ..., p95`, 0.10 weight each)
_N_CONFORMAL_SCENARIOS: int = 10
_Z_DECILE_QUANTILES: np.ndarray = norm.ppf(
    (np.arange(_N_CONFORMAL_SCENARIOS, dtype=np.float64) + 0.5) / _N_CONFORMAL_SCENARIOS
)
_Z_90_HALF: float = float(norm.ppf(0.95))  # 1.6448536269514722


def build_conformal_scenarios(
    y_hat: np.ndarray,
    pi90_lo: np.ndarray,
    pi90_hi: np.ndarray,
) -> np.ndarray:
    """Construct `M x 10` strictly positive, mean-preserving LogNormal conformal decile scenarios.

    Why LogNormal conformal quadrature instead of additive Normal or coarse 5-point grids?
      1. Retail unit demand is strictly non-negative and right-skewed; symmetric additive Normal
         intervals clip at `0.0` (25.4% of rows), inflating finite-sample scenario means and
         under-estimating `E[min(1, D)]` for medium-turn stores (`y_hat ~ 0.9`).
      2. Matching symmetric log-variance `sigma_log = ln(pi90_hi / y_hat) / z_95` anchored to
         the upper conformal bound `pi90_hi` (note: `pi90_lo` is intentionally not used in
         `sigma_log` because left-clipped low-velocity intervals collapse `ln(pi90_lo / y_hat)`)
         and exact finite-sample mean-centering guarantees `mean_k(D_{s,k}) == y_reconciled`
         with 10 smooth equal-weight deciles (`0.10` probability each), eliminating central
         point-mass cliffs.
    """
    mu = np.maximum(np.asarray(y_hat, dtype=np.float64), 0.0)
    _ = np.asarray(
        pi90_lo, dtype=np.float64
    )  # retained in API signature for conformal transparency
    hi = np.maximum(np.asarray(pi90_hi, dtype=np.float64), mu + 1e-6)

    mu_pos = np.maximum(mu, 1e-6)
    sigma_log = np.clip(np.log(hi / mu_pos) / _Z_90_HALF, 0.08, 1.10)

    raw_ln = mu_pos[:, None] * np.exp(
        sigma_log[:, None] * _Z_DECILE_QUANTILES[None, :] - 0.5 * (sigma_log[:, None] ** 2)
    )
    # Exact finite-sample mean preservation: `mean_k(D_{s,k}) == mu_s` (and `0.0` when `mu_s == 0`)
    row_means = np.maximum(raw_ln.mean(axis=1, keepdims=True), 1e-9)
    scenarios = np.where(mu[:, None] > 1e-9, raw_ln * (mu[:, None] / row_means), 0.0)
    return scenarios


def allocate_naive_proportional_cohort(
    y_hat: np.ndarray,
    supply_budget: float,
    econ: PerishableEconomics,
) -> tuple[np.ndarray, np.ndarray]:
    """Naive textbook proportional rule: split city supply proportional to `y_hat`, rounded to packs."""
    m = len(y_hat)
    pack = econ.pack_size
    max_packs_budget = int(np.floor(max(supply_budget, 0.0) / pack + 1e-9))
    total_hat = float(np.sum(np.maximum(y_hat, 0.0)))
    if max_packs_budget <= 0 or total_hat <= 1e-12:
        zeros = np.zeros(m, dtype=np.float64)
        return zeros, zeros.copy()

    raw_packs = np.maximum(y_hat, 0.0) / total_hat * max_packs_budget
    packs = np.floor(raw_packs).astype(np.int64)
    remainder = max_packs_budget - int(packs.sum())
    if remainder > 0:
        frac = raw_packs - packs
        top_idx = np.argsort(-frac)[:remainder]
        packs[top_idx] += 1

    qty = packs.astype(np.float64) * pack
    dispatched = (packs > 0).astype(np.float64)
    return qty, dispatched


def solve_highs_milp_cohort(
    scenarios: np.ndarray,
    supply_budget: float,
    econ: PerishableEconomics,
    *,
    time_limit: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, str, bool]:
    """Solve exact multi-store Newsvendor MILP for one `(city_id, product_id, dt)` via `highspy`.

    Variables (`M` stores, `K = 10` equal-weight conformal decile scenarios):
      - `n_s` (`0 .. M-1`): integer pack count `>= 0` (`q_s = pack_size * n_s`)
      - `z_s` (`M .. 2M-1`): binary dispatch indicator (`1` if store `s` receives delivery)
      - `u_{s,k}` (`2M .. 2M + M*K - 1`): continuous fulfilled demand in `[0, D_{s,k}]`

    Constraints:
      1. `pack * n_s - q_max_s * z_s <= 0`  (dispatch linking upper bound)
      2. `-n_s + z_s <= 0`                  (if dispatched, ship at least 1 pack)
      3. `u_{s,k} - pack * n_s <= 0`        (fulfilled sales <= allocated quantity)
      4. `sum_s pack * n_s <= supply_budget` (city DC perishable supply cap)

    Returns `(qty, dispatched, status_str, used_naive_fallback)`.
    """
    m, k_scen = scenarios.shape
    pack = econ.pack_size
    max_packs_budget = int(np.floor(max(supply_budget, 0.0) / pack + 1e-9))
    if m == 0 or max_packs_budget <= 0:
        zeros = np.zeros(m, dtype=np.float64)
        return zeros, zeros.copy(), "Optimal", False

    # Exact Newsvendor valid inequality:
    # Marginal expected profit of shipping past `D_{s, k}` becomes strictly negative once
    # `P(D > q) < c_o / (c_u + c_o) = 1 - critical_fractile`, i.e. above decile index
    # `k_crit = floor(critical_fractile * K)`. Tightening `q_max_packs` from `p95` to `D_{s, k_crit}`
    # preserves exact global optimality while tightening every big-M dispatch constraint ~2x!
    k_crit = min(k_scen - 1, int(np.floor(econ.critical_fractile * k_scen)))
    q_max_packs = np.maximum(
        1,
        np.minimum(
            max_packs_budget,
            np.ceil(scenarios[:, k_crit] / pack).astype(np.int64) + 1,
        ),
    )
    q_max_units = q_max_packs.astype(np.float64) * pack

    n_vars = 2 * m + m * k_scen
    col_cost = np.zeros(n_vars, dtype=np.float64)
    col_lower = np.zeros(n_vars, dtype=np.float64)
    col_upper = np.zeros(n_vars, dtype=np.float64)
    integrality = np.full(n_vars, highspy.HighsVarType.kContinuous)

    # Objective coefficients (HiGHS maximizes when sense = kMaximize):
    # Equal-weight 10-decile expected profit over [p05, p15, ..., p95]:
    #   profit(q, D_k) = (unit_margin + overage_cost + stockout_goodwill) * u_{s,k}
    #                    - overage_cost * q - stockout_goodwill * D_k
    # `u_{s,k}` coeff: `(1 / K) * (underage_cost + overage_cost)`
    # `n_s` coeff:     `-overage_cost * pack`
    # `z_s` coeff:     `-F_drop`
    scen_w = 1.0 / float(k_scen)
    per_unit_u_gain = econ.underage_cost + econ.overage_cost
    n_coeff = -econ.overage_cost * pack
    z_coeff = -econ.fixed_drop_cost

    # 1. Integer pack counts `n_s`
    col_cost[0:m] = n_coeff
    col_upper[0:m] = q_max_packs.astype(np.float64)
    integrality[0:m] = highspy.HighsVarType.kInteger

    # 2. Binary dispatch indicators `z_s`
    col_cost[m : 2 * m] = z_coeff
    col_upper[m : 2 * m] = 1.0
    integrality[m : 2 * m] = highspy.HighsVarType.kInteger

    # 3. Continuous fulfilled demand `u_{s,k}` with upper bound `D_{s,k}`
    u_start = 2 * m
    col_cost[u_start:] = scen_w * per_unit_u_gain
    col_upper[u_start:] = scenarios.ravel()

    # Build sparse constraint matrix in vectorized NumPy row-wise format for fast single C++ call
    n_rows = 2 * m + m * k_scen + 1
    inf = highspy.kHighsInf
    row_lower = np.full(n_rows, -inf, dtype=np.float64)
    row_upper = np.zeros(n_rows, dtype=np.float64)
    row_upper[-1] = float(max_packs_budget)

    # Non-zeros:
    # - `2*m` linking rows: 2 nnz each -> `4*m`
    # - `m*k` fulfillment rows: 2 nnz each -> `2*m*k`
    # - 1 DC budget row: `m` nnz -> `m`
    n_two_nnz_rows = 2 * m + m * k_scen
    nnz = 2 * n_two_nnz_rows + m
    ar_start = np.empty(n_rows + 1, dtype=np.int32)
    ar_start[: n_two_nnz_rows + 1] = np.arange(0, 2 * n_two_nnz_rows + 1, 2, dtype=np.int32)
    ar_start[n_rows] = nnz

    ar_index = np.empty(nnz, dtype=np.int32)
    ar_value = np.empty(nnz, dtype=np.float64)
    s_idx = np.arange(m, dtype=np.int32)

    # Upper linking (`0 .. m-1`): `pack * n_s - q_max_units[s] * z_s <= 0`
    ar_index[0 : 2 * m : 2] = s_idx
    ar_index[1 : 2 * m : 2] = m + s_idx
    ar_value[0 : 2 * m : 2] = pack
    ar_value[1 : 2 * m : 2] = -q_max_units

    # Lower linking (`m .. 2m-1`): `-n_s + z_s <= 0`
    off1 = 2 * m
    ar_index[off1 : off1 + 2 * m : 2] = s_idx
    ar_index[off1 + 1 : off1 + 2 * m : 2] = m + s_idx
    ar_value[off1 : off1 + 2 * m : 2] = -1.0
    ar_value[off1 + 1 : off1 + 2 * m : 2] = 1.0

    # Fulfillment (`2m .. 2m + m*k - 1`): `-pack * n_s + u_{s,k} <= 0`
    off2 = 4 * m
    n_mk = m * k_scen
    ar_index[off2 : off2 + 2 * n_mk : 2] = np.repeat(s_idx, k_scen)
    ar_index[off2 + 1 : off2 + 2 * n_mk : 2] = u_start + np.arange(n_mk, dtype=np.int32)
    ar_value[off2 : off2 + 2 * n_mk : 2] = -pack
    ar_value[off2 + 1 : off2 + 2 * n_mk : 2] = 1.0

    # City DC supply budget (last row): `sum_s n_s <= max_packs_budget`
    off3 = off2 + 2 * n_mk
    ar_index[off3:nnz] = s_idx
    ar_value[off3:nnz] = 1.0

    h = highspy.Highs()
    h.silent()
    h.setOptionValue("mip_rel_gap", 1e-4)
    h.setOptionValue("time_limit", float(time_limit))
    h.setOptionValue("threads", 1)

    lp = highspy.HighsLp()
    lp.num_col_ = n_vars
    lp.num_row_ = n_rows
    lp.sense_ = highspy.ObjSense.kMaximize
    lp.col_cost_ = col_cost
    lp.col_lower_ = col_lower
    lp.col_upper_ = col_upper
    lp.row_lower_ = row_lower
    lp.row_upper_ = row_upper
    lp.integrality_ = integrality
    lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
    lp.a_matrix_.start_ = ar_start
    lp.a_matrix_.index_ = ar_index
    lp.a_matrix_.value_ = ar_value

    h.passModel(lp)
    h.run()

    status_str = h.modelStatusToString(h.getModelStatus())
    sol = np.asarray(h.getSolution().col_value, dtype=np.float64)
    if len(sol) < 2 * m:
        qty_fb, disp_fb = allocate_naive_proportional_cohort(
            scenarios.mean(axis=1), supply_budget, econ
        )
        return qty_fb, disp_fb, status_str, True

    packs = np.maximum(0.0, np.round(sol[0:m]))
    qty = packs * pack
    dispatched = (packs > 0).astype(np.float64)

    # Incumbent dominance guard (zero peeking at realized demand — purely pre-eval expected profit!):
    # If HiGHS stopped early at `time_limit` with a poor incumbent, verify expected scenario profit
    # dominates Naive Proportional; otherwise retain the strictly higher-expected-profit allocation.
    if status_str.lower() != "optimal":
        qty_fb, disp_fb = allocate_naive_proportional_cohort(
            scenarios.mean(axis=1), supply_budget, econ
        )
        exp_milp = float(
            np.sum(scen_w * per_unit_u_gain * np.minimum(qty[:, None], scenarios))
            - econ.overage_cost * np.sum(qty)
            - econ.fixed_drop_cost * np.sum(dispatched)
        )
        exp_fb = float(
            np.sum(scen_w * per_unit_u_gain * np.minimum(qty_fb[:, None], scenarios))
            - econ.overage_cost * np.sum(qty_fb)
            - econ.fixed_drop_cost * np.sum(disp_fb)
        )
        if exp_fb > exp_milp:
            return qty_fb, disp_fb, status_str, True

    return qty, dispatched, status_str, False


def evaluate_realized_profit(
    allocated_qty: np.ndarray,
    dispatched: np.ndarray,
    realized_demand: np.ndarray,
    econ: PerishableEconomics,
) -> dict[str, np.ndarray]:
    """Compute exact realized sales, perishable spoilage, stockout shortage & contribution margin."""
    q = np.asarray(allocated_qty, dtype=np.float64)
    z = np.asarray(dispatched, dtype=np.float64)
    d = np.maximum(np.asarray(realized_demand, dtype=np.float64), 0.0)

    sold = np.minimum(q, d)
    spoilage = np.maximum(0.0, q - d)
    unmet = np.maximum(0.0, d - q)
    contribution = (
        econ.unit_margin * sold
        - econ.overage_cost * spoilage
        - econ.stockout_goodwill_penalty * unmet
        - econ.fixed_drop_cost * z
    )
    return {
        "sold_units": sold,
        "spoilage_units": spoilage,
        "unmet_units": unmet,
        "contribution_margin": contribution,
    }


def run_multi_store_milp_allocation(
    eval_forecasts_df: pl.DataFrame,
    econ: PerishableEconomics | None = None,
    *,
    time_limit: float = 1.0,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Solve Naive Proportional vs. HiGHS MILP across all `(city_id, product_id, dt)` cohorts.

    Expects columns:
      `city_id`, `store_id`, `product_id`, `dt`, `y_reconciled`, `mapie_pi90_lo`, `mapie_pi90_hi`,
      `realized_demand` (and optionally `realized_raw_sale` for dual Raw-POS profit scoring).
    """
    ec = econ or PerishableEconomics()
    ordered = eval_forecasts_df.sort(["city_id", "product_id", "dt", "store_id"])
    n_rows = ordered.height

    c_arr = ordered["city_id"].to_numpy()
    p_arr = ordered["product_id"].to_numpy()
    d_arr = ordered["dt"].to_numpy()
    yhat_arr = ordered["y_reconciled"].to_numpy().astype(np.float64)
    lo_arr = ordered["mapie_pi90_lo"].to_numpy().astype(np.float64)
    hi_arr = ordered["mapie_pi90_hi"].to_numpy().astype(np.float64)
    real_arr = ordered["realized_demand"].to_numpy().astype(np.float64)
    has_raw_sale = "realized_raw_sale" in ordered.columns
    raw_arr = ordered["realized_raw_sale"].to_numpy().astype(np.float64) if has_raw_sale else None

    all_scenarios = build_conformal_scenarios(yhat_arr, lo_arr, hi_arr)

    naive_qty = np.empty(n_rows, dtype=np.float64)
    naive_disp = np.empty(n_rows, dtype=np.float64)
    milp_qty = np.empty(n_rows, dtype=np.float64)
    milp_disp = np.empty(n_rows, dtype=np.float64)

    # Slice independent `(city_id, product_id, dt)` cohort bounds
    bounds: list[tuple[int, int]] = []
    start = 0
    while start < n_rows:
        end = start + 1
        while (
            end < n_rows
            and c_arr[end] == c_arr[start]
            and p_arr[end] == p_arr[start]
            and d_arr[end] == d_arr[start]
        ):
            end += 1
        bounds.append((start, end))
        start = end

    def _solve_slice(
        span: tuple[int, int],
    ) -> tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, str, bool, float]:
        s_i, e_i = span
        budget = float(np.sum(np.maximum(yhat_arr[s_i:e_i], 0.0))) * ec.supply_tightness_ratio
        nq, nz = allocate_naive_proportional_cohort(yhat_arr[s_i:e_i], budget, ec)
        mq, mz, status, used_fb = solve_highs_milp_cohort(
            all_scenarios[s_i:e_i], budget, ec, time_limit=time_limit
        )
        return s_i, e_i, nq, nz, mq, mz, status, used_fb, budget

    cohorts_solved = len(bounds)
    optimal_count = 0
    time_limit_feasible_count = 0
    incumbent_fallback_count = 0
    budget_violations = 0

    max_workers = 1 if cohorts_solved < 32 else 8
    if max_workers == 1:
        solved_iter = [_solve_slice(b) for b in bounds]
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            solved_iter = list(pool.map(_solve_slice, bounds))

    for s_i, e_i, nq, nz, mq, mz, status, used_fb, budget in solved_iter:
        naive_qty[s_i:e_i] = nq
        naive_disp[s_i:e_i] = nz
        milp_qty[s_i:e_i] = mq
        milp_disp[s_i:e_i] = mz
        st_low = status.lower()
        if st_low == "optimal":
            optimal_count += 1
        elif "time limit" in st_low:
            time_limit_feasible_count += 1
        if used_fb:
            incumbent_fallback_count += 1
        if float(np.sum(mq)) > budget + 1e-6:
            budget_violations += 1

    naive_perf = evaluate_realized_profit(naive_qty, naive_disp, real_arr, ec)
    milp_perf = evaluate_realized_profit(milp_qty, milp_disp, real_arr, ec)

    result_df = ordered.with_columns(
        pl.Series("naive_allocated_qty", naive_qty),
        pl.Series("naive_dispatched", naive_disp.astype(np.int8)),
        pl.Series("naive_realized_margin", naive_perf["contribution_margin"]),
        pl.Series("naive_spoilage_units", naive_perf["spoilage_units"]),
        pl.Series("milp_allocated_qty", milp_qty),
        pl.Series("milp_dispatched", milp_disp.astype(np.int8)),
        pl.Series("milp_realized_margin", milp_perf["contribution_margin"]),
        pl.Series("milp_spoilage_units", milp_perf["spoilage_units"]),
        pl.Series("milp_sold_units", milp_perf["sold_units"]),
    )

    total_real_demand = max(float(np.sum(real_arr)), 1e-9)
    naive_tot_alloc = max(float(np.sum(naive_qty)), 1e-9)
    milp_tot_alloc = max(float(np.sum(milp_qty)), 1e-9)

    naive_margin = float(np.sum(naive_perf["contribution_margin"]))
    milp_margin = float(np.sum(milp_perf["contribution_margin"]))
    margin_gain = milp_margin - naive_margin

    raw_pos_scoring: dict[str, Any] | None = None
    if raw_arr is not None:
        naive_raw_perf = evaluate_realized_profit(naive_qty, naive_disp, raw_arr, ec)
        milp_raw_perf = evaluate_realized_profit(milp_qty, milp_disp, raw_arr, ec)
        total_raw_demand = max(float(np.sum(raw_arr)), 1e-9)
        naive_raw_margin = float(np.sum(naive_raw_perf["contribution_margin"]))
        milp_raw_margin = float(np.sum(milp_raw_perf["contribution_margin"]))
        raw_gain = milp_raw_margin - naive_raw_margin
        raw_pos_scoring = {
            "naive_proportional_raw_pos": {
                "realized_fill_rate_pct": round(
                    float(np.sum(naive_raw_perf["sold_units"])) / total_raw_demand * 100.0, 2
                ),
                "realized_spoilage_rate_pct": round(
                    float(np.sum(naive_raw_perf["spoilage_units"])) / naive_tot_alloc * 100.0, 2
                ),
                "realized_contribution_margin_sim_usd": round(naive_raw_margin, 2),
            },
            "highs_milp_raw_pos": {
                "realized_fill_rate_pct": round(
                    float(np.sum(milp_raw_perf["sold_units"])) / total_raw_demand * 100.0, 2
                ),
                "realized_spoilage_rate_pct": round(
                    float(np.sum(milp_raw_perf["spoilage_units"])) / milp_tot_alloc * 100.0, 2
                ),
                "realized_contribution_margin_sim_usd": round(milp_raw_margin, 2),
            },
            "milp_vs_naive_margin_gain_raw_pos_sim_usd": round(raw_gain, 2),
            "milp_vs_naive_margin_gain_raw_pos_pct": round(
                raw_gain / max(abs(naive_raw_margin), 1e-9) * 100.0, 2
            ),
        }

    summary = {
        "epistemic_tag": "[Calibrated Simulation]",
        "economics": ec.to_dict(),
        "store_sku_days_evaluated": n_rows,
        "cohorts_solved": cohorts_solved,
        "highs_optimal_cohorts": optimal_count,
        "highs_timelimit_feasible_cohorts": time_limit_feasible_count,
        "highs_incumbent_fallback_cohorts": incumbent_fallback_count,
        "highs_optimal_rate_pct": round(optimal_count / max(cohorts_solved, 1) * 100.0, 2),
        "budget_constraint_violations": budget_violations,
        "naive_proportional": {
            "total_allocated_units": round(naive_tot_alloc, 2),
            "total_dispatches": int(np.sum(naive_disp)),
            "realized_fill_rate_pct": round(
                float(np.sum(naive_perf["sold_units"])) / total_real_demand * 100.0, 2
            ),
            "realized_spoilage_rate_pct": round(
                float(np.sum(naive_perf["spoilage_units"])) / naive_tot_alloc * 100.0, 2
            ),
            "realized_contribution_margin_sim_usd": round(naive_margin, 2),
        },
        "highs_milp": {
            "total_allocated_units": round(milp_tot_alloc, 2),
            "total_dispatches": int(np.sum(milp_disp)),
            "realized_fill_rate_pct": round(
                float(np.sum(milp_perf["sold_units"])) / total_real_demand * 100.0, 2
            ),
            "realized_spoilage_rate_pct": round(
                float(np.sum(milp_perf["spoilage_units"])) / milp_tot_alloc * 100.0, 2
            ),
            "realized_contribution_margin_sim_usd": round(milp_margin, 2),
        },
        "milp_vs_naive_margin_gain_sim_usd": round(margin_gain, 2),
        "milp_vs_naive_margin_gain_pct": round(
            margin_gain / max(abs(naive_margin), 1e-9) * 100.0, 2
        ),
        "raw_pos_realized_scoring": raw_pos_scoring,
        "dispatches_avoided": int(np.sum(naive_disp) - np.sum(milp_disp)),
        "spoilage_units_saved": round(
            float(np.sum(naive_perf["spoilage_units"]) - np.sum(milp_perf["spoilage_units"])), 2
        ),
    }
    return result_df, summary


def run_milp_sensitivity_grid(
    eval_forecasts_df: pl.DataFrame,
    *,
    drop_costs: tuple[float, ...] = (1.50, 2.50, 3.20),
    pack_sizes: tuple[float, ...] = (0.50, 1.00),
    primary_summary: dict[str, Any] | None = None,
    time_limit: float = 0.5,
) -> list[dict[str, Any]]:
    """Run compact `(fixed_drop_cost, pack_size)` sensitivity grid across all eval store-SKU-days."""
    rows: list[dict[str, Any]] = []
    for pack in pack_sizes:
        for drop in drop_costs:
            if (
                primary_summary is not None
                and abs(pack - float(primary_summary["economics"]["pack_size"])) < 1e-9
                and abs(drop - float(primary_summary["economics"]["fixed_drop_cost"])) < 1e-9
            ):
                s = primary_summary
            else:
                ec = PerishableEconomics(fixed_drop_cost=drop, pack_size=pack)
                _, s = run_multi_store_milp_allocation(
                    eval_forecasts_df, econ=ec, time_limit=time_limit
                )
            raw_s = s.get("raw_pos_realized_scoring") or {}
            rows.append(
                {
                    "fixed_drop_cost_usd": drop,
                    "pack_size_units": pack,
                    "highs_optimal_rate_pct": s["highs_optimal_rate_pct"],
                    "highs_incumbent_fallback_cohorts": s["highs_incumbent_fallback_cohorts"],
                    "naive_margin_mnar_sim_usd": s["naive_proportional"][
                        "realized_contribution_margin_sim_usd"
                    ],
                    "milp_margin_mnar_sim_usd": s["highs_milp"][
                        "realized_contribution_margin_sim_usd"
                    ],
                    "milp_gain_mnar_sim_usd": s["milp_vs_naive_margin_gain_sim_usd"],
                    "milp_gain_mnar_pct": s["milp_vs_naive_margin_gain_pct"],
                    "milp_gain_raw_pos_sim_usd": raw_s.get(
                        "milp_vs_naive_margin_gain_raw_pos_sim_usd"
                    ),
                    "milp_gain_raw_pos_pct": raw_s.get("milp_vs_naive_margin_gain_raw_pos_pct"),
                    "dispatches_avoided": s["dispatches_avoided"],
                    "spoilage_units_saved": s["spoilage_units_saved"],
                }
            )
    return rows
