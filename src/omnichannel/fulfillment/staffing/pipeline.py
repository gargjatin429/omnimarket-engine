"""End-to-end Pillar 2 Module 4 (`P2-M4`) Erlang-X Queueing, HiGHS MILP Shifts & Empirical Bayes Pipeline.

Executes across ALL 308 operational `(scenario, city_code, region_id)` dispatch hubs and ALL
`14,292` couriers / `5,615` H3 Res-8 zones in `data/warehouse/lade.duckdb`:
  1. Calibrates hourly arrival waves & per-courier service rates `mu_r` strictly on Train
     (`0501-0930`), keeping October (`1001-1031`) 100% held out.
  2. Solves all 308 hubs x 6 `(hourly_wage, sla_breach_penalty)` sensitivity grid points
     (`1,848` HiGHS MILP instances) for Stationary Flat Erlang-C, Pointwise Stationary Erlang-C
     (PSA-C), and SOTA Time-Varying Erlang-X (MOL) + HiGHS MILP, scoring all frozen schedules
     strictly Out-of-Time over actual October daily arrival matrices (31 days x 12 hours).
  3. Logs exact HiGHS `optimal_count` and `fallback_count` at every sensitivity point.
  4. Runs unrounded (`float64`) Empirical Bayes Beta-Binomial MMLE shrinkage at both Courier and
     H3 Res-8 Zone granularities on `LaDe-P` real SLA windows, evaluated strictly Out-of-Time
     on October (`1001-1031`).
  5. Persists Gold summary tables into `data/warehouse/lade.duckdb` and writes
     `data/audits/p2_m4_staffing_audit.json`.

Usage:
    uv run python -m omnichannel.fulfillment.staffing.pipeline
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from typing import Any

import duckdb
import numpy as np
import polars as pl
from rich.console import Console
from rich.table import Table

from omnichannel.config import Settings
from omnichannel.fulfillment.staffing.empirical_bayes_sla import (
    evaluate_eb_shrinkage_out_of_time,
)
from omnichannel.fulfillment.staffing.milp_shift_scheduling import (
    BASE_CASE_PAIR,
    DEFAULT_SENSITIVITY_GRID,
    OPERATING_HOURS,
    evaluate_shift_plan_out_of_time,
    solve_erlang_x_milp_shifts,
    solve_psa_erlang_c_shifts,
    solve_stationary_flat_erlang_c,
)

# Calibrated SLA patience parameter [Calibrated Simulation]:
# Grounded in LaDe-P's 2-hour promised pickup window (sla_target_hr = 2.0 -> theta = 0.5/hr)
SLA_TARGET_HR: float = 2.0
ABANDON_THETA_HR: float = 0.5


def _load_hub_arrival_matrices(
    con: duckdb.DuckDBPyConnection,
) -> dict[tuple[str, str, int], dict[str, Any]]:
    """Extract strictly separated Train (`0501-0930`) & Oct (`1001-1031`) hourly hub profiles."""
    rows = con.execute(
        """
        WITH hourly AS (
            SELECT
                scenario,
                city_code,
                region_id,
                ds,
                accept_hour,
                COUNT(*)::DOUBLE AS ord_h,
                COUNT(DISTINCT courier_id)::DOUBLE AS cour_h
            FROM gold.fact_fulfillment_sla
            WHERE accept_hour BETWEEN 8 AND 19 AND region_id IS NOT NULL
            GROUP BY 1, 2, 3, 4, 5
        )
        SELECT scenario, city_code, region_id, ds, accept_hour, ord_h, cour_h
        FROM hourly
        ORDER BY 1, 2, 3, 4, 5
        """
    ).fetchall()

    # Group into Train (0501-0930) & Oct (1001-1031) per hub
    raw_hubs: dict[tuple[str, str, int], dict[str, Any]] = {}
    for scen, city, reg_id, ds, hr, ord_h, cour_h in rows:
        key = (str(scen), str(city), int(reg_id))
        h = raw_hubs.get(key)
        if h is None:
            h = {
                "train_days": set(),
                "train_hour_sum": np.zeros(12, dtype=np.float64),
                "train_orders_total": 0.0,
                "train_courier_hours_total": 0.0,
                "oct_by_day": {},
            }
            raw_hubs[key] = h
        idx = int(hr) - 8
        if str(ds) <= "0930":
            h["train_days"].add(str(ds))
            h["train_hour_sum"][idx] += float(ord_h)
            h["train_orders_total"] += float(ord_h)
            h["train_courier_hours_total"] += float(cour_h)
        else:
            day_vec = h["oct_by_day"].get(str(ds))
            if day_vec is None:
                day_vec = np.zeros(12, dtype=np.float64)
                h["oct_by_day"][str(ds)] = day_vec
            day_vec[idx] += float(ord_h)

    hubs: dict[tuple[str, str, int], dict[str, Any]] = {}
    for key, h in raw_hubs.items():
        n_tr_days = len(h["train_days"])
        n_oct_days = len(h["oct_by_day"])
        if n_tr_days < 5 or n_oct_days == 0:
            continue
        train_wave = h["train_hour_sum"] / float(n_tr_days)
        # Empirically anchored service rate mu_r (orders/courier/hr on Train only, bounded [0.8, 10.0])
        raw_mu = h["train_orders_total"] / max(1.0, h["train_courier_hours_total"])
        mu_r = float(np.clip(raw_mu, 0.8, 10.0))
        oct_mat = np.vstack([h["oct_by_day"][d] for d in sorted(h["oct_by_day"])])
        hubs[key] = {
            "n_train_days": n_tr_days,
            "n_oct_days": n_oct_days,
            "train_wave": train_wave,
            "mu_r": mu_r,
            "oct_mat": oct_mat,
        }
    return hubs


def _run_staffing_grid(
    hubs: dict[tuple[str, str, int], dict[str, Any]],
    *,
    sensitivity_grid: tuple[tuple[float, float], ...] = DEFAULT_SENSITIVITY_GRID,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Solve all hubs across the 6-point `(hourly_wage, sla_breach_penalty)` grid."""
    grid_summaries: list[dict[str, Any]] = []
    base_hub_rows: list[dict[str, Any]] = []
    total_optimal = 0
    total_fallback = 0
    total_instances = 0

    for wage, penalty in sensitivity_grid:
        is_base = (wage, penalty) == BASE_CASE_PAIR
        g_opt_flat = g_fb_flat = 0
        g_opt_psa = g_fb_psa = 0
        g_opt_sota = g_fb_sota = 0

        agg = {
            "flat": {"wage": 0.0, "pen": 0.0, "tot": 0.0, "breaches": 0.0, "orders": 0.0},
            "psa": {"wage": 0.0, "pen": 0.0, "tot": 0.0, "breaches": 0.0, "orders": 0.0},
            "sota": {"wage": 0.0, "pen": 0.0, "tot": 0.0, "breaches": 0.0, "orders": 0.0},
        }

        for (scen, city, reg_id), h in sorted(hubs.items()):
            tw = h["train_wave"]
            mu_r = h["mu_r"]
            oct_mat = h["oct_mat"]

            p_flat = solve_stationary_flat_erlang_c(
                tw, mu_r, hourly_wage=wage, sla_target_hr=SLA_TARGET_HR
            )
            p_psa = solve_psa_erlang_c_shifts(
                tw, mu_r, hourly_wage=wage, sla_target_hr=SLA_TARGET_HR
            )
            p_sota = solve_erlang_x_milp_shifts(
                tw,
                mu_r,
                ABANDON_THETA_HR,
                hourly_wage=wage,
                sla_breach_penalty=penalty,
                sla_target_hr=SLA_TARGET_HR,
            )

            for plan, tag in ((p_flat, "flat"), (p_psa, "psa"), (p_sota, "sota")):
                total_instances += 1
                if plan.solver_status == "OPTIMAL":
                    total_optimal += 1
                    if tag == "flat":
                        g_opt_flat += 1
                    elif tag == "psa":
                        g_opt_psa += 1
                    else:
                        g_opt_sota += 1
                else:
                    total_fallback += 1
                    if tag == "flat":
                        g_fb_flat += 1
                    elif tag == "psa":
                        g_fb_psa += 1
                    else:
                        g_fb_sota += 1

            e_flat = evaluate_shift_plan_out_of_time(
                p_flat,
                oct_mat,
                mu_r,
                ABANDON_THETA_HR,
                sla_breach_penalty=penalty,
                sla_target_hr=SLA_TARGET_HR,
            )
            e_psa = evaluate_shift_plan_out_of_time(
                p_psa,
                oct_mat,
                mu_r,
                ABANDON_THETA_HR,
                sla_breach_penalty=penalty,
                sla_target_hr=SLA_TARGET_HR,
            )
            e_sota = evaluate_shift_plan_out_of_time(
                p_sota,
                oct_mat,
                mu_r,
                ABANDON_THETA_HR,
                sla_breach_penalty=penalty,
                sla_target_hr=SLA_TARGET_HR,
            )

            for key, ev in (("flat", e_flat), ("psa", e_psa), ("sota", e_sota)):
                agg[key]["wage"] += ev["total_wage_cost"]
                agg[key]["pen"] += ev["total_sla_penalty_cost"]
                agg[key]["tot"] += ev["total_cost"]
                agg[key]["breaches"] += ev["total_expected_breaches"]
                agg[key]["orders"] += ev["total_oct_orders"]

            if is_base:
                base_hub_rows.append(
                    {
                        "scenario": scen,
                        "city_code": city,
                        "region_id": reg_id,
                        "train_mu_orders_per_hr": round(mu_r, 3),
                        "oct_days": int(h["n_oct_days"]),
                        "oct_orders": e_sota["total_oct_orders"],
                        "flat_total_cost": e_flat["total_cost"],
                        "flat_sla_pct": e_flat["realized_sla_attainment_pct"],
                        "psa_total_cost": e_psa["total_cost"],
                        "psa_sla_pct": e_psa["realized_sla_attainment_pct"],
                        "sota_wage_cost": e_sota["total_wage_cost"],
                        "sota_penalty_cost": e_sota["total_sla_penalty_cost"],
                        "sota_total_cost": e_sota["total_cost"],
                        "sota_sla_pct": e_sota["realized_sla_attainment_pct"],
                        "sota_solver_status": p_sota.solver_status,
                    }
                )

        sav_vs_flat_usd = agg["flat"]["tot"] - agg["sota"]["tot"]
        sav_vs_flat_pct = sav_vs_flat_usd / max(1.0, agg["flat"]["tot"]) * 100.0
        sav_vs_psa_usd = agg["psa"]["tot"] - agg["sota"]["tot"]
        sav_vs_psa_pct = sav_vs_psa_usd / max(1.0, agg["psa"]["tot"]) * 100.0

        grid_summaries.append(
            {
                "hourly_wage_usd": wage,
                "sla_breach_penalty_usd": penalty,
                "is_base_case": is_base,
                "hubs_evaluated": len(hubs),
                "highs_sota_optimal": g_opt_sota,
                "highs_sota_fallback": g_fb_sota,
                "highs_baseline_optimal": g_opt_flat + g_opt_psa,
                "highs_baseline_fallback": g_fb_flat + g_fb_psa,
                "oct_orders_evaluated": round(agg["sota"]["orders"], 1),
                "flat_erlang_c_total_cost": round(agg["flat"]["tot"], 2),
                "flat_erlang_c_sla_pct": round(
                    (1.0 - agg["flat"]["breaches"] / max(1.0, agg["flat"]["orders"])) * 100.0, 2
                ),
                "psa_erlang_c_total_cost": round(agg["psa"]["tot"], 2),
                "psa_erlang_c_sla_pct": round(
                    (1.0 - agg["psa"]["breaches"] / max(1.0, agg["psa"]["orders"])) * 100.0, 2
                ),
                "sota_erlang_x_wage_cost": round(agg["sota"]["wage"], 2),
                "sota_erlang_x_penalty_cost": round(agg["sota"]["pen"], 2),
                "sota_erlang_x_total_cost": round(agg["sota"]["tot"], 2),
                "sota_erlang_x_sla_pct": round(
                    (1.0 - agg["sota"]["breaches"] / max(1.0, agg["sota"]["orders"])) * 100.0, 2
                ),
                "sota_savings_vs_flat_usd": round(sav_vs_flat_usd, 2),
                "sota_savings_vs_flat_pct": round(sav_vs_flat_pct, 2),
                "sota_savings_vs_psa_usd": round(sav_vs_psa_usd, 2),
                "sota_savings_vs_psa_pct": round(sav_vs_psa_pct, 2),
            }
        )

    base_summary = next(g for g in grid_summaries if g["is_base_case"])
    solver_telemetry = {
        "total_milp_instances": total_instances,
        "total_highs_optimal": total_optimal,
        "total_highs_fallback": total_fallback,
        "optimality_rate_pct": round(total_optimal / max(1, total_instances) * 100.0, 4),
    }
    return (
        {
            "hubs_evaluated": len(hubs),
            "sla_target_hr": SLA_TARGET_HR,
            "abandon_theta_hr": ABANDON_THETA_HR,
            "operating_hours": list(OPERATING_HOURS),
            "solver_telemetry": solver_telemetry,
            "base_case": base_summary,
            "sensitivity_grid": grid_summaries,
        },
        grid_summaries,
        base_hub_rows,
    )


def _run_empirical_bayes_tables(
    con: duckdb.DuckDBPyConnection,
) -> tuple[dict[str, Any], pl.DataFrame, pl.DataFrame]:
    """Run unrounded Empirical Bayes Beta-Binomial MMLE on Courier & H3 Res-8 `LaDe-P` SLAs."""
    courier_df = con.execute(
        """
        SELECT
            city_code || ':' || CAST(courier_id AS VARCHAR) AS courier_key,
            city_code,
            courier_id,
            SUM(CASE WHEN ds <= '0930' THEN 1 ELSE 0 END)::BIGINT AS n_train,
            SUM(CASE WHEN ds <= '0930' AND is_late_sla_breach THEN 1 ELSE 0 END)::BIGINT AS k_train,
            SUM(CASE WHEN ds >= '1001' THEN 1 ELSE 0 END)::BIGINT AS n_oct,
            SUM(CASE WHEN ds >= '1001' AND is_late_sla_breach THEN 1 ELSE 0 END)::BIGINT AS k_oct
        FROM gold.fact_fulfillment_sla
        WHERE scenario = 'pickup'
        GROUP BY 1, 2, 3
        HAVING SUM(CASE WHEN ds <= '0930' THEN 1 ELSE 0 END) > 0
        """
    ).pl()

    h3_df = con.execute(
        """
        SELECT
            city_code || ':' || h3_res8 AS h3_key,
            city_code,
            h3_res8,
            SUM(CASE WHEN ds <= '0930' THEN 1 ELSE 0 END)::BIGINT AS n_train,
            SUM(CASE WHEN ds <= '0930' AND is_late_sla_breach THEN 1 ELSE 0 END)::BIGINT AS k_train,
            SUM(CASE WHEN ds >= '1001' THEN 1 ELSE 0 END)::BIGINT AS n_oct,
            SUM(CASE WHEN ds >= '1001' AND is_late_sla_breach THEN 1 ELSE 0 END)::BIGINT AS k_oct
        FROM gold.fact_fulfillment_sla
        WHERE scenario = 'pickup'
        GROUP BY 1, 2, 3
        HAVING SUM(CASE WHEN ds <= '0930' THEN 1 ELSE 0 END) > 0
        """
    ).pl()

    courier_metrics, courier_scored = evaluate_eb_shrinkage_out_of_time(
        courier_df, entity_col="courier_key", low_vol_threshold=20
    )
    h3_metrics, h3_scored = evaluate_eb_shrinkage_out_of_time(
        h3_df, entity_col="h3_key", low_vol_threshold=20
    )

    return (
        {
            "courier_level": courier_metrics,
            "h3_res8_level": h3_metrics,
        },
        courier_scored,
        h3_scored,
    )


def run_p2_m4_staffing_pipeline(
    settings: Settings,
    *,
    console: Console | None = None,
) -> dict[str, Any]:
    """Execute full Pillar 2 Module 4 Queueing, MILP Shift Scheduling & Empirical Bayes pipeline."""
    out = console or Console()
    t_start = time.perf_counter()

    db_path = (settings.warehouse_dir / "lade.duckdb").resolve()
    con = duckdb.connect(str(db_path))
    con.execute(f"SET memory_limit='{settings.duckdb_memory_limit}'")
    con.execute(f"SET threads={settings.duckdb_threads}")

    out.print(
        "[cyan]Step 1/3:[/cyan] Loading Train (0501-0930) & Oct (1001-1031) hub arrival waves ..."
    )
    hubs = _load_hub_arrival_matrices(con)
    out.print(f"  [green]OK[/green] Loaded {len(hubs):,} active operational dispatch hubs.")

    out.print(
        "[cyan]Step 2/3:[/cyan] Solving Time-Varying Erlang-X + HiGHS MILP across 6-point sensitivity grid ..."
    )
    staffing_res, grid_rows, hub_rows = _run_staffing_grid(hubs)
    tel = staffing_res["solver_telemetry"]
    out.print(
        f"  [green]OK[/green] Solved {tel['total_milp_instances']:,} MILPs: "
        f"{tel['total_highs_optimal']:,} OPTIMAL, {tel['total_highs_fallback']} FALLBACK "
        f"({tel['optimality_rate_pct']:.2f}%)"
    )

    out.print(
        "[cyan]Step 3/3:[/cyan] Fitting unrounded Empirical Bayes Beta-Binomial MMLE (Courier & H3 Res-8) ..."
    )
    eb_res, courier_scored, h3_scored = _run_empirical_bayes_tables(con)

    # Persist Gold tables into lade.duckdb for P2-M5 Power BI Fulfillment Control Tower
    con.execute("CREATE SCHEMA IF NOT EXISTS gold")
    for tbl_name, frame in (
        ("gold.fact_staffing_erlang_milp", pl.DataFrame(hub_rows)),
        ("gold.fact_staffing_sensitivity_grid", pl.DataFrame(grid_rows)),
        ("gold.fact_eb_courier_sla", courier_scored),
        ("gold.fact_eb_h3_sla", h3_scored),
    ):
        con.register("v_tmp_p2_m4", frame.to_arrow())
        con.execute(f"CREATE OR REPLACE TABLE {tbl_name} AS SELECT * FROM v_tmp_p2_m4")
        con.unregister("v_tmp_p2_m4")
    con.close()

    total_runtime = round(time.perf_counter() - t_start, 2)
    report: dict[str, Any] = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "module": "P2-M4",
        "total_runtime_sec": total_runtime,
        "staffing_erlang_x_milp": staffing_res,
        "empirical_bayes_sla": eb_res,
    }

    audit_path = settings.audits_dir / "p2_m4_staffing_audit.json"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out.print(f"[green]Saved P2-M4 Staffing audit:[/green] {audit_path} (total {total_runtime}s)")

    tbl = Table(title="P2-M4 Out-of-Time October Sensitivity Grid (Erlang-X MILP vs. Baselines)")
    tbl.add_column("Wage / Penalty", style="bold")
    tbl.add_column("Flat C Cost", justify="right")
    tbl.add_column("PSA C Cost", justify="right")
    tbl.add_column("SOTA X MILP", justify="right")
    tbl.add_column("vs Flat %", justify="right")
    tbl.add_column("vs PSA %", justify="right")
    tbl.add_column("SOTA SLA%", justify="right")
    tbl.add_column("HiGHS Opt", justify="right")
    for g in grid_rows:
        tbl.add_row(
            f"${g['hourly_wage_usd']:.0f}/h | ${g['sla_breach_penalty_usd']:.0f}",
            f"${g['flat_erlang_c_total_cost']:,.0f}",
            f"${g['psa_erlang_c_total_cost']:,.0f}",
            f"${g['sota_erlang_x_total_cost']:,.0f}",
            f"+{g['sota_savings_vs_flat_pct']:.1f}%",
            f"+{g['sota_savings_vs_psa_pct']:.1f}%",
            f"{g['sota_erlang_x_sla_pct']:.2f}%",
            f"{g['highs_sota_optimal']}/{g['hubs_evaluated']}",
        )
    out.print(tbl)
    return report


def main() -> int:
    settings = Settings.from_env()
    run_p2_m4_staffing_pipeline(settings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
