"""Lean Gold Semantic Parquet Exporter & Analytical VertiPaq Memory Estimator for Pillar 2 (`P2-M5`).

Exports 12 conformed Gold tables from `data/warehouse/lade.duckdb` into `data/gold/lade_semantic/`
(strictly excluding the 10.65M raw order-leg table from VertiPaq to stay far below `< 350 MB`),
while asserting exact INT64 control-total parity against `gold.fact_fulfillment_sla`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import duckdb
import polars as pl

SEMANTIC_TABLES: tuple[str, ...] = (
    "dim_city",
    "dim_h3_zone",
    "dim_courier",
    "fact_h3_hourly_ops",
    "fact_eta_ablation",
    "fact_conformal_eta_strata",
    "fact_rvine_tail_risk",
    "fact_staffing_erlang_milp",
    "fact_staffing_sensitivity_grid",
    "fact_eb_courier_sla",
    "fact_eb_h3_sla",
    "fact_trajectory_kinematics_summary",
)

VERTIPAQ_BUDGET_MB: float = 350.0


def _estimate_vertipaq_table_mb(parquet_path: Path) -> dict[str, Any]:
    """Analytical VertiPaq RAM estimator (dictionary + bit-packed column store + 1.35x overhead)."""
    df = pl.read_parquet(parquet_path)
    n_rows = df.height
    total_bytes = 0.0
    for col_name in df.columns:
        s = df[col_name]
        n_distinct = max(1, s.n_unique())
        bits_per_row = max(1, math.ceil(math.log2(n_distinct + 1)))
        data_bytes = (n_rows * bits_per_row) / 8.0
        # Dictionary size estimate
        if s.dtype in (pl.Utf8, pl.String):
            avg_len = float(s.str.len_bytes().mean() or 12.0)
            dict_bytes = n_distinct * (avg_len + 16.0)
        else:
            dict_bytes = n_distinct * 16.0
        total_bytes += (data_bytes + dict_bytes) * 1.35

    est_mb = total_bytes / (1024.0 * 1024.0)
    return {
        "table": parquet_path.stem,
        "rows": n_rows,
        "columns": len(df.columns),
        "parquet_mb": round(parquet_path.stat().st_size / (1024.0 * 1024.0), 3),
        "estimated_vertipaq_mb": round(est_mb, 3),
    }


def export_lade_semantic_gold(
    db_path: Path,
    export_dir: Path,
    *,
    memory_limit: str = "4GB",
    threads: int = 8,
) -> dict[str, Any]:
    """Export all 12 lean Gold tables and verify exact INT64 control totals + `< 350 MB` VertiPaq."""
    export_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db_path), read_only=True)
    con.execute(f"SET memory_limit='{memory_limit}'")
    con.execute(f"SET threads={threads}")

    # Authoritative INT64 control totals from gold.fact_fulfillment_sla
    ctrl = con.execute(
        """
        SELECT
            COUNT(*)::BIGINT,
            SUM(raw_elapsed_sec)::HUGEINT,
            SUM(active_dwell_sec)::HUGEINT
        FROM gold.fact_fulfillment_sla
        """
    ).fetchone()
    assert ctrl is not None
    expected_orders = int(ctrl[0])
    expected_raw_sec = int(ctrl[1])
    expected_active_sec = int(ctrl[2])

    table_stats: list[dict[str, Any]] = []
    for tbl in SEMANTIC_TABLES:
        out_path = export_dir / f"{tbl}.parquet"
        out_sql = out_path.as_posix().replace("'", "''")
        if tbl == "fact_h3_hourly_ops":
            # Cast HUGEINT sums to BIGINT for native Power BI / Parquet Int64 compatibility
            con.execute(
                f"""
                COPY (
                    SELECT
                        scenario,
                        city_code,
                        h3_res7,
                        ds,
                        accept_hour::INTEGER AS accept_hour,
                        is_weekend_2022,
                        is_china_holiday_2022,
                        order_count::BIGINT AS order_count,
                        active_couriers::BIGINT AS active_couriers,
                        sum_raw_elapsed_sec::BIGINT AS sum_raw_elapsed_sec,
                        sum_active_dwell_sec::BIGINT AS sum_active_dwell_sec,
                        sum_off_hours_elapsed_sec::BIGINT AS sum_off_hours_elapsed_sec,
                        overnight_count::BIGINT AS overnight_count,
                        off_hours_only_count::BIGINT AS off_hours_only_count,
                        benign_gps_skew_count::BIGINT AS benign_gps_skew_count,
                        early_pickup_count::BIGINT AS early_pickup_count,
                        late_breach_count::BIGINT AS late_breach_count,
                        p50_effective_dwell_min::DOUBLE AS p50_effective_dwell_min,
                        p95_effective_dwell_min::DOUBLE AS p95_effective_dwell_min,
                        mean_accept_to_stop_km::DOUBLE AS mean_accept_to_stop_km
                    FROM gold.fact_h3_hourly_ops
                ) TO '{out_sql}' (FORMAT PARQUET, COMPRESSION ZSTD)
                """
            )
        else:
            con.execute(
                f"COPY (SELECT * FROM gold.{tbl}) TO '{out_sql}' (FORMAT PARQUET, COMPRESSION ZSTD)"
            )
        table_stats.append(_estimate_vertipaq_table_mb(out_path))

    con.close()

    # Optional lean 10-gate SLA triage table (verbatim from p2_m5_bi_qa_audit.json if present)
    audits_p2 = export_dir.parent.parent / "audits" / "p2_m5_bi_qa_audit.json"
    if audits_p2.is_file():
        gates = json.loads(audits_p2.read_text(encoding="utf-8"))["incident_triage"]["gates"]
        triage_df = pl.DataFrame(
            {
                "gate_ordinal": list(range(1, len(gates) + 1)),
                "gate_id": [g["gate_id"] for g in gates],
                "module_name": [g["module"] for g in gates],
                "status_label": [g["status"] for g in gates],
                "passed_flag": [1 if g["passed"] else 0 for g in gates],
                "status_hex": ["#15803D" if g["passed"] else "#B91C1C" for g in gates],
                "diagnosis": [g["diagnosis"] for g in gates],
            }
        )
        triage_path = export_dir / "fact_incident_triage_gates.parquet"
        triage_df.write_parquet(triage_path, compression="zstd")
        table_stats.append(_estimate_vertipaq_table_mb(triage_path))

    # Verify exported fact_h3_hourly_ops.parquet matches gold.fact_fulfillment_sla bit-for-bit!
    h3_exp = pl.read_parquet(
        export_dir / "fact_h3_hourly_ops.parquet",
        columns=["order_count", "sum_raw_elapsed_sec", "sum_active_dwell_sec"],
    )
    obs_orders = int(h3_exp["order_count"].sum())
    obs_raw_sec = int(h3_exp["sum_raw_elapsed_sec"].sum())
    obs_active_sec = int(h3_exp["sum_active_dwell_sec"].sum())

    total_parquet_mb = round(sum(t["parquet_mb"] for t in table_stats), 2)
    total_vertipaq_mb = round(sum(t["estimated_vertipaq_mb"] for t in table_stats), 2)

    return {
        "export_dir": export_dir.as_posix(),
        "table_count": len(table_stats),
        "total_parquet_mb": total_parquet_mb,
        "estimated_vertipaq_mb": total_vertipaq_mb,
        "vertipaq_budget_mb": VERTIPAQ_BUDGET_MB,
        "within_vertipaq_budget": total_vertipaq_mb < VERTIPAQ_BUDGET_MB,
        "control_totals": {
            "expected_orders": expected_orders,
            "exported_orders": obs_orders,
            "expected_raw_elapsed_sec": expected_raw_sec,
            "exported_raw_elapsed_sec": obs_raw_sec,
            "expected_active_dwell_sec": expected_active_sec,
            "exported_active_dwell_sec": obs_active_sec,
            "exact_int64_zero_drift": (
                obs_orders == expected_orders
                and obs_raw_sec == expected_raw_sec
                and obs_active_sec == expected_active_sec
            ),
        },
        "tables": table_stats,
    }
