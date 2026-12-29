"""SQLGlot AST Column-Level Lineage & Comprehensive Conservation/Zero-Fanout Audits for Pillar 2."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import duckdb
import sqlglot
from sqlglot import exp

_MODEL_BLOCK_RE = re.compile(r"MODEL\s*\(.*?\)\s*;", re.DOTALL | re.IGNORECASE)


def extract_sqlmesh_model_lineage(models_dir: Path) -> dict[str, Any]:
    """Parse every SQLMesh SQL model via SQLGlot AST to map table & column lineage."""
    model_lineage: dict[str, Any] = {}
    for sql_file in sorted(models_dir.rglob("*.sql")):
        raw_text = sql_file.read_text(encoding="utf-8")
        name_match = re.search(r"name\s+([a-zA-Z0-9_.]+)", raw_text)
        model_name = name_match.group(1) if name_match else sql_file.stem

        body = _MODEL_BLOCK_RE.sub("", raw_text).strip().rstrip(";")
        parsed = sqlglot.parse_one(body, read="duckdb")

        upstream_tables = sorted(
            {
                f"{t.db}.{t.name}" if t.db else t.name
                for t in parsed.find_all(exp.Table)
                if t.name
                and t.name not in {cte.alias for cte in parsed.find_all(exp.CTE) if cte.alias}
            }
        )

        output_columns: dict[str, list[str]] = {}
        if isinstance(parsed, exp.Select):
            for proj in parsed.expressions:
                alias = proj.alias_or_name
                refs = sorted({col.name for col in proj.find_all(exp.Column) if col.name})
                output_columns[alias] = refs

        model_lineage[model_name] = {
            "file": sql_file.relative_to(models_dir.parent).as_posix(),
            "upstream_tables": upstream_tables,
            "output_column_count": len(output_columns),
            "output_columns": output_columns,
        }

    return {
        "model_count": len(model_lineage),
        "models": model_lineage,
    }


def run_lade_warehouse_audits(
    con: duckdb.DuckDBPyConnection,
    *,
    expected_clean_rows: int | None = None,
) -> dict[str, Any]:
    """Execute conservation, zero-fanout, dwell-inflation, and sensitivity audits on `gold.*`."""
    checks: list[dict[str, Any]] = []

    def _add(name: str, passed: bool, observed: Any, expected: Any) -> None:
        checks.append(
            {
                "check": name,
                "passed": bool(passed),
                "observed": observed,
                "expected": expected,
            }
        )

    # 1. Exact row conservation: Bronze -> Silver -> Gold fact_fulfillment_sla
    bronze_n = int(con.execute("SELECT COUNT(*) FROM bronze.lade_events").fetchone()[0])  # type: ignore[index]
    silver_n = int(con.execute("SELECT COUNT(*) FROM silver.int_lade_business_dwell").fetchone()[0])  # type: ignore[index]
    gold_n = int(con.execute("SELECT COUNT(*) FROM gold.fact_fulfillment_sla").fetchone()[0])  # type: ignore[index]
    h3_sum_n = int(
        con.execute("SELECT SUM(order_count) FROM gold.fact_h3_hourly_ops").fetchone()[0]
    )  # type: ignore[index]
    courier_sum_n = int(
        con.execute("SELECT SUM(lifetime_orders) FROM gold.dim_courier").fetchone()[0]
    )  # type: ignore[index]
    zone_sum_n = int(con.execute("SELECT SUM(total_orders) FROM gold.dim_h3_zone").fetchone()[0])  # type: ignore[index]

    _add("bronze_to_silver_row_conservation", bronze_n == silver_n, silver_n, bronze_n)
    _add("silver_to_gold_fact_row_conservation", silver_n == gold_n, gold_n, silver_n)
    _add("gold_h3_hourly_sum_conservation", h3_sum_n == gold_n, h3_sum_n, gold_n)
    _add("dim_courier_order_conservation", courier_sum_n == gold_n, courier_sum_n, gold_n)
    _add("dim_h3_zone_order_conservation", zone_sum_n == gold_n, zone_sum_n, gold_n)
    if expected_clean_rows is not None:
        _add(
            "expected_clean_rows_exact", gold_n == expected_clean_rows, gold_n, expected_clean_rows
        )

    # 2. Exact INT64 time conservation: active_dwell_sec + off_hours_elapsed_sec == raw_elapsed_sec
    bad_time = int(
        con.execute(
            """
            SELECT COUNT(*) FROM gold.fact_fulfillment_sla
            WHERE active_dwell_sec < 0
               OR off_hours_elapsed_sec < 0
               OR (active_dwell_sec + off_hours_elapsed_sec) <> raw_elapsed_sec
            """
        ).fetchone()[0]  # type: ignore[index]
    )
    _add("exact_int64_dwell_time_conservation", bad_time == 0, bad_time, 0)

    # 3. Sum conservation between fact_fulfillment_sla and fact_h3_hourly_ops
    fact_sec = con.execute(
        "SELECT SUM(raw_elapsed_sec)::HUGEINT, SUM(active_dwell_sec)::HUGEINT FROM gold.fact_fulfillment_sla"
    ).fetchone()
    hourly_sec = con.execute(
        "SELECT SUM(sum_raw_elapsed_sec)::HUGEINT, SUM(sum_active_dwell_sec)::HUGEINT FROM gold.fact_h3_hourly_ops"
    ).fetchone()
    assert fact_sec is not None
    assert hourly_sec is not None
    _add(
        "hourly_agg_raw_sec_exact_conservation",
        int(fact_sec[0]) == int(hourly_sec[0]),
        int(hourly_sec[0]),
        int(fact_sec[0]),
    )
    _add(
        "hourly_agg_active_sec_exact_conservation",
        int(fact_sec[1]) == int(hourly_sec[1]),
        int(hourly_sec[1]),
        int(fact_sec[1]),
    )

    # 4. Zero-fanout uniqueness checks on dimensions
    dup_city = int(
        con.execute("SELECT COUNT(*) - COUNT(DISTINCT city_code) FROM gold.dim_city").fetchone()[0]  # type: ignore[index]
    )
    dup_h3 = int(
        con.execute(
            "SELECT COUNT(*) - COUNT(DISTINCT city_code || '|' || h3_res8) FROM gold.dim_h3_zone"
        ).fetchone()[0]  # type: ignore[index]
    )
    dup_courier = int(
        con.execute(
            "SELECT COUNT(*) - COUNT(DISTINCT city_code || '|' || CAST(courier_id AS VARCHAR)) FROM gold.dim_courier"
        ).fetchone()[0]  # type: ignore[index]
    )
    _add("dim_city_zero_fanout", dup_city == 0, dup_city, 0)
    _add("dim_h3_zone_zero_fanout", dup_h3 == 0, dup_h3, 0)
    _add("dim_courier_zero_fanout", dup_courier == 0, dup_courier, 0)

    # 5. Off-hours-only orders are NOT silently clamped to 0 effective_dwell_min
    silently_zeroed = int(
        con.execute(
            """
            SELECT COUNT(*) FROM gold.fact_fulfillment_sla
            WHERE is_off_hours_only AND effective_dwell_min <= 0
            """
        ).fetchone()[0]  # type: ignore[index]
    )
    _add("off_hours_orders_not_silently_zeroed", silently_zeroed == 0, silently_zeroed, 0)

    # 6. Empirical summary metrics (Naive vs. 08:00-20:00 Primary vs. Mon-Fri/Holiday Sensitivity)
    metrics_row = con.execute(
        """
        SELECT
            AVG(raw_elapsed_min) AS mean_raw_min,
            AVG(effective_dwell_min) AS mean_effective_min,
            AVG(CASE WHEN is_overnight_span THEN raw_elapsed_min END) AS overnight_raw_min,
            AVG(CASE WHEN is_overnight_span THEN effective_dwell_min END) AS overnight_effective_min,
            SUM(CASE WHEN is_off_hours_only THEN 1 ELSE 0 END)::BIGINT AS off_hours_only_rows,
            SUM(CASE WHEN is_weekend_2022 OR is_china_holiday_2022 THEN 1 ELSE 0 END)::BIGINT AS weekend_or_holiday_rows,
            AVG(CAST(sensitivity_weekday_nonholiday_dwell_sec AS DOUBLE) / 60.0) AS sensitivity_mon_fri_mean_min,
            SUM(CASE WHEN scenario = 'pickup' AND is_late_sla_breach THEN 1 ELSE 0 END)::BIGINT AS pickup_late_rows,
            SUM(CASE WHEN scenario = 'pickup' AND early_pickup_flag THEN 1 ELSE 0 END)::BIGINT AS pickup_early_rows,
            SUM(CASE WHEN scenario = 'pickup' THEN 1 ELSE 0 END)::BIGINT AS pickup_total_rows
        FROM gold.fact_fulfillment_sla
        """
    ).fetchone()
    assert metrics_row is not None

    road_join_row = con.execute(
        """
        SELECT
            COUNT(*)::BIGINT AS total_h3_zones,
            SUM(CASE WHEN road_segment_count > 0 THEN 1 ELSE 0 END)::BIGINT AS zones_with_roads,
            SUM(total_orders)::BIGINT AS total_orders,
            SUM(CASE WHEN road_segment_count > 0 THEN total_orders ELSE 0 END)::BIGINT AS orders_in_zones_with_roads
        FROM gold.dim_h3_zone
        """
    ).fetchone()
    assert road_join_row is not None

    h3_hourly_rows = int(con.execute("SELECT COUNT(*) FROM gold.fact_h3_hourly_ops").fetchone()[0])  # type: ignore[index]

    ov_raw = float(metrics_row[2]) if metrics_row[2] is not None else 0.0
    ov_eff = float(metrics_row[3]) if metrics_row[3] is not None else 1.0
    p_tot = max(1, int(metrics_row[9]))

    summary = {
        "gold_fact_fulfillment_sla_rows": gold_n,
        "gold_fact_h3_hourly_ops_rows": h3_hourly_rows,
        "mean_naive_raw_elapsed_min": round(float(metrics_row[0]), 2),
        "mean_primary_effective_dwell_min": round(float(metrics_row[1]), 2),
        "overnight_mean_naive_raw_min": round(ov_raw, 2),
        "overnight_mean_effective_dwell_min": round(ov_eff, 2),
        "overnight_naive_inflation_ratio": round(ov_raw / ov_eff, 2) if ov_eff > 0 else None,
        "off_hours_only_rows": int(metrics_row[4]),
        "off_hours_only_pct": round(int(metrics_row[4]) / max(1, gold_n) * 100.0, 2),
        "weekend_or_holiday_rows_2022": int(metrics_row[5]),
        "weekend_or_holiday_pct_2022": round(int(metrics_row[5]) / max(1, gold_n) * 100.0, 2),
        "sensitivity_mon_fri_nonholiday_mean_min": round(float(metrics_row[6]), 2),
        "pickup_true_late_breach_pct": round(int(metrics_row[7]) / p_tot * 100.0, 2),
        "pickup_early_pct": round(int(metrics_row[8]) / p_tot * 100.0, 2),
        "roads_h3_zone_coverage": {
            "total_order_h3_zones": int(road_join_row[0]),
            "zones_with_osm_roads": int(road_join_row[1]),
            "zone_coverage_pct": round(
                int(road_join_row[1]) / max(1, int(road_join_row[0])) * 100.0, 2
            ),
            "order_weighted_road_coverage_pct": round(
                int(road_join_row[3]) / max(1, int(road_join_row[2])) * 100.0, 2
            ),
        },
    }

    all_passed = all(c["passed"] for c in checks)
    return {
        "all_passed": all_passed,
        "passed_count": sum(1 for c in checks if c["passed"]),
        "total_checks": len(checks),
        "checks": checks,
        "empirical_summary": summary,
    }
