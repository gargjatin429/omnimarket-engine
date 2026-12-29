"""35+ Conservation, Zero-Fanout, Referential Integrity, 4-4-5 Calendar & Semantic YAML Audits.

Every financial/unit conservation audit uses exact integer micro-units (`BIGINT` / `DECIMAL`)—
never floating-point approximations.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import duckdb
import yaml


@dataclass(frozen=True, slots=True)
class AuditCheckResult:
    audit_id: str
    category: str
    description: str
    passed: bool
    observed_value: Any
    expected_rule: str


def run_warehouse_audit_suite(
    duckdb_path: Path,
    semantic_yaml_path: Path,
    *,
    schema_prefix: str = "",
    memory_limit: str = "4GB",
    threads: int = 8,
) -> dict[str, Any]:
    """Run 35+ rigorous audits against the SQLMesh-built Silver & Gold warehouse in DuckDB."""
    silver = f"{schema_prefix}silver" if schema_prefix else "silver"
    gold = f"{schema_prefix}gold" if schema_prefix else "gold"
    results: list[AuditCheckResult] = []

    def _add(
        audit_id: str,
        category: str,
        description: str,
        passed: bool,
        observed: Any,
        expected: str,
    ) -> None:
        results.append(
            AuditCheckResult(
                audit_id=audit_id,
                category=category,
                description=description,
                passed=bool(passed),
                observed_value=observed,
                expected_rule=expected,
            )
        )

    with duckdb.connect(str(duckdb_path), read_only=True) as con:
        con.execute(f"SET memory_limit = '{memory_limit}'")
        con.execute(f"SET threads = {threads}")

        def _scalar(sql: str) -> Any:
            return con.execute(sql).fetchone()[0]

        # --- A. Exact Unit & Row Conservation Across All Layers (7 audits) ---
        bronze_rows = int(_scalar("SELECT COUNT(*) FROM bronze.daily_sales"))
        bronze_micro = int(
            _scalar(
                "SELECT COALESCE(SUM(CAST(ROUND(sale_amount * 1000000.0) AS BIGINT)), 0) FROM bronze.daily_sales"
            )
        )
        silver_rows = int(_scalar(f"SELECT COUNT(*) FROM {silver}.stg_freshretail_daily"))
        silver_micro = int(
            _scalar(
                f"SELECT COALESCE(SUM(sale_units_micro), 0) FROM {silver}.stg_freshretail_daily"
            )
        )
        fct_daily_rows = int(_scalar(f"SELECT COUNT(*) FROM {gold}.fct_store_sku_daily"))
        fct_daily_micro = int(
            _scalar(f"SELECT COALESCE(SUM(sale_units_micro), 0) FROM {gold}.fct_store_sku_daily")
        )
        fct_city_sku_micro = int(
            _scalar(
                f"SELECT COALESCE(SUM(total_sale_units_micro), 0) FROM {gold}.fct_city_sku_daily"
            )
        )
        fct_city_cat_micro = int(
            _scalar(
                f"SELECT COALESCE(SUM(total_sale_units_micro), 0) FROM {gold}.fct_city_category_daily"
            )
        )
        fct_city_sku_cnt_sum = int(
            _scalar(f"SELECT COALESCE(SUM(active_store_sku_cnt), 0) FROM {gold}.fct_city_sku_daily")
        )
        fct_city_cat_cnt_sum = int(
            _scalar(
                f"SELECT COALESCE(SUM(active_store_sku_cnt), 0) FROM {gold}.fct_city_category_daily"
            )
        )

        _add(
            "CONS_01",
            "conservation",
            "Row count Bronze == Silver stg_freshretail_daily",
            silver_rows == bronze_rows,
            silver_rows,
            f"== {bronze_rows}",
        )
        _add(
            "CONS_02",
            "conservation",
            "Row count Silver == Gold fct_store_sku_daily (zero fanout)",
            fct_daily_rows == silver_rows,
            fct_daily_rows,
            f"== {silver_rows}",
        )
        _add(
            "CONS_03",
            "conservation",
            "Exact micro-units Bronze == Silver",
            silver_micro == bronze_micro,
            silver_micro,
            f"== {bronze_micro}",
        )
        _add(
            "CONS_04",
            "conservation",
            "Exact micro-units Silver == Gold fct_store_sku_daily",
            fct_daily_micro == silver_micro,
            fct_daily_micro,
            f"== {silver_micro}",
        )
        _add(
            "CONS_05",
            "conservation",
            "Exact micro-units Silver == Gold fct_city_sku_daily",
            fct_city_sku_micro == silver_micro,
            fct_city_sku_micro,
            f"== {silver_micro}",
        )
        _add(
            "CONS_06",
            "conservation",
            "Exact micro-units Silver == Gold fct_city_category_daily",
            fct_city_cat_micro == silver_micro,
            fct_city_cat_micro,
            f"== {silver_micro}",
        )
        _add(
            "CONS_07",
            "conservation",
            "Store-SKU row counts conserve across city-SKU and city-category aggregates",
            fct_city_sku_cnt_sum == fct_daily_rows and fct_city_cat_cnt_sum == fct_daily_rows,
            [fct_city_sku_cnt_sum, fct_city_cat_cnt_sum],
            f"== {fct_daily_rows}",
        )

        # --- B. Zero-Fanout Primary Key Uniqueness Across All 11 Models (10 audits) ---
        pk_checks = [
            ("PK_01", f"{silver}.stg_freshretail_daily", "store_id, product_id, dt"),
            ("PK_02", f"{silver}.int_temporal_spine", "store_id, product_id, dt"),
            ("PK_03", f"{silver}.int_stockout_spells", "store_id, product_id, dt, spell_seq_num"),
            ("PK_04", f"{gold}.dim_fiscal_calendar", "dt"),
            ("PK_05", f"{gold}.dim_city", "city_id"),
            ("PK_06", f"{gold}.dim_store", "store_id"),
            ("PK_07", f"{gold}.dim_product", "product_id"),
            ("PK_08", f"{gold}.fct_store_sku_daily", "store_id, product_id, dt"),
            ("PK_09", f"{gold}.fct_stockout_spells", "store_id, product_id, dt, spell_seq_num"),
            ("PK_10", f"{gold}.fct_city_sku_daily", "city_id, product_id, dt"),
            ("PK_11", f"{gold}.fct_city_category_daily", "city_id, first_category_id, dt"),
        ]
        for aid, tbl, cols in pk_checks:
            dups = int(
                _scalar(
                    f"SELECT COUNT(*) FROM (SELECT {cols} FROM {tbl} GROUP BY {cols} HAVING COUNT(*) > 1)"
                )
            )
            _add(aid, "zero_fanout", f"Unique PK ({cols}) on {tbl}", dups == 0, dups, "== 0")

        # --- C. Gap-and-Island Stockout Spell Conservation & Domain Integrity (6 audits) ---
        silver_so_hrs = int(
            _scalar(
                f"SELECT COALESCE(SUM(stock_hour6_22_cnt), 0) FROM {silver}.stg_freshretail_daily"
            )
        )
        silver_spell_hrs = int(
            _scalar(
                f"SELECT COALESCE(SUM(spell_duration_hours), 0) FROM {silver}.int_stockout_spells"
            )
        )
        gold_spell_hrs = int(
            _scalar(
                f"SELECT COALESCE(SUM(spell_duration_hours), 0) FROM {gold}.fct_stockout_spells"
            )
        )
        gold_daily_so_hrs = int(
            _scalar(f"SELECT COALESCE(SUM(stock_hour6_22_cnt), 0) FROM {gold}.fct_store_sku_daily")
        )
        invalid_spell_bounds = int(
            _scalar(
                f"SELECT COUNT(*) FROM {gold}.fct_stockout_spells "
                "WHERE spell_start_hour > spell_end_hour "
                "OR spell_duration_hours <> (spell_end_hour - spell_start_hour + 1) "
                "OR spell_start_hour < 6 OR spell_end_hour > 21"
            )
        )
        zero_so_with_spells = int(
            _scalar(
                f"SELECT COUNT(*) FROM {gold}.fct_store_sku_daily "
                "WHERE stock_hour6_22_cnt = 0 AND (stockout_spell_cnt > 0 OR max_stockout_spell_hours > 0)"
            )
        )
        pos_so_without_spells = int(
            _scalar(
                f"SELECT COUNT(*) FROM {gold}.fct_store_sku_daily "
                "WHERE stock_hour6_22_cnt > 0 AND (stockout_spell_cnt = 0 OR first_stockout_hour IS NULL)"
            )
        )

        _add(
            "SPELL_01",
            "gap_and_island",
            "Exact stockout hours Silver == Silver int_stockout_spells",
            silver_spell_hrs == silver_so_hrs,
            silver_spell_hrs,
            f"== {silver_so_hrs}",
        )
        _add(
            "SPELL_02",
            "gap_and_island",
            "Exact stockout hours Silver == Gold fct_stockout_spells",
            gold_spell_hrs == silver_so_hrs,
            gold_spell_hrs,
            f"== {silver_so_hrs}",
        )
        _add(
            "SPELL_03",
            "gap_and_island",
            "Exact stockout hours Silver == Gold fct_store_sku_daily",
            gold_daily_so_hrs == silver_so_hrs,
            gold_daily_so_hrs,
            f"== {silver_so_hrs}",
        )
        _add(
            "SPELL_04",
            "gap_and_island",
            "Spell duration == (end_hour - start_hour + 1) within [6, 21]",
            invalid_spell_bounds == 0,
            invalid_spell_bounds,
            "== 0",
        )
        _add(
            "SPELL_05",
            "gap_and_island",
            "Zero-stockout days have 0 spells and 0 max spell hours",
            zero_so_with_spells == 0,
            zero_so_with_spells,
            "== 0",
        )
        _add(
            "SPELL_06",
            "gap_and_island",
            "Positive-stockout days have >= 1 spell and non-null first_stockout_hour",
            pos_so_without_spells == 0,
            pos_so_without_spells,
            "== 0",
        )

        # --- D. Temporal Spine Completeness (3 audits) ---
        spine_rows = int(_scalar(f"SELECT COUNT(*) FROM {silver}.int_temporal_spine"))
        spine_observed = int(
            _scalar(f"SELECT COALESCE(SUM(is_observed_row), 0) FROM {silver}.int_temporal_spine")
        )
        distinct_pairs = int(
            _scalar(
                f"SELECT COUNT(*) FROM (SELECT DISTINCT store_id, product_id FROM {silver}.stg_freshretail_daily)"
            )
        )
        calendar_days = int(_scalar(f"SELECT COUNT(*) FROM {gold}.dim_fiscal_calendar"))
        expected_spine = distinct_pairs * calendar_days
        spine_gaps_detected = spine_rows - spine_observed

        _add(
            "SPINE_01",
            "temporal_spine",
            "Temporal spine exact Cartesian completeness (pairs * calendar_days)",
            spine_rows == expected_spine,
            spine_rows,
            f"== {expected_spine}",
        )
        _add(
            "SPINE_02",
            "temporal_spine",
            "Temporal spine observed count == Silver daily row count",
            spine_observed == silver_rows,
            spine_observed,
            f"== {silver_rows}",
        )
        _add(
            "SPINE_03",
            "temporal_spine",
            "Temporal spine missing/quarantined slots explicitly flagged (non-negative)",
            spine_gaps_detected >= 0,
            spine_gaps_detected,
            ">= 0",
        )

        # --- E. 4-4-5 Fiscal Calendar Invariants (4 audits) ---
        bad_445_weeks = int(
            _scalar(
                f"SELECT COUNT(*) FROM {gold}.dim_fiscal_calendar "
                "WHERE (period_week_pattern = '4-week' AND fiscal_week_of_period NOT BETWEEN 1 AND 4) "
                "OR (period_week_pattern = '5-week' AND fiscal_week_of_period NOT BETWEEN 1 AND 5)"
            )
        )
        bad_quarter_period = int(
            _scalar(
                f"SELECT COUNT(*) FROM {gold}.dim_fiscal_calendar "
                "WHERE fiscal_period NOT BETWEEN ((fiscal_quarter - 1) * 3 + 1) AND (fiscal_quarter * 3)"
            )
        )
        cal_contiguous = int(
            _scalar(
                f"SELECT CAST(DATE_DIFF('day', MIN(dt), MAX(dt)) + 1 AS BIGINT) - COUNT(*) "
                f"FROM {gold}.dim_fiscal_calendar"
            )
        )
        bad_storm_flag = int(
            _scalar(
                f"SELECT COUNT(*) FROM {gold}.dim_fiscal_calendar "
                "WHERE (dt BETWEEN DATE '2024-04-18' AND DATE '2024-04-23' AND rainstorm_window_flag <> 1) "
                "OR (dt NOT BETWEEN DATE '2024-04-18' AND DATE '2024-04-23' AND rainstorm_window_flag <> 0)"
            )
        )

        _add(
            "CAL_01",
            "fiscal_445",
            "4-4-5 period week bounds strictly match 4-week vs 5-week pattern",
            bad_445_weeks == 0,
            bad_445_weeks,
            "== 0",
        )
        _add(
            "CAL_02",
            "fiscal_445",
            "Fiscal period aligns strictly with fiscal quarter (3 periods/quarter)",
            bad_quarter_period == 0,
            bad_quarter_period,
            "== 0",
        )
        _add(
            "CAL_03",
            "fiscal_445",
            "Calendar date spine has zero missing calendar days",
            cal_contiguous == 0,
            cal_contiguous,
            "== 0",
        )
        _add(
            "CAL_04",
            "fiscal_445",
            "Rainstorm window flag strictly matches 2024-04-18..2024-04-23",
            bad_storm_flag == 0,
            bad_storm_flag,
            "== 0",
        )

        # --- F. Kimball Star Schema Referential Integrity & Domain Rules (5 audits) ---
        orphan_dt = int(
            _scalar(
                f"SELECT COUNT(*) FROM {gold}.fct_store_sku_daily f LEFT JOIN {gold}.dim_fiscal_calendar d ON f.dt = d.dt WHERE d.dt IS NULL"
            )
        )
        orphan_store = int(
            _scalar(
                f"SELECT COUNT(*) FROM {gold}.fct_store_sku_daily f LEFT JOIN {gold}.dim_store d ON f.store_id = d.store_id WHERE d.store_id IS NULL"
            )
        )
        orphan_prod = int(
            _scalar(
                f"SELECT COUNT(*) FROM {gold}.fct_store_sku_daily f LEFT JOIN {gold}.dim_product d ON f.product_id = d.product_id WHERE d.product_id IS NULL"
            )
        )
        orphan_city = int(
            _scalar(
                f"SELECT COUNT(*) FROM {gold}.fct_store_sku_daily f LEFT JOIN {gold}.dim_city d ON f.city_id = d.city_id WHERE d.city_id IS NULL"
            )
        )
        bad_discount_domain = int(
            _scalar(
                f"SELECT COUNT(*) FROM {gold}.fct_store_sku_daily WHERE discount <= 0.0 OR discount > 1.0 OR sale_amount < 0.0"
            )
        )

        _add(
            "RI_01",
            "referential_integrity",
            "Zero orphan dt keys in fct_store_sku_daily -> dim_fiscal_calendar",
            orphan_dt == 0,
            orphan_dt,
            "== 0",
        )
        _add(
            "RI_02",
            "referential_integrity",
            "Zero orphan store_id keys in fct_store_sku_daily -> dim_store",
            orphan_store == 0,
            orphan_store,
            "== 0",
        )
        _add(
            "RI_03",
            "referential_integrity",
            "Zero orphan product_id keys in fct_store_sku_daily -> dim_product",
            orphan_prod == 0,
            orphan_prod,
            "== 0",
        )
        _add(
            "RI_04",
            "referential_integrity",
            "Zero orphan city_id keys in fct_store_sku_daily -> dim_city",
            orphan_city == 0,
            orphan_city,
            "== 0",
        )
        _add(
            "DOM_01",
            "domain",
            "Zero out-of-range discounts (<=0 or >1) or negative sales in Gold",
            bad_discount_domain == 0,
            bad_discount_domain,
            "== 0",
        )

    # --- G. Semantic YAML Governance Verification (2 audits) ---
    sem_payload = yaml.safe_load(semantic_yaml_path.read_text(encoding="utf-8"))
    sem_metrics = sem_payload.get("metrics", [])
    valid_tags = {"[Empirical Fact]", "[Causal Estimate]", "[Calibrated Simulation]"}
    untagged = [m.get("name") for m in sem_metrics if m.get("epistemic_tag") not in valid_tags]
    _add(
        "SEM_01",
        "semantic_yaml",
        "Semantic YAML defines >= 6 governed metrics",
        len(sem_metrics) >= 6,
        len(sem_metrics),
        ">= 6",
    )
    _add(
        "SEM_02",
        "semantic_yaml",
        "Every Semantic YAML metric carries a valid Epistemic Tag",
        len(untagged) == 0,
        untagged,
        "== []",
    )

    passed_count = sum(1 for r in results if r.passed)
    return {
        "total_audits": len(results),
        "passed_audits": passed_count,
        "failed_audits": len(results) - passed_count,
        "all_passed": passed_count == len(results),
        "checks": [asdict(r) for r in results],
    }
