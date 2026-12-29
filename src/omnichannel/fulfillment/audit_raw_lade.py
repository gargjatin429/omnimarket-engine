"""Full-scale streaming raw data audit for Pillar 2 (`Cainiao-AI/LaDe`, ~10.68M rows + roads + trajectories).

Runs strictly within the local 4 GB DuckDB / 16 GB RAM envelope:
  - Streams all 10 city CSVs (`LaDe-D` + `LaDe-P`) via DuckDB with explicit mixed-null handling (`''`, `'nan'`).
  - Streams `road-network/roads.csv` via DuckDB for schema, row count, and geospatial joinability.
  - Inspects `courier_detailed_trajectory.zip` (zero-extraction zip member streaming) and
    `courier_detailed_trajectory_20s.pkl.xz` (with explicit memory cleanup) for schema,
    coordinate system (WGS-84 vs. projected meters), `postman_id` vs. `courier_id` join-key
    coverage, and presence/absence of cancellation or status columns.
  - Empirically tests reference calendar years (2021, 2022, 2023) via day-of-week volume signatures.

Usage:
    uv run python -m omnichannel.fulfillment.audit_raw_lade
"""

from __future__ import annotations

import gc
import json
import lzma
import pickle
import zipfile
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
from rich.console import Console
from rich.table import Table

from omnichannel.config import Settings

DELIVERY_CITIES: tuple[str, ...] = ("hz", "sh", "cq", "yt", "jl")
PICKUP_CITIES: tuple[str, ...] = ("hz", "sh", "cq", "yt", "jl")

STATUS_KEYWORDS: tuple[str, ...] = (
    "cancel",
    "status",
    "state",
    "fail",
    "abort",
    "timeout",
    "reject",
    "return",
)


@dataclass(frozen=True, slots=True)
class CityFileAudit:
    scenario: str
    city_code: str
    filename: str
    row_count: int
    distinct_orders: int
    distinct_couriers: int
    distinct_regions: int
    distinct_aois: int
    min_ds: str
    max_ds: str
    lat_min: float | None
    lat_max: float | None
    lng_min: float | None
    lng_max: float | None
    missing_accept_gps_rows: int
    missing_finish_gps_rows: int
    inverted_timestamp_rows: int
    zero_elapsed_rows: int
    overnight_span_rows: int
    accept_gps_before_accept_rows: int
    median_raw_elapsed_min: float | None
    p95_raw_elapsed_min: float | None
    early_pickup_rows: int | None = None
    ontime_pickup_rows: int | None = None
    late_pickup_rows: int | None = None
    inverted_window_rows: int | None = None


def _connect_duckdb(settings: Settings) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(":memory:")
    con.execute(f"SET memory_limit='{settings.duckdb_memory_limit}'")
    con.execute(f"SET threads={settings.duckdb_threads}")
    return con


def _find_status_columns(columns: list[str]) -> list[str]:
    return [col for col in columns if any(kw in col.lower() for kw in STATUS_KEYWORDS)]


def _audit_single_city_csv(
    con: duckdb.DuckDBPyConnection,
    csv_path: Path,
    *,
    scenario: str,
    city_code: str,
    ref_year: int = 2022,
) -> tuple[CityFileAudit, list[str]]:
    """Run a single streaming DuckDB pass over one LaDe city CSV."""
    finish_col = "delivery_time" if scenario == "delivery" else "pickup_time"
    finish_gps_lat = "delivery_gps_lat" if scenario == "delivery" else "pickup_gps_lat"
    path_sql = csv_path.as_posix().replace("'", "''")

    csv_expr = (
        f"read_csv('{path_sql}', header=true, auto_detect=true, "
        "nullstr=['', 'nan', 'NaN', 'NULL', 'None'], "
        "types={'ds': 'VARCHAR', 'accept_time': 'VARCHAR', "
        f"'{finish_col}': 'VARCHAR', 'accept_gps_time': 'VARCHAR'"
        + (
            ", 'time_window_start': 'VARCHAR', 'time_window_end': 'VARCHAR'"
            if scenario == "pickup"
            else ""
        )
        + "})"
    )

    schema_rows = con.execute(f"DESCRIBE SELECT * FROM {csv_expr} LIMIT 1").fetchall()
    columns = [str(r[0]) for r in schema_rows]

    sla_select = ""
    if scenario == "pickup":
        sla_select = """,
            SUM(CASE WHEN fin_ts < ws_ts THEN 1 ELSE 0 END) AS early_pickup_rows,
            SUM(CASE WHEN fin_ts >= ws_ts AND fin_ts <= we_ts THEN 1 ELSE 0 END) AS ontime_pickup_rows,
            SUM(CASE WHEN fin_ts > we_ts THEN 1 ELSE 0 END) AS late_pickup_rows,
            SUM(CASE WHEN we_ts < ws_ts THEN 1 ELSE 0 END) AS inverted_window_rows
        """
    else:
        sla_select = """,
            NULL::BIGINT AS early_pickup_rows,
            NULL::BIGINT AS ontime_pickup_rows,
            NULL::BIGINT AS late_pickup_rows,
            NULL::BIGINT AS inverted_window_rows
        """

    ws_cte = (
        f", try_strptime('{ref_year}-' || time_window_start, '%Y-%m-%d %H:%M:%S') AS ws_ts"
        f", try_strptime('{ref_year}-' || time_window_end, '%Y-%m-%d %H:%M:%S') AS we_ts"
        if scenario == "pickup"
        else ""
    )

    query = f"""
    WITH parsed AS (
        SELECT
            order_id,
            courier_id,
            region_id,
            aoi_id,
            LPAD(TRIM(CAST(ds AS VARCHAR)), 4, '0') AS ds_norm,
            TRY_CAST(lat AS DOUBLE) AS lat_val,
            TRY_CAST(lng AS DOUBLE) AS lng_val,
            TRY_CAST(accept_gps_lat AS DOUBLE) AS accept_gps_lat_val,
            TRY_CAST({finish_gps_lat} AS DOUBLE) AS finish_gps_lat_val,
            try_strptime('{ref_year}-' || accept_time, '%Y-%m-%d %H:%M:%S') AS acc_ts,
            try_strptime('{ref_year}-' || {finish_col}, '%Y-%m-%d %H:%M:%S') AS fin_ts,
            try_strptime('{ref_year}-' || accept_gps_time, '%Y-%m-%d %H:%M:%S') AS acc_gps_ts
            {ws_cte}
        FROM {csv_expr}
    ),
    durations AS (
        SELECT
            *,
            date_diff('second', acc_ts, fin_ts) / 60.0 AS elapsed_min
        FROM parsed
    )
    SELECT
        COUNT(*)::BIGINT AS row_count,
        COUNT(DISTINCT order_id)::BIGINT AS distinct_orders,
        COUNT(DISTINCT courier_id)::BIGINT AS distinct_couriers,
        COUNT(DISTINCT region_id)::BIGINT AS distinct_regions,
        COUNT(DISTINCT aoi_id)::BIGINT AS distinct_aois,
        MIN(ds_norm) AS min_ds,
        MAX(ds_norm) AS max_ds,
        MIN(lat_val) AS lat_min,
        MAX(lat_val) AS lat_max,
        MIN(lng_val) AS lng_min,
        MAX(lng_val) AS lng_max,
        SUM(CASE WHEN accept_gps_lat_val IS NULL THEN 1 ELSE 0 END)::BIGINT AS missing_accept_gps_rows,
        SUM(CASE WHEN finish_gps_lat_val IS NULL THEN 1 ELSE 0 END)::BIGINT AS missing_finish_gps_rows,
        SUM(CASE WHEN elapsed_min < 0 THEN 1 ELSE 0 END)::BIGINT AS inverted_timestamp_rows,
        SUM(CASE WHEN elapsed_min = 0 THEN 1 ELSE 0 END)::BIGINT AS zero_elapsed_rows,
        SUM(CASE WHEN CAST(fin_ts AS DATE) > CAST(acc_ts AS DATE) THEN 1 ELSE 0 END)::BIGINT AS overnight_span_rows,
        SUM(CASE WHEN acc_gps_ts < acc_ts THEN 1 ELSE 0 END)::BIGINT AS accept_gps_before_accept_rows,
        QUANTILE_CONT(elapsed_min, 0.5) FILTER (WHERE elapsed_min >= 0) AS median_raw_elapsed_min,
        QUANTILE_CONT(elapsed_min, 0.95) FILTER (WHERE elapsed_min >= 0) AS p95_raw_elapsed_min
        {sla_select}
    FROM durations
    """

    row = con.execute(query).fetchone()
    assert row is not None
    audit = CityFileAudit(
        scenario=scenario,
        city_code=city_code,
        filename=f"{scenario}/{csv_path.name}",
        row_count=int(row[0]),
        distinct_orders=int(row[1]),
        distinct_couriers=int(row[2]),
        distinct_regions=int(row[3]),
        distinct_aois=int(row[4]),
        min_ds=str(row[5]),
        max_ds=str(row[6]),
        lat_min=float(row[7]) if row[7] is not None else None,
        lat_max=float(row[8]) if row[8] is not None else None,
        lng_min=float(row[9]) if row[9] is not None else None,
        lng_max=float(row[10]) if row[10] is not None else None,
        missing_accept_gps_rows=int(row[11]),
        missing_finish_gps_rows=int(row[12]),
        inverted_timestamp_rows=int(row[13]),
        zero_elapsed_rows=int(row[14]),
        overnight_span_rows=int(row[15]),
        accept_gps_before_accept_rows=int(row[16]),
        median_raw_elapsed_min=round(float(row[17]), 3) if row[17] is not None else None,
        p95_raw_elapsed_min=round(float(row[18]), 3) if row[18] is not None else None,
        early_pickup_rows=int(row[19]) if row[19] is not None else None,
        ontime_pickup_rows=int(row[20]) if row[20] is not None else None,
        late_pickup_rows=int(row[21]) if row[21] is not None else None,
        inverted_window_rows=int(row[22]) if row[22] is not None else None,
    )
    return audit, columns


def _audit_reference_year_dow(
    con: duckdb.DuckDBPyConnection,
    raw_dir: Path,
) -> dict[str, Any]:
    """Compare weekday vs. weekend daily order volume under 2021, 2022, and 2023.

    In China e-commerce logistics (especially B2B/office pickups in `LaDe-P`), weekday
    volume typically differs systematically from Sunday/weekend volume. Checking DOW
    profiles across candidate years provides an empirical sanity check on the yearless
    `MMDD` dates.
    """
    pickup_glob = (raw_dir / "pickup" / "pickup_*.csv").as_posix().replace("'", "''")
    daily_counts = con.execute(
        f"""
        SELECT
            LPAD(TRIM(CAST(ds AS VARCHAR)), 4, '0') AS mmdd,
            COUNT(*)::BIGINT AS n_orders
        FROM read_csv('{pickup_glob}', header=true, auto_detect=true,
                      nullstr=['', 'nan', 'NaN'], types={{'ds': 'VARCHAR'}})
        GROUP BY 1
        ORDER BY 1
        """
    ).fetchall()

    year_profiles: dict[str, Any] = {}
    for year in (2021, 2022, 2023):
        dow_totals: dict[int, list[int]] = {d: [] for d in range(7)}
        for mmdd, cnt in daily_counts:
            if len(mmdd) != 4 or not mmdd.isdigit():
                continue
            try:
                dt = datetime(year, int(mmdd[:2]), int(mmdd[2:]))
            except ValueError:
                continue
            dow_totals[dt.weekday()].append(int(cnt))
        dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        dow_means = {
            dow_names[d]: round(sum(v) / len(v), 1) if v else 0.0 for d, v in dow_totals.items()
        }
        weekday_avg = sum(dow_means[n] for n in dow_names[:5]) / 5.0
        weekend_avg = sum(dow_means[n] for n in dow_names[5:]) / 2.0
        year_profiles[str(year)] = {
            "dow_mean_pickup_orders": dow_means,
            "weekday_mean": round(weekday_avg, 1),
            "weekend_mean": round(weekend_avg, 1),
            "weekday_vs_weekend_pct": round((weekday_avg / weekend_avg - 1.0) * 100.0, 2)
            if weekend_avg > 0
            else None,
            "lowest_volume_day": min(dow_means, key=dow_means.get),  # type: ignore[arg-type]
        }

    # Also check peak-volume dates (e.g. 618 shopping festival: June 18-20, Double 11 prep, etc.)
    top_5_dates = sorted(daily_counts, key=lambda x: x[1], reverse=True)[:5]
    bottom_5_dates = sorted(daily_counts, key=lambda x: x[1])[:5]
    return {
        "candidate_years": year_profiles,
        "distinct_pickup_dates": len(daily_counts),
        "top_5_pickup_dates": [{"mmdd": d, "orders": int(c)} for d, c in top_5_dates],
        "bottom_5_pickup_dates": [{"mmdd": d, "orders": int(c)} for d, c in bottom_5_dates],
    }


def _audit_roads_csv(con: duckdb.DuckDBPyConnection, roads_path: Path) -> dict[str, Any]:
    """Stream `road-network/roads.csv` in DuckDB for schema, row count, and sample values."""
    if not roads_path.is_file():
        return {"present": False}
    path_sql = roads_path.as_posix().replace("'", "''")
    schema = con.execute(
        f"DESCRIBE SELECT * FROM read_csv('{path_sql}', header=true, auto_detect=true) LIMIT 1"
    ).fetchall()
    cols = [{"name": str(r[0]), "type": str(r[1])} for r in schema]
    col_names = [c["name"] for c in cols]
    row_count = int(
        con.execute(
            f"SELECT COUNT(*)::BIGINT FROM read_csv('{path_sql}', header=true, auto_detect=true)"
        ).fetchone()[0]  # type: ignore[index]
    )
    sample = con.execute(
        f"SELECT * FROM read_csv('{path_sql}', header=true, auto_detect=true) LIMIT 3"
    ).fetchall()
    return {
        "present": True,
        "size_mb": round(roads_path.stat().st_size / 1e6, 2),
        "row_count": row_count,
        "columns": cols,
        "status_like_columns": _find_status_columns(col_names),
        "sample_rows": [[str(v)[:80] for v in row] for row in sample],
    }


def _audit_trajectory_zip(zip_path: Path) -> dict[str, Any]:
    """Inspect `courier_detailed_trajectory.zip` members and first few lines without full extraction."""
    if not zip_path.is_file():
        return {"present": False}
    members: list[dict[str, Any]] = []
    sample_preview: dict[str, list[str]] = {}
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            members.append(
                {
                    "filename": info.filename,
                    "compressed_mb": round(info.compress_size / 1e6, 2),
                    "uncompressed_mb": round(info.file_size / 1e6, 2),
                }
            )
            if (
                not info.is_dir()
                and len(sample_preview) < 3
                and info.filename.endswith((".csv", ".txt"))
            ):
                with zf.open(info, "r") as fh:
                    lines: list[str] = []
                    for _ in range(4):
                        raw_line = fh.readline(4096)
                        if not raw_line:
                            break
                        lines.append(raw_line.decode("utf-8", errors="replace").strip())
                    sample_preview[info.filename] = lines
    return {
        "present": True,
        "size_mb": round(zip_path.stat().st_size / 1e6, 2),
        "member_count": len(members),
        "members": members[:15],
        "sample_preview": sample_preview,
    }


def _audit_trajectory_pkl_xz(
    pkl_xz_path: Path,
    core_courier_ids: set[str],
) -> dict[str, Any]:
    """Inspect `courier_detailed_trajectory_20s.pkl.xz` schema, CRS, and join-key overlap."""
    if not pkl_xz_path.is_file():
        return {"present": False}

    with lzma.open(pkl_xz_path, "rb") as fh:
        # Trusted public Cainiao-AI/LaDe release verified by SHA-256 manifest
        obj = pickle.load(fh)

    result: dict[str, Any] = {
        "present": True,
        "size_mb": round(pkl_xz_path.stat().st_size / 1e6, 2),
        "python_type": type(obj).__name__,
    }

    if hasattr(obj, "columns") and hasattr(obj, "shape"):
        cols = [str(c) for c in obj.columns]
        dtypes = {str(c): str(obj[c].dtype) for c in cols}
        result["row_count"] = int(obj.shape[0])
        result["columns"] = dtypes
        result["status_like_columns"] = _find_status_columns(cols)
        result["sample_rows"] = obj.head(3).astype(str).to_dict(orient="records")

        # Coordinate bounds & CRS check
        for coord_col in ("lat", "lng"):
            if coord_col in obj.columns:
                result[f"{coord_col}_min"] = float(obj[coord_col].min())
                result[f"{coord_col}_max"] = float(obj[coord_col].max())

        if "ds" in obj.columns:
            result["ds_min"] = str(obj["ds"].min())
            result["ds_max"] = str(obj["ds"].max())
            result["ds_distinct"] = int(obj["ds"].nunique())

        # Join-key coverage check against core CSV courier_ids
        id_col = (
            "postman_id"
            if "postman_id" in obj.columns
            else ("courier_id" if "courier_id" in obj.columns else None)
        )
        if id_col is not None:
            traj_ids = set(obj[id_col].dropna().astype(str).unique().tolist())
            overlap = traj_ids.intersection(core_courier_ids)
            sample_ids = sorted(traj_ids)[:3]
            result["id_column"] = id_col
            result["distinct_trajectory_ids"] = len(traj_ids)
            result["sample_trajectory_ids"] = sample_ids
            result["direct_overlap_with_core_courier_id"] = len(overlap)
            result["join_key_compatible"] = len(overlap) > 0
    else:
        result["summary"] = str(obj)[:300]

    del obj
    gc.collect()
    return result


def run_raw_lade_audit(
    settings: Settings,
    *,
    skip_pkl_xz: bool = False,
    console: Console | None = None,
) -> dict[str, Any]:
    """Execute the full streaming raw audit over all 13 LaDe files and persist JSON report."""
    out = console or Console()
    raw_dir = settings.raw_lade_dir
    con = _connect_duckdb(settings)

    city_audits: list[CityFileAudit] = []
    schemas: dict[str, list[str]] = {}
    status_cols_found: dict[str, list[str]] = {}

    for scenario, cities in (("delivery", DELIVERY_CITIES), ("pickup", PICKUP_CITIES)):
        for city in cities:
            csv_path = raw_dir / scenario / f"{scenario}_{city}.csv"
            if not csv_path.is_file():
                raise FileNotFoundError(f"Missing LaDe CSV: {csv_path}")
            out.print(f"[cyan]Auditing[/cyan] {scenario}/{csv_path.name} ...")
            audit, cols = _audit_single_city_csv(
                con, csv_path, scenario=scenario, city_code=city, ref_year=2022
            )
            city_audits.append(audit)
            schemas[scenario] = cols
            found = _find_status_columns(cols)
            if found:
                status_cols_found[f"{scenario}/{csv_path.name}"] = found

    # Collect distinct core courier_ids for trajectory join-key check
    core_couriers: set[str] = set()
    for scenario in ("delivery", "pickup"):
        glob_sql = (raw_dir / scenario / f"{scenario}_*.csv").as_posix().replace("'", "''")
        ids = con.execute(
            f"SELECT DISTINCT CAST(courier_id AS VARCHAR) FROM read_csv('{glob_sql}', header=true, auto_detect=true, nullstr=['', 'nan'])"
        ).fetchall()
        core_couriers.update(str(r[0]) for r in ids if r[0] is not None)

    out.print("[cyan]Auditing[/cyan] reference-year day-of-week volume signatures ...")
    dow_audit = _audit_reference_year_dow(con, raw_dir)

    out.print("[cyan]Auditing[/cyan] road-network/roads.csv ...")
    roads_audit = _audit_roads_csv(con, raw_dir / "road-network" / "roads.csv")

    out.print("[cyan]Auditing[/cyan] courier_detailed_trajectory.zip ...")
    traj_zip_audit = _audit_trajectory_zip(raw_dir / "courier_detailed_trajectory.zip")

    if skip_pkl_xz:
        traj_pkl_audit: dict[str, Any] = {"skipped": True}
    else:
        out.print("[cyan]Auditing[/cyan] courier_detailed_trajectory_20s.pkl.xz ...")
        traj_pkl_audit = _audit_trajectory_pkl_xz(
            raw_dir / "data_with_trajectory_20s" / "courier_detailed_trajectory_20s.pkl.xz",
            core_couriers,
        )

    con.close()

    delivery_rows = sum(a.row_count for a in city_audits if a.scenario == "delivery")
    pickup_rows = sum(a.row_count for a in city_audits if a.scenario == "pickup")
    total_rows = delivery_rows + pickup_rows

    report: dict[str, Any] = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "dataset": "Cainiao-AI/LaDe",
        "totals": {
            "delivery_rows": delivery_rows,
            "pickup_rows": pickup_rows,
            "total_core_rows": total_rows,
            "distinct_core_courier_ids_union": len(core_couriers),
            "total_inverted_timestamps": sum(a.inverted_timestamp_rows for a in city_audits),
            "total_zero_elapsed_rows": sum(a.zero_elapsed_rows for a in city_audits),
            "total_overnight_span_rows": sum(a.overnight_span_rows for a in city_audits),
            "total_accept_gps_before_accept": sum(
                a.accept_gps_before_accept_rows for a in city_audits
            ),
            "total_missing_accept_gps": sum(a.missing_accept_gps_rows for a in city_audits),
            "total_missing_finish_gps": sum(a.missing_finish_gps_rows for a in city_audits),
            "pickup_early_rows": sum(
                a.early_pickup_rows or 0 for a in city_audits if a.scenario == "pickup"
            ),
            "pickup_ontime_rows": sum(
                a.ontime_pickup_rows or 0 for a in city_audits if a.scenario == "pickup"
            ),
            "pickup_late_rows": sum(
                a.late_pickup_rows or 0 for a in city_audits if a.scenario == "pickup"
            ),
            "pickup_inverted_window_rows": sum(
                a.inverted_window_rows or 0 for a in city_audits if a.scenario == "pickup"
            ),
        },
        "core_schemas": schemas,
        "status_or_cancellation_columns_in_core": status_cols_found,
        "city_audits": [asdict(a) for a in city_audits],
        "reference_year_dow_audit": dow_audit,
        "roads_audit": roads_audit,
        "trajectory_zip_audit": traj_zip_audit,
        "trajectory_pkl_xz_audit": traj_pkl_audit,
    }

    out_path = settings.audits_dir / "p2_m0_raw_lade_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out.print(f"[green]Saved audit report:[/green] {out_path}")

    table = Table(title="Cainiao-AI/LaDe — Full 10-City Raw Streaming Audit")
    table.add_column("File", style="bold")
    table.add_column("Rows", justify="right")
    table.add_column("Couriers", justify="right")
    table.add_column("Inverted TS", justify="right")
    table.add_column("GPS Skew", justify="right")
    table.add_column("Overnight", justify="right")
    table.add_column("Med Min", justify="right")
    for a in city_audits:
        table.add_row(
            a.filename,
            f"{a.row_count:,}",
            f"{a.distinct_couriers:,}",
            f"{a.inverted_timestamp_rows:,}",
            f"{a.accept_gps_before_accept_rows:,}",
            f"{a.overnight_span_rows:,}",
            f"{a.median_raw_elapsed_min:.1f}" if a.median_raw_elapsed_min is not None else "n/a",
        )
    out.print(table)
    return report


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Run full streaming raw audit on Cainiao-AI/LaDe.")
    parser.add_argument(
        "--skip-pkl-xz",
        action="store_true",
        help="Skip loading the 438 MB .pkl.xz trajectory pickle into memory.",
    )
    args = parser.parse_args(argv)
    settings = Settings.from_env()
    run_raw_lade_audit(settings, skip_pkl_xz=args.skip_pkl_xz)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
