"""EPSG:3857 Web Mercator -> WGS-84 -> Uber H3 Res-8 aggregator for `road-network/roads.csv`."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import duckdb
import h3
import polars as pl

CITY_ZH_TO_CODE: dict[str, str] = {
    "杭州市": "hz",
    "上海市": "sh",
    "重庆市": "cq",
    "烟台市": "yt",
    "吉林市": "jl",
}

MAJOR_ROAD_CLASSES: frozenset[str] = frozenset(
    {
        "motorway",
        "motorway_link",
        "trunk",
        "trunk_link",
        "primary",
        "primary_link",
        "secondary",
        "secondary_link",
        "tertiary",
        "tertiary_link",
    }
)

SERVICE_ROAD_CLASSES: frozenset[str] = frozenset(
    {"service", "residential", "living_street", "footway", "pedestrian", "path", "unclassified"}
)

_ORIGIN_SHIFT = 20037508.342789244
_EARTH_RADIUS_M = 6378137.0


def epsg3857_to_wgs84(x: float, y: float) -> tuple[float, float]:
    """Exact inverse Web Mercator (EPSG:3857 meters) -> WGS-84 `(lat, lng)` degrees."""
    lng = (x / _ORIGIN_SHIFT) * 180.0
    lat = math.degrees(2.0 * math.atan(math.exp(y / _EARTH_RADIUS_M)) - (math.pi / 2.0))
    return lat, lng


def build_roads_h3_summary(
    roads_csv_path: Path,
    output_parquet: Path,
    *,
    memory_limit: str = "4GB",
    threads: int = 8,
) -> dict[str, Any]:
    """Stream `roads.csv` (531K segments), extract first vertex, project to H3 Res-8, aggregate."""
    con = duckdb.connect(":memory:")
    con.execute(f"SET memory_limit='{memory_limit}'")
    con.execute(f"SET threads={threads}")
    path_sql = roads_csv_path.as_posix().replace("'", "''")

    # Extract first (x, y) coordinate pair from WKT LINESTRING (x y, ...) in pure DuckDB SQL
    rows = con.execute(
        f"""
        WITH extracted AS (
            SELECT
                city,
                fclass,
                oneway,
                bridge,
                tunnel,
                regexp_extract(geometry, 'LINESTRING \\(([0-9.+-]+) ([0-9.+-]+)', 1) AS x_str,
                regexp_extract(geometry, 'LINESTRING \\(([0-9.+-]+) ([0-9.+-]+)', 2) AS y_str
            FROM read_csv('{path_sql}', header=true, auto_detect=true)
        )
        SELECT
            city,
            fclass,
            oneway,
            bridge,
            tunnel,
            TRY_CAST(x_str AS DOUBLE) AS x_m,
            TRY_CAST(y_str AS DOUBLE) AS y_m
        FROM extracted
        WHERE TRY_CAST(x_str AS DOUBLE) IS NOT NULL AND TRY_CAST(y_str AS DOUBLE) IS NOT NULL
        """
    ).fetchall()
    con.close()

    agg: dict[tuple[str, str], list[int]] = {}
    mapped_segments = 0
    for city_zh, fclass, oneway, bridge, tunnel, x_m, y_m in rows:
        code = CITY_ZH_TO_CODE.get(str(city_zh))
        if code is None:
            continue
        lat, lng = epsg3857_to_wgs84(float(x_m), float(y_m))
        if not (18.0 <= lat <= 55.0 and 73.0 <= lng <= 136.0):
            continue
        cell = h3.latlng_to_cell(lat, lng, 8)
        key = (code, cell)
        bucket = agg.get(key)
        if bucket is None:
            bucket = [0, 0, 0, 0, 0]
            agg[key] = bucket
        bucket[0] += 1
        fc = str(fclass or "").lower()
        if fc in MAJOR_ROAD_CLASSES:
            bucket[1] += 1
        if fc in SERVICE_ROAD_CLASSES:
            bucket[2] += 1
        if bool(bridge) or bool(tunnel):
            bucket[3] += 1
        if str(oneway or "").upper() in {"F", "T", "YES", "1"}:
            bucket[4] += 1
        mapped_segments += 1

    records = [
        {
            "city_code": code,
            "h3_res8": cell,
            "road_segment_count": vals[0],
            "major_road_segments": vals[1],
            "service_road_segments": vals[2],
            "bridge_tunnel_segments": vals[3],
            "oneway_segments": vals[4],
        }
        for (code, cell), vals in sorted(agg.items())
    ]

    df = pl.DataFrame(
        records,
        schema={
            "city_code": pl.Utf8,
            "h3_res8": pl.Utf8,
            "road_segment_count": pl.Int64,
            "major_road_segments": pl.Int64,
            "service_road_segments": pl.Int64,
            "bridge_tunnel_segments": pl.Int64,
            "oneway_segments": pl.Int64,
        },
    )
    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(output_parquet, compression="zstd")

    return {
        "total_segments_parsed": len(rows),
        "mapped_segments": mapped_segments,
        "distinct_h3_res8_with_roads": df.height,
        "cities_mapped": sorted(df["city_code"].unique().to_list()),
        "output_parquet": output_parquet.as_posix(),
    }
