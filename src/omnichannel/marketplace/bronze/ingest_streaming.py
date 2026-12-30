"""Memory-bounded Polars streaming + DuckDB Arrow zero-copy Bronze ingestion for Pillar 3.

Processes all 45.34M raw merrec rows -> 35.84M clean in-stratum rows (logging 9.50M edge trims
verbatim) + full 16.47M Criteo rows (`52.31M` clean combined rows) under 4GB DuckDB RAM cap.
"""

from __future__ import annotations

import gc
import shutil
from typing import Any

import polars as pl
from rich.console import Console

from omnichannel.marketplace.bronze.contracts import (
    CRITEO_BRONZE_SCHEMA,
    MERREC_BRONZE_SCHEMA,
    merrec_stratum_expr,
    split_criteo_quarantine,
    split_merrec_quarantine,
)
from omnichannel.marketplace.config import (
    CRITEO_FILENAME,
    MERREC_MONTHS,
    MarketplaceSettings,
    open_marketplace_duckdb,
)

ROW_GROUP_SIZE = 100_000


def ingest_merrec_bronze(
    settings: MarketplaceSettings,
    *,
    console: Console | None = None,
) -> dict[str, Any]:
    """Stream all 6 monthly merrec directories into sorted ZSTD Bronze Parquet + quarantine."""
    out = console or Console()
    merrec_bronze_dir = settings.bronze_dir / "merrec"
    quarantine_dir = settings.bronze_dir / "quarantine" / "merrec"
    merrec_bronze_dir.mkdir(parents=True, exist_ok=True)
    quarantine_dir.mkdir(parents=True, exist_ok=True)

    total_raw_rows = 0
    total_clean_rows = 0
    total_trimmed_edge_rows = 0
    total_quarantined_rows = 0
    total_buy_comp_events = 0
    total_buy_comp_gmv_cents = 0
    month_stats: list[dict[str, Any]] = []

    for month in MERREC_MONTHS:
        month_raw_dir = settings.raw_merrec_dir / month
        shards = sorted(month_raw_dir.glob("*.parquet"))
        if not shards:
            raise FileNotFoundError(f"No merrec shards found in {month_raw_dir}")

        out.print(f"  [cyan]Streaming merrec {month}[/] ({len(shards)} shards)...")
        # Stream-scan via Polars New Streaming Engine, annotate stratum & exact INT64 price_cents
        lf = pl.scan_parquet(shards).with_columns(
            merrec_stratum_expr(),
            pl.lit(month).alias("month"),
            (pl.col("price") * 100.0).round(0).cast(pl.Int64).alias("price_cents"),
        )
        raw_count = int(lf.select(pl.len()).collect(engine="streaming").item())

        # Collect only in-stratum rows for this single month (~5M-7M rows, ~1.2GB peak RAM)
        in_stratum_df = lf.filter(pl.col("stratum") != "boundary_edge").collect(engine="streaming")
        trimmed_edge = raw_count - in_stratum_df.height

        clean_df, quar_df = split_merrec_quarantine(in_stratum_df)
        del in_stratum_df

        # Validate clean batch against strict Pandera Polars schema
        MERREC_BRONZE_SCHEMA.validate(clean_df)

        # Sort by (product_id, stime) so P3-M2 ASOF JOIN gets optimal row-group skipping
        clean_df = clean_df.sort(["product_id", "stime"])

        month_out_dir = merrec_bronze_dir / f"month={month}"
        month_out_dir.mkdir(parents=True, exist_ok=True)
        out_parquet = month_out_dir / "part-000.parquet"
        clean_df.write_parquet(
            out_parquet,
            compression="zstd",
            compression_level=3,
            row_group_size=ROW_GROUP_SIZE,
            statistics=True,
        )

        if quar_df.height > 0:
            quar_df.write_parquet(
                quarantine_dir / f"quarantine_{month}.parquet",
                compression="zstd",
            )

        buy_stats = clean_df.filter(pl.col("event_id") == "buy_comp").select(
            pl.len().alias("n"),
            pl.col("price_cents").sum().alias("gmv_cents"),
        )
        m_buy_n = int(buy_stats["n"].item())
        m_buy_cents = int(buy_stats["gmv_cents"].item() or 0)

        total_raw_rows += raw_count
        total_clean_rows += clean_df.height
        total_trimmed_edge_rows += trimmed_edge
        total_quarantined_rows += quar_df.height
        total_buy_comp_events += m_buy_n
        total_buy_comp_gmv_cents += m_buy_cents

        month_stats.append(
            {
                "month": month,
                "raw_rows": raw_count,
                "clean_rows": clean_df.height,
                "trimmed_edge_rows": trimmed_edge,
                "quarantined_rows": quar_df.height,
                "buy_comp_events": m_buy_n,
                "buy_comp_gmv_cents": m_buy_cents,
                "parquet_mb": round(out_parquet.stat().st_size / 1e6, 2),
            }
        )

        del clean_df, quar_df
        gc.collect()

    return {
        "total_raw_rows": total_raw_rows,
        "total_clean_rows": total_clean_rows,
        "total_trimmed_edge_rows": total_trimmed_edge_rows,
        "total_quarantined_rows": total_quarantined_rows,
        "total_buy_comp_events": total_buy_comp_events,
        "total_buy_comp_gmv_cents": total_buy_comp_gmv_cents,
        "by_month": month_stats,
    }


def ingest_criteo_bronze(
    settings: MarketplaceSettings,
    *,
    console: Console | None = None,
) -> dict[str, Any]:
    """Stream full 16.47M-row Criteo TSV.GZ via batched Polars+Pandera into sorted ZSTD Parquet."""
    out = console or Console()
    criteo_raw = settings.raw_criteo_dir / CRITEO_FILENAME
    if not criteo_raw.is_file():
        raise FileNotFoundError(f"Missing Criteo raw file: {criteo_raw}")

    criteo_bronze_dir = settings.bronze_dir / "criteo"
    quarantine_dir = settings.bronze_dir / "quarantine" / "criteo"
    staging_dir = settings.bronze_dir / "_criteo_staging_tmp"
    criteo_bronze_dir.mkdir(parents=True, exist_ok=True)
    quarantine_dir.mkdir(parents=True, exist_ok=True)
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    out.print(
        "  [cyan]Streaming full 16.47M Criteo rows via zero-copy Arrow 2M-row Pandera batches...[/]"
    )
    con = open_marketplace_duckdb(settings)
    reader = con.execute(
        f"""
        SELECT
            CAST(timestamp AS BIGINT) AS timestamp,
            CAST(uid AS BIGINT) AS uid,
            CAST(campaign AS BIGINT) AS campaign,
            CAST(conversion AS BIGINT) AS conversion,
            CAST(conversion_timestamp AS BIGINT) AS conversion_timestamp,
            CAST(conversion_id AS BIGINT) AS conversion_id,
            CAST(attribution AS BIGINT) AS attribution,
            CAST(click AS BIGINT) AS click,
            CAST(click_pos AS BIGINT) AS click_pos,
            CAST(click_nb AS BIGINT) AS click_nb,
            CAST(cost AS DOUBLE) AS cost,
            CAST(cpo AS DOUBLE) AS cpo,
            CAST(time_since_last_click AS BIGINT) AS time_since_last_click,
            CAST(cat1 AS BIGINT) AS cat1,
            CAST(cat2 AS BIGINT) AS cat2,
            CAST(cat3 AS BIGINT) AS cat3,
            CAST(cat4 AS BIGINT) AS cat4,
            CAST(cat5 AS BIGINT) AS cat5,
            CAST(cat6 AS BIGINT) AS cat6,
            CAST(cat7 AS BIGINT) AS cat7,
            CAST(cat8 AS BIGINT) AS cat8,
            CAST(cat9 AS BIGINT) AS cat9
        FROM read_csv('{criteo_raw.as_posix()}', delim='\t', header=true)
        """
    ).fetch_record_batch(2_000_000)

    total_raw_rows = 0
    total_clean_rows = 0
    total_quarantined_rows = 0
    batch_idx = 0
    for rb in reader:
        batch_df = pl.from_arrow(rb)
        assert isinstance(batch_df, pl.DataFrame)
        total_raw_rows += batch_df.height
        clean_df, quar_df = split_criteo_quarantine(batch_df)
        CRITEO_BRONZE_SCHEMA.validate(clean_df)

        clean_df.write_parquet(
            staging_dir / f"batch_{batch_idx:03d}.parquet",
            compression="snappy",
        )
        if quar_df.height > 0:
            quar_df.write_parquet(
                quarantine_dir / f"quarantine_batch_{batch_idx:03d}.parquet",
                compression="zstd",
            )
        total_clean_rows += clean_df.height
        total_quarantined_rows += quar_df.height
        batch_idx += 1
        del batch_df, clean_df, quar_df
        gc.collect()

    # Use DuckDB under 4GB memory cap to globally sort by (uid, timestamp) and write ZSTD Parquet
    out.print("  [cyan]Sorting Criteo Bronze by (uid, timestamp) under 4GB DuckDB cap...[/]")
    final_parquet = criteo_bronze_dir / "criteo_bronze.parquet"
    staging_glob = (staging_dir / "*.parquet").as_posix()
    con.execute(
        f"""
        COPY (
            SELECT * FROM read_parquet('{staging_glob}')
            ORDER BY uid, timestamp
        )
        TO '{final_parquet.as_posix()}'
        (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE {ROW_GROUP_SIZE})
        """
    )
    criteo_ctrl = con.execute(
        f"""
        SELECT
            COUNT(*)::BIGINT AS rows,
            SUM(click)::BIGINT AS total_clicks,
            COUNT(DISTINCT CASE WHEN conversion_id != -1 THEN conversion_id END)::BIGINT AS unique_conversions,
            COUNT(DISTINCT CASE WHEN attribution = 1 AND conversion_id != -1 THEN conversion_id END)::BIGINT AS attributed_conversions
        FROM read_parquet('{final_parquet.as_posix()}')
        """
    ).fetchone()
    con.close()
    shutil.rmtree(staging_dir, ignore_errors=True)
    assert criteo_ctrl is not None

    return {
        "total_raw_rows": total_raw_rows,
        "total_clean_rows": int(criteo_ctrl[0]),
        "total_quarantined_rows": total_quarantined_rows,
        "total_clicks": int(criteo_ctrl[1]),
        "unique_conversions": int(criteo_ctrl[2]),
        "attributed_conversions": int(criteo_ctrl[3]),
        "parquet_mb": round(final_parquet.stat().st_size / 1e6, 2),
        "batches_validated": batch_idx,
    }


def verify_bronze_control_totals(
    settings: MarketplaceSettings,
    merrec_ingest: dict[str, Any],
    criteo_ingest: dict[str, Any],
) -> dict[str, Any]:
    """Re-read Bronze Parquet directly in DuckDB via Arrow zero-copy to assert 0 control drift."""
    con = open_marketplace_duckdb(settings)
    merrec_glob = (settings.bronze_dir / "merrec" / "month=*" / "*.parquet").as_posix()
    criteo_file = (settings.bronze_dir / "criteo" / "criteo_bronze.parquet").as_posix()

    m_row = con.execute(
        f"""
        SELECT
            COUNT(*)::BIGINT AS rows,
            SUM(CASE WHEN event_id = 'buy_comp' THEN 1 ELSE 0 END)::BIGINT AS buy_n,
            SUM(CASE WHEN event_id = 'buy_comp' THEN price_cents ELSE 0 END)::BIGINT AS gmv_cents
        FROM read_parquet('{merrec_glob}')
        """
    ).fetchone()
    c_row = con.execute(
        f"""
        SELECT COUNT(*)::BIGINT AS rows, SUM(click)::BIGINT AS clicks
        FROM read_parquet('{criteo_file}')
        """
    ).fetchone()
    con.close()
    assert m_row is not None
    assert c_row is not None

    merrec_row_drift = int(m_row[0]) - int(merrec_ingest["total_clean_rows"])
    merrec_gmv_drift_cents = int(m_row[2]) - int(merrec_ingest["total_buy_comp_gmv_cents"])
    criteo_row_drift = int(c_row[0]) - int(criteo_ingest["total_clean_rows"])
    criteo_click_drift = int(c_row[1]) - int(criteo_ingest["total_clicks"])

    if any(
        d != 0
        for d in (merrec_row_drift, merrec_gmv_drift_cents, criteo_row_drift, criteo_click_drift)
    ):
        raise AssertionError(
            f"Bronze control-total drift detected: merrec_rows={merrec_row_drift}, "
            f"merrec_gmv_cents={merrec_gmv_drift_cents}, criteo_rows={criteo_row_drift}, "
            f"criteo_clicks={criteo_click_drift}"
        )

    return {
        "merrec_bronze_rows": int(m_row[0]),
        "merrec_buy_comp_events": int(m_row[1]),
        "merrec_buy_comp_gmv_cents": int(m_row[2]),
        "merrec_row_drift": merrec_row_drift,
        "merrec_gmv_drift_cents": merrec_gmv_drift_cents,
        "criteo_bronze_rows": int(c_row[0]),
        "criteo_total_clicks": int(c_row[1]),
        "criteo_row_drift": criteo_row_drift,
        "criteo_click_drift": criteo_click_drift,
        "combined_clean_bronze_rows": int(m_row[0]) + int(c_row[0]),
        "zero_drift_verified": True,
    }
