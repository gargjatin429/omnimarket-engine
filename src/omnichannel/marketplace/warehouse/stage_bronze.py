"""Stage Pillar 3 Bronze ZSTD Parquet files as zero-copy DuckDB views for SQLMesh."""

from __future__ import annotations

from typing import Any

from omnichannel.marketplace.config import MarketplaceSettings, open_marketplace_duckdb


def stage_bronze_views_in_marketplace_duckdb(
    settings: MarketplaceSettings | None = None,
) -> dict[str, Any]:
    """Create zero-copy `bronze.*` views inside `data/warehouse/marketplace.duckdb`."""
    cfg = settings or MarketplaceSettings.from_env()
    merrec_glob = (cfg.bronze_dir / "merrec" / "month=*" / "*.parquet").as_posix()
    price_file = (cfg.bronze_dir / "price_events" / "product_price_events.parquet").as_posix()
    criteo_file = (cfg.bronze_dir / "criteo" / "criteo_bronze.parquet").as_posix()

    con = open_marketplace_duckdb(cfg, db_path=cfg.warehouse_db_path)
    con.execute("CREATE SCHEMA IF NOT EXISTS bronze")
    con.execute(
        f"""
        CREATE OR REPLACE VIEW bronze.merrec_events AS
        SELECT * FROM read_parquet('{merrec_glob}')
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE VIEW bronze.product_price_events AS
        SELECT * FROM read_parquet('{price_file}')
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE VIEW bronze.criteo_impressions AS
        SELECT * FROM read_parquet('{criteo_file}')
        """
    )

    counts = {
        "bronze_merrec_events": int(
            con.execute("SELECT COUNT(*) FROM bronze.merrec_events").fetchone()[0]
        ),  # type: ignore[index]
        "bronze_product_price_events": int(
            con.execute("SELECT COUNT(*) FROM bronze.product_price_events").fetchone()[0]  # type: ignore[index]
        ),
        "bronze_criteo_impressions": int(
            con.execute("SELECT COUNT(*) FROM bronze.criteo_impressions").fetchone()[0]  # type: ignore[index]
        ),
    }
    con.close()
    return {
        "warehouse_db": str(cfg.warehouse_db_path),
        "staged_views": counts,
    }
