"""OS-agnostic SQLMesh configuration for Pillar 3 isolated DuckDB warehouse."""

from __future__ import annotations

import os
from pathlib import Path

from sqlmesh.core.config import (
    Config,
    DuckDBConnectionConfig,
    GatewayConfig,
    ModelDefaultsConfig,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = os.environ.get("OME_DATA_DIR", "data").strip() or "data"
DATA_DIR = Path(RAW_DATA_DIR)
if not DATA_DIR.is_absolute():
    DATA_DIR = (REPO_ROOT / DATA_DIR).resolve()

WAREHOUSE_DB = DATA_DIR / "warehouse" / "marketplace.duckdb"
WAREHOUSE_DB.parent.mkdir(parents=True, exist_ok=True)

MEMORY_LIMIT = os.environ.get("OME_DUCKDB_MEMORY_LIMIT", "4GB").strip() or "4GB"
THREADS = int(os.environ.get("OME_DUCKDB_THREADS", "8").strip() or "8")

config = Config(
    gateways={
        "local": GatewayConfig(
            connection=DuckDBConnectionConfig(
                database=str(WAREHOUSE_DB),
                concurrent_tasks=1,
                extensions=[],
                connector_config={
                    "memory_limit": MEMORY_LIMIT,
                    "threads": THREADS,
                    "preserve_insertion_order": False,
                },
            )
        )
    },
    default_gateway="local",
    disable_anonymized_analytics=True,
    model_defaults=ModelDefaultsConfig(
        dialect="duckdb",
        start="2023-05-01",
    ),
)
