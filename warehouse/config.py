"""SQLMesh project configuration for local DuckDB with OS-agnostic paths and 4GB RAM guardrail."""

from __future__ import annotations

import os
from pathlib import Path

from sqlmesh.core import analytics as sm_analytics
from sqlmesh.core import constants as sm_constants
from sqlmesh.core.config import (
    Config,
    DuckDBConnectionConfig,
    GatewayConfig,
    LinterConfig,
    ModelDefaultsConfig,
)

from omnichannel.config import Settings


def build_sqlmesh_config() -> Config:
    settings = Settings.from_env()
    db_override = os.environ.get("OME_WAREHOUSE_DB_PATH", "").strip()
    if db_override:
        db_path = Path(db_override).resolve()
    else:
        db_path = (settings.warehouse_dir / "omnimarket.duckdb").resolve()
    db_path.parent.mkdir(parents=True, exist_ok=True)

    # Keep SQLMesh metadata strictly inside the workspace/temp dir (never touching ~/.sqlmesh)
    local_sqlmesh_dir = db_path.parent / ".sqlmesh"
    local_sqlmesh_dir.mkdir(parents=True, exist_ok=True)
    sm_constants.SQLMESH_PATH = local_sqlmesh_dir
    sm_analytics.collector._sqlmesh_path = local_sqlmesh_dir

    return Config(
        gateways={
            "local": GatewayConfig(
                connection=DuckDBConnectionConfig(
                    database=str(db_path),
                    concurrent_tasks=1,
                    connector_config={
                        "memory_limit": settings.duckdb_memory_limit,
                        "threads": settings.duckdb_threads,
                    },
                )
            )
        },
        default_gateway="local",
        model_defaults=ModelDefaultsConfig(
            dialect="duckdb",
            start="2024-03-28",
        ),
        linter=LinterConfig(
            enabled=True,
            rules={
                "ambiguousorinvalidcolumn",
                "invalidselectstarexpansion",
            },
        ),
        disable_anonymized_analytics=True,
    )


config = build_sqlmesh_config()
