"""Isolated configuration and 6-month stratified cohort definitions for Pillar 3."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import duckdb

from omnichannel.config import Settings


@dataclass(frozen=True, slots=True)
class UserStratum:
    """Inclusive fixed `user_id` interval for unbiased 6-month longitudinal sampling."""

    name: str
    user_id_min: int
    user_id_max: int

    def contains(self, user_id: int) -> bool:
        return self.user_id_min <= user_id <= self.user_id_max


MERREC_REPO_ID = "mercari-us/merrec"
MERREC_LICENSE = "CC BY-NC 4.0"
MERREC_MONTHS: tuple[str, ...] = (
    "20230501",
    "20230601",
    "20230701",
    "20230801",
    "20230901",
    "20231001",
)

# Three fixed, non-overlapping user_id strata spanning Early (~0-1%), Mid (~49-50%),
# and Late (~96-97%, safely inside 20231001's 57.72M upper bound) of the global ID space.
# Width = 550,000 IDs per stratum (~2.81% of the 58.76M space -> ~6-7 GB raw across 6 months).
MERREC_STRATA: tuple[UserStratum, ...] = (
    UserStratum(name="early", user_id_min=0, user_id_max=550_000),
    UserStratum(name="mid", user_id_min=29_000_000, user_id_max=29_550_000),
    UserStratum(name="late", user_id_min=56_500_000, user_id_max=57_050_000),
)

CRITEO_REPO_ID = "criteo/criteo-attribution-dataset"
CRITEO_LICENSE = "CC BY-NC-SA 4.0"
CRITEO_FILENAME = "criteo_attribution_dataset.tsv.gz"


@dataclass(frozen=True, slots=True)
class MarketplaceSettings:
    """Immutable Pillar 3 paths and runtime caps, cleanly isolated from Pillars 1 & 2."""

    base: Settings

    @classmethod
    def from_env(
        cls,
        repo_root: Path | None = None,
        *,
        load_dotenv_file: bool = True,
    ) -> MarketplaceSettings:
        return cls(base=Settings.from_env(repo_root=repo_root, load_dotenv_file=load_dotenv_file))

    @property
    def repo_root(self) -> Path:
        return self.base.repo_root

    @property
    def duckdb_memory_limit(self) -> str:
        return self.base.duckdb_memory_limit

    @property
    def duckdb_threads(self) -> int:
        return self.base.duckdb_threads

    @property
    def raw_merrec_dir(self) -> Path:
        return self.base.data_dir / "raw" / "merrec_6mo_stratified"

    @property
    def raw_criteo_dir(self) -> Path:
        return self.base.data_dir / "raw" / "criteo_attribution"

    @property
    def bronze_dir(self) -> Path:
        return self.base.data_dir / "bronze" / "marketplace"

    @property
    def warehouse_db_path(self) -> Path:
        return self.base.data_dir / "warehouse" / "marketplace.duckdb"

    @property
    def gold_dir(self) -> Path:
        return self.base.data_dir / "gold" / "marketplace"

    @property
    def audits_dir(self) -> Path:
        return self.base.data_dir / "audits" / "marketplace"

    @property
    def merrec_manifest_path(self) -> Path:
        return self.base.manifests_dir / "merrec_6mo_stratified.sha256.json"

    @property
    def criteo_manifest_path(self) -> Path:
        return self.base.manifests_dir / "criteo_attribution.sha256.json"


def stratum_filter_sql(
    col: str = "user_id", strata: tuple[UserStratum, ...] = MERREC_STRATA
) -> str:
    """Return exact SQL WHERE predicate keeping only rows inside the fixed user_id strata."""
    clauses = [f"({col} BETWEEN {s.user_id_min} AND {s.user_id_max})" for s in strata]
    return "(" + " OR ".join(clauses) + ")"


def stratum_case_sql(col: str = "user_id", strata: tuple[UserStratum, ...] = MERREC_STRATA) -> str:
    """Return exact SQL CASE expression mapping `user_id` to its stratum label."""
    parts = [
        f"WHEN {col} BETWEEN {s.user_id_min} AND {s.user_id_max} THEN '{s.name}'" for s in strata
    ]
    return "CASE " + " ".join(parts) + " ELSE 'boundary_edge' END"


def open_marketplace_duckdb(
    settings: MarketplaceSettings,
    db_path: Path | None = None,
) -> duckdb.DuckDBPyConnection:
    """Open a DuckDB connection enforcing Pillar 3's 4GB RAM and 8-thread CPU caps."""
    target = ":memory:" if db_path is None else str(db_path)
    if db_path is not None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(target)
    con.execute(f"SET memory_limit = '{settings.duckdb_memory_limit}'")
    con.execute(f"SET threads = {settings.duckdb_threads}")
    con.execute("SET preserve_insertion_order = false")
    return con
