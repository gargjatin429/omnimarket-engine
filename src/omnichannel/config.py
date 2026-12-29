"""OS-agnostic project configuration loaded from environment variables and `.env`."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


def discover_repo_root(start: Path | None = None) -> Path:
    """Walk upward from `start` (or this file) until `pyproject.toml` is found."""
    origin = (start or Path(__file__)).resolve()
    candidates = [origin, *origin.parents]
    for candidate in candidates:
        if (candidate / "pyproject.toml").is_file():
            return candidate
    return Path.cwd().resolve()


@dataclass(frozen=True, slots=True)
class Settings:
    """Immutable runtime settings using OS-agnostic `pathlib.Path`."""

    repo_root: Path
    data_dir: Path
    duckdb_memory_limit: str
    duckdb_threads: int
    hf_token: str | None = None

    @property
    def raw_freshretail_dir(self) -> Path:
        return self.data_dir / "raw" / "freshretailnet_50k"

    @property
    def raw_lade_dir(self) -> Path:
        return self.data_dir / "raw" / "lade"

    @property
    def audits_dir(self) -> Path:
        return self.data_dir / "audits"

    @property
    def bronze_dir(self) -> Path:
        return self.data_dir / "bronze"

    @property
    def warehouse_dir(self) -> Path:
        return self.data_dir / "warehouse"

    @property
    def manifests_dir(self) -> Path:
        return self.repo_root / "manifests"

    @classmethod
    def from_env(cls, repo_root: Path | None = None, *, load_dotenv_file: bool = True) -> Settings:
        root = (repo_root or discover_repo_root()).resolve()
        if load_dotenv_file:
            env_file = root / ".env"
            if env_file.is_file():
                load_dotenv(dotenv_path=env_file, override=False)

        raw_data_dir = os.environ.get("OME_DATA_DIR", "data").strip() or "data"
        data_path = Path(raw_data_dir)
        if not data_path.is_absolute():
            data_path = (root / data_path).resolve()

        memory_limit = os.environ.get("OME_DUCKDB_MEMORY_LIMIT", "4GB").strip() or "4GB"
        threads_raw = os.environ.get("OME_DUCKDB_THREADS", "8").strip() or "8"
        try:
            threads = int(threads_raw)
        except ValueError as exc:
            raise ValueError(f"OME_DUCKDB_THREADS must be an integer, got {threads_raw!r}") from exc
        if threads < 1:
            raise ValueError(f"OME_DUCKDB_THREADS must be >= 1, got {threads}")

        hf_token = os.environ.get("HF_TOKEN", "").strip() or None

        return cls(
            repo_root=root,
            data_dir=data_path,
            duckdb_memory_limit=memory_limit,
            duckdb_threads=threads,
            hf_token=hf_token,
        )
