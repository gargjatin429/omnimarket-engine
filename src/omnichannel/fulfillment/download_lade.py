"""Deterministic SHA-256 verified downloader for `Cainiao-AI/LaDe` (Pillar 2).

Downloads the 13 non-redundant files (~2.52 GB total):
  - 5 delivery city CSVs (`LaDe-D`, 696.3 MB)
  - 5 pickup city CSVs (`LaDe-P`, 988.7 MB)
  - 5-city road network (`road-network/roads.csv`, 231.8 MB)
  - 20s GPS trajectories (`courier_detailed_trajectory.zip` + `courier_detailed_trajectory_20s.pkl.xz`, 598.7 MB)

Explicitly skips redundant `*_five_cities.*` subsets.

Usage:
    uv run python -m omnichannel.fulfillment.download_lade
    uv run python -m omnichannel.fulfillment.download_lade --verify-only
    uv run python -m omnichannel.fulfillment.download_lade --update-pinned-manifest
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import httpx
from rich.console import Console
from rich.table import Table

from omnichannel.config import Settings

DATASET_REPO: Final[str] = "Cainiao-AI/LaDe"
DATASET_LICENSE: Final[str] = "Apache-2.0"
HF_BASE_URL: Final[str] = f"https://huggingface.co/datasets/{DATASET_REPO}/resolve/main"
HF_TREE_API_URL: Final[str] = f"https://huggingface.co/api/datasets/{DATASET_REPO}/tree/main"
CHUNK_SIZE_BYTES: Final[int] = 1024 * 1024  # 1 MiB streaming buffer

# (relative_local_path, remote_path, group)
DATASET_FILES: Final[tuple[tuple[str, str, str], ...]] = (
    ("delivery/delivery_hz.csv", "delivery/delivery_hz.csv", "delivery"),
    ("delivery/delivery_sh.csv", "delivery/delivery_sh.csv", "delivery"),
    ("delivery/delivery_cq.csv", "delivery/delivery_cq.csv", "delivery"),
    ("delivery/delivery_yt.csv", "delivery/delivery_yt.csv", "delivery"),
    ("delivery/delivery_jl.csv", "delivery/delivery_jl.csv", "delivery"),
    ("pickup/pickup_hz.csv", "pickup/pickup_hz.csv", "pickup"),
    ("pickup/pickup_sh.csv", "pickup/pickup_sh.csv", "pickup"),
    ("pickup/pickup_cq.csv", "pickup/pickup_cq.csv", "pickup"),
    ("pickup/pickup_yt.csv", "pickup/pickup_yt.csv", "pickup"),
    ("pickup/pickup_jl.csv", "pickup/pickup_jl.csv", "pickup"),
    ("road-network/roads.csv", "road-network/roads.csv", "road_network"),
    ("courier_detailed_trajectory.zip", "courier_detailed_trajectory.zip", "trajectory"),
    (
        "data_with_trajectory_20s/courier_detailed_trajectory_20s.pkl.xz",
        "data_with_trajectory_20s/courier_detailed_trajectory_20s.pkl.xz",
        "trajectory",
    ),
)


class IntegrityError(RuntimeError):
    """Raised when a downloaded or cached LaDe file fails SHA-256 or byte-size verification."""


@dataclass(frozen=True, slots=True)
class FileChecksumRecord:
    filename: str
    remote_path: str
    group: str
    url: str
    size_bytes: int
    sha256: str


def compute_file_sha256(path: Path, chunk_size: int = CHUNK_SIZE_BYTES) -> tuple[str, int]:
    """Stream a file from disk and return `(hex_sha256, total_bytes)`."""
    digest = hashlib.sha256()
    total_bytes = 0
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
            total_bytes += len(chunk)
    return digest.hexdigest(), total_bytes


def load_pinned_manifest(manifest_path: Path) -> dict[str, FileChecksumRecord]:
    """Load an existing JSON SHA-256 manifest keyed by relative filename."""
    if not manifest_path.is_file():
        return {}
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    records: dict[str, FileChecksumRecord] = {}
    for item in payload.get("files", []):
        rec = FileChecksumRecord(
            filename=str(item["filename"]),
            remote_path=str(item["remote_path"]),
            group=str(item.get("group", "unknown")),
            url=str(item["url"]),
            size_bytes=int(item["size_bytes"]),
            sha256=str(item["sha256"]).lower(),
        )
        records[rec.filename] = rec
    return records


def write_manifest(manifest_path: Path, records: list[FileChecksumRecord]) -> None:
    """Persist a deterministic JSON SHA-256 manifest."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": DATASET_REPO,
        "license": DATASET_LICENSE,
        "generated_utc": datetime.now(UTC).isoformat(),
        "total_files": len(records),
        "total_bytes": sum(r.size_bytes for r in records),
        "files": [asdict(rec) for rec in records],
    }
    manifest_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def fetch_upstream_lfs_metadata(client: httpx.Client) -> dict[str, tuple[str, int]]:
    """Query Hugging Face recursive tree API for authoritative Git-LFS `(sha256, size_bytes)`."""
    response = client.get(HF_TREE_API_URL, params={"recursive": "true"}, timeout=30.0)
    response.raise_for_status()
    metadata: dict[str, tuple[str, int]] = {}
    for entry in response.json():
        path = str(entry.get("path", ""))
        lfs = entry.get("lfs")
        if isinstance(lfs, dict) and lfs.get("oid") and lfs.get("size") is not None:
            metadata[path] = (str(lfs["oid"]).lower(), int(lfs["size"]))
    return metadata


def verify_local_file(
    path: Path,
    *,
    expected_sha256: str | None = None,
    expected_size: int | None = None,
) -> tuple[str, int]:
    """Compute SHA-256 + byte size for `path` and assert exact match against expected values."""
    if not path.is_file():
        raise IntegrityError(f"Missing expected file: {path}")
    actual_sha256, actual_size = compute_file_sha256(path)
    if expected_size is not None and actual_size != expected_size:
        raise IntegrityError(
            f"Byte-size mismatch for {path.name}: expected {expected_size}, got {actual_size}"
        )
    if expected_sha256 is not None and actual_sha256.lower() != expected_sha256.lower():
        raise IntegrityError(
            f"SHA-256 mismatch for {path.name}: expected {expected_sha256}, got {actual_sha256}"
        )
    return actual_sha256, actual_size


def _stream_download(
    client: httpx.Client,
    url: str,
    destination: Path,
    *,
    expected_sha256: str | None = None,
    expected_size: int | None = None,
) -> tuple[str, int]:
    """Download `url` to `destination` atomically via a `.part` file while hashing."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    part_path = destination.with_suffix(destination.suffix + ".part")
    digest = hashlib.sha256()
    total_bytes = 0

    try:
        with client.stream("GET", url, follow_redirects=True, timeout=300.0) as response:
            response.raise_for_status()
            with part_path.open("wb") as handle:
                for chunk in response.iter_bytes(chunk_size=CHUNK_SIZE_BYTES):
                    if not chunk:
                        continue
                    handle.write(chunk)
                    digest.update(chunk)
                    total_bytes += len(chunk)

        actual_sha256 = digest.hexdigest()
        if expected_size is not None and total_bytes != expected_size:
            raise IntegrityError(
                f"Downloaded size mismatch for {destination.name}: "
                f"expected {expected_size}, got {total_bytes}"
            )
        if expected_sha256 is not None and actual_sha256.lower() != expected_sha256.lower():
            raise IntegrityError(
                f"Downloaded SHA-256 mismatch for {destination.name}: "
                f"expected {expected_sha256}, got {actual_sha256}"
            )
        part_path.replace(destination)
        return actual_sha256, total_bytes
    except Exception:
        if part_path.exists():
            part_path.unlink(missing_ok=True)
        raise


def sync_lade_dataset(
    settings: Settings,
    *,
    verify_only: bool = False,
    force: bool = False,
    console: Console | None = None,
) -> list[FileChecksumRecord]:
    """Ensure all 13 non-redundant LaDe files exist locally and match pinned/upstream SHA-256."""
    out = console or Console()
    target_dir = settings.raw_lade_dir
    local_manifest_path = target_dir / "manifest.sha256.json"
    pinned_manifest_path = settings.manifests_dir / "lade_10m.sha256.json"

    pinned = load_pinned_manifest(pinned_manifest_path)
    if not pinned:
        pinned = load_pinned_manifest(local_manifest_path)

    headers: dict[str, str] = {"User-Agent": "omnichannel-marketplace-engine/0.1.0"}
    if settings.hf_token:
        headers["Authorization"] = f"Bearer {settings.hf_token}"

    records: list[FileChecksumRecord] = []

    if verify_only:
        for filename, remote_path, group in DATASET_FILES:
            dest = target_dir / filename
            exp = pinned.get(filename)
            sha, size = verify_local_file(
                dest,
                expected_sha256=exp.sha256 if exp else None,
                expected_size=exp.size_bytes if exp else None,
            )
            records.append(
                FileChecksumRecord(
                    filename=filename,
                    remote_path=remote_path,
                    group=group,
                    url=f"{HF_BASE_URL}/{remote_path}",
                    size_bytes=size,
                    sha256=sha,
                )
            )
        return records

    with httpx.Client(headers=headers) as client:
        upstream_lfs: dict[str, tuple[str, int]] = {}
        try:
            upstream_lfs = fetch_upstream_lfs_metadata(client)
        except httpx.HTTPError as exc:
            out.print(f"[yellow]Warning:[/yellow] Could not query HF LFS metadata API: {exc}")

        for filename, remote_path, group in DATASET_FILES:
            dest = target_dir / filename
            url = f"{HF_BASE_URL}/{remote_path}"
            pinned_rec = pinned.get(filename)
            upstream_info = upstream_lfs.get(remote_path)

            expected_sha = (
                pinned_rec.sha256 if pinned_rec else (upstream_info[0] if upstream_info else None)
            )
            expected_size = (
                pinned_rec.size_bytes
                if pinned_rec
                else (upstream_info[1] if upstream_info else None)
            )

            if pinned_rec and upstream_info and pinned_rec.sha256 != upstream_info[0]:
                raise IntegrityError(
                    f"Upstream HF LFS hash for {filename} drifted from pinned manifest! "
                    f"Pinned={pinned_rec.sha256}, Upstream={upstream_info[0]}"
                )

            if dest.is_file() and not force:
                try:
                    sha, size = verify_local_file(
                        dest,
                        expected_sha256=expected_sha,
                        expected_size=expected_size,
                    )
                    out.print(f"[green]Verified cached[/green] {filename} ({size:,} bytes)")
                    records.append(
                        FileChecksumRecord(
                            filename=filename,
                            remote_path=remote_path,
                            group=group,
                            url=url,
                            size_bytes=size,
                            sha256=sha,
                        )
                    )
                    continue
                except IntegrityError as exc:
                    out.print(f"[yellow]Re-downloading {filename}:[/yellow] {exc}")

            out.print(f"[cyan]Downloading[/cyan] {filename} ...")
            sha, size = _stream_download(
                client,
                url,
                dest,
                expected_sha256=expected_sha,
                expected_size=expected_size,
            )
            out.print(
                f"[green]Verified download[/green] {filename} "
                f"({size / (1024 * 1024):.2f} MiB, sha256={sha[:12]}...)"
            )
            records.append(
                FileChecksumRecord(
                    filename=filename,
                    remote_path=remote_path,
                    group=group,
                    url=url,
                    size_bytes=size,
                    sha256=sha,
                )
            )

    write_manifest(local_manifest_path, records)
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download and SHA-256 verify Cainiao-AI/LaDe (13 non-redundant files)."
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify local files against SHA-256 manifest without making network requests.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download files even if already present and verified locally.",
    )
    parser.add_argument(
        "--update-pinned-manifest",
        action="store_true",
        help="Write the verified SHA-256 manifest to tracked manifests/lade_10m.sha256.json.",
    )
    args = parser.parse_args(argv)

    console = Console()
    settings = Settings.from_env()
    records = sync_lade_dataset(
        settings,
        verify_only=args.verify_only,
        force=args.force,
        console=console,
    )

    if args.update_pinned_manifest:
        pinned_path = settings.manifests_dir / "lade_10m.sha256.json"
        write_manifest(pinned_path, records)
        console.print(f"[green]Updated pinned manifest:[/green] {pinned_path}")

    table = Table(title=f"Cainiao-AI/LaDe Verified Manifest ({DATASET_REPO})")
    table.add_column("Group", style="cyan")
    table.add_column("File", style="bold")
    table.add_column("Size (MiB)", justify="right")
    table.add_column("SHA-256")
    for rec in records:
        table.add_row(
            rec.group,
            rec.filename,
            f"{rec.size_bytes / (1024 * 1024):.2f}",
            rec.sha256,
        )
    console.print(table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
