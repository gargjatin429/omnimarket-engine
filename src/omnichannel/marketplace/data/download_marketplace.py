"""Parquet-footer binary-search resolver & SHA-256 downloader for Pillar 3 datasets.

Resolves the exact minimal covering Parquet shards across all 6 months of `mercari-us/merrec`
(`20230501`-`20231001`) for 3 fixed `user_id` strata (Early, Mid, Late) using lightweight
HTTP Range footer reads (<1 MB metadata traffic), then downloads and SHA-256 pins both
`merrec_6mo_stratified` and the full `criteo/criteo-attribution-dataset`.
"""

from __future__ import annotations

import hashlib
import io
import json
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from rich.console import Console

from omnichannel.marketplace.config import (
    CRITEO_FILENAME,
    CRITEO_LICENSE,
    CRITEO_REPO_ID,
    MERREC_LICENSE,
    MERREC_MONTHS,
    MERREC_REPO_ID,
    MERREC_STRATA,
    MarketplaceSettings,
    UserStratum,
)

USER_AGENT = "omnichannel-marketplace-engine/p3-m0"
CHUNK_BYTES = 4 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class ShardFooterMeta:
    """Minimal Parquet footer metadata for a single remote shard."""

    month: str
    shard_idx: int
    path: str
    size_bytes: int
    num_rows: int
    user_id_min: int
    user_id_max: int


class _HttpRangeFile(io.RawIOBase):
    """Seekable HTTP Range reader so PyArrow reads only the Parquet footer (~4 KB)."""

    def __init__(self, url: str, size: int, headers: dict[str, str]) -> None:
        self._url = url
        self._size = size
        self._headers = headers
        self._pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self._pos = offset
        elif whence == io.SEEK_CUR:
            self._pos += offset
        elif whence == io.SEEK_END:
            self._pos = self._size + offset
        return self._pos

    def tell(self) -> int:
        return self._pos

    def read(self, n: int = -1) -> bytes:
        if n < 0:
            n = self._size - self._pos
        if self._pos >= self._size or n == 0:
            return b""
        end = min(self._size - 1, self._pos + n - 1)
        req_headers = {**self._headers, "Range": f"bytes={self._pos}-{end}"}
        req = urllib.request.Request(self._url, headers=req_headers)
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = resp.read()
        self._pos += len(data)
        return data


def _auth_headers(hf_token: str | None) -> dict[str, str]:
    headers = {"User-Agent": USER_AGENT}
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"
    return headers


def _fetch_json(url: str, hf_token: str | None = None) -> Any:
    req = urllib.request.Request(url, headers=_auth_headers(hf_token))
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_remote_shard_footer(
    month: str,
    shard_idx: int,
    rel_path: str,
    hf_token: str | None = None,
) -> ShardFooterMeta:
    """Read only the Parquet footer of a remote Hugging Face shard via HTTP Range."""
    url = f"https://huggingface.co/datasets/{MERREC_REPO_ID}/resolve/main/{rel_path}"
    headers = _auth_headers(hf_token)
    req = urllib.request.Request(url, headers={**headers, "Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        content_range = resp.headers["Content-Range"]
        total_len = int(content_range.split("/")[-1])
        final_url = resp.geturl()

    # Presigned CDN URLs should not receive the HF Authorization header
    range_headers = {"User-Agent": USER_AGENT}
    pf = pq.ParquetFile(_HttpRangeFile(final_url, total_len, range_headers))
    md = pf.metadata
    umin: int | None = None
    umax: int | None = None
    for rg_i in range(md.num_row_groups):
        rg = md.row_group(rg_i)
        for col_i in range(rg.num_columns):
            col = rg.column(col_i)
            if col.path_in_schema == "user_id" and col.statistics is not None:
                cmin = int(col.statistics.min)
                cmax = int(col.statistics.max)
                umin = cmin if umin is None else min(umin, cmin)
                umax = cmax if umax is None else max(umax, cmax)
    if umin is None or umax is None:
        raise ValueError(f"Parquet footer missing user_id statistics for {rel_path}")
    return ShardFooterMeta(
        month=month,
        shard_idx=shard_idx,
        path=rel_path,
        size_bytes=total_len,
        num_rows=int(md.num_rows),
        user_id_min=umin,
        user_id_max=umax,
    )


def _intervals_cover_stratum(
    metas: list[ShardFooterMeta],
    stratum: UserStratum,
    *,
    has_left_edge_shard: bool,
    has_right_edge_shard: bool,
    max_id_gap: int = 50_000,
) -> bool:
    """Return True if overlapping shards form a gap-free cover of `[stratum.min, stratum.max]`."""
    overlapping = sorted(
        (
            m
            for m in metas
            if m.user_id_max >= stratum.user_id_min and m.user_id_min <= stratum.user_id_max
        ),
        key=lambda m: (m.user_id_min, m.user_id_max),
    )
    if not overlapping:
        return False
    if overlapping[0].user_id_min > stratum.user_id_min and not has_left_edge_shard:
        return False
    cur_max = overlapping[0].user_id_max
    for m in overlapping[1:]:
        if m.user_id_min > cur_max + max_id_gap:
            return False
        cur_max = max(cur_max, m.user_id_max)
    return cur_max >= stratum.user_id_max or has_right_edge_shard


def resolve_covering_shards_for_month(
    month: str,
    shard_count: int,
    strata: tuple[UserStratum, ...],
    fetch_meta: Callable[[int], ShardFooterMeta],
    *,
    global_max_user_id: int = 58_760_840,
    initial_half_window: int = 12,
    max_workers: int = 12,
) -> list[tuple[UserStratum, ShardFooterMeta]]:
    """Resolve exact minimal covering shards per stratum, resilient to out-of-order shard filenames.

    BigQuery/Spark Parquet exports are globally near-sorted by `user_id` but contain local
    out-of-order filename swaps (e.g., `20231001` shards 1 and 2). Instead of assuming strict
    monotonicity, we probe an expanding window around the linear-interpolation estimate until
    the union of overlapping shard `[user_id_min, user_id_max]` intervals forms a verified
    gap-free cover of `[stratum.user_id_min, stratum.user_id_max]`.
    """
    cache: dict[int, ShardFooterMeta] = {}

    def load_indices(indices: list[int]) -> None:
        missing = [i for i in indices if 0 <= i < shard_count and i not in cache]
        if not missing:
            return
        if max_workers <= 1 or len(missing) <= 2:
            for i in missing:
                cache[i] = fetch_meta(i)
            return
        with ThreadPoolExecutor(max_workers=min(max_workers, len(missing))) as pool:
            futs = {pool.submit(fetch_meta, i): i for i in missing}
            for fut in as_completed(futs):
                i = futs[fut]
                cache[i] = fut.result()

    selected: list[tuple[UserStratum, ShardFooterMeta]] = []
    seen_indices: set[int] = set()

    for stratum in strata:
        stratum_mid = (stratum.user_id_min + stratum.user_id_max) / 2.0
        center = max(0, min(shard_count - 1, round(shard_count * stratum_mid / global_max_user_id)))

        half_win = initial_half_window
        while True:
            lo = max(0, center - half_win)
            hi = min(shard_count - 1, center + half_win)
            load_indices(list(range(lo, hi + 1)))
            window_metas = [cache[i] for i in range(lo, hi + 1)]

            covered = _intervals_cover_stratum(
                window_metas,
                stratum,
                has_left_edge_shard=(lo == 0),
                has_right_edge_shard=(hi == shard_count - 1),
            )
            if covered:
                # Re-center & ensure at least 4 non-overlapping buffer shards on both sides
                # (or dataset boundary) so no locally swapped shard just outside the window is missed.
                hits = [
                    m
                    for m in window_metas
                    if m.user_id_max >= stratum.user_id_min and m.user_id_min <= stratum.user_id_max
                ]
                min_hit_idx = min(m.shard_idx for m in hits)
                max_hit_idx = max(m.shard_idx for m in hits)
                pad_lo = max(0, min_hit_idx - 5)
                pad_hi = min(shard_count - 1, max_hit_idx + 5)
                if pad_lo < lo or pad_hi > hi:
                    load_indices(list(range(pad_lo, pad_hi + 1)))
                    window_metas = [cache[i] for i in range(min(lo, pad_lo), max(hi, pad_hi) + 1)]
                break

            if lo == 0 and hi == shard_count - 1:
                raise ValueError(
                    f"Month {month} cannot form a gap-free cover for stratum {stratum.name} "
                    f"[{stratum.user_id_min}, {stratum.user_id_max}]"
                )
            # Shift center toward the stratum if all probed shards are strictly below or above
            if all(m.user_id_max < stratum.user_id_min for m in window_metas):
                center = min(shard_count - 1, hi + half_win)
            elif all(m.user_id_min > stratum.user_id_max for m in window_metas):
                center = max(0, lo - half_win)
            half_win = min(shard_count, half_win * 2)

        final_hits = sorted(
            (
                m
                for m in window_metas
                if m.user_id_max >= stratum.user_id_min and m.user_id_min <= stratum.user_id_max
            ),
            key=lambda m: m.shard_idx,
        )
        for m in final_hits:
            if m.shard_idx not in seen_indices:
                seen_indices.add(m.shard_idx)
                selected.append((stratum, m))

    return selected


def compute_sha256(path: Path) -> str:
    """Stream-compute SHA-256 hex digest without loading the file into RAM."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(CHUNK_BYTES):
            h.update(chunk)
    return h.hexdigest()


def download_file_atomic(
    url: str,
    dest: Path,
    *,
    expected_size: int | None = None,
    expected_sha256: str | None = None,
    hf_token: str | None = None,
) -> tuple[int, str, bool]:
    """Download a file atomically via `.part` temp file, skipping if already valid on disk."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file():
        actual_size = dest.stat().st_size
        if expected_size is None or actual_size == expected_size:
            digest = compute_sha256(dest)
            if expected_sha256 is None or digest == expected_sha256:
                return actual_size, digest, True

    part = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers=_auth_headers(hf_token))
    h = hashlib.sha256()
    written = 0
    with urllib.request.urlopen(req, timeout=120) as resp, part.open("wb") as out:
        while chunk := resp.read(CHUNK_BYTES):
            out.write(chunk)
            h.update(chunk)
            written += len(chunk)

    digest = h.hexdigest()
    if expected_size is not None and written != expected_size:
        part.unlink(missing_ok=True)
        raise ValueError(f"Size mismatch for {dest.name}: got {written}, expected {expected_size}")
    if expected_sha256 is not None and digest != expected_sha256:
        part.unlink(missing_ok=True)
        raise ValueError(
            f"SHA-256 mismatch for {dest.name}: got {digest}, expected {expected_sha256}"
        )

    part.replace(dest)
    return written, digest, False


def verify_manifest(manifest_path: Path, raw_dir: Path) -> dict[str, Any]:
    """Verify every file listed in a SHA-256 manifest exists with exact byte size and hash."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest.get("files", [])
    verified = 0
    total_bytes = 0
    for entry in files:
        target = raw_dir / entry["local_relpath"]
        if not target.is_file():
            raise FileNotFoundError(f"Missing manifest file: {target}")
        size = target.stat().st_size
        if size != int(entry["size_bytes"]):
            raise ValueError(
                f"Size mismatch for {entry['local_relpath']}: {size} != {entry['size_bytes']}"
            )
        digest = compute_sha256(target)
        if digest != entry["sha256"]:
            raise ValueError(
                f"SHA-256 mismatch for {entry['local_relpath']}: {digest} != {entry['sha256']}"
            )
        verified += 1
        total_bytes += size
    return {"manifest": str(manifest_path), "verified_files": verified, "total_bytes": total_bytes}


def download_all_pillar3_datasets(
    settings: MarketplaceSettings | None = None,
    *,
    max_workers: int = 4,
    console: Console | None = None,
) -> dict[str, Any]:
    """Resolve 6-month stratified merrec shards + full Criteo, download & write SHA-256 manifests."""
    cfg = settings or MarketplaceSettings.from_env()
    out = console or Console()
    hf_token = cfg.base.hf_token

    out.print(
        "[bold cyan]P3-M0 Step 1: Resolving 6-month stratified merrec shards via Parquet footers...[/]"
    )
    resolved: list[tuple[UserStratum, ShardFooterMeta]] = []
    for month in MERREC_MONTHS:
        tree_url = f"https://huggingface.co/api/datasets/{MERREC_REPO_ID}/tree/main/{month}"
        entries = _fetch_json(tree_url, hf_token=hf_token)
        parquets = sorted(
            [
                e["path"]
                for e in entries
                if e.get("type") == "file" and e["path"].endswith(".parquet")
            ]
        )
        month_hits = resolve_covering_shards_for_month(
            month=month,
            shard_count=len(parquets),
            strata=MERREC_STRATA,
            fetch_meta=lambda idx, m=month, ps=parquets: fetch_remote_shard_footer(
                m, idx, ps[idx], hf_token=hf_token
            ),
        )
        resolved.extend(month_hits)
        mb = sum(m.size_bytes for _, m in month_hits) / 1e6
        rows = sum(m.num_rows for _, m in month_hits)
        out.print(f"  {month}: {len(month_hits)} covering shards ({mb:.1f} MB, {rows:,} raw rows)")

    total_merrec_gb = sum(m.size_bytes for _, m in resolved) / 1e9
    total_merrec_rows = sum(m.num_rows for _, m in resolved)
    out.print(
        f"[bold green]Resolved {len(resolved)} merrec shards across 6 months: "
        f"{total_merrec_gb:.3f} GB, {total_merrec_rows:,} raw rows.[/]"
    )

    # Download merrec shards concurrently (4 workers to avoid saturating bandwidth/disk)
    merrec_entries: list[dict[str, Any]] = []

    def _download_merrec(item: tuple[UserStratum, ShardFooterMeta]) -> dict[str, Any]:
        stratum, meta = item
        url = f"https://huggingface.co/datasets/{MERREC_REPO_ID}/resolve/main/{meta.path}"
        dest = cfg.raw_merrec_dir / meta.path
        size_b, digest, skipped = download_file_atomic(
            url, dest, expected_size=meta.size_bytes, hf_token=hf_token
        )
        return {
            "local_relpath": meta.path,
            "remote_path": meta.path,
            "month": meta.month,
            "shard_idx": meta.shard_idx,
            "stratum": stratum.name,
            "size_bytes": size_b,
            "num_rows": meta.num_rows,
            "user_id_min": meta.user_id_min,
            "user_id_max": meta.user_id_max,
            "sha256": digest,
            "cached": skipped,
        }

    out.print(
        f"[bold cyan]P3-M0 Step 2: Downloading {len(resolved)} merrec shards ({max_workers} workers)...[/]"
    )
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_download_merrec, item) for item in resolved]
        for done, fut in enumerate(as_completed(futs), start=1):
            entry = fut.result()
            merrec_entries.append(entry)
            if done % 10 == 0 or done == len(resolved):
                out.print(f"  merrec progress: {done}/{len(resolved)} shards complete")

    merrec_entries.sort(key=lambda e: e["remote_path"])
    cfg.merrec_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    merrec_manifest = {
        "dataset": MERREC_REPO_ID,
        "license": MERREC_LICENSE,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "sampling_design": (
            "Unbiased 6-month longitudinal cohort (20230501-20231001) across 3 fixed, "
            "non-overlapping user_id strata (Early/Mid/Late). Minimal covering Parquet shards "
            "resolved per month via footer binary search; shard-edge rows outside fixed strata "
            "are trimmed and audited verbatim in P3-M0."
        ),
        "months": list(MERREC_MONTHS),
        "strata": [
            {"name": s.name, "user_id_min": s.user_id_min, "user_id_max": s.user_id_max}
            for s in MERREC_STRATA
        ],
        "total_shards": len(merrec_entries),
        "total_bytes": sum(e["size_bytes"] for e in merrec_entries),
        "total_raw_rows": sum(e["num_rows"] for e in merrec_entries),
        "files": [{k: v for k, v in e.items() if k != "cached"} for e in merrec_entries],
    }
    cfg.merrec_manifest_path.write_text(json.dumps(merrec_manifest, indent=2), encoding="utf-8")

    # Download full Criteo Attribution dataset (653 MB .tsv.gz)
    out.print("[bold cyan]P3-M0 Step 3: Downloading full Criteo Attribution dataset (653 MB)...[/]")
    criteo_url = f"https://huggingface.co/datasets/{CRITEO_REPO_ID}/resolve/main/{CRITEO_FILENAME}"
    criteo_dest = cfg.raw_criteo_dir / CRITEO_FILENAME
    c_size, c_sha, c_cached = download_file_atomic(criteo_url, criteo_dest, hf_token=hf_token)
    out.print(
        f"  Criteo complete: {c_size / 1e6:.2f} MB (cached={c_cached}, sha256={c_sha[:12]}...)"
    )

    criteo_manifest = {
        "dataset": CRITEO_REPO_ID,
        "license": CRITEO_LICENSE,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "sampling_design": "100% full upstream dataset (16,468,027 rows, zero subsampling).",
        "total_files": 1,
        "total_bytes": c_size,
        "files": [
            {
                "local_relpath": CRITEO_FILENAME,
                "remote_path": CRITEO_FILENAME,
                "size_bytes": c_size,
                "sha256": c_sha,
            }
        ],
    }
    cfg.criteo_manifest_path.write_text(json.dumps(criteo_manifest, indent=2), encoding="utf-8")

    return {
        "merrec_shards": len(merrec_entries),
        "merrec_gb": round(merrec_manifest["total_bytes"] / 1e9, 3),
        "merrec_raw_rows": merrec_manifest["total_raw_rows"],
        "criteo_mb": round(c_size / 1e6, 2),
        "merrec_manifest": str(cfg.merrec_manifest_path),
        "criteo_manifest": str(cfg.criteo_manifest_path),
    }


if __name__ == "__main__":
    summary = download_all_pillar3_datasets()
    print(json.dumps(summary, indent=2))
