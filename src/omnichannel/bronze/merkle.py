"""SHA-256 Merkle Tree Manifest for cryptographic Bronze partition verification.

Why naive flat checksums fall short:
- A flat list of file hashes gives no single compact commitment over the entire Bronze lakehouse.
- A binary SHA-256 Merkle Tree rolls every partition's `(partition_key, row_count, exact_micro_units,
  delta_version)` into a single 64-character root hash AND produces O(log N) inclusion proofs so
  any single partition can be verified or pinpointed if tampered with.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hash_leaf(payload: str) -> str:
    """Domain-separated SHA-256 leaf hash (`0x00 || payload`) preventing second-preimage attacks."""
    return _sha256_hex(b"\x00" + payload.encode("utf-8"))


def hash_internal(left_hex: str, right_hex: str) -> str:
    """Domain-separated SHA-256 internal node hash (`0x01 || left || right`)."""
    return _sha256_hex(b"\x01" + bytes.fromhex(left_hex) + bytes.fromhex(right_hex))


@dataclass(frozen=True, slots=True)
class MerkleLeaf:
    """Immutable cryptographic leaf describing one Bronze partition or batch."""

    partition_key: str
    row_count: int
    exact_units_micro: int
    delta_version: int
    leaf_hash: str

    @classmethod
    def from_partition(
        cls,
        partition_key: str,
        row_count: int,
        exact_units_micro: int,
        delta_version: int,
    ) -> MerkleLeaf:
        canonical = json.dumps(
            {
                "partition_key": partition_key,
                "row_count": int(row_count),
                "exact_units_micro": int(exact_units_micro),
                "delta_version": int(delta_version),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return cls(
            partition_key=partition_key,
            row_count=int(row_count),
            exact_units_micro=int(exact_units_micro),
            delta_version=int(delta_version),
            leaf_hash=hash_leaf(canonical),
        )


@dataclass(frozen=True, slots=True)
class ProofStep:
    position: Literal["left", "right"]
    sibling_hash: str


@dataclass(frozen=True, slots=True)
class MerkleManifest:
    """Complete Merkle root commitment + per-partition inclusion proofs."""

    table_name: str
    delta_version: int
    total_rows: int
    total_units_micro: int
    merkle_root: str
    leaves: list[MerkleLeaf]
    proofs: dict[str, list[ProofStep]]
    generated_utc: str

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "table_name": self.table_name,
            "delta_version": self.delta_version,
            "total_rows": self.total_rows,
            "total_units_micro": self.total_units_micro,
            "merkle_root": self.merkle_root,
            "generated_utc": self.generated_utc,
            "leaves": [asdict(leaf) for leaf in self.leaves],
            "proofs": {k: [asdict(step) for step in steps] for k, steps in self.proofs.items()},
        }
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def build_merkle_manifest(
    table_name: str,
    delta_version: int,
    leaves: list[MerkleLeaf],
) -> MerkleManifest:
    """Build a deterministic binary SHA-256 Merkle tree sorted by `partition_key`."""
    if not leaves:
        raise ValueError("Cannot build Merkle manifest from empty leaf list.")

    ordered = sorted(leaves, key=lambda leaf: leaf.partition_key)
    levels: list[list[str]] = [[leaf.leaf_hash for leaf in ordered]]

    while len(levels[-1]) > 1:
        prev = levels[-1]
        if len(prev) % 2 == 1:
            prev = [*prev, prev[-1]]  # standard Merkle odd-node duplication
        next_level = [hash_internal(prev[i], prev[i + 1]) for i in range(0, len(prev), 2)]
        levels.append(next_level)

    root = levels[-1][0]
    proofs: dict[str, list[ProofStep]] = {}

    for idx, leaf in enumerate(ordered):
        steps: list[ProofStep] = []
        cursor = idx
        for level in levels[:-1]:
            padded = [*level, level[-1]] if len(level) % 2 == 1 else level
            if cursor % 2 == 0:
                steps.append(ProofStep(position="right", sibling_hash=padded[cursor + 1]))
            else:
                steps.append(ProofStep(position="left", sibling_hash=padded[cursor - 1]))
            cursor //= 2
        proofs[leaf.partition_key] = steps

    return MerkleManifest(
        table_name=table_name,
        delta_version=delta_version,
        total_rows=sum(leaf.row_count for leaf in ordered),
        total_units_micro=sum(leaf.exact_units_micro for leaf in ordered),
        merkle_root=root,
        leaves=ordered,
        proofs=proofs,
        generated_utc=datetime.now(UTC).isoformat(),
    )


def verify_merkle_proof(
    leaf_hash: str,
    proof: list[ProofStep],
    expected_root: str,
) -> bool:
    """Verify O(log N) Merkle inclusion proof for a single leaf against `expected_root`."""
    current = leaf_hash
    for step in proof:
        if step.position == "right":
            current = hash_internal(current, step.sibling_hash)
        else:
            current = hash_internal(step.sibling_hash, current)
    return current == expected_root
