"""Binary SHA-256 Merkle tree manifest & O(log N) inclusion proofs for Pillar 3 Bronze."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from omnichannel.marketplace.data.download_marketplace import compute_sha256


def _sha256_pair(left_hex: str, right_hex: str) -> str:
    return hashlib.sha256(bytes.fromhex(left_hex) + bytes.fromhex(right_hex)).hexdigest()


@dataclass(frozen=True, slots=True)
class MerkleLeaf:
    """Single hashed file leaf in the Bronze Merkle manifest."""

    relpath: str
    size_bytes: int
    sha256: str


@dataclass(frozen=True, slots=True)
class MerkleProofStep:
    """Single sibling step along a leaf-to-root O(log N) Merkle proof."""

    direction: str  # "left" or "right" sibling
    sibling_hash: str


class BinaryMerkleTree:
    """Deterministic binary SHA-256 Merkle tree over sorted Bronze Parquet files."""

    def __init__(self, leaves: list[MerkleLeaf]) -> None:
        if not leaves:
            raise ValueError("Cannot build Merkle tree from empty leaf list")
        self.leaves: list[MerkleLeaf] = sorted(leaves, key=lambda x: x.relpath)
        self.levels: list[list[str]] = self._build_levels([leaf.sha256 for leaf in self.leaves])

    @staticmethod
    def _build_levels(leaf_hashes: list[str]) -> list[list[str]]:
        levels: list[list[str]] = [list(leaf_hashes)]
        current = list(leaf_hashes)
        while len(current) > 1:
            if len(current) % 2 == 1:
                current.append(current[-1])
            nxt = [_sha256_pair(current[i], current[i + 1]) for i in range(0, len(current), 2)]
            levels.append(nxt)
            current = nxt
        return levels

    @property
    def root(self) -> str:
        return self.levels[-1][0]

    def proof_for_index(self, index: int) -> list[MerkleProofStep]:
        """Return O(log N) sibling hashes proving `leaves[index]` belongs to `root`."""
        if not (0 <= index < len(self.leaves)):
            raise IndexError(f"Leaf index {index} out of range (n={len(self.leaves)})")
        proof: list[MerkleProofStep] = []
        idx = index
        for level in self.levels[:-1]:
            padded = list(level)
            if len(padded) % 2 == 1:
                padded.append(padded[-1])
            if idx % 2 == 0:
                proof.append(MerkleProofStep(direction="right", sibling_hash=padded[idx + 1]))
            else:
                proof.append(MerkleProofStep(direction="left", sibling_hash=padded[idx - 1]))
            idx //= 2
        return proof

    @staticmethod
    def verify_proof(leaf_hash: str, proof: list[MerkleProofStep], expected_root: str) -> bool:
        """Verify an O(log N) inclusion proof against `expected_root`."""
        cur = leaf_hash
        for step in proof:
            if step.direction == "right":
                cur = _sha256_pair(cur, step.sibling_hash)
            elif step.direction == "left":
                cur = _sha256_pair(step.sibling_hash, cur)
            else:
                raise ValueError(f"Invalid proof direction: {step.direction!r}")
        return cur == expected_root


def build_bronze_merkle_manifest(bronze_dir: Path) -> tuple[BinaryMerkleTree, dict[str, Any]]:
    """Hash all Parquet files under `bronze_dir`, build Merkle tree, and verify every leaf."""
    parquet_files = sorted(p for p in bronze_dir.rglob("*.parquet") if "benchmarks" not in p.parts)
    if not parquet_files:
        raise FileNotFoundError(f"No Bronze Parquet files found under {bronze_dir}")

    leaves = [
        MerkleLeaf(
            relpath=p.relative_to(bronze_dir).as_posix(),
            size_bytes=p.stat().st_size,
            sha256=compute_sha256(p),
        )
        for p in parquet_files
    ]
    tree = BinaryMerkleTree(leaves)

    # Self-verify O(log N) inclusion proof for every single leaf
    for idx, leaf in enumerate(tree.leaves):
        proof = tree.proof_for_index(idx)
        if not BinaryMerkleTree.verify_proof(leaf.sha256, proof, tree.root):
            raise RuntimeError(f"Merkle self-verification failed for {leaf.relpath}")

    payload: dict[str, Any] = {
        "merkle_root": tree.root,
        "leaf_count": len(tree.leaves),
        "tree_depth": len(tree.levels) - 1,
        "total_bytes": sum(leaf.size_bytes for leaf in tree.leaves),
        "all_leaf_proofs_verified": True,
        "leaves": [
            {"relpath": leaf.relpath, "size_bytes": leaf.size_bytes, "sha256": leaf.sha256}
            for leaf in tree.leaves
        ],
    }
    return tree, payload
