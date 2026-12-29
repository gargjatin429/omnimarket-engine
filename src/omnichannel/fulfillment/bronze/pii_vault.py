"""AES-256-GCM Envelope Encryption & O(1) Crypto-Shredding PII Vault for `Cainiao-AI/LaDe`.

Protects exact raw GPS coordinates (`lat`, `lng`, `accept_gps_lat/lng`, `finish_gps_lat/lng`)
using per-entity Data Encryption Keys (DEKs) wrapped by a Master Key Encryption Key (KEK):
  - Each `(city_code, courier_id)` entity receives a unique 256-bit AES-GCM DEK + 4-byte nonce salt.
  - Exact 6-float64 GPS tuples are packed into 48 bytes and authenticated-encrypted with
    `AAD = "{city_code}|{scenario}|{order_id}"`, preventing cross-row ciphertext swapping.
  - Anonymized Uber H3 cells (`h3_res7`, `h3_res8`, `h3_res9`) remain plaintext in Bronze for
    geospatial analytics.
  - Right-to-be-Forgotten (`crypto_shred_entity`) deletes ONLY the entity's wrapped DEK in
    `pii_key_vault.parquet` in O(1) time without rewriting immutable 10.65M-row Parquet/Delta files.
"""

from __future__ import annotations

import os
import struct
from datetime import UTC, datetime
from pathlib import Path

import polars as pl
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

_GPS_STRUCT = struct.Struct("<6d")  # 48 bytes: lat, lng, acc_lat, acc_lng, fin_lat, fin_lng
_NONCE_STRUCT = struct.Struct("<4sQ")  # 12 bytes: 4-byte DEK salt + 8-byte monotonic counter
_NAN = float("nan")


class CryptoShreddedError(KeyError):
    """Raised when attempting to decrypt PII whose entity key has been crypto-shredded."""


class PIIKeyVault:
    """Envelope-encrypted per-entity DEK vault backed by Parquet + local KEK file."""

    def __init__(self, kek: bytes) -> None:
        if len(kek) != 32:
            raise ValueError(f"KEK must be 32 bytes (AES-256), got {len(kek)}")
        self._kek = kek
        self._kek_cipher = AESGCM(kek)
        # In-memory cache: entity_key -> (AESGCM(dek), 4-byte salt, next_counter, wrapped_record)
        self._active: dict[str, tuple[AESGCM, bytes, int]] = {}
        self._vault_rows: dict[str, dict[str, object]] = {}

    @classmethod
    def create_or_load(cls, kek_path: Path, vault_path: Path) -> PIIKeyVault:
        """Load an existing KEK + vault from disk, or initialize a fresh AES-256 KEK."""
        kek_path.parent.mkdir(parents=True, exist_ok=True)
        if kek_path.is_file():
            kek = kek_path.read_bytes()
        else:
            kek = os.urandom(32)
            kek_path.write_bytes(kek)

        vault = cls(kek)
        if vault_path.is_file():
            df = pl.read_parquet(vault_path)
            for row in df.iter_rows(named=True):
                ek = str(row["entity_key"])
                vault._vault_rows[ek] = dict(row)
                if row["status"] == "ACTIVE" and row["wrapped_dek"] is not None:
                    dek = vault._kek_cipher.decrypt(
                        bytes(row["kek_nonce"]),
                        bytes(row["wrapped_dek"]),
                        ek.encode("utf-8"),
                    )
                    salt = bytes(row["nonce_salt"])
                    next_ctr = int(row["next_counter"])
                    vault._active[ek] = (AESGCM(dek), salt, next_ctr)
        return vault

    def get_or_create_entity(self, entity_key: str) -> tuple[AESGCM, bytes, int]:
        """Return active `(cipher, nonce_salt, next_counter)` for `entity_key`, minting DEK if new."""
        entry = self._active.get(entity_key)
        if entry is not None:
            return entry

        existing = self._vault_rows.get(entity_key)
        if existing is not None and existing.get("status") == "SHREDDED":
            raise CryptoShreddedError(
                f"Entity {entity_key!r} has been crypto-shredded and cannot be re-encrypted."
            )

        dek = os.urandom(32)
        kek_nonce = os.urandom(12)
        nonce_salt = os.urandom(4)
        wrapped_dek = self._kek_cipher.encrypt(kek_nonce, dek, entity_key.encode("utf-8"))
        cipher = AESGCM(dek)
        self._active[entity_key] = (cipher, nonce_salt, 0)
        self._vault_rows[entity_key] = {
            "entity_key": entity_key,
            "status": "ACTIVE",
            "kek_nonce": kek_nonce,
            "wrapped_dek": wrapped_dek,
            "nonce_salt": nonce_salt,
            "next_counter": 0,
            "created_utc": datetime.now(UTC).isoformat(),
            "shredded_utc": None,
        }
        return self._active[entity_key]

    def encrypt_gps_row(
        self,
        entity_key: str,
        aad: bytes,
        lat: float | None,
        lng: float | None,
        accept_gps_lat: float | None,
        accept_gps_lng: float | None,
        finish_gps_lat: float | None,
        finish_gps_lng: float | None,
    ) -> bytes:
        """Envelope-encrypt a single 6-coordinate GPS tuple into a 76-byte authenticated blob."""
        cipher, salt, ctr = self.get_or_create_entity(entity_key)
        nonce = _NONCE_STRUCT.pack(salt, ctr)
        self._active[entity_key] = (cipher, salt, ctr + 1)
        plaintext = _GPS_STRUCT.pack(
            _NAN if lat is None else lat,
            _NAN if lng is None else lng,
            _NAN if accept_gps_lat is None else accept_gps_lat,
            _NAN if accept_gps_lng is None else accept_gps_lng,
            _NAN if finish_gps_lat is None else finish_gps_lat,
            _NAN if finish_gps_lng is None else finish_gps_lng,
        )
        return nonce + cipher.encrypt(nonce, plaintext, aad)

    def encrypt_gps_batch(
        self,
        entity_keys: list[str],
        aads: list[bytes],
        lats: list[float | None],
        lngs: list[float | None],
        acc_lats: list[float | None],
        acc_lngs: list[float | None],
        fin_lats: list[float | None],
        fin_lngs: list[float | None],
    ) -> list[bytes]:
        """High-throughput vectorized Python loop encrypting a chunk of GPS tuples."""
        out: list[bytes] = []
        pack_gps = _GPS_STRUCT.pack
        pack_nonce = _NONCE_STRUCT.pack
        active = self._active
        get_or_create = self.get_or_create_entity
        nan = _NAN

        for ek, aad, la, ln, ala, aln, fla, fln in zip(
            entity_keys, aads, lats, lngs, acc_lats, acc_lngs, fin_lats, fin_lngs, strict=True
        ):
            entry = active.get(ek)
            if entry is None:
                entry = get_or_create(ek)
            cipher, salt, ctr = entry
            nonce = pack_nonce(salt, ctr)
            active[ek] = (cipher, salt, ctr + 1)
            pt = pack_gps(
                nan if la is None else la,
                nan if ln is None else ln,
                nan if ala is None else ala,
                nan if aln is None else aln,
                nan if fla is None else fla,
                nan if fln is None else fln,
            )
            out.append(nonce + cipher.encrypt(nonce, pt, aad))
        return out

    def decrypt_gps_row(self, entity_key: str, aad: bytes, payload: bytes) -> tuple[float, ...]:
        """Decrypt a 76-byte GPS blob; raises `CryptoShreddedError` if entity was shredded."""
        entry = self._active.get(entity_key)
        if entry is None:
            raise CryptoShreddedError(
                f"Cannot decrypt PII for {entity_key!r}: key missing or crypto-shredded."
            )
        cipher = entry[0]
        nonce = payload[:12]
        ciphertext = payload[12:]
        plaintext = cipher.decrypt(nonce, ciphertext, aad)
        return _GPS_STRUCT.unpack(plaintext)

    def crypto_shred_entity(self, entity_key: str) -> bool:
        """O(1) Right-to-be-Forgotten erasure: permanently destroy the entity's wrapped DEK."""
        existed = entity_key in self._vault_rows
        self._active.pop(entity_key, None)
        if existed:
            row = self._vault_rows[entity_key]
            row["status"] = "SHREDDED"
            row["kek_nonce"] = None
            row["wrapped_dek"] = None
            row["nonce_salt"] = None
            row["shredded_utc"] = datetime.now(UTC).isoformat()
        return existed

    @property
    def active_key_count(self) -> int:
        return len(self._active)

    @property
    def shredded_key_count(self) -> int:
        return sum(1 for r in self._vault_rows.values() if r.get("status") == "SHREDDED")

    def save(self, vault_path: Path) -> Path:
        """Persist the key vault table to Parquet with updated counters and shredded statuses."""
        vault_path.parent.mkdir(parents=True, exist_ok=True)
        for ek, (_, _, ctr) in self._active.items():
            self._vault_rows[ek]["next_counter"] = ctr

        schema = {
            "entity_key": pl.Utf8,
            "status": pl.Utf8,
            "kek_nonce": pl.Binary,
            "wrapped_dek": pl.Binary,
            "nonce_salt": pl.Binary,
            "next_counter": pl.Int64,
            "created_utc": pl.Utf8,
            "shredded_utc": pl.Utf8,
        }
        rows = list(self._vault_rows.values())
        df = pl.DataFrame(rows, schema=schema) if rows else pl.DataFrame(schema=schema)
        df.write_parquet(vault_path, compression="zstd")
        return vault_path
