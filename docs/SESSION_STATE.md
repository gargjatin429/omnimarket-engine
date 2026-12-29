# Session State Checkpoint

Short, live handoff file updated after every milestone/commit so any fresh chat can resume with zero quality loss if quota runs out.

- **Updated:** 2026-12-30
- **Active Phase:** **Pillar 3 (`mercari-us/merrec` 6-month stratified + full `Criteo Attribution`) — `P3-M0` Complete, Ready for `P3-M1`**
- **Current Branch:** `feat/p3-m0-marketplace-foundation` (branched from `docs/pillar3-marketplace-plan` on `main` @ `d607b00`)
- **Last Commit:** `feat(p3-m0): 6-month stratified merrec + full Criteo manifests, audit & toy proofs`
- **Open PR:** None (PR #10 squash-merged into `main` @ `d607b00`)
- **Untracked Files (DO NOT COMMIT):** `GEMINI_AUDIT_REPORT.md`

## Completed
- Pillar 1 (Modules 0–6 + PR #8): complete & merged on `main` (`18d9113`).
- Pillar 2 (`P2-M0`–`P2-M5`, PR #9 + PR #10): complete & merged on `main` (`d607b00`).
- **Pillar 3 `P3-M0` (`feat/p3-m0-marketplace-foundation`):**
  - Added `splink==5.0.0`, `datasketch==2.1.0`, `networkx` via `uv`.
  - Built isolated `src/omnichannel/marketplace/` (`config.py`, out-of-order-resilient Parquet-footer resolver & SHA-256 downloader, streaming raw audit, 20-row boundary-trim & bitemporal `ASOF JOIN` toy proofs) + `tests/test_p3_m0_foundation.py`.
  - Downloaded & SHA-256 pinned `76` `merrec` shards (`5.920 GB`, `45,340,336` raw -> `35,844,513` clean in-stratum rows across May–Oct 2023, `155,848` users, `32,289` active all 6 months, `31,490` `buy_comp` = `$1,448,067.27` GMV) + full `Criteo` (`653.02 MB`, `16,468,027` impressions, `435,810` conversions, `0` negative-lag).
  - Key real-data discoveries (`data/audits/marketplace/p3_m0_audit.json`): (1) BigQuery Parquet filenames have local out-of-order swaps (resolved via gap-free window probe); (2) raw `merrec` has `0` `item_id` price changes (static item snapshot — so `P3-M2` bitemporal `ASOF JOIN` targets real `product_id` market-price curves + `P3-M1` late-restatement replay); (3) `23.22%` exact normalized title collision across `16.67M` items; (4) `late` stratum has `~50%` higher GMV (`$615K`) than `early` (`$411K`); (5) Criteo multi-touch conversions average `1.02` distinct campaigns (`cat` placement/touch-type states are key for `P3-M4`).
  - Verified `ruff check`, `ruff format --check`, and `66/66` local pytest PASS (`7/7` new `P3-M0` tests).

## Exact Next Steps
1. User signs off on `P3-M0` check-in (confirming `product_id` bitemporal market-price + restatement replay design for `P3-M1`/`P3-M2`).
2. Branch `feat/p3-m1-marketplace-bronze` from `feat/p3-m0-marketplace-foundation` and build **Layer 2 Streaming Bronze** (`~52.3M` clean combined rows via Polars streaming + ADBC, Pandera, Delta 3.x + Merkle, late-restatement replay, and sort-pruning benchmark).

## Known Environment Notes
- DuckDB capped at `4GB` / `8` threads; `OPENBLAS_NUM_THREADS=4`; local pytest: `.venv\Scripts\pytest.exe -k "not delta_3x" -q`.
- Network commands (`git pull/push`, HF downloads, `gh`, `uv add`) require unsandboxed execution when blocked.
