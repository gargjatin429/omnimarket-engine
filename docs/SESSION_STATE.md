# Session State Checkpoint

Short, live handoff file updated after every milestone/commit so any fresh chat can resume with zero quality loss if quota runs out.

- **Updated:** 2026-12-30
- **Active Phase:** **Pillar 3 (`mercari-us/merrec` 6-month stratified + `Criteo Attribution`) — Starting `P3-M0`**
- **Current Branch:** `feat/p3-m0-marketplace-foundation` (branched from `docs/pillar3-marketplace-plan` on `main` @ `d607b00`)
- **Last Commit:** `docs(pillar3): add Pillar 3 master plan (6-month stratified merrec + full Criteo)`
- **Open PR:** None (PR #10 squash-merged cleanly into `main` @ `d607b00`)
- **Untracked Files (DO NOT COMMIT):** `GEMINI_AUDIT_REPORT.md`

## Completed
- Pillar 1 (Modules 0–6 + PR #8): complete & merged on `main` (`18d9113`).
- Pillar 2 (`P2-M0`–`P2-M5`, PR #9 + PR #10): complete & merged on `main` (`d607b00`).
- **Pillar 3 Planning (`docs/pillar3-marketplace-plan`):**
  - Verified live HF metadata, licenses, sizes, and 6-month `merrec` Parquet-footer `user_id` alignment (`20230501`–`20231001`, `2,170` shards, `166.08 GB`).
  - Locked in unbiased **3-stratum 6-month longitudinal cohort** (`Early [0, 550K]`, `Mid [29.00M, 29.55M]`, `Late [56.50M, 57.05M]`) + full `16.47M` Criteo Attribution (`docs/pillar-3-marketplace-plan.md`).

## In Progress (`P3-M0` — Foundation & Raw Empirical Audit)
- Add `splink`, `datasketch`, `networkx` via `uv`.
- Build isolated `src/omnichannel/marketplace/` downloader (Parquet-footer binary-search resolver + SHA-256 manifests), streaming raw audit, 20-row toy proofs, and `tests/test_p3_m0_foundation.py`.

## Known Environment Notes
- DuckDB capped at `4GB` / `8` threads; `OPENBLAS_NUM_THREADS=4` for heavy numeric jobs; `59.5 GB` free on `C:`.
- Local pytest: `.venv\Scripts\pytest.exe -k "not delta_3x" -q` (Windows sandbox blocks `deltalake` writes; Linux CI runs all tests).
- Network commands (`git pull/push`, HF downloads, `gh`, `uv add`) require unsandboxed execution when blocked.
