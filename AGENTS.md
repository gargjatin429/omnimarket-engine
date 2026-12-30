# AGENTS.md — Omnichannel Marketplace Engine

Permanent operating guide for **any fresh AI session** working in `C:\dev\omnichannel-marketplace-engine`. Keep this file concise and up to date as new pillars ship.

---

## 1. User Profile, Goals & Learning Rules (CRITICAL)

- **User profile:** Not a deep tech specialist yet—frontier data engineering, econometric, and operations research jargon is new. Wants to **genuinely learn** while building.
- **Goals:**
  1. Impress senior technical reviewers (Principal Engineers, Staff Data Scientists, Hiring Managers) with real rigor, zero buzzword fluff, and zero shortcuts.
  2. **Hands-on learning loop for every module:**
     - Explain unfamiliar concepts in plain English ("why the naive textbook approach fails").
     - Show a tiny ~20-row hand-verifiable toy proof (automated in `pytest`).
     - Build the full-scale local CPU version.
     - Close with a **Skeptic Audit** + **2–3 plain-English check-in questions** before moving to the next module.
  3. Maintain living documentation (`README.md`, `ARCHITECTURE.md`, `LEARNING_GUIDE.md`, `CASE_STUDY.md`) usable by both humans and future AI sessions.

---

## 2. Anti-Shortcut Contract & Epistemic Hygiene

- **Both baselines, every time:** Always implement the naive textbook baseline *and* the SOTA upgrade side-by-side to quantify bias reduction.
- **Zero silent subsampling:** Process the full real dataset on local CPU using streaming / memory-bounded execution.
- **Zero temporal leakage:** Never leak future dates into features, priors, or forecasts; enforce programmatically in tests.
- **Exact control totals:** Use `DECIMAL` / `INT64` micro-units for financial/unit conservation—never `FLOAT`.
- **Zero hardcoded KPIs or fake metrics:** Every number in docs, JSON audits, and BI must come verbatim from executed pipeline outputs.
- **Strict Epistemic Tagging** on all quantitative claims:
  - `[Empirical Fact]` — directly observed in raw data.
  - `[Causal Estimate]` — estimated via formal identification + assumptions/placebos.
  - `[Calibrated Simulation]` — parameterized scenario assumptions (e.g., currency/margin/cost sliders when source data lacks ledgers).

---

## 3. Local Windows Environment & Quirks

- **OS & Shell:** Native Windows, PowerShell 5.1 (`;` not `&&`/`||`). Repo is outside OneDrive/Dropbox.
- **Hardware:** 16 logical CPU threads (AMD Ryzen), 15.37 GB RAM. Keep DuckDB capped at **`4GB` / `8` threads** (`OME_DUCKDB_MEMORY_LIMIT`, `OME_DUCKDB_THREADS`).
- **Python & Packaging:** Python 3.12 via `uv` (`uv.lock`).
- **Transformation Engine:** `SQLMesh` (`sqlmesh[duckdb]`) — see `docs/adr/001-transformation-engine.md`. Note: `duckdb` pinned `<2.0.0` for `sqlmesh` compatibility; `concurrent_tasks=1`.
- **Sandbox / Tool Quirks:**
  - `deltalake` writes fail inside Windows sandbox (`os error 5`); run local pytest with `-k "not delta_3x"` (Ubuntu Linux CI runs all tests including `delta_3x`).
  - `git push` and `gh` CLI (`C:\Program Files\GitHub CLI\gh.exe`) require network/unsandboxed execution when blocked.
  - Set `OPENBLAS_NUM_THREADS=4` for heavy forecasting/causal/OR runs to prevent OpenBLAS memory spikes.
  - Never commit `data/`, `*.parquet`, `*.duckdb`, `.venv/`, `bi/**/.pbi/`, or untracked audit scratch files (`GEMINI_AUDIT_REPORT.md`).
- **Installed Windows BI Tools:** Power BI Desktop `2.159`, Tabular Editor 2 `2.29.0` (`%LOCALAPPDATA%\Microsoft\WinGet\Packages\TabularEditor.TabularEditor.2_...\TabularEditor.exe`), DAX Studio `3.6.2`.

---

## 4. Model & Thinking-Capacity Routing Rule (Save Quota!)

At the **end of every module check-in** (and whenever starting a new phase), **explicitly recommend** the preferred model tier, thinking effort, and estimated quota impact for the **next** module so the user doesn't waste heavy quota on routine work:

| Task / Module Type | Recommended Model Tier | Thinking Capacity | Relative Quota Cost | Examples |
| :--- | :--- | :--- | :--- | :--- |
| **Routine / Mechanical** | Fast / Light (e.g. Flash) | Low | **Low** | Downloading data, SHA-256 checks, `.gitignore`, scaffolding, simple SQL formatting, README typos, PR/CI watching |
| **Standard Engineering** | Balanced (e.g. Medium/Neon-Med/Helium-Med) | Medium | **Medium** | Bronze/Delta pipelines, Pandera contracts, SQLMesh Silver/Gold models, unit tests, Power BI TMDL wiring, living doc updates |
| **Deep Math / Architecture / Audit** | Heavy / Frontier (e.g. High/Pro) | High | **High** | Designing a new Pillar's architecture, tricky econometrics/causal ID (DoubleML, ASCM, Hawkes, Shapley), OR/MILP/Erlang-X/R-Vine math, debugging subtle bugs, ruthless independent audits |

Include a compact 2-line block at the end of each module check-in:
> **Next Module Recommendation:** `<Model Tier>` at `<Low / Medium / High>` thinking — *Est. quota impact: `<Low / Medium / High>`* (reason: `<1 sentence>`).

---

## 5. Quota-Exhaustion & Clean-Handoff Guardrail

To ensure **zero quality degradation** if quota runs out mid-task:

1. **Always maintain `docs/SESSION_STATE.md`** — keep it short (< 40 lines) and update it **after every completed step, commit, or pipeline run** (and immediately before stopping). Record:
   - Active pillar, module, branch, and last commit/PR status
   - What is DONE vs. IN PROGRESS (exact files modified/uncommitted)
   - Exact next step + command to run
   - Known blockers, warnings, or open decisions
2. **Commit passing checkpoints early** on the module feature branch so unfinished work is never lost.
3. **Resuming in a fresh chat:** A new session reads `AGENTS.md` + `docs/SESSION_STATE.md` first (never dumps the whole repo into context) and picks up cleanly from the exact next step.
4. **Switching pillars = fresh chat:** Do not run two full pillars in one thread. Close a pillar, update `docs/SESSION_STATE.md`, and start the next pillar in a new chat.

---

## 6. Pillar Overview (Read Only What You Need)

- **Pillar 1 (Complete — `FreshRetailNet-50K`, Modules 0–6):** Done on `main` (PRs #1–#7) + audit-hardening PR #8. See `README.md`, `ARCHITECTURE.md`, `CASE_STUDY.md`. **Do NOT re-audit or rebuild Pillar 1 unless requested.**
- **Pillar 2 (Complete — `Cainiao-AI/LaDe`, `P2-M0`–`P2-M5`):** Done on `main` (PR #9) + Part 2 PR #10 (`10.65M` deliveries/pickups, AES-256-GCM crypto-shredding, H3/Hilbert, SQLMesh dwell math, `51.12M` kinematics, 4D R-Vine, Mondrian CQR, Erlang-X HiGHS MILP, unrounded EB SLA, `bi/omnimarket_fulfillment/`). **Do NOT re-audit or rebuild Pillar 2 unless requested.**
- **Pillar 3 (Complete — `mercari-us/merrec` + `Criteo Attribution`, `P3-M0`–`P3-M5`):** Part 1 merged on `main` (PR #11) + Part 2 (`P3-M3`–`P3-M5`, PR #12): `52.31M` clean Bronze events (`35.84M` 6-month 3-stratum `merrec` + `16.47M` full `Criteo`), `98.57%` `(product_id, stime)` pruning, SQLMesh bitemporal `ASOF JOIN`, ASC 606 double-entry ledger (`162,480` entries, `0` cent imbalance, `292` honest `seller_receivable`), MinHash LSH, Splink 5.0 EM, 8-core Ogata Hawkes MLE, Nigrini 2nd-Order Benford, Temporal Motifs, CTMC (`expm(Q*tau)`) + Exact $2^{10}$ Shapley-Owen ROAS, and `bi/omnimarket_marketplace/` (`6.31 MB` VertiPaq, `0` BPA, `10/10` SLA gates). **Do NOT re-audit or rebuild Pillar 3 unless requested.**
