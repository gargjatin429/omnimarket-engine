# Learning Guide — From First Principles to Production Rigor

This is a **living curriculum** updated at the end of every module. Every unfamiliar data engineering, econometric, or operations research concept follows a strict 4-step pattern:

1. **Plain-English Intuition:** What problem does this solve, and *why does the naive textbook approach fail*?
2. **~20-Row Hand-Verifiable Toy Proof:** Small numbers you can verify with a pocket calculator and automated `pytest` assertions.
3. **Full-Scale CPU Implementation:** Running the exact same principle on all 4.85M daily / 116.4M hourly slots of `FreshRetailNet-50K`.
4. **Skeptic Audit + Check-In Questions:** Challenging our own work like a hostile Principal Engineer.

---

## Module 0: Foundation, Reproducibility & Epistemic Hygiene

### Concept 0.1 — Why "Works on My Machine" Breaks Data Science (`uv` + Lockfiles)
- **Naive approach:** `pip install polars duckdb` directly into a global Python installation. Six months later (or on a reviewer's laptop), a minor package bump silently changes default behavior, breaks a C-extension wheel on Windows, or fails to resolve conflicting dependencies.
- **Engineering upgrade:** Pin `.python-version` (`3.12`), declare constraints in `pyproject.toml`, and commit `uv.lock`. Every package—and every sub-dependency's exact hash—is frozen so `uv sync --frozen` builds an identical environment on your Windows laptop and on GitHub Actions Linux CI.

### Concept 0.2 — Cryptographic Fingerprinting (SHA-256 Manifests)
- **Naive approach:** Either commit a 110 MB `.parquet` file into Git (bloating repository history forever) OR tell users "just go download the dataset from the website" without verifying what they actually got. If the upstream dataset is silently edited, truncated during a Wi-Fi hiccup, or corrupted on disk, every downstream metric silently drifts.
- **Engineering upgrade:** Keep raw data out of Git (`.gitignore`), download it programmatically, and compute a **SHA-256 cryptographic hash** (a 64-character hex fingerprint). Because of the **avalanche effect**, flipping even *one single bit* in a 102 MB file completely changes the fingerprint.
- **Toy proof:** In `tests/test_mod00_foundation.py`, we hash `b"freshretail-row-1"` vs. `b"freshretail-row-2"` (a 1-character change) and assert that their 64-character SHA-256 digests share no structural similarity and differ completely.

### Concept 0.3 — Epistemic Hygiene (`[Empirical Fact]` vs. `[Causal Estimate]` vs. `[Calibrated Simulation]`)
- **Naive approach:** A public retail dataset only has *units sold* (`sale_amount`), not unit price or unit cost. A naive portfolio project invents `price = $10` and `margin = 30%`, then writes *"Our model generated $4.2M in incremental profit!"* A Staff Data Scientist spots the invented price in 5 seconds and stops reading.
- **Engineering upgrade:** Separate what the data **proves** from what we **estimate** and what we **simulate**:
  - `[Empirical Fact]` — observed directly (e.g., 44.27% of store-SKU-days experience an open-hour stockout).
  - `[Causal Estimate]` — estimated with explicit identification assumptions (e.g., DoubleML unit elasticity, stratified by `activity_flag`).
  - `[Calibrated Simulation]` — dollar/margin impacts explicitly tied to interactive Power BI What-If sliders so executives choose their own margin assumptions.

### Concept 0.4 — Data Quarantine vs. Silent Ingestion (20-Row Hand-Verifiable Toy Proof)
- **Why naive ingestion fails:** Raw `FreshRetailNet-50K` `train.parquet` contains **16,039** rows with `discount == 0.0` (which would falsely mean "100% free giveaway" when `1.0` = full price) and **34** rows with `discount > 1.0` (up to `1.088`, an impossible >100% discount multiplier). If you run analytics or causal elasticity directly on raw data without quarantining anomalies, those corrupted rows pull down the average discount and bias every downstream model.
- **20-Row Hand-Verifiable Toy Dataset** (verified automatically in `tests/test_mod00_foundation.py::test_toy_20_row_quarantine_bias_proof`):
  - **16 clean rows:**
    - 8 full-price rows: `discount = 1.00` (sum = `8.00`)
    - 4 mild-promo rows: `discount = 0.80` (sum = `3.20`)
    - 4 deep-promo rows: `discount = 0.60` (sum = `2.40`)
    - *Clean sum* = `8.00 + 3.20 + 2.40 = 13.60` across 16 rows → **True clean mean discount = `13.60 / 16 = 0.8500`** (average 15.0% off).
  - **4 corrupted rows:**
    - 3 rows with `discount = 0.00` (missing/zeroed-out price multiplier coded as zero)
    - 1 row with `discount = 1.088` (out-of-range surcharge anomaly matching the real dataset max)
    - *Raw total sum* = `13.60 + 0.00 + 0.00 + 0.00 + 1.088 = 14.688` across 20 rows → **Naive raw mean discount = `14.688 / 20 = 0.7344`** (falsely looks like 26.6% off!).
- **Quantified Naive Bias:** `0.7344 - 0.8500 = -0.1156` (**-13.6% relative distortion** in average discount multiplier, or **+11.56 percentage points of fake discount depth**!) from just 4 unquarantined rows.
- **Takeaway:** Never silently drop bad rows (which hides upstream pipeline bugs) and never silently ingest them (which poisons models). Route them deterministically into an auditable **`bronze_quarantine`** table (built in Module 1) while measuring their exact footprint right here in Module 0.

### Module 0 — Skeptic Audit (Self-Critique)
1. *"If `data/` is gitignored, how do I know your raw audit numbers came from the real dataset and not a tweaked local copy?"*
   - **Defense:** `download_freshretail.py` downloads directly from the official Hugging Face dataset repo (`Dingdong-Inc/FreshRetailNet-50K`) and records exact byte sizes + SHA-256 hashes in `data/raw/freshretailnet_50k/manifest.sha256.json`. Anyone running the script reproduces the exact hashes and exact audit JSON.
2. *"Why pin Python 3.12 when Python 3.14 is already installed on your machine?"*
   - **Defense:** Cutting-edge data/econometric wheels (`sqlmesh`, `deltalake`, `statsforecast`, `doubleml`, `mapie`, `highspy`) lag bleeding-edge CPython releases. Python 3.12 is the verified conflict-free ABI target for the entire 7-layer stack, isolated safely via `uv` without touching system Python.
3. *"Isn't running a raw audit in Module 0 redundant with Module 1's Pandera contracts?"*
   - **Defense:** No—Module 0 verifies empirical ground truth *before* designing Bronze/Silver schemas (so our quarantine thresholds and two-tier memory budgets are grounded in measured facts, not guesses). Module 1 enforces those contracts continuously on every incremental batch.

---

## Upcoming Modules (To Be Populated as Built)
- **Module 1:** Incremental Replay, Polars Streaming, ADBC Zero-Copy, Delta Lake Deletion Vectors & CDF, Merkle Manifests, Pandera Micro-Batch Contracts.
- **Module 2:** SQLMesh Virtual Data Environments, Gap-and-Island Stockout Spells, Temporal Spines, 4-4-5 Calendars, Kimball Multi-Grain Facts, SQLGlot AST Lineage.
- **Module 3:** MNAR Censored Demand Recovery, Conformal Prediction (MAPIE), Two-Tier Hierarchical Reconciliation (MinT Shrinkage + WLS).
- **Module 4:** R-Vine Copula + SCM Causal Simulator, DoubleML + Neyman Orthogonality, Stratified Elasticity, ASCM & CUPAC Weather Shock.
- **Module 5:** HiGHS MILP Allocation, Empirical Bayes Beta-Binomial Shrinkage, Sobol Quasi-Monte Carlo Risk.
- **Module 6:** Native Power BI PBIP/TMDL, VertiPaq Optimization, Tabular Editor BPA, Hypothesis Metamorphic Testing.
