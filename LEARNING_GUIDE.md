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

## Module 1: Bronze Delta Lakehouse, Streaming Contracts, ADBC, Merkle Trees & Storage Physics

### Concept 1.1 — Why "One-Shot Batch Overwrite" Fails in Production (Incremental Replay + Delta Lake 3.x)
- **Naive approach:** Load all 90 days into memory, `df.write_parquet("bronze.parquet")`, and call it a day. The moment a late-arriving store backfill lands, a preliminary POS figure gets restated 25 days later, a compliance purge deletes a bad batch, or the laptop crashes mid-write, a raw Parquet folder corrupts silently, creates duplicate primary keys, or loses history forever.
- **Engineering upgrade:** **Delta Lake 3.x** (`min_reader_version=3`, `min_writer_version=7`) wraps Parquet files in an ACID transaction log (`_delta_log/*.json`) with:
  - **Idempotent `MERGE`:** Replaying the exact same delayed backfill batch (`25,811` rows) a second time inserts **`0` duplicate rows**.
  - **Change Data Feed (CDF):** Every `insert`, `update_preimage`, `update_postimage`, and `delete` is logged with commit version & timestamp—giving downstream pipelines an exact audit trail.
  - **Time-Travel (`version=v`):** Querying the preliminary commit version still shows the pre-restatement rows while the latest version holds 100% restated ground truth.
  - **Deletion Vectors protocol & Chaos Crash-Recovery:** Uncommitted orphan `.parquet` files or half-written `.json.tmp` crash artifacts are completely invisible to readers because they are absent from the committed transaction log.
- **20-Row Toy Proof (`tests/test_mod01_bronze.py::test_delta_3x_replay_cdf_time_travel_and_chaos_recovery`):** Replays 20 rows (16 valid + 4 anomalies) across 4 days, injects 2 preliminary restatements, holds back and double-replays 2 backfill rows, purges 3 synthetic rows, drops an uncommitted orphan Parquet file inside the table folder, and proves exact conservation (`16 valid + 4 quarantined == 20 raw`, exact micro-units `38.400000`) and zero orphan leakage.

### Concept 1.2 — Streaming 200k-Row Micro-Batch Pandera Contracts (Validating 115.98M Hourly Rows on 16 GB RAM)
- **Naive approach:** Explode all `4.85M × 24 = 116.4M` hourly rows into one giant pandas DataFrame and run validation. Result: instant **Out-Of-Memory (OOM)** crash on a 16 GB laptop.
- **Engineering upgrade:** Stream slices of `8,333` daily rows (`~200,000` exploded hourly rows per micro-batch) through Polars' streaming engine, validate every single batch against `BRONZE_HOURLY_SCHEMA`, and accumulate exact integer-scaled micro-unit totals (`1e-6` precision—never `FLOAT`).
- **Full-scale proof:** Validated all **`115,983,048` clean hourly rows** across **`581` micro-batches** in `90.02s` with **`0.000000` unit drift** (`4,648,888.590000` daily units == `4,648,888.590000` hourly units).

### Concept 1.3 — ADBC Zero-Copy Arrow Streaming vs. Naive Python Row Loops
- **Naive approach:** Loop over Python tuples with `cursor.executemany("INSERT INTO ... VALUES (?, ?, ?, ?)", rows)`. Every cell crosses the Python/C boundary individually, paying massive CPU serialization overhead (`13.25s` for just `25,000` rows!).
- **Engineering upgrade:** **Arrow Database Connectivity (ADBC)** passes raw C memory pointers (Arrow `RecordBatchReader`) directly from Polars to DuckDB's C engine (`duckdb_adbc_init`) with zero row serialization.
- **Measured speedup:** On the exact same `25,000`-row slice, naive `executemany` took **`13.2546s`** vs. ADBC's **`0.0315s`** — a **`420.77x` speedup**! Loading all `4,832,627` rows into DuckDB under a strict `4GB` RAM cap took just **`5.48s`** with an exact `DECIMAL(18, 6)` control-total match (`4,648,888.590000`).

### Concept 1.4 — SHA-256 Merkle Tree Manifests
- **Naive approach:** Store a flat list of per-file hashes. Verifying the whole lakehouse requires checking every entry, and you lack a single tamper-evident root fingerprint for the entire table.
- **Engineering upgrade:** Pair-hash sorted partition leaves (`(partition_key, row_count, exact_units_micro, delta_version)`) upward into a single **64-character Merkle Root** (`aabdc983dce7d8e7...`) with domain separation (`0x00` for leaves, `0x01` for internal nodes). Any single partition can be verified in `O(log N)` steps, and changing even **1 micro-unit (`0.000001`)** immediately invalidates the proof.
- **4-Leaf Toy Proof (`tests/test_mod01_bronze.py::test_merkle_manifest_4_leaf_proof_and_tamper_rejection`):** Proves order-independent determinism, 2-step `O(log2 4)` proofs for all 4 partitions, and instant rejection when a single micro-unit is altered.

### Concept 1.5 — ZSTD + 2D Hilbert Space-Filling Curves + Parquet Bloom Filters
- **Why naive compression alone disappoints:** Applying `ZSTD` on unsorted rows only shrank `4.48M` rows from `52.69 MB` → `41.90 MB` (`1.26x`) and pruned **`0.00%`** of Parquet row groups—because every row group still contained `store_id` from `0..897` and `product_id` from `0..864`!
- **Why 2D Hilbert curves beat both unsorted and single-column sorts:** A 2D Hilbert curve maps `(store_id, product_id)` onto a 1D sort key while keeping nearby 2D points contiguous (every step moves Manhattan distance `1` — verified on a 4×4 grid in `test_hilbert_4x4_bijection_and_locality`). That makes both `store_id` AND `product_id` cluster tightly inside each row group:
  - **File size collapses `3.76x`:** `52.69 MB` → **`14.01 MB`** (repeating adjacent values compress dramatically better under ZSTD + dictionary/RLE encoding!).
  - **Row-group pruning leaps `0.00%` → `95.78%`:** DuckDB skips `43` of `45` row groups before decompressing a single byte, cutting point-lookup latency `3.1x` (`10.44 ms` → **`3.37 ms`**).
  - **Parquet Bloom filters (`fpp=0.01`):** Add only **`0.02 MB`** (`14.01` → `14.03 MB`) while providing fast probabilistic key rejection inside surviving row groups (`2.10 ms` miss latency).

### Module 1 — Skeptic Audit (Self-Critique)
1. *"Does `delta-rs 1.7.0` actually write Deletion Vector roaring bitmap files on `dt.delete()` when CDF is enabled?"*
   - **Honest engineering answer:** `delta-rs 1.7.0` upgrades the table to full **Delta 3.x Protocol (`min_reader_version=3`, `min_writer_version=7`)** with the `deletionVectors` reader/writer feature active (requiring DataFusion/Delta 3.x readers, rejecting legacy PyArrow readers), while `dt.delete()` executes copy-on-write when `delta.enableChangeDataFeed=true` so it can materialize exact `_change_data` delete files for CDF. We document this engine behavior transparently rather than claiming DV bitmaps were emitted where CoW ran.
2. *"Why did your replay harness use synthetic `store_id = -999` for the purge test and restore exact true `sale_amount` on restatements?"*
   - **Defense:** Mutating or deleting *real* `FreshRetailNet-50K` rows inside our production Bronze table would corrupt downstream forecasting (Module 3) and causal elasticity (Module 4). Holding back real rows for backfill, temporarily perturbing and restating back to exact ground truth, and purging synthetic `-999` rows proves every Delta ACID/CDF/MERGE/DELETE mechanism on the live 4.85M-row table while guaranteeing **100% bit-exact real data** in the final Bronze state (`conservation_exact_units_micro_match = True`).
3. *"Why did `missing_key_lookup_ms` look fast (`2.25 ms`) even on the unsorted baseline?"*
   - **Defense:** Because our missing probe keys (`store_id > max_store`) lay outside the global `[min, max]` range of EVERY row group, so Parquet min/max zone maps alone already skipped 100% of row groups for out-of-range keys! Bloom filters shine specifically on *in-range non-existent* `(store_id, product_id)` combinations where min/max ranges overlap.

---

## Upcoming Modules (To Be Populated as Built)
- **Module 2:** SQLMesh Virtual Data Environments, Gap-and-Island Stockout Spells, Temporal Spines, 4-4-5 Calendars, Kimball Multi-Grain Facts, SQLGlot AST Lineage.
- **Module 3:** MNAR Censored Demand Recovery, Conformal Prediction (MAPIE), Two-Tier Hierarchical Reconciliation (MinT Shrinkage + WLS).
- **Module 4:** R-Vine Copula + SCM Causal Simulator, DoubleML + Neyman Orthogonality, Stratified Elasticity, ASCM & CUPAC Weather Shock.
- **Module 5:** HiGHS MILP Allocation, Empirical Bayes Beta-Binomial Shrinkage, Sobol Quasi-Monte Carlo Risk.
- **Module 6:** Native Power BI PBIP/TMDL, VertiPaq Optimization, Tabular Editor BPA, Hypothesis Metamorphic Testing.
