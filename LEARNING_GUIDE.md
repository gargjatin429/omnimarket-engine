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
- **Measured speedup:** On the exact same `25,000`-row slice, naive Python `executemany` row loops took **`13.2546s`** vs. ADBC's **`0.0315s`** — a **`420.77×` speedup over `executemany`** (note: benchmarked against Python row loops rather than DuckDB's in-process Arrow `register()`). Loading all `4,832,627` rows into DuckDB under a strict `4GB` RAM cap took just **`5.48s`** with an exact `DECIMAL(18, 6)` control-total match (`4,648,888.590000`).

### Concept 1.4 — SHA-256 Merkle Tree Manifests
- **Naive approach:** Store a flat list of per-file hashes. Verifying the whole lakehouse requires checking every entry, and you lack a single tamper-evident root fingerprint for the entire table.
- **Engineering upgrade:** Pair-hash sorted aggregate partition checksums (`(partition_key, row_count, exact_units_micro, delta_version)`) upward into a single **64-character Merkle Root** (`aabdc983dce7d8e7...`) with domain separation (`0x00` for leaves, `0x01` for internal nodes). Any single partition can be verified in `O(log N)` steps, and changing even **1 micro-unit (`0.000001`)** in a synthetic in-memory leaf perturbation immediately invalidates the proof.
- **4-Leaf Toy Proof (`tests/test_mod01_bronze.py::test_merkle_manifest_4_leaf_proof_and_tamper_rejection`):** Proves order-independent determinism, 2-step `O(log2 4)` proofs for all 4 partitions, and instant rejection when a single micro-unit is altered.

### Concept 1.5 — ZSTD + 2D Hilbert Space-Filling Curves + Parquet Bloom Filters
- **Why naive compression alone disappoints:** Applying `ZSTD` on unsorted random-append rows only shrank `4.48M` rows from `52.69 MB` → `41.90 MB` (`1.26x`) and pruned **`0.00%`** of Parquet row groups—because every row group still contained `store_id` from `0..897` and `product_id` from `0..864`!
- **Why 2D Hilbert curves beat unsorted random appends (and balance 2D queries):** A 2D Hilbert curve maps `(store_id, product_id)` onto a 1D sort key while keeping nearby 2D points contiguous (every step moves Manhattan distance `1` — verified on a 4×4 grid in `test_hilbert_4x4_bijection_and_locality`). Compared against the unsorted baseline, clustering both `store_id` AND `product_id` tightly inside each row group yields:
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

## Module 2: SQLMesh Virtual Data Environments, Gap-and-Island Spells, Temporal Spines, 4-4-5 Calendar & Leakage Guards

### Concept 2.1 — SQLMesh Virtual Data Environments (VDEs) & Blocking Write-Audit-Publish (WAP)
- **Naive approach:** Run `CREATE OR REPLACE TABLE gold.fct_sales AS ...` directly in production, then run tests *afterward*. If a join fans out or a formula drops 10% of revenue, dashboards and ML models are already serving corrupted numbers!
- **Engineering upgrade:** SQLMesh builds every model into a **content-hashed physical snapshot** inside an isolated `dev` environment, executes **blocking WAP audits** (`not_null`, `unique_combination_of_columns`, `assert_spell_hour_conservation`, `assert_unit_conservation_vs_silver`), and *refuses to promote* if even 1 row fails. Once `dev` passes, promoting `dev` → `prod` is a **zero-copy virtual view pointer swap** (`0.63s` vs. `10.17s` full build—over 16× faster!).
- **Real Bug Caught Live During Module 2 Build:** While developing `silver.int_stockout_spells`, bracket indexing `hours_stock_status[oh.hour_idx + 1]` was rewritten by SQL transpilation into `[oh.hour_idx + 2]` (an off-by-one shift!). Our blocking audit **`assert_spell_hour_conservation`** immediately blocked the `dev` plan before a single Gold table could build. Switching to explicit DuckDB `LIST_EXTRACT(hours_stock_status, oh.hour_idx + 1)` eliminated the bug permanently.

### Concept 2.2 — SQL Gap-and-Island Detection (`silver.int_stockout_spells`)
- **Why naive hourly averages miss operational reality:** Knowing a SKU was out of stock for `5 hours` doesn't tell you whether it ran out briefly at 07:00–09:59 (`3h`), was restocked, and ran out again at 14:00–15:59 (`2h`), OR sold out once at 17:00 and stayed empty until close (`22:00`).
- **How Gap-and-Island SQL works:** Filter to stockout hours (`hour_idx` in `6..21` where status = `1`) and compute `island_key = hour_idx - ROW_NUMBER() OVER (PARTITION BY store_id, product_id, dt ORDER BY hour_idx)`.
  - For hours `[7, 8, 9, 14, 15]`, `ROW_NUMBER()` is `[1, 2, 3, 4, 5]`.
  - Subtracting gives `island_key = [6, 6, 6, 10, 10]`! Every contiguous run shares the *exact same* `island_key`!
- **20-Row Toy Proof (`tests/test_mod02_warehouse.py`):** Verifies `[7, 8, 9, 14, 15]` produces exactly 2 spells (`7..9`, duration `3h`, morning=`1`; `14..15`, duration `2h`, morning=`0`) and `[19, 20, 21]` produces 1 evening carryover spell (`19..21`, duration `3h`, carryover=`1`).
- **Full-Scale Empirical Discovery (`[Empirical Fact]`):** Across all `4,832,627` store-SKU-days (`15,240,160` exact open stockout hours), Gap-and-Island detects **`2,260,130` contiguous spells** averaging **`6.743 hours`**—and **`86.83%`** stay empty all the way through closing hour `21:00–22:00`! Once a fresh SKU runs out mid-day, it is almost never restocked intraday.

### Concept 2.3 — Temporal Spines vs. Silent Lag Corruption
- **Naive approach:** Run `LAG(sale_amount, 1) OVER (PARTITION BY store_id, product_id ORDER BY dt)` directly on the cleaned table. Whenever a day was quarantined (`discount == 0.0`, `6,315` gaps inside active series), `LAG(..., 1)` silently jumps backward across the gap and pulls `dt - 2`'s sales as if they happened yesterday!
- **Engineering upgrade:** Cross-join every active `(store_id, product_id)` pair with a contiguous calendar spine (`silver.int_temporal_spine`: `4,838,942` slots = `4,832,627` observed + `6,315` explicit missing/quarantined slots) BEFORE computing `LAG(sale_amount, 1)`, `LAG(sale_amount, 7)`, and `ROWS BETWEEN 7 PRECEDING AND 1 PRECEDING`.
- **Toy Proof (`tests/test_mod02_warehouse.py`):** Day `2024-03-30` is omitted for `(10, 100)`. On `2024-03-31`, `lag_1d_sale_amount` is strictly `NULL` (NOT `2024-03-29`'s `11.0`!), while `rolling_7d_mean_sale` cleanly averages the available prior days (`(10.0 + 11.0)/2 = 10.5`).

### Concept 2.4 — Custom 4-4-5 Retail Fiscal Calendar (`gold.dim_fiscal_calendar`)
- **Naive approach:** Compare calendar March (31 days, 5 weekends) against February (28–29 days, 4 weekends) — every monthly growth chart is distorted by varying weekend counts!
- **Engineering upgrade:** **Custom 4-4-5 fiscal calendar** (anchored to FY2024 start `2024-02-04`; note that the classic NRF Retail Calendar uses 4-5-4): every fiscal quarter has `4 + 4 + 5 = 13` whole Sunday–Saturday weeks (`52` weeks/year), so every fiscal period has the exact same number of weekends year-over-year.

### Concept 2.5 — Temporal Leakage Guard (Full-Scale Static SQLGlot AST + Toy 1,000× Counterfactual Proof)
- **Why static review alone isn't enough:** Subtle window clauses like `ROWS BETWEEN 7 PRECEDING AND CURRENT ROW` or accidental `LEAD()` sneak future information into ML features.
- **Two-layer defense (`src/omnichannel/warehouse/leakage.py`):**
  1. **Full-Scale Static AST Check:** Parses all 11 production SQLMesh models via `sqlglot` and forbids any `LEAD()` or future `FOLLOWING` window frame (`0` violations).
  2. **Toy Empirical Counterfactual Perturbation (`tests/test_mod02_warehouse.py`):** Multiplies all future (`dt > cutoff_dt`) sales by **`1,000×`** on the 20-row toy warehouse, rebuilds all SQLMesh models, and proves every feature at `dt <= cutoff_dt` changes by **exact `0.0`**.

### Module 2 — Skeptic Audit (Self-Critique)
1. *"Why did `silver.int_temporal_spine` have `4,838,942` rows instead of `4,850,000` (`50,000 × 97`)?"*
   - **Verified explanation:** `4,838,942 / 97 = 49,886` active clean store-SKU pairs. Exactly `114` of the `50,000` raw pairs (`114 × 97 = 11,058` rows) had `discount == 0.0` across all 97 days and were routed to `bronze_quarantine` in Module 1, while the remaining `6,315` quarantined rows (`11,058 + 6,315 = 17,373` exact quarantine total!) were mid-series gaps explicitly caught by `silver.int_temporal_spine`!
2. *"Why did we pin `duckdb>=1.2.0,<2.0.0` (`1.5.6`) instead of bleeding-edge `duckdb 2.0.1`?"*
   - **Verified explanation:** DuckDB 2.0.0 changed cursor exhaustion rules (`ResourceInUseException` on shared connections), which breaks `sqlmesh 0.236.3`'s `DuckDBEngineAdapter`. Pinning `<2.0.0` + `concurrent_tasks=1` (while keeping 8 native C++ threads inside DuckDB) makes SQLMesh 100% deterministic locally and on Linux CI.
3. *"Does `gold.fct_store_sku_daily` fit comfortably inside Module 6's `< 350 MB` Power BI VertiPaq budget?"*
   - **Defense:** Yes—`fct_store_sku_daily` is strictly lean scalar daily data (`4.83M` rows, zero 24-element hourly lists, integer surrogate keys), and we will verify its exact VertiPaq RAM footprint in DAX Studio in Module 6.

---

## Module 3: MNAR Censored Demand Recovery, Mondrian MAPIE Conformal Prediction & Two-Tier Reconciliation

### Concept 3.1 — Why Naive Time Pro-Rating Fails on Stockouts (MNAR Intraday Gamma-Poisson Recovery)
- **Why raw sales fail:** In `FreshRetailNet-50K`, `76.6%` of all observed zero-sale days (`4.48%` total vs. `1.05%` uncensored zero-sale days) were actually **stocked-out days**!
- **Why naive pro-rata scaling (`sale_open * 16 / (16 - stockout_hours)`) ALSO fails:**
  1. Shoppers do not shop uniformly across `06:00–21:59` (`peak_to_trough_intraday_ratio = 3.913×`, peaking at `09:00` morning grocery rush!).
  2. When a SKU is out of stock all 16 open hours (`194,327` store-SKU-days!), `16 / (16 - 16)` divides by zero (`0/0`) and predicts `0` demand even during a deep promotion!
  3. When only 1–2 early hours are in stock, multiplying a noisy 1-hour draw by `16×` creates massive variance (`6.16M` over-inflated units).
- **SOTA Gamma-Poisson MNAR Upgrade (`src/omnichannel/forecasting/censored_demand.py`):**
  - Fits 16-hour open velocity weights $w_{g,h}$ strictly on **uncensored training days** (`stock_hour6_22_cnt == 0`) so afternoon/evening stockout selection never biases the intraday curve.
  - Fits exposure-weighted within-`(store, SKU)` log-rate lifts ($\hat{\beta}_{\text{disc}} = +1.3569$, $\hat{\beta}_{\text{wknd}} = +0.1523$) strictly on `train` to build each day's covariate-adjusted latent prior $\hat{\lambda}_{i,t}$.
  - Imputes stocked-out hours ($W^{\text{out}} = 1 - W^{\text{in}}$) via exact conjugate Gamma-Poisson posterior mean:
    $$\widehat{D}_{i,t}^{\text{mnar}} = Y_{i,t} + W_{i,t}^{\text{out}} \cdot \frac{\kappa_0 \hat{\lambda}_{i,t} + Y_{i,t}^{\text{open}}}{\kappa_0 + W_{i,t}^{\text{in}}}$$
    guaranteeing exact identity ($\widehat{D} \equiv Y$) when $S_{i,t} = 0$, strict monotonicity ($\widehat{D} \ge Y$), and finite promo-sensitive recovery on all `194,327` all-day stockout rows.
- **20-Row Ground-Truth Toy Proof (`tests/test_mod03_forecasting.py::test_toy_20_row_mnar_censored_demand_recovery`):** Simulates 20 days with an 80% evening dinner-rush curve and finite shelf caps (including a 16-hour all-day promo stockout). Proves Naive Pro-Rata misses 60% of evening demand and collapses to `0.0` on the 16h stockout, while SOTA MNAR achieves strictly lower MAE (`mae_mnar < mae_prorata < mae_raw`) against known true latent demand $D^*$.

### Concept 3.2 — Two-Tier Hierarchical Reconciliation (`< 1e-6` Coherence Without a 23.5 GB OOM)
- **Why naive base forecasts fail:** Independent forecasts at Total, City, Category, Product, and Store-SKU disagree by **`4,914.50` units/day**—finance, city ops, and store replenishment literally work off contradicting numbers.
- **Why single-tier dense MinT crashes:** All `49,886` clean store-SKUs + `4,352` upper nodes = `54,238` series → dense `float64` covariance matrix = **`23,534.09 MB` (`23.5 GB`)**, crashing a 15.37 GB laptop.
- **Two-Tier SOTA Solution (`src/omnichannel/forecasting/reconciliation.py`):**
  - **Tier 1 (`4,352` upper/mid series up through `3,039` active clean `(city_id, product_id)` pairs — `151.52 MB` cov):** Forecasted with `StatsForecast` (`AutoETS` + `DynamicOptimizedTheta` + `SeasonalESOpt`) and reconciled via closed-form `MinTrace(method="mint_shrink")` in `2.4s`.
  - **Tier 2 (`49,886` bottom store-SKUs — `< 20 MB` RAM):** Forecasted with `StatsForecast` C++ exponential smoothing and projected onto each Tier 1 `(city_id, product_id)` total via exact KKT water-filling **non-negative `wls_var`**.
  - **Measured Outcome:** Global max coherence error across all **7 hierarchy levels** collapsed from `4,914.50` units → **`3.64e-11` units**, while 7-day holdout WAPE improved from `20.46%` → **`18.41%`** at City-SKU and `39.57%` → **`32.99%`** (`-16.6%` relative error cut!) across `348,700` Store-SKU holdout rows.

### Concept 3.3 — Leak-Free Rolling Mondrian Conformal Prediction (`MAPIE`, 90% PI Gate)
- **Why Fair Unscaled Naive Parametric Gaussian 90% PIs (`y_hat ± 1.645 * sigma`) fail:** Retail demand is skewed, heteroskedastic, and multi-step ($h=1..7$) out-of-sample errors differ from 1-step in-sample diffs—causing unscaled Naive Gaussian 90% intervals to miss the `88–92%` gate at **`86.62%`** coverage while simultaneously being **wider (`1.934` mean width)** than conformal intervals!
- **SOTA Mondrian MAPIE Upgrade (`src/omnichannel/forecasting/conformal_forecast.py`):**
  - Generates **`1,047,606` genuine out-of-sample calibration residuals** across 3 rolling 7-day pre-eval cutoffs strictly inside `train` (`dt <= 2024-06-25`, zero peek at `eval`!).
  - Studentizes residuals by each series' causal pre-cutoff scale and fits `mapie.regression.SplitConformalRegressor(confidence_level=0.90, prefit=True)` within each Mondrian `(velocity_bin, horizon_step)` cell.
  - **Measured Out-of-Sample Holdout Result (`348,700` `eval` rows):** **`89.33%` coverage** vs. MNAR with tighter **`1.748` mean width** (`88.65%` vs. Raw POS; **`91.71%`** on strictly uncensored 0h-stockout eval rows; horizon coverage `86.5%–93.5%` across `h1..h7`)—strictly dominating Naive Gaussian on BOTH calibration and sharpness!

### Module 3 — Skeptic Audit (Self-Critique)
1. *"Isn't evaluating forecast accuracy against `mnar_recovered_demand` on `eval` testing a model against an imputed target?"*
   - **Transparent defense:** Yes—on stocked-out `eval` hours, true latent demand is unobserved by definition in any real-world dataset. That is why we (a) validated MNAR recovery directly on **`394,235` real uncensored `train` rows artificially masked from `14:00–22:00`** (`0.2376` MNAR MAE vs. `0.3277` Naive Pro-Rata vs. `0.4591` Raw Censored!), (b) report dual holdout accuracy against **untouched Raw POS sales** (`41.27%` vs. `48.60%` Naive WAPE; `88.65%` MAPIE coverage) AND on **strictly uncensored `eval` rows** (`35.84%` WAPE; `91.71%` MAPIE coverage), and (c) separate base-model lift (`39.57% → 33.32%`) from reconciliation lift (`33.32% → 32.99%`).
2. *"Why did Tier 1 have `3,039` `(city, product)` series instead of Module 0's raw `3,041`?"*
   - **Exact reconciliation:** Just like `114` of `50,000` store-SKUs (`50,000 -> 49,886`) had `discount == 0.0` on all days and were quarantined in Module 1, `2` `(city, product)` pairs consisted solely of those all-quarantined sentinel rows (`3,041 - 2 = 3,039` clean active pairs).
3. *"During development, why did you re-run the 2-minute pipeline after noticing `SeasonalNaive` City-SKU WAPE?"*
   - **Anti-Shortcut integrity:** `HierarchicalReconciliation.reconcile` reorders rows to match `S_df` whereas `StatsForecast` sorts `unique_id` lexicographically; positional array assignment initially misaligned `SeasonalNaive` on Tier 1. Catching that suspicious baseline figure ourselves and joining strictly on `(unique_id, ds)` gave `SeasonalNaive` its true, fair `20.46%` WAPE—which our Two-Tier SOTA still beat cleanly at **`18.41%`**.

---

## Module 4: Calibrated Causal Simulator (R-Vine + IPF + SCM), DoubleML Stratified Elasticity & ASCM + CUPAC

### Concept 4.1 — Why We Build a Calibrated Simulator First (4D R-Vine Copula + IPF + SCM)
- **Why observational ML alone isn't self-verifying:** On real retail data, you never see the true causal discount elasticity $\theta^*$. If a model outputs `0.54`, how do you know your estimator isn't biased by `50%`?
- **Engineering upgrade (`src/omnichannel/causal/simulator.py`):**
  1. **Iterative Proportional Fitting (IPF / raking):** Calibrates discrete joint tables `(city_tier × activity_flag)` to exact empirical marginals (`max_error = 1.46e-11` in 6 iterations) while preserving exact cross-product odds ratios (proven on a 2×2 hand-verifiable table in `tests/test_mod04_causal.py`).
  2. **4D Regular Vine (C-Vine) Pair-Copula Construction:** Unlike naive Gaussian copulas (which assume zero extreme tail co-movement), our 3-tree, 6-pair-copula R-Vine pairs `Student-t` (upper/lower tail dependence: `35.6%` 90th-percentile co-exceedance vs. `10%` under independence!), `Clayton` (lower-tail slow-SKU co-movement), and `Gaussian` via exact Rosenblatt conditional $h$-functions.
  3. **Structural Causal Model (SCM) with Endogenous Shelf Caps:** Generates non-linear confounding + known ground-truth $\text{ATE}^* = 1.4329$ + stockout censoring (`43.49%` stockout rate matching `FreshRetailNet-50K`!).
  - **Measured Verification (`n = 40,000`):**
    - Naive OLS = `2.4318` (**+69.7% confounding bias!**)
    - DoubleML on Censored Sales = `0.7236` (**-49.5% stockout attenuation bias!**)
    - **DoubleML on Latent Demand = `1.4188`, 95% CI `[1.3643, 1.4733]` → recovers exact `1.4329` inside its 95% CI!**

### Concept 4.2 — Double Machine Learning (Neyman Orthogonality & Cross-Fitting) + Raw-vs-Recovered Delta
- **Why naive OLS and naive plug-in ML fail:** OLS assumes linear confounding; naive ML (`y ~ f(X, D)`) regularizes treatment $D$ toward zero, creating regularization bias.
- **How `DoubleMLPLR` (`LightGBM`, 5-fold cross-fitting, native `NaN` missing lags) fixes both:** Fits two out-of-fold ML models—$\hat{\ell}(X) \approx E[Y \mid X]$ and $\hat{m}(X) \approx E[D \mid X]$—then regresses the **outcome residual** $(Y - \hat{\ell}(X))$ on the **treatment residual** $(D - \hat{m}(X))$. By **Neyman Orthogonality**, first-order errors in $\hat{\ell}$ and $\hat{m}$ cancel out, yielding $\sqrt{N}$-consistent causal estimates!
- **Full-Scale Real-Data Discovery (`4,483,927` clean train rows, ZERO subsampling):**
  - **Pooled Raw vs. Recovered Delta:** Raw observed POS sales give $\hat{\theta}_{\text{raw}} = 0.4446$ vs. MNAR-recovered latent demand $\hat{\theta}_{\text{rec}} = \mathbf{0.5494}$ (**`+0.1049` / `+23.59%` delta**).
  - **Planned Campaigns (`activity_flag = 1`, `n = 1.70M`):** Raw `0.3844` → **MNAR-Recovered `0.5619` (`+46.18%` upward shift!)**, because planned promos trigger tight shelf caps.
  - **Unplanned Clearance (`activity_flag = 0`, `n = 2.78M`):** Raw `0.7129` → **MNAR-Recovered `0.6114` (`-14.25%` opposite shift)**—revealing that unplanned markdowns target overstocked/expiring items with lower stockout censoring, and underscoring why unobserved perishable freshness must be documented as an identification boundary!
  - **Placebo Refutation:** Permuting `discount_depth` yields $\hat{\theta} = -0.0016$ (`95% CI [-0.0100, +0.0067]`, $p = 0.703$)—proving zero spurious signal.

### Concept 4.3 — Ridge ASCM + CUPAC & The `city_id = 2` Rain-Contamination Smoking Gun
- **Why naive donor selection fails on quasi-experiments:** In our April 18–23, 2024 Southern China heavy rainstorm shock (`21` clean pre-treatment days), leaving rain-soaked **`city_id = 2`** (`21.36` precip, `25.4°C`) inside the "dry" 14-city donor pool caused ASCM to assign **`61.75%` of synthetic control weight to `city_id = 2`**—erasing the storm impact from **`+14.45%` down to `+3.01%`**!
- **Why Ridge ASCM + CUPAC works:**
  - **Ridge ASCM (Ben-Michael et al. 2021):** De-biases Classic SCM's residual pre-treatment imbalance via cross-validated ridge augmentation (`pre-RMSPE` drops from `0.1104` DiD → `0.0787` SCM → `0.0762` Ridge ASCM on MNAR demand, and `0.0809` → `0.0523` on raw demand).
  - **CUPAC (Control Using Predictions As Covariates) + Calendar-Only Sensitivity:** Fits a strictly weather-free pre-storm ML predictor to partial out predictable daily variance—slashing pre-treatment variance by **`59.65%`** on MNAR (`70.40%` raw), and **`54.88%`** (`66.94%` raw) even when restricted strictly to exogenous calendar features (`city_id` + `dow` + `holiday_flag`, excluding storm-window promos)!
  - **Real-World Behavioral Discovery:** Instant grocery delivery demand **surged `+14.45%`** (`+13.71%` calendar-only CUPAC; `+14.62%` across all 5 Southern storm cities `{1,2,7,9,13}`) during torrential rain—yet roughly **half of that surge was lost to intraday dark-store stockouts** (`+7.07%` / `+6.77%` observed raw POS vs. `+14.45%` / `+13.71%` MNAR latent demand)!

### Module 4 — Skeptic Audit (Self-Critique)
1. *"Why is the ASCM in-space permutation p-value `0.1429`, and what about the `-6.28%` MNAR in-time placebo?"*
   - **Transparent finite-sample math:** With `13` clean dry donor cities (`14` total cities in the permutation test), the *smallest mathematically possible* one-sided permutation p-value is `1 / 14 = 0.0714`. Our treated Southern storm cities ranked **2nd highest out of 14** (`post/pre RMSPE ratio = 2.254` vs. donor median `1.510` → `2 / 14 = 0.1429`). On the 5-day pre-storm in-time placebo, the RMSPE ratio is `0.884` (`< 1.0`), **while the signed MNAR in-time ATT is `-6.28%`**—highlighting genuine 21-day city-panel pre-period noise rather than hiding it behind a single summary ratio.
2. *"Could unobserved perishable freshness & unclustered panel SEs affect DoubleML?"*
   - **Yes—two explicit limitations:** (a) `FreshRetailNet-50K` omits batch expiry dates, so `activity_flag = 0` clearance markdowns remain confounded by quality decay; (b) reported DoubleML 95% CIs use cross-fitted i.i.d. orthogonal-score SEs rather than two-way `(store_id, dt)` clustered SEs, so true panel uncertainty bands are wider than `±0.005`.
3. *"Does DoubleML on `mnar_recovered_demand` suffer from two-stage circularity with Module 3's `b_disc = 1.3569`?"*
   - **Yes—documented transparently:** Because Module 3's MNAR prior uses `b_disc = 1.3569` on censored hours, the `+23.59%` pooled / `+46.18%` planned deltas reflect **both genuine censoring removal and two-stage imputation sensitivity**. The fact that `activity_flag = 0` moves *downward* (`0.7129 → 0.6114`) proves MNAR does not mechanically inflate every stratum, and our Layer 1 SCM simulator independently verifies the censoring attenuation mechanism (`0.7236` vs. `1.4188`) without any MNAR imputation model!

---

## Module 5 — Layer 5C: HiGHS MILP Perishable Allocation, Empirical Bayes & 16,384-Trial (`2^14`) Sobol QMC

### Concept 5.1 — Stochastic Newsvendor HiGHS MILP vs. Naive Proportional Allocation
- **Why the naive textbook approach fails:** When a city distribution center (DC) has scarce perishable inventory (say, `85%` of forecasted total demand), the textbook rule splits supply *proportionally* to each store's point forecast (`q_s = 0.85 * y_hat_s`) rounded to whole cases. That naive rule ignores **three real cold-chain realities**:
  1. **Asymmetric Newsvendor economics:** Unsold fresh produce spoils at day-end (`overage_cost = $9.78` after 15% clearance salvage + `$0.60` disposal), while a stockout loses `$7.20` margin + `$1.80` goodwill (`underage_cost = $9.00`), yielding a spoilage-averse critical fractile of `0.4792`.
  2. **Fixed cold-chain tote drop costs (`F_drop = $3.20`) & discrete whole-case packs (`pack = 1.0`):** Naive proportional blindly ships `1` full case to tens of thousands of slow store-SKUs (`y_hat = 0.4–0.6`), losing money on drop costs and end-of-day spoilage!
  3. **Heterogeneous store-level forecast uncertainty:** Module 3's MAPIE 90% conformal intervals tell us which stores have tight, predictable demand vs. wide, risky tails.
- **How our SOTA HiGHS MILP solves it (`src/omnichannel/optimization/milp_allocation.py`):**
  - Builds **`K = 10` strictly positive, exact-mean-preserving LogNormal conformal decile scenarios** (`p05, p15, ..., p95`, 10% weight each) per store-SKU-day from Module 3's `(y_reconciled, mapie_pi90_hi)`.
  - Solves an exact Mixed-Integer Linear Program via native `highspy.Highs()` with integer case packs (`n_s >= 0`), binary dispatch indicators (`z_s in {0, 1}`), continuous scenario sales (`u_{s,k}`), and a tight exact Newsvendor valid inequality (`q_max_packs = ceil(D_{s, k_crit} / pack) + 1`) that tightens big-M linking constraints ~2× without sacrificing global optimality.
  - **4-Store Hand-Verifiable Toy Proof (`tests/test_mod05_optimization.py`):** Store 10 (`y_hat = 0.65`) costs `$2.50` to dispatch for at most `$2.10` gross margin. Naive Proportional blindly dispatches 1 pack to Store 10; HiGHS MILP provably skips Store 10 (`z_10 = 0, q_10 = 0`) and shifts that scarce pack to high-demand Store 13, beating Naive strictly on realized profit.
  - **Full-Scale Audited Result (`348,700` eval store-SKU-days, `21,189` cohorts in `78.29s`, `99.63%` proven Optimal, `4` incumbent fallbacks, `0` budget violations, `[Calibrated Simulation]`):** Realized 7-day contribution margin jumps from **`$671,239.98` → `$703,694.01` (`+$32,454.03 / +4.83%`)** on MNAR demand and **`$180,458.34` → `$257,927.78` (`+$77,469.44 / +42.93%`)** on Raw POS sales, avoiding **`37,578` unprofitable cold-chain micro-drops (`-14.5%`)** and saving **`+9,915.8` spoiled units** (`15.33%` → `13.83%` spoilage rate)! A full 6-point `(fixed_drop_cost, pack_size)` sensitivity grid in `CASE_STUDY.md` maps exact break-even boundaries where drop friction is small vs. binding.

### Concept 5.2 — Empirical Bayes Beta-Binomial Shrinkage (Stein's Paradox in Store Triage)
- **Why naive stockout rankings fail:** If you sort `898` stores by raw stockout percentage `k / n` (Naive MLE), small-sample stores dominate the top of the panic list! In real `FreshRetailNet-50K`, **`store_id = 553`** had `80` stockout days out of just `90` observed store-SKU-days (`88.89%` raw rate!) — looking far worse than **`store_id = 36`** (`1,967 / 3,420 = 57.51%`). Sending an emergency ops audit to `store_id = 553` chases small-sample noise!
- **Why Empirical Bayes Beta-Binomial Shrinkage works (`src/omnichannel/optimization/empirical_bayes.py`):**
  - Fits the exact Beta-Binomial Marginal Maximum Likelihood prior across all stores (`Beta(108.16, 136.39)`, unrounded during posterior math; prior mean `44.23%`, effective sample size `244.55`) and across all `49,886` store-SKUs (`Beta(5.20, 6.48)`, prior mean `44.51%`).
  - Posterior mean smoothly blends observed data with the fleet prior: $\hat{p}_i^{\text{EB}} = \frac{\alpha_0 + k_i}{\alpha_0 + \beta_0 + n_i}$, pulling noisy `store_id = 553` down **`-32.65 pp`** (`88.89%` → `56.24%`, only `67.8%` probability of exceeding `55%`), while confirming high-volume **`store_id = 36`** (`1,967 / 3,420`) as the **sole confirmed chronic store** (`> 55%` at `97.64%` posterior probability)! *(Note: Beta-Binomial CIs assume i.i.d. Bernoulli trials; serial and store-level correlation makes CIs anti-conservative, though point-shrinkage rankings are validated out-of-sample.)*
  - **20-Store Toy Proof + Full Out-of-Sample `eval` Proof (`0.35s`):** Strictly beats Naive MLE on untouched future `eval` weighted MSE across all `49,819` store-SKUs (**`+3.21%` MSE lift**) and all `898` stores (`+1.30%` overall, **`+3.64%`** on sparse Q25 stores).

### Concept 5.3 — 16,384-Trial (`2^14`) Scrambled Sobol Quasi-Monte Carlo (QMC) Risk Bands
- **Why naive Pseudo-Random Monte Carlo (`rng.normal`) is noisy and slow:** Standard random draws clump unevenly in 18-dimensional space (18 correlated cities), so estimator error shrinks slowly at $O(N^{-0.5})$. To cut standard error by `10×`, you need `100×` more trials.
- **Why Exact Power-of-2 Scrambled Sobol QMC + Zero-Jensen-Bias Stratification works (`src/omnichannel/optimization/sobol_qmc.py`):**
  - Scrambled Sobol low-discrepancy sequences (`scipy.stats.qmc.Sobol(scramble=True)`) drawn at an **exact power of 2 (`2^14 = 16,384`, zero truncation)** preserve the exact Sobol digital-net balance property across all 18 dimensions, achieving near-$O(N^{-1+\epsilon})$ convergence on smooth payoffs.
  - Evaluating correlated 18-city Student-t (`df = 6`) demand shocks over `(city_id, fill_ratio_bin)` conformal strata preserves exact store-level spoilage & stockout physics (zero Jensen's Inequality city-pooling bias!) in `11.5s`.
  - **Audited 24-Replicate Convergence Proof (`N = 128 .. 8,192`):** At `N = 8,192`, Scrambled Sobol achieves **`315.98×` variance reduction** over Naive PRNG (`SE = $42.84` vs. `$761.42`; empirical log-log slope `0.669` vs. `0.488`, textbook `0.50` for PRNG). Across `16,384` correlated 18-city scenarios, HiGHS MILP lifts `VaR 95%` from `$834,642` → **`$906,864`** (`+$72,222` downside protection) and `CVaR 95%` from `$757,195` → **`$834,678`** (`P(MILP > Naive) = 99.99%`).

### Module 5 — Skeptic Audit (Self-Critique & Real Bugs Caught!)
1. *"What happened during our first MILP prototype before LogNormal quadrature & valid-inequality tightening?"*
   - **Honest engineering post-mortem:** Our first prototype used a coarse 5-point scenario grid (`[0.10, 0.20, 0.40, 0.20, 0.10]`), a loose `p95` big-M bound, and a `0.25s` timeout. Two real OR failures immediately surfaced: (a) the `40%` central atom at `p50` destroyed strict concavity, causing bang-bang LP corner solutions, and (b) `264` large `city_id = 0` cohorts (`288` stores) hit the `0.25s` timeout with poor incumbents (`-$12K` instant loss). Upgrading to smooth 10-decile mean-preserving LogNormal scenarios (symmetric log-variance anchored to `pi90_hi`, with `pi90_lo` intentionally unused) + exact `k_crit` valid inequalities + tracked incumbent dominance guard lifted proven optimality to **`99.63%`** with only **`4` fallback cohorts**!
2. *"What is the 'Optimizer's Curse' boundary condition for HiGHS MILP?"*
   - **Critical Senior OR Insight (Confirmed by our 6-Point Sensitivity Grid!):** Under low fixed drop costs (`F_drop = $1.50`) or fine fractional packs (`pack = 0.50` at `$1.50–$2.50`), **Naive Proportional is near-KKT-optimal** and `33%` store-SKU forecast noise causes aggressive drop pruning to trail Naive by `-0.36%` to `-1.34%` on MNAR demand. MILP delivers decisive, robust ROI specifically when realistic discrete case packs (`pack = 1.0`) and cold-chain tote drop costs (`F_drop = $2.50–$3.20`) create a true fixed-charge Newsvendor knapsack (`+$32,454 / +4.83%` MNAR and **`+$77,469 / +42.93%` Raw POS** at `$3.20`!).
3. *"Why is QMC Expected 7d Margin (`$1,025K`) higher than Realized `eval` Margin (`$704K`)?"*
   - **Transparent calibration nuance:** The `16,384`-trial Sobol QMC engine evaluates pre-eval MAPIE conformal deciles scaled by correlated 18-city macro shocks (zero peeking at realized `eval` targets), whereas realized `eval` includes an unforecasted `+11.8%` Sunday `2024-06-30` demand spike (`86,839` vs. `77,666` forecast) and individual store-SKU forecast residuals outside the pre-eval conformal spread. Both the realized `eval` benchmark (`+$32,454 / +4.83%` MNAR, `+$77,469 / +42.93%` Raw POS) and the Sobol risk distribution (`P(MILP > Naive) = 99.99%`) agree cleanly on MILP superiority at `$3.20` drop cost.

---

## Module 6 — Layers 6–7: Native Windows Power BI PBIP/TMDL, Tabular Editor BPA & Red-Team QA

### Concept 6.1 — Git-Native PBIP/TMDL & VertiPaq Memory Engineering (`< 350 MB` Gate)
- **Why naive `.pbix` dashboards fail in production teams:**
  1. Traditional `.pbix` files are opaque binary ZIP archives—impossible to code-review in Git PRs, impossible to diff measure edits, and impossible to lint in CI.
  2. Importing wide denormalized tables or raw `116.4M` exploded hourly rows into Power BI's in-memory **VertiPaq** engine explodes RAM past `2–4 GB`, triggering sluggish visuals and refresh crashes.
  3. Mixing observed unit sales with assumed dollar margin simulations in the same unlabelled KPI folder tricks executives into confusing simulated cash with audited ledger facts.
- **How our Pillar 1 Semantic Layer solves it (`src/omnichannel/bi/` + `bi/`):**
  - **Lean Kimball Star-Schema Export (`export_semantic_tables.py`):** Exports 12 lean ZSTD Parquet tables directly from DuckDB Gold (`5,825,707` total rows, `56.49 MB` on disk, **`170.27 MB` analytical estimated VertiPaq RAM** — less than half our `350 MB` budget!) using exact `INT64` micro-units (`0` drift against DuckDB!) and integer basis-point discounts (`INT16`), sorted by `(dt, city_id, product_id, store_id)` for maximum VertiPaq Run-Length Encoding (RLE).
  - **Git-Native PBIP / TMDL (`bi/omnimarket.pbip` + `25` `.tmdl` files + populated 4-page PBIR v2.0.0 dashboard, `39` visuals):** Compiled via real **Tabular Editor 2.29.0 CLI** (`-S scripts/*.csx -TMDL definition`) and audited via **real Best Practice Analyzer (`-AX bi/bpa/omnimarket_bpa_rules.json`)** → **`0` BPA violations** across all 8 rules (zero bi-directional star joins, zero `DOUBLE` control totals, zero Auto Date/Time tables, 100% hidden foreign keys, and **45/45 DAX measures carrying explicit `[Empirical Fact]`, `[Causal Estimate]`, or `[Calibrated Simulation]` tags**, including raw-POS & uncensored-eval forecast measures separated cleanly from MNAR-target measures!).
  - **Executive Features Built Right Into TMDL:**
    - **5 What-If Parameter Sliders** (`Unit Price`, `Gross Margin %`, `Spoilage Salvage %`, `Fixed Drop Cost` at `0.05` step so `$3.20` is selectable, `Stockout Goodwill` at `0.05` step so `$1.80` is selectable) wired via pure VertiPaq Storage Engine `SUM` arithmetic (zero slow `SUMX` row scans!) that **re-price the static pre-solved MILP allocation** live under executive margin assumptions (note: does not re-solve HiGHS MILP live).
    - **1 Calculation Group** (`CG_TimeIntelligence`: Current / Prior 7D / WoW Delta / WoW %) + **1 Field Parameter** (`FP_ExecutiveKPI`) — deliberately avoiding a second hard-override Calculation Group so `CG_TimeIntelligence` composes cleanly across every KPI!
    - **3 `ISBLANK()`-Guarded Inline DAX `<svg>` Micro-Visuals** (`dataCategory: ImageUrl`): Stockout Risk Bullet, Empirical Bayes 95% Credible Interval Whisker, and What-If Diverging MILP Uplift Bar (returning `BLANK()` cleanly on empty filter contexts).
    - **Dynamic Row-Level Security (`Regional_City_Manager`):** Uses `USERPRINCIPALNAME()` on hidden bridge table `dim_rls_city_access` propagating cleanly to `dim_city` and all downstream facts.
    - **Report Dashboard & DAX Studio Templates:** `bi/omnimarket.Report` ships the populated 4-page PBIR v2.0.0 Light Executive dashboard (`39` visuals; dead Page 2 `Evaluation Split` slicer removed in PR #20), and `bi/dax/vertipaq_and_benchmark_queries.dax` ships ready-to-run DAX Studio VertiPaq DMV and timing templates.

### Concept 6.2 — Hypothesis Property-Based & Metamorphic Red-Team Testing (`tests/test_mod06_redteam.py`)
- **Why hand-written example unit tests miss subtle numerical bugs:** Hand-picked tests only verify the 2–3 examples the author thought of. **Property-based testing (`Hypothesis`)** generates dozens of adversarial random edge cases (zero budgets, extreme stockouts, tiny sample sizes, high correlations) to try to break mathematical invariants!
- **Metamorphic Testing (Testing Without an Oracle):** How do you test an MILP optimizer on random inputs when you don't know the optimal answer by hand? You test a **metamorphic relation**: *increasing `fixed_drop_cost` (`F_drop_hi > F_drop_lo`) while holding demand & budget constant MUST NEVER increase the optimal number of truck dispatches (`sum(z_hi) <= sum(z_lo)`)*!
- **5 Hypothesis Red-Team Properties Verified:** MNAR monotonicity & 0-stockout identity; KKT non-negative WLS exact sum conservation (`< 1e-7`); HiGHS MILP feasibility + drop-cost monotonicity; Empirical Bayes posterior strictly bounded between prior & MLE with monotone shrinkage contraction; Sobol QMC coherent tail ordering (`CVaR95 <= VaR95 <= p50 <= p95`).

### Concept 6.3 — Automated 12-Gate Incident Triage (`src/omnichannel/qa/incident_triage.py`)
- Instead of manually eyeballing 9 separate JSON reports, our Automated Incident Triage engine evaluates **12 deterministic SLA gates** spanning Layers 2 through 7 (`0` micro-unit drift, `38/38` SQLMesh audits, `0` temporal leakage, `< 1e-6` coherence, `88–92%` MAPIE coverage, SCM ATE recovery, DoubleML placebo `p > 0.05`, `0` MILP budget violations, `>= 10×` Sobol variance reduction, `< 350 MB` VertiPaq RAM, `0` BPA violations, and `100%` TMDL epistemic tagging).
- Verified both on our live Pillar 1 outputs (**`12/12` gates `HEALTHY_ALL_GATES_GREEN`**) AND under **adversarial fault injection** (breaking Bronze conservation, dropping MAPIE coverage to `72%`, and spiking VertiPaq RAM to `420.5 MB` → triggers deterministic `SEV-1_CRITICAL_BLOCK` with exact remediation playbooks).

### Module 6 — Skeptic Audit (Self-Critique)
1. *"Is `170.27 MB` an analytical VertiPaq estimate or a live DAX Studio DMV reading?"*
   - **Transparent distinction:** `export_semantic_tables.py` computes a conservative analytical VertiPaq estimate from exact Parquet column cardinalities, bit-widths, dictionary sizes, and a `1.35×` relationship/hierarchy overhead factor (`170.27 MB` vs. `56.49 MB` ZSTD on disk). To measure exact live Analysis Services VertiPaq RAM on Windows, open `bi/omnimarket.pbip` in Power BI Desktop, hit Refresh, and run the ready-to-run templates in `bi/dax/vertipaq_and_benchmark_queries.dax` inside **DAX Studio 3.6.2**.
2. *"Why does `expressions.tmdl` store `<SET_LOCAL_DATA_ROOT>` in Git instead of a local path?"*
   - Power BI Desktop Power Query M requires a concrete folder path for `File.Contents(...)` refresh, while Git commits stay portable via `<SET_LOCAL_DATA_ROOT>` (with `PBI_ResultType = Text`, parameter-first `PBI_QueryOrder`, and `sourceQueryCulture: en-US`, PR #17–#21). Run `build_pbip_model --set-local-dataroot` locally for Desktop refresh (and `--portable-dataroot` before committing). All 3 builders are synced to the committed `.tmdl` models (`15` `* Display` columns and `45/45` P1 measures; P1 remains at `compatibilityLevel: 1567`, P2/P3 at `1606`).
3. *"What happens if someone opens `bi/omnimarket.pbip` on Linux CI where Tabular Editor 2 cannot run?"*
   - That is why we built **dual validation**: real **Tabular Editor 2.29.0 CLI** runs natively on Windows (`0` BPA violations across 8 custom rules), while our OS-agnostic Python `tmdl_validator.py` runs inside `pytest` on **both Windows and Ubuntu Linux GitHub Actions CI** to guard every PR against untagged measures, hardcoded KPIs, float control totals, or broken RLS.

---

## Pillar 1 Complete!
All 7 layers (Modules 0–6) on `Dingdong-Inc/FreshRetailNet-50K` are complete, audited, and green across all 12 SLA gates.

---

## Pillar 2 (`Cainiao-AI/LaDe`, Modules `P2-M0`–`P2-M5`) — Key Concepts, Toy Proofs & Skeptic Audits

- **`P2-M0` (Raw Audit & Clock-Skew Toy Proof):** Plain-English proof (`tests/test_p2_m0_foundation.py`) showing why naive `finish - accept` inflates overnight dwell `13×` (`780m` vs. `60m`) and naive out-of-window checks falsely double SLA breaches by penalizing `24.88%` early pickups (`1,526,474` rows vs. `113,651` / `1.85%` true late breaches). Caught `0%` direct join overlap between `51.12M` Mar–Apr planar-meter trajectories and `10.65M` May–Oct core orders.
- **`P2-M1` (AES-256-GCM Crypto-Shredding & H3/Hilbert Tradeoffs):** 20-row toy proof (`tests/test_p2_m1_bronze.py`) proving `O(1)` Right-to-be-Forgotten DEK destruction without touching immutable Parquet files while preserving H3 spatial counts, plus 1-byte on-disk Merkle tamper detection. Honest 3-layout benchmark on `1.86M` Hangzhou rows: H3+Hilbert cuts ZSTD size `42%` (`11.27` vs. `19.42 MB`) and prunes `94.74%` of spatial row groups, while Lexicographic `(city, ds, order_id)` honestly wins date-range scans (`97.37%` pruning).
- **`P2-M2` (7-Day Business-Hour Dwell & 51.12M Kinematics):** 20-row SQLMesh VDE proof (`tests/test_p2_m2_warehouse.py`) showing why `08:00–20:00` 7-day operating hours with explicit off-hours preservation beats both naive wall-clock (`206.54m → 171.15m`) and Mon–Fri stripping (which would falsely zero `34.68%` / `3.69M` weekend/holiday orders). Independent `51.12M`-ping kinematics proved couriers spend `57.77%` stationary + `22.44%` slow-walking vs. only `19.80%` active transit (`16.37 km/h` median).
- **`P2-M3` (Zero-Leakage Conformal ETA & 4D R-Vine Bulk-vs-Tail Audit):** Counterfactual future-shift test (`tests/test_p2_m3_modeling.py`) proved `O(N log N)` causal backlog & `finish_date < accept_date` priors leak zero future info. On `2.22M` Oct orders, Tier-2 H3/AOI/backlog drove `+5.29%` MAE lift (honest `-0.70%` static OSM road tradeoff), Mondrian CQR beat Global MAPIE by `-23.6%` Winkler (`705.2` vs. `922.5`), and 4D R-Vine beat Fair Gaussian by `+756.35` OOT Log-Likelihood while exposing the classic global-BIC bulk (`BB8 rot=180`) vs. upper-tail (`q95`) tradeoff.
- **`P2-M4` (Time-Varying Erlang-X MILP & Unrounded Empirical Bayes):** 12-hour wave toy proof + 301-hub × 6-point Oct OOT grid (`tests/test_p2_m4_staffing.py`): `5,418/5,418` HiGHS `OPTIMAL` (`0` fallbacks), beating PSA Erlang-C at `6/6` grid points (`+1.58%` to `+8.88%`) and saving `+$1.81M (+13.89%)` vs. Flat Erlang-C at base case (`$8/h`, `$10/breach`). Unrounded `float64` Beta-Binomial MMLE lifted OOT unweighted MSE by `+19.29%` (Couriers) and `+12.55%` (H3 Res-8).
- **`P2-M5` (Isolated PBIP/TMDL Control Tower & Hypothesis Red-Team):** Dedicated `bi/omnimarket_fulfillment/` (`86.96 MB` est. VertiPaq, `21` TMDL files, `38` tagged measures, `37` visuals across 4 populated PBIR v2.0.0 pages, `3` `* Display` cols, `3` `ISBLANK`-guarded `<svg>` visuals, `Global Winkler Score (5-City)` label, `0` Tabular Editor `2.29.0` BPA violations), Hypothesis property/metamorphic tests (`tests/test_p2_m5_redteam.py`), and `10/10` Pillar 2 Incident Triage gates green.

---

## Pillar 3 (`mercari-us/merrec` + `Criteo Attribution`, Modules `P3-M0`–`P3-M5`) — Key Concepts, Toy Proofs & Skeptic Audits

- **`P3-M0` (Unbiased 6-Month Stratified Cohort & Bitemporal Toy Proofs):** 20-row proofs (`tests/test_p3_m0_foundation.py`) showing why naive shard-index slicing loses `100%` of cross-month repeat users when monthly shard counts grow (`312 → 409`) and why naive latest-price joins bias GMV `-17.52%`. Caught out-of-order BigQuery Parquet filenames, `+50%` higher GMV in `Late` vs. `Early` `user_id` strata, `0` raw `item_id` repricing, and `avg_distinct_campaigns ≈ 1.02` on Criteo.
- **`P3-M1` (52.31M Streaming Bronze, Merkle Proofs & Composite Sorting):** 20-row proof (`tests/test_p3_m1_bronze.py`) showing `FLOAT32` loses `+5` cents on 20 orders while `INT64` cents conserve `0` drift; 1-byte Merkle tamper detection; `(product_id, stime)` ZSTD achieves `98.57%` row-group pruning (`5.89x` faster) vs. `0%` for `stime`-only ZSTD.
- **`P3-M2` (Bitemporal `ASOF JOIN` & ASC 606 Double-Entry Ledger):** 10-order ledger proof (`tests/test_p3_m2_warehouse.py`) proving clamping `$1–$5` Seller-shipping negative payouts to `$0` breaks `Debits == Credits` (`+$9.30` imbalance), while posting deficits to `seller_receivable` and absorbing non-refundable processing fees in `refund_processing_fee_expense` achieves exact `0`-cent conservation across `162,480` real entries (`292` real negative-payout orders).
- **`P3-M3` (MinHash LSH, Splink 5.0 EM, Hawkes MLE, Nigrini Benford & Temporal Motifs):** 4 automated toy proofs + finite-difference analytical Ogata Hawkes gradient check (`tests/test_p3_m3_forensics.py`): MinHash LSH (`1,843x` faster, `+48,779` items), Splink 5.0 EM (`0.9565` F1 vs. `0.9021` Levenshtein after fixing synthetic modular-correlation bias!), 8-core Hawkes MLE (`1.000` synth AUC, `85` extreme burst accounts with `-4.04 pp` lower conversion), Nigrini F2D/Summation catching `$10/$100` psychological pricing, and strict causal 3-cycles (`1.00` vs. `0.50` static precision).
- **`P3-M4` (Continuous-Time Absorbing Markov & Exact $2^{10}$ Shapley-Owen):** 20-journey proof (`tests/test_p3_m4_attribution.py`) proving Last-Click gives `0%` to upper-funnel Awareness, timeless DTMC ignores conversion speed (`1.0x`), CTMC `24h` rewards velocity (`4.64x`), and CTMC converges asymptotically to DTMC (`0.0000` diff at `100,000h`). Full `16.47M` Criteo ran in `3.08s` with `Q_err=6.94e-17` and exact Shapley/Owen efficiency (`<= 2.91e-11`).
- **`P3-M5` (Isolated PBIP/TMDL Control Tower & Hypothesis Red-Team):** Dedicated `bi/omnimarket_marketplace/` (`6.31 MB` est. VertiPaq, `21` TMDL files, `44` tagged measures [`41` in `_Measures` + `3` param measures], `37` visuals across 4 populated PBIR v2.0.0 pages, `6` `* Display` cols, `3` `ISBLANK`-guarded `<svg>` visuals incl. `ISINSCOPE`/`HASONEVALUE` neutral account pills + `0c` total, `alloc_cost_usd` ROAS denominator, `0` Tabular Editor `2.29.0` BPA violations), Hypothesis metamorphic suite (`tests/test_p3_m5_redteam.py`), and **`10/10` Pillar 3 SLA gates green**.

**All 3 Pillars (`FreshRetailNet-50K`, `Cainiao-AI/LaDe`, `mercari-us/merrec` + `Criteo Attribution`) are complete end-to-end (`99` collected tests / `19` modules; `99/99` Ubuntu CI, `96/96` local Windows `-k "not delta_3x"`; `12` pages, `113` visuals, `25` controls: `7` full / `18` partial / `0` broken, `32/32` governance gates green)!**
