# Pillar 3 Master Plan — Marketplace Forensics, Bitemporal Ledger & Multi-Touch Attribution

**Datasets:** [`mercari-us/merrec`](https://huggingface.co/datasets/mercari-us/merrec) (KDD 2025, `CC BY-NC 4.0`, ungated) + [`criteo/criteo-attribution-dataset`](https://huggingface.co/datasets/criteo/criteo-attribution-dataset) (AdKDD 2017, `CC BY-NC-SA 4.0`, ungated)  
**Host Guardrails:** Native Windows CPU (16 threads, 15.37 GB RAM, `59.5 GB` free disk) · DuckDB capped at `4GB` / `8` threads (`concurrent_tasks=1`) · `OPENBLAS_NUM_THREADS=4` · Strict isolation from Pillar 1 & Pillar 2.

---

## 1. Verified Empirical Reconnaissance & Real-Data Design Decisions

Verified via live Hugging Face API, Parquet footers, and HTTP Range peeks (zero bulk downloads yet):

| Dataset | Full Upstream Size | Local Pillar 3 Scope (SHA-256 Pinned) | Verified Schema & Real-Data Quirks |
| :--- | :--- | :--- | :--- |
| **`mercari-us/merrec`** | `1,268,092,738` rows, `166.08 GB` (6 months: `20230501`–`20231001`, `2,170` Parquet shards: `312/324/359/386/380/409` per mo) | **6-Month Stratified Longitudinal Cohort (`~6.0–7.0 GB` raw Parquet, `~35M–40M` clean rows)** — exact minimal covering shards across all 6 months for 3 fixed `user_id` strata: **Early** `[0, 550K]`, **Mid** `[29.00M, 29.55M]`, **Late** `[56.50M, 57.05M]` (`~4` shards/stratum/mo ≈ `~75–85` shards total) | 25 cols (`user_id`, `stime [us]`, `session_id`, `sequence_id`, `event_id` [6 types: `item_view`, `item_like`, `item_add_to_cart_tap`, `offer_make`, `buy_start`, `buy_comp`], `item_id`, `product_id`, `name`, `price` [`$1–$5,000`, `0` nulls], `c0/c1/c2`, `brand`, `condition`, `size`, `color`, `shipper_name`). **Verified alignment:** Every month is strictly sorted by `user_id` (`~10` to `~57.72M–58.76M`), but shard counts grow (`312→409`), so raw shard indices drift by `~800K` `user_id`s across months. Pinning 3 fixed `user_id` intervals eliminates early-adopter tenure bias, preserves full May–Oct seasonality, and guarantees **100% complete 6-month user histories** (zero broken sessions; shard-edge rows outside the 3 fixed intervals are trimmed & audited in `p3_m0` JSON). **No `seller_id`, PII emails, or refund ledger** in raw data. |
| **`criteo/criteo-attribution-dataset`** | `16,468,027` rows (`653.02 MB` `.tsv.gz`, `~2.4–2.9 GB` raw) | **100% Full Dataset** (`16.47M` impressions, `~45K` conversions, `~700` campaigns — zero subsampling) | 22 cols (`timestamp`, `uid`, `campaign`, `conversion`, `conversion_timestamp`, `conversion_id`, `attribution`, `click`, `click_pos`, `click_nb`, `cost`, `cpo`, `time_since_last_click`, `cat1`–`cat9`). Legacy `go.criteo.net` URL is `404`; HF mirror is live. `cost`/`cpo` are anonymized transformed scales (not raw USD). |

**Zero-Fabrication & Epistemic Hygiene Rules:**
1. **No fake cross-dataset user join:** `merrec` (Mercari 2023 C2C) and `Criteo` (2017 display ads) are modeled as **two independent conformed domains** in `warehouse_marketplace/`—never artificially joined on user ID.
2. **Real-data vs. calibrated simulation separation:**
   - **`[Empirical Fact]`**: `merrec` clickstream funnel, observed `buy_comp` GMV (`INT64` cents), real `item_id` repricing events, MinHash LSH near-duplicate listings, Splink catalog linkage, Hawkes burst scores, Nigrini Benford statistics, and Criteo path/conversion rates.
   - **`[Causal Estimate]`**: Continuous-Time Absorbing Markov removal-effect attribution & Shapley-Owen incremental conversion shares on full `16.47M` Criteo journeys (with chronological holdout & placebo/permutation checks).
   - **`[Calibrated Simulation]`**: Fee/take-rate/refund journal rules on top of real `buy_comp` GMV in the double-entry ledger, synthetic ground-truth benchmarks (Splink fragmented-cookie F1 proof, Hawkes parameter recovery, circular refund-rebuy motif proof), and Criteo dollar-scaled ROAS What-If sliders.

---

## 2. Strict Isolation Boundaries (Zero Edits to Pillars 1 & 2)

| Layer | Isolated Pillar 3 Path | Notes |
| :--- | :--- | :--- |
| **Python Package** | `src/omnichannel/marketplace/` | Submodules: `data/`, `bronze/`, `warehouse/`, `forensics/`, `attribution/`, `bi/`, `qa/` |
| **Raw & Bronze Data** | `data/raw/merrec_6mo_stratified/`, `data/raw/criteo_attribution/`, `data/bronze/marketplace/` | Git-ignored; reproducible from `manifests/merrec_6mo_stratified.sha256.json` & `manifests/criteo_attribution.sha256.json` |
| **SQLMesh Warehouse** | `warehouse_marketplace/` → `data/warehouse/marketplace.duckdb` | Independent SQLMesh project (`dev` → zero-copy `prod`), `4GB` / `8` threads, `concurrent_tasks=1` |
| **Power BI Project** | `bi/omnimarket_marketplace/` | Isolated PBIP/TMDL + empty 4-page PBIR shell (`< 350 MB` est. VertiPaq, `0` BPA violations) |
| **Test Suite & CI** | `tests/test_p3_m0_*.py` … `tests/test_p3_m5_*.py` | Extends existing `ruff`, `sqlfluff`, and `pytest` CI workflow cleanly |

---

## 3. Module Roadmap (`P3-M0` – `P3-M5`)

Every module delivers: **plain-English intuition + ~20-row hand-verifiable `pytest` toy proof + Naive Baseline vs. SOTA Upgrade + full-scale local CPU run + Skeptic Audit + check-in**.

| Module | Layer(s) | Scope (Naive Baseline → SOTA Upgrade) | Scale & Pass Criteria |
| :--- | :--- | :--- | :--- |
| **`P3-M0`** | Foundation & Raw Audit | Add Pillar 3 deps (`splink`, `datasketch`, `networkx`) to `pyproject.toml`; Parquet-footer binary-search resolver + SHA-256 downloaders/manifests for the **6-month stratified `merrec` cohort** (Early/Mid/Late `user_id` strata across `20230501`–`20231001`) & full `Criteo`; streaming empirical audit (exact stratum counts, boundary-`user_id` edge trim counts, cross-month retention, real `item_id` repricing rate, 6-event funnel, `buy_comp` GMV, Criteo multi-touch depth); 20-row boundary-user & price-drift toy proof. | `~35M–40M` clean `merrec` (6 mos, `~6–7 GB` raw) + `16.47M` `Criteo` (`0.65 GB`) verified byte-for-byte; `0` broken user sessions; empirical audit JSON emitted. |
| **`P3-M1`** | Layer 2 (Streaming Bronze) | Polars new streaming engine + ADBC zero-copy ingestion under `4GB` cap; Pandera contracts + `bronze_quarantine`; Delta Lake 3.x (DVs/CDF/Merkle manifest); deterministic late-arriving price-restatement replay harness (producing true Valid Time vs. Transaction Time); ZSTD + `(item_id, stime)` / `(uid, timestamp)` sort-pruning benchmark vs. unsorted Parquet. | `~52M–56M` combined rows streamed within `4GB` DuckDB cap; `0` INT64 cent control drift; Merkle root verified; Linux CI includes `delta_3x`. |
| **`P3-M2`** | Layers 3–4 (Bitemporal SQLMesh & Ledger) | Isolated `warehouse_marketplace/` VDE (`dev` → zero-copy `prod`); SCD2 bitemporal `dim_item_price_bitemporal` + DuckDB `ASOF JOIN` vs. Naive latest-price join (measuring historical GMV bias); Gap-and-Island sessionization (`LAG` + cumsum) vs. raw `session_id`; `GROUPING SETS` rollups; SQLGlot AST lineage; exact `INT64`-cent **Double-Entry Settlement Ledger** (`SUM(Debits) == SUM(Credits)`) on real `buy_comp` GMV + parameterized fee/shipping/refund postings. | `0` cent ledger imbalance across all accounts & periods; `0` temporal leakage (AST + counterfactual guard); all SQLMesh audits + SQLFluff PASS. |
| **`P3-M3`** | Layer 5A (Linkage & Forensics) | **MinHash + LSH Forest** near-duplicate C2C listing detection on real `merrec` titles vs. Naive exact-title / $O(N^2)$ fuzzy; **Splink (Fellegi-Sunter EM on DuckDB)** on real LSH-blocked `merrec` listings + controlled synthetic fragmented-cookie F1 proof (`[Calibrated Simulation]`); **Hawkes Self-Exciting Point Process** ($\hat{n}=\alpha/\beta$ bot-burst scoring vs. Naive Poisson rate + synthetic MLE recovery); **Nigrini 2nd-Order & Summation Benford**; **Temporal Graph Motifs** (real bipartite bursts + circular refund-rebuy unit proof). | Real `merrec` listings deduplicated & linked at CPU scale; Splink beats Levenshtein F1; Hawkes captures burst clustering missed by Poisson. |
| **`P3-M4`** | Layer 5B (Markov & Shapley-Owen ROAS) | Full `16.47M`-row Criteo journey reconstruction with strict chronological Train/Test split; **Naive Baselines** (Last-Click, First-Click, Linear, Discrete Markov) vs. **Continuous-Time Absorbing Markov Chain** (time-decay generator $Q$, removal-effect credit) & **Shapley-Owen Coalitional Decomposition** (exact $2^K$ top coalitions + stratified MC verification); out-of-time budget reallocation & ROAS lift audit. | Exact efficiency conservation ($\sum \phi_i = v(N)$ to `1e-9`); Markov transition rows sum to `1.0`; OOT conversion/ROAS comparison vs. all 4 baselines. |
| **`P3-M5`** | Layers 6–7 (PBIP/TMDL & Red-Team) | Isolated `bi/omnimarket_marketplace/` PBIP/TMDL Control Tower + empty 4-page PBIR shell (Ledger & Bitemporal GMV, Forensics & LSH/Hawkes, Multi-Touch Attribution & ROAS What-If sliders, Dynamic RLS, `ISBLANK`-guarded `<svg>` visuals); Tabular Editor `2.29.0` BPA (`0` violations); Hypothesis metamorphic tests (double-entry invariance, Shapley axioms, Markov conservation, LSH monotonicity); automated Pillar 3 Incident Triage + living docs update. | `< 350 MB` est. VertiPaq; `0` BPA violations; `0` INT64 cent drift; `100%` epistemic-tagged DAX; all Pillar 3 SLA gates green. |

---

## 4. Staff-Audit-Proof Invariants (Enforced From `P3-M0`)

1. **Money & Credit Conservation:** All GMV, fees, debits, and credits stored as `INT64` cents (`$0.01` precision); attribution credits conserve total observed conversions exactly (`< 1e-9` float / `0` micro-unit drift).
2. **Zero Temporal Leakage:** Chronological splits on `stime` (`merrec`) and `timestamp` / `conversion_timestamp` (`Criteo`); `ASOF JOIN` enforces `price.valid_from <= event.stime` AND `price.recorded_at <= as_of_cutoff`.
3. **Reproducible Benchmarks:** Every benchmark compares Naive vs. SOTA on identical inputs and writes verified JSON outputs consumed verbatim by docs and BI.
