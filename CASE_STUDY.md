# Case Study: Recovering Censored Perishable Demand & Unbiased Promo Elasticity at 116M-Row Scale

> **Dataset:** `Dingdong-Inc/FreshRetailNet-50K` (Hugging Face, CC BY 4.0, released May 2025)  
> **Execution Platform:** 100% Local CPU on Native Windows (16 logical threads, 16 GB RAM, zero cloud spend)  
> **Status:** **Publishable Final Edition (Pillar 1 Complete — Modules 0–6 Audited, 12/12 SLA Gates Green)**

---

## Epistemic Discipline Legend

To maintain publication-grade intellectual honesty, every quantitative claim in this study carries one of three explicit tags:

| Tag | Meaning | Examples |
| :--- | :--- | :--- |
| **`[Empirical Fact]`** | Directly observed and verified from raw `FreshRetailNet-50K` parquet files | Row counts, hierarchy cardinalities, hourly stockout rates, discount anomalies, April 18–23 rainfall shock |
| **`[Causal Estimate]`** | Estimated via econometric / quasi-experimental identification with explicit assumptions & refutation tests | DoubleML continuous discount elasticity (stratified by `activity_flag`), ASCM + CUPAC rainstorm impact |
| **`[Calibrated Simulation]`** | Financial currency/margin/spoilage figures parameterized via user-controlled assumptions | Margin-at-risk bands under Sobol QMC, Power BI What-If Margin & Spoilage slider scenarios |

---

## 1. Problem Statement & Core Research Questions

Perishable grocery marketplaces operate on razor-thin margins and tight intraday shelf lives. Yet standard retail analytics pipelines suffer from three compounding failures:

1. **Stockout-Induced Demand Censoring (MNAR):** When a discounted SKU sells out at `14:00`, the POS register records `0` sales from `14:00–22:00`—not because shoppers stopped wanting it, but because the shelf was empty. Treating censored sales as true demand systematically under-forecasts high-velocity SKUs and attenuates measured promotion elasticity.
2. **Unobserved Freshness & Clearance Confounding:** Not all discounts are equal. Planned marketing campaigns (`activity_flag = 1`) are scheduled in advance; unplanned clearance markdowns (`activity_flag = 0`) often occur when perishable inventory is nearing expiry. Pooling both conflates marketing lift with end-of-life clearance behavior.
3. **Local-Scale Reconciliation Bottlenecks:** Reconciling forecasts across `50,000` store-SKU series via naive dense Minimum Trace (MinT) requires a `20.0 GB` covariance matrix—impossible on commodity hardware—forcing naive teams to abandon probabilistic coherence altogether.

This study builds a fully reproducible local lakehouse, econometric, and operations research engine to answer four concrete questions:
- **RQ1:** How severely does open-hour stockout censoring bias naive discount elasticity on real perishable retail data?
- **RQ2:** How do promo elasticities diverge between planned campaigns (`activity_flag = 1`) and unplanned markdowns (`activity_flag = 0`)?
- **RQ3:** Can a Two-Tier Reconciliation architecture (dense MinT ≤ 74 MB + WLS down to 50K store-SKUs) achieve `< 1e-6` coherence and valid 88–92% conformal interval coverage on a 16 GB laptop?
- **RQ4:** What is the causal demand disruption of the exogenous April 18–23 Southern-city rainstorm shock estimated via Augmented Synthetic Control (ASCM) + CUPAC?

---

## 2. Empirical Data Footprint & Blind Spots (Module 0 — Verified)

All statistics below are **`[Empirical Fact]`** verified programmatically by `src/omnichannel/data/audit_raw_freshretail.py` against SHA-256-verified downloads of `train.parquet` and `eval.parquet`:

- **Scale & Temporal Coverage:**
  - `train.parquet`: `4,500,000` daily rows (`2024-03-28` through `2024-06-25`, 90 days) across `4,500` parquet row groups.
  - `eval.parquet`: `350,000` daily rows (`2024-06-26` through `2024-07-02`, 7 days).
  - Combined footprint: **`4,850,000` daily store-SKU rows** containing 24-element hourly arrays (`hours_sale`, `hours_stock_status`) → **`116,400,000` total exploded hourly slots**.
- **Hierarchy Cardinalities (Train):**
  - `18` cities · `898` stores · `7` management groups · `32` Cat1 · `84` Cat2 · `233` Cat3 · `865` products · **`50,000`** active `(store_id, product_id)` pairs.
  - Intermediate aggregations: `397` `(city, cat1)`, `3,041` `(city, product)`, `13,040` `(store, cat1)`.
- **Measured Raw Anomalies (Targeted for Module 1 Quarantine):**
  - `train.parquet`: `16,039` rows with `discount == 0.0` and `34` rows with `discount > 1.0` (max `1.088`) → `16,073` quarantine rows (`0.357%`), shifting the raw mean discount from `0.91440` (clean) to `0.91114` (naive).
  - `eval.parquet`: `1,300` rows with `discount == 0.0` and `0` rows with `discount > 1.0` → `1,300` quarantine rows (`0.371%`).
  - Zero null cells, zero negative `sale_amount` rows, and zero duplicate `(store_id, product_id, dt)` keys across all `4,850,000` rows.
  - **Module 0 Empirical Discovery (Why Quarantine Changes Science, Not Just Hygiene):** In raw `train.parquet` (before quarantining `discount == 0.0`), the `< 0.50` bucket appeared to have `50.1%` `activity_flag = 1` and `66.0%` stockouts. Separating the `16,039` `discount == 0.0` anomalies from the `15,886` legitimate deep-discount rows (`0 < discount < 0.50`) reveals two completely different regimes:
    - Legitimate deep discounts (`0 < discount < 0.50`, `n = 15,886`): `99.99%` planned campaigns (`activity_flag = 1`), `53.83%` open-hour stockouts, `2.16` mean units/day.
    - Zero-discount rows (`discount == 0.0`, `n = 16,039` in `train` + `1,300` in `eval` = `17,339` total): `0.75%` `activity_flag = 1`, `77.95%` open-hour stockouts, and **`14.48` mean units/day** (~6.7× higher velocity). Specifically, **`114` `(store_id, product_id)` pairs (`11,058` rows)** carry `discount == 0.0` on *every* observed day (strongly indicative of unpriced/placeholder SKUs), while the remaining **`6,315` rows** are intermittent mid-series zeros whose upstream cause is unproven; quarantining all `discount == 0.0` rows is therefore documented as an explicit filtering assumption leaving **`49,886` active clean store-SKU pairs** (`4,832,627` clean rows) downstream.
- **Measured Discount–Stockout Censoring Signal:**
  - Open-hour (`06:00–22:00`) stockouts hit `44.27%` of daily rows (mean `3.18` stockout hours/day).
  - Within-`(store_id, product_id)` demeaned `corr(1 - discount, stockout_flag) = +0.0643` on clean valid-discount rows (`+0.0634` uncleaned).
  - On clean rows, discounted days (`discount < 0.90`) start with *lower* stockouts at `06:00` (`5.70%` vs. `6.53%`), cross over by `12:00` (`15.69%` vs. `14.25%`), and exceed regular days at `22:00` (`43.38%` vs. `40.92%`); legitimate deep discounts (`0 < discount < 0.50`) raise open-hour stockout incidence from `43.15%` to `53.83%`.
- **Measured Identification Boundaries & Blind Spots:**
  1. **Zero price, COGS, margin, or freshness/expiry columns exist** in the source schema (verified programmatically: `unexpected_price_or_freshness_columns = []`). All empirical & causal findings remain strictly in observed units, stockout hours, and unit elasticity; all financial translations are explicitly marked `[Calibrated Simulation]`.
  2. **Daily discount granularity & unobserved perishable freshness:** `discount` is a daily scalar (`1.0` = no discount, lower = deeper discount), strongly correlated with `activity_flag` (`r = -0.6768`). Among clean moderate discounts (`0.50–0.89`), `93.17%` coincide with planned campaigns (`activity_flag = 1`), leaving a ~`6.8%` unplanned markdown segment (`activity_flag = 0`) that likely captures expiry/clearance behavior. Module 4 therefore stratifies elasticity by `activity_flag` and documents unobserved freshness as an explicit identification limitation.
- **Verified Exogenous Shock for Quasi-Experimental Evaluation (Module 4):**
  - `2024-04-18` to `2024-04-23`: localized heavy rainstorm following `21` clean pre-treatment days (`2024-03-28` to `2024-04-17`).
  - **Module 0 Donor-Pool Hygiene Catch:** In the 6-day window, treated Southern cities `city_id` `{1, 7, 9, 13}` average `19.26–26.72` precipitation (peak daily `29.66–34.58`), while **`city_id = 2`** also experienced heavy rain (`21.36` mean, `26.42` peak). Module 4 will inspect all 18 cities' daily precipitation profiles and exclude rain-contaminated cities from the dry ASCM donor pool rather than blindly assuming all 14 remaining cities are dry.

---

## 3. Lakehouse & Warehouse Engineering Results *(Modules 1–2 Complete)*

### Module 1 — Bronze Delta Lakehouse Benchmarks (`[Empirical Fact]` — Audited on Full 4.85M / 116.4M Dataset)

Executed end-to-end on local Windows CPU (`4GB` DuckDB memory cap, zero silent subsampling) via `src/omnichannel/bronze/pipeline.py` (`137.27s` total runtime):

- **Exact Row & Micro-Unit Conservation (Delta Lake 3.x, `min_reader_version=3`, `min_writer_version=7`, v14):**
  - `4,850,000` raw daily rows → **`4,832,627`** clean Bronze rows (`freshretail_daily_delta`) + **`17,373`** auditable quarantine rows (`bronze_quarantine_delta`: `17,339` `discount_zero_sentinel` + `34` `discount_gt_one`).
  - Exact unit conservation across daily Bronze, DuckDB `DECIMAL(18, 6)` control table, and all `115,983,048` exploded hourly slots: **`4,648,888.590000` units** (`0.000000` drift across `581` streaming 200k-row Pandera micro-batches!).
- **Adversarial Operational Replay & ACID Verification:**
  - Late Restatement (`MERGE` update): `500` rows restored to exact ground truth; time-travel verified preliminary vs. restated states.
  - Delayed Backfill (`MERGE` insert + idempotent duplicate replay): `25,811` rows landed late; second identical replay inserted **`0` duplicates**.
  - Compliance Purge (`DELETE`): `200` synthetic retraction rows purged (`0` remaining); Change Data Feed logged `4,832,827` inserts, `26,311` `update_preimage`/`update_postimage` pairs (`500` true late-restatement updates + `25,811` idempotent-replay rewrite pairs from Delta `MERGE` verifying zero duplicate insertion), and `200` deletes.
  - Chaos Crash-Recovery & Merkle Integrity: Delta ACID transaction log completely ignored synthetic uncommitted orphan `.parquet` + `.json.tmp` artifacts placed in the table directory; SHA-256 Merkle root (`aabdc983dce7d8e7...`) commits aggregate per-partition checksums across all 5 monthly partitions, with tamper rejection verified via an in-memory 1-micro-unit synthetic leaf perturbation.
- **ADBC Arrow Stream vs. Naive Python `executemany` (DuckDB Control Load):**
  - On `25,000` rows: naive Python row-loop `executemany` = `13.2546s` vs. native ADBC Arrow stream = `0.0315s` → **`420.77×` speedup over row-by-row `executemany`** (note: benchmarked against Python row loops rather than DuckDB's in-process Arrow `register()`). Full `4,832,627`-row load completed in `5.48s`.
- **Physical Storage & Pruning Benchmark (Full `4,483,927` Clean Train Rows, 45 Row Groups — Hilbert vs. Unsorted Random-Append Baseline):**

| Physical Layout | Size (MB) | Compression vs. Naive | Row Groups Pruned | Hit Lookup (ms) | Miss Lookup (ms) | Bloom Filters |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `naive_uncompressed_unsorted` | 52.69 | 1.00× | 0.00% | 10.44 | 2.25 | No |
| `zstd_unsorted` | 41.90 | 1.26× | 0.00% | 11.61 | 2.30 | No |
| `zstd_hilbert` | 14.01 | **3.76×** | **95.78%** | 3.46 | 2.21 | No |
| `zstd_hilbert_bloom` | **14.03** | **3.76×** | **95.78%** | **3.37** | **2.10** | **Yes** |

### Module 2 — SQLMesh Silver & Gold Warehouse (`[Empirical Fact]` — Audited on Full 4.83M Rows in `24.26s`)

Executed end-to-end on local Windows CPU (`4GB` DuckDB RAM cap, `8` threads) via `src/omnichannel/warehouse/pipeline.py`:

- **SQLMesh Virtual Data Environment (`dev` → zero-copy `prod`):**
  - Built & verified all 11 Silver/Gold models with blocking WAP audits in `dev`: **`10.17s`**.
  - Zero-copy promotion `dev` → `prod` (`prod_zero_copy_snapshot_reuse = True`): **`0.63s`** (16× faster than rebuilding).
- **Kimball Multi-Grain Star Schema & Exact Conservation (`38/38` Audits Passed):**
  - Dimensions: `gold.dim_fiscal_calendar` (`97` days, Custom 4-4-5 Fiscal Calendar anchored to FY start `2024-02-04`; note NRF standard is 4-5-4), `gold.dim_city` (`18`, preserving Module 0's `city_id = 2` rain-contamination tag), `gold.dim_store` (`898`), `gold.dim_product` (`865`).
  - Facts: `gold.fct_store_sku_daily` (`4,832,627` rows), `gold.fct_stockout_spells` (`2,260,130` contiguous spells), `gold.fct_city_sku_daily` (`293,720` rows — Tier 1 MinT reconciliation grain), `gold.fct_city_category_daily` (`38,509` rows — ASCM weather-shock grain).
  - Exact integer micro-unit conservation across **Bronze → Silver → all 3 unit Gold facts**: **`4,648,888,590,000` micro-units (`4,648,888.590000` units, `0.0` drift)**.
- **Gap-and-Island Intraday Stockout Physics Discovery (`[Empirical Fact]`):**
  - Verified empirically that `stock_hour6_22_cnt` equals the exact sum of half-open hours `[06:00, 22:00)` (`hour_idx` `6..21`, `16` open hours) across `100.00%` of rows (`15,240,160` exact open stockout hours conserved across Silver & Gold spells).
  - Contiguous spells (`n = 2,260,130`) average **`6.743 hours`** (max `16h`). Only **`18.72%`** begin in the morning (`06:00–09:59`), whereas **`86.83%`** are **evening carryovers** staying out of stock until closing hour `21:00–22:00`—proving dark-store stockouts are overwhelmingly right-censored intraday events (MNAR) with minimal same-day replenishment.
- **Temporal Spine, Lineage & Leakage Verification:**
  - `silver.int_temporal_spine` (`4,838,942` slots = `49,886` clean store-SKU pairs × `97` contiguous days) explicitly flags `6,315` mid-series quarantined gaps (`+ 11,058` from `114` all-quarantined pairs = exact `17,373` quarantine total) so trailing lags (`lag_1d`, `lag_7d`, `rolling_7d_mean`) never jump across missing dates.
  - Multi-hop **SQLGlot AST Column-Level Lineage** traced `8` Gold KPIs across `28` unique edges back to `bronze.daily_sales`; **Temporal Leakage Guard** confirmed `0` static `LEAD`/`FOLLOWING` violations across all 11 full-scale SQLMesh models, and `0.0` feature delta under `1,000×` future perturbation on the 20-row toy warehouse suite (`tests/test_mod02_warehouse.py`).

## 4. Censored Demand Recovery & Probabilistic Forecasting *(Module 3 — Completed)*

Executed end-to-end on local Windows CPU (`105.89s` total runtime across all `4,832,627` clean daily rows / `115,983,048` clean hourly slots, zero subsampling) via `src/omnichannel/forecasting/pipeline.py`:

### 4.1 MNAR Intraday Censored Demand Recovery (`[Causal Estimate]` / `[Empirical Fact]`)
- **`[Empirical Fact]` Zero-Sale Censoring Proof:** In `train`, `4.48%` of store-SKU-days record `sale_amount == 0`, yet only `1.05%` have `sale_amount == 0` with full open-hour stock (`stock_hour6_22_cnt == 0`)—meaning **`76.6%` of apparent zero-sale days were actually stockout-censored days**. Moreover, `194,327` store-SKU-days suffered **all-day 16-hour open stockouts**, where naive linear pro-rating (`16 / (16 - S)`) fails (`0/0`).
- **`[Empirical Fact]` Uncensored Intraday Velocity Curve:** Estimated strictly on completely uncensored `train` days (`stock_hour6_22_cnt == 0`), intraday grocery velocity peaks at `09:00` with a **`3.913×` peak-to-trough ratio** across open hours `[06:00, 22:00)`.
- **`[Empirical Fact]` Artificial-Censoring Ground-Truth Validation (`394,235` Real Uncensored Rows):** Fitting MNAR strictly on earlier `train` days (`dt < 2024-06-12`) and artificially masking evening hours `14:00–22:00` (`8h`, mirroring the `86.83%` evening carryover regime) on `394,235` strictly uncensored holdout rows (`411,234.21` real ground-truth units) proves SOTA MNAR decisively beats both Raw Censored and Naive Uniform Pro-Rata on 100% real unmasked ground truth:
  - **Raw Censored:** MAE `0.4591` | WAPE `44.02%` (`230,222.4` observed morning units)
  - **Naive Uniform Pro-Rata:** MAE `0.3277` | WAPE `31.42%` | Total-unit bias **`+6.75%`** (`438,982.7` units)
  - **SOTA Gamma-Poisson MNAR:** MAE **`0.2376`** (**`-27.5%` MAE vs. Pro-Rata**, **`-48.2%` vs. Raw**) | WAPE **`22.78%`** | Total-unit bias **`+4.24%`** (`428,679.4` units)
- **`[Causal Estimate]` Gamma-Poisson MNAR Latent Demand Uplift (Train-Fitted, Zero Eval Leakage):**
  - Exposure-weighted within-`(store, SKU)` log-rate regression confirms strong MNAR demand acceleration under deeper discounts ($\hat{\beta}_{\text{disc}} = +1.3569$) and weekends ($\hat{\beta}_{\text{wknd}} = +0.1523$).
  - Across all `4,832,627` clean rows: raw observed sales = **`4,648,888.59` units** vs. Naive Pro-Rata = `6,164,553.80` units (noisy morning blowups + `0` recovery on `194,327` 16h stockouts) vs. **Gamma-Poisson MNAR Recovered Demand = `5,787,952.50` units**:
    - **`+24.50%`** overall latent unit demand uplift (`+1,139,063.91` censored lost units recovered).
    - **`+55.77%`** uplift across the `2,122,479` stockout-censored store-SKU-days (`43.92%` of clean rows).
    - **`+23.79%`** uplift on deep-discount (`discount < 0.70`) store-SKU-days.
  - Verified mathematical invariants: `0.0` max deviation on all uncensored days and `0.0` minimum lost units (100% monotonicity).

### 4.2 Two-Tier Hierarchical Reconciliation & Mondrian MAPIE Conformal Prediction (`[Empirical Fact]` + `[Causal Estimate]` Dual Holdout)

Evaluated strictly out-of-sample on the untouched 7-day `eval` holdout (`2024-06-26` to `2024-07-02`, `348,700` clean store-SKU-days across `49,886` active bottom series and `4,352` Tier 1 upper/mid series). To maintain strict epistemic separation, metrics are reported against **both** MNAR-recovered latent demand (`[Causal Estimate]` target) and untouched **raw POS sales / strictly uncensored eval rows** (`[Empirical Fact]` target), alongside an unreconciled-base ablation separating base-model lift from reconciliation lift:

| Evaluation Metric (7-Day Out-of-Sample `eval`) | Naive Baseline | Unreconciled Base | SOTA Two-Tier + MAPIE | Engineering Gate / Outcome |
| :--- | :---: | :---: | :---: | :--- |
| **Dense Covariance Memory Footprint** | `23,534.09 MB` *(OOM)* | — | **`151.52 MB`** *(T1) + `< 20 MB` (T2)* | **155× smaller RAM — runs locally in `46.5s`** |
| **Max Hierarchy Coherence Error (7 Levels)** | `4,914.50` units/day | `4,914.50` units/day | **`3.64e-11` units/day** | **PASS (`< 1e-6` gate by 100,000×)** |
| **City-SKU WAPE vs. MNAR `[Causal]`** | `20.46%` *(SeasNaive)* | `18.34%` *(Base Ens.)* | **`18.41%`** *(MinT)* | **`-10.0%` vs. Naive** (`+0.07 pp` coherence trade-off) |
| **Store-SKU WAPE vs. MNAR `[Causal]`** | `39.57%` *(SeasNaive)* | `33.32%` *(Base Ens.)* | **`32.99%`** *(KKT WLS)* | **`-6.25 pp` base lift + `-0.33 pp` reconciliation lift** |
| **Store-SKU WAPE vs. Raw POS `[Empirical]`** | `48.60%` *(SeasNaive)* | — | **`41.27%`** *(KKT WLS)* | **`-7.33 pp` raw-POS holdout improvement** |
| **Store-SKU WAPE Uncensored Eval `[Empirical]`** | — | — | **`35.84%`** *(0 stockout hrs)* | **100% zero-imputation ground-truth eval subset** |
| **90% PI Coverage vs. MNAR `[Causal]`** | `86.62%` *(Unscaled Gauss, w=`1.934`)* | — | **`89.33%`** *(MAPIE, w=`1.748`)* | **PASS (`88–92%` gate) with narrower width!** |
| **90% PI Coverage vs. Raw POS `[Empirical]`** | `86.29%` *(Unscaled Gauss)* | — | **`88.65%`** *(MAPIE)* | **PASS (`88–92%` gate on raw POS)** |
| **90% PI Coverage Uncensored `[Empirical]`** | — | — | **`91.71%`** *(MAPIE, 0h SO)* | **PASS (`88–92%` gate on zero-imputation subset)** |

## 5. Causal Elasticity & Weather Shock Evaluation *(Module 4 — Completed)*

Executed end-to-end on local Windows CPU (`252.65s` total runtime across all `4,483,927` clean training rows, ZERO subsampling, native LightGBM `NaN` handling for missing trailing lags with zero contemporaneous fallback) via `src/omnichannel/causal/pipeline.py`:

### 5.1 Layer 1 Calibrated Causal Simulator Verification (`[Calibrated Simulation]` Ground-Truth Proof)
- Built a 40,000-row synthetic marketplace calibrated via **IPF** (`max_marginal_error = 1.46e-11` in `6` iterations) and a **4D Regular Vine (C-Vine)** pair-copula model (`Student-t` + `Clayton` + `Gaussian`, `35.6%` 90th-percentile upper-tail co-exceedance vs. `10%` independence) with exact known heterogeneous CATE ($\theta_{\text{planned}}^* = 1.80$, $\theta_{\text{clearance}}^* = 1.15$, marginal $\text{ATE}^* = \mathbf{1.4329}$) and endogenous shelf-cap censoring (`43.49%` stockout rate).
- **Ground-Truth Recovery Proof:**
  - **Naive Unadjusted OLS:** `2.4318` (**`+69.7%` confounding bias**).
  - **DoubleML PLR on Stockout-Censored Sales:** `0.7236` (**`-49.5%` stockout attenuation bias**).
  - **DoubleML PLR (`LightGBM`, 5-fold) on Latent Demand:** **`1.4188`**, 95% CI **`[1.3643, 1.4733]`** → **recovers exact $\text{ATE}^* = 1.4329$ inside its 95% CI!**

### 5.2 Full-Scale `FreshRetailNet-50K` DoubleML Discount Elasticity (`[Causal Estimate]`, `N = 4,483,927`)

Continuous treatment $D = \text{discount\_depth} = 1 - \text{discount}$; 5-fold cross-fitted `DoubleMLPLR` (`LightGBM`, `force_all_x_finite="allow-nan"` so missing lags stay `NaN`) controlling for 14 leak-free city/category/calendar/weather/trailing-spine covariates:

| Stratum & Target (`N` Train Rows) | Method | Semi-Elasticity $\hat{\theta}$ | 95% CI *(i.i.d. SE)* | Implied Lift per 10% Off | Key Finding |
| :--- | :--- | ---: | :---: | ---: | :--- |
| **Pooled Raw POS (`4,483,927`)** | Naive OLS | `0.5372` | `[0.5338, 0.5406]` | `+5.52%` | Confounded by promo targeting |
| **Pooled Raw POS (`4,483,927`)** | DoubleML PLR | `0.4446` | `[0.4399, 0.4493]` | `+4.55%` | **Attenuated by stockout censoring** |
| **Pooled MNAR-Recovered (`4,483,927`)** | **DoubleML PLR** | **`0.5494`** | **`[0.5446, 0.5542]`** | **`+5.65%`** | **Raw-vs-Recovered Delta: `+0.1049` (`+23.59%`)*** |
| **Planned Campaigns (`activity=1`, `1,702,772`) — Raw** | DoubleML PLR | `0.3844` | `[0.3788, 0.3900]` | `+3.92%` | Severe censoring during promo surges |
| **Planned Campaigns (`activity=1`, `1,702,772`) — MNAR** | **DoubleML PLR** | **`0.5619`** | **`[0.5563, 0.5676]`** | **`+5.78%`** | **`+46.18%` (`+0.1776`) upward shift*** |
| **Unplanned Clearance (`activity=0`, `2,781,155`) — Raw** | DoubleML PLR | `0.7129` | `[0.7032, 0.7227]` | `+7.39%` | Overstock/expiry clearance regime |
| **Unplanned Clearance (`activity=0`, `2,781,155`) — MNAR** | **DoubleML PLR** | **`0.6114`** | **`[0.6013, 0.6215]`** | **`+6.30%`** | *Moves opposite direction (`-14.25%`); unobserved freshness* |
| **Placebo Refutation (`200,000` permuted)** | DoubleML PLR | **`-0.0016`** | **`[-0.0100, +0.0067]`** | `-0.02%` | **`p = 0.703` (`0.0` in 95% CI → PASS)** |

> **Explicit Econometric Identification Caveats (Zero Overstatement):**
> 1. **Two-Stage MNAR Imputation Circularity (`*`):** Because Module 3's Gamma-Poisson MNAR prior incorporates a within-SKU discount slope ($\hat{\beta}_{\text{disc}} = 1.3569$) when imputing stocked-out hours, the `+23.59%` pooled and `+46.18%` planned deltas reflect a **combination of genuine censoring removal and two-stage imputation sensitivity** rather than a purely model-free causal jump. Notably, unplanned clearance (`activity_flag = 0`) moves in the *opposite* direction (`0.7129 → 0.6114`), confirming that MNAR imputation does not mechanically inflate every stratum, while our Layer 1 SCM simulator independently proves the attenuation mechanism (`0.7236` censored vs. `1.4188` true latent) with zero imputation model involved.
> 2. **Unclustered Panel Standard Errors:** Reported 95% CIs use DoubleML's cross-fitted i.i.d. orthogonal-score standard errors rather than two-way `(store_id, dt)` clustered bootstrap SEs; because store-SKU panels exhibit serial and store-level correlation, true uncertainty bands are wider than the `±0.005` i.i.d. CIs shown above (the point-estimate direction and Layer 1/placebo checks remain robust).
> 3. **Unobserved Perishable Freshness:** Batch expiry/aging data is absent from `FreshRetailNet-50K`, so unplanned clearance (`activity_flag = 0`) remains confounded by unobserved markdown-to-clear dynamics.

### 5.3 April 18–23 Southern China Rainstorm Quasi-Experiment: ASCM + CUPAC (`[Causal Estimate]`)

Full 18-city precipitation audit (`2024-04-18` to `2024-04-23`, following `21` clean pre-treatment days) confirmed **5 Southern subtropical cities** (`city_id` `{1, 7, 9, 2, 13}`, precip `19.25–26.72`, temp `24.6°C–25.8°C`) vs. **13 cool, dry donor cities** (`0.41–6.03` precip, `18.8°C–20.6°C`):

- **Donor-Pool Contamination Smoking Gun (`city_id = 2`):** Naively leaving rain-soaked `city_id = 2` (`21.36` precip) inside a 14-city donor pool caused Ridge ASCM to place **`61.75%` weight on `city_id = 2`**, erasing the estimated storm surge from **`+14.45%` down to `+3.01%`**!
- **Clean 13-City Dry Donor Pool (ASCM + CUPAC & Strictly Exogenous Calendar-Only Sensitivity):**
  - **Primary Weather-Free CUPAC (calendar + pre-storm promo predictors):** **`59.65%`** pre-storm variance reduction on MNAR demand (`70.40%` on raw sales) → Rainstorm ATT = **`+14.45%`** on `{1, 7, 9, 13}` (`+14.62%` across all 5 Southern storm cities `{1, 2, 7, 9, 13}`).
  - **Strictly Exogenous Calendar-Only CUPAC Sensitivity** (`city_id` + `dow` + `holiday_flag` ONLY — excluding storm-window `mean_discount_depth` & `activity_share` to eliminate any post-treatment covariate bias): **`54.88%`** variance reduction → MNAR ATT = **`+13.71%`** (`post/pre RMSPE = 2.146`); Raw POS **`66.94%`** variance reduction → Raw ATT = **`+6.77%`** (`post/pre RMSPE = 2.365`). Excluding promo covariates shifts the storm estimate by only `0.30–0.74 pp`!
  - **Stockout Censoring During the Storm:** On raw POS sales, ASCM + CUPAC measured **`+7.07%`** (`+6.77%` calendar-only) vs. **`+14.45%`** (`+13.71%` calendar-only) on MNAR demand—indicating roughly **half of the storm demand surge (`~7 pp`) was absorbed by intraday dark-store stockouts**.
  - **Randomization & In-Time Placebo Diagnostics (Full Transparency):** Treated Southern cities posted the **2nd-highest post/pre RMSPE ratio out of 14 cities** (`2.254` vs. donor median `1.510`, finite-sample permutation `p = 0.1429` with `1/14 = 0.0714` resolution floor). On the 5-day pre-storm in-time placebo (`2024-04-13..17`), the post/pre RMSPE ratio is `0.884` (`< 1.0`), **while the signed MNAR in-time placebo ATT is `-6.28%`** (`-0.0648` log points, roughly `43%` of the storm ATT magnitude in the opposite direction)—reminding reviewers that 21-day city-panel synthetic controls carry meaningful finite-sample pre-period noise!

## 6. Perishable Allocation Optimization & Risk Bands *(Module 5 — Completed)*

Executed end-to-end on local Windows CPU (`509.52s` total runtime including the full 6-point 348,700-row sensitivity sweep, `898` stores, `49,886` store-SKUs, and exact `16,384`-trial Sobol QMC, ZERO subsampling) via `src/omnichannel/optimization/pipeline.py`:

### 6.1 HiGHS MILP Multi-Store Perishable Allocation vs. Naive Proportional (`[Calibrated Simulation]`)
- **Cold-Chain Crate Economics (mirrored in Module 6 Power BI What-If sliders):** `unit_price = $18.00`, `40%` gross margin (`$7.20` margin, `$10.80` COGS), `15%` end-of-day salvage + `$0.60` disposal (`overage = $9.78`), `$1.80` stockout goodwill (`underage = $9.00`, Newsvendor critical fractile = `0.4792`), `pack_size = 1.0` whole crate, `fixed_drop_cost = $3.20` cold-chain tote drop, `85%` scarce DC supply cap.
- **Formulation & Solver Performance:** `K = 10` strictly positive, exact-mean-preserving LogNormal conformal decile scenarios using symmetric log-variance anchored to `mapie_pi90_hi / y_reconciled` (`mapie_pi90_lo` intentionally unused because left-clipped low-velocity intervals collapse `ln(pi90_lo / y_hat)`) + exact Newsvendor `k_crit` valid-inequality big-M tightening solved across all **`21,189` `(city_id, product_id, dt)` cohorts** in `78.29s` (**`99.63%` proven HiGHS Optimal**, `79` time-limit feasible, **`4` incumbent-dominance fallbacks** (`0.019%`), **`0` budget constraint violations**).

| 7-Day Out-of-Sample `eval` Metric (`348,700` Store-SKU-Days) | Naive Proportional Rule | SOTA HiGHS MILP (`highspy`) | Audited Delta |
| :--- | ---: | ---: | ---: |
| **Total Allocated Crates** | `381,450` | `351,004` | `-30,446` excess crates cut |
| **Cold-Chain Tote Dispatches** | `259,120` | **`221,542`** | **`-37,578` micro-drops avoided (`-14.5%`)** |
| **Realized Spoilage Rate (MNAR / Raw POS)** | `15.33%` / `24.09%` | **`13.83%` / `22.68%`** | **`+9,915.8` MNAR spoiled units saved** |
| **Realized 7-Day Margin — MNAR Demand (`[Calibrated Sim]`)** | `$671,239.98` | **`$703,694.01`** | **`+$32,454.03 (+4.83%)`** |
| **Realized 7-Day Margin — Raw POS Sales (`[Calibrated Sim]`)** | `$180,458.34` | **`$257,927.78`** | **`+$77,469.44 (+42.93%)`** |

#### Sensitivity Grid Across `(fixed_drop_cost, pack_size)` (All `348,700` Eval Store-SKU-Days, Zero Subsampling)

| Fixed Drop Cost | Pack Size | HiGHS Optimal % | Fallbacks | MILP Gain vs. Naive (MNAR) | MILP Gain vs. Naive (Raw POS) | Dispatches Avoided |
| :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| `$1.50` | `0.50` | `98.10%` | `232` | `-$17,580.88` (`-1.34%`) | `-$15,051.63` (`-1.76%`) | `7,752` |
| `$2.50` | `0.50` | `97.69%` | `259` | `-$10,197.24` (`-1.04%`) | `-$2,927.82` (`-0.56%`) | `22,679` |
| `$3.20` | `0.50` | `97.39%` | `241` | **`+$12,173.25` (`+1.63%`)** | **`+$27,075.76` (`+9.54%`)** | `46,077` |
| `$1.50` | `1.00` | `98.98%` | `146` | `-$4,056.67` (`-0.36%`) | **`+$10,661.79` (`+1.72%`)** | `13,103` |
| `$2.50` | `1.00` | `98.84%` | `137` | **`+$12,513.79` (`+1.47%`)** | **`+$43,532.74` (`+12.03%`)** | `25,572` |
| **`$3.20`** *(Baseline)* | **`1.00`** | **`99.63%`** | **`4`** | **`+$32,454.03` (`+4.83%`)** | **`+$77,469.44` (`+42.93%`)** | **`37,578`** |

*Operational takeaway:* The sensitivity grid honestly exposes the real-world phase transition—when drop friction is small (`$1.50`) or packs are fine-grained (`0.50`), `33%` store-SKU forecast noise makes simple Proportional hard to beat; once realistic urban cold-chain drop fees (`$2.50–$3.20`) and whole-case packs (`1.00`) bind, MILP's binary drop-pruning dominates on **both** MNAR and Raw POS demand!

### 6.2 Empirical Bayes Beta-Binomial Chronic Stockout Triage (`[Empirical Fact]`)
- **Store Grain (`898` stores, `0.35s`):** Fitted MMLE prior `Beta(108.16, 136.39)` (unrounded during posterior computation; fleet mean `44.23%`, effective sample size `244.55`). Shrinks small-sample outlier `store_id = 553` (`80 / 90 = 88.89%` Naive MLE) down by **`-32.65 pp`** to `56.24%` (`P(>55%) = 67.78%`), while confirming high-volume **`store_id = 36`** (`city_id = 9`, `1,967 / 3,420 = 57.51%` raw → `56.63%` EB, 95% CI `[55.02%, 58.23%]`, `P(>55%) = 97.64%`) as the **sole confirmed chronic store** at `95%` confidence. Out-of-sample `eval` weighted MSE improved **`+1.30%`** overall and **`+3.64%`** on sparse Q25 stores (`n <= 2,700`). *(Caveat: Beta-Binomial posterior CIs assume i.i.d. Bernoulli trials; serial evening carryover and cross-SKU store shocks make effective sample sizes smaller than raw `n_days`, so CIs are somewhat anti-conservative while point-shrinkage rankings remain empirically validated out-of-sample.)*
- **Store-SKU Grain (`49,886` pairs):** Fitted MMLE prior `Beta(5.20, 6.48)` (mean `44.51%`), identifying `1,820` confirmed chronic pairs (`> 65%` @ 95% prob) and improving untouched out-of-sample `eval` weighted MSE by **`+3.21%`** across `49,819` pairs (`0.065575` → `0.063473`).

### 6.3 16,384-Trial (`2^14`) Scrambled Sobol QMC Portfolio Risk & Convergence Proof (`[Calibrated Simulation]`)
- Evaluated correlated 18-city Student-t (`df = 6`) weekly demand shocks across zero-Jensen-bias `(city_id, fill_ratio_bin)` conformal strata using an exact power-of-2 Sobol digital net (`2^14 = 16,384` draws, zero truncation!) in `11.50s`:
  - **Downside Tail-Risk Protection:** HiGHS MILP lifts portfolio `VaR 95%` (`p05`) from `$834,642.36` → **`$906,864.40`** (`+$72,222`) and `CVaR 95%` (Expected Shortfall) from `$757,195.18` → **`$834,677.62`** (`+$77,482`), outperforming Naive Proportional in **`99.99%`** of correlated macro scenarios (comparing fixed pre-determined allocations under shared macro shocks).
  - **24-Replicate Variance Convergence Proof (`N = 128 .. 8,192`):** Scrambled Sobol QMC achieves **`315.98×` variance reduction** vs. Pseudo-Random MC at `N = 8,192` (`SE = $42.84` vs. `$761.42`; empirical log-log convergence slope **`0.669`** vs. **`0.488`** for PRNG).

## 7. Executive Semantic Layer & Red-Team Verification *(Module 6 — Completed)*

Executed end-to-end on local Windows CPU (`8.55s` pipeline runtime via `src/omnichannel/qa/pipeline.py`, zero mocked KPIs, zero hardcoded literals) with native **Power BI Desktop (`2.159`)**, **Tabular Editor 2 (`2.29.0`)**, and **DAX Studio (`3.6.2`)**:

### 7.1 Lean Kimball Star Schema & VertiPaq Memory Budget (`[Empirical Fact]` + `[Calibrated Simulation]`)
- Exported **12 lean Gold star-schema Parquet tables** (`5,825,707` total rows, excluding raw `116.4M` hourly arrays) directly from `data/warehouse/omnimarket.duckdb` using exact `INT64` micro-units and `INT16` basis-point discounts sorted by `(dt, city_id, product_id, store_id)`:
  - **On-Disk ZSTD Parquet:** `56.49 MB`
  - **Conservative Analytical VertiPaq In-Memory Estimate:** **`170.27 MB`** — **`51.4%` below the `< 350 MB` VertiPaq budget gate**! *(Analytical estimate from Parquet cardinalities & bit-widths; live Analysis Services DMV queries are provided as ready-to-run templates in `bi/dax/vertipaq_and_benchmark_queries.dax`.)*
  - **Exact Micro-Unit Conservation Drift (DuckDB → BI Parquet):** **`0` micro-units** (`4,648,888,590,000` exact).
- Compiled **25 Git-diffable TMDL files** (`bi/omnimarket.pbip` + `omnimarket.SemanticModel/definition/`, `20` semantic tables, `compatibilityLevel: 1567`, `sourceQueryCulture: en-US`, portable `<SET_LOCAL_DATA_ROOT>`) via **real Tabular Editor 2.29.0 CLI**, executing 3 C# governance/automation scripts (`bi/scripts/*.csx`), alongside a **populated 4-page PBIR v2.0.0 Light Executive dashboard (`bi/omnimarket.Report`, `39` visuals after removing the dead Page 2 `Evaluation Split` slicer in PR #20)** ready for interactive review in Power BI Desktop:
  - **Real Tabular Editor 2 Best Practice Analyzer (`bi/bpa/omnimarket_bpa_rules.json`):** **`0` total violations (`0` critical)** across all 8 custom rules.
  - **Strict Epistemic Hygiene:** `45/45` DAX measures (`36` core + `9` PR #16 helper measures, all synced in `build_pbip_model.py` as of PR #21 `182ec20`) cleanly separated across 4 display folders (`01_Empirical_Facts` `[9]` + `2` empirical SVGs = **`11` `[Empirical Fact]`**, including raw-POS & uncensored-eval WAPE/coverage and `USERELATIONSHIP`-enabled EB city filtering; `02_Causal_Estimates` **`[19]`**, including MNAR-target WAPE/MAPIE coverage and `REMOVEFILTERS` Storm Surge persistence; `03_Calibrated_Simulation_WhatIf` `[14]` + `1` sim SVG = **`15` `[Calibrated Simulation]`**), with `0` hardcoded constant KPIs.
  - **Executive Semantic Features:** `5` What-If Margin/Spoilage/Drop-Cost sliders (`0.05` step on Drop Cost & Goodwill so `$3.20` and `$1.80` defaults are directly selectable; pure VertiPaq Storage Engine `SUM` formulas that re-price the static pre-solved MILP allocation—not live HiGHS re-solving), `1` Calculation Group (`CG_TimeIntelligence`), `1` Field Parameter (`FP_ExecutiveKPI`), `3` `ISBLANK()`-guarded inline DAX `<svg>` micro-visuals (`ImageUrl`), Dynamic RLS (`Regional_City_Manager` via `USERPRINCIPALNAME()`), and ready-to-run DAX Studio templates (`bi/dax/vertipaq_and_benchmark_queries.dax`).

### 7.2 Layer 7 Red-Team QA: Hypothesis Property/Metamorphic Suite & 12-Gate Incident Triage
- **Hypothesis Property-Based & Metamorphic Red-Team Tests (`tests/test_mod06_redteam.py`):** Verified 5 mathematical invariants across randomized adversarial inputs—MNAR monotonicity & 0-stockout identity, KKT non-negative WLS sum conservation (`< 1e-7`), HiGHS MILP budget feasibility + metamorphic drop-cost monotonicity (`F_drop_hi > F_drop_lo` ⇒ `dispatches_hi <= dispatches_lo`), Empirical Bayes posterior bounds & shrinkage contraction, and production-stratified Sobol QMC coherent tail ordering (`CVaR95 <= VaR95 <= p50 <= p95`).
- **End-to-End 12-Gate Automated Incident Triage (`src/omnichannel/qa/incident_triage.py`):**

| Layer | SLA Gate | Audited Observation | Gate Status |
| :--- | :--- | :--- | :---: |
| **Layer 2 (Bronze)** | Exact Micro-Unit ADBC Conservation | `4,648,888.590000` (`0` drift, `420.8×` vs. `executemany`) | **PASS** |
| **Layers 3–4 (Warehouse)** | SQLMesh WAP Audits & Temporal Leakage | `38/38` audits passed; `0` static AST leaks (toy counterfactual in `pytest`) | **PASS** |
| **Layer 5A (Forecasting)** | Two-Tier Coherence & Mondrian MAPIE 90% PI | `3.64e-11` max coherence err; `89.33%` MNAR / `88.65%` Raw POS coverage | **PASS** |
| **Layer 1/5B (Causal ML)** | Simulator ATE Recovery & DoubleML Placebo | `ATE* = 1.4329` inside 95% CI; Placebo `p = 0.7033` | **PASS** |
| **Layer 5C (OR & Risk)** | HiGHS MILP Budget & Sobol Variance Reduction | `0` budget violations (`99.63%` Opt, `4` fallbacks); `316.0×` var reduction | **PASS** |
| **Layers 6–7 (BI & QA)** | VertiPaq Est., Real TE2 BPA & TMDL Audit | `170.27 MB < 350 MB`; `0` BPA violations; `36/36` tagged | **PASS** |

---

## 8. Executive Answers to Core Research Questions (RQ1–RQ4)

- **RQ1 (Stockout Attenuation Bias on Promo Elasticity):** **`[Causal Estimate]`** Open-hour stockouts (`44.27%` incidence, `86.83%` evening carryovers) systematically attenuate measured promotion elasticity. On all `4,483,927` clean training rows, 5-fold LightGBM `DoubleMLPLR` semi-elasticity rises from `0.4446` (raw POS) to **`0.5494`** (MNAR recovered) — a **`+23.59%` (`+0.1049`) delta** (combining genuine censoring removal with two-stage `b_disc` imputation sensitivity), independently corroborated on our Layer 1 SCM simulator (`0.7236` censored vs. `1.4188` latent recovering exact `ATE* = 1.4329`).
- **RQ2 (Planned Campaigns vs. Unplanned Clearance):** **`[Causal Estimate]`** Planned platform promotions (`activity_flag = 1`, `N = 1.70M`) show the steepest upward shift (`0.3844` raw → **`0.5619`** MNAR recovered, **`+46.18%`** delta), whereas unplanned markdowns (`activity_flag = 0`, `N = 2.78M`) move in the opposite direction (`0.7129` raw → `0.6114` MNAR recovered), highlighting overstock/expiry clearance dynamics and unobserved batch freshness as an explicit identification boundary.
- **RQ3 (Local 16 GB Reconciliation & Conformal Coverage):** **`[Empirical Fact]` + `[Causal Estimate]`** Two-Tier Reconciliation replaces an infeasible `23.5 GB` 54K-series dense covariance matrix with a **`151.5 MB`** Tier 1 `MinTrace(mint_shrink)` graph + `< 20 MB` Tier 2 KKT non-negative `wls_var` water-filling projection—achieving **`3.64e-11`** 7-level coherence, cutting Store-SKU WAPE from `39.57%` → **`32.99%`** vs. MNAR (`48.60%` → **`41.27%`** vs. Raw POS; `35.84%` on uncensored eval), and lifting 90% PI empirical coverage from `86.62%` (fair unscaled Naive Gaussian, width `1.934`) → **`89.33%`** (Mondrian MAPIE, narrower width `1.748`; `88.65%` vs. Raw POS; `91.71%` uncensored).
- **RQ4 (April 18–23 Southern Rainstorm Shock):** **`[Causal Estimate]`** Excluding rain-contaminated `city_id = 2` (`21.36` precip, which naively absorbed `61.75%` synthetic weight and erased the shock to `+3.01%`), Ridge ASCM + CUPAC (`59.65%` pre-storm variance reduction) estimates a **`+14.45%`** surge in instant grocery delivery demand during torrential rain (**`+13.71%`** under strictly exogenous calendar-only CUPAC)—while raw POS sales captured only **`+7.07%`** (`+6.77%` calendar-only), revealing that roughly **half of the storm surge was lost to intraday dark-store stockouts** (with transparent reporting of `p = 0.1429` finite-sample randomization inference and `-6.28%` MNAR in-time placebo noise).

### Operational Bottom Line (`[Calibrated Simulation]` + `[Empirical Fact]`)
Coupling Module 3's calibrated conformal intervals to native **HiGHS MILP** (`21,189` cohorts, `99.63%` proven Optimal, `4` fallbacks) lifts simulated 7-day cold-chain contribution margin at realistic drop-cost economics (`$3.20` drop, `1.0` pack) by **`+$32,454.03 (+4.83%)`** on MNAR demand (`$671,240` → `$703,694`) and **`+$77,469.44 (+42.93%)`** on Raw POS sales (`$180,458` → `$257,928`), avoids **`37,578`** loss-making micro-drops, saves **`+9,915.8`** spoiled units, and raises `VaR 95%` downside protection by **`+$72,222`** across `16,384` (`2^14`) correlated 18-city Sobol QMC trials (`316.0×` lower estimator variance than PRNG), while Empirical Bayes Beta-Binomial triage improves out-of-sample store-SKU MSE by **`+3.21%`**.

---

## 9. Full Local Reproducibility Commands (Zero Cloud Cost)

```powershell
uv sync --group dev
uv run python -m omnichannel.data.download_freshretail
uv run python -m omnichannel.data.audit_raw_freshretail
uv run python -m omnichannel.bronze.pipeline
uv run python -m omnichannel.warehouse.pipeline
uv run python -m omnichannel.forecasting.pipeline
uv run python -m omnichannel.causal.pipeline
uv run python -m omnichannel.optimization.pipeline
uv run python -m omnichannel.qa.pipeline
uv run ruff check src tests warehouse/config.py
uv run python -m omnichannel.warehouse.sql_lint
uv run pytest
```

---

## 10. Pillar 2 Summary — Last-Mile Fulfillment Economics (`Cainiao-AI/LaDe`, `P2-M0`–`P2-M5`)

Executed 100% locally on Windows CPU over **`10,650,808` real delivery & pickup orders** (`4,514,661` `LaDe-D` + `6,136,147` `LaDe-P`), **`531,280` 5-city OSM road segments**, and **`51,122,257` independent 20s courier GPS trajectory pings** (`2.52 GB` SHA-256 pinned in `manifests/lade_10m.sha256.json`):

- **`[Empirical Fact]` Privacy-Preserving Bronze & Geospatial Warehouse (`P2-M1`–`P2-M2`):** Enforced exact `INT64` conservation (`10,650,805` clean + `3` quarantined inverted timestamps), `19,679` per-courier AES-256-GCM DEKs (`O(1)` crypto-shredding, `0` plaintext GPS in Bronze), on-disk SHA-256 Merkle verification, `94.74%` H3+Hilbert spatial row-group pruning (`42%` smaller ZSTD vs. Lexicographic), `97.77%` order-weighted 5-city OSM road coverage, `08:00–20:00` 7-day dwell math (`171.15m` vs. `206.54m` naive; `51,820` off-hours-only orders preserved; `34.68%` weekend/holiday volume proving Mon–Fri stripping fails), and independent `51.12M`-ping kinematics (`57.77%` stationary dwell + `22.44%` slow walk vs. `19.80%` active transit at `16.37 km/h`).
- **`[Empirical Fact]` Zero-Leakage ETA Ablation, Mondrian CQR & 4D R-Vine (`P2-M3`):** On `2,222,686` held-out October orders (`Train 0501–0831` / `Cal 0901–0930` / `Test 1001–1031`), strictly causal H3 congestion, AOI history, and `O(N log N)` courier backlog lifted MAE by **`+5.29%`** (`122.14m → 115.68m`, `-15.1%` MedAE; static OSM roads nudged RMSE `264.17 → 263.99m` with `-0.70%` MAE tradeoff). **30-stratum Mondrian CQR** achieved **`89.76%`** global coverage, `0%` negative bounds, and best **`Global Winkler Score (5-City)` `705.16`** (`-23.6%` vs. Global MAPIE `922.53`, `-20.5%` vs. Fair Gaussian `886.91`, `-10.9%` vs. Fair LogNormal `791.75`). Across `624,538` active H3-hours, 4D R-Vine beat Fair Gaussian by **`+756.35` OOT Log-Likelihood** while exposing the global-BIC bulk (`BB8 rot=180`) vs. upper-tail tradeoff (`−80.79%` `q95` 3-way tail bias vs. `−24.62%` Gaussian).
- **`[Calibrated Simulation]` + `[Empirical Fact]` Erlang-X MILP Staffing & Unrounded Empirical Bayes (`P2-M4`):** Solved **`5,418 / 5,418`** HiGHS MILP instances (`100%` Optimal, `0` fallbacks) across `301` operational hubs × 6-point `(wage, penalty)` grid scored strictly Out-of-Time on `1,851,659` October daytime orders: beats PSA Erlang-C at `6/6` grid points (`+1.58%` to `+8.88%`) and saves **`+$1,806,804 (+13.89%)`** vs. Flat Erlang-C (which crashes to `51.57%` SLA) and **`+$398,432 (+3.44%)`** vs. PSA at base case (`$8/h`, `$10/breach`; note PSA hits higher raw SLA `77.46%` vs. `74.47%` Erlang-X by spending more on labor, and Flat beats Erlang-X at `$8/$5` by `−3.54%`). Unrounded `float64` Beta-Binomial MMLE improved OOT unweighted MSE by **`+19.29%`** (Couriers, `+23.73%` low-vol) and **`+12.55%`** (H3 Res-8, `+17.35%` low-vol).
- **`[Empirical Fact]` Isolated PBIP/TMDL Control Tower & Red-Team QA (`P2-M5`):** `bi/omnimarket_fulfillment/` (`86.96 MB` est. VertiPaq `< 350 MB`, `0` INT64 drift, `21` TMDL files, `38` epistemically tagged DAX measures, `37` visuals across 4 populated PBIR v2.0.0 pages, `3` `* Display` cols, `3` `ISBLANK`-guarded `<svg>` micro-visuals, What-If static re-pricing dropdowns, `Global Winkler Score (5-City)` relabel, Dynamic RLS, Tabular Editor `2.29.0` BPA `0` violations, Hypothesis metamorphic tests, and **`10/10` Pillar 2 SLA gates green**).

---

## 11. Pillar 3 Summary — Marketplace Forensics, Bitemporal Ledger & Multi-Touch ROAS (`mercari-us/merrec` + `Criteo Attribution`, `P3-M0`–`P3-M5`)

Executed 100% locally on Windows CPU under `4GB` DuckDB RAM cap across **`52,312,540` clean Bronze events** (`35,844,513` clean in-stratum rows across an unbiased 6-month 3-stratum longitudinal `merrec` cohort [`Early [0,550K]`, `Mid [29.00M,29.55M]`, `Late [56.50M,57.05M]`, `76` gap-free shards = `5.92 GB`, `45.34M` raw, `9.50M` shard-edge trims logged verbatim] + **`16,468,027` 100% full `Criteo` impressions** [`653.02 MB`]):

- **`[Empirical Fact]` Raw Reconnaissance & Streaming Bronze (`P3-M0`–`P3-M1`):** Caught local out-of-order BigQuery Parquet filenames (fixed via gap-free interval-covering resolver), proved `Late` stratum GMV (`$615.3K`) is `+50%` higher than `Early` (`$410.6K`), discovered `0` raw `item_id` price changes (static item snapshot → bitemporal `ASOF JOIN` anchored on real `product_id` market-price curves + 5% deterministic 3–14d late-restatement replay), compressed `6.57 GB` raw → `2.10 GB` ZSTD Bronze (`3.1x` smaller, `0` cent/row drift), verified SHA-256 Binary Merkle tree (`8` leaves) + Delta Lake 3.x (`engine="datafusion"` DVs/CDF on Linux CI), and achieved **`98.57%` row-group pruning** (`8.45 ms`, **`5.89x` faster**, `-63.9%` smaller vs. Unsorted Snappy) via `(product_id, stime)` composite sorting.
- **`[Empirical Fact]` + `[Calibrated Simulation]` Bitemporal `ASOF JOIN` & ASC 606 Double-Entry Ledger (`P3-M2`):** Isolated `warehouse_marketplace/` SQLMesh VDE (`dev` → zero-copy `prod`, `10` models, `3` blocking audits, `0` SQLFluff violations, `0` AST leakage). Bitemporal `ASOF JOIN` exposed **`91.80%` (`28,907/31,490`)** order benchmark drift (`$532,669.97` abs drift) under Naive Latest-Price Join. ASC 606 / IFRS 15 Double-Entry Settlement Ledger (`162,480` entries, `$1,659,583.78` Debits == Credits, **`0`-cent imbalance**) posted **`292` real `$1–$5` Seller-paid-shipping negative payouts honestly to `seller_receivable`** (`$656.03` gross / `$644.80` net, zero clamping), absorbed **`$1,547.10`** non-refundable payment processing fees on `1,006` 3% refunds, and recognized **`$140,518.04`** net agent commission revenue.
- **`[Empirical Fact]` + `[Calibrated Simulation]` MinHash LSH, Splink 5.0 EM, 8-Core Hawkes MLE, Benford & Motifs (`P3-M3`):** 64-perm MinHash LSH indexed all `225,106` real high-intent listings in `18.12s` (`1,842.6x` faster than `9.3`h $O(N^2)$), catching **`+48,779` additional items** (`36.14%` vs. `14.47%` exact) & `325,416` non-exact near-dup pairs. Splink 5.0 EM compressed `31,392` `buy_comp` items (`30,139` exact) → **`23,089` canonical clusters** (`26.45%` compression) and achieved **`0.9565` F1** (`0.0229` Brier) vs. `0.9021` Levenshtein / `0.3292` Exact on `2,000` fragmented records. Exact 8-core Ogata Hawkes MLE (`3,354` `>=2K`-event users / `14.95M` events in `31.53s`; synthetic rate-matched AUC **`1.000`** vs. `0.447` Poisson) isolated **`85` (`2.53%`)** extreme burst accounts (`15.29%` buyer rate vs. `19.33%` steady, sparing `3,269` power-shoppers). Nigrini First-Two-Digits & Summation Benford exposed C2C `$10/$100` psychological pricing (`4.63%` bin `10` spike), while real 1h bipartite graph mining uncovered `85` hot items & `15` $C_4$ co-targeting motifs.
- **`[Causal Estimate]` + `[Calibrated Simulation]` Continuous-Time Absorbing Markov & Exact $2^{10}$ Shapley-Owen (`P3-M4`):** Full `16,468,027`-row Criteo (`3.08s`, strict Day 21 split: `230,048` leak-free Train convs, `87,705` right-censored excluded, `150,840` OOT convs; **anonymized `cat9` channel hashes**). CTMC (`expm(Q*tau)`, `Q_err=6.94e-17`) revealed dramatic horizon dynamics on fast-converting `CH_01` (`68.90%` @ `24h` → `59.66%` @ `72h` [`17.33 pp` vs. Last-Click] → `48.95%` @ `168h` → `37.12%` timeless DTMC), while Exact $2^{10}$ Shapley (`47.37%`) & Owen (`47.52%`, `3` unions, eff err `0.0`) led OOT `±30%` concave (`gamma=0.80`) budget reallocation (tightly bunched: First-Click **`+11.21%`** slightly edges Owen `+11.20%`, CTMC 72h `+11.18%`, Last-Click `+11.15%`, and DTMC `+11.10%`). At `$50` AOV (`[Calibrated Simulation]`), PR #20's `alloc_cost_usd` ROAS yields **`125.09x`** Core Inventory, `89.24x` Mid Funnel, `40.53x` Long Tail, and **`75.42x`** unfiltered portfolio.
- **`[Empirical Fact]` Isolated PBIP/TMDL Control Tower & Red-Team QA (`P3-M5`):** `bi/omnimarket_marketplace/` (`6.31 MB` est. VertiPaq `< 350 MB`, `0` INT64 cent drift, `21` TMDL files, `44` tagged DAX measures [`41` in `_Measures` + `3` param measures], `37` visuals across 4 populated PBIR v2.0.0 pages, `6` `* Display` cols, `3` `ISBLANK`-guarded `<svg>` visuals incl. `ISINSCOPE`/`HASONEVALUE` neutral account pills + `0c` total badge, 3 What-If dropdowns, Dynamic RLS, Tabular Editor `2.29.0` BPA **`0` violations**, Hypothesis metamorphic suite & **`10/10` Pillar 3 SLA gates green**). *(Anonymization note: Pillar 1 uses anonymized `City 00–17` / `Category 00–31`, Pillar 3 Criteo uses `cat9` hashes; only Pillar 2 has real city names.)*
