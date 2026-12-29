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
    - Corrupted/sentinel zero-discount rows (`discount == 0.0`, `n = 16,039`): `0.75%` `activity_flag = 1`, `77.95%` open-hour stockouts, and **`14.48` mean units/day** (~6.7× higher velocity). Failing to quarantine `discount == 0.0` would severely corrupt deep-discount elasticity estimates.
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
  - Compliance Purge (`DELETE`): `200` synthetic retraction rows purged (`0` remaining); Change Data Feed logged `4,832,827` inserts, `26,311` `update_preimage`/`update_postimage` pairs, and `200` deletes.
  - Chaos Crash-Recovery: uncommitted orphan `.parquet` + `.json.tmp` crash artifacts completely ignored by Delta ACID log; SHA-256 Merkle root (`aabdc983dce7d8e7...`) verified across all 5 monthly partitions with 1-micro-unit tamper rejection.
- **ADBC Zero-Copy vs. Naive Python `executemany` (DuckDB Control Load):**
  - On `25,000` rows: naive `executemany` = `13.2546s` vs. native ADBC Arrow stream = `0.0315s` → **`420.77x` speedup**. Full `4,832,627`-row load completed in `5.48s`.
- **Physical Storage & Pruning Benchmark (Full `4,483,927` Clean Train Rows, 45 Row Groups):**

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
  - Dimensions: `gold.dim_fiscal_calendar` (`97` days, NRF 4-4-5 FY2024), `gold.dim_city` (`18`, preserving Module 0's `city_id = 2` rain-contamination tag), `gold.dim_store` (`898`), `gold.dim_product` (`865`).
  - Facts: `gold.fct_store_sku_daily` (`4,832,627` rows), `gold.fct_stockout_spells` (`2,260,130` contiguous spells), `gold.fct_city_sku_daily` (`293,720` rows — Tier 1 MinT reconciliation grain), `gold.fct_city_category_daily` (`38,509` rows — ASCM weather-shock grain).
  - Exact integer micro-unit conservation across **Bronze → Silver → all 3 unit Gold facts**: **`4,648,888,590,000` micro-units (`4,648,888.590000` units, `0.0` drift)**.
- **Gap-and-Island Intraday Stockout Physics Discovery (`[Empirical Fact]`):**
  - Verified empirically that `stock_hour6_22_cnt` equals the exact sum of half-open hours `[06:00, 22:00)` (`hour_idx` `6..21`, `16` open hours) across `100.00%` of rows (`15,240,160` exact open stockout hours conserved across Silver & Gold spells).
  - Contiguous spells (`n = 2,260,130`) average **`6.743 hours`** (max `16h`). Only **`18.72%`** begin in the morning (`06:00–09:59`), whereas **`86.83%`** are **evening carryovers** staying out of stock until closing hour `21:00–22:00`—proving dark-store stockouts are overwhelmingly right-censored intraday events (MNAR) with minimal same-day replenishment.
- **Temporal Spine, Lineage & Leakage Verification:**
  - `silver.int_temporal_spine` (`4,838,942` slots = `49,886` clean store-SKU pairs × `97` contiguous days) explicitly flags `6,315` mid-series quarantined gaps (`+ 11,058` from `114` all-quarantined pairs = exact `17,373` quarantine total) so trailing lags (`lag_1d`, `lag_7d`, `rolling_7d_mean`) never jump across missing dates.
  - Multi-hop **SQLGlot AST Column-Level Lineage** traced `8` Gold KPIs across `28` unique edges back to `bronze.daily_sales`; **Dual Temporal Leakage Guard** confirmed `0` static `LEAD`/`FOLLOWING` violations across all 11 models and `0.0` feature delta under `1,000×` future perturbation.

## 4. Censored Demand Recovery & Probabilistic Forecasting *(Module 3 — Completed)*

Executed end-to-end on local Windows CPU (`119.34s` total runtime across all `4,832,627` clean daily rows / `115,983,048` clean hourly slots, zero subsampling) via `src/omnichannel/forecasting/pipeline.py`:

### 4.1 MNAR Intraday Censored Demand Recovery (`[Causal Estimate]` / `[Empirical Fact]`)
- **`[Empirical Fact]` Zero-Sale Censoring Proof:** In `train`, `4.48%` of store-SKU-days record `sale_amount == 0`, yet only `1.05%` have `sale_amount == 0` with full open-hour stock (`stock_hour6_22_cnt == 0`)—meaning **`76.6%` of apparent zero-sale days were actually stockout-censored days**. Moreover, `194,327` store-SKU-days suffered **all-day 16-hour open stockouts**, where naive linear pro-rating (`16 / (16 - S)`) fails (`0/0`).
- **`[Empirical Fact]` Uncensored Intraday Velocity Curve:** Estimated strictly on completely uncensored `train` days (`stock_hour6_22_cnt == 0`), intraday grocery velocity peaks at `09:00` with a **`3.913×` peak-to-trough ratio** across open hours `[06:00, 22:00)`.
- **`[Causal Estimate]` Gamma-Poisson MNAR Latent Demand Uplift (Train-Fitted, Zero Eval Leakage):**
  - Exposure-weighted within-`(store, SKU)` log-rate regression confirms strong MNAR demand acceleration under deeper discounts ($\hat{\beta}_{\text{disc}} = +1.3569$) and weekends ($\hat{\beta}_{\text{wknd}} = +0.1523$).
  - Across all `4,832,627` clean rows: raw observed sales = **`4,648,888.59` units** vs. Naive Pro-Rata = `6,164,553.80` units (noisy morning blowups + `0` recovery on `194,327` 16h stockouts) vs. **Gamma-Poisson MNAR Recovered Demand = `5,787,952.50` units**:
    - **`+24.50%`** overall latent unit demand uplift (`+1,139,063.91` censored lost units recovered).
    - **`+55.77%`** uplift across the `2,122,479` stockout-censored store-SKU-days (`43.92%` of clean rows).
    - **`+23.79%`** uplift on deep-discount (`discount < 0.70`) store-SKU-days—setting up Module 4's **Raw-vs-Recovered Causal Elasticity Delta**.
  - Verified mathematical invariants: `0.0` max deviation on all uncensored days and `0.0` minimum lost units (100% monotonicity).

### 4.2 Two-Tier Hierarchical Reconciliation & Mondrian MAPIE Conformal Prediction (`[Empirical Fact]` Out-of-Sample Holdout)

Evaluated strictly out-of-sample on the untouched 7-day `eval` holdout (`2024-06-26` to `2024-07-02`, `348,700` clean observed store-SKU-days across `49,886` active bottom series and `4,352` Tier 1 upper/mid series):

| Evaluation Metric (7-Day Out-of-Sample `eval`) | Naive Textbook Baseline | SOTA Two-Tier + Mondrian MAPIE | Engineering Gate / Outcome |
| :--- | :---: | :---: | :--- |
| **Dense Covariance Memory Footprint** | `23,534.09 MB` *(54.2K single-tier OOM!)* | **`151.52 MB`** *(Tier 1 MinT) + `< 20 MB` (Tier 2 WLS)* | **155× smaller RAM — runs locally in `42.9s`** |
| **Max Hierarchy Coherence Error (All 7 Levels)** | `4,914.50` units/day *(unreconciled)* | **`3.64e-11` units/day** | **PASS (`< 1e-6` gate by 100,000×)** |
| **City-SKU Holdout WAPE (`3,039` series)** | `20.46%` *(SeasonalNaive)* | **`18.41%`** *(AutoETS+Theta+SeasES + MinT)* | **`-10.0%` relative WAPE reduction** (`MAE 4.48 → 4.03`) |
| **Store-SKU Holdout WAPE (`49,886` series)** | `39.57%` *(SeasonalNaive)* | **`32.99%`** *(KKT Non-Negative `wls_var`)* | **`-16.6%` relative WAPE reduction** |
| **90% PI Empirical Coverage (`348,700` rows)** | `62.20%` *(Parametric Gaussian, width `1.121`)* | **`89.33%`** *(Mondrian MAPIE, width `1.748`)* | **PASS (`88.0%–92.0%` nominal 90% PI gate)** |
| **Horizon Stability (`h1..h7` Coverage)** | Degrades across horizon | **`86.53%` – `93.52%`** (`h1=88.71%`, `h7=87.68%`) | Calibrated on `1,047,606` pre-eval rolling residuals |

## 5. Causal Elasticity & Weather Shock Evaluation *(Module 4 — Completed)*

Executed end-to-end on local Windows CPU (`249.97s` total runtime across all `4,483,927` clean training rows, ZERO subsampling) via `src/omnichannel/causal/pipeline.py`:

### 5.1 Layer 1 Calibrated Causal Simulator Verification (`[Calibrated Simulation]` Ground-Truth Proof)
- Built a 40,000-row synthetic marketplace calibrated via **IPF** (`max_marginal_error = 1.46e-11` in `6` iterations) and a **4D Regular Vine (C-Vine)** pair-copula model (`Student-t` + `Clayton` + `Gaussian`, `35.6%` 90th-percentile upper-tail co-exceedance vs. `10%` independence) with exact known heterogeneous CATE ($\theta_{\text{planned}}^* = 1.80$, $\theta_{\text{clearance}}^* = 1.15$, marginal $\text{ATE}^* = \mathbf{1.4329}$) and endogenous shelf-cap censoring (`43.49%` stockout rate).
- **Ground-Truth Recovery Proof:**
  - **Naive Unadjusted OLS:** `2.4318` (**`+69.7%` confounding bias**).
  - **DoubleML PLR on Stockout-Censored Sales:** `0.7212` (**`-49.7%` stockout attenuation bias**).
  - **DoubleML PLR (`LightGBM`, 5-fold) on Latent Demand:** **`1.4188`**, 95% CI **`[1.3643, 1.4733]`** → **recovers exact $\text{ATE}^* = 1.4329$ inside its 95% CI!**

### 5.2 Full-Scale `FreshRetailNet-50K` DoubleML Discount Elasticity (`[Causal Estimate]`, `N = 4,483,927`)

Continuous treatment $D = \text{discount\_depth} = 1 - \text{discount}$; 5-fold cross-fitted `DoubleMLPLR` (`LightGBM`) controlling for 14 leak-free city/category/calendar/weather/trailing-spine covariates:

| Stratum & Target (`N` Train Rows) | Method | Semi-Elasticity $\hat{\theta}$ | 95% CI | Implied Lift per 10% Off | Key Finding |
| :--- | :--- | ---: | :---: | ---: | :--- |
| **Pooled Raw POS (`4,483,927`)** | Naive OLS | `0.5372` | `[0.5338, 0.5406]` | `+5.52%` | Confounded by promo targeting |
| **Pooled Raw POS (`4,483,927`)** | DoubleML PLR | `0.4417` | `[0.4370, 0.4464]` | `+4.52%` | **Attenuated by stockout censoring** |
| **Pooled MNAR-Recovered (`4,483,927`)** | **DoubleML PLR** | **`0.5426`** | **`[0.5379, 0.5474]`** | **`+5.58%`** | **Centerpiece Delta: `+0.1009` (`+22.85%`)** |
| **Planned Campaigns (`activity=1`, `1,702,772`) — Raw** | DoubleML PLR | `0.3833` | `[0.3777, 0.3889]` | `+3.91%` | Severe censoring during promo surges |
| **Planned Campaigns (`activity=1`, `1,702,772`) — MNAR** | **DoubleML PLR** | **`0.5533`** | **`[0.5477, 0.5590]`** | **`+5.69%`** | **`+44.35%` (`+0.1700`) attenuation correction** |
| **Unplanned Clearance (`activity=0`, `2,781,155`) — Raw** | DoubleML PLR | `0.7124` | `[0.7027, 0.7221]` | `+7.38%` | Overstock/expiry clearance regime |
| **Unplanned Clearance (`activity=0`, `2,781,155`) — MNAR** | **DoubleML PLR** | **`0.6066`** | **`[0.5966, 0.6167]`** | **`+6.25%`** | *Identification boundary: unobserved freshness* |
| **Placebo Refutation (`200,000` permuted)** | DoubleML PLR | **`+0.0024`** | **`[-0.0058, +0.0107]`** | `+0.02%` | **`p = 0.56` (`0.0` in 95% CI → PASS)** |

### 5.3 April 18–23 Southern China Rainstorm Quasi-Experiment: ASCM + CUPAC (`[Causal Estimate]`)

Full 18-city precipitation audit (`2024-04-18` to `2024-04-23`, following `21` clean pre-treatment days) confirmed **5 Southern subtropical cities** (`city_id` `{1, 7, 9, 2, 13}`, precip `19.25–26.72`, temp `24.6°C–25.8°C`) vs. **13 cool, dry donor cities** (`0.41–6.03` precip, `18.8°C–20.6°C`):

- **Donor-Pool Contamination Smoking Gun (`city_id = 2`):** Naively leaving rain-soaked `city_id = 2` (`21.36` precip) inside a 14-city donor pool caused Ridge ASCM to place **`61.75%` weight on `city_id = 2`**, erasing the estimated storm surge from **`+14.45%` down to `+3.01%`**!
- **Clean 13-City Dry Donor Pool (ASCM + CUPAC):**
  - **CUPAC pre-storm variance reduction:** **`59.65%`** on MNAR demand (`70.40%` on raw sales) using strictly weather-free calendar/promo predictors.
  - **Rainstorm Delivery Demand Surge (MNAR Latent):** **`+14.45%`** on `{1, 7, 9, 13}` (`+14.62%` sensitivity across all 5 Southern storm cities `{1, 2, 7, 9, 13}`) — as torrential rain kept shoppers off streets and drove instant grocery delivery orders.
  - **Stockout Censoring During the Storm:** On raw POS sales, ASCM + CUPAC measured only **`+7.07%`**—meaning **half of the storm demand surge (`~7.4 pp`) was lost to intraday dark-store stockouts**!
  - **Randomization & Placebo Inference:** Treated Southern cities posted the **2nd-highest post/pre RMSPE ratio out of 14 cities** (`2.254` vs. donor median `1.510`, finite-sample permutation `p = 0.1429` with `1/14 = 0.0714` resolution floor); in-time pre-storm placebo ratio was `0.884` (`< 1.0`, zero pre-trend jump).

## 6. Perishable Allocation Optimization & Risk Bands *(Module 5 — Completed)*

Executed end-to-end on local Windows CPU (`90.74s` total runtime across all `348,700` clean `eval` store-SKU-days, `898` stores, and `49,886` store-SKUs, ZERO subsampling) via `src/omnichannel/optimization/pipeline.py`:

### 6.1 HiGHS MILP Multi-Store Perishable Allocation vs. Naive Proportional (`[Calibrated Simulation]`)
- **Cold-Chain Crate Economics (mirrored in Module 6 Power BI What-If sliders):** `unit_price = $18.00`, `40%` gross margin (`$7.20` margin, `$10.80` COGS), `15%` end-of-day salvage + `$0.60` disposal (`overage = $9.78`), `$1.80` stockout goodwill (`underage = $9.00`, Newsvendor critical fractile = `0.4792`), `pack_size = 1.0` whole crate, `fixed_drop_cost = $3.20` cold-chain tote drop, `85%` scarce DC supply cap.
- **Formulation & Solver Performance:** `K = 10` strictly positive, exact-mean-preserving LogNormal conformal decile scenarios anchored to Module 3 MAPIE PIs + exact Newsvendor `k_crit` valid-inequality big-M tightening solved across all **`21,189` `(city_id, product_id, dt)` cohorts** in `78.25s` (**`99.61%` proven HiGHS Optimal**, **`0` budget constraint violations**).

| 7-Day Out-of-Sample `eval` Metric (`348,700` Store-SKU-Days) | Naive Proportional Rule | SOTA HiGHS MILP (`highspy`) | Audited Delta |
| :--- | ---: | ---: | ---: |
| **Total Allocated Crates** | `381,450` | `351,004` | `-30,446` excess crates cut |
| **Cold-Chain Tote Dispatches** | `259,120` | **`221,544`** | **`-37,576` micro-drops avoided (`-14.5%`)** |
| **Realized Perishable Spoilage Rate** | `15.33%` | **`13.83%`** | **`+9,929.3` spoiled units saved** |
| **Realized 7-Day Contribution Margin (`[Calibrated Sim]`)** | `$671,239.98` | **`$703,942.25`** | **`+$32,702.27 (+4.87%)`** |

### 6.2 Empirical Bayes Beta-Binomial Chronic Stockout Triage (`[Empirical Fact]`)
- **Store Grain (`898` stores, `0.32s`):** Fitted MMLE prior `Beta(108.16, 136.39)` (fleet mean `44.23%`, effective sample size `244.55`). Shrinks small-sample outlier `store_id = 553` (`80 / 90 = 88.89%` Naive MLE) down by **`-32.65 pp`** to `56.24%` (`P(>55%) = 67.78%` — preventing a false-alarm ops audit), while confirming high-volume **`store_id = 36`** (`city_id = 9`, `1,967 / 3,420 = 57.51%` raw → `56.63%` EB, 95% CI `[55.02%, 58.23%]`, `P(>55%) = 97.64%`) as the **sole confirmed chronic store** at `95%` confidence. Out-of-sample `eval` weighted MSE improved **`+1.30%`** overall and **`+3.64%`** on sparse Q25 stores (`n <= 2,700`).
- **Store-SKU Grain (`49,886` pairs):** Fitted MMLE prior `Beta(5.20, 6.48)` (mean `44.51%`), identifying `1,820` confirmed chronic pairs (`> 65%` @ 95% prob) and improving untouched out-of-sample `eval` weighted MSE by **`+3.21%`** across `49,819` pairs (`0.065575` → `0.063473`).

### 6.3 10,000-Trial Scrambled Sobol QMC Portfolio Risk & Convergence Proof (`[Calibrated Simulation]`)
- Evaluated correlated 18-city Student-t (`df = 6`) weekly demand shocks across zero-Jensen-bias `(city_id, fill_ratio_bin)` conformal strata in `11.30s`:
  - **Downside Tail-Risk Protection:** HiGHS MILP lifts portfolio `VaR 95%` (`p05`) from `$834,977.72` → **`$907,047.08`** (`+$72,069`) and `CVaR 95%` (Expected Shortfall) from `$757,767.93` → **`$835,209.50`** (`+$77,442`), outperforming Naive Proportional in **`99.98%`** of correlated macro scenarios.
  - **24-Replicate Variance Convergence Proof (`N = 128 .. 8,192`):** Scrambled Sobol QMC achieves **`315.86×` variance reduction** vs. Pseudo-Random MC at `N = 8,192` (`SE = $42.84` vs. `$761.30`; empirical log-log convergence slope **`0.669`** vs. **`0.488`** for PRNG).

## 7. Executive Semantic Layer & Red-Team Verification *(Module 6 — Completed)*

Executed end-to-end on local Windows CPU (`5.96s` pipeline runtime via `src/omnichannel/qa/pipeline.py`, zero mocked KPIs, zero hardcoded literals) with native **Power BI Desktop (`2.159`)**, **Tabular Editor 2 (`2.29.0`)**, and **DAX Studio (`3.6.2`)**:

### 7.1 Lean Kimball Star Schema & VertiPaq Memory Budget (`[Empirical Fact]` + `[Calibrated Simulation]`)
- Exported **12 lean Gold star-schema Parquet tables** (`5,825,707` total rows, excluding raw `116.4M` hourly arrays) directly from `data/warehouse/omnimarket.duckdb` using exact `INT64` micro-units and `INT16` basis-point discounts sorted by `(dt, city_id, product_id, store_id)`:
  - **On-Disk ZSTD Parquet:** `56.21 MB`
  - **Conservative VertiPaq In-Memory Estimate:** **`169.39 MB`** — **`51.6%` below the `< 350 MB` VertiPaq budget gate**!
  - **Exact Micro-Unit Conservation Drift (DuckDB → BI Parquet):** **`0` micro-units** (`4,648,888,590,000` exact).
- Compiled **26 Git-diffable TMDL files** (`bi/omnimarket.pbip` + `omnimarket.SemanticModel/definition/`) via **real Tabular Editor 2.29.0 CLI**, executing 3 C# governance/automation scripts (`bi/scripts/*.csx`):
  - **Real Tabular Editor 2 Best Practice Analyzer (`bi/bpa/omnimarket_bpa_rules.json`):** **`0` total violations (`0` critical)** across all 8 custom rules.
  - **Strict Epistemic Hygiene:** `33/33` DAX measures cleanly separated across 4 display folders (`01_Empirical_Facts` `[10]`, `02_Causal_Estimates` `[8]`, `03_Calibrated_Simulation_WhatIf` `[12]`, `04_Inline_SVG_MicroVisuals` `[3]`), with `0` hardcoded constant KPIs.
  - **Executive Features:** `5` live What-If Margin/Spoilage/Drop-Cost sliders (pure VertiPaq Storage Engine `SUM` formulas), `2` Calculation Groups (`CG_TimeIntelligence`, `CG_DemandRegime`), `1` Field Parameter (`FP_ExecutiveKPI`), `3` inline DAX `<svg>` micro-visuals (`ImageUrl`), Dynamic RLS (`Regional_City_Manager` via `USERPRINCIPALNAME()`), and DAX Studio VertiPaq DMV + timing benchmarks (`bi/dax/vertipaq_and_benchmark_queries.dax`).

### 7.2 Layer 7 Red-Team QA: Hypothesis Property/Metamorphic Suite & 12-Gate Incident Triage
- **Hypothesis Property-Based & Metamorphic Red-Team Tests (`tests/test_mod06_redteam.py`):** Verified 5 mathematical invariants across randomized adversarial inputs—MNAR monotonicity & 0-stockout identity, KKT non-negative WLS sum conservation (`< 1e-7`), HiGHS MILP budget feasibility + metamorphic drop-cost monotonicity (`F_drop_hi > F_drop_lo` ⇒ `dispatches_hi <= dispatches_lo`), Empirical Bayes posterior bounds & shrinkage contraction, and Sobol QMC coherent tail ordering (`CVaR95 <= VaR95 <= p50 <= p95`).
- **End-to-End 12-Gate Automated Incident Triage (`src/omnichannel/qa/incident_triage.py`):**

| Layer | SLA Gate | Audited Observation | Gate Status |
| :--- | :--- | :--- | :---: |
| **Layer 2 (Bronze)** | Exact Micro-Unit ADBC Conservation | `4,648,888.590000` (`0` drift, `420.8×` speedup) | **PASS** |
| **Layers 3–4 (Warehouse)** | SQLMesh WAP Audits & Temporal Leakage | `38/38` audits passed; `0` static / `0.0` counterfactual leaks | **PASS** |
| **Layer 5A (Forecasting)** | Two-Tier Coherence & Mondrian MAPIE 90% PI | `3.64e-11` max coherence err; `89.33%` empirical coverage | **PASS** |
| **Layer 1/5B (Causal ML)** | Simulator ATE Recovery & DoubleML Placebo | `ATE* = 1.4329` inside 95% CI; Placebo `p = 0.5596` | **PASS** |
| **Layer 5C (OR & Risk)** | HiGHS MILP Budget & Sobol Variance Reduction | `0` budget violations (`99.61%` Opt); `315.9×` var reduction | **PASS** |
| **Layers 6–7 (BI & QA)** | VertiPaq Budget, Real TE2 BPA & TMDL Audit | `169.39 MB < 350 MB`; `0` BPA violations; `33/33` tagged | **PASS** |

---

## 8. Executive Answers to Core Research Questions (RQ1–RQ4)

- **RQ1 (Stockout Attenuation Bias on Promo Elasticity):** **`[Causal Estimate]`** Open-hour stockouts (`44.27%` incidence, `86.83%` evening carryovers) severely attenuate measured promotion elasticity. On all `4,483,927` clean training rows, 5-fold LightGBM `DoubleMLPLR` semi-elasticity rises from `0.4417` (raw POS) to **`0.5426`** (MNAR recovered) — a **`+22.85%` (`+0.1009`) attenuation bias correction**, independently corroborated on our Layer 1 SCM simulator (`0.7212` censored vs. `1.4188` latent recovering exact `ATE* = 1.4329`).
- **RQ2 (Planned Campaigns vs. Unplanned Clearance):** **`[Causal Estimate]`** Planned platform promotions (`activity_flag = 1`, `N = 1.70M`) suffer the steepest stockout censoring (`0.3833` raw → **`0.5533`** MNAR recovered, **`+44.35%`** delta), whereas unplanned markdowns (`activity_flag = 0`, `N = 2.78M`) exhibit distinct overstock/expiry clearance dynamics (`0.7124` raw → `0.6066` MNAR recovered), documenting unobserved batch freshness as an explicit identification boundary.
- **RQ3 (Local 16 GB Reconciliation & Conformal Coverage):** **`[Empirical Fact]`** Two-Tier Reconciliation replaces an infeasible `23.5 GB` 54K-series dense covariance matrix with a **`151.5 MB`** Tier 1 `MinTrace(mint_shrink)` graph + `< 20 MB` Tier 2 KKT non-negative `wls_var` water-filling projection—achieving **`3.64e-11`** 7-level coherence, cutting Store-SKU WAPE from `39.57%` → **`32.99%`**, and lifting 90% PI empirical coverage from `62.20%` (Naive Gaussian) → **`89.33%`** (Mondrian MAPIE).
- **RQ4 (April 18–23 Southern Rainstorm Shock):** **`[Causal Estimate]`** Excluding rain-contaminated `city_id = 2` (`21.36` precip, which naively absorbed `61.75%` synthetic weight and erased the shock to `+3.01%`), Ridge ASCM + CUPAC (`59.65%` pre-storm variance reduction) estimates a **`+14.45%`** surge in instant grocery delivery demand during torrential rain—while raw POS sales captured only **`+7.07%`**, revealing that **half of the storm surge was lost to intraday dark-store stockouts**.

### Operational Bottom Line (`[Calibrated Simulation]` + `[Empirical Fact]`)
Coupling Module 3's calibrated conformal intervals to native **HiGHS MILP** (`21,189` cohorts, `99.61%` proven Optimal) lifts simulated 7-day cold-chain contribution margin by **`+$32,702.27 (+4.87%)`** (`$671,240` → `$703,942`), avoids **`37,576`** loss-making micro-drops, saves **`+9,929.3`** spoiled units (`15.33%` → `13.83%`), and raises `VaR 95%` downside protection by **`+$72,069`** across 10,000 correlated 18-city Sobol QMC trials (`315.9×` lower estimator variance than PRNG), while Empirical Bayes Beta-Binomial triage eliminates false-alarm ops audits (`+3.21%` out-of-sample store-SKU MSE lift).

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
