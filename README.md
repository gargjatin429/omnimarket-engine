# Omnichannel Marketplace Engine

A flagship, **100% local-CPU (native Windows)** analytics engineering, econometrics, operations research, and Power BI engineering system built from scratch on real, modern public marketplace datasets.

> **Epistemic Hygiene Rule:** Every quantitative claim in this repository is explicitly tagged:
> - **`[Empirical Fact]`** — directly measured from raw public data without causal or financial assumptions.
> - **`[Causal Estimate]`** — estimated via formal identification (DoubleML, ASCM, CUPAC) with explicit assumptions and placebo/refutation checks.
> - **`[Calibrated Simulation]`** — scenario economics (e.g., currency margins, spoilage costs) explicitly parameterized via Power BI What-If sliders because public unit-level datasets omit private cost/price ledgers.

---

## 3-Pillar Real-Data Strategy

We build end-to-end depth one real-world pillar at a time—never faking scale, never leaking future dates, and always benchmarking **naive textbook baselines vs. SOTA methods** side by side.

| Pillar | Status | Real Public Dataset | Scale & Core Engineering Challenge |
| :--- | :--- | :--- | :--- |
| **Pillar 1** | **Complete (Modules 0–6)** | [`Dingdong-Inc/FreshRetailNet-50K`](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K) (CC BY 4.0, May 2025) | **4.85M daily rows → 116.4M exploded hourly slots** (`49,886` active clean store-SKU pairs after quarantining `114` all-zero pairs); MNAR stockout-censored demand recovery, conformal forecasting, two-tier hierarchical reconciliation, causal discount elasticity, HiGHS MILP allocation, and native PBIP/TMDL semantic model (`170.3 MB` est. VertiPaq, `0` BPA violations, `12/12` SLA gates green). |
| **Pillar 2** | **Complete (`P2-M0`–`P2-M5`)** | [`Cainiao-AI/LaDe`](https://huggingface.co/datasets/Cainiao-AI/LaDe) (Apache-2.0) | **`10,650,808` real last-mile deliveries & pickups + `531K` 5-city OSM roads + `51.12M` 20s trajectories** (`2.52 GB` SHA-256 pinned); AES-256-GCM `O(1)` crypto-shredding PII vault (`19,679` DEKs, `0` plaintext GPS), Uber H3/Hilbert clustering (`94.74%` spatial pruning), SQLMesh `08:00–20:00` 7-day dwell math, 4D R-Vine Copula (`+756.35` OOT LL), 30-stratum Mondrian CQR (`89.76%` cov, `705.2` Winkler), Time-Varying Erlang-X + HiGHS MILP (`5,418/5,418` Optimal), unrounded Empirical Bayes SLA (`+19.29%` Courier / `+12.55%` H3 OOT MSE lift), and isolated PBIP/TMDL Control Tower (`86.96 MB` est. VertiPaq, `0` BPA violations, `10/10` SLA gates green). |
| **Pillar 3** | **Complete (`P3-M0`–`P3-M5`)** | [`mercari-us/merrec`](https://huggingface.co/datasets/mercari-us/merrec) (KDD 2025, CC BY-NC 4.0) + [`criteo/criteo-attribution-dataset`](https://huggingface.co/datasets/criteo/criteo-attribution-dataset) (AdKDD 2017, CC BY-NC-SA 4.0) | **`52,312,540` clean Bronze events (`35.84M` 6-month 3-stratum longitudinal `merrec` + `16.47M` full `Criteo`, `6.57 GB` SHA-256 pinned → `2.10 GB` ZSTD)**; `98.57%` `(product_id, stime)` row-group pruning (`5.89x` faster), SQLMesh bitemporal `ASOF JOIN` (`91.80%` Naive latest-price drift exposed), ASC 606 / IFRS 15 `INT64`-cent double-entry ledger (`162,480` entries, `0` cent imbalance, `292` honest negative-payout `seller_receivable` orders), MinHash LSH (`225.1K` items in `18.1s`, `1,843x` faster), Splink 5.0 EM (`0.9565` F1, `26.45%` catalog compression), 8-core Ogata Hawkes MLE (`3,354` users / `14.95M` events, `85` burst accounts isolated), Nigrini 2nd-Order Benford, Temporal Graph Motifs, Continuous-Time Absorbing Markov (`expm(Q*tau)`) + Exact $2^{10}$ Shapley-Owen ROAS on full `16.47M` Criteo, and isolated PBIP/TMDL Control Tower (`6.31 MB` est. VertiPaq, `0` BPA violations, `10/10` SLA gates green). |

---

## Pillar 1 Module Roadmap

| Module | Layer(s) | Scope | Status |
| :--- | :--- | :--- | :--- |
| **Module 0** | Foundation | Windows env verification, `uv` Python 3.12 env, GitHub Actions CI, 5 living docs, `ADR-001`, SHA-256 dataset downloader, automated raw audit | **Completed** |
| **Module 1** | Layer 2 (Bronze) | 90-day incremental replay harness (late restatements, backfills, purges), Polars streaming + ADBC to DuckDB, Delta Lake 3.x (DVs, CDF, crash-recovery), SHA-256 Merkle manifest, Pandera contracts, `bronze_quarantine`, ZSTD/Hilbert/Bloom benchmarks | **Completed** |
| **Module 2** | Layers 3–4 (Silver/Gold) | SQLMesh VDEs on DuckDB (`dev` -> zero-copy `prod`), Gap-and-Island stockout spells, temporal spines, Custom 4-4-5 fiscal calendar (FY start Feb 4), Kimball multi-grain Gold facts, SQLGlot AST column lineage, Semantic YAML, 38 conservation/zero-fanout audits & static AST + toy counterfactual leakage guard | **Completed** |
| **Module 3** | Layer 5A (Forecasting) | MNAR censored demand recovery (`+24.50%` latent uplift; `0.2376` vs. `0.3277` Pro-Rata MAE on `394K` artificially masked real holdout rows), StatsForecast + Mondrian MAPIE Conformal Prediction (`89.33%` MNAR / `88.65%` Raw POS / `91.71%` uncensored coverage vs. `86.62%` fair unscaled Naive Gaussian), Two-Tier Reconciliation (`151.5 MB` MinT + KKT `wls_var` down to `49,886` store-SKUs, `3.64e-11` coherence) | **Completed** |
| **Module 4** | Layers 1 & 5B (Causal ML) | Layer 1 4D R-Vine + IPF + SCM simulator (`ATE*` recovered in 95% CI), full `4.48M`-row DoubleML stratified elasticity (`+23.59%` pooled / `+46.18%` planned Raw-vs-Recovered Delta + `p=0.70` placebo, with explicit imputation-circularity & i.i.d. SE caveats), ASCM + CUPAC April 18–23 rainstorm (`+14.45%` full / `+13.71%` calendar-only CUPAC surge, `city_id=2` donor hygiene) | **Completed** |
| **Module 5** | Layer 5C (OR & Risk) | HiGHS MILP multi-store perishable allocation (`21,189` cohorts, `99.63%` Optimal, `4` fallbacks, `+$32,454 / +4.83%` MNAR and `+$77,469 / +42.93%` Raw POS vs. Naive Proportional + 6-point `(drop_cost, pack_size)` sensitivity grid), Empirical Bayes Beta-Binomial shrinkage (`898` stores + `49,886` store-SKUs, `+3.21%` OOS MSE lift), `16,384`-trial (`2^14`) Sobol QMC margin risk bands (`316.0x` variance reduction vs. PRNG) | **Completed** |
| **Module 6** | Layers 6–7 (BI & Red-Team) | Native Windows PBIP/TMDL semantic model + populated 4-page PBIR v2.0.0 Light Executive dashboard (`170.3 MB` analytical est. VertiPaq `< 350 MB` gate, `0` micro-unit drift, `25` TMDL files, `45` epistemically tagged DAX measures, `39` visuals, `5` `0.05`-step What-If static re-pricing dropdowns, `1` Calculation Group, `1` Field Parameter, `3` `ISBLANK`-guarded inline `<svg>` micro-visuals, Dynamic RLS, `6` `* Display` cols, `USERELATIONSHIP` EB city filtering, `REMOVEFILTERS` Storm Surge fix), Tabular Editor `2.29.0` C#/BPA (`0` violations), DAX Studio query templates, Hypothesis property/metamorphic tests & `12/12` Automated Incident Triage | **Completed** |

---

## Pillar 2 Module Roadmap (`Cainiao-AI/LaDe`)

| Module | Layer(s) | Scope | Status |
| :--- | :--- | :--- | :--- |
| **`P2-M0`** | Foundation & Raw Audit | 13 non-redundant files (`2.52 GB`, `manifests/lade_10m.sha256.json`), `h3`/`cryptography`/`pyvinecopulib`, full streaming audit (`10,650,808` rows, `0` status cols, `0%` trajectory join overlap, `2022` DOW validation), 20-row clock-skew & dwell toy proof | **Completed** |
| **`P2-M1`** | Layer 2 (Bronze + Privacy + H3) | `10,650,805` clean Bronze rows + `3` quarantined, AES-256-GCM envelope encryption & `O(1)` crypto-shredding PII vault (`19,679` DEKs, `0` plaintext GPS), on-disk SHA-256 Merkle verification, 5-city `roads.csv` verified, honest 3-layout Random vs. Lexicographic vs. H3+Hilbert benchmark (`94.74%` spatial pruning, `42%` smaller ZSTD) | **Completed** |
| **`P2-M2`** | Layers 3–4 (SQLMesh & Kinematics) | Isolated SQLMesh project (`warehouse_lade/`, `dev` → zero-copy `prod`), `08:00–20:00` 7-day dwell math (`171.15m` vs. `206.54m` naive, `51,820` off-hours-only explicitly preserved, `34.68%` weekend/holiday sensitivity), `530,998` EPSG:3857→H3 road segments (`97.77%` order-weighted coverage), independent `51.12M`-ping 20s trajectory kinematics (`57.77%` stationary dwell vs. `19.80%` active transit), SQLGlot AST lineage, `13/13` conservation audits | **Completed** |
| **`P2-M3`** | Layer 5A (R-Vine & Conformal ETA) | Strictly zero-leakage `10.65M` Train/Cal/Test splits (`O(N log N)` causal courier backlog, lagged H3 congestion, `finish_date < accept_date` priors), 3-tier ablation (`+5.29%` MAE lift from H3/AOI/backlog; honest `-0.70%` static road tradeoff), 30-stratum Mondrian CQR (`89.76%` cov, `705.2` Winkler, `-23.6%` vs. MAPIE), 4D R-Vine Copula (`+756.35` OOT LL vs. Fair Gaussian + honest global-BIC bulk-vs-tail audit) | **Completed** |
| **`P2-M4`** | Layer 5B (Erlang-X MILP & EB SLA) | Stationary Flat & PSA Erlang-C vs. Time-Varying Erlang-X (MOL) + HiGHS MILP (`5,418/5,418` `OPTIMAL`, `0` fallbacks across `301` hubs × 6-point Oct OOT sensitivity grid; beats PSA `6/6` grid points, `+$1.81M / +13.89%` vs. Flat & `+$398K / +3.44%` vs. PSA at base case), unrounded Empirical Bayes Beta-Binomial MMLE (`+19.29%` Courier / `+12.55%` H3 OOT unweighted MSE lift) | **Completed** |
| **`P2-M5`** | Layers 6–7 (PBIP/TMDL & Red-Team) | Isolated `bi/omnimarket_fulfillment/` PBIP/TMDL Control Tower + populated 4-page PBIR v2.0.0 dashboard (`86.96 MB` est. VertiPaq `< 350 MB`, `0` INT64 drift, `21` TMDL files, `38` tagged DAX measures, `37` visuals, `3` `* Display` cols, `3` `ISBLANK`-guarded `<svg>` micro-visuals, What-If static re-pricing dropdowns, `Global Winkler Score (5-City)` label, Dynamic RLS, Tabular Editor `2.29.0` BPA `0` violations), Hypothesis property/metamorphic tests & `10/10` Pillar 2 Incident Triage | **Completed** |

---

## Pillar 3 Module Roadmap (`mercari-us/merrec` + `Criteo Attribution`)

| Module | Layer(s) | Scope | Status |
| :--- | :--- | :--- | :--- |
| **`P3-M0`** | Foundation & Raw Audit | Unbiased 6-month 3-stratum longitudinal `merrec` cohort (`Early [0,550K]`, `Mid [29.00M,29.55M]`, `Late [56.50M,57.05M]`, `76` gap-free shards = `5.92 GB`, `45.34M` raw → `35.84M` clean, `32,289` users active all 6 mos) + 100% full `Criteo` (`653 MB`, `16.47M` rows); SHA-256 manifests; caught `Late` `+50%` GMV vs. `Early`, `0` raw `item_id` repricing, `23.22%` exact title collisions, and `1.02` Criteo avg distinct campaigns; 20-row boundary-trim & bitemporal `ASOF` toy proofs | **Completed** |
| **`P3-M1`** | Layer 2 (Streaming Bronze) | `52,312,540` clean Bronze rows streamed in `1m25s` under `4GB` RAM cap (`2.10 GB` ZSTD, `0` cent/row drift, `9.50M` edge trims logged), `6.35M` bitemporal `product_id` price events (`+5.00%` 3–14d late restatements), Delta Lake 3.x (DVs + CDF via DataFusion), SHA-256 Merkle tree (`8` leaves verified), honest 3-layout benchmark (`98.57%` row-group pruning, `5.89x` faster, `-63.9%` smaller vs. Unsorted Snappy) | **Completed** |
| **`P3-M2`** | Layers 3–4 (Bitemporal SQLMesh & ASC 606 Ledger) | Isolated `warehouse_marketplace/` VDE (`dev` → zero-copy `prod`, `10` models, `3` blocking audits, `0` SQLFluff violations, `0` AST leakage); Bitemporal `ASOF JOIN` exposes `91.80%` (`28,907/31,490`) Naive latest-price drift (`$532.7K` abs drift); ASC 606 / IFRS 15 Double-Entry Ledger (`162,480` entries, `$1,659,583.78` Debits == Credits, `0` cent imbalance, `292` honest negative-payout `$1–$5` Seller-ship orders in `seller_receivable`, `1,006` 3% refunds with `$1,547.10` non-refundable processing fee expense); `5.31M` Gap-and-Island sessions & `GROUPING SETS` | **Completed** |
| **`P3-M3`** | Layer 5A (Linkage & Forensics) | MinHash LSH (`225,106` real high-intent items in `18.12s`, `1,842.6x` faster than `9.3`h $O(N^2)$, `+48,779` items beyond exact), Splink 5.0 EM (`26.45%` compression on `31,392` `buy_comp` items; `0.9565` F1 vs. `0.9021` Levenshtein / `0.3292` Exact on `2,000`-record benchmark), 8-core Ogata Hawkes MLE (`3,354` users / `14.95M` events in `31.53s`, `1.000` synth AUC, `85` extreme burst accounts isolated with `-4.04 pp` conversion), Nigrini 2nd-Order/Summation Benford, and Temporal Graph Motifs (`15` bipartite $C_4$ motifs; `1.00` vs. `0.50` static 3-cycle precision) | **Completed** |
| **`P3-M4`** | Layer 5B (CTMC & Shapley-Owen ROAS) | Full `16,468,027`-row Criteo in `3.08s` (strict Day 21 split: `11.41M` Train / `230,048` leak-free convs, `87,705` right-censored excluded; `5.06M` OOT / `150,840` convs); Continuous-Time Absorbing Markov (`expm(Q*tau)` at `24h/72h/168h`, `Q_err=6.94e-17`, `17.33 pp` reallocation vs. Last-Click) + Exact $2^{10}$ Shapley & Owen (`3` unions, eff err `<= 2.91e-11`, MC diff `0.0007`) + OOT `±30%` concave (`gamma=0.80`) budget reallocation (`+11.20%` Owen / `+11.18%` CTMC 72h vs. `+11.15%` Last-Click) | **Completed** |
| **`P3-M5`** | Layers 6–7 (PBIP/TMDL & Red-Team) | Isolated `bi/omnimarket_marketplace/` PBIP/TMDL Control Tower + populated 4-page PBIR v2.0.0 dashboard (`6.31 MB` est. VertiPaq `< 350 MB`, `0` INT64 cent drift, `21` TMDL files, `44` tagged DAX measures [`41` in `_Measures` + `3` param measures], `37` visuals, `6` `* Display` cols, `3` `ISBLANK`-guarded `<svg>` visuals incl. `ISINSCOPE`/`HASONEVALUE` balance-badge guard, `alloc_cost_usd` ROAS denominator, 3 What-If dropdowns, Dynamic RLS, Tabular Editor `2.29.0` BPA `0` violations), Hypothesis metamorphic suite & `10/10` Pillar 3 SLA gates green | **Completed** |

---

## Verified Local Environment (Zero Cloud Cost)

- **OS:** Native Windows (outside OneDrive/Dropbox sync folders)
- **Compute:** 16 logical CPU threads (AMD Ryzen), 15.37 GB RAM (~4 GB DuckDB execution guardrail)
- **Python & Packaging:** Python 3.12 managed deterministically via `uv`
- **Transformation Engine:** `SQLMesh` (`sqlmesh[duckdb]`) — see [ADR-001](docs/adr/001-transformation-engine.md)
- **BI Tooling:** Native Microsoft Power BI Desktop (PBIP/TMDL), Tabular Editor 2, DAX Studio (Module 6)

---

## Quickstart (Windows PowerShell)

```powershell
# 1. Copy environment template (optional: defaults work out of the box)
Copy-Item .env.example .env

# 2. Install Python 3.12 and locked dependencies
uv sync --group dev

# 3. Download FreshRetailNet-50K with deterministic SHA-256 verification
uv run python -m omnichannel.data.download_freshretail

# 4. Run the full-scale automated raw data audit (4.85M daily / 116.4M hourly slots)
uv run python -m omnichannel.data.audit_raw_freshretail

# 5. Run the full-scale Module 1 Bronze Lakehouse pipeline (Delta 3.x, ADBC, Merkle, benchmarks)
uv run python -m omnichannel.bronze.pipeline

# 6. Run the full-scale Module 2 SQLMesh Silver & Gold Warehouse (VDE dev->prod, 38 audits, AST lineage)
uv run python -m omnichannel.warehouse.pipeline

# 7. Run the full-scale Module 3 Demand Recovery, Two-Tier Reconciliation & MAPIE Conformal pipeline
uv run python -m omnichannel.forecasting.pipeline

# 8. Run the full-scale Module 4 Causal Simulator, 4.48M-row DoubleML & ASCM+CUPAC pipeline
uv run python -m omnichannel.causal.pipeline

# 9. Run the full-scale Module 5 HiGHS MILP Allocation, Empirical Bayes & 16,384-trial Sobol QMC pipeline
uv run python -m omnichannel.optimization.pipeline

# 10. Run Module 6 Semantic Gold Export (<350 MB VertiPaq), Tabular Editor 2 BPA & 12-Gate Incident Triage
uv run python -m omnichannel.qa.pipeline

# 11. Run code quality checks, SQLFluff DuckDB lint, and full pytest + Hypothesis red-team suite (99 collected tests / 19 modules; 99/99 Ubuntu CI, 96/96 local Windows with -k "not delta_3x")
uv run ruff check src tests warehouse/config.py
uv run ruff format --check src tests warehouse/config.py
uv run python -m omnichannel.warehouse.sql_lint
uv run pytest
```

### BI Portability & Post-PR #18–#21 Status

All 3 Power BI projects (`12` pages, `113` visuals, `25` controls: `7` full / `18` partial / `0` broken, `0` Tabular Editor `2.29.0` BPA violations, `32/32` governance gates green) share the Light Executive PBIR v2.0.0 theme and keep portable `<SET_LOCAL_DATA_ROOT>` placeholders in committed `expressions.tmdl` files (`PBI_ResultType = Text`, parameter-first `PBI_QueryOrder`, `sourceQueryCulture: en-US`; Pillar 1 `compatibilityLevel: 1567` vs. Pillars 2 & 3 `1606`). All `15` `* Display` calculated columns and `45/45` Pillar 1 measures are synced into all 3 `build_pbip_model.py` scripts (PR #21, `182ec20`). Switch local Desktop paths without committing them via `--set-local-dataroot` / `--portable-dataroot` on each pillar's `build_pbip_model`. **Static vs. live Desktop verification:** P1 P2 (`Evaluation Split` removed) and P1 P3 (`Apr 18-23 Storm Surge` stays `+14.45%` under `Pre-Storm Baseline`) are live-verified in Power BI Desktop; the remaining 4 PR #20 spots (P3 P1 neutral account pills, P3 P3 `alloc_cost_usd` ROAS / `Top Ch` cards, P1 P1 City EB columns, P2 P2 `Global Winkler Score (5-City)` label) and RLS `View As` await a final live Desktop eyeball check.

> **Source ID Anonymization & Calibrated Simulation Note:** Only Pillar 2 (`Cainiao-AI/LaDe`) uses real named cities (`Hangzhou`, `Shanghai`, `Chongqing`, `Yantai`, `Jilin`). Pillar 1 (`City 00–17`, `Category 00–31`) and Pillar 3 Criteo channels (`cat9` hashes) are anonymized in raw public sources. Dollar ROAS, margin, wage, and fee figures are `[Calibrated Simulation]` overlays, not audited corporate P&Ls.

---

## Living Documentation Map

- **[ARCHITECTURE.md](ARCHITECTURE.md)** — 7-layer technical blueprint, hierarchy cardinality & memory math, and repository boundaries.
- **[LEARNING_GUIDE.md](LEARNING_GUIDE.md)** — Plain-English explanations ("why naive methods fail"), 20-row hand-verifiable toy proofs, skeptic audits, and check-in questions for every module.
- **[CASE_STUDY.md](CASE_STUDY.md)** — Publishable research case study built on `FreshRetailNet-50K` with strict epistemic tagging.
- **[docs/adr/001-transformation-engine.md](docs/adr/001-transformation-engine.md)** — Architecture Decision Record justifying `SQLMesh` over `dbt-duckdb`.

---

## Anti-Shortcut Contract

1. **Both baselines, every time:** Every SOTA method is implemented alongside the naive textbook baseline to prove bias reduction quantitatively.
2. **No silent subsampling:** Full-scale runs process all 4.85M daily / 116.4M hourly slots on local CPU using streaming and memory-bounded execution.
3. **Zero temporal leakage:** Future target dates and post-cutoff features are blocked programmatically and verified by automated unit tests.
4. **Exact control totals:** Financial and unit conservation totals use exact `DECIMAL` / integer arithmetic—never `FLOAT` approximations.
5. **Reproducible data, clean Git:** Raw `.parquet`, Delta tables, `.duckdb` binaries, and `.venv` are excluded via `.gitignore` and rebuilt deterministically from SHA-256 verified manifests.
