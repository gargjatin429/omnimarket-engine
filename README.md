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
| **Pillar 2** | Queued | `Cainiao-AI/LaDe` | 10.7M real last-mile deliveries: H3 geospatial grids, business-hour dwell math, Erlang-X staffing, R-Vine tail delays. |
| **Pillar 3** | Queued | `mercari-us/merrec` (KDD 2025) + `Criteo Attribution` | 25M-row streaming, bitemporal `ASOF JOIN`, Splink linkage, Hawkes bots, MinHash LSH, Continuous-Time Absorbing Markov + Shapley-Owen ROAS, double-entry ledger. |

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
| **Module 6** | Layers 6–7 (BI & Red-Team) | Native Windows PBIP/TMDL semantic model + empty 4-page PBIR report shell (`170.3 MB` analytical est. VertiPaq `< 350 MB` gate, `0` micro-unit drift, `25` TMDL files, `36` epistemically tagged DAX measures, `5` `0.05`-step What-If static re-pricing sliders, `1` Calculation Group, `1` Field Parameter, `3` `ISBLANK`-guarded inline `<svg>` micro-visuals, Dynamic RLS), Tabular Editor `2.29.0` C#/BPA (`0` violations), DAX Studio query templates, Hypothesis property/metamorphic tests & `12/12` Automated Incident Triage | **Completed** |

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

# 11. Run code quality checks, SQLFluff DuckDB lint, and full pytest + Hypothesis red-team suite
uv run ruff check src tests warehouse/config.py
uv run ruff format --check src tests warehouse/config.py
uv run python -m omnichannel.warehouse.sql_lint
uv run pytest
```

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
