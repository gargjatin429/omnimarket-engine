# System Architecture — Omnichannel Marketplace Engine

This document defines the locked-in technical architecture for the **Omnichannel Marketplace Engine** across all 7 layers, along with the empirical compute/memory sizing that governs every implementation choice on a 16 GB local Windows machine.

---

## 1. High-Level 7-Layer Data & Decision Flow (Pillar 1)

```mermaid
flowchart TD
    RAW["Public Source: FreshRetailNet-50K<br/>train.parquet (4.50M) + eval.parquet (350K)<br/>SHA-256 Verified Manifest"] --> L2
    L1["Layer 1: Calibrated Causal Simulator<br/>R-Vine Copula + SCM + IPF<br/>(Module 4 Ground-Truth Bench)"] -.-> L5B

    subgraph L2 ["Layer 2: Bronze Lakehouse (Module 1)"]
        REPLAY["90-Day Incremental Replay Harness<br/>(Late Restatements, Backfills, Purges)"]
        POLARS["Polars Streaming + ADBC Zero-Copy"]
        DELTA["Delta Lake 3.x (DVs, CDF, Merkle Manifest)"]
        QUAR["Pandera Contracts + bronze_quarantine"]
        REPLAY --> POLARS --> DELTA
        POLARS --> QUAR
    end

    subgraph L34 ["Layers 3-4: Silver & Gold Warehouse (Module 2)"]
        SQLMESH["SQLMesh Virtual Data Environments on DuckDB"]
        SILVER["Silver: Gap-and-Island Stockout Spells +<br/>Temporal Spines + Custom 4-4-5 Fiscal Calendar"]
        GOLD["Gold: Kimball Multi-Grain Facts +<br/>SQLGlot AST Column Lineage + 30+ Audits"]
        SQLMESH --> SILVER --> GOLD
    end

    L2 --> L34

    subgraph L5 ["Layer 5: Decision Science & Optimization (Modules 3-5)"]
        L5A["5A: MNAR Censored Demand Recovery +<br/>StatsForecast + MAPIE Conformal +<br/>Two-Tier Hierarchical Reconciliation"]
        L5B["5B: DoubleML Discount Elasticity<br/>(Stratified by activity_flag) +<br/>ASCM & CUPAC Weather Shock"]
        L5C["5C: HiGHS MILP Allocation +<br/>Empirical Bayes Shrinkage +<br/>16,384-Trial Sobol QMC Risk"]
        L5A --> L5B --> L5C
    end

    L34 --> L5A

    subgraph L67 ["Layers 6-7: Semantic BI & Red-Team QA (Module 6)"]
        PBI["Native Windows Power BI (PBIP / TMDL)<br/>< 350 MB VertiPaq + What-If Margin Sliders"]
        QA["Hypothesis Property & Metamorphic Tests +<br/>Tabular Editor BPA + Automated Triage"]
        PBI --- QA
    end

    L34 --> PBI
    L5 --> PBI
```

---

## 2. Why Module Order Is Scientifically Non-Negotiable

In `FreshRetailNet-50K`, **Module 3 (Censored Demand Recovery)** MUST execute before **Module 4 (Causal Discount Elasticity)**:

- `[Empirical Fact]` Open-hour (`06:00–22:00`) stockouts occur on **44.27%** of all raw store-SKU-days (mean **3.18** stockout hours/day).
- `[Empirical Fact]` On clean valid-discount rows (after quarantining `discount == 0.0` and `> 1.0`), within-`(store_id, product_id)` demeaned `corr(1 - discount, stockout_flag) = +0.0643` (`+0.0634` pre-quarantine). Discounted days (`< 0.90`) start with *lower* stockouts at `06:00` (`5.70%` vs. `6.53%`), cross over by `12:00` (`15.69%` vs. `14.25%`), and exceed regular days at `22:00` (`43.38%` vs. `40.92%`); legitimate deep discounts (`0 < discount < 0.50`) raise stockout incidence from **`43.15%` → `53.83%`**.
- **Consequence:** Running DoubleML on raw observed `sale_amount` measures *censored sales*, not true latent demand—producing systematic attenuation bias. Recovering MNAR censored demand first allows us to quantify the **Raw-vs-Recovered Elasticity Delta** side-by-side.

---

## 3. Empirical Hierarchy Cardinalities & Local Memory Math

Our target Windows laptop has **15.37 GB total RAM** and **16 logical CPU threads**. Every algorithm is sized against verified `FreshRetailNet-50K` cardinalities so it never OOMs or silently downsamples:

| Hierarchy Level | Verified Series Count | Dense `float64` Covariance Matrix (`N × N × 8 B`) | Reconciliation Strategy (Module 3) |
| :--- | ---: | ---: | :--- |
| Total / Management Group | 1 / 7 | < 1 KB | Tier 1: Full Dense **MinT Shrinkage** |
| Cities | 18 | 2.6 KB | Tier 1: Full Dense **MinT Shrinkage** |
| Categories (Cat1 / Cat2 / Cat3) | 32 / 84 / 233 | ≤ 434 KB | Tier 1: Full Dense **MinT Shrinkage** |
| `(city_id, first_category_id)` | 397 | **1.26 MB** | Tier 1: Full Dense **MinT Shrinkage** |
| Products (`product_id`) | 865 | 5.99 MB | Tier 1: Full Dense **MinT Shrinkage** |
| Stores (`store_id`) | 898 | 6.45 MB | Tier 1: Full Dense **MinT Shrinkage** |
| `(city_id, product_id)` | 3,041 | **74.0 MB** | Tier 1: Full Dense **MinT Shrinkage** |
| `(store_id, first_category_id)` | 13,040 | **1.36 GB** | Tier 2: Diagonal **`wls_var` / `wls_struct`** |
| `(store_id, product_id)` | **50,000** | **20.0 GB** *(exceeds host RAM!)* | Tier 2: Diagonal **`wls_var` / `wls_struct`** |

**Design Proof:** Computing a dense 50,000 × 50,000 covariance matrix requires 20.0 GB in `float64` before Cholesky/inversion overhead—guaranteed OOM on 16 GB RAM. Our **Two-Tier Reconciliation** operates on all **`49,886` active clean store-SKU pairs** (`114` all-zero quarantined pairs excluded) and `3,039` active clean `(city, product)` pairs (`4,352` total Tier 1 nodes, `151.52 MB` dense cov), achieving full cross-series correlation capture up through `(city, product)` and exact `< 1e-6` coherence (`3.64e-11`) down to all `49,886` store-SKUs via diagonal KKT WLS in seconds.

---

## 4. Runtime Guardrails & Storage Boundaries

| Resource | Guardrail | Implementation |
| :--- | :--- | :--- |
| **DuckDB Memory** | `4GB` default cap (configurable via `.env`) | `OME_DUCKDB_MEMORY_LIMIT` in `src/omnichannel/config.py` |
| **DuckDB Threads** | `8` default threads (leaves headroom for OS/Polars) | `OME_DUCKDB_THREADS` in `src/omnichannel/config.py` |
| **Hourly Expansion** | 116.4M rows never materialized into single pandas DataFrame | Polars streaming + 200k-row micro-batches + ADBC |
| **Power BI VertiPaq** | `< 350 MB` in-memory semantic model | Lean daily Gold facts (never import 116.4M hourly rows into PBIP) |
| **OS Portability** | Zero hardcoded `C:\` strings in code | `pathlib.Path` + `.env` everywhere |
| **Git Cleanliness** | Binary data never committed to Git | `.gitignore` excludes `data/`, `*.parquet`, `*.duckdb`, `.venv/`; reproducible via SHA-256 download script |

---

## 5. Repository Layout

```text
omnichannel-marketplace-engine/
├── .github/workflows/ci.yml       # Automated GitHub Actions CI (ruff, sqlfluff, pytest)
├── .env.example                   # Local environment configuration template
├── .python-version                # Pinned Python 3.12 for uv reproducibility
├── .sqlfluff                      # DuckDB SQL style & lint rules
├── pyproject.toml                 # Dependencies, optional ML/OR groups, ruff & pytest config
├── uv.lock                        # Exact cryptographic dependency lockfile
├── README.md                      # Project front door & quickstart
├── ARCHITECTURE.md                # This document
├── LEARNING_GUIDE.md              # Plain-English intuition, toy proofs & skeptic audits
├── CASE_STUDY.md                  # Publishable empirical & causal case study
├── docs/
│   └── adr/
│       └── 001-transformation-engine.md
├── src/omnichannel/
│   ├── config.py                  # OS-agnostic pathlib.Path + .env settings
│   ├── data/
│   │   ├── download_freshretail.py    # Deterministic HF downloader + SHA-256 manifest
│   │   └── audit_raw_freshretail.py   # Full-scale raw empirical & anomaly verifier
│   ├── bronze/                    # Module 1: Layer 2 Bronze Delta Lakehouse
│   │   ├── contracts.py               # Pandera daily & 200k-row streaming hourly contracts
│   │   ├── merkle.py                  # Binary SHA-256 Merkle tree manifest & O(log N) proofs
│   │   ├── adbc_bridge.py             # Polars streaming + ADBC zero-copy to DuckDB DECIMAL control
│   │   ├── replay_harness.py          # 90-day + eval replay, Delta 3.x DVs/CDF, chaos recovery
│   │   ├── benchmarks.py              # ZSTD, 2D Hilbert clustering & Parquet Bloom filter benchmarks
│   │   └── pipeline.py                # End-to-end Module 1 CLI orchestrator
│   ├── warehouse/                 # Module 2: Layers 3-4 SQLMesh Silver & Gold orchestration
│   │   ├── stage_bronze.py            # Streams Delta 3.x Bronze into DuckDB under 4GB RAM cap
│   │   ├── lineage.py                 # Multi-hop SQLGlot AST column lineage extractor
│   │   ├── audits.py                  # 38-check conservation, zero-fanout, spell & Custom 4-4-5 audits
│   │   ├── leakage.py                 # Static SQLGlot AST guard + 1,000x toy counterfactual proof
│   │   ├── sql_lint.py                # SQLFluff DuckDB linter for SQLMesh models
│   │   └── pipeline.py                # End-to-end Module 2 VDE dev->prod CLI orchestrator
│   ├── forecasting/               # Module 3: Layer 5A Demand Recovery, MAPIE & Reconciliation
│   │   ├── censored_demand.py         # Gamma-Poisson MNAR intraday recovery vs. Naive Pro-Rata
│   │   ├── reconciliation.py          # Two-Tier MinT Shrinkage (4,352) + KKT WLS (49,886)
│   │   ├── conformal_forecast.py      # Rolling temporal Mondrian MAPIE 90% PI calibration
│   │   └── pipeline.py                # End-to-end Module 3 CLI orchestrator
│   ├── causal/                    # Module 4: Layers 1 & 5B Simulator, DoubleML & ASCM+CUPAC
│   │   ├── simulator.py               # 4D R-Vine pair-copula + IPF raking + SCM ground truth
│   │   ├── doubleml_elasticity.py     # 5-fold LightGBM DoubleML PLR, OLS baseline & placebo
│   │   ├── ascm_cupac.py              # Ridge ASCM + CUPAC weather shock & donor-pool hygiene
│   │   └── pipeline.py                # End-to-end Module 4 4.48M-row CLI orchestrator
│   ├── optimization/              # Module 5: Layer 5C HiGHS MILP, Empirical Bayes & Sobol QMC
│   │   ├── milp_allocation.py         # 10-decile LogNormal HiGHS MILP vs. Naive Proportional
│   │   ├── empirical_bayes.py         # Beta-Binomial MMLE shrinkage (898 stores & 49,886 pairs)
│   │   ├── sobol_qmc.py               # Zero-Jensen-bias 16,384-trial (2^14) Sobol QMC & PRNG proof
│   │   └── pipeline.py                # End-to-end Module 5 348.7K-row CLI orchestrator
│   ├── bi/                        # Module 6: Layer 6 Semantic Export & PBIP/TMDL Automation
│   │   ├── export_semantic_tables.py  # 12 lean Gold Parquet exports + <350 MB analytical VertiPaq audit
│   │   └── build_pbip_model.py        # Compiles 25 TMDL files via Tabular Editor 2 & runs BPA
│   └── qa/                        # Module 6: Layer 7 Red-Team Governance & Incident Triage
│       ├── tmdl_validator.py          # OS-agnostic TMDL, RLS, SVG & Epistemic Hygiene audit
│       ├── incident_triage.py         # 12-gate SLA triage engine across Modules 0-6
│       └── pipeline.py                # End-to-end Module 6 CLI orchestrator
├── bi/                            # Git-native Windows Power BI Projects (PBIP / TMDL / PBIR v2.0.0 — 12 pages, 113 visuals, 25 controls)
│   ├── omnimarket.pbip                # Opens natively in Power BI Desktop (portable <SET_LOCAL_DATA_ROOT> in Git)
│   ├── omnimarket.SemanticModel/      # 25 TMDL files (20 tables, 45 measures, 6 * Display cols, compat 1567, 0 BPA violations)
│   ├── omnimarket.Report/             # Populated 4-page PBIR v2.0.0 Light Executive dashboard (39 visuals)
│   ├── bpa/omnimarket_bpa_rules.json  # 8 custom Tabular Editor 2 Best Practice Analyzer rules
│   ├── scripts/*.csx                  # 3 C# automation & epistemic governance scripts
│   └── dax/vertipaq_and_benchmark_queries.dax  # Ready-to-run DAX Studio VertiPaq DMV & timing templates
├── warehouse/                     # SQLMesh project (DuckDB gateway, 4GB RAM cap)
│   ├── config.py                      # OS-agnostic SQLMesh config (concurrent_tasks=1 for DuckDB)
│   ├── external_models.yaml           # Typed Bronze input contracts for AST lineage
│   ├── audits/                        # Blocking WAP custom SQLMesh audits
│   ├── models/silver/                 # stg_freshretail_daily, int_temporal_spine, int_stockout_spells
│   ├── models/gold/                   # 4 Kimball dims + 4 multi-grain Gold facts
│   └── semantic/metrics.yml           # Governed Semantic YAML with Epistemic Tags
└── tests/
    ├── test_mod00_foundation.py   # Module 0 tests: config, SHA-256, 20-row quarantine bias proof
    ├── test_mod01_bronze.py       # Module 1 tests: Pandera, Hilbert, Merkle, ADBC, Delta 3.x chaos
    ├── test_mod02_warehouse.py    # Module 2 tests: VDE, spells, spine, 4-4-5, 38 audits, leakage
    ├── test_mod03_forecasting.py  # Module 3 tests: 20-row MNAR proof, KKT WLS, MinT & MAPIE
    ├── test_mod04_causal.py       # Module 4 tests: IPF, 4D R-Vine, SCM DoubleML 95% CI, ASCM+CUPAC
    ├── test_mod05_optimization.py # Module 5 tests: 4-store MILP, 20-store EB, 16,384-trial Sobol QMC proof
    └── test_mod06_redteam.py      # Module 6 tests: Hypothesis properties, metamorphic MILP, TMDL, triage
```

**All 3 Pillars are complete end-to-end with strict directory, database, SQLMesh, BI, and test isolation (`99` collected tests across `19` modules; `99/99` Ubuntu CI, `96/96` local Windows `-k "not delta_3x"`):**

| Pillar | Source Package | SQLMesh Project & DuckDB | Power BI Project (`PBIP/TMDL`) | Manifests & Tests |
| :--- | :--- | :--- | :--- | :--- |
| **Pillar 1 (`FreshRetailNet-50K`)** | `src/omnichannel/{data,bronze,warehouse,forecasting,causal,optimization,bi,qa}/` | `warehouse/` → `data/warehouse/omnimarket.duckdb` | `bi/omnimarket.pbip` (`170.3 MB` VertiPaq, `45` measures, `39` visuals, `compat 1567`, `0` BPA) | `manifests/freshretailnet_50k.sha256.json`, `tests/test_mod0*.py` |
| **Pillar 2 (`Cainiao-AI/LaDe`)** | `src/omnichannel/fulfillment/` | `warehouse_lade/` → `data/warehouse/lade.duckdb` | `bi/omnimarket_fulfillment/` (`86.96 MB` VertiPaq, `38` measures, `37` visuals, `compat 1606`, `0` BPA) | `manifests/lade_10m.sha256.json`, `tests/test_p2_m*.py` |
| **Pillar 3 (`merrec` + `Criteo`)** | `src/omnichannel/marketplace/` | `warehouse_marketplace/` → `data/warehouse/marketplace.duckdb` | `bi/omnimarket_marketplace/` (`6.31 MB` VertiPaq, `44` measures, `37` visuals, `compat 1606`, `0` BPA) | `manifests/merrec_6mo_stratified.sha256.json`, `manifests/criteo_attribution.sha256.json`, `tests/test_p3_m*.py` |

All three `build_pbip_model.py` scripts are synced to committed `.tmdl` files (`15/15` PR #19 `* Display` columns, `45/45` Pillar 1 measures, `sourceQueryCulture: en-US`, `PBI_ResultType = Text`, parameter-first `PBI_QueryOrder`, and portable `<SET_LOCAL_DATA_ROOT>` via `--set-local-dataroot` / `--portable-dataroot`, PR #18–#21). Note: committed `.tmdl` metadata/DAX is CI-verified; P1 P2 and P1 P3 are live-verified in Desktop, while P3 P1 pills, P3 P3 ROAS/`Top Ch` cards, P1 P1 City EB columns, P2 P2 `Global Winkler Score (5-City)` label, and RLS `View As` await final live Desktop click-testing.

---

## 6. Architecture Decision Records

- **[ADR-001: Transformation Engine — SQLMesh over dbt-duckdb](docs/adr/001-transformation-engine.md)** (Accepted)

---

## 7. Team-Grade Engineering Workflow

1. `main` always stays green; every module is built on a dedicated feature branch (e.g., `feat/mod-00-foundation`).
2. Pull requests trigger GitHub Actions CI running `ruff check`, `ruff format --check`, `sqlfluff`, and `pytest`.
3. Every raw dataset download verifies against the repo-pinned SHA-256 manifest (`manifests/freshretailnet_50k.sha256.json`, plus a local runtime copy under `data/raw/freshretailnet_50k/`) so any future run or reviewer reproduces byte-identical inputs.
