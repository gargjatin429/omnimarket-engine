# Pillar 2 Plan — `Cainiao-AI/LaDe` (Last-Mile Fulfillment & Geospatial Economics)

> **Scope:** End-to-end fulfillment lakehouse, geospatial warehouse, asymmetric tail-risk modeling, queueing/staffing optimization, and Power BI Control Tower over **10.68M real last-mile delivery & pickup logs** (`100%` local CPU, zero GPU, zero cloud, zero silent subsampling). Pillar 1 (`FreshRetailNet-50K`) remains untouched and green.

---

## 1. Verified Source Dataset (`Cainiao-AI/LaDe`)

Verified live against Hugging Face API (`2026-12-29`): **public**, **not gated**, **`Apache-2.0`** license (zero auth token required).

| Sub-dataset | Files (5 Cities: `hz`, `sh`, `cq`, `yt`, `jl`) | Verified Size | Scale & Key Fields |
| :--- | :--- | ---: | :--- |
| **`LaDe-D` (Delivery)** | `delivery/delivery_{hz,sh,cq,yt,jl}.csv` | **696.30 MB** | ~4.51M rows, 17 cols: `order_id`, `region_id`, `city`, `courier_id`, `lng/lat`, `aoi_id`, `aoi_type`, `accept_time`, `accept_gps_*`, `delivery_time`, `delivery_gps_*`, `ds` |
| **`LaDe-P` (Pickup)** | `pickup/pickup_{hz,sh,cq,yt,jl}.csv` | **988.67 MB** | ~6.14M rows, 19 cols: same core + **`time_window_start`**, **`time_window_end`** (real SLA windows), `pickup_time`, `pickup_gps_*` |
| **Road Network** | `road-network/roads.csv` | **231.75 MB** | `531,280` road segments (EPSG:3857 Web Mercator WKT) — inverse-projected to WGS-84 → H3 Res 8 for 100% H3-joinable road-friction features in `P2-M3` |
| **20s GPS Trajectories** | `courier_detailed_trajectory.zip` (`160.01 MB`) + `data_with_trajectory_20s/courier_detailed_trajectory_20s.pkl.xz` (`438.66 MB`) | **598.67 MB** | `51.12M` 20s pings (`2,076` MD5 `postman_id`s, `ds 0318–0420`, planar meters) — **0% direct join overlap** with May–Oct `courier_id`s; used as an independent courier kinematics benchmark (stationary-dwell % vs. active-transit %) in `P2-M2`+ |
| **Core Pillar 2 Scope** | **13 non-redundant files** | **2,515.39 MB (~2.52 GB)** | Full 10.68M packages + 5-city road network + 20s trajectories |
| *Excluded (Redundant)* | `delivery_five_cities.csv` (`135.5 MB`), `pickup_five_cities.csv` (`154.1 MB`), `*_five_cities.pkl.xz` (`75.4 MB`) | *365.0 MB* | Redundant subsets of the 10 city CSVs (skipped) |

**Live-Peek Data Quirks Caught Early (2 KB HTTP Range inspection):**
1. **Header vs. README mismatch:** Live CSVs use `order_id` (README calls it `package_id`).
2. **Yearless timestamps:** Timestamps are `MM-DD HH:MM:SS` (`ds` = `MMDD`, e.g., `0925`). In `P2-M0`, we empirically check day-of-week volume signatures and lock an explicit documented reference year (`2022`) for weekend/holiday calendars.
3. **Mixed null encodings:** `delivery_jl.csv` emits literal `nan` for missing GPS while `pickup_jl.csv` emits empty CSV fields (`,,,`).
4. **GPS clock skew & early pickups:** Observed `accept_gps_time < accept_time` (clock/ping lag) and `pickup_time < time_window_start` (early completion before promised SLA window opens).

---

## 2. Reusable Infrastructure & Guardrails (Inherited from Pillar 1)

- **Python & CI:** Python 3.12 (`uv.lock`), Ruff, SQLFluff (DuckDB), `pytest` (local `-k "not delta_3x"`, full suite on Linux CI). New Pillar 2 deps (`h3`, `cryptography`, and `pyvinecopulib` if Windows wheel builds cleanly—else exact SciPy/NumPy bivariate Clayton/Gumbel/Student-t R-Vine cascade) verified in `P2-M0`.
- **Compute Caps:** DuckDB capped at **`4GB` / `8` threads** (`concurrent_tasks=1`), `OPENBLAS_NUM_THREADS=4`, Polars streaming + ADBC zero-copy (never load 10.7M rows into pandas).
- **Clean Isolation:** Pillar 2 code lives under `src/omnichannel/fulfillment/` (or `tests/test_p2_*.py`) with a dedicated `data/lade.duckdb` / `lade_silver` & `lade_gold` SQLMesh namespace and `manifests/lade_10m.sha256.json` so Pillar 1 artifacts and tests are never disturbed.
- **Anti-Shortcut & Epistemic Hygiene:** Every module delivers (1) plain-English intuition, (2) ~20-row hand-verifiable `pytest` toy proof, (3) Naive vs. SOTA full-10.7M benchmark, (4) strict `[Empirical Fact]` / `[Causal Estimate]` / `[Calibrated Simulation]` tags, and (5) Skeptic Audit + 2–3 check-in questions.

---

## 3. Pillar 2 Module Roadmap (`P2-M0` → `P2-M5`)

| Module & Branch | Layer(s) | Naive Baseline vs. SOTA Upgrade | Core Deliverables & Gates |
| :--- | :--- | :--- | :--- |
| **`P2-M0`**<br>`feat/p2-m0-lade-foundation` | Foundation & Raw Audit | Naive raw CSV load (silent `nan`/clock-skew corruption) vs. streaming type-safe audit | SHA-256 downloader (`10` CSVs, `1.68 GB`), `manifests/lade_10m.sha256.json`, full 10.7M streaming raw audit (exact row counts, GPS nullity, clock skew, DOW/year check), new dep verification (`h3`, `cryptography`, `pyvinecopulib`), 20-row clock-skew toy proof. |
| **`P2-M1`**<br>`feat/p2-m1-lade-bronze-privacy` | Layer 2 (Bronze + Privacy + H3) | Plaintext raw GPS Parquet vs. **AES-256-GCM Envelope Encryption & Crypto-Shredding PII Vault** + **Uber H3** (`Res 7/8/9`) | Polars streaming + ADBC zero-copy to DuckDB, Pandera contracts + `bronze_quarantine`, per-courier/stop `pii_key_vault` proving `O(1)` Right-to-be-Forgotten erasure while keeping H3 analytics intact, Delta 3.x + SHA-256 Merkle manifest, H3/Hilbert spatial clustering & Bloom filter benchmarks. |
| **`P2-M2`**<br>`feat/p2-m2-lade-sqlmesh-geospatial` | Layers 3–4 (Silver & Gold SQLMesh) | Naive raw elapsed minutes (`finish - accept`) vs. **Business-Hour Dwell Math** (stripping nights, weekends, holidays) + GPS clock-skew surgery | SQLMesh VDE (`dev` → zero-copy `prod`), `stg_lade_events`, `int_business_hour_dwell`, `fact_fulfillment_sla` (order-leg grain), `fact_h3_hourly_ops` (H3 × hour grain), `dim_h3_zone`/`dim_courier`/`dim_aoi`, `LaDe-P` SLA breach decomposition (early vs. on-time vs. late), SQLGlot AST lineage, Semantic YAML, INT64/DECIMAL conservation & zero-leakage audits. |
| **`P2-M3`**<br>`feat/p2-m3-lade-rvine-conformal-eta` | Layer 5A (Tail Risk & Conformal ETA) | Independent Gaussian/LogNormal delay model vs. **R-Vine Pair-Copula** (Clayton/Gumbel/Student-t upper-tail co-crash) + **Mondrian Conformal ETA** | Quantifies joint tail risk when H3 arrival bursts, courier backlog, and distance co-spike (showing naive tail underestimation); temporal-split `LightGBM + MAPIE` Mondrian 90% ETA intervals across cities & `aoi_type` strata with zero temporal leakage. |
| **`P2-M4`**<br>`feat/p2-m4-lade-erlangx-staffing` | Layer 5B (Queueing & Staffing OR) | Stationary **Erlang-C** (flat rate, zero abandonment) vs. **Time-Varying Erlang-X** (SLA timeout/abandonment + MOL/SIPP) + **HiGHS MILP Shift Scheduling** | Hourly/15-min H3 arrival & service-rate calibration; compares Erlang-C vs. Erlang-X staffing cost & SLA miss rate; HiGHS integer shift-block optimizer (`[Calibrated Simulation]` wage & penalty sliders); Empirical Bayes Beta-Binomial shrinkage for noisy low-volume courier/H3 breach rates. |
| **`P2-M5`**<br>`feat/p2-m5-lade-bi-redteam` | Layers 6–7 (PBIP/TMDL & Red-Team QA) | Manual spreadsheet dashboards vs. Git-native **PBIP/TMDL Fulfillment Control Tower** (`< 350 MB` VertiPaq) + Hypothesis Red-Team | Lean Gold exports (H3-hourly & city-day; never 10.7M raw rows in VertiPaq), inline DAX `<svg>` dwell bullet charts & conformal ETA bars, What-If wage/SLA-penalty sliders, Tabular Editor `2.29.0` BPA (`0` violations), Hypothesis metamorphic tests (crypto-shredding invariance, Erlang-X monotonicity, dwell additivity), Incident Triage gates, living docs (`README`, `ARCHITECTURE`, `LEARNING_GUIDE`, `CASE_STUDY`). |

---

## 4. Locked Architectural Decisions (`2026-12-29`)

1. **Power BI Semantic Model Layout (`P2-M5`):** Dedicated Pillar 2 PBIP project (`bi/omnimarket_fulfillment/`) so Pillar 1 (`170.3 MB`) and Pillar 2 each stay well below `350 MB` VertiPaq independently.
2. **Dataset Scope (`~2.52 GB`, non-redundant):** All 10 city CSVs (`1.68 GB`) + `road-network/roads.csv` (`231.8 MB`) + 20s GPS trajectories (`598.7 MB`), streamed/chunked strictly inside the 4 GB DuckDB / 16 GB RAM envelope. Redundant `*_five_cities.*` subsets are skipped.
3. **Reference Calendar Year:** Provisionally locked to **`2022`** and validated empirically via day-of-week volume signatures in `P2-M0`.
