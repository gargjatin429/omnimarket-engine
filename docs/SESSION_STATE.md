# Session State Checkpoint

Short, live handoff file updated after every milestone/commit so any fresh chat can resume with zero quality loss if quota runs out.

- **Updated:** 2026-12-29
- **Active Phase:** **Pillar 2 (`Cainiao-AI/LaDe`) — `P2-M3` Complete, Ready for `P2-M4`**
- **Current Branch:** `feat/p2-m3-lade-copula-conformal` (branched from `main` @ `68f4be7` after PR #9 squash-merge)
- **Last Commit:** `P2-M3` zero-leakage features, 4D R-Vine Copula, 3-tier feature ablation, Mondrian CQR ETA & tests
- **Open PR:** None (`main` @ `68f4be7`, PRs #1–#9 all merged; Linux CI **PASS** including `test_lade_delta_3x_write`)
- **Untracked Files (DO NOT COMMIT):** `GEMINI_AUDIT_REPORT.md`

## Completed
- Pillar 1 (Modules 0–6 + PR #8) & Pillar 2 Part 1 (`P2-M0`–`P2-M2`, PR #9): merged on `main` (`68f4be7`).
- **`P2-M3` (`feat/p2-m3-lade-copula-conformal`, `434.76s` full-scale local CPU, `50/50` pytest green):**
  - **Zero-Leakage Features (`10,650,805` rows):** Strict temporal split (`Train 0501-0831: 6.49M` / `Cal 0901-0930: 1.94M` / `Test 1001-1031: 2.22M`), exact `O(N log N)` causal courier backlog event-sweep, strictly lagged H3 congestion (`< accept_ts`), and completed-before-today (`finish_date < accept_date`) Bayesian priors; proven bit-exact via counterfactual future-shift test.
  - **Out-of-Time Feature Ablation (`2.22M` Oct orders):** Tier 1 Haversine MAE `122.14m` -> Tier 2 `+H3/AOI/Backlog` **`115.68m` (`+5.29%` MAE lift, `-15.1%` MedAE, `R2 0.0716->0.1052`)** -> Tier 3 `+OSM Roads` `116.48m` (`RMSE` `264.17->263.99m`, honest `-0.70%` MAE tradeoff because AOI history absorbs static street density).
  - **90% Conformal ETA (`2.22M` Oct orders):** **SOTA Mondrian CQR (`30` strata)** achieves **`89.76%`** global coverage, **`0%`** negative bounds, best **Winkler Score `705.2`** (`-23.6%` vs. Global MAPIE `922.5`, `-20.5%` vs. Fair Gaussian `886.9`, `-10.9%` vs. Fair LogNormal `791.8`), and `89.18%–90.64%` across 9/10 city-scenarios (`delivery_jl` `n=1,089` at `84.30%`).
  - **4D R-Vine Copula (`624,538` H3-hours):** Beats Fair Gaussian by **`+756.35` OOT Log-Likelihood** (`66,150.1` vs `65,393.7`, Train BIC `-13,796.5`); synthetic Gumbel ground-truth test passes; honest bulk-vs-tail Skeptic finding documented (`BB8(180)` wins global density while under-predicting raw `q95` 3-way corner vs. Gaussian `-24.6%` & Naive Indep `-94.8%`).

## Exact Next Steps
1. User completes `P2-M3` check-in.
2. Start **`P2-M4` (`feat/p2-m4-lade-erlangx-staffing`)**: Stationary **Erlang-C** vs. **Time-Varying Erlang-X** (abandonment/SLA-timeout + MOL/SIPP) + **HiGHS MILP Courier Shift Scheduling** + **Empirical Bayes Beta-Binomial Shrinkage** for noisy low-volume courier/H3 SLA breach rates.

## Known Environment Notes
- DuckDB capped at `4GB` / `8` threads; `OPENBLAS_NUM_THREADS=4` for heavy numeric jobs.
- Local pytest: `.venv\Scripts\pytest.exe -k "not delta_3x" -q` (Windows sandbox blocks `deltalake` writes; Linux CI runs all tests).
- Network commands (`git pull/push`, HF downloads, `gh`) require unsandboxed execution when blocked.
