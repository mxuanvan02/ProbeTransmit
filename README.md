# ProbeTransmit: Threshold-Aware Probe-Then-Transmit Scheduling for Threshold-Critical IoT Monitoring

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](requirements.txt)

Reference code, processed benchmark tables, and reproducibility scripts for the manuscript:

> **Threshold-Aware Probe-Then-Transmit Scheduling for Threshold-Critical IoT Monitoring**

## Overview & Method

**Unified CAW-VoU** schedules bandwidth-constrained threshold-critical IoT monitoring across two per-slot stages—lightweight metadata probing ($|\mathcal{P}(t)| \le B_{\mathrm{pr}}$) followed by full-payload transmission ($|\mathcal{U}(t)| \le B_{\mathrm{pay}}$)—by coupling five components around a single persistent belief state and bounded Value of Update (VoU) functional:

1. **Decoupled Persistent Belief & Student-$t$ Fusion:** Propagates AR(1) state beliefs independently of held payloads $X_i^{\mathrm{rep}}(t)$ and fuses noisy Stage-1 metadata via 2-iteration IRLS Student-$t_\nu$ ($\nu = 3$) updates without overwriting $X_i^{\mathrm{rep}}(t)$.
2. **Bounded Multi-Horizon ECDF Exit Risk:** Scores tracking gap ($\mathrm{TrackGap}_i \le G_{\max} = 1.0$) plus stale-while-safe threshold-exit probability ($\lambda_{\mathrm{safety}} = 6.0$) via $O(\log m)$ binary search on pooled pre-sorted multi-horizon training residuals ($h = 4$), bounding urgency within $[0, 7.0]$ ($\Delta V = 7.0$).
3. **Shadow-Price VoI Probing:** Ranks Stage-1 probes by expected Stage-2 admission improvement around the prior shadow price $\theta(t)$ using $Q = 7$ historical ECDF quantiles.
4. **Gilbert–Elliott Bayesian Channel Filtering:** Tracks per-link bursty Markov channel states conditioned strictly on Stage-2 delivery outcomes $o_i(t)$ with anti-blacklisting floor $p_{\min} = 0.25$.
5. **Grace-Period Accumulating Debt:** Applies zero debt during a quiet grace interval ($c = 2.0$, $w_{\mathrm{debt}}^{\mathrm{pr}} = 0.05$, $w_{\mathrm{debt}}^{\mathrm{pay}} = 1.0$) before ramping linearly to guarantee closed-form worst-case selection-gap deadlines (**Theorem 1**).

## Repository Structure

```text
revision2_suites/        All 5 Revise-2 controlled suites (Suite A stress + moving-block bootstrap,
                         Suite B 1265-episode physical detection & Theorem 1 checks,
                         Suite C profiling/matched scaling up to N = 1000 & CC2420 WuR sensitivity,
                         Suite D 4-regime matched component controls, Suite E burst-budget exploration),
                         9 regression tests (test_revision2.py), 11 exported CSV/JSON logs, and SHA256SUMS.txt
src/probe_transmit/      Real-trace benchmark simulator, Gilbert-Elliott channel filter, AR(1) forecast, and policies
policies/                Real-trace baselines (AoII, VarRed, Whittle, MaxWeight, Drift-AoI, and index rules)
scripts/                 Real-trace evaluation, calibration, and figure-generation scripts
scripts/verify/          Lightweight synthetic smoke-verification CLI
tests/                   Pytest unit and smoke suite for the real-trace simulator
docs/                    Processed summary CSV tables from the real-trace benchmark evaluations (20 CSVs)
data/raw/                Compact preprocessed sensor panels (Intel, Beijing, KETI) and connectivity metadata
```

## Quick Start

### 1. Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH="$PWD/src:$PWD:$PWD/scripts"
```

### 2. Run Revise-2 Controlled Suites & Regression Tests

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
python3 revision2_suites/run_experiments.py

python3 revision2_suites/generate_figures.py
pytest -q
```

Verify exported Revise-2 artifact checksums:

```bash
(cd revision2_suites/results && shasum -a 256 -c SHA256SUMS.txt)
```

### 3. Smoke Verification & Real-Trace Figures

```bash
python3 scripts/verify/probe_transmit_verify.py --quick
python3 scripts/plot_all_figures.py
```

## Revise-2 Controlled Suites (`revision2_suites/`)

See [`revision2_suites/README.md`](revision2_suites/README.md) for exact seed formulas and file schemas.

| Suite / Artifact | Reproduces | Revise-2 Manuscript / Supplement |
| --- | --- | --- |
| **Suite A** (`suite_a_raw.csv`, `suite_a_summary.json`, `suite_a_block_bootstrap.csv`) | 4 non-ideal stress tests (50 paired windows) + circular moving-block bootstrap (`Block 2, 5, 10`, `4000` resamples) | Table V, Fig. 3(a), Supplement Table VII |
| **Suite B** (`suite_b_events.csv`, `suite_b_summary.json`) | Exact 1265-episode physical detection sweep (`Detected`, `Return`, `Censored`, conditional `Mean`/`P95`, `Age`) + Theorem 1 adversarial gap validation | Fig. 3(b), Fig. 5, Supplement Table IV |
| **Suite C** (`suite_c_timed_slots.csv`, `suite_c_summary.json`) | Single-threaded component profiling, matched-parameter scaling up to `N = 1000`, peak traced memory (`tracemalloc`), CC2420 WuR sensitivity (`0.2135` vs. `0.3479 mJ/slot`, `+38.6%`) | Fig. 4, Supplement Tables VIII–X |
| **Suite D** (`suite_d_raw.csv`, `suite_d_summary.json`) | 5 matched component controls across 4 independent physical regimes (`Gaussian`, `Heavy tail`, `Bursts`, `Noisy meta.`, 50 replicates each), bootstrap CIs (`seed = 9000`), Holm rank tests | Table VI, Supplement Table V |
| **Suite E** (`suite_e_budget.csv`, `suite_e_summary.json`) | Burst-budget exploration (`(0,4)`, `(2,4)`, `(4,4)`, `(0,8)`) on the shared 50 independent burst replicates | Section VI-F, Supplement Table VI |
| **Regression Tests** (`test_revision2.py`) | 9 unit/regression checks covering physical-episode edge cases, `t=0` init semantics, denominator invariance, Theorem 1 ($\Delta V = 0$), CC2420 energy, matched controls, and split-safe `expand_virtual_loops` | Data & Code Availability |

> **Reproducibility note:** All deterministic numerical quantities across Suites A–E (`suite_a_*`, `suite_b_*`, `suite_d_*`, `suite_e_*`, CC2420 energy, scaling loss reductions) and split-safe Intel scalability (`docs/exp2_scalability_summary.csv`, Table VII) match the Revise-2 manuscript and supplement exactly. Timing observations (`suite_c_timed_slots.csv`, `suite_c_summary.json`) are host-dependent (reported on Apple M1 Pro, macOS arm64, Python 3.12.12, NumPy 2.3.5).

## Real-Trace Benchmark Codebase (`src/`, `policies/`, `scripts/`, `docs/`)

This repository also preserves the real-trace benchmark scripts and 20 processed summary CSV tables (Intel Berkeley, Beijing PRSA, KETI Smart-Building) used for the retained legacy real-trace summaries (Revise-2 Main Tables III–IV, Supplement Tables I–III). Run any script from the repository root with `PYTHONPATH="$PWD/src:$PWD:$PWD/scripts"`:

| Script | Output (`docs/`) | Scope |
| --- | --- | --- |
| `scripts/val_grace_calibration.py` | Console validation sweep | Validation calibration on Intel `[2000, 6000)` (`c = 2.0`) |
| `scripts/val_hyperparam_calibration.py` | Console validation sweep | Debt weight calibration (`w_debt^pr = 0.05`, `w_debt^pay = 1.0`) |
| `scripts/exp1_unified_sota.py` | `exp1_intel_sota_summary.csv`, `exp1_intel_exogenous_excursion_summary.csv`, `exp1_intel_ablation_safeharbor.csv`, `exp1_intel_danger_ablation.csv`, `exp1_val_tuned_baselines.csv`, `exp1_cross_dataset_summary.csv`, `exp1_singlethread_runtime.csv` | Legacy Intel / Beijing / KETI SOTA, ablations, and runtime summaries |
| `scripts/exp2_scalability_sensitivity.py` | `exp2_scalability_summary.csv`, `exp2_sensitivity_summary.csv` | Scalability and 4-factor sensitivity sweeps |
| `scripts/exp3_realistic_channels.py` | `exp3a_intel_connectivity_summary.csv`, `exp3b_correlated_fading_summary.csv` | Empirical Intel connectivity and correlated fading |
| `scripts/exp4_volatile_regime.py` | `exp4_volatile_summary.csv` | Volatility $\varepsilon$-crossover under Gaussian & Student-$t_3$ |
| `scripts/exp5_energy_wakeup.py` | `exp5_energy_pareto.csv` | IEEE 802.15.4 / CC2420 WuR energy–safety Pareto frontier |
| `scripts/exp6_r35_probe_loss_and_keti_ablation.py` | `exp6_keti_ablation.csv`, `exp6_probe_loss_sweep.csv`, `exp6_student_t_heavy_tail.csv` | KETI ablation, Student-$t$ check, Stage-1 probe erasure sweeps |
| `scripts/theory_debt_validation.py` | `theory_debt_theorem2.csv`, `theory_debt_prop3.csv`, `theory_debt_intel.csv` | Selection-gap deadline checks (Theorem 1) |
| `scripts/theory_two_stage_bridge.py` | `theory_two_stage_bridge.csv` | Separate finite-state comparison surrogate LP upper bound (Supplement Section I / Theorem S1; FTVA attainability withdrawn in Revise 2) |
| `scripts/compute_effective_rank.py` | Console effective-rank table | Singular-value effective rank across datasets |
| `scripts/verify_vou_lemma.py` | Console analytical check | Analytical verification of VoU properties |
| `scripts/plot_all_figures.py` | `figures/*.pdf` | Legacy benchmark figure regeneration |

## Reproducibility & Integrity Notes

- **Revise-2 Controlled Suites (`revision2_suites/`):** All 9 deterministic artifacts (`suite_a_*`, `suite_b_*`, `suite_d_*`, `suite_e_*`) plus all deterministic fields of `suite_c_summary.json` (`ecdf_mem_MB`, `caw_loss_mean`, `maxaoi_loss_mean`, `loss_reduction_pct`, `energy_sensitivity`) reproduce **byte-for-byte identically** in a clean-room single-threaded run (`OMP_NUM_THREADS=1`). Runtime timings (`suite_c_timed_slots.csv`, `suite_c_summary.json`) are host-dependent (reported on Apple M1 Pro, macOS arm64, Python 3.12.12, NumPy 2.3.5: `0.298 ms/slot` at `N = 30`, `1.212 ms/slot` at `N = 1000`).
- **Archived Legacy Real-Trace Summaries (`src/`, `policies/`, `scripts/`, `docs/`):**
  - `CAW-VoU` uses deterministic `np.lexsort` tie-breaking and reproduces `docs/exp1_intel_sota_summary.csv` (`loss = 0.00127258`) to machine precision (`<= 1e-15`) across x86_64 and ARM64.
  - Several archived legacy comparators (`MaxAoI`, `MaxWeight-VoU`, `AoII-belief`) use tie-unbroken `np.argsort` in `topk()`, which makes them sensitive (`8.7%–15.4%`) to NumPy sorting order on equal-score ties across NumPy versions/architectures (explaining the `(N=30, B=4)` baseline differences between historical `docs/exp1_intel_sota_summary.csv` and regenerated split-safe `docs/exp2_scalability_summary.csv`).
  - Known legacy baseline quirks preserved verbatim for historical fidelity (and why Revise-2 isolates components cleanly in `revision2_suites/` Suite D instead): `policies/whittle_baseline.py` collapses Stage-2 variance (`var_eff = 1e-6`) on probed arms inside `Whittle-heuristic`; `policies/maxweight_baseline.py` double-counts per-slot arrivals and ignores `debt_mode`/`grace_mult` in `exp1_unified_sota.py`'s validation grid; and `simulator.py` increments `state.age` after `policy.step()`.
  - `docs/exp1_singlethread_runtime.csv` reports the legacy Apple Silicon single-threaded timings cited in Revise-2 Section IV-F and Supplement Tables I–II (`0.56 ms/slot` vs. `34.49 ms/slot` for persistent-filter Whittle).
- **CSV identifiers & raw logs:** In `exp1_intel_sota_summary.csv` and `exp1_cross_dataset_summary.csv`, `DT+AoI` and `DT+AoI+debt` correspond to `Drift-AoI` and `Drift-AoI+debt` in the manuscript tables. Full per-window logs (`docs/*_raw.csv`) are excluded from version control via `.gitignore` (only the 20 compact summary CSVs are tracked under `docs/`).

## Datasets & Provenance

Raw third-party datasets can be obtained from their original public archives:
- **Intel Berkeley Research Lab** (`intel_panel_30motes.npy`, `intel_panel_12motes.npy`, `mote_locs.txt`, `connectivity.txt`)
- **Beijing Multi-Site Air Quality / PRSA** (`beijing_temp_panel.npy`)
- **KETI Smart-Building** (`keti_clean_panel.npy`)

Only the compact preprocessed NumPy panels needed to run the scripts (`data/raw/`) and the 20 summary CSV tables (`docs/`) are distributed here. See [`data/README.md`](data/README.md) for dataset provenance, splits, and safe bands.

## Citation

If you use this codebase or dataset artifacts in academic research, please cite via [`CITATION.cff`](CITATION.cff) or the following BibTeX entry:

```bibtex
@article{mai2026probetransmit,
  author  = {Mai, Xuan Van and Le, Duc Minh Phuong and Dang, Tri Nguyen and Truong, Khanh Duy and Nguyen, Hoang Son and Nguyen, Tuong Tri},
  title   = {Threshold-Aware Probe-Then-Transmit Scheduling for Threshold-Critical {IoT} Monitoring},
  year    = {2026},
  note    = {Reference software: \url{https://github.com/mxuanvan02/ProbeTransmit}}
}
```

## Acknowledgment

Supported by Hue University under Grant No. `DHH2025-19-07`.

## License

Released under the [MIT License](LICENSE).
