# ProbeTransmit: Threshold-Aware Probe-Then-Transmit Scheduling for Safety-Critical IoT Monitoring

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](requirements.txt)

Official reference code, processed result tables, and reproducibility scripts for the manuscript:

> **Threshold-Aware Probe-Then-Transmit Scheduling for Safety-Critical IoT Monitoring**

## Overview & Method

**Unified CAW-VoU** schedules bandwidth-constrained safety-critical IoT monitoring across two per-slot stages—lightweight metadata probing ($|\mathcal{P}(t)| \le B_{\mathrm{pr}}$) followed by full-payload transmission ($|\mathcal{U}(t)| \le B_{\mathrm{pay}}$)—by coupling five components around a single persistent belief state and bounded Value of Update (VoU) functional:

1. **Decoupled Persistent Belief & Student-$t$ Fusion:** Propagates AR(1) state beliefs independently of held payloads $X_i^{\mathrm{rep}}(t)$ and fuses noisy Stage-1 metadata via 2-iteration IRLS Student-$t_\nu$ ($\nu = 3$) updates without overwriting $X_i^{\mathrm{rep}}(t)$.
2. **Bounded Multi-Horizon ECDF Exit Risk:** Scores tracking gap ($\mathrm{TrackGap}_i \le G_{\max} = 1.0$) plus stale-while-safe threshold-exit probability ($\lambda_{\mathrm{safety}} = 6.0$) via $O(\log m)$ binary search on pooled pre-sorted multi-horizon training residuals ($h = 4$), bounding urgency within $[0, 7.0]$ ($\Delta V = 7.0$).
3. **Shadow-Price VoI Probing:** Ranks Stage-1 probes by expected Stage-2 admission improvement around the prior shadow price $\theta(t)$ using $Q = 7$ historical ECDF quantiles.
4. **Gilbert–Elliott Bayesian Channel Filtering:** Tracks per-link bursty Markov channel states conditioned strictly on Stage-2 delivery outcomes $o_i(t)$ with anti-blacklisting floor $p_{\min} = 0.25$.
5. **Grace-Period Accumulating Debt:** Applies zero debt during a validation-calibrated quiet grace interval ($c = 2.0$, $w_{\mathrm{debt}}^{\mathrm{pr}} = 0.05$, $w_{\mathrm{debt}}^{\mathrm{pay}} = 1.0$) before ramping linearly to certify closed-form worst-case selection-gap deadlines (Theorem 2).

Optional variants—correlation-aware greedy probing (`corr. credit`), bounded fairness deficit (`bounded`), zero-grace accumulating debt ($c = 0$), and tail-severity VoU (`Severity VoU`)—are included for ablations and extreme-volatility sweeps.

## Key Headline Results

| Benchmark / Metric | Result | Comparison (two-sided paired Wilcoxon) | Reference |
| --- | --- | --- | --- |
| **Intel Primary ($N=30, B_{\mathrm{pr}}=B_{\mathrm{pay}}=4$)** | `0.00127` loss, `0.018%` missed vio. | `-88.0%` missed vio. vs. `MaxAoI`, `-91.3%` loss vs. `AoII-belief` | Table VI |
| **Single-Threaded Runtime (Apple Silicon)** | `0.56 ms/slot` | `62.3×` faster than baseline `Whittle-exact` (`35.19 ms/slot`) | Table III, VI |
| **IEEE 802.15.4 / CC2420 WuR Energy ($2\,\mu\mathrm{W}$)** | `0.2135 mJ/slot` at `(4, 4)` | `38.6%` energy savings vs. `All-Push`; `5.4×–11.5×` lower loss vs. iso-energy baselines | Fig. 7(b) |
| **Empirical Intel Links ($\mathrm{PRR}_i \in [0.090, 0.826]$)** | `0.00196` loss, `56.0` Max Age | Beats all 8 comparators at $p_{\mathrm{Holm}} \le 2.10 \times 10^{-6}$ | Table X |
| **Cross-Dataset (Beijing $n=50$; KETI $n=6$)** | Beijing `0.1735`; KETI `0.0060` | Ties debt-free VoU on Beijing (`p_Holm = 0.784`), beats non-VoU by `41%–64%`; ranks 1st on KETI | Table XI |

## Repository Structure

```text
src/probe_transmit/      Core simulator, Gilbert-Elliott channel filter, AR(1) forecast, safety metrics, and policies
policies/                Baselines (AoII, VarRed, Whittle, MaxWeight, Drift-AoI, and recent SOTA index rules)
scripts/                 Validation, evaluation, theory verification, and figure-generation scripts
scripts/verify/          Lightweight synthetic smoke-verification CLI
tests/                   Pytest unit and smoke suite (test_smoke.py, test_unified_v2.py)
docs/                    Processed summary CSV tables underlying all manuscript tables and figures (20 CSVs)
data/raw/                Compact preprocessed sensor panels and layout/connectivity metadata
revision2_suites/        Self-contained synthetic stress, burst-delay, scaling (N <= 1000), and WuR energy suites
```

## Quick Start

### 1. Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH="$PWD/src:$PWD:$PWD/scripts"
```

### 2. Smoke Tests & Instant Figure Regeneration

Run the unit/smoke test suite and synthetic verification CLI (no external downloads needed):

```bash
python3 scripts/verify/probe_transmit_verify.py --quick
pytest -q
```

Regenerate all five vector PDF figures (`fig_theory_lp_bridge.pdf`, `fig_volatile_crossover.pdf`, `fig_sensitivity.pdf`, `fig_channel_energy.pdf`, `fig_theory_debt.pdf`) directly into `figures/` (or pass `--out-dir <path>`) from the bundled summary tables under `docs/`:

```bash
python3 scripts/plot_all_figures.py
```

## Artifact-to-Manuscript Mapping

Run any experiment script from the repository root with `PYTHONPATH="$PWD/src:$PWD:$PWD/scripts"`. Re-running an experiment overwrites its corresponding CSVs under `docs/`.

| Script | Output (`docs/`) | Manuscript Mapping |
| --- | --- | --- |
| `scripts/val_grace_calibration.py` | Console validation sweep | Validation calibration on Intel `[2000, 6000)` (`c = 2.0`) |
| `scripts/val_hyperparam_calibration.py` | Console validation sweep | Debt weight calibration (`w_debt^pr = 0.05`, `w_debt^pay = 1.0`) |
| `scripts/exp1_unified_sota.py` | `exp1_intel_sota_summary.csv`, `exp1_intel_exogenous_excursion_summary.csv`, `exp1_intel_ablation_safeharbor.csv`, `exp1_intel_danger_ablation.csv`, `exp1_val_tuned_baselines.csv`, `exp1_cross_dataset_summary.csv`, `exp1_singlethread_runtime.csv` | Main SOTA (Table VI), Safe-Harbor & danger ablations (Table VII), val-tuned baselines (Table VIII), cross-dataset (Table XI), runtime (Table III) |
| `scripts/exp2_scalability_sensitivity.py` | `exp2_scalability_summary.csv`, `exp2_sensitivity_summary.csv` | Fixed vs. proportional scalability (Table IX) and 4-factor sensitivity sweeps (Fig. 6) |
| `scripts/exp3_realistic_channels.py` | `exp3a_intel_connectivity_summary.csv`, `exp3b_correlated_fading_summary.csv` | Empirical Intel connectivity (Table X) and correlated fading (Fig. 7a) |
| `scripts/exp4_volatile_regime.py` | `exp4_volatile_summary.csv` | Volatility $\varepsilon$-crossover under Gaussian & Student-$t_3$ (Section VI-D, Fig. 5) |
| `scripts/exp5_energy_wakeup.py` | `exp5_energy_pareto.csv` | IEEE 802.15.4 / CC2420 WuR energy–safety Pareto frontier (Section VI-F, Fig. 7b) |
| `scripts/exp6_r35_probe_loss_and_keti_ablation.py` | `exp6_keti_ablation.csv`, `exp6_probe_loss_sweep.csv`, `exp6_student_t_heavy_tail.csv` | KETI component ablation (Table VII), Student-$t$ heavy-tail check (Section VI-C), Stage-1 probe erasure sweeps (Section VI-F) |
| `scripts/theory_two_stage_bridge.py` | `theory_two_stage_bridge.csv` | Finite-$N$ WCMDP–LP ceiling & $O(1/\sqrt{N})$ convergence (Section V-B, Fig. 4) |
| `scripts/theory_debt_validation.py` | `theory_debt_theorem2.csv`, `theory_debt_prop3.csv`, `theory_debt_intel.csv` | Theorem 2 deadlines & Proposition 4 gap checks (Section VI-H, Fig. 8) |
| `scripts/compute_effective_rank.py` | Console effective-rank table | Singular-value effective rank across datasets (Table V) |
| `scripts/verify_vou_lemma.py` | Console analytical check | Verification of Lemma 1, Proposition 1, and Proposition 2 (Section V-A) |
| `scripts/plot_all_figures.py` | `figures/*.pdf` | Manuscript Figures 4–8 |

## Supplemental Synthetic & Stress Suites (`revision2_suites/`)

`revision2_suites/` provides a self-contained vectorized simulation package (`caw_vou_sim.py`, `run_experiments.py`, `generate_figures.py`) for controlled non-ideal stress tests, multi-excursion burst delay and adversarial selection-gap checks, component-level profiling/memory scaling up to $N = 1000$, and CC2420 WuR sensitivity:

```bash
OMP_NUM_THREADS=1 python3 revision2_suites/run_experiments.py
python3 revision2_suites/generate_figures.py
```

Outputs are written to `revision2_suites/results/` (`suite_a_raw.csv`, `suite_a_summary.json`, `suite_b_summary.json`, `suite_c_summary.json`), and `generate_figures.py` writes vector PDFs to `figures/`.

## Reproducibility & Environment Notes

- **Verified environments:** Canonical numerical CSVs in `docs/` were validated on single-threaded (`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`) x86_64 Linux (`Python 3.11.14`, `NumPy 2.4.6`, `SciPy 1.17.1`, `Pandas 3.1.1`) and Apple Silicon macOS (`Python 3.12.12`, `NumPy 2.3.5`, `SciPy 1.16.3`). All 20 summary CSVs match across architectures to machine precision (`<= 3.55e-15`) for every deterministic policy; for `CAW-VoU`, `np.lexsort` tie-breaking yields exact `0.0` cross-platform variance. Minor platform differences (`x86_64` vs. `ARM64` `np.argsort` on equal-score ties) affect only un-broken ties in baseline comparators during zero/low-erasure probe sweeps (`exp6_probe_loss_sweep.csv`).
- **Wall-clock timings:** `docs/exp1_singlethread_runtime.csv` reports the Apple Silicon single-threaded timings cited in Tables III and VI (`0.56 ms/slot` vs. `35.19 ms/slot`); re-running `exp1_unified_sota.py` refreshes wall-clock timings for the host CPU.
- **CSV identifiers & raw logs:** In `exp1_intel_sota_summary.csv` and `exp1_cross_dataset_summary.csv`, `DT+AoI` and `DT+AoI+debt` correspond to `Drift-AoI` and `Drift-AoI+debt` in the manuscript tables. Full per-window logs (`docs/*_raw.csv`) are excluded from version control and are regenerated locally when executing `exp1`–`exp4`.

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
  title   = {Threshold-Aware Probe-Then-Transmit Scheduling for Safety-Critical {IoT} Monitoring},
  year    = {2026},
  note    = {Reference software: \url{https://github.com/mxuanvan02/ProbeTransmit}}
}
```

## Acknowledgment

Supported by Hue University under Grant No. `DHH2025-19-07`.

## License

Released under the [MIT License](LICENSE).
