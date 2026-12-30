# ProbeTransmit: Threshold-Aware Probe-Then-Transmit Scheduling for Threshold-Critical IoT Monitoring

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](requirements.txt)

Self-contained reproducibility package for the controlled Revise-2 experimental suites in:

> **Threshold-Aware Probe-Then-Transmit Scheduling for Threshold-Critical IoT Monitoring**

## Method Overview

**CAW-VoU** schedules bandwidth-constrained threshold-critical IoT monitoring across two per-slot stages—lightweight metadata probing ($|\mathcal{P}(t)| \le B_{\mathrm{pr}}$) followed by full-payload transmission ($|\mathcal{U}(t)| \le B_{\mathrm{pay}}$)—by coupling five components around a single persistent belief state and bounded Value of Update (VoU) functional:

1. **Decoupled Persistent Belief & Student-$t$ Fusion:** Propagates AR(1) state beliefs independently of held payloads $X_i^{\mathrm{rep}}(t)$ and fuses noisy Stage-1 metadata via 2-iteration IRLS Student-$t_\nu$ ($\nu = 3$) updates without overwriting $X_i^{\mathrm{rep}}(t)$.
2. **Bounded Multi-Horizon ECDF Exit Risk:** Combines tracking gap ($\mathrm{TrackGap}_i \le G_{\max} = 1.0$) with stale-while-safe threshold-exit probability ($\lambda_{\mathrm{safety}} = 6.0$) via $O(\log m)$ binary search on pooled pre-sorted multi-horizon training residuals ($h = 4$), bounding urgency within $[0, 7.0]$ ($\Delta V = 7.0$).
3. **Shadow-Price VoI Probing:** Ranks Stage-1 probes by expected Stage-2 admission improvement around the prior shadow price $\theta(t)$ using $Q = 7$ historical ECDF quantiles.
4. **Gilbert–Elliott Bayesian Channel Filtering:** Tracks per-link bursty Markov channel states conditioned strictly on Stage-2 delivery outcomes $o_i(t)$ with anti-blacklisting floor $p_{\min} = 0.25$.
5. **Grace-Period Accumulating Debt:** Applies zero debt during a quiet grace interval ($c = 2.0$, $w_{\mathrm{debt}}^{\mathrm{pr}} = 0.05$, $w_{\mathrm{debt}}^{\mathrm{pay}} = 1.0$) before ramping linearly to guarantee closed-form worst-case selection-gap deadlines (**Theorem 1**).

## Repository Layout

```text
caw_vou_sim.py        Vectorized CAW-VoU & baseline simulator, physical-episode evaluator,
                      circular moving-block bootstrap, and Holm/Wilcoxon utilities
run_experiments.py    Deterministic runner for all five Revise-2 suites (Suites A–E)
generate_figures.py   Publication-ready IEEE figure generator (outputs to figures/)
test_revision2.py     10 regression tests (episodes, t=0 init, Theorem 1, energy, causality)
results/              11 exported raw/summary CSV & JSON artifacts + SHA256SUMS.txt
requirements.txt      Minimal Python dependencies (numpy, pandas, scipy, matplotlib, pytest)
```

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Run all five controlled suites deterministically (single-threaded)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
python3 run_experiments.py

# 2. Generate publication figures into figures/
python3 generate_figures.py

# 3. Run regression tests & verify exported SHA-256 checksums
pytest -q
(cd results && shasum -a 256 -c SHA256SUMS.txt)
```

## Timing & Horizon Convention (Algorithm 1)

Every evaluation window slice has shape `(T_eval + 1, N)`: index `0` is the $t = 0$ initialization state $X(0)$ (`X_rep = mu = X_true[0]`, `sig2 = 0`, `a_phys = a_pr = a_pay = 0`), and slots `t = 1 .. T_eval` are the `T_eval = 240` active scheduling slots using aligned ECDF horizon $k_i^- = \min(a_i + 1, h)$.

## Deterministic Seed Formulas

| Suite | Component | Seed Formula |
| --- | --- | --- |
| **Suite A** | Training + test trace generators (`A1`–`A4`) | `202601` (`A1`), `202602` (`A2`), `202603` + mismatch `202633` (`A3`), `202604` (`A4`) |
| **Suite A** | 50 paired adjacent-window channel/probe draws | `seed = 1000 + w` for `w in 0..49` |
| **Suite A** | Circular moving-block bootstrap (`Block 2, 5, 10`) | `n_boot = 4000`, `seed = 42` |
| **Suite B / D (`Bursts`) / E** | Shared matched burst population + `2000`-slot burst-free train | `train_seed = 202610` |
| **Suite B / D (`Bursts`) / E** | 50 independent burst replicates & paired channels | channel `seed = 2000 + w`, trace `seed = 2500 + w` (`w in 0..49`; `1265` episodes) |
| **Suite C** | `N = 30` profiling (`200` warm-up + `2000` timed slots) | trace `seed = 202620`, channel `seed = 3000` |
| **Suite C** | Matched-parameter scaling `N in {30, 50, 100, 200, 500, 1000}` | train/profile `seed = 202630 + N`, channel `seed = 4000 + N`; loss eval trace `5000 + 100*N + r`, channel `6000 + r` |
| **Suite D** | `Gaussian` / `Heavy tail` / `Noisy meta.` train & 50 independent replicates | train `202641 / 202642 / 202644`; channels `7000+w / 7100+w / 7300+w`; traces `7500+w / 7600+w / 7800+w` |
| **Suite D** | Pointwise paired-mean bootstrap CIs | `n_boot = 4000`, `seed = 9000` |

## Exported Artifacts (`results/`) & Manuscript Mapping

| File | Contents | Manuscript / Supplement |
| --- | --- | --- |
| `suite_a_raw.csv` | `1000` per-window observations (4 non-ideal regimes × 5 policies × 50 windows) | Table V, Fig. 3(a) |
| `suite_a_block_bootstrap.csv` | `16` paired $\Delta$ differences with circular moving-block 95% CIs (`Block 2, 5, 10`, `4000` resamples) | Supplement Table VII |
| `suite_a_summary.json` | Suite A summary statistics, Wilcoxon/Holm tests, and moving-block CIs | Table V, Supplement Table VII |
| `suite_b_events.csv` | `7590` per-event physical-episode records (6 debt configs × 1265 identical-denominator episodes) | Supplement Table IV |
| `suite_b_summary.json` | Exact physical-episode outcomes (`Detected`, `Return`, `Censored`, conditional `Mean`/`P95`, `Age`) + Theorem 1 adversarial checks | Fig. 3(b), Fig. 5, Supplement Table IV |
| `suite_c_timed_slots.csv` | Raw per-slot timings (`2000` slots at `N = 30` + `240` slots per `N` in scaling) | Supplement Tables VIII–IX (host-dependent) |
| `suite_c_summary.json` | Component latency breakdown, matched scaling up to `N = 1000`, peak traced memory (`tracemalloc`), CC2420 WuR sensitivity (`0.2135` vs. `0.3479 mJ/slot`, `+38.6%`) | Fig. 4, Supplement Tables VIII–X |
| `suite_d_raw.csv` | `1000` per-replicate observations (4 regimes × 5 matched variants × 50 independent replicates) | Table VI, Supplement Table V |
| `suite_d_summary.json` | Matched component controls, pointwise paired-mean bootstrap CIs, and 4-contrast Holm rank tests | Table VI, Supplement Table V |
| `suite_e_budget.csv`, `suite_e_summary.json` | Burst-budget exploration (`(0,4)`, `(2,4)`, `(4,4)`, `(0,8)`) on the shared 50 independent burst replicates (`0.06446` cross-table match) | Section VI-F, Supplement Table VI |
| `SHA256SUMS.txt` | SHA-256 checksum manifest for all 11 exported files in `results/` | Data & Code Availability |

## Scope & Reproducibility Notes

- **Byte-Exact Controlled Results:** All 9 deterministic artifacts (`suite_a_*`, `suite_b_*`, `suite_d_*`, `suite_e_*`) plus all deterministic fields in `suite_c_summary.json` (`ecdf_mem_MB`, `caw_loss_mean`, `maxaoi_loss_mean`, `loss_reduction_pct`, `energy_sensitivity`) reproduce **byte-for-byte identically** in a clean single-threaded run (`OMP_NUM_THREADS=1`).
- **Host-Dependent Timings:** `suite_c_timed_slots.csv` and runtime latency fields in `suite_c_summary.json` depend on host hardware/software (reported on Apple M1 Pro, macOS arm64, Python 3.12.12, NumPy 2.3.5: `0.298 ms/slot` at `N = 30`, `1.212 ms/slot` at `N = 1000`).
- **Legacy Real-Trace Summaries:** The historical Intel Berkeley, Beijing PRSA, and KETI Smart-Building tables retained in the manuscript and supplement (Main Tables III–IV, Supplement Tables I–III) are descriptive legacy summaries whose original paired raw logs, complete baseline configurations, and exact seed manifests were not supplied and are not reproduced by this controlled package.

## Citation

If you use this software or controlled experiment artifacts in academic research, please cite via [`CITATION.cff`](CITATION.cff) or:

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
