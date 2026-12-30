# ProbeTransmit

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](requirements.txt)

Reference implementation and controlled-experiment outputs for:

> **Threshold-Aware Probe-Then-Transmit Scheduling for Threshold-Critical IoT Monitoring**

## Repository Layout

```text
caw_vou_sim.py        CAW-VoU & baseline simulator, physical-episode evaluator, bootstrap/Holm stats
run_experiments.py    Deterministic runner for Suites A–E (writes to results/)
generate_figures.py   Publication figure generator (writes to figures/)
test_caw_vou.py       Unit tests (episodes, t=0 init, Theorem 1 bound, CC2420 energy, causality)
results/              Exported raw/summary CSV & JSON outputs + SHA256SUMS.txt
```

## Quick Start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Verify shipped artifact hashes and unit tests
(cd results && shasum -a 256 -c SHA256SUMS.txt)
pytest -q

# Regenerate all five controlled suites (single-threaded) and figures
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
python3 run_experiments.py
python3 generate_figures.py
```

## Mapping to Paper Tables & Figures

| Suite | Exported Files (`results/`) | Main Paper | Supplement |
| --- | --- | --- | --- |
| **Suite A** (Non-ideal stress + moving-block CIs) | `suite_a_raw.csv`, `suite_a_block_bootstrap.csv`, `suite_a_summary.json` | Table VII, Fig. 3(a) | Table VII |
| **Suite B** (1265-episode detection + Theorem 1) | `suite_b_events.csv`, `suite_b_summary.json` | Fig. 3(b), Fig. 4 | Table IV |
| **Suite C** (Profiling, scaling `N≤1000`, CC2420 energy) | `suite_c_timed_slots.csv`, `suite_c_summary.json` | Sec. IV-F, Table IX (`mJ/slot`), Fig. 5 | Tables VIII–X |
| **Suite D** (Matched component controls, 4 regimes) | `suite_d_raw.csv`, `suite_d_summary.json` | Table VI | Table V |
| **Suite E** (Burst-budget exploration) | `suite_e_budget.csv`, `suite_e_summary.json` | Sec. VI-F | Table VI |

## Notes

- **Window convention (Algorithm 1):** Each evaluation slice has shape `(T + 1, N)`: index `0` initializes $X(0)$ and slots `t = 1..T` are active scheduling slots (`T = 240` in Suites A, B, D, E) with ECDF horizon $k_i^- = \min(a_i + 1, h)$.
- **Reproducibility:** Suites A, B, D, E and all deterministic Suite C metrics reproduce byte-for-byte in single-threaded mode; runtime latencies and peak memory fields in `suite_c_timed_slots.csv` and `suite_c_summary.json` are host-dependent (reported on Apple M1 Pro, macOS arm64, Python 3.12.12, NumPy 2.3.5).
- **Archived real-trace tables:** Main Tables IV–V, VIII, Table IX (Intel `Loss` column), Table X, and Supplement Tables I–III (Intel Berkeley, Beijing PRSA, KETI) are archived descriptive summaries whose original paired raw logs are not distributed here.

## Citation

See [`CITATION.cff`](CITATION.cff) or cite:

```bibtex
@article{mai2026probetransmit,
  author  = {Mai, Xuan Van and Le, Duc Minh Phuong and Dang, Tri Nguyen and Truong, Khanh Duy and Nguyen, Hoang Son and Nguyen, Tuong Tri},
  title   = {Threshold-Aware Probe-Then-Transmit Scheduling for Threshold-Critical {IoT} Monitoring},
  year    = {2026},
  note    = {Code: \url{https://github.com/mxuanvan02/ProbeTransmit}}
}
```

Supported by Hue University under Grant No. `DHH2025-19-07`. Released under the [MIT License](LICENSE).
