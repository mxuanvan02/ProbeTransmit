# Revise-2 Controlled Stress, Physical-Episode, Scaling & Energy Suites

Self-contained vectorized simulation scripts (`caw_vou_sim.py`, `run_experiments.py`, `generate_figures.py`, `test_revision2.py`) reproducing the controlled Revise-2 stress tests, physical-episode detection sweep, Theorem 1 selection-gap validation, runtime/memory scaling up to $N = 1000$, and CC2420 wake-up radio (WuR) energy sensitivity.

## Deterministic Seed Formulas

| Suite | Component | Seed Formula |
| --- | --- | --- |
| **Suite A** | Training + test trace generators (`A1`–`A4`) | `202601` (`A1`), `202602` (`A2`), `202603` + mismatch `202633` (`A3`), `202604` (`A4`) |
| **Suite A** | 50 paired window channel/probe draws | `seed = 1000 + w` for `w in 0..49` |
| **Suite A** | Circular moving-block bootstrap (`Block 2, 5, 10`) | `n_boot = 4000`, `seed = 42` |
| **Suite B** | Training AR(1)+ECDF fit | `seed = 202610` ($T_{\mathrm{train}} = 2000, N = 30$) |
| **Suite B** | 50 multi-excursion traces & paired channels | channel `seed = 2000 + w`, trace `seed = 2500 + w` (`w in 0..49`; exact 1330 episodes) |
| **Suite C** | `N = 30` profiling (`200` warm-up + `2000` timed) | trace `seed = 202620`, channel `seed = 3000` |
| **Suite C** | Scaling `N in {30, 50, 100, 200, 500, 1000}` | trace `seed = 202630 + N`, channel `seed = 4000 + N` |

## Commands

Run deterministically in single-threaded mode from the repository root:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
python3 revision2_suites/run_experiments.py

python3 revision2_suites/generate_figures.py
pytest -q revision2_suites/test_revision2.py
```

Verify checksums of exported artifacts:

```bash
(cd revision2_suites/results && shasum -a 256 -c SHA256SUMS.txt)
```

## Exported Artifacts (`results/`) & Manuscript Mapping

| File | Description | Revise-2 Manuscript / Supplement Mapping |
| --- | --- | --- |
| `suite_a_raw.csv` | 1000 per-window observations (4 scenarios × 5 policies × 50 windows) | Table V, Fig. 3(a) |
| `suite_a_block_bootstrap.csv` | 16 paired $\Delta$ differences with circular moving-block 95% CIs (`Block 2, 5, 10`, `4000` resamples) | Supplement Table VII |
| `suite_a_summary.json` | Suite A summary statistics, Wilcoxon/Holm tests, and moving-block CIs | Table V, Supplement Table VII |
| `suite_b_events.csv` | 7980 per-event physical-episode records (6 configs × 1330 identical-denominator episodes) | Supplement Table IV |
| `suite_b_summary.json` | Exact physical-episode outcomes (`Detected`, `Return`, `Censored`, conditional `Mean`/`P95`, `Age`) + Theorem 1 adversarial gap checks | Fig. 3(b), Fig. 5, Supplement Table IV |
| `suite_c_timed_slots.csv` | Raw per-slot timings (`2000` slots at `N = 30` + `240` slots per `N` in scaling) | Supplement Tables VIII–IX (host-dependent) |
| `suite_c_summary.json` | Component latency breakdown, scaling up to `N = 1000`, peak traced memory, CC2420 WuR sensitivity | Fig. 4, Supplement Tables VIII–X |
| `SHA256SUMS.txt` | SHA-256 checksum manifest over all result files in `results/` | Data & Code Availability |

## Scope Note

The matched-control synthetic stress suite (Main Table VI / Supplement Table V) and burst-budget exploration sweep (Supplement Table VI) from Revise 2 were generated with a separate synthetic generator script not yet archived in this repository; rather than fabricating substitute generators that would not reproduce exact manuscript numbers, this package only ships exact-reproducing suites and tests.
