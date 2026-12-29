# Revise-2 Controlled Stress, Physical-Episode, Scaling, Matched-Control & Budget Suites

Self-contained vectorized simulation scripts (`caw_vou_sim.py`, `run_experiments.py`, `generate_figures.py`, `test_revision2.py`) reproducing **all five** controlled Revise-2 experimental suites:

- **Suite A:** 4 non-ideal & model-mismatch stress tests (`50` paired adjacent `240`-slot windows) + circular moving-block bootstrap sensitivity (`Block 2, 5, 10`, `4000` resamples).
- **Suite B:** Physical-episode detection sweep across `6` debt configurations (`1265` identical-denominator observed-onset episodes on `50` independent matched burst replicates) + fixed adversarial selection-gap validation of **Theorem 1**.
- **Suite C:** Single-threaded component latency profiling (`N = 30`, `200` warm-up + `2000` timed slots), matched-parameter scaling up to `N = 1000` (`100` warm-up + `240` timed slots), `tracemalloc` dynamic memory accounting, and CC2420 wake-up radio (WuR) energy sensitivity.
- **Suite D:** Matched component controls (`Full`, `Gaussian fusion`, `Prior-VoU probe`, `Both simpler`, `Age probe`) across `4` regimes (`Gaussian`, `Heavy tail`, `Bursts`, `Noisy meta.`, `50` independent physical replicates per regime) with pointwise paired-mean bootstrap CIs (`4000` resamples, `seed = 9000`) and 4-contrast Holm-adjusted two-sided Wilcoxon tests.
- **Suite E:** Burst-budget exploration (`(0,4)`, `(2,4)`, `(4,4)`, `(0,8)`) on the exact same `50` independent burst replicates as Suite B and Suite D (`Bursts`), ensuring exact cross-table consistency (`0.06446`).

## Timing & Horizon Convention (Exact Match to Algorithm 1)

Every evaluation window slice has shape `(T_eval + 1, N)`: index `0` is the $t = 0$ initialization state $X(0)$ (`X_rep = mu = X_true[0]`, `sig2 = 0`, `a_phys = a_pr = a_pay = 0`), and slots `t = 1 .. T_eval` are the `T_eval = 240` active scheduling slots with aligned ECDF horizon $k_i^- = \min(a_i + 1, h)$.

## Deterministic Seed Formulas

| Suite | Component | Seed Formula |
| --- | --- | --- |
| **Suite A** | Training + test trace generators (`A1`–`A4`) | `202601` (`A1`), `202602` (`A2`), `202603` + mismatch `202633` (`A3`), `202604` (`A4`) |
| **Suite A** | 50 paired window channel/probe draws | `seed = 1000 + w` for `w in 0..49` |
| **Suite A** | Circular moving-block bootstrap (`Block 2, 5, 10`) | `n_boot = 4000`, `seed = 42` |
| **Suite B / D (`Bursts`) / E** | Shared matched burst population + `2000`-slot burst-free train | `train_seed = 202610` |
| **Suite B / D (`Bursts`) / E** | 50 independent burst replicates & paired channels | channel `seed = 2000 + w`, trace `seed = 2500 + w` (`w in 0..49`; `1265` episodes) |
| **Suite C** | `N = 30` profiling (`200` warm-up + `2000` timed, matched params) | trace `seed = 202620`, channel `seed = 3000` |
| **Suite C** | Matched-parameter scaling `N in {30, 50, 100, 200, 500, 1000}` | train/profile `seed = 202630 + N`, channel `seed = 4000 + N`; loss eval trace `5000 + 100*N + r`, channel `6000 + r` |
| **Suite D** | `Gaussian` / `Heavy tail` / `Noisy meta.` train & 50 independent replicates | train `202641 / 202642 / 202644`; channels `7000+w / 7100+w / 7300+w`; traces `7500+w / 7600+w / 7800+w` |
| **Suite D** | Paired-mean bootstrap CIs | `n_boot = 4000`, `seed = 9000` |

## Commands

Run deterministically in single-threaded mode from the repository root:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
python3 revision2_suites/run_experiments.py

python3 revision2_suites/generate_figures.py
pytest -q revision2_suites/test_revision2.py
```

Verify checksums of all 11 exported artifacts:

```bash
(cd revision2_suites/results && shasum -a 256 -c SHA256SUMS.txt)
```

## Exported Artifacts (`results/`) & Manuscript Mapping

| File | Description | Revise-2 Manuscript / Supplement Mapping |
| --- | --- | --- |
| `suite_a_raw.csv` | `1000` per-window observations (4 scenarios × 5 policies × 50 windows) | Table V, Fig. 3(a) |
| `suite_a_block_bootstrap.csv` | `16` paired $\Delta$ differences with circular moving-block 95% CIs (`Block 2, 5, 10`, `4000` resamples) | Supplement Table VII |
| `suite_a_summary.json` | Suite A summary statistics, Wilcoxon/Holm tests, and moving-block CIs | Table V, Supplement Table VII |
| `suite_b_events.csv` | `7590` per-event physical-episode records (6 configs × 1265 identical-denominator episodes) | Supplement Table IV |
| `suite_b_summary.json` | Exact physical-episode outcomes (`Detected`, `Return`, `Censored`, conditional `Mean`/`P95`, `Age`) + Theorem 1 adversarial gap checks | Fig. 3(b), Fig. 5, Supplement Table IV |
| `suite_c_timed_slots.csv` | Raw per-slot timings (`2000` slots at `N = 30` + `240` slots per `N` in scaling) | Supplement Tables VIII–IX (host-dependent) |
| `suite_c_summary.json` | Component latency breakdown, matched scaling up to `N = 1000`, peak traced memory, CC2420 WuR sensitivity | Fig. 4, Supplement Tables VIII–X |
| `suite_d_raw.csv` | `1000` per-replicate observations (4 regimes × 5 matched variants × 50 independent replicates) | Table VI, Supplement Table V |
| `suite_d_summary.json` | Matched component control means, pointwise paired-mean bootstrap CIs, and 4-contrast Holm rank tests | Table VI, Supplement Table V |
| `suite_e_budget.csv`, `suite_e_summary.json` | Burst-budget exploration (`(0,4)`, `(2,4)`, `(4,4)`, `(0,8)`) on the shared 50 independent burst replicates | Section VI-F, Supplement Table VI |
| `SHA256SUMS.txt` | SHA-256 checksum manifest over all 11 result files in `results/` | Data & Code Availability |
