# Datasets

This release bundles only the compact preprocessed sensor panels (`.npy`, shape `[T, N]` = time steps × sensors) and topology metadata required to reproduce the manuscript experiments. Large third-party raw archives are not redistributed here.

## Summary (Manuscript Table V)

| Dataset | Variable / sensors | Length / eff. rank | Chronological splits (horizon 240) | Safe band | Role |
| --- | --- | --- | --- | --- | --- |
| **Intel Berkeley** | Temperature, 30 motes | $T = 32{,}344$, rank `1.79` | Train `[0, 2000)`, Val `[2000, 6000)`, Test 50 `[6000, )` | `[18.0, 32.0] °C` | Primary benchmark |
| **Beijing [43]** | Temperature, 12 stations | $T = 35{,}063$, rank `1.05` | Train `[0, 2000)`, Test 50 `[6000, )` | `[-0.80, 28.00] °C` (train 2.5–97.5 pct.) | Cross-dataset robustness |
| **KETI [44]** | Temperature, 40 rooms | $T = 2{,}186$, rank `7.28` | Train `[0, 700)`, Test 6 `[700, 2186)` | `[20.75, 25.85] °C` (train 2.5–97.5 pct.) | Cross-dataset robustness |

*(Singular-value effective rank computed on standardized traces via `scripts/compute_effective_rank.py`; safe quantiles computed strictly on Train slices.)*

## 1. Intel Berkeley Research Lab (Primary)

- **Files:**
  - `raw/intel_berkeley/intel_panel_30motes.npy`: 30-sensor active subset (`32344 × 30`).
  - `raw/intel_berkeley/intel_panel_12motes.npy`: 12-sensor subset for quick checks.
  - `raw/intel_berkeley/mote_locs.txt`, `raw/intel_berkeley/connectivity.txt`: mote coordinates and empirical inter-node packet reception rates (`PRR_i ∈ [0.090, 0.826]`).
- **Source:** Intel Berkeley Research Lab sensor traces (54 Mica2Dot motes, 2004, `http://db.csail.mit.edu/labdata/labdata.html`).
- **Evaluation split:** Chronological training `[0, 2000)`, out-of-sample validation `[2000, 6000)` (`16` non-overlapping `240`-slot windows), and held-out test `[6000, 32344)` (`50` non-overlapping `240`-slot windows).
- **Used by:**
  - **Section V** (theoretical analysis): 204-state WCMDP–LP bridge (Section V-B, Fig. 4) and empirical ECDF tail checks (Section V-A).
  - **Section VI** (performance evaluation): unified SOTA comparison (Section VI-B, Table VI), component/danger ablations & validation-tuned baselines (Section VI-C, Tables VII–VIII), scalability & 4-factor sensitivity sweeps (Section VI-E, Table IX, Fig. 6), empirical link delivery, probe erasures, correlated fading & CC2420 WuR energy Pareto (Section VI-F, Table X, Fig. 7), and deadline verification (Section VI-H, Fig. 8).

## 2. Beijing Multi-Site Air Quality

- **File:** `raw/_candidates/beijing_prsa/beijing_temp_panel.npy` (`35063 × 12`).
- **Source:** Beijing Multi-Site Air-Quality Data Set (PRSA), 12 monitoring sites, 2013–2017, UCI Machine Learning Repository (Zhang et al., 2017).
- **Evaluation split:** Training `[0, 2000)` and held-out test `[6000, 35063)` (`50` non-overlapping `240`-slot windows).
- **Used by:** **Section VI-C** (Table VII cross-dataset ablation) and **Section VI-G** (Table XI cross-dataset generalization; near-uniform, low-effective-rank spatial correlation regime).

## 3. KETI Smart-Building

- **File:** `raw/_candidates/keti_smartbuilding/keti_clean_panel.npy` (`2186 × 40`).
- **Source:** KETI smart-building sensor dataset across 40 office rooms (Hong et al., 2017).
- **Evaluation split:** Training `[0, 700)` and held-out test `[700, 2186)` (`6` non-overlapping `240`-slot windows).
- **Used by:** **Section VI-C** (Table VII KETI component ablation) and **Section VI-G** (Table XI cross-dataset generalization; block-clustered, high-effective-rank spatial correlation regime).

## Notes

- Please cite the original dataset authors when using these derived panels.
- Full multi-gigabyte raw archives and intermediate preprocessing candidates are excluded from the repository.
