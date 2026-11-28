# Datasets

This release bundles only the compact processed sensor panels (`.npy`, shape `[T, N]` = time steps x sensors) and topology metadata required to reproduce the manuscript experiments. Large third-party raw archives are not redistributed here.

## 1. Intel Berkeley Research Lab (primary)

- **Files:**
  - `raw/intel_berkeley/intel_panel_30motes.npy`: 30-sensor active subset (`32344 x 30`).
  - `raw/intel_berkeley/intel_panel_12motes.npy`: 12-sensor subset for quick checks.
  - `raw/intel_berkeley/mote_locs.txt`, `raw/intel_berkeley/connectivity.txt`: mote coordinates and empirical inter-node packet reception rates.
- **Source:** Intel Berkeley Research Lab sensor traces (54 Mica2Dot motes, 2004, `http://db.csail.mit.edu/labdata/labdata.html`).
- **Evaluation split:** chronological training `[0, 2000)`, out-of-sample validation `[2000, 6000)` (`16` non-overlapping `240`-slot windows), and held-out test `[6000, 32344)` (`50` non-overlapping `240`-slot windows).
- **Used by:** Section V (main SOTA benchmark, danger-term ablation, scalability/sensitivity sweeps, heterogeneous empirical link-delivery evaluation via `connectivity.txt`, correlated fading, and energy Pareto) and Section VI (two-stage MDP LP bridge and service-gap validation).

## 2. Beijing Multi-Site Air Quality

- **File:** `raw/_candidates/beijing_prsa/beijing_temp_panel.npy` (`35063 x 12`).
- **Source:** Beijing Multi-Site Air-Quality Data Set (PRSA), 12 monitoring sites, 2013-2017, UCI Machine Learning Repository (Zhang et al., 2017).
- **Evaluation split:** training `[0, 2000)` and held-out test `[6000, 35063)` (`50` non-overlapping `240`-slot windows).
- **Used by:** Section V cross-dataset evaluation (near-uniform, low-effective-rank spatial correlation regime).

## 3. KETI Smart-Building

- **File:** `raw/_candidates/keti_smartbuilding/keti_clean_panel.npy` (`2186 x 40`).
- **Source:** KETI smart-building sensor dataset across office rooms (Hong et al., 2017).
- **Evaluation split:** training `[0, 700)` and held-out test `[700, 2186)` (`6` non-overlapping `240`-slot windows).
- **Used by:** Section V cross-dataset evaluation (block-clustered, high-effective-rank spatial correlation regime).

## Notes

- Please cite the original dataset authors when using these derived panels.
- Full multi-gigabyte logs and intermediate preprocessing candidates are excluded from the repository.
