# ProbeTransmit: Threshold-Aware Probe-Then-Transmit Scheduling for Safety-Critical IoT Monitoring

Public reference code, processed result tables, and reproducibility scripts for the manuscript:

> Threshold-Aware Probe-Then-Transmit Scheduling for Safety-Critical IoT Monitoring

`CAW-VoU` schedules bandwidth-constrained safety-critical IoT monitoring in two stages per slot: a lightweight metadata probe stage (`B_pr`) followed by a full-payload transmission stage (`B_pay`). The canonical scheduler uses per-arm deterministic $O(\log m)$ pre-sorted empirical tail evaluation (`VoU`), per-link Gilbert-Elliott channel belief weighting, and validation-calibrated grace-period accumulating fairness debt (`c = 2.0`, `w_debt^pr = 0.05`, `w_debt^pay = 1.0`), running in `0.23 ms/slot` single-threaded at `N = 30`. Bounded fairness deficit (`service_debt`) and correlation-aware greedy probing are retained as ablations.

## Repository layout

```text
src/probe_transmit/      Core simulator, Gilbert-Elliott channel filter, AR(1) forecast, safety metrics, and policies
policies/                Baselines (AoII, VarRed, Whittle, MaxWeight, Drift-AoI, and recent SOTA index rules)
scripts/                 Validation, evaluation, theory verification, and plotting scripts
scripts/verify/          Lightweight verification smoke test
tests/                   Pytest smoke tests for package imports, CAW-VoU, and bundled tables
docs/                    Processed summary CSV tables underlying manuscript tables and figures
data/raw/                Compact processed sensor panels and layout/connectivity metadata
```

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH="$PWD/src:$PWD"
```

## Smoke test and instant figure regeneration

Run the lightweight verification script or pytest smoke suite (uses a synthetic panel, no dataset download needed):

```bash
python3 scripts/verify/probe_transmit_verify.py --quick
pytest -q
```

Regenerate all five manuscript vector PDF figures directly into `figures/` from the bundled summary tables under `docs/`:

```bash
python3 scripts/plot_all_figures.py
```

Pass `--out-dir <path>` to direct figures to a custom directory.

## Reproducing manuscript tables and analyses

Run scripts from the repository root with `PYTHONPATH="$PWD/src:$PWD"`. Processed summary tables checked into `docs/` allow direct comparison against the manuscript without re-running long multi-seed sweeps; re-running the experiment scripts overwrites the corresponding CSV files under `docs/`.

| Script | Output (`docs/`) | Manuscript mapping |
| --- | --- | --- |
| `scripts/val_grace_calibration.py` | Console validation sweep | Validation calibration (`c = 2.0`) |
| `scripts/val_hyperparam_calibration.py` | Console validation sweep | Weight calibration (`w_debt^pr`, `w_debt^pay`) |
| `scripts/exp1_unified_sota.py` | `exp1_*_summary.csv`, `exp1_*_ablation.csv`, `exp1_singlethread_runtime.csv` | Main SOTA, cross-dataset, danger ablation, runtime tables |
| `scripts/exp2_scalability_sensitivity.py` | `exp2_scalability_summary.csv`, `exp2_sensitivity_summary.csv` | Scalability and 4-factor sensitivity sweeps |
| `scripts/exp3_realistic_channels.py` | `exp3a_intel_connectivity_summary.csv`, `exp3b_correlated_fading_summary.csv` | Empirical Intel connectivity and correlated fading |
| `scripts/exp4_volatile_regime.py` | `exp4_volatile_summary.csv` | Slow-to-volatile crossover (Gaussian and Student-t) |
| `scripts/exp5_energy_wakeup.py` | `exp5_energy_pareto.csv` | IEEE 802.15.4 / CC2420 radio energy Pareto analysis |
| `scripts/theory_two_stage_bridge.py` | `theory_two_stage_bridge.csv` | Two-stage belief-channel MDP LP ceiling bridge |
| `scripts/theory_debt_validation.py` | `theory_debt_theorem2.csv`, `theory_debt_prop3.csv`, `theory_debt_intel.csv` | Theorem 2 deadline bound and Proposition 4 gap checks |
| `scripts/compute_effective_rank.py` | Console effective-rank table | Spatial correlation effective rank across datasets |
| `scripts/verify_vou_lemma.py` | Console lemma check | Analytical check of Proposition 2 (`ES / P_exit`) |
| `scripts/plot_all_figures.py` | `figures/*.pdf` | Manuscript Figures 4-8 |

Note on CSV labels: in `docs/exp1_intel_sota_summary.csv` and `docs/exp1_cross_dataset_summary.csv`, legacy runtime identifiers `DT+AoI` and `DT+AoI+debt` correspond to `Drift-AoI` and `Drift-AoI+debt` in the manuscript tables. Full per-window raw logs (`docs/*_raw.csv`) are excluded from version control to keep the repository compact and are regenerated locally when running `exp1`--`exp4`.

## Data and code availability

Raw third-party datasets should be obtained from their original public sources:

- Intel Berkeley Research Lab sensor traces (`intel_panel_30motes.npy`, `intel_panel_12motes.npy`, `mote_locs.txt`, `connectivity.txt`)
- Beijing Multi-Site Air Quality / PRSA dataset (`beijing_temp_panel.npy`)
- KETI Smart-Building sensor dataset (`keti_clean_panel.npy`)

Only the compact preprocessed NumPy panels needed to execute the scripts (`data/raw/`) and the processed summary CSV tables underlying the manuscript figures and tables (`docs/`) are distributed here. See [`data/README.md`](data/README.md) for dataset provenance and chronological split protocols.

## Citation

If you use this codebase or data artifacts in academic work, please cite the repository via [`CITATION.cff`](CITATION.cff) and the associated manuscript.
