# ProbeTransmit: Threshold-Aware Probe-Then-Transmit Scheduling for Safety-Critical IoT Monitoring

Public reference code, processed result tables, and reproducibility scripts for the manuscript:

> Threshold-Aware Probe-Then-Transmit Scheduling for Safety-Critical IoT Monitoring

`CAW-VoU` schedules bandwidth-constrained safety-critical IoT monitoring in two stages per slot: a lightweight metadata probe stage (`B_pr`) followed by a full-payload transmission stage (`B_pay`). The canonical unified scheduler couples a decoupled persistent Student-$t$ belief ($\nu = 3$, 2-iteration IRLS), intrinsically bounded multi-horizon ECDF exit risk ($h = 4$, $G_{\max} = 1.0$, $\lambda_{\mathrm{safety}} = 6.0$), $Q = 7$-point quadrature shadow-price VoI probing, per-link Gilbert--Elliott Bayesian channel filtering ($p_{\min} = 0.25$), and validation-calibrated grace-period accumulating fairness debt (`c = 2.0`, `w_debt^pr = 0.05`, `w_debt^pay = 1.0`). It runs in `0.56 ms/slot` single-threaded on Apple Silicon at `N = 30` (`62.3×` faster than `Whittle-exact` at `35.19 ms/slot`). Bounded fairness deficit (`bounded`), correlation-aware greedy probing (`corr. credit`), and severity-aware VoU (`Severity VoU`) are retained for ablations and volatile-regime sweeps.

## Repository layout

```text
src/probe_transmit/      Core simulator, Gilbert-Elliott channel filter, AR(1) forecast, safety metrics, and policies
policies/                Baselines (AoII, VarRed, Whittle, MaxWeight, Drift-AoI, and recent SOTA index rules)
scripts/                 Validation, evaluation, theory verification, and plotting scripts
scripts/verify/          Lightweight verification smoke test
tests/                   Pytest unit and smoke tests (test_smoke.py, test_unified_v2.py)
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
| `scripts/exp1_unified_sota.py` | `exp1_*_summary.csv`, `exp1_*_ablation*.csv`, `exp1_val_tuned_baselines.csv`, `exp1_singlethread_runtime.csv` | Main SOTA (Table VI), Safe-Harbor/Danger ablations (Table VII), val-tuned baselines (Table VIII), cross-dataset (Table XI), runtime (Table III) |
| `scripts/exp2_scalability_sensitivity.py` | `exp2_scalability_summary.csv`, `exp2_sensitivity_summary.csv` | Scalability (Table IX) and 4-factor sensitivity sweeps (Fig. 6) |
| `scripts/exp3_realistic_channels.py` | `exp3a_intel_connectivity_summary.csv`, `exp3b_correlated_fading_summary.csv` | Empirical Intel connectivity (Table X) and correlated fading (Fig. 7a) |
| `scripts/exp4_volatile_regime.py` | `exp4_volatile_summary.csv` | Slow-to-volatile crossover (Gaussian and Student-$t_3$, Fig. 5) |
| `scripts/exp5_energy_wakeup.py` | `exp5_energy_pareto.csv` | IEEE 802.15.4 / CC2420 radio energy Pareto analysis (Fig. 7b) |
| `scripts/exp6_r35_probe_loss_and_keti_ablation.py` | `exp6_keti_ablation.csv`, `exp6_probe_loss_sweep.csv`, `exp6_student_t_heavy_tail.csv` | KETI component ablation (Table VII), Student-$t$ heavy-tail audit (Section VI-C), and Stage-1 probe erasure sweeps (Section VI-F) |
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
