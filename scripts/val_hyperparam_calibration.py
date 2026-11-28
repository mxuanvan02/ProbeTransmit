#!/usr/bin/env python3
"""Out-of-sample Validation Calibration on Intel [2000, 6000).
Calibrates accumulating-debt Stage-2 weight w_debt_pay and Stage-1 w_debt_probe
strictly on validation windows BEFORE touching held-out test windows [6000:].
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from probe_transmit import safety
from probe_transmit.channel import CHANNELS
from probe_transmit.data import expand_virtual_loops, select_heldout_starts
from probe_transmit.forecast import AR1Model
from probe_transmit.policies import DebtAwarePayload, TwoStagePolicy, VoUProbe
from probe_transmit.simulator import run_window
from new_algorithm import CorrVoUProbe


def main():
    intel = np.load(ROOT / "data/raw/intel_berkeley/intel_panel_30motes.npy").astype(float)
    safety.SAFE_MIN, safety.SAFE_MAX, safety.RANGE = 18.0, 32.0, 14.0
    train = intel[:2000]
    ar = AR1Model.fit(train)
    ar.set_empirical_residuals(train[1:] - (train[:-1] * ar.alpha + ar.beta))
    # Validation slice: [2000, 6000) -> 15 disjoint/spaced windows of horizon 240
    val_starts = [2000 + i * 240 for i in range(15)]
    ch = CHANNELS["severe_burst"]

    print("=== Validation Calibration on Intel [2000, 6000), 15 windows ===")
    for N, b in [(30, 4), (50, 7), (100, 13), (100, 4)]:
        data_n = expand_virtual_loops(intel, N) if N > 30 else intel
        trn = data_n[:2000]
        arn = AR1Model.fit(trn)
        arn.set_empirical_residuals(trn[1:] - (trn[:-1] * arn.alpha + arn.beta))
        print(f"\n--- N={N}, B={b}/{b} ---")
        configs = [
            ("VoU(nodebt_both)", "bounded", 0.0, 0.0),
            ("bounded(0.05,1.0)", "bounded", 0.05, 1.0),
            ("accum(0.05,1.0)", "accumulating", 0.05, 1.0),
            ("accum(0.05,0.25)", "accumulating", 0.05, 0.25),
            ("accum(0.05,0.15)", "accumulating", 0.05, 0.15),
            ("accum(0.05,0.10)", "accumulating", 0.05, 0.10),
            ("accum(0.02,0.10)", "accumulating", 0.02, 0.10),
            ("accum(0.05,0.05)", "accumulating", 0.05, 0.05),
        ]
        for lab, dmode, w_pr, w_pay in configs:
            losses, misses, rmses, ages, jains = [], [], [], [], []
            for wi, s in enumerate(val_starts):
                seed = 90000 + wi * 17
                if lab == "VoU(nodebt_both)":
                    pol = TwoStagePolicy(lab, VoUProbe(lambda_safety=6.0), DebtAwarePayload(V=1.0, w_debt=0.0))
                else:
                    pol = TwoStagePolicy(
                        lab,
                        CorrVoUProbe(corr=None, lambda_safety=6.0, w_debt=w_pr, metadata_noise_std=0.25, use_correlation_credit=False),
                        DebtAwarePayload(V=1.0, w_debt=w_pay),
                    )
                m = run_window(
                    data=data_n, ar=arn, channel=ch, policy=pol,
                    start=int(s), horizon=240, seed=seed,
                    b_probe=b, b_payload=b, metadata_noise=0.25, debt_mode=dmode,
                )
                losses.append(m["loss_mean"]); misses.append(m["missed_violation_pct"])
                rmses.append(m["rmse_mean"]); ages.append(m["max_age"]); jains.append(m["payload_fairness_jain"])
            print(f"  {lab:<20} loss={np.mean(losses):.5f} miss={np.mean(misses):.3f}% rmse={np.mean(rmses):.4f} maxAge={np.mean(ages):.1f} jain={np.mean(jains):.3f}")


if __name__ == "__main__":
    main()
