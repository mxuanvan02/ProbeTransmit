#!/usr/bin/env python3
"""Out-of-sample Validation Calibration on Intel [2000, 6000) (16 non-overlapping windows)
plus quick KETI check for grace-period accumulating debt."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from probe_transmit import safety  # noqa: E402
from probe_transmit.channel import CHANNELS  # noqa: E402
from probe_transmit.data import expand_virtual_loops, select_nonoverlapping_heldout_starts  # noqa: E402
from probe_transmit.forecast import AR1Model  # noqa: E402
from probe_transmit.policies import DebtAwarePayload, TwoStagePolicy, VoUProbe  # noqa: E402
from probe_transmit.simulator import run_window  # noqa: E402
from new_algorithm import CorrVoUProbe  # noqa: E402


def eval_cfg(data, ar, starts, b, dmode, grace_mult, w_pr, w_pay, seed_base=90000):
    ch = CHANNELS["severe_burst"]
    losses, misses, rmses, ages, jains = [], [], [], [], []
    for wi, s in enumerate(starts):
        seed = seed_base + wi * 17
        if dmode == "nodebt":
            pol = TwoStagePolicy("vou", VoUProbe(lambda_safety=6.0), DebtAwarePayload(V=1.0, w_debt=0.0))
            dm = "bounded"
        else:
            pol = TwoStagePolicy(
                "caw",
                CorrVoUProbe(corr=None, lambda_safety=6.0, w_debt=w_pr, metadata_noise_std=0.25, use_correlation_credit=False),
                DebtAwarePayload(V=1.0, w_debt=w_pay),
            )
            dm = dmode
        m = run_window(
            data=data, ar=ar, channel=ch, policy=pol,
            start=int(s), horizon=240, seed=seed,
            b_probe=b, b_payload=b, metadata_noise=0.25,
            debt_mode=dm, grace_mult=grace_mult,
        )
        losses.append(m["loss_mean"])
        misses.append(m["missed_violation_pct"])
        rmses.append(m["rmse_mean"])
        ages.append(m["max_age"])
        jains.append(m["payload_fairness_jain"])
    return (
        float(np.mean(losses)),
        float(np.mean(misses)),
        float(np.mean(rmses)),
        float(np.mean(ages)),
        float(np.mean(jains)),
    )


def main():
    intel = np.load(ROOT / "data/raw/intel_berkeley/intel_panel_30motes.npy").astype(float)
    safety.SAFE_MIN, safety.SAFE_MAX, safety.RANGE = 18.0, 32.0, 14.0
    val_starts = select_nonoverlapping_heldout_starts(6000, 2000, 240, 16)

    cfgs = [
        ("VoU(nodebt)", "nodebt", 0.0, 0.0, 0.0),
        ("bounded(0.05,1.0)", "bounded", 0.0, 0.05, 1.0),
        ("accum(c=0,0.05,1.0)", "accumulating", 0.0, 0.05, 1.0),
        ("accum(c=1,0.05,1.0)", "accumulating", 1.0, 0.05, 1.0),
        ("accum(c=1.5,0.05,1.0)", "accumulating", 1.5, 0.05, 1.0),
        ("accum(c=2,0.05,1.0)", "accumulating", 2.0, 0.05, 1.0),
        ("accum(c=3,0.05,1.0)", "accumulating", 3.0, 0.05, 1.0),
        ("accum(c=2,0.05,0.5)", "accumulating", 2.0, 0.05, 0.5),
        ("accum(c=2,0.05,0.25)", "accumulating", 2.0, 0.05, 0.25),
        ("accum(c=2,0.02,0.25)", "accumulating", 2.0, 0.02, 0.25),
        ("accum(c=3,0.05,0.25)", "accumulating", 3.0, 0.05, 0.25),
        ("accum(c=3,0.02,0.25)", "accumulating", 3.0, 0.02, 0.25),
    ]

    for N, b in [(30, 4), (50, 7), (100, 13), (100, 4)]:
        data_n = expand_virtual_loops(intel, N) if N > 30 else intel
        trn = data_n[:2000]
        arn = AR1Model.fit(trn)
        arn.set_empirical_residuals(trn[1:] - (trn[:-1] * arn.alpha + arn.beta))
        print(f"\n=== Intel Validation [2000,6000) N={N}, B={b}/{b} ===")
        for lab, dm, c, wpr, wpay in cfgs:
            l, ms, rm, ag, jn = eval_cfg(data_n, arn, val_starts, b, dm, c, wpr, wpay)
            print(f"  {lab:<24} loss={l:.5f} miss={ms:.3f}% rmse={rm:.4f} maxAge={ag:5.1f} jain={jn:.3f}")


if __name__ == "__main__":
    main()
