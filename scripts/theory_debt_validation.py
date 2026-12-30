#!/usr/bin/env python3
"""Validate Theorem 2 (signed urgency + grace-period accumulating debt hard deadline)
and Proposition 4 (bounded-deficit age-dependent starvation) across synthetic
adversarial schedules and the real Intel Berkeley trace.

Theorem 2 bound for signed bounded urgency u_k(t) in [V_min, V_max] (span Delta_V)
and grace-period accumulating debt d_k(t) = (t - l_k(t) - tau_0)_+ with effective
weight w_eff = w_debt * (B / N):
    T_max <= tau_0 + floor((N - 1) / B) + ceil(Delta_V / w_eff).
"""
from __future__ import annotations

import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from probe_transmit import safety  # noqa: E402
from probe_transmit.channel import CHANNELS  # noqa: E402
from probe_transmit.data import select_nonoverlapping_heldout_starts  # noqa: E402
from probe_transmit.forecast import AR1Model  # noqa: E402
from probe_transmit.policies import DebtAwarePayload, TwoStagePolicy, VoUProbe, make_caw_vou_policy  # noqa: E402
from probe_transmit.simulator import run_window  # noqa: E402


def sim_adversarial_accumulating(N: int, B: int, w_debt: float, delta_v: float, grace_c: float, T: int = 800) -> tuple[int, int]:
    """Adversarial urgency: node N-1 has V_min=0, competitors have V_max=delta_v.
    Returns (max_observed_gap, theorem1_bound) using exact rational arithmetic."""
    c_frac = Fraction(str(grace_c))
    w_frac = Fraction(str(w_debt))
    dv_frac = Fraction(str(delta_v))
    tau0 = int(c_frac * N // B)
    w_eff = w_frac * Fraction(B, N)
    bound = tau0 + (N - 1) // B + int(dv_frac // w_eff) + 1
    last_served = np.zeros(N, dtype=int)
    max_gap = 0
    for t in range(1, T + 1):
        gaps = t - last_served
        max_gap = max(max_gap, int(gaps.max()))
        debt = np.maximum(gaps - tau0, 0).astype(float) * (B / N)
        u = np.full(N, delta_v, dtype=float)
        u[N - 1] = 0.0
        score = u + w_debt * debt
        # Tie-break deterministically toward larger service gap, then lower index
        order = sorted(range(N), key=lambda i: (score[i], gaps[i], -i), reverse=True)
        chosen = order[:B]
        last_served[chosen] = t
    return max_gap, bound


def sim_adversarial_bounded(N: int, B: int, w_debt: float, delta_v: float, t0: int) -> int:
    """Adversarial bounded deficit starting from balanced age t0 (Prop. 4)."""
    counts = np.full(N, (B * t0) / N, dtype=float)
    total = float(B * t0)
    target = 1.0 / N
    tau = 0
    while tau < 2000:
        share = counts / total
        deficit = np.maximum(target - share, 0.0) / target
        u = np.full(N, delta_v, dtype=float)
        u[0] = 0.0
        score = u + w_debt * deficit
        order = sorted(range(N), key=lambda i: (score[i], -i), reverse=True)
        chosen = order[:B]
        if 0 in chosen:
            break
        counts[chosen] += 1.0
        total += B
        tau += 1
    return tau


def main():
    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)

    # 1. Theorem 2 verification across (N, B, w_debt, grace_c) with unified Stage-2 span Delta_V = G_max + lambda_safety = 7.0
    delta_v = 7.0
    rows_t2 = []
    for N, B in [(10, 2), (20, 4), (30, 4), (50, 4)]:
        for w in [0.25, 0.5, 1.0, 2.0]:
            for c in [0.0, 2.0]:
                obs, bnd = sim_adversarial_accumulating(N, B, w, delta_v, c, T=1000)
                assert obs <= bnd, f"Violation at N={N}, B={B}, w={w}, c={c}: {obs} > {bnd}"
                rows_t2.append({
                    "type": "theorem2_adv", "N": N, "B": B, "w_debt": w, "grace_c": c,
                    "delta_v": delta_v, "observed_max_gap": obs, "theorem_bound": bnd,
                })

    # 2. Bounded-deficit horizon growth (Prop. 3)
    rows_prop3 = []
    for t0 in [50, 100, 200, 400, 800]:
        for w in [1.0, 2.0, 5.0]:
            obs = sim_adversarial_bounded(30, 4, w, 1.0, t0)
            lb = float("inf") if w <= 1.0 else t0 * (1.0 / w) / (1.0 - 1.0 / w)
            rows_prop3.append({
                "type": "prop3_bounded", "t0": t0, "w_debt": w, "delta_v": 1.0,
                "observed_wait": obs, "lower_bound": lb,
            })

    # 3. Real Intel 50-window max service age across debt variants
    intel = np.load(ROOT / "data/raw/intel_berkeley/intel_panel_30motes.npy").astype(float)
    safety.SAFE_MIN, safety.SAFE_MAX, safety.RANGE = 18.0, 32.0, 14.0
    train = intel[:2000]
    ar = AR1Model.fit(train)
    ar.fit_empirical_residuals(train, h_max=4)
    starts = select_nonoverlapping_heldout_starts(len(intel), 6000, 240, 50)
    ch = CHANNELS["severe_burst"]

    rows_intel = []
    for lab, dm, gm, wpay in [
        ("VoU (no debt)", "bounded", 0.0, 0.0),
        ("CAW-VoU (bounded)", "bounded", 0.0, 1.0),
        ("CAW-VoU (accum, c=0)", "accumulating", 0.0, 1.0),
        ("CAW-VoU (accum, c=2)", "accumulating", 2.0, 1.0),
    ]:
        ages, svc_ages, jains, losses = [], [], [], []
        for wi, start in enumerate(starts):
            if lab == "VoU (no debt)":
                pol = TwoStagePolicy(lab, VoUProbe(lambda_safety=6.0), DebtAwarePayload(V=1.0, w_debt=0.0))
            else:
                pol = make_caw_vou_policy(lab, w_debt_pay=wpay)
            m = run_window(
                data=intel, ar=ar, channel=ch, policy=pol,
                start=int(start), horizon=240, seed=50260 + wi * 17,
                b_probe=4, b_payload=4, metadata_noise=0.25,
                debt_mode=dm, grace_mult=gm,
            )
            ages.append(m["max_age"])
            svc_ages.append(m["max_payload_service_age"])
            jains.append(m["payload_fairness_jain"])
            losses.append(m["loss_mean"])
        if lab == "CAW-VoU (accum, c=0)":
            assert max(svc_ages) <= 60, f"c=0 service age {max(svc_ages)} > 60"
        if lab == "CAW-VoU (accum, c=2)":
            assert max(svc_ages) <= 75, f"c=2 service age {max(svc_ages)} > 75"
        rows_intel.append({
            "variant": lab, "mean_max_age": float(np.mean(ages)),
            "worst_max_age": float(np.max(ages)),
            "worst_service_age": float(np.max(svc_ages)),
            "mean_jain": float(np.mean(jains)),
            "mean_loss": float(np.mean(losses)),
        })

    pd.DataFrame(rows_t2).to_csv(docs / "theory_debt_theorem2.csv", index=False)
    pd.DataFrame(rows_prop3).to_csv(docs / "theory_debt_prop3.csv", index=False)
    pd.DataFrame(rows_intel).to_csv(docs / "theory_debt_intel.csv", index=False)
    print("=== Theorem 2 Sample (N=30, B=4, Delta_V=7.0) ===")
    print(pd.DataFrame(rows_t2).query("N == 30").to_string(index=False))
    print("\n=== Prop 3 Bounded Deficit ===")
    print(pd.DataFrame(rows_prop3).to_string(index=False))
    print("\n=== Intel Debt Max Age ===")
    print(pd.DataFrame(rows_intel).to_string(index=False))


if __name__ == "__main__":
    main()
