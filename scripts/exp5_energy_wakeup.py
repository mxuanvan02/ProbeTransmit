#!/usr/bin/env python3
"""Exp 5: IoT Deployment Scenario & Sensor Radio Energy / Wake-Up Pareto Evaluation.

Models a concrete IEEE 802.15.4 (CC2420) wireless sensor monitoring network:
  - Sampling interval: Delta_t = 30 s (matching Intel Berkeley Lab trace)
  - Bitrate: 250 kbps (4 us/bit, 32 us/byte)
  - Radio power states (CC2420 @ 3.0 V):
      P_TX = 52.2 mW, P_RX = 56.4 mW, P_sleep = 0.003 mW (1 uA standby)
  - Wake-up & turnaround overhead per active transaction: t_wu = 2.0 ms @ P_RX
  - Packet lengths (including 11 B IEEE 802.15.4 PHY+MAC header):
      Metadata probe req (DL) + resp (UL): L_req = 15 B, L_meta = 19 B (8 B payload)
      Payload grant (DL) + full reading (UL): L_grant = 15 B, L_pay = 75 B (64 B payload)
  - Battery budget: 2500 mAh @ 3.0 V (27,000 J)

Evaluates Energy (mJ/sensor/slot), Battery Life (years), and Safety-Critical Loss across:
  1. All-Push Periodic (all N=30 nodes transmit full payload every slot; high collision/energy)
  2. 1-Stage Poll-Only (B_probe=0, B_payload in {4, 6, 8})
  3. 2-Stage CAW-VoU (B_payload=4, B_probe in {2, 4, 6, 8})
  4. Competing 2-Stage Baselines (VoU, MaxAoI, AoII-belief, MaxWeight-VoU, Whittle-exact) at B=4/4.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

from probe_transmit import safety  # noqa: E402
from probe_transmit.channel import CHANNELS  # noqa: E402
from probe_transmit.data import select_nonoverlapping_heldout_starts  # noqa: E402
from probe_transmit.forecast import AR1Model  # noqa: E402
from probe_transmit.policies import DebtAwarePayload, TwoStagePolicy, VoUProbe, build  # noqa: E402
from probe_transmit.simulator import run_window  # noqa: E402
from new_algorithm import CorrVoUProbe  # noqa: E402
from policies.maxweight_baseline import make_maxweight_policy  # noqa: E402

SEED_BASE = 50260
HORIZON = 240
MNOISE = 0.25
GRACE_C = 2.0

# CC2420 / IEEE 802.15.4 + uW Wake-Up Receiver (WuR) constants
BITRATE_BPS = 250_000.0
P_TX_MW = 52.2
P_RX_MW = 56.4
P_SLEEP_MW = 0.003
P_WUR_MW = 0.002   # 2 uW continuous WuR standby for selective pull wakeups
SLOT_SEC = 30.0
T_WU_SEC = 0.002
L_REQ_B = 15
L_META_B = 19
L_GRANT_B = 15
L_PAY_B = 75
L_ACK_B = 11       # 11 B IEEE 802.15.4 MAC ACK
BATTERY_J = 2.5 * 3600.0 * 3.0  # 27,000 J (2500 mAh @ 3V)


def tx_energy_mj(n_bytes: float) -> float:
    return P_TX_MW * (8.0 * n_bytes / BITRATE_BPS)


def rx_energy_mj(n_bytes: float) -> float:
    return P_RX_MW * (8.0 * n_bytes / BITRATE_BPS)


def slot_sensor_energy_mj(n: int, b_probe: int, b_payload: int, push_all: bool = False) -> tuple[float, float]:
    """Return (per-sensor energy in mJ/slot, projected battery life in years)."""
    e_sleep = P_SLEEP_MW * SLOT_SEC  # 0.090 mJ over 30s
    e_wu = P_RX_MW * T_WU_SEC        # 0.1128 mJ wake-up overhead
    if push_all:
        # Scheduled periodic push (no WuR needed): every sensor wakes, transmits 75 B payload + receives 11 B ACK
        e_per_node = e_sleep + e_wu + tx_energy_mj(L_PAY_B) + rx_energy_mj(L_ACK_B)
    else:
        # Selective WuR wake-up (2 uW standby = 0.060 mJ/slot) + symmetric 11 B ACK RX on uplink transactions
        e_wur = P_WUR_MW * SLOT_SEC
        e_probe_tx = e_wu + rx_energy_mj(L_REQ_B) + tx_energy_mj(L_META_B) + rx_energy_mj(L_ACK_B)
        e_pay_tx = e_wu + rx_energy_mj(L_GRANT_B) + tx_energy_mj(L_PAY_B) + rx_energy_mj(L_ACK_B)
        e_per_node = e_sleep + e_wur + (b_probe / n) * e_probe_tx + (b_payload / n) * e_pay_tx
    slots_life = BATTERY_J / (e_per_node * 1e-3)
    years_life = (slots_life * SLOT_SEC) / (365.25 * 86400.0)
    return float(e_per_node), float(years_life)


def main():
    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)
    intel = np.load(ROOT / "data/raw/intel_berkeley/intel_panel_30motes.npy").astype(float)
    safety.SAFE_MIN, safety.SAFE_MAX, safety.RANGE = 18.0, 32.0, 14.0
    train = intel[:2000]
    ar = AR1Model.fit(train)
    ar.set_empirical_residuals(train[1:] - (train[:-1] * ar.alpha + ar.beta))
    starts = select_nonoverlapping_heldout_starts(len(intel), 6000, HORIZON, 50)
    ch = CHANNELS["severe_burst"]
    n = 30

    configs = [
        ("All-Push (B_pay=30)", 0, 30, True, lambda: build("max_aoi"), "bounded", 0.0),
        ("1-Stage VoU (B_pr=0,B_pay=4)", 0, 4, False, lambda: TwoStagePolicy("1s-caw", CorrVoUProbe(corr=None, lambda_safety=6.0, w_debt=0.05, metadata_noise_std=MNOISE, use_correlation_credit=False), DebtAwarePayload(V=1.0, w_debt=1.0)), "accumulating", GRACE_C),
        ("1-Stage VoU (B_pr=0,B_pay=6)", 0, 6, False, lambda: TwoStagePolicy("1s-caw6", CorrVoUProbe(corr=None, lambda_safety=6.0, w_debt=0.05, metadata_noise_std=MNOISE, use_correlation_credit=False), DebtAwarePayload(V=1.0, w_debt=1.0)), "accumulating", GRACE_C),
        ("1-Stage VoU (B_pr=0,B_pay=8)", 0, 8, False, lambda: TwoStagePolicy("1s-caw8", CorrVoUProbe(corr=None, lambda_safety=6.0, w_debt=0.05, metadata_noise_std=MNOISE, use_correlation_credit=False), DebtAwarePayload(V=1.0, w_debt=1.0)), "accumulating", GRACE_C),
        ("CAW-VoU (B_pr=2,B_pay=4)", 2, 4, False, lambda: TwoStagePolicy("caw-2-4", CorrVoUProbe(corr=None, lambda_safety=6.0, w_debt=0.05, metadata_noise_std=MNOISE, use_correlation_credit=False), DebtAwarePayload(V=1.0, w_debt=1.0)), "accumulating", GRACE_C),
        ("CAW-VoU (B_pr=4,B_pay=4)", 4, 4, False, lambda: TwoStagePolicy("caw-4-4", CorrVoUProbe(corr=None, lambda_safety=6.0, w_debt=0.05, metadata_noise_std=MNOISE, use_correlation_credit=False), DebtAwarePayload(V=1.0, w_debt=1.0)), "accumulating", GRACE_C),
        ("CAW-VoU (B_pr=6,B_pay=4)", 6, 4, False, lambda: TwoStagePolicy("caw-6-4", CorrVoUProbe(corr=None, lambda_safety=6.0, w_debt=0.05, metadata_noise_std=MNOISE, use_correlation_credit=False), DebtAwarePayload(V=1.0, w_debt=1.0)), "accumulating", GRACE_C),
        ("CAW-VoU (B_pr=8,B_pay=4)", 8, 4, False, lambda: TwoStagePolicy("caw-8-4", CorrVoUProbe(corr=None, lambda_safety=6.0, w_debt=0.05, metadata_noise_std=MNOISE, use_correlation_credit=False), DebtAwarePayload(V=1.0, w_debt=1.0)), "accumulating", GRACE_C),
        ("VoU (B_pr=4,B_pay=4)", 4, 4, False, lambda: TwoStagePolicy("vou-4-4", VoUProbe(lambda_safety=6.0), DebtAwarePayload(V=1.0, w_debt=0.0)), "bounded", 0.0),
        ("MaxAoI (B_pr=4,B_pay=4)", 4, 4, False, lambda: build("max_aoi"), "accumulating", GRACE_C),
        ("AoII-belief (B_pr=4,B_pay=4)", 4, 4, False, lambda: build("aoii", w_vio=1.0, h=4), "accumulating", GRACE_C),
        ("MaxWeight-VoU (B_pr=4,B_pay=4)", 4, 4, False, lambda: make_maxweight_policy("vou"), "bounded", 0.0),
    ]

    rows = []
    for label, b_pr, b_pay, push_all, fac, dm, gm in configs:
        e_mj, yrs = slot_sensor_energy_mj(n, b_pr, b_pay, push_all=push_all)
        losses, misses, rmses = [], [], []
        for wi, start in enumerate(starts):
            m = run_window(
                data=intel, ar=ar, channel=ch, policy=fac(),
                start=int(start), horizon=HORIZON, seed=SEED_BASE + wi * 17,
                b_probe=b_pr, b_payload=b_pay, metadata_noise=MNOISE,
                debt_mode=dm, grace_mult=gm,
            )
            losses.append(m["loss_mean"])
            misses.append(m["missed_violation_pct"])
            rmses.append(m["rmse_mean"])
        rows.append({
            "config": label, "b_probe": b_pr, "b_payload": b_pay,
            "energy_mj_per_slot": e_mj, "battery_years": yrs,
            "loss_mean": float(np.mean(losses)),
            "loss_ci95": float(stats.t.ppf(0.975, df=len(losses) - 1) * np.std(losses, ddof=1) / np.sqrt(len(losses))),
            "missed_vio_mean": float(np.mean(misses)),
            "rmse_mean": float(np.mean(rmses)),
        })
    df = pd.DataFrame(rows)
    df.to_csv(docs / "exp5_energy_pareto.csv", index=False)
    print("\n=== EXP5 ENERGY-SAFETY PARETO ===")
    print(df.to_string(index=False))
    # Print non-WuR broadcast-schedule sensitivity for transparent hardware disclosure
    e_sleep = P_SLEEP_MW * SLOT_SEC
    e_wu = P_RX_MW * T_WU_SEC
    e_nowur = (
        e_sleep
        + 2.0 * (e_wu + rx_energy_mj(L_REQ_B))
        + (4.0 / n) * (tx_energy_mj(L_META_B) + rx_energy_mj(L_ACK_B))
        + (4.0 / n) * (tx_energy_mj(L_PAY_B) + rx_energy_mj(L_ACK_B))
    )
    print(f"\n[Sensitivity] Without uW WuR (all N={n} nodes wake for DL poll/grant bitmap each stage): {e_nowur:.4f} mJ/slot")


if __name__ == "__main__":
    main()
