#!/usr/bin/env python3
"""Exp 3: Realistic Wireless Channels (Intel Empirical Connectivity Trace + Correlated G-E Fading).

3A: Map empirical sink-0 packet reception probabilities from Intel Berkeley
    ``connectivity.txt`` onto heterogeneous per-sensor Gilbert-Elliott links
    and evaluate CAW-VoU vs baselines across 50 held-out windows.
3B: Sweep spatially correlated Gilbert-Elliott fading rho_ch in {0.0, 0.3, 0.6, 0.9}
    on Intel 50 held-out windows to quantify robustness when per-arm channel
    independence is violated.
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
from probe_transmit.channel import CHANNELS, ChannelParams  # noqa: E402
from probe_transmit.data import select_nonoverlapping_heldout_starts  # noqa: E402
from probe_transmit.forecast import AR1Model  # noqa: E402
from probe_transmit.policies import (  # noqa: E402
    DebtAwarePayload,
    TwoStagePolicy,
    VoUProbe,
    build,
    make_caw_vou_policy,
)
from probe_transmit.simulator import run_window  # noqa: E402
from policies.maxweight_baseline import make_maxweight_policy  # noqa: E402
from policies.sota_recent_baselines import make_sota_policy  # noqa: E402

SEED_BASE = 50260
SEED_STEP = 17
HORIZON = 240
MNOISE = 0.25
GRACE_C = 2.0


def _ci95(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return 0.0
    return float(stats.t.ppf(0.975, df=len(x) - 1) * np.std(x, ddof=1) / np.sqrt(len(x)))


def load_intel_connectivity_channel(path: Path, n: int = 30) -> tuple[ChannelParams, np.ndarray]:
    """Construct heterogeneous bursty G-E channels matching empirical sink-0 PRR."""
    rows = []
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) == 3 and int(parts[1]) == 0:
                s, prr = int(parts[0]), float(parts[2])
                if prr > 0.05:
                    rows.append((s, prr))
    rows.sort()
    prr_vec = np.array([x[1] for x in rows[:n]], dtype=float)
    # Parameterize each link's G-E kernel so stationary delivery probability
    # matches empirical PRR while preserving burstiness (bad-state p_ok_bad = 0.25 * prr):
    #   stationary bad prob pi_B = p_gb / (p_gb + p_bg)
    #   choose p_ok_good = min(0.98, 0.70 + 0.35 * prr), p_ok_bad = max(0.05, 0.45 * prr)
    #   solve pi_B = (p_ok_good - prr) / (p_ok_good - p_ok_bad)
    p_ok_good = np.minimum(0.98, 0.70 + 0.35 * prr_vec)
    p_ok_bad = np.maximum(0.05, 0.45 * prr_vec)
    pi_b = np.clip((p_ok_good - prr_vec) / np.maximum(p_ok_good - p_ok_bad, 1e-6), 0.05, 0.90)
    # Keep mean burst recovery rate p_gb + p_bg = 0.32 (matches severe_burst timescale)
    rate = 0.32
    p_gb = np.clip(pi_b * rate, 0.02, 0.29)
    p_bg = np.clip((1.0 - pi_b) * rate, 0.03, 0.30)
    ch = ChannelParams(
        name="intel_trace_hetero",
        p_gb=p_gb,
        p_bg=p_bg,
        p_ok_good=p_ok_good,
        p_ok_bad=p_ok_bad,
    )
    return ch, prr_vec


def _holm_bonferroni(pvals: list[float]) -> list[float]:
    valid = [(i, p) for i, p in enumerate(pvals) if p is not None and not np.isnan(p)]
    out = [np.nan] * len(pvals)
    m = len(valid)
    running_max = 0.0
    for rank, (idx, p) in enumerate(sorted(valid, key=lambda x: x[1])):
        adj = min(1.0, (m - rank) * float(p))
        running_max = max(running_max, adj)
        out[idx] = running_max
    return out


def _two_sided_wilcoxon(a: np.ndarray, b: np.ndarray) -> tuple[float, int, int]:
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    w = int(np.sum(d < -1e-12))
    l = int(np.sum(d > 1e-12))
    nz = d[np.abs(d) > 1e-12]
    p = float(stats.wilcoxon(nz, alternative="two-sided")[1]) if nz.size > 0 else 1.0
    return p, w, l


def main():
    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)
    intel = np.load(ROOT / "data/raw/intel_berkeley/intel_panel_30motes.npy").astype(float)
    safety.SAFE_MIN, safety.SAFE_MAX, safety.RANGE = 18.0, 32.0, 14.0
    train = intel[:2000]
    ar = AR1Model.fit(train)
    ar.fit_empirical_residuals(train, h_max=4)
    starts = select_nonoverlapping_heldout_starts(len(intel), 6000, HORIZON, 50)

    policies = [
        ("CAW-VoU", lambda: make_caw_vou_policy("CAW-VoU"), "accumulating", GRACE_C),
        ("CAW-VoU (bounded)", lambda: make_caw_vou_policy("CAW-VoU-bnd"), "bounded", 0.0),
        ("VoU", lambda: TwoStagePolicy("VoU", VoUProbe(lambda_safety=6.0), DebtAwarePayload(V=1.0, w_debt=0.0)), "bounded", 0.0),
        ("MaxAoI", lambda: build("max_aoi"), "accumulating", GRACE_C),
        ("AoII-belief", lambda: build("aoii", w_vio=1.0, h=4), "accumulating", GRACE_C),
        ("MaxWeight-VoU", lambda: make_maxweight_policy("vou"), "bounded", 0.0),
        ("RiskAware-AoII", lambda: make_sota_policy("risk_aoii"), "bounded", 0.0),
        ("Multi-Chan.-Whittle", lambda: make_sota_policy("mc_whittle", gamma=0.0), "bounded", 0.0),
        ("Multi-Chan.-Whittle (thr.)", lambda: make_sota_policy("mc_whittle", gamma=1.0), "bounded", 0.0),
    ]

    # 3A: Empirical Intel Connectivity Channel
    ch_real, prr_vec = load_intel_connectivity_channel(ROOT / "data/raw/intel_berkeley/connectivity.txt", 30)
    print(f"Intel empirical PRR stats: min={prr_vec.min():.3f}, median={np.median(prr_vec):.3f}, max={prr_vec.max():.3f}")
    rows_real = []
    for wi, start in enumerate(starts):
        seed = SEED_BASE + wi * SEED_STEP
        for pname, fac, dm, gm in policies:
            m = run_window(
                data=intel, ar=ar, channel=ch_real, policy=fac(),
                start=int(start), horizon=HORIZON, seed=seed,
                b_probe=4, b_payload=4, metadata_noise=MNOISE,
                debt_mode=dm, grace_mult=gm,
            )
            m.update({"window_id": wi, "policy": pname})
            rows_real.append(m)
    df_real = pd.DataFrame(rows_real)
    ref = df_real[df_real.policy == "CAW-VoU"].sort_values("window_id")["loss_mean"].to_numpy()
    sum_real = []
    for pname, _, _, _ in policies:
        sub = df_real[df_real.policy == pname].sort_values("window_id")
        l = sub["loss_mean"].to_numpy()
        mv = sub["missed_violation_pct"].to_numpy()
        rm = sub["rmse_mean"].to_numpy()
        p, w, lc = (np.nan, 0, 0) if pname == "CAW-VoU" else _two_sided_wilcoxon(ref, l)
        sum_real.append({
            "policy": pname, "loss_mean": l.mean(), "loss_std": float(l.std(ddof=1)), "loss_ci95": _ci95(l),
            "missed_vio_mean": mv.mean(), "missed_vio_ci95": _ci95(mv),
            "rmse_mean": rm.mean(), "payload_success_pct": sub["payload_success_pct"].mean(),
            "p_vs_caw": p, "win": w, "loss_cnt": lc,
        })
    df_real_sum = pd.DataFrame(sum_real)
    df_real_sum["p_holm"] = _holm_bonferroni(df_real_sum["p_vs_caw"].tolist())
    df_real.to_csv(docs / "exp3a_intel_connectivity_raw.csv", index=False)
    df_real_sum.to_csv(docs / "exp3a_intel_connectivity_summary.csv", index=False)
    print("\n=== EXP3A EMPIRICAL INTEL CONNECTIVITY CHANNEL ===")
    print(df_real_sum.to_string(index=False))

    # 3B: Correlated Gilbert-Elliott Fading Sweep
    ch_sb = CHANNELS["severe_burst"]
    rows_corr = []
    for rho_ch in [0.0, 0.3, 0.6, 0.9]:
        for wi, start in enumerate(starts):
            seed = SEED_BASE + wi * SEED_STEP
            for pname, fac, dm, gm in policies[:6]:
                m = run_window(
                    data=intel, ar=ar, channel=ch_sb, policy=fac(),
                    start=int(start), horizon=HORIZON, seed=seed,
                    b_probe=4, b_payload=4, metadata_noise=MNOISE,
                    debt_mode=dm, grace_mult=gm, rho_ch=rho_ch,
                )
                m.update({"rho_ch": rho_ch, "window_id": wi, "policy": pname})
                rows_corr.append(m)
    df_corr = pd.DataFrame(rows_corr)
    sum_corr = []
    for rho_ch in [0.0, 0.3, 0.6, 0.9]:
        grp = df_corr[df_corr.rho_ch == rho_ch]
        ref_c = grp[grp.policy == "CAW-VoU"].sort_values("window_id")["loss_mean"].to_numpy()
        blk = []
        for pname, _, _, _ in policies[:6]:
            sub = grp[grp.policy == pname].sort_values("window_id")
            l = sub["loss_mean"].to_numpy()
            mv = sub["missed_violation_pct"].to_numpy()
            p, w, lc = (np.nan, 0, 0) if pname == "CAW-VoU" else _two_sided_wilcoxon(ref_c, l)
            blk.append({
                "rho_ch": rho_ch, "policy": pname,
                "loss_mean": l.mean(), "loss_ci95": _ci95(l),
                "missed_vio_mean": mv.mean(), "missed_vio_ci95": _ci95(mv),
                "rmse_mean": sub["rmse_mean"].mean(), "p_vs_caw": p, "win": w, "loss_cnt": lc,
            })
        for r, ph in zip(blk, _holm_bonferroni([x["p_vs_caw"] for x in blk])):
            r["p_holm"] = ph
        sum_corr.extend(blk)
    df_corr_sum = pd.DataFrame(sum_corr)
    df_corr.to_csv(docs / "exp3b_correlated_fading_raw.csv", index=False)
    df_corr_sum.to_csv(docs / "exp3b_correlated_fading_summary.csv", index=False)
    print("\n=== EXP3B CORRELATED FADING SWEEP ===")
    print(df_corr_sum.to_string(index=False))


if __name__ == "__main__":
    main()
