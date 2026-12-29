#!/usr/bin/env python3
"""Exp 2: Dual-Regime Scalability & 4-Factor Sensitivity Sweeps.

Protocol A (Fixed Budget B=4): N in {30, 50, 100}
Protocol B (Proportional Budget B=floor(alpha*N), alpha=4/30): N in {30, 50, 100, 200}
Single-Factor Sweeps (Intel 50 non-overlapping held-out windows [6000:], N=30):
  1. B_probe in {2, 4, 6, 8}
  2. lambda_safety in {2, 4, 6, 8, 10}
  3. packet_loss in {0.1, 0.2, 0.3, 0.4}
  4. metadata_noise in {0.0, 0.25, 0.5, 1.0}
"""
from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor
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
from probe_transmit.data import expand_virtual_loops, select_nonoverlapping_heldout_starts  # noqa: E402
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


def _make_loss_channel(base: ChannelParams, loss_rate: float) -> ChannelParams:
    p_ok = 1.0 - float(loss_rate)
    return ChannelParams(
        name=f"loss_{loss_rate:.2f}",
        p_gb=base.p_gb,
        p_bg=base.p_bg,
        p_ok_good=float(np.clip(p_ok + 0.10, 0.0, 1.0)),
        p_ok_bad=float(np.clip(p_ok - 0.10, 0.0, 1.0)),
    )


def _eval_one_window(args):
    wi, start, data, ar, ch, b_pr, b_pay, lam, mnoise, policies, smin, smax = args
    safety.SAFE_MIN, safety.SAFE_MAX, safety.RANGE = smin, smax, smax - smin
    seed = SEED_BASE + wi * SEED_STEP
    out = []
    for pname, fac, dm, gm in policies:
        m = run_window(
            data=data, ar=ar, channel=ch, policy=fac(lam, mnoise),
            start=int(start), horizon=HORIZON, seed=seed,
            b_probe=b_pr, b_payload=b_pay, metadata_noise=mnoise,
            debt_mode=dm, grace_mult=gm,
        )
        m.update({"window_id": wi, "policy": pname})
        out.append(m)
    return out


def _eval_policies(data, ar, starts, ch, b_pr, b_pay, lam, mnoise, policies, pool=None):
    tasks = [
        (wi, start, data, ar, ch, b_pr, b_pay, lam, mnoise, policies, safety.SAFE_MIN, safety.SAFE_MAX)
        for wi, start in enumerate(starts)
    ]
    if pool is not None:
        rows = []
        for chunk in pool.map(_eval_one_window, tasks):
            rows.extend(chunk)
        return pd.DataFrame(rows)
    rows = []
    for t in tasks:
        rows.extend(_eval_one_window(t))
    return pd.DataFrame(rows)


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


def _summarize(df, group_cols):
    out = []
    for keys, g in df.groupby(group_cols, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        rec = dict(zip(group_cols, keys))
        for col in ["loss_mean", "rmse_mean", "missed_violation_pct", "max_age", "payload_fairness_jain"]:
            arr = g[col].to_numpy()
            rec[f"{col}"] = float(arr.mean())
            rec[f"{col}_std"] = float(arr.std(ddof=1))
            rec[f"{col}_ci95"] = _ci95(arr)
        rec["loss_ci95"] = rec["loss_mean_ci95"]
        out.append(rec)
    return pd.DataFrame(out)


def _make_caw(lam, mn):
    return make_caw_vou_policy("CAW-VoU", lambda_safety=lam, metadata_noise_std=mn)


def _make_caw_bnd(lam, mn):
    return make_caw_vou_policy("CAW-VoU-bnd", lambda_safety=lam, metadata_noise_std=mn)


def _make_vou(lam, mn):
    return TwoStagePolicy("VoU", VoUProbe(lambda_safety=lam), DebtAwarePayload(V=1.0, w_debt=0.0))


def _make_max_aoi(lam, mn):
    return build("max_aoi")


def _make_aoii(lam, mn):
    return build("aoii", w_vio=1.0, h=4)


def _make_mw_vou(lam, mn):
    return make_maxweight_policy("vou")


def main():
    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)
    intel = np.load(ROOT / "data/raw/intel_berkeley/intel_panel_30motes.npy").astype(float)
    safety.SAFE_MIN, safety.SAFE_MAX, safety.RANGE = 18.0, 32.0, 14.0
    starts = select_nonoverlapping_heldout_starts(len(intel), 6000, HORIZON, 50)
    ch = CHANNELS["severe_burst"]

    scale_policies = [
        ("CAW-VoU", _make_caw, "accumulating", GRACE_C),
        ("CAW-VoU (bounded)", _make_caw_bnd, "bounded", 0.0),
        ("VoU", _make_vou, "bounded", 0.0),
        ("MaxAoI", _make_max_aoi, "accumulating", GRACE_C),
        ("AoII-belief", _make_aoii, "accumulating", GRACE_C),
        ("MaxWeight-VoU", _make_mw_vou, "bounded", 0.0),
    ]

    # 1. Dual-regime scalability (parallelized across CPU cores)
    scale_raw_path = docs / "exp2_scalability_raw.csv"
    scale_rows = []
    with ProcessPoolExecutor(max_workers=min(12, os.cpu_count() or 4)) as pool:
        for regime, specs in [
            ("fixed_B4", [(30, 4), (50, 4), (100, 4)]),
            ("proportional_alpha", [(30, 4), (50, 7), (100, 13), (200, 27)]),
        ]:
            for N, b in specs:
                data_n = intel if N == 30 else expand_virtual_loops(intel, N, split_boundaries=(2000, 6000))
                trn = data_n[:2000]
                arn = AR1Model.fit(trn)
                arn.fit_empirical_residuals(trn, h_max=4)
                df = _eval_policies(data_n, arn, starts, ch, b, b, 6.0, MNOISE, scale_policies, pool=pool)
                df["regime"] = regime
                df["N"] = N
                df["B"] = b
                scale_rows.append(df)
                print(f"  [Scale {regime}] N={N}, B={b} done.")
        df_scale = pd.concat(scale_rows, ignore_index=True)
        df_scale.to_csv(scale_raw_path, index=False)
        df_scale_sum = _summarize(df_scale, ["regime", "N", "B", "policy"])
        p_rows = []
        for (reg, N, B), grp in df_scale.groupby(["regime", "N", "B"], sort=False):
            caw = grp[grp.policy == "CAW-VoU"].sort_values("window_id")["loss_mean"].to_numpy()
            blk = []
            for pol in grp.policy.unique():
                if pol == "CAW-VoU":
                    p, w, lc = np.nan, 0, 0
                else:
                    oth = grp[grp.policy == pol].sort_values("window_id")["loss_mean"].to_numpy()
                    p, w, lc = _two_sided_wilcoxon(caw, oth)
                blk.append({"regime": reg, "N": N, "B": B, "policy": pol, "p_vs_caw": p, "win": w, "loss_cnt": lc})
            for r, ph in zip(blk, _holm_bonferroni([x["p_vs_caw"] for x in blk])):
                r["p_holm"] = ph
            p_rows.extend(blk)
        df_scale_sum = df_scale_sum.merge(pd.DataFrame(p_rows), on=["regime", "N", "B", "policy"])
        df_scale.to_csv(docs / "exp2_scalability_raw.csv", index=False)
        df_scale_sum.to_csv(docs / "exp2_scalability_summary.csv", index=False)
        print("\n=== EXP2 SCALABILITY SUMMARY ===")
        print(df_scale_sum[["regime", "N", "B", "policy", "loss_mean", "loss_ci95", "missed_violation_pct", "rmse_mean", "p_vs_caw", "p_holm", "win", "loss_cnt"]].to_string(index=False))

        # 2. Four sensitivity sweeps on Intel N=30
        train = intel[:2000]
        ar = AR1Model.fit(train)
        ar.fit_empirical_residuals(train, h_max=4)
        sens_policies = scale_policies[:5]

        sweeps = []
        for val in [2, 4, 6, 8]:
            d = _eval_policies(intel, ar, starts, ch, val, 4, 6.0, MNOISE, sens_policies, pool=pool)
            d["sweep"] = "b_probe"; d["val"] = float(val); sweeps.append(d)
        for val in [2.0, 4.0, 6.0, 8.0, 10.0]:
            d = _eval_policies(intel, ar, starts, ch, 4, 4, val, MNOISE, sens_policies, pool=pool)
            d["sweep"] = "lambda_safety"; d["val"] = float(val); sweeps.append(d)
        for val in [0.1, 0.2, 0.3, 0.4]:
            d = _eval_policies(intel, ar, starts, _make_loss_channel(ch, val), 4, 4, 6.0, MNOISE, sens_policies, pool=pool)
            d["sweep"] = "packet_loss"; d["val"] = float(val); sweeps.append(d)
        for val in [0.0, 0.25, 0.5, 1.0]:
            d = _eval_policies(intel, ar, starts, ch, 4, 4, 6.0, val, sens_policies, pool=pool)
            d["sweep"] = "metadata_noise"; d["val"] = float(val); sweeps.append(d)

    df_sens = pd.concat(sweeps, ignore_index=True)
    df_sens_sum = _summarize(df_sens, ["sweep", "val", "policy"])
    df_sens.to_csv(docs / "exp2_sensitivity_raw.csv", index=False)
    df_sens_sum.to_csv(docs / "exp2_sensitivity_summary.csv", index=False)
    print("\n=== EXP2 SENSITIVITY SUMMARY (CAW-VoU vs VoU) ===")
    print(df_sens_sum[df_sens_sum.policy.isin(["CAW-VoU", "VoU", "MaxAoI"])][["sweep", "val", "policy", "loss_mean", "loss_ci95", "missed_violation_pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
