#!/usr/bin/env python3
"""Exp 4: Slow-to-Volatile Regime Crossover (Lemma 1 & Proposition 2 Verification).

Tests the theoretical transition from slow-varying fields (epsilon = s/(u-mu) << 1,
where exit-probability VoU matches severity-aware VoU) to volatile/abrupt-shock
fields (epsilon = O(1), where severity-aware VoU reduces extreme overshoot and
safety-critical loss). Tested under both Gaussian and heavy-tailed Student-t
(df=3) innovations across 50 independent trajectories (N=30, B=4/4, severe_burst).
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

from probe_transmit import safety  # noqa: E402
from probe_transmit.channel import CHANNELS  # noqa: E402
from probe_transmit.forecast import AR1Model  # noqa: E402
from probe_transmit.policies import DebtAwarePayload, TwoStagePolicy  # noqa: E402
from probe_transmit.simulator import run_window  # noqa: E402
from new_algorithm import CorrVoUProbe  # noqa: E402

SEED_BASE = 50260
HORIZON = 240
BURN = 200
N_SENS = 30
N_WIN = 50
GRACE_C = 2.0


def _ci95(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return 0.0
    return float(stats.t.ppf(0.975, df=len(x) - 1) * np.std(x, ddof=1) / np.sqrt(len(x)))


def generate_panel(dist: str, target_eps: float, length: int, seed: int) -> tuple[np.ndarray, float]:
    """Generate (length, 30) stationary AR(1) trajectory with pure Gaussian or Student-t (nu=3) noise."""
    rng = np.random.default_rng(seed)
    alpha = 0.96
    s_4step = target_eps * 1.2
    sigma = s_4step / np.sqrt(sum(alpha ** (2 * k) for k in range(4)))
    eq = np.full(N_SENS, 24.5)
    eq[:8] = 30.8
    x = np.zeros((length, N_SENS), dtype=float)
    x[0] = eq
    df = 3.0
    scale_t = np.sqrt(df / (df - 2.0))
    for t in range(1, length):
        if dist == "gaussian":
            innov = rng.normal(0.0, sigma, size=N_SENS)
        else:
            innov = (rng.standard_t(df, size=N_SENS) / scale_t) * sigma
        x[t] = alpha * x[t - 1] + (1.0 - alpha) * eq + innov
    return x, float(sigma)


def main():
    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)
    safety.SAFE_MIN, safety.SAFE_MAX, safety.RANGE = 18.0, 32.0, 14.0
    ch = CHANNELS["severe_burst"]
    eps_grid = [0.15, 0.35, 0.65, 1.00, 1.40]

    rows = []
    for dist in ["gaussian", "student_t"]:
        for eps in eps_grid:
            eps_tag = int(round(eps * 100))
            train_data, _ = generate_panel(dist, eps, length=2000, seed=7700 + eps_tag * 1000 + (0 if dist == "gaussian" else 500))
            ar = AR1Model.fit(train_data)
            ar.set_empirical_residuals(train_data[1:] - (train_data[:-1] * ar.alpha + ar.beta))
            for wi in range(N_WIN):
                traj, _ = generate_panel(dist, eps, length=BURN + HORIZON + 2, seed=880000 + eps_tag * 100 + wi + (0 if dist == "gaussian" else 50000))
                seed = SEED_BASE + wi * 17
                for lab, vmode, rho in [
                    ("Exit-Prob VoU", "classic", 0.0),
                    ("Severity VoU", "severity", 6.0),
                    ("ev-cost VoU", "ev_cost", 6.0),
                ]:
                    pol = TwoStagePolicy(
                        lab,
                        CorrVoUProbe(
                            corr=None, lambda_safety=6.0, w_debt=0.05,
                            metadata_noise_std=0.25, use_correlation_credit=False,
                            vou_mode=vmode, rho=rho,
                        ),
                        DebtAwarePayload(V=1.0, w_debt=1.0),
                    )
                    m = run_window(
                        data=traj, ar=ar, channel=ch, policy=pol,
                        start=BURN, horizon=HORIZON, seed=seed,
                        b_probe=4, b_payload=4, metadata_noise=0.25,
                        debt_mode="accumulating", grace_mult=GRACE_C,
                    )
                    m.update({"dist": dist, "eps": eps, "window_id": wi, "policy": lab})
                    rows.append(m)
            print(f"  [Exp4 {dist}] eps={eps:.2f} done (50 independent trajectories).")

    df = pd.DataFrame(rows)
    summ = []
    for (dist, eps), grp in df.groupby(["dist", "eps"], sort=False):
        ref_l = grp[grp.policy == "Exit-Prob VoU"].sort_values("window_id")["loss_mean"].to_numpy()
        ref_o = grp[grp.policy == "Exit-Prob VoU"].sort_values("window_id")["overshoot_p99"].to_numpy()
        ref_m = grp[grp.policy == "Exit-Prob VoU"].sort_values("window_id")["overshoot_max"].to_numpy()
        for pol in ["Exit-Prob VoU", "Severity VoU", "ev-cost VoU"]:
            sub = grp[grp.policy == pol].sort_values("window_id")
            l = sub["loss_mean"].to_numpy()
            o99 = sub["overshoot_p99"].to_numpy()
            omx = sub["overshoot_max"].to_numpy()
            mv = sub["missed_violation_pct"].to_numpy()
            p_l = np.nan if pol == "Exit-Prob VoU" else float(stats.wilcoxon(l, ref_l, alternative="less")[1]) if not np.allclose(l, ref_l) else 1.0
            p_o = np.nan if pol == "Exit-Prob VoU" else float(stats.wilcoxon(o99, ref_o, alternative="less")[1]) if not np.allclose(o99, ref_o) else 1.0
            p_m = np.nan if pol == "Exit-Prob VoU" else float(stats.wilcoxon(omx, ref_m, alternative="less")[1]) if not np.allclose(omx, ref_m) else 1.0
            summ.append({
                "dist": dist, "eps": eps, "policy": pol,
                "loss_mean": l.mean(), "loss_ci95": _ci95(l),
                "missed_vio_mean": mv.mean(),
                "overshoot_p99": o99.mean(), "overshoot_p99_ci95": _ci95(o99),
                "overshoot_max": omx.mean(), "overshoot_max_ci95": _ci95(omx),
                "overshoot_cond_mean": float(sub["overshoot_cond_mean"].mean()),
                "p_sev_better_loss": p_l, "p_sev_better_p99": p_o, "p_sev_better_max": p_m,
            })
    df_sum = pd.DataFrame(summ)
    df.to_csv(docs / "exp4_volatile_raw.csv", index=False)
    df_sum.to_csv(docs / "exp4_volatile_summary.csv", index=False)
    print("\n=== EXP4 VOLATILE CROSSOVER SUMMARY ===")
    print(df_sum[["dist", "eps", "policy", "loss_mean", "missed_vio_mean", "overshoot_p99", "overshoot_max", "p_sev_better_loss", "p_sev_better_p99", "p_sev_better_max"]].to_string(index=False))


if __name__ == "__main__":
    main()
