#!/usr/bin/env python3
"""Exp 6: Round-3.5 Supplementary Audits (KETI Component Ablation, Lossy Stage-1 Probes, Student-t Heavy Tails).

Produces three standalone CSVs under docs/ without modifying any exp1-exp5 outputs:
  - exp6_keti_ablation.csv
  - exp6_probe_loss_sweep.csv
  - exp6_student_t_heavy_tail.csv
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
from probe_transmit.channel import CHANNELS, stationary_bad_belief_vec, update_bad_belief_vec  # noqa: E402
from probe_transmit.data import select_nonoverlapping_heldout_starts  # noqa: E402
from probe_transmit.forecast import AR1Model  # noqa: E402
from probe_transmit.policies import SchedulerState, build, make_caw_vou_policy  # noqa: E402
from probe_transmit.simulator import run_window  # noqa: E402
from exp3_realistic_channels import load_intel_connectivity_channel  # noqa: E402
from exp4_volatile_regime import generate_panel  # noqa: E402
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


def _paired_wilcoxon(a: np.ndarray, b: np.ndarray) -> tuple[float, int, int]:
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    w = int(np.sum(d < -1e-12))
    l = int(np.sum(d > 1e-12))
    nz = d[np.abs(d) > 1e-12]
    if nz.size == 0:
        return 1.0, w, l
    _, p = stats.wilcoxon(nz, alternative="two-sided")
    return float(p), w, l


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


def run_keti_ablation(docs: Path) -> pd.DataFrame:
    keti = np.load(ROOT / "data/raw/_candidates/keti_smartbuilding/keti_clean_panel.npy").astype(float)
    train = keti[:700]
    smin, smax = float(np.percentile(train, 2.5)), float(np.percentile(train, 97.5))
    safety.SAFE_MIN, safety.SAFE_MAX, safety.RANGE = smin, smax, smax - smin
    ar = AR1Model.fit(train)
    ar.fit_empirical_residuals(train, h_max=4)
    starts = select_nonoverlapping_heldout_starts(len(keti), 700, HORIZON, 6)
    ch = CHANNELS["severe_burst"]

    specs = [
        ("Full CAW-VoU (unified)", dict(stage1_mode="shadow_voi", post_mode="student_t", use_persistent_belief=True, ecdf_mode="multi_h_pooled", w_debt_pr=0.05, w_debt_pay=1.0), "accumulating", GRACE_C),
        ("w/o Persistent Belief (h=4)", dict(stage1_mode="shadow_voi", post_mode="student_t", use_persistent_belief=False, ecdf_mode="multi_h_pooled", w_debt_pr=0.05, w_debt_pay=1.0), "accumulating", GRACE_C),
        ("Gaussian Phi Surrogate", dict(stage1_mode="shadow_voi", post_mode="student_t", use_persistent_belief=True, ecdf_mode="gaussian", w_debt_pr=0.05, w_debt_pay=1.0), "accumulating", GRACE_C),
        ("1-Step Pooled ECDF", dict(stage1_mode="shadow_voi", post_mode="student_t", use_persistent_belief=True, ecdf_mode="step1_pernode", w_debt_pr=0.05, w_debt_pay=1.0), "accumulating", GRACE_C),
        ("Per-Node Unpooled ECDF", dict(stage1_mode="shadow_voi", post_mode="student_t", use_persistent_belief=True, ecdf_mode="pernode_unpooled", w_debt_pr=0.05, w_debt_pay=1.0), "accumulating", GRACE_C),
        ("w/o Student-t (Gaussian Kalman)", dict(stage1_mode="shadow_voi", post_mode="kalman", use_persistent_belief=True, ecdf_mode="multi_h_pooled", w_debt_pr=0.05, w_debt_pay=1.0), "accumulating", GRACE_C),
        ("w/o Shadow-Price VoI (Prior-VoU)", dict(stage1_mode="prior", post_mode="student_t", use_persistent_belief=True, ecdf_mode="multi_h_pooled", w_debt_pr=0.05, w_debt_pay=1.0), "accumulating", GRACE_C),
        ("No Grace Debt (w_debt=0)", dict(stage1_mode="shadow_voi", post_mode="student_t", use_persistent_belief=True, ecdf_mode="multi_h_pooled", w_debt_pr=0.0, w_debt_pay=0.0), "accumulating", GRACE_C),
        ("Bounded Deficit", dict(stage1_mode="shadow_voi", post_mode="student_t", use_persistent_belief=True, ecdf_mode="multi_h_pooled", w_debt_pr=0.05, w_debt_pay=1.0), "bounded", 0.0),
    ]
    raw_map = {}
    for lab, kw, dm, gm in specs:
        ls, mvs, ages = [], [], []
        for wi, st in enumerate(starts):
            m = run_window(
                data=keti, ar=ar, channel=ch, policy=make_caw_vou_policy(lab, **kw),
                start=int(st), horizon=HORIZON, seed=SEED_BASE + wi * SEED_STEP,
                b_probe=4, b_payload=4, metadata_noise=MNOISE, debt_mode=dm, grace_mult=gm,
            )
            ls.append(m["loss_mean"])
            mvs.append(m["missed_violation_pct"])
            ages.append(m["max_age"])
        raw_map[lab] = (np.array(ls), np.array(mvs), np.array(ages))

    ref = raw_map["Full CAW-VoU (unified)"][0]
    rows, pvals = [], []
    for lab, _, _, _ in specs:
        ls, mvs, ages = raw_map[lab]
        p, w, lc = _paired_wilcoxon(ref, ls) if lab != "Full CAW-VoU (unified)" else (np.nan, 0, 0)
        pvals.append(p)
        rows.append({
            "variant": lab,
            "loss_mean": float(ls.mean()),
            "loss_ci95": _ci95(ls),
            "missed_vio_mean": float(mvs.mean()),
            "max_age_mean": float(ages.mean()),
            "p_vs_full": p,
            "win": w,
            "loss_cnt": lc,
        })
    for r, ph in zip(rows, _holm_bonferroni(pvals)):
        r["p_holm"] = ph
    df = pd.DataFrame(rows)
    df.to_csv(docs / "exp6_keti_ablation.csv", index=False)
    print("\n=== EXP6 KETI COMPONENT ABLATION (n=6) ===")
    print(df.to_string(index=False))
    return df


def _run_coupled_probe_window(
    data: np.ndarray,
    ar: AR1Model,
    channel,
    policy,
    start: int,
    horizon: int,
    seed: int,
    b_probe: int,
    b_payload: int,
    metadata_noise: float,
    q_bad,
    q_good,
    debt_mode: str,
    grace_mult: float,
) -> tuple[float, float, float]:
    """Run window where Stage-1 probe erasure depends on the same slot's latent G-E link state c_i(t)."""
    rng = np.random.default_rng(seed)
    meta_rng = np.random.default_rng(seed + 999999)
    n = data.shape[1]
    xh = data[start].copy()
    age = np.zeros(n, dtype=int)
    pi_bad = stationary_bad_belief_vec(channel, n)
    bad = np.zeros(n, dtype=bool)
    state = SchedulerState(
        n=n, b_probe=b_probe, b_payload=b_payload, rng=rng, ar=ar, channel=channel,
        xh=xh, age=age, payload_counts=np.zeros(n), probe_counts=np.zeros(n),
        total_payload_choices=0, total_probe_choices=0, pi_bad=pi_bad,
        last_metadata=data[start].copy(), last_metadata_age=np.zeros(n, dtype=int),
        debt_mode=debt_mode, grace_mult=grace_mult,
        probe_service_age=np.zeros(n, dtype=float), payload_service_age=np.zeros(n, dtype=float),
        meta_rng=meta_rng, belief_mu=data[start].copy(), belief_var=np.zeros(n, dtype=float),
    )
    losses, missed = [], []
    for k in range(start + 1, start + horizon):
        x_true = data[k]
        state.belief_mu = ar.alpha * state.belief_mu + ar.beta
        state.belief_var = (ar.alpha ** 2) * state.belief_var + ar.sigma ** 2
        if b_probe > 0:
            state.probe_service_age += 1.0
        state.payload_service_age += 1.0

        # Advance latent Markov channel first so Stage 1 & Stage 2 share the exact same slot c_i(t)
        flip_bg = (rng.random(n) < channel.p_bg) & bad
        flip_gb = (rng.random(n) < channel.p_gb) & (~bad)
        bad = (bad & ~flip_bg) | flip_gb

        probe_set = policy.probe_policy.select_probe(state) if b_probe > 0 else np.empty(0, dtype=int)
        metadata = state.xh.copy()
        mask = np.zeros(n, dtype=bool)
        for i in probe_set:
            q_d = (q_bad[i] if np.ndim(q_bad) > 0 else q_bad) if bad[i] else (q_good[i] if np.ndim(q_good) > 0 else q_good)
            if meta_rng.random() >= q_d:
                val = x_true[i] + (meta_rng.normal(0.0, metadata_noise) if metadata_noise > 0 else 0.0)
                metadata[i] = val
                mask[i] = True
                state.last_metadata[i] = val
                state.last_metadata_age[i] = 0
            state.probe_counts[i] += 1
            state.total_probe_choices += 1
        state.last_metadata_age += 1
        if b_probe > 0 and len(probe_set) > 0:
            state.probe_service_age[np.asarray(probe_set, dtype=int)] = 0.0

        payload_set = policy.payload_policy.select(state, probe_set, metadata, mask)
        state.age += 1
        served = np.zeros(n, dtype=bool)
        if len(payload_set) > 0:
            idx = np.asarray(payload_set, dtype=int)
            served[idx] = True
            state.payload_counts[idx] += 1
            state.total_payload_choices += idx.size

        p_ok = np.where(bad, channel.p_ok_bad, channel.p_ok_good)
        ok_vec = (rng.random(n) < p_ok) & served
        state.pi_bad = update_bad_belief_vec(state.pi_bad, ok_vec, served, channel)
        for i in np.where(ok_vec & served)[0]:
            state.xh[i] = x_true[i]
            state.age[i] = 0
            state.belief_mu[i] = x_true[i]
            state.belief_var[i] = 0.0
        if len(payload_set) > 0:
            state.payload_service_age[np.asarray(payload_set, dtype=int)] = 0.0
        sl, sm, _ = safety.loss_terms(x_true, state.xh)
        losses.append(sl)
        missed.append(sm)
    return float(np.mean(losses)), float(100.0 * np.mean(missed)), float(state.age.max())


def run_probe_loss_sweep(docs: Path) -> pd.DataFrame:
    intel = np.load(ROOT / "data/raw/intel_berkeley/intel_panel_30motes.npy").astype(float)
    safety.SAFE_MIN, safety.SAFE_MAX, safety.RANGE = 18.0, 32.0, 14.0
    train = intel[:2000]
    ar = AR1Model.fit(train)
    ar.fit_empirical_residuals(train, h_max=4)
    starts = select_nonoverlapping_heldout_starts(len(intel), 6000, HORIZON, 50)
    ch_sb = CHANNELS["severe_burst"]
    ch_emp, _ = load_intel_connectivity_channel(ROOT / "data/raw/intel_berkeley/connectivity.txt", n=30)

    policies = [
        ("CAW-VoU", lambda: make_caw_vou_policy("CAW-VoU"), "accumulating", GRACE_C),
        ("MaxWeight-VoU", lambda: make_maxweight_policy("vou"), "bounded", 0.0),
        ("MaxAoI", lambda: build("max_aoi"), "accumulating", GRACE_C),
        ("AoII-belief", lambda: build("aoii", w_vio=1.0, h=4), "accumulating", GRACE_C),
    ]

    rows = []
    # Part 1: Independent Stage-1 erasure sweep via canonical simulator.run_window
    for cname, ch in [("severe_burst", ch_sb), ("empirical_PRR", ch_emp)]:
        q_list = [0.0, 0.1, 0.2, 0.3, 0.5] if cname == "severe_burst" else [0.0, 0.1, 0.2, 0.3]
        for q_pr in q_list:
            raw = {}
            for pname, fac, dm, gm in policies:
                ls, mvs, ages = [], [], []
                for wi, st in enumerate(starts):
                    m = run_window(
                        data=intel, ar=ar, channel=ch, policy=fac(),
                        start=int(st), horizon=HORIZON, seed=SEED_BASE + wi * SEED_STEP,
                        b_probe=4, b_payload=4, metadata_noise=MNOISE, metadata_loss=q_pr,
                        debt_mode=dm, grace_mult=gm,
                    )
                    ls.append(m["loss_mean"])
                    mvs.append(m["missed_violation_pct"])
                    ages.append(m["max_age"])
                raw[pname] = (np.array(ls), np.array(mvs), np.array(ages))
            ref = raw["CAW-VoU"][0]
            for pname, _, _, _ in policies:
                ls, mvs, ages = raw[pname]
                p, w, lc = _paired_wilcoxon(ref, ls) if pname != "CAW-VoU" else (np.nan, 0, 0)
                rows.append({
                    "mode": "independent", "channel": cname, "regime": f"q_pr={q_pr:.1f}", "q_pr": q_pr,
                    "policy": pname, "loss_mean": float(ls.mean()), "loss_ci95": _ci95(ls),
                    "missed_vio_mean": float(mvs.mean()), "max_age_mean": float(ages.mean()),
                    "p_vs_caw": p, "win": w, "loss_cnt": lc,
                })

    # Part 2: Same-slot Gilbert-Elliott coupled Stage-1 erasures
    for cname, ch in [("severe_burst", ch_sb), ("empirical_PRR", ch_emp)]:
        q_full_g = 1.0 - ch.p_ok_good
        q_full_b = 1.0 - ch.p_ok_bad
        for rname, qg, qb in [
            ("coupled_half", 0.5 * q_full_g, 0.5 * q_full_b),
            ("coupled_full", q_full_g, q_full_b),
        ]:
            raw = {}
            for pname, fac, dm, gm in policies[:3]:
                ls, mvs, ages = [], [], []
                for wi, st in enumerate(starts):
                    l1, m1, a1 = _run_coupled_probe_window(
                        intel, ar, ch, fac(), int(st), HORIZON, SEED_BASE + wi * SEED_STEP,
                        4, 4, MNOISE, qb, qg, dm, gm,
                    )
                    ls.append(l1); mvs.append(m1); ages.append(a1)
                raw[pname] = (np.array(ls), np.array(mvs), np.array(ages))
            ref = raw["CAW-VoU"][0]
            for pname, _, _, _ in policies[:3]:
                ls, mvs, ages = raw[pname]
                p, w, lc = _paired_wilcoxon(ref, ls) if pname != "CAW-VoU" else (np.nan, 0, 0)
                rows.append({
                    "mode": "same_slot_coupled", "channel": cname, "regime": rname, "q_pr": np.nan,
                    "policy": pname, "loss_mean": float(ls.mean()), "loss_ci95": _ci95(ls),
                    "missed_vio_mean": float(mvs.mean()), "max_age_mean": float(ages.mean()),
                    "p_vs_caw": p, "win": w, "loss_cnt": lc,
                })

    df = pd.DataFrame(rows)
    df.to_csv(docs / "exp6_probe_loss_sweep.csv", index=False)
    print("\n=== EXP6 STAGE-1 PROBE LOSS SWEEP ===")
    print(df.to_string(index=False))
    return df


def run_student_t_comparison(docs: Path) -> pd.DataFrame:
    safety.SAFE_MIN, safety.SAFE_MAX, safety.RANGE = 18.0, 32.0, 14.0
    ch = CHANNELS["severe_burst"]
    rows = []
    for eps in [0.65, 1.0, 1.4]:
        eps_tag = int(round(eps * 100))
        tr, _ = generate_panel("student_t", eps, length=2000, seed=7700 + eps_tag * 1000 + 500)
        ar = AR1Model.fit(tr)
        ar.fit_empirical_residuals(tr, h_max=4)
        l_st, l_km, o_st, o_km = [], [], [], []
        for wi in range(50):
            traj, _ = generate_panel("student_t", eps, length=200 + HORIZON + 2, seed=880000 + eps_tag * 100 + wi + 50000)
            seed = SEED_BASE + wi * SEED_STEP
            m_st = run_window(
                data=traj, ar=ar, channel=ch, policy=make_caw_vou_policy("st", post_mode="student_t"),
                start=200, horizon=HORIZON, seed=seed, b_probe=4, b_payload=4,
                metadata_noise=MNOISE, debt_mode="accumulating", grace_mult=GRACE_C,
            )
            m_km = run_window(
                data=traj, ar=ar, channel=ch, policy=make_caw_vou_policy("km", post_mode="kalman"),
                start=200, horizon=HORIZON, seed=seed, b_probe=4, b_payload=4,
                metadata_noise=MNOISE, debt_mode="accumulating", grace_mult=GRACE_C,
            )
            l_st.append(m_st["loss_mean"]); l_km.append(m_km["loss_mean"])
            o_st.append(m_st["overshoot_max"]); o_km.append(m_km["overshoot_max"])
        l_st_a, l_km_a = np.array(l_st), np.array(l_km)
        o_st_a, o_km_a = np.array(o_st), np.array(o_km)
        p_l, w_l, lc_l = _paired_wilcoxon(l_st_a, l_km_a)
        p_o, w_o, lc_o = _paired_wilcoxon(o_st_a, o_km_a)
        rows.append({
            "eps": eps,
            "student_t_loss": float(l_st_a.mean()), "kalman_loss": float(l_km_a.mean()),
            "p_loss": p_l, "win_loss": w_l, "loss_loss": lc_l,
            "student_t_max_over": float(o_st_a.mean()), "kalman_max_over": float(o_km_a.mean()),
            "p_max_over": p_o, "win_over": w_o, "loss_over": lc_o,
        })
    df = pd.DataFrame(rows)
    df.to_csv(docs / "exp6_student_t_heavy_tail.csv", index=False)
    print("\n=== EXP6 STUDENT-T IRLS VS KALMAN ON STUDENT-T_3 SHOCKS ===")
    print(df.to_string(index=False))
    return df


def main():
    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)
    run_keti_ablation(docs)
    run_probe_loss_sweep(docs)
    run_student_t_comparison(docs)


if __name__ == "__main__":
    main()
