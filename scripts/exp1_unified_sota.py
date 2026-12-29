#!/usr/bin/env python3
"""Exp 1: Unified SOTA, Debt-Mode, Whittle, Cross-Dataset, and Danger-Term Benchmark.

Produces all primary tables under one consistent protocol:
  - Chronological Train -> Out-of-Sample Val (calibrated c=2.0) -> Held-Out Test
  - Intel: train [0, 2000), held-out [6000, 32344) with 50 NON-OVERLAPPING windows (h=240)
  - Beijing: train [0, 2000), held-out [6000, 35063) with 50 NON-OVERLAPPING windows (h=240)
  - KETI: train [0, 700), held-out [700, 2186) with 6 non-overlapping windows (h=240)
  - Unified channel = severe_burst, metadata_noise = 0.25, SEED_BASE = 50260
  - Canonical CAW-VoU: per-arm (nocorr), exact pre-sorted ECDF, grace-accumulating debt (c=2.0)

Outputs under docs/:
  - exp1_intel_sota_raw.csv, exp1_intel_sota_summary.csv
  - exp1_intel_danger_ablation.csv
  - exp1_cross_dataset_raw.csv, exp1_cross_dataset_summary.csv
  - exp1_singlethread_runtime.csv
"""
from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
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
from probe_transmit.data import (  # noqa: E402
    select_nonoverlapping_heldout_starts,
    select_spaced_heldout_starts,
)
from probe_transmit.forecast import AR1Model  # noqa: E402
from probe_transmit.policies import (  # noqa: E402
    DebtAwarePayload,
    PosteriorVoUPayload,
    TwoStagePolicy,
    VoUProbe,
    build,
    make_caw_vou_policy,
)
from probe_transmit.simulator import run_window  # noqa: E402
from new_algorithm import fit_correlation  # noqa: E402
from policies.aoii_baseline import make_aoii_policy  # noqa: E402
from policies.dt_aoi_baseline import make_dt_aoi_policy  # noqa: E402
from policies.maxweight_baseline import make_maxweight_policy  # noqa: E402
from policies.sota_recent_baselines import make_sota_policy  # noqa: E402
from policies.voi_baseline import make_voi_policy  # noqa: E402
from policies.whittle_baseline import WhittlePayload, WhittleProbe  # noqa: E402
from policies.whittle_exact import WhittleExactProbe  # noqa: E402

SEED_BASE = 50260
SEED_STEP = 17
HORIZON = 240
MNOISE = 0.25
GRACE_C = 2.0

_G = {}


def _ci95(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return 0.0
    tcrit = float(stats.t.ppf(0.975, df=len(x) - 1))
    return tcrit * float(np.std(x, ddof=1) / np.sqrt(len(x)))


def _paired_wilcoxon(a: np.ndarray, b: np.ndarray) -> tuple[float, int, int, int]:
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    w = int(np.sum(d < -1e-12))
    l = int(np.sum(d > 1e-12))
    t = int(len(d) - w - l)
    nz = d[np.abs(d) > 1e-12]
    if nz.size == 0:
        return 1.0, w, l, t
    _, p = stats.wilcoxon(nz, alternative="two-sided")
    return float(p), w, l, t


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


def _build_intel_policies(R: np.ndarray):
    # Returns list of (name, policy, debt_mode, grace_mult, family)
    return [
        # Proposed unified Bayesian-posterior CAW-VoU & structural ablations
        ("CAW-VoU", make_caw_vou_policy("CAW-VoU"), "accumulating", GRACE_C, "Proposed"),
        ("CAW-VoU (accum, c=0)", make_caw_vou_policy("CAW-VoU-acc0"), "accumulating", 0.0, "Ablation"),
        ("CAW-VoU (bounded)", make_caw_vou_policy("CAW-VoU-bnd"), "bounded", 0.0, "Ablation"),
        ("CAW-VoU (corr-greedy)", make_caw_vou_policy("CAW-VoU-corr", corr=R, use_correlation_credit=True), "accumulating", GRACE_C, "Ablation"),
        # Pull-based / Belief-only baselines
        ("VoU", TwoStagePolicy("VoU", VoUProbe(lambda_safety=6.0), DebtAwarePayload(V=1.0, w_debt=0.0)), "bounded", 0.0, "VoU-no-debt"),
        ("MaxAoI", build("max_aoi"), "accumulating", GRACE_C, "Freshness"),
        ("AoII-belief", build("aoii", w_vio=1.0, h=4), "accumulating", GRACE_C, "AoII-belief"),
        ("MaxWeight-AoI", make_maxweight_policy("aoi"), "bounded", 0.0, "MaxWeight"),
        ("MaxWeight-VoU", make_maxweight_policy("vou"), "bounded", 0.0, "MaxWeight"),
        ("VarRed-greedy", make_voi_policy("greedy"), "bounded", 0.0, "VarRed"),
        ("VarRed+debt", make_voi_policy("debt"), "bounded", 0.0, "VarRed"),
        ("DT+AoI", make_dt_aoi_policy("greedy"), "bounded", 0.0, "DT-AoI"),
        ("DT+AoI+debt", make_dt_aoi_policy("debt"), "bounded", 0.0, "DT-AoI"),
        ("QAoI-Whittle", make_sota_policy("qaoi_whittle"), "bounded", 0.0, "Recent-SOTA"),
        ("RiskAware-AoII", make_sota_policy("risk_aoii"), "bounded", 0.0, "Recent-SOTA"),
        ("Online-Whittle", make_sota_policy("online_whittle", gamma=0.0), "bounded", 0.0, "Recent-SOTA"),
        ("Online-Whittle (thr.)", make_sota_policy("online_whittle", gamma=1.0), "bounded", 0.0, "Recent-SOTA"),
        ("QVAoI", make_sota_policy("qvaoi"), "bounded", 0.0, "Recent-SOTA"),
        ("Multi-Chan.-Whittle", make_sota_policy("mc_whittle", gamma=0.0), "bounded", 0.0, "Recent-SOTA"),
        ("Multi-Chan.-Whittle (thr.)", make_sota_policy("mc_whittle", gamma=1.0), "bounded", 0.0, "Recent-SOTA"),
        ("Whittle-heuristic", TwoStagePolicy("Whittle-heuristic", WhittleProbe(h=0), WhittlePayload(h=0)), "bounded", 0.0, "Whittle"),
        ("Whittle-exact", TwoStagePolicy("Whittle-exact", WhittleExactProbe(lambda_safety=6.0, h=0, n_grid=16, vi_max_iter=50), DebtAwarePayload(V=1.0, w_debt=1.0)), "accumulating", GRACE_C, "Whittle"),
        ("Whittle-exact (pers.)", TwoStagePolicy("Whittle-exact-pers", WhittleExactProbe(lambda_safety=6.0, h=0, n_grid=16, vi_max_iter=50), PosteriorVoUPayload(w_debt=1.0)), "accumulating", GRACE_C, "Whittle"),
        # Genie-aided oracle AoII reference
        ("AoII-oracle", make_aoii_policy("greedy"), "bounded", 0.0, "Oracle-Ref"),
        ("AoII-oracle+debt", make_aoii_policy("debt"), "bounded", 0.0, "Oracle-Ref"),
        ("AoII-oracle+debt+thr", make_aoii_policy("debt_threshold"), "bounded", 0.0, "Oracle-Ref"),
    ]


def _init_worker(data_path: str, safe_min: float, safe_max: float, train_len: int):
    safety.SAFE_MIN = safe_min
    safety.SAFE_MAX = safe_max
    safety.RANGE = safe_max - safe_min
    data = np.load(data_path).astype(float)
    train = data[:train_len]
    ar = AR1Model.fit(train)
    ar.fit_empirical_residuals(train, h_max=4)
    R = fit_correlation(train, shrinkage=0.1)
    _G["data"] = data
    _G["ar"] = ar
    _G["R"] = R
    _G["ch"] = CHANNELS["severe_burst"]


def _run_intel_window(args):
    wi, start = args
    seed = SEED_BASE + wi * SEED_STEP
    out = []
    for pname, pol, dmode, gm, fam in _build_intel_policies(_G["R"]):
        m = run_window(
            data=_G["data"], ar=_G["ar"], channel=_G["ch"], policy=pol,
            start=int(start), horizon=HORIZON, seed=seed,
            b_probe=4, b_payload=4, metadata_noise=MNOISE,
            debt_mode=dmode, grace_mult=gm,
        )
        m.update({"window_id": wi, "policy": pname, "family": fam})
        out.append(m)
    return out


def measure_singlethread_runtimes(data, ar, R, starts):
    """Measure clean, single-threaded, warmed-up ms/slot on 5 windows for all policies."""
    ch = CHANNELS["severe_burst"]
    # Warm up ECDF/SciPy once
    _ = run_window(
        data=data, ar=ar, channel=ch,
        policy=make_caw_vou_policy("warm"),
        start=int(starts[0]), horizon=HORIZON, seed=SEED_BASE,
        b_probe=4, b_payload=4, metadata_noise=MNOISE, debt_mode="accumulating", grace_mult=GRACE_C,
        compute_diagnostics=False,
    )
    rt_map = {}
    n_win = 5
    for pname, pol, dmode, gm, _ in _build_intel_policies(R):
        # Rebuild fresh each window
        times = []
        for wi in range(n_win):
            fresh_pol = [p for n, p, _, _, _ in _build_intel_policies(R) if n == pname][0]
            t0 = time.perf_counter()
            run_window(
                data=data, ar=ar, channel=ch, policy=fresh_pol,
                start=int(starts[wi]), horizon=HORIZON, seed=SEED_BASE + wi * SEED_STEP,
                b_probe=4, b_payload=4, metadata_noise=MNOISE,
                debt_mode=dmode, grace_mult=gm,
                compute_diagnostics=False,
            )
            dt = 1000.0 * (time.perf_counter() - t0) / max(HORIZON - 1, 1)
            times.append(dt)
        rt_map[pname] = float(np.mean(times))
    return rt_map


def run_danger_ablation(data, ar, starts):
    ch = CHANNELS["severe_burst"]
    configs = [
        ("Classic ECDF P_vio", "classic", 0.0),
        ("ev-cost (rho=1)", "ev_cost", 1.0),
        ("ev-cost (rho=3)", "ev_cost", 3.0),
        ("ev-cost (rho=6)", "ev_cost", 6.0),
        ("severity (rho=3)", "severity", 3.0),
        ("severity (rho=6)", "severity", 6.0),
    ]
    rows = []
    for wi, start in enumerate(starts):
        seed = SEED_BASE + wi * SEED_STEP
        for lab, vmode, rho in configs:
            pol = make_caw_vou_policy(lab, vou_mode=vmode, rho=rho)
            m = run_window(
                data=data, ar=ar, channel=ch, policy=pol,
                start=int(start), horizon=HORIZON, seed=seed,
                b_probe=4, b_payload=4, metadata_noise=MNOISE,
                debt_mode="accumulating", grace_mult=GRACE_C,
            )
            m.update({"window_id": wi, "danger_term": lab})
            rows.append(m)
    df = pd.DataFrame(rows)
    base_loss = df[df.danger_term == "Classic ECDF P_vio"].sort_values("window_id")["loss_mean"].to_numpy()
    summ = []
    for lab, _, _ in configs:
        sub = df[df.danger_term == lab].sort_values("window_id")
        l = sub["loss_mean"].to_numpy()
        p, w, lo, ti = _paired_wilcoxon(base_loss, l) if lab != "Classic ECDF P_vio" else (1.0, 0, 0, 0)
        summ.append({
            "danger_term": lab,
            "loss_mean": l.mean(),
            "loss_ci95": _ci95(l),
            "missed_vio_mean": sub["missed_violation_pct"].mean(),
            "missed_vio_ci95": _ci95(sub["missed_violation_pct"].to_numpy()),
            "overshoot_p99": sub["overshoot_p99"].mean(),
            "overshoot_max": sub["overshoot_max"].mean(),
            "loss_ratio": l.mean() / base_loss.mean(),
            "p_vs_classic": p,
        })
    return pd.DataFrame(summ)


def run_cross_dataset():
    datasets = [
        ("Beijing", ROOT / "data/raw/_candidates/beijing_prsa/beijing_temp_panel.npy", 2000, 6000, 50, "nonoverlap"),
        ("KETI", ROOT / "data/raw/_candidates/keti_smartbuilding/keti_clean_panel.npy", 700, 700, 6, "nonoverlap"),
    ]
    all_rows = []
    summ_rows = []
    for dname, dpath, train_len, start_min, n_win, mode in datasets:
        data = np.load(dpath).astype(float)
        train = data[:train_len]
        lo, hi = float(np.percentile(train, 2.5)), float(np.percentile(train, 97.5))
        safety.SAFE_MIN, safety.SAFE_MAX, safety.RANGE = lo, hi, hi - lo
        ar = AR1Model.fit(train)
        ar.fit_empirical_residuals(train, h_max=4)
        if mode == "nonoverlap":
            starts = select_nonoverlapping_heldout_starts(len(data), start_min, HORIZON, n_win)
        else:
            starts = select_spaced_heldout_starts(len(data), start_min, HORIZON, n_win)
        ch = CHANNELS["severe_burst"]
        pol_specs = [
            ("CAW-VoU", lambda: make_caw_vou_policy("CAW-VoU"), "accumulating", GRACE_C),
            ("CAW-VoU (bounded)", lambda: make_caw_vou_policy("CAW-VoU-bnd"), "bounded", 0.0),
            ("VoU", lambda: VoUProbe(lambda_safety=6.0) if False else TwoStagePolicy("VoU", VoUProbe(lambda_safety=6.0), DebtAwarePayload(V=1.0, w_debt=0.0)), "bounded", 0.0),
            ("MaxAoI", lambda: build("max_aoi"), "accumulating", GRACE_C),
            ("AoII-belief", lambda: build("aoii", w_vio=1.0, h=4), "accumulating", GRACE_C),
            ("MaxWeight-AoI", lambda: make_maxweight_policy("aoi"), "bounded", 0.0),
            ("MaxWeight-VoU", lambda: make_maxweight_policy("vou"), "bounded", 0.0),
            ("VarRed-greedy", lambda: make_voi_policy("greedy"), "bounded", 0.0),
            ("VarRed+debt", lambda: make_voi_policy("debt"), "bounded", 0.0),
            ("Whittle-heuristic", lambda: TwoStagePolicy("Whittle-heuristic", WhittleProbe(h=0), WhittlePayload(h=0)), "bounded", 0.0),
            ("AoII-oracle", lambda: make_aoii_policy("greedy"), "bounded", 0.0),
        ]
        d_rows = []
        for wi, start in enumerate(starts):
            seed = SEED_BASE + wi * SEED_STEP
            for pname, fac, dmode, gm in pol_specs:
                m = run_window(
                    data=data, ar=ar, channel=ch, policy=fac(),
                    start=int(start), horizon=HORIZON, seed=seed,
                    b_probe=4, b_payload=4, metadata_noise=MNOISE,
                    debt_mode=dmode, grace_mult=gm,
                )
                m.update({"dataset": dname, "window_id": wi, "policy": pname})
                d_rows.append(m)
                all_rows.append(m)
        df_d = pd.DataFrame(d_rows)
        ref = df_d[df_d.policy == "CAW-VoU"].sort_values("window_id")["loss_mean"].to_numpy()
        d_summ = []
        for pname, _, _, _ in pol_specs:
            sub = df_d[df_d.policy == pname].sort_values("window_id")
            l = sub["loss_mean"].to_numpy()
            mv = sub["missed_violation_pct"].to_numpy()
            rm = sub["rmse_mean"].to_numpy()
            p, w, lo_c, ti = _paired_wilcoxon(ref, l) if pname != "CAW-VoU" else (np.nan, 0, 0, 0)
            d_summ.append({
                "dataset": dname, "policy": pname, "n_windows": len(sub),
                "loss_mean": l.mean(), "loss_std": float(l.std(ddof=1)), "loss_ci95": _ci95(l),
                "rmse_mean": rm.mean(), "rmse_ci95": _ci95(rm),
                "missed_vio_mean": mv.mean(), "missed_vio_ci95": _ci95(mv),
                "max_age_mean": sub["max_age"].mean(),
                "jain_payload": sub["payload_fairness_jain"].mean(),
                "p_vs_caw": p, "win": w, "loss_cnt": lo_c, "tie": ti,
            })
        p_holms = _holm_bonferroni([r["p_vs_caw"] for r in d_summ])
        for r, ph in zip(d_summ, p_holms):
            r["p_holm"] = ph
        summ_rows.extend(d_summ)
    return pd.DataFrame(all_rows), pd.DataFrame(summ_rows)


def run_safeharbor_and_component_ablation():
    """Evaluate every Safe-Harbor surrogate choice and CAW-VoU module on Intel 50w + Beijing 50w."""
    intel = np.load(ROOT / "data/raw/intel_berkeley/intel_panel_30motes.npy").astype(float)
    beijing = np.load(ROOT / "data/raw/_candidates/beijing_prsa/beijing_temp_panel.npy").astype(float)
    specs = [
        ("Full CAW-VoU (unified)", dict(stage1_mode="shadow_voi", post_mode="student_t", use_persistent_belief=True, ecdf_mode="multi_h_pooled", w_debt_pr=0.05, w_debt_pay=1.0)),
        ("w/o Shadow-Price VoI (Prior-VoU)", dict(stage1_mode="prior", post_mode="student_t", use_persistent_belief=True, ecdf_mode="multi_h_pooled", w_debt_pr=0.05, w_debt_pay=1.0)),
        ("w/o Student-t (Gaussian Kalman)", dict(stage1_mode="shadow_voi", post_mode="kalman", use_persistent_belief=True, ecdf_mode="multi_h_pooled", w_debt_pr=0.05, w_debt_pay=1.0)),
        ("w/o Persistent Belief (h=4)", dict(stage1_mode="shadow_voi", post_mode="student_t", use_persistent_belief=False, ecdf_mode="multi_h_pooled", w_debt_pr=0.05, w_debt_pay=1.0)),
        ("1-Step Pooled ECDF", dict(stage1_mode="shadow_voi", post_mode="student_t", use_persistent_belief=True, ecdf_mode="step1_pernode", w_debt_pr=0.05, w_debt_pay=1.0)),
        ("Per-Node Unpooled ECDF", dict(stage1_mode="shadow_voi", post_mode="student_t", use_persistent_belief=True, ecdf_mode="pernode_unpooled", w_debt_pr=0.05, w_debt_pay=1.0)),
        ("Gaussian Phi Surrogate", dict(stage1_mode="shadow_voi", post_mode="student_t", use_persistent_belief=True, ecdf_mode="gaussian", w_debt_pr=0.05, w_debt_pay=1.0)),
        ("No Grace Debt (w_debt=0)", dict(stage1_mode="shadow_voi", post_mode="student_t", use_persistent_belief=True, ecdf_mode="multi_h_pooled", w_debt_pr=0.0, w_debt_pay=0.0)),
    ]
    rows = []
    for dname, data, smin, smax in [
        ("Intel", intel, 18.0, 32.0),
        ("Beijing", beijing, None, None),
    ]:
        train = data[:2000]
        if smin is None:
            smin, smax = float(np.percentile(train, 2.5)), float(np.percentile(train, 97.5))
        safety.SAFE_MIN, safety.SAFE_MAX, safety.RANGE = smin, smax, smax - smin
        ar = AR1Model.fit(train)
        ar.fit_empirical_residuals(train, h_max=4)
        starts = select_nonoverlapping_heldout_starts(len(data), 6000, HORIZON, 50)
        ch = CHANNELS["severe_burst"]
        d_raw = {}
        for lab, kw in specs:
            ls, mvs, ages = [], [], []
            for wi, st in enumerate(starts):
                m = run_window(
                    data=data, ar=ar, channel=ch, policy=make_caw_vou_policy(lab, **kw),
                    start=int(st), horizon=HORIZON, seed=SEED_BASE + wi * SEED_STEP,
                    b_probe=4, b_payload=4, metadata_noise=MNOISE,
                    debt_mode="accumulating", grace_mult=GRACE_C,
                )
                ls.append(m["loss_mean"]); mvs.append(m["missed_violation_pct"]); ages.append(m["max_age"])
            d_raw[lab] = (np.array(ls), np.array(mvs), np.array(ages))
        ref_l = d_raw["Full CAW-VoU (unified)"][0]
        ps = []
        recs = []
        for lab, _ in specs:
            ls, mvs, ages = d_raw[lab]
            p, w, lc, _ = _paired_wilcoxon(ref_l, ls) if lab != "Full CAW-VoU (unified)" else (np.nan, 0, 0, 0)
            ps.append(p)
            recs.append({
                "dataset": dname, "variant": lab,
                "loss_mean": float(ls.mean()), "loss_std": float(ls.std(ddof=1)), "loss_ci95": _ci95(ls),
                "missed_vio_mean": float(mvs.mean()), "max_age_mean": float(ages.mean()),
                "p_vs_full": p, "win": w, "loss_cnt": lc,
            })
        for r, ph in zip(recs, _holm_bonferroni(ps)):
            r["p_holm"] = ph
        rows.extend(recs)
    return pd.DataFrame(rows)


def run_val_tuned_baselines():
    """Tune representative external baselines on Intel Validation [2000,6000) and evaluate on Held-Out [6000:]."""
    from policies.sota_recent_baselines import RiskAwareAoIIPayload, RiskAwareAoIIProbe
    intel = np.load(ROOT / "data/raw/intel_berkeley/intel_panel_30motes.npy").astype(float)
    safety.SAFE_MIN, safety.SAFE_MAX, safety.RANGE = 18.0, 32.0, 14.0
    train = intel[:2000]
    ar = AR1Model.fit(train)
    ar.fit_empirical_residuals(train, h_max=4)
    val_starts = select_nonoverlapping_heldout_starts(6000, 2000, HORIZON, 16)
    test_starts = select_nonoverlapping_heldout_starts(len(intel), 6000, HORIZON, 50)
    ch = CHANNELS["severe_burst"]

    candidates = {
        "Online-Whittle (tuned)": [("g=0.5", lambda: make_sota_policy("online_whittle", gamma=0.5), "bounded", 0.0),
                                   ("g=1.0", lambda: make_sota_policy("online_whittle", gamma=1.0), "bounded", 0.0),
                                   ("g=2.0", lambda: make_sota_policy("online_whittle", gamma=2.0), "bounded", 0.0),
                                   ("g=4.0", lambda: make_sota_policy("online_whittle", gamma=4.0), "bounded", 0.0)],
        "Multi-Chan.-Whittle (tuned)": [("g=0.5", lambda: make_sota_policy("mc_whittle", gamma=0.5), "bounded", 0.0),
                                        ("g=1.0", lambda: make_sota_policy("mc_whittle", gamma=1.0), "bounded", 0.0),
                                        ("g=2.0", lambda: make_sota_policy("mc_whittle", gamma=2.0), "bounded", 0.0),
                                        ("g=4.0", lambda: make_sota_policy("mc_whittle", gamma=4.0), "bounded", 0.0)],
        "RiskAware-AoII (tuned)": [("wd=0.0,h=4", lambda: TwoStagePolicy("ra", RiskAwareAoIIProbe(w_debt=0.0, h=4), RiskAwareAoIIPayload(w_debt=0.0, h=4)), "bounded", 0.0),
                                   ("wd=0.05,h=4", lambda: TwoStagePolicy("ra", RiskAwareAoIIProbe(w_debt=0.05, h=4), RiskAwareAoIIPayload(w_debt=0.05, h=4)), "bounded", 0.0),
                                   ("wd=0.5,h=4", lambda: TwoStagePolicy("ra", RiskAwareAoIIProbe(w_debt=0.5, h=4), RiskAwareAoIIPayload(w_debt=0.5, h=4)), "bounded", 0.0),
                                   ("wd=0.05,h=0", lambda: TwoStagePolicy("ra", RiskAwareAoIIProbe(w_debt=0.05, h=0), RiskAwareAoIIPayload(w_debt=0.05, h=0)), "bounded", 0.0)],
        "MaxWeight-VoU (tuned)": [("bounded", lambda: make_maxweight_policy("vou"), "bounded", 0.0),
                                  ("accum_c=2", lambda: make_maxweight_policy("vou"), "accumulating", GRACE_C)],
    }

    # Evaluate CAW-VoU on test_starts once for reference
    ref_losses = np.array([
        run_window(data=intel, ar=ar, channel=ch, policy=make_caw_vou_policy("CAW-VoU"),
                   start=int(st), horizon=HORIZON, seed=SEED_BASE + wi * SEED_STEP,
                   b_probe=4, b_payload=4, metadata_noise=MNOISE, debt_mode="accumulating", grace_mult=GRACE_C)["loss_mean"]
        for wi, st in enumerate(test_starts)
    ])
    rows = [{
        "policy": "CAW-VoU", "tuned_cfg": "canonical (c=2,w=1)",
        "val_loss": np.nan, "test_loss_mean": float(ref_losses.mean()), "test_loss_ci95": _ci95(ref_losses),
        "p_vs_caw": np.nan, "win": 0, "loss_cnt": 0,
    }]
    ps = [np.nan]
    for bname, grid in candidates.items():
        best_cfg, best_val, best_spec = None, float("inf"), None
        for cfg_name, fac, dm, gm in grid:
            v_ls = [
                run_window(data=intel, ar=ar, channel=ch, policy=fac(),
                           start=int(st), horizon=HORIZON, seed=90000 + wi * SEED_STEP,
                           b_probe=4, b_payload=4, metadata_noise=MNOISE, debt_mode=dm, grace_mult=gm)["loss_mean"]
                for wi, st in enumerate(val_starts)
            ]
            mv = float(np.mean(v_ls))
            if mv < best_val:
                best_val, best_cfg, best_spec = mv, cfg_name, (fac, dm, gm)
        fac, dm, gm = best_spec
        t_res = [
            run_window(data=intel, ar=ar, channel=ch, policy=fac(),
                       start=int(st), horizon=HORIZON, seed=SEED_BASE + wi * SEED_STEP,
                       b_probe=4, b_payload=4, metadata_noise=MNOISE, debt_mode=dm, grace_mult=gm)
            for wi, st in enumerate(test_starts)
        ]
        t_ls = np.array([r["loss_mean"] for r in t_res])
        p, w, lc, _ = _paired_wilcoxon(ref_losses, t_ls)
        ps.append(p)
        rows.append({
            "policy": bname, "tuned_cfg": best_cfg,
            "val_loss": best_val, "test_loss_mean": float(t_ls.mean()), "test_loss_ci95": _ci95(t_ls),
            "test_missed_vio": float(np.mean([r["missed_violation_pct"] for r in t_res])),
            "p_vs_caw": p, "win": w, "loss_cnt": lc,
        })
    for r, ph in zip(rows, _holm_bonferroni(ps)):
        r["p_holm"] = ph
    return pd.DataFrame(rows)


def main():
    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)
    intel_path = ROOT / "data/raw/intel_berkeley/intel_panel_30motes.npy"
    intel = np.load(intel_path).astype(float)
    safety.SAFE_MIN, safety.SAFE_MAX, safety.RANGE = 18.0, 32.0, 14.0
    train = intel[:2000]
    ar = AR1Model.fit(train)
    ar.fit_empirical_residuals(train, h_max=4)
    R = fit_correlation(train, shrinkage=0.1)
    starts = select_nonoverlapping_heldout_starts(len(intel), 6000, HORIZON, 50)

    t0 = time.perf_counter()
    print(f"Running Exp1 Intel SOTA (50 non-overlapping windows [6000:], N=30, B=4/4, mnoise={MNOISE})...")
    workers = min(12, os.cpu_count() or 4)
    rows = []
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_worker,
        initargs=(str(intel_path), 18.0, 32.0, 2000),
    ) as ex:
        futs = [ex.submit(_run_intel_window, (wi, s)) for wi, s in enumerate(starts)]
        for fut in as_completed(futs):
            rows.extend(fut.result())
    df_raw = pd.DataFrame(rows).sort_values(["window_id", "policy"]).reset_index(drop=True)
    print(f"  Intel 50-window panel done in {time.perf_counter()-t0:.1f}s")

    print("Measuring clean single-threaded runtimes...")
    rt_map = measure_singlethread_runtimes(intel, ar, R, starts)
    pd.DataFrame([{"policy": k, "runtime_ms_per_step": v} for k, v in rt_map.items()]).to_csv(
        docs / "exp1_singlethread_runtime.csv", index=False
    )

    ref = df_raw[df_raw.policy == "CAW-VoU"].sort_values("window_id")["loss_mean"].to_numpy()
    order = [x[0] for x in _build_intel_policies(R)]
    fam_map = {x[0]: x[4] for x in _build_intel_policies(R)}
    summ = []
    for pname in order:
        sub = df_raw[df_raw.policy == pname].sort_values("window_id")
        l = sub["loss_mean"].to_numpy()
        mv = sub["missed_violation_pct"].to_numpy()
        rm = sub["rmse_mean"].to_numpy()
        p, w, lo_c, ti = _paired_wilcoxon(ref, l) if pname != "CAW-VoU" else (np.nan, 0, 0, 0)
        summ.append({
            "family": fam_map[pname],
            "policy": pname,
            "n_windows": len(sub),
            "loss_mean": l.mean(), "loss_ci95": _ci95(l),
            "rmse_mean": rm.mean(), "rmse_ci95": _ci95(rm),
            "missed_vio_mean": mv.mean(), "missed_vio_ci95": _ci95(mv),
            "overshoot_p99": sub["overshoot_p99"].mean(),
            "overshoot_max": sub["overshoot_max"].mean(),
            "overshoot_cond_mean": sub["overshoot_cond_mean"].mean(),
            "probe_jain": sub["probe_fairness_jain"].mean(), "probe_jain_ci95": _ci95(sub["probe_fairness_jain"].to_numpy()),
            "payload_jain": sub["payload_fairness_jain"].mean(), "payload_jain_ci95": _ci95(sub["payload_fairness_jain"].to_numpy()),
            "avg_age": sub["avg_age"].mean(),
            "max_age": sub["max_age"].mean(),
            "runtime_ms": rt_map[pname],
            "p_vs_caw": p, "win": w, "loss_cnt": lo_c, "tie": ti,
        })
    df_summ = pd.DataFrame(summ)
    df_summ["p_holm"] = _holm_bonferroni(df_summ["p_vs_caw"].tolist())
    df_raw.to_csv(docs / "exp1_intel_sota_raw.csv", index=False)
    df_summ.to_csv(docs / "exp1_intel_sota_summary.csv", index=False)
    print("\n=== EXP1 INTEL SUMMARY ===")
    print(df_summ[["policy", "loss_mean", "loss_ci95", "rmse_mean", "missed_vio_mean", "overshoot_max", "max_age", "payload_jain", "runtime_ms", "p_vs_caw", "p_holm", "win", "loss_cnt"]].to_string(index=False))

    # Exogenous ground-truth excursion-window vs quiescent-window decomposition (no outcome conditioning)
    excursion_wids = [
        wi for wi, s in enumerate(starts)
        if np.any((intel[s + 1:s + HORIZON] < 18.0) | (intel[s + 1:s + HORIZON] > 32.0))
    ]
    quiescent_wids = [wi for wi in range(len(starts)) if wi not in excursion_wids]
    ref_ex = df_raw[(df_raw.policy == "CAW-VoU") & (df_raw.window_id.isin(excursion_wids))].sort_values("window_id")["loss_mean"].to_numpy()
    ex_rows = []
    for pname in order:
        sub_ex = df_raw[(df_raw.policy == pname) & (df_raw.window_id.isin(excursion_wids))].sort_values("window_id")
        sub_q = df_raw[(df_raw.policy == pname) & (df_raw.window_id.isin(quiescent_wids))].sort_values("window_id")
        lex = sub_ex["loss_mean"].to_numpy()
        p_ex, w_ex, l_ex, _ = _paired_wilcoxon(ref_ex, lex) if pname != "CAW-VoU" else (np.nan, 0, 0, 0)
        ex_rows.append({
            "policy": pname,
            "n_excursion": len(excursion_wids),
            "excursion_loss_mean": float(lex.mean()),
            "excursion_missed_vio": float(sub_ex["missed_violation_pct"].mean()),
            "excursion_p_vs_caw": p_ex,
            "excursion_win": w_ex,
            "excursion_loss_cnt": l_ex,
            "n_quiescent": len(quiescent_wids),
            "quiescent_rmse_mean": float(sub_q["rmse_mean"].mean()),
        })
    df_ex = pd.DataFrame(ex_rows)
    df_ex.to_csv(docs / "exp1_intel_exogenous_excursion_summary.csv", index=False)
    print(f"\n=== EXP1 EXOGENOUS DECOMPOSITION ({len(excursion_wids)} excursion vs {len(quiescent_wids)} quiescent windows) ===")
    print(df_ex[df_ex.policy.isin(["CAW-VoU", "MaxAoI", "MaxWeight-AoI", "DT+AoI", "DT+AoI+debt", "RiskAware-AoII", "QAoI-Whittle", "Whittle-exact", "AoII-oracle", "AoII-oracle+debt", "AoII-oracle+debt+thr"])].to_string(index=False))

    print("\nRunning Exp1 Danger-Term Ablation (50 windows)...")
    df_dang = run_danger_ablation(intel, ar, starts)
    df_dang.to_csv(docs / "exp1_intel_danger_ablation.csv", index=False)
    print(df_dang.to_string(index=False))

    print("\nRunning Exp1 Cross-Dataset Robustness (Beijing 50w, KETI 6w)...")
    df_cd_raw, df_cd_summ = run_cross_dataset()
    df_cd_raw.to_csv(docs / "exp1_cross_dataset_raw.csv", index=False)
    df_cd_summ.to_csv(docs / "exp1_cross_dataset_summary.csv", index=False)
    print("\n=== EXP1 CROSS-DATASET SUMMARY ===")
    print(df_cd_summ[["dataset", "policy", "loss_mean", "loss_ci95", "missed_vio_mean", "rmse_mean", "p_vs_caw", "p_holm", "win", "loss_cnt"]].to_string(index=False))

    print("\nRunning Safe-Harbor & Component Ablation (Intel 50w + Beijing 50w)...")
    df_sh = run_safeharbor_and_component_ablation()
    df_sh.to_csv(docs / "exp1_intel_ablation_safeharbor.csv", index=False)
    print(df_sh[["dataset", "variant", "loss_mean", "loss_ci95", "missed_vio_mean", "max_age_mean", "p_vs_full", "p_holm", "win", "loss_cnt"]].to_string(index=False))

    print("\nRunning Fair Validation-Split Baseline Tuning (Intel [2000,6000) -> [6000:])...")
    df_vt = run_val_tuned_baselines()
    df_vt.to_csv(docs / "exp1_val_tuned_baselines.csv", index=False)
    print(df_vt.to_string(index=False))


if __name__ == "__main__":
    main()
