"""
Run all Revise-2 controlled experiments deterministically and export results
to revision2_suites/results/ (JSON, CSV, and SHA256SUMS.txt).

Experiments:
  Suite A: Non-ideal & mismatched-model stress tests (50 paired adjacent windows)
      + circular moving-block bootstrap sensitivity (blocks 2, 5, 10; 4000 resamples)
      A1: Nonlinear threshold-coupled dynamics (tanh/runaway drift + Student-t3)
      A2: Nonstationary post-training regime drift (+3.0 C mean shift, 2x var)
      A3: Deliberate AR(1) parameter mismatch (alpha - 0.15, sigma_w x 0.5 / 1.8)
      A4: Physical-state-dependent channel failures (-0.40 p_ok during excursions)
  Suite B: Physical-episode detection sweep on 50 independent matched burst
      replicates + exact adversarial selection-gap verification for Theorem 1
  Suite C: Hardware/software profiling, per-component latency breakdown,
      p95/p99 latency, raw timed slots, tracemalloc peak memory, scalability
      N in [30..1000] (matched train/test sensor parameters), and CC2420 WuR
      radio-energy parameter sensitivity
  Suite D: Matched component controls across 4 regimes (Gaussian, Heavy tail,
      Bursts, Noisy metadata) on 50 independent physical replicates per regime
      with pointwise paired-mean bootstrap CIs (4000 resamples, seed 9000) and
      4-contrast Holm-adjusted two-sided Wilcoxon rank tests
  Suite E: Burst-budget exploration across (0,4), (2,4), (4,4), (0,8) on the
      exact same 50 independent burst replicates as Suite B / Suite D Bursts.
"""

from __future__ import annotations
import csv
from fractions import Fraction
import gc
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import tracemalloc
from typing import Dict, List, Optional, Tuple
import numpy as np

from caw_vou_sim import (
    FittedModel,
    SimConfig,
    bootstrap_ci_95,
    circular_moving_block_bootstrap_ci_95,
    fit_ar1_and_ecdf,
    holm_adjust,
    simulate_window,
    t_ci_95,
    top_b_with_age_tiebreak,
    wilcoxon_signed_rank,
)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Trace generators (all deterministic, matched train/test parameters)
# ---------------------------------------------------------------------------

def sample_ar1_params(
    N: int,
    rng: np.random.Generator,
    alpha_range: Tuple[float, float] = (0.94, 0.985),
    base_mean_range: Tuple[float, float] = (21.0, 29.5),
    sigma_w_range: Tuple[float, float] = (0.22, 0.45),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample per-sensor stationary AR(1) parameters (alpha, beta, sigma_w, mu_eq)."""
    alpha = rng.uniform(alpha_range[0], alpha_range[1], size=N)
    mu_eq = rng.uniform(base_mean_range[0], base_mean_range[1], size=N)
    beta = (1.0 - alpha) * mu_eq
    sigma_w = rng.uniform(sigma_w_range[0], sigma_w_range[1], size=N)
    return alpha, beta, sigma_w, mu_eq


def gen_ar1_with_params(
    T: int,
    alpha: np.ndarray,
    beta: np.ndarray,
    sigma_w: np.ndarray,
    rng: np.random.Generator,
    df: Optional[float] = 3.0,
    x0: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Generate (T, N) AR(1) trace with exact per-sensor (alpha, beta, sigma_w).
    Uses unit-variance Student-t_df if df is not None, else standard Gaussian.
    """
    N = len(alpha)
    mu_eq = beta / np.maximum(1.0 - alpha, 1e-6)
    X = np.empty((T, N), dtype=np.float64)
    if x0 is not None:
        X[0] = x0
    else:
        stat_sd = sigma_w / np.sqrt(np.maximum(1.0 - alpha ** 2, 1e-6))
        X[0] = mu_eq + rng.normal(0.0, np.minimum(stat_sd, 1.0), size=N)
    scale_t = math.sqrt((df - 2.0) / df) if df is not None else 1.0
    for t in range(1, T):
        if df is not None:
            eps = rng.standard_t(df, size=N) * scale_t * sigma_w
        else:
            eps = rng.normal(0.0, sigma_w, size=N)
        X[t] = alpha * X[t - 1] + beta + eps
    return X


def gen_base_ar1_t3(
    T: int,
    N: int,
    rng: np.random.Generator,
    alpha_range: Tuple[float, float] = (0.94, 0.985),
    base_mean_range: Tuple[float, float] = (21.0, 29.5),
    sigma_w_range: Tuple[float, float] = (0.22, 0.45),
    df: Optional[float] = 3.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample AR(1) parameters and generate a (T, N) trace."""
    alpha, beta, sigma_w, _ = sample_ar1_params(N, rng, alpha_range, base_mean_range, sigma_w_range)
    X = gen_ar1_with_params(T, alpha, beta, sigma_w, rng, df=df)
    return X, alpha, beta, sigma_w


def gen_nonlinear_trace(T: int, N: int, rng: np.random.Generator) -> np.ndarray:
    """
    A1: Nonlinear thermal dynamics with sinusoidal diurnal forcing and
    positive-feedback thermal runaway near S_max=32 C, saturated via tanh.
    """
    alpha = rng.uniform(0.93, 0.98, size=N)
    mu_eq = rng.uniform(21.5, 29.0, size=N)
    sigma_w = rng.uniform(0.25, 0.45, size=N)
    phase = rng.uniform(0.0, 2 * math.pi, size=N)
    amp = rng.uniform(0.6, 1.8, size=N)
    scale_t = math.sqrt(1.0 / 3.0)
    X = np.empty((T, N), dtype=np.float64)
    X[0] = mu_eq
    for t in range(1, T):
        diurnal = amp * np.sin(2.0 * math.pi * t / 180.0 + phase)
        target = mu_eq + diurnal
        runaway = 0.55 * np.maximum(0.0, np.tanh((X[t - 1] - 29.5) / 1.5))
        clamp_back = -0.35 * np.maximum(0.0, X[t - 1] - 35.5)
        eps = rng.standard_t(3.0, size=N) * scale_t * sigma_w
        X[t] = alpha * X[t - 1] + (1.0 - alpha) * target + runaway + clamp_back + eps
    return X


def gen_nonstationary_trace(
    T_train: int, T_test_total: int, rng: np.random.Generator, N: int = 30
) -> Tuple[np.ndarray, np.ndarray]:
    """
    A2: Stationary training slice, followed by post-training regime drift
    (+3.0 C upward shift and 2x innovation standard deviation in test).
    """
    X_tr, alpha, beta, sigma_w = gen_base_ar1_t3(T_train, N, rng)
    scale_t = math.sqrt(1.0 / 3.0)
    X_te = np.empty((T_test_total, N), dtype=np.float64)
    X_te[0] = X_tr[-1]
    for t in range(1, T_test_total):
        drift_frac = min(1.0, t / 400.0)
        mu_shift = 3.0 * drift_frac
        sig_mult = 1.0 + 1.0 * drift_frac
        eps = rng.standard_t(3.0, size=N) * scale_t * (sigma_w * sig_mult)
        X_te[t] = alpha * X_te[t - 1] + beta + (1.0 - alpha) * mu_shift + eps
    return X_tr, X_te


def sample_burst_regime_params(
    N: int, rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Fixed sensor population for the multi-excursion burst regime (Suite B,
    Suite D Bursts, Suite E Budget Exploration): 10 boundary-prone sensors and
    N - 10 quiet mid-band sensors, sharing identical baseline parameters
    between training and test replicates.
    """
    n_bnd = min(10, N)
    mu_eq = np.empty(N, dtype=np.float64)
    mu_eq[:n_bnd] = rng.uniform(28.5, 30.2, size=n_bnd)
    mu_eq[n_bnd:] = rng.uniform(22.5, 25.5, size=N - n_bnd)
    alpha = np.full(N, 0.94, dtype=np.float64)
    beta = (1.0 - alpha) * mu_eq
    sigma_w = np.full(N, 0.25, dtype=np.float64)
    return alpha, beta, sigma_w, mu_eq


def gen_multi_excursion_trace(
    T_eval: int,
    alpha: np.ndarray,
    beta: np.ndarray,
    sigma_w: np.ndarray,
    rng: np.random.Generator,
    burst_size: int = 5,
    burst_slots: Tuple[int, ...] = (55, 105, 155, 205),
) -> np.ndarray:
    """
    Generate a (T_eval + 1, N) trace (index 0 = X(0), slots 1..T_eval) using
    the exact baseline sensor parameters (alpha, beta, sigma_w), injecting
    simultaneous `burst_size`-sensor excursions at `burst_slots`.
    """
    N = len(alpha)
    n_bnd = min(10, N)
    mu_eq = beta / np.maximum(1.0 - alpha, 1e-6)
    X = np.empty((T_eval + 1, N), dtype=np.float64)
    X[0] = mu_eq
    for t in range(1, T_eval + 1):
        eps = rng.normal(0.0, sigma_w, size=N)
        X[t] = alpha * X[t - 1] + beta + eps
        if t in burst_slots:
            chosen = rng.choice(n_bnd, size=min(burst_size, n_bnd), replace=False)
            X[t, chosen] = rng.uniform(32.8, 35.0, size=len(chosen))
    return X


# ---------------------------------------------------------------------------
# Suite A: Model-Mismatch & Non-Ideal Stress Tests
# ---------------------------------------------------------------------------

def run_suite_a() -> Dict:
    print("=== Running Suite A: Model-Mismatch & Non-Ideal Stress Tests ===")
    cfg = SimConfig(N=30, B_pr=4, B_pay=4, T=240)
    policies = ["CAW-VoU", "CAW-VoU-nodebt", "MaxWeight-VoU", "MaxAoI", "AoII-belief"]
    n_win = 50
    seeds = list(range(1000, 1000 + n_win))
    test_len = n_win * cfg.T + 1  # +1 for initialization X(0) of first window

    scenarios = {}

    # A1: Nonlinear dynamics
    rng_a1 = np.random.default_rng(202601)
    X_a1_all = gen_nonlinear_trace(2000 + test_len, cfg.N, rng_a1)
    model_a1 = fit_ar1_and_ecdf(X_a1_all[:2000], cfg)
    scenarios["A1_Nonlinear"] = (X_a1_all[2000:], model_a1, 0.0)

    # A2: Nonstationary drift (+3 C mean shift, 2x volatility)
    rng_a2 = np.random.default_rng(202602)
    X_a2_tr, X_a2_te = gen_nonstationary_trace(2000, test_len, rng_a2, cfg.N)
    model_a2 = fit_ar1_and_ecdf(X_a2_tr, cfg)
    scenarios["A2_Nonstationary"] = (X_a2_te, model_a2, 0.0)

    # A3: Deliberate parameter mismatch (corrupt fitted alpha by -0.15, sigma_w by 0.5x / 1.8x)
    rng_a3 = np.random.default_rng(202603)
    X_a3_all, _, _, _ = gen_base_ar1_t3(2000 + test_len, cfg.N, rng_a3)
    model_a3_true = fit_ar1_and_ecdf(X_a3_all[:2000], cfg)
    rng_m3 = np.random.default_rng(202633)
    alpha_mis = np.clip(model_a3_true.alpha - 0.15, 0.50, 0.995)
    beta_mis = model_a3_true.beta * (1.0 - alpha_mis) / np.maximum(1.0 - model_a3_true.alpha, 1e-4)
    sigma_mis = model_a3_true.sigma_w * rng_m3.choice([0.5, 1.8], size=cfg.N)
    model_a3 = FittedModel(
        alpha=alpha_mis,
        beta=beta_mis,
        sigma_w=sigma_mis,
        ecdfs=model_a3_true.ecdfs,
        quad_z=model_a3_true.quad_z,
    )
    scenarios["A3_ParamMismatch"] = (X_a3_all[2000:], model_a3, 0.0)

    # A4: State-dependent channel failures (-0.40 p_ok during excursions)
    rng_a4 = np.random.default_rng(202604)
    X_a4_all, _, _, _ = gen_base_ar1_t3(2000 + test_len, cfg.N, rng_a4)
    model_a4 = fit_ar1_and_ecdf(X_a4_all[:2000], cfg)
    scenarios["A4_StateDepChannel"] = (X_a4_all[2000:], model_a4, 0.40)

    suite_a_out = {"seeds": seeds, "N": cfg.N, "B_pr": cfg.B_pr, "B_pay": cfg.B_pay, "T": cfg.T, "scenarios": {}}

    csv_rows = []
    block_boot_rows = []
    for sc_name, (X_te, model, sd_drop) in scenarios.items():
        per_pol_losses: Dict[str, np.ndarray] = {}
        sc_res = {}
        for pol in policies:
            losses, misses, ages = [], [], []
            for w_idx, sd in enumerate(seeds):
                # Slice length T + 1: index 0 is X(0), indices 1..T are the 240 active slots
                Xw = X_te[w_idx * cfg.T : (w_idx + 1) * cfg.T + 1]
                m = simulate_window(Xw, model, cfg, policy=pol, seed=sd, state_dep_drop=sd_drop)
                losses.append(m.mean_loss)
                misses.append(m.missed_vio_pct)
                ages.append(m.max_phys_age)
                csv_rows.append({
                    "scenario": sc_name,
                    "policy": pol,
                    "window": w_idx,
                    "seed": sd,
                    "loss": m.mean_loss,
                    "missed_pct": m.missed_vio_pct,
                    "rmse": m.rmse,
                    "max_phys_age": m.max_phys_age,
                    "max_sel_gap_pay": m.max_sel_gap_pay,
                })
            arr_l = np.asarray(losses)
            per_pol_losses[pol] = arr_l
            l_mean, l_ci = t_ci_95(arr_l)
            _, b_lo, b_hi = bootstrap_ci_95(arr_l, seed=42)
            m_mean, m_ci = t_ci_95(np.asarray(misses))
            sc_res[pol] = {
                "loss_mean": l_mean,
                "loss_t_ci95": l_ci,
                "loss_boot_ci95": [b_lo, b_hi],
                "missed_pct_mean": m_mean,
                "missed_pct_ci95": m_ci,
                "max_age_mean": float(np.mean(ages)),
            }

        comp_pols = [p for p in policies if p != "CAW-VoU"]
        raw_ps, wls = [], []
        for pol in comp_pols:
            p_val, w, l = wilcoxon_signed_rank(per_pol_losses["CAW-VoU"], per_pol_losses[pol])
            raw_ps.append(p_val)
            wls.append((w, l))
        holm_ps = holm_adjust(raw_ps)
        for pol, rp, hp, (w, l) in zip(comp_pols, raw_ps, holm_ps, wls):
            diff = per_pol_losses[pol] - per_pol_losses["CAW-VoU"]
            mb_ci = {}
            for bl in (2, 5, 10):
                _, lo, hi = circular_moving_block_bootstrap_ci_95(
                    diff, block_len=bl, n_boot=4000, seed=42
                )
                mb_ci[f"block_{bl}"] = [lo, hi]
            sc_res[pol]["p_wilcoxon"] = rp
            sc_res[pol]["p_holm"] = hp
            sc_res[pol]["wins_losses_caw"] = [w, l]
            sc_res[pol]["paired_diff_mean"] = float(np.mean(diff))
            sc_res[pol]["moving_block_ci95"] = mb_ci
            block_boot_rows.append({
                "scenario": sc_name,
                "control": pol,
                "delta_mean": float(np.mean(diff)),
                "block2_lo": mb_ci["block_2"][0],
                "block2_hi": mb_ci["block_2"][1],
                "block5_lo": mb_ci["block_5"][0],
                "block5_hi": mb_ci["block_5"][1],
                "block10_lo": mb_ci["block_10"][0],
                "block10_hi": mb_ci["block_10"][1],
            })

        suite_a_out["scenarios"][sc_name] = sc_res
        print(f"  {sc_name}:")
        for pol in policies:
            r = sc_res[pol]
            ph = f"p_Holm={r['p_holm']:.2e} ({r['wins_losses_caw'][0]}/{r['wins_losses_caw'][1]})" if pol != "CAW-VoU" else "---"
            print(f"    {pol:16s} Loss={r['loss_mean']:.5f} +/- {r['loss_t_ci95']:.5f} | Miss={r['missed_pct_mean']:.3f}% | Age={r['max_age_mean']:.1f} | {ph}")

    with open(os.path.join(RESULTS_DIR, "suite_a_raw.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)
    with open(os.path.join(RESULTS_DIR, "suite_a_block_bootstrap.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(block_boot_rows[0].keys()))
        writer.writeheader()
        writer.writerows(block_boot_rows)
    with open(os.path.join(RESULTS_DIR, "suite_a_summary.json"), "w") as f:
        json.dump(suite_a_out, f, indent=2)
    return suite_a_out


# ---------------------------------------------------------------------------
# Suite B: Matched Burst Physical-Episode Sweep & Theorem 1 Validation
# ---------------------------------------------------------------------------

def theorem1_bound(N: int, B: int, w_debt: float, c_grace: float, delta_V: float) -> int:
    """
    Exact Theorem 1 conservative selection-gap bound using rational arithmetic
    (immune to IEEE-754 floor truncation when delta_V / w_eff is an exact integer):
      tau0 = floor(c_grace * N / B),
      K    = floor(delta_V / (w_debt * B / N)) + 1,
      H    = tau0 + K + floor((N - 1) / B).
    """
    if not (1 <= B <= N):
        raise ValueError(f"Budget B={B} must satisfy 1 <= B <= N={N}")
    if w_debt <= 0.0:
        raise ValueError(f"w_debt={w_debt} must be strictly positive for Theorem 1")
    c_frac = Fraction(str(c_grace))
    w_frac = Fraction(str(w_debt))
    dv_frac = Fraction(str(delta_V))
    tau0 = int(c_frac * N // B)
    w_eff = w_frac * Fraction(B, N)
    K = int(dv_frac // w_eff) + 1
    return tau0 + K + (N - 1) // B


def run_adversarial_gap_check(
    N: int,
    B: int,
    w_debt: float,
    c_grace: float,
    delta_V: float,
    T_adv: int = 1200,
) -> Tuple[int, int]:
    """
    Fixed adversarial trajectory: worst-tie-break sensor (N - 1) has urgency 0,
    all other N - 1 sensors have urgency delta_V. Returns (observed_max_sel_gap, thm1_bound_H).
    """
    H = theorem1_bound(N, B, w_debt, c_grace, delta_V)
    tau0 = int(Fraction(str(c_grace)) * N // B)

    a_sel = np.zeros(N, dtype=np.int64)
    u = np.full(N, delta_V, dtype=np.float64)
    u[N - 1] = 0.0
    max_gap = 0
    for _ in range(T_adv):
        a_sel += 1
        max_gap = max(max_gap, int(np.max(a_sel)))
        D = np.maximum(a_sel - tau0, 0) * (B / N)
        scores = u + w_debt * D
        sel = top_b_with_age_tiebreak(scores, a_sel, B)
        a_sel[sel] = 0
    return max_gap, H


def build_matched_burst_benchmark(
    cfg: SimConfig, n_win: int = 50, train_seed: int = 202610, chan_seed_start: int = 2000, trace_offset: int = 500
) -> Tuple[FittedModel, List[np.ndarray], List[int]]:
    """
    Build the shared matched burst model and 50 independent physical burst
    replicates used identically by Suite B, Suite D (Bursts), and Suite E (Budget).
    """
    rng_tr = np.random.default_rng(train_seed)
    alpha_b, beta_b, sigma_w_b, _ = sample_burst_regime_params(cfg.N, rng_tr)
    X_tr = gen_ar1_with_params(2000, alpha_b, beta_b, sigma_w_b, rng_tr, df=None)
    model = fit_ar1_and_ecdf(X_tr, cfg)
    seeds = list(range(chan_seed_start, chan_seed_start + n_win))
    traces = [
        gen_multi_excursion_trace(
            cfg.T, alpha_b, beta_b, sigma_w_b, np.random.default_rng(sd + trace_offset), burst_size=5
        )
        for sd in seeds
    ]
    return model, traces, seeds


def run_suite_b() -> Dict:
    print("=== Running Suite B: Physical-Episode Detection Sweep & Theorem 1 Validation ===")
    base_cfg = SimConfig(N=30, B_pr=4, B_pay=4, T=240)
    model, traces, seeds = build_matched_burst_benchmark(base_cfg)

    sweep_configs = [
        ("w=0.0 (no debt)", 0.0, 2.0),
        ("w=0.25, c=2", 0.25, 2.0),
        ("w=0.50, c=2", 0.50, 2.0),
        ("w=1.00, c=2 (default)", 1.00, 2.0),
        ("w=2.00, c=2", 2.00, 2.0),
        ("w=1.00, c=0 (no grace)", 1.00, 0.0),
    ]

    delay_results = []
    event_rows = []
    for label, w_pay, c_gr in sweep_configs:
        cfg = SimConfig(N=30, B_pr=4, B_pay=4, T=240, w_debt_pay=w_pay, c_grace=c_gr)
        losses, misses, sel_gaps, phys_ages = [], [], [], []
        cfg_events: List[Dict[str, object]] = []
        for w_idx, (Xw, sd) in enumerate(zip(traces, seeds)):
            m = simulate_window(Xw, model, cfg, policy="CAW-VoU", seed=sd, record_episodes=True)
            losses.append(m.mean_loss)
            misses.append(m.missed_vio_pct)
            sel_gaps.append(m.max_sel_gap_pay)
            phys_ages.append(m.max_phys_age)
            for ev in (m.physical_episodes or []):
                cfg_events.append(ev)
                event_rows.append({
                    "config": label,
                    "w_debt_pay": w_pay,
                    "c_grace": c_gr,
                    "window": w_idx,
                    "seed": sd,
                    "trace_seed": sd + 500,
                    "sensor": ev["sensor"],
                    "onset_slot": ev["onset_slot"],
                    "end_slot": ev["end_slot"],
                    "outcome": ev["outcome"],
                    "delay": "" if ev["delay"] is None else ev["delay"],
                    "held_unsafe_at_onset": int(bool(ev["held_unsafe_at_onset"])),
                })

        det_delays = np.asarray([int(ev["delay"]) for ev in cfg_events if ev["outcome"] == "detected"], dtype=np.float64)
        n_total = len(cfg_events)
        n_det = int(len(det_delays))
        n_ret = sum(1 for ev in cfg_events if ev["outcome"] == "undetected_return")
        n_cens = sum(1 for ev in cfg_events if ev["outcome"] == "censored")
        n_held_unsafe = sum(1 for ev in cfg_events if ev["held_unsafe_at_onset"])
        cond_mean = float(np.mean(det_delays)) if n_det > 0 else 0.0
        cond_p95 = float(np.percentile(det_delays, 95)) if n_det > 0 else 0.0
        cond_max = int(np.max(det_delays)) if n_det > 0 else 0

        l_m, l_ci = t_ci_95(np.asarray(losses))
        H_bound = theorem1_bound(cfg.N, cfg.B_pay, w_pay, c_gr, cfg.delta_V) if w_pay > 0 else None
        row = {
            "label": label,
            "w_debt_pay": w_pay,
            "c_grace": c_gr,
            "loss_mean": l_m,
            "loss_ci95": l_ci,
            "missed_pct_mean": float(np.mean(misses)),
            "n_episodes": n_total,
            "n_detected": n_det,
            "n_undetected_return": n_ret,
            "n_censored": n_cens,
            "detected_pct": 100.0 * n_det / max(n_total, 1),
            "held_unsafe_at_onset_count": n_held_unsafe,
            "cond_delay_mean": cond_mean,
            "cond_delay_p95": cond_p95,
            "cond_delay_max": cond_max,
            "max_sel_gap_overall": int(np.max(sel_gaps)),
            "max_phys_age_mean": float(np.mean(phys_ages)),
            "thm1_bound_H": H_bound,
        }
        delay_results.append(row)
        print(
            f"  {label:24s} Loss={l_m:.5f} | Ep={n_total} (Det={n_det}, Ret={n_ret}, Cens={n_cens}) "
            f"| CondDelay={cond_mean:.2f} (p95={cond_p95:.2f}) | SelGap={row['max_sel_gap_overall']} <= {H_bound} | Age={row['max_phys_age_mean']:.1f}"
        )

    delta_v_base = base_cfg.delta_V
    adv_w = []
    for w in [0.25, 0.5, 1.0, 2.0]:
        obs_c0, h_c0 = run_adversarial_gap_check(base_cfg.N, base_cfg.B_pay, w, 0.0, delta_V=delta_v_base)
        obs_c2, h_c2 = run_adversarial_gap_check(base_cfg.N, base_cfg.B_pay, w, 2.0, delta_V=delta_v_base)
        adv_w.append({"w_debt": w, "obs_c0": obs_c0, "H_c0": h_c0, "obs_c2": obs_c2, "H_c2": h_c2})
        print(f"  Adv w={w:4.2f}: c=0 obs={obs_c0}<=H={h_c0}, c=2 obs={obs_c2}<=H={h_c2}")

    adv_nb = []
    for N_v, B_v in [(10, 2), (20, 4), (30, 4), (50, 4), (100, 13)]:
        obs_c0, h_c0 = run_adversarial_gap_check(N_v, B_v, 1.0, 0.0, delta_V=delta_v_base)
        obs_c2, h_c2 = run_adversarial_gap_check(N_v, B_v, 1.0, 2.0, delta_V=delta_v_base)
        adv_nb.append({"N": N_v, "B": B_v, "obs_c0": obs_c0, "H_c0": h_c0, "obs_c2": obs_c2, "H_c2": h_c2})
        print(f"  Adv (N,B)=({N_v},{B_v}): c=0 obs={obs_c0}<=H={h_c0}, c=2 obs={obs_c2}<=H={h_c2}")

    out_b = {
        "seeds": seeds,
        "trace_seed_offset": 500,
        "training_seed": 202610,
        "multi_excursion_delay": delay_results,
        "adversarial_vs_w": adv_w,
        "adversarial_vs_nb": adv_nb,
    }
    with open(os.path.join(RESULTS_DIR, "suite_b_events.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(event_rows[0].keys()))
        writer.writeheader()
        writer.writerows(event_rows)
    with open(os.path.join(RESULTS_DIR, "suite_b_summary.json"), "w") as f:
        json.dump(out_b, f, indent=2)
    return out_b


# ---------------------------------------------------------------------------
# Suite C: Profiling, Memory, Matched Scalability (N<=1000) & Energy Model
# ---------------------------------------------------------------------------

def radio_energy_model(
    N: int,
    B_pr: int,
    B_pay: int,
    P_wur_uW: float = 2.0,
    t_wu_ms: float = 2.0,
    false_wake_prob: float = 0.0,
    L_pay: int = 75,
    L_meta: int = 19,
    L_req: int = 15,
    L_grant: int = 15,
    L_ack: int = 11,
    R_bit: float = 250e3,
    delta_t: float = 30.0,
    P_sleep_uW: float = 3.0,
    P_rx_mW: float = 56.4,
    P_tx_mW: float = 52.2,
) -> Tuple[float, float]:
    """
    Returns (E_slot_polling_mJ, E_slot_allpush_mJ) per sensor per slot.
    Includes optional false-wake penalty: false_wake_prob * P_rx * t_wu.
    """
    t_wu = t_wu_ms * 1e-3
    P_sleep = P_sleep_uW * 1e-3
    P_wur = P_wur_uW * 1e-3

    E_pr = (
        P_rx_mW * t_wu
        + P_rx_mW * (8.0 * (L_req + L_ack) / R_bit)
        + P_tx_mW * (8.0 * L_meta / R_bit)
    )
    E_pay = (
        P_rx_mW * t_wu
        + P_rx_mW * (8.0 * (L_grant + L_ack) / R_bit)
        + P_tx_mW * (8.0 * L_pay / R_bit)
    )
    E_fw = false_wake_prob * P_rx_mW * t_wu
    E_slot = (P_sleep + P_wur) * delta_t + (B_pr / N) * E_pr + (B_pay / N) * E_pay + E_fw
    E_push = (
        P_sleep * delta_t
        + P_rx_mW * t_wu
        + P_tx_mW * (8.0 * L_pay / R_bit)
        + P_rx_mW * (8.0 * L_ack / R_bit)
    )
    return E_slot, E_push


def run_suite_c() -> Dict:
    print("=== Running Suite C: Profiling, Memory, Matched Scalability (N<=1000) & Energy ===")
    try:
        cpu_name = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except Exception:
        cpu_name = platform.processor() or platform.machine()

    env_info = {
        "cpu": cpu_name,
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "single_threaded": True,
    }

    # 1. Detailed component & latency profiling at N=30 (200 warm-up + 2000 timed slots, matched params)
    cfg30 = SimConfig(N=30, B_pr=4, B_pay=4, T=2200)
    rng_p = np.random.default_rng(202620)
    X_tr30, a30, b30, sw30 = gen_base_ar1_t3(2000, 30, rng_p)
    X_te30 = gen_ar1_with_params(2201, a30, b30, sw30, rng_p, df=3.0)
    model30 = fit_ar1_and_ecdf(X_tr30, cfg30)

    gc.collect()
    m_prof = simulate_window(
        X_te30, model30, cfg30, policy="CAW-VoU", seed=3000,
        profile_components=True, warmup_slots=200
    )
    st = m_prof.slot_times_ms
    timed_slot_rows = [
        {"benchmark": "profile_N30", "N": 30, "B": 4, "slot_idx": int(idx), "slot_ms": float(val)}
        for idx, val in enumerate(st)
    ]
    prof_summary = {
        "N": 30,
        "B_pr": 4,
        "B_pay": 4,
        "warmup_slots": 200,
        "timed_slots": len(st),
        "mean_ms": float(np.mean(st)),
        "median_ms": float(np.median(st)),
        "p95_ms": float(np.percentile(st, 95)),
        "p99_ms": float(np.percentile(st, 99)),
        "components_ms": m_prof.component_times_ms,
    }
    print(f"  N=30 Profile: mean={prof_summary['mean_ms']:.3f} ms, p50={prof_summary['median_ms']:.3f}, p95={prof_summary['p95_ms']:.3f}, p99={prof_summary['p99_ms']:.3f}")
    for ck, cv in m_prof.component_times_ms.items():
        print(f"    {ck:18s}: {cv:.4f} ms")

    # 2. Scalability & peak memory from N=30 up to N=1000 (matched per-sensor params)
    scale_Ns = [30, 50, 100, 200, 500, 1000]
    scale_results = []
    for N_val in scale_Ns:
        B_val = max(1, int(round(4.0 * N_val / 30.0)))
        cfg_s = SimConfig(N=N_val, B_pr=B_val, B_pay=B_val, T=340)
        rng_s = np.random.default_rng(202630 + N_val)
        T_tr_fit = max(250, min(2000, int(60000 // N_val)))
        X_tr_s, a_s, b_s, sw_s = gen_base_ar1_t3(T_tr_fit, N_val, rng_s)
        model_s = fit_ar1_and_ecdf(X_tr_s, cfg_s)
        X_te_s = gen_ar1_with_params(341, a_s, b_s, sw_s, rng_s, df=3.0)

        gc.collect()
        m_s = simulate_window(
            X_te_s, model_s, cfg_s, policy="CAW-VoU", seed=4000 + N_val,
            profile_components=True, warmup_slots=100
        )
        st_s = m_s.slot_times_ms
        for idx, val in enumerate(st_s):
            timed_slot_rows.append({
                "benchmark": f"scale_N{N_val}",
                "N": N_val,
                "B": B_val,
                "slot_idx": int(idx),
                "slot_ms": float(val),
            })

        tracemalloc.start()
        _ = simulate_window(
            X_te_s[:61], model_s, SimConfig(N=N_val, B_pr=B_val, B_pay=B_val, T=60),
            policy="CAW-VoU", seed=4000 + N_val, profile_components=False, warmup_slots=0
        )
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        ecdf_bytes = sum(arr.nbytes for arr in model_s.ecdfs)
        n_rep = 10 if N_val <= 200 else 5
        caw_l, maxaoi_l = [], []
        for r_i in range(n_rep):
            X_rep_w = gen_ar1_with_params(
                241, a_s, b_s, sw_s, np.random.default_rng(5000 + N_val * 100 + r_i), df=3.0
            )
            cfg_eval = SimConfig(N=N_val, B_pr=B_val, B_pay=B_val, T=240)
            caw_l.append(simulate_window(X_rep_w, model_s, cfg_eval, policy="CAW-VoU", seed=6000 + r_i).mean_loss)
            maxaoi_l.append(simulate_window(X_rep_w, model_s, cfg_eval, policy="MaxAoI", seed=6000 + r_i).mean_loss)

        row_s = {
            "N": N_val,
            "B": B_val,
            "mean_ms": float(np.mean(st_s)),
            "p95_ms": float(np.percentile(st_s, 95)),
            "p99_ms": float(np.percentile(st_s, 99)),
            "peak_mem_MB": peak_bytes / (1024 * 1024),
            "ecdf_mem_MB": ecdf_bytes / (1024 * 1024),
            "caw_loss_mean": float(np.mean(caw_l)),
            "maxaoi_loss_mean": float(np.mean(maxaoi_l)),
            "loss_reduction_pct": 100.0 * (1.0 - float(np.mean(caw_l)) / max(float(np.mean(maxaoi_l)), 1e-12)),
            "n_eval_runs": n_rep,
        }
        scale_results.append(row_s)
        print(
            f"  Scale N={N_val:4d} (B={B_val:3d}): mean={row_s['mean_ms']:.3f} ms (p99={row_s['p99_ms']:.3f}), "
            f"peak_mem={row_s['peak_mem_MB']:.2f} MiB | CAW={row_s['caw_loss_mean']:.5f} vs MaxAoI={row_s['maxaoi_loss_mean']:.5f} ({row_s['loss_reduction_pct']:.1f}%)"
        )

    # 3. Radio energy parameter sensitivity (CC2420 model)
    energy_configs = [
        ("Nominal (WuR=2uW, twu=2ms, fw=0)", 2.0, 2.0, 0.0),
        ("Low-power WuR (0.5uW, 2ms, fw=0)", 0.5, 2.0, 0.0),
        ("High-power WuR (10uW, 2ms, fw=0)", 10.0, 2.0, 0.0),
        ("Very high WuR (50uW, 2ms, fw=0)", 50.0, 2.0, 0.0),
        ("Long wake-up (2uW, 5ms, fw=0)", 2.0, 5.0, 0.0),
        ("False wakes 5% (2uW, 2ms, fw=0.05)", 2.0, 2.0, 0.05),
        ("False wakes 15% (2uW, 2ms, fw=0.15)", 2.0, 2.0, 0.15),
    ]
    energy_sens = []
    for label, p_wur, t_wu, fw in energy_configs:
        e_caw44, e_push = radio_energy_model(30, 4, 4, P_wur_uW=p_wur, t_wu_ms=t_wu, false_wake_prob=fw)
        e_caw24, _ = radio_energy_model(30, 2, 4, P_wur_uW=p_wur, t_wu_ms=t_wu, false_wake_prob=fw)
        e_1s08, _ = radio_energy_model(30, 0, 8, P_wur_uW=p_wur, t_wu_ms=t_wu, false_wake_prob=fw)
        sav_44 = 100.0 * (1.0 - e_caw44 / e_push)
        sav_24 = 100.0 * (1.0 - e_caw24 / e_push)
        energy_sens.append({
            "label": label,
            "P_wur_uW": p_wur,
            "t_wu_ms": t_wu,
            "false_wake_prob": fw,
            "E_caw_4_4_mJ": e_caw44,
            "E_caw_2_4_mJ": e_caw24,
            "E_1stage_0_8_mJ": e_1s08,
            "E_allpush_mJ": e_push,
            "savings_4_4_pct": sav_44,
            "savings_2_4_pct": sav_24,
        })
        print(f"  Energy [{label:36s}]: CAW(4,4)={e_caw44:.4f} ({sav_44:+.1f}%), 1Stg(0,8)={e_1s08:.4f}, Push={e_push:.4f} mJ")

    out_c = {
        "environment": env_info,
        "profile_N30": prof_summary,
        "scalability": scale_results,
        "energy_sensitivity": energy_sens,
    }
    with open(os.path.join(RESULTS_DIR, "suite_c_timed_slots.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["benchmark", "N", "B", "slot_idx", "slot_ms"])
        writer.writeheader()
        writer.writerows(timed_slot_rows)
    with open(os.path.join(RESULTS_DIR, "suite_c_summary.json"), "w") as f:
        json.dump(out_c, f, indent=2)
    return out_c


# ---------------------------------------------------------------------------
# Suite D: Matched Component Controls (4 Regimes x 50 Independent Replicates)
# ---------------------------------------------------------------------------

def run_suite_d() -> Dict:
    print("=== Running Suite D: Matched Component Controls (50 Independent Replicates/Regime) ===")
    n_rep = 50
    variants = [
        ("Full", "student_t", "shadow_voi"),
        ("Gaussian fusion", "gaussian", "shadow_voi"),
        ("Prior-VoU probe", "student_t", "prior_vou"),
        ("Both simpler", "gaussian", "prior_vou"),
        ("Age probe", "student_t", "age"),
    ]

    regimes = []

    # 1. Gaussian regime (df=None, sigma_meta=0.25)
    cfg_g = SimConfig(N=30, B_pr=4, B_pay=4, T=240, sigma_meta=0.25)
    rng_g = np.random.default_rng(202641)
    X_tr_g, a_g, b_g, sw_g = gen_base_ar1_t3(2000, cfg_g.N, rng_g, df=None)
    model_g = fit_ar1_and_ecdf(X_tr_g, cfg_g)
    seeds_g = list(range(7000, 7000 + n_rep))
    traces_g = [gen_ar1_with_params(cfg_g.T + 1, a_g, b_g, sw_g, np.random.default_rng(7500 + w), df=None) for w in range(n_rep)]
    regimes.append(("Gaussian", cfg_g, model_g, traces_g, seeds_g))

    # 2. Heavy tail regime (Student-t3, sigma_meta=0.25)
    cfg_ht = SimConfig(N=30, B_pr=4, B_pay=4, T=240, sigma_meta=0.25)
    rng_ht = np.random.default_rng(202642)
    X_tr_ht, a_ht, b_ht, sw_ht = gen_base_ar1_t3(2000, cfg_ht.N, rng_ht, df=3.0)
    model_ht = fit_ar1_and_ecdf(X_tr_ht, cfg_ht)
    seeds_ht = list(range(7100, 7100 + n_rep))
    traces_ht = [gen_ar1_with_params(cfg_ht.T + 1, a_ht, b_ht, sw_ht, np.random.default_rng(7600 + w), df=3.0) for w in range(n_rep)]
    regimes.append(("Heavy tail", cfg_ht, model_ht, traces_ht, seeds_ht))

    # 3. Bursts regime (identical to Suite B & Suite E for exact cross-table consistency)
    cfg_b = SimConfig(N=30, B_pr=4, B_pay=4, T=240, sigma_meta=0.25)
    model_b, traces_b, seeds_b = build_matched_burst_benchmark(cfg_b)
    regimes.append(("Bursts", cfg_b, model_b, traces_b, seeds_b))

    # 4. Noisy metadata regime (Student-t3, sigma_meta=1.0)
    cfg_nm = SimConfig(N=30, B_pr=4, B_pay=4, T=240, sigma_meta=1.0)
    rng_nm = np.random.default_rng(202644)
    X_tr_nm, a_nm, b_nm, sw_nm = gen_base_ar1_t3(2000, cfg_nm.N, rng_nm, df=3.0)
    model_nm = fit_ar1_and_ecdf(X_tr_nm, cfg_nm)
    seeds_nm = list(range(7300, 7300 + n_rep))
    traces_nm = [gen_ar1_with_params(cfg_nm.T + 1, a_nm, b_nm, sw_nm, np.random.default_rng(7800 + w), df=3.0) for w in range(n_rep)]
    regimes.append(("Noisy meta.", cfg_nm, model_nm, traces_nm, seeds_nm))

    raw_rows = []
    summary_out: Dict[str, object] = {
        "n_replicates": n_rep,
        "bootstrap_resamples": 4000,
        "bootstrap_seed": 9000,
        "regimes": {},
    }

    for rname, cfg_r, model_r, traces_r, seeds_r in regimes:
        per_var_losses: Dict[str, np.ndarray] = {}
        reg_summary: Dict[str, object] = {}
        for vname, fmode, s1mode in variants:
            losses, misses, ages = [], [], []
            for rep_idx, (Xw, sd) in enumerate(zip(traces_r, seeds_r)):
                m = simulate_window(
                    Xw, model_r, cfg_r, policy="CAW-VoU", seed=sd,
                    fusion_mode=fmode, stage1_mode=s1mode,
                )
                losses.append(m.mean_loss)
                misses.append(m.missed_vio_pct)
                ages.append(m.max_phys_age)
                raw_rows.append({
                    "regime": rname,
                    "variant": vname,
                    "replicate": rep_idx,
                    "seed": sd,
                    "loss": m.mean_loss,
                    "missed_pct": m.missed_vio_pct,
                    "max_phys_age": m.max_phys_age,
                })
            arr = np.asarray(losses, dtype=np.float64)
            per_var_losses[vname] = arr
            reg_summary[vname] = {
                "loss_mean": float(np.mean(arr)),
                "loss_t_ci95": t_ci_95(arr)[1],
                "missed_pct_mean": float(np.mean(misses)),
                "max_age_mean": float(np.mean(ages)),
            }

        controls = [v[0] for v in variants if v[0] != "Full"]
        raw_ps, wls = [], []
        for ctrl in controls:
            p_val, w, l = wilcoxon_signed_rank(per_var_losses["Full"], per_var_losses[ctrl])
            raw_ps.append(p_val)
            wls.append((w, l))
        holm_ps = holm_adjust(raw_ps)
        print(f"  Regime [{rname}]: Full={reg_summary['Full']['loss_mean']:.5f}")
        for ctrl, rp, hp, (w, l) in zip(controls, raw_ps, holm_ps, wls):
            diff = per_var_losses[ctrl] - per_var_losses["Full"]
            d_mean, b_lo, b_hi = bootstrap_ci_95(diff, n_boot=4000, seed=9000)
            reg_summary[ctrl]["delta_mean"] = d_mean
            reg_summary[ctrl]["effect_boot_ci95"] = [b_lo, b_hi]
            reg_summary[ctrl]["p_wilcoxon"] = rp
            reg_summary[ctrl]["p_holm"] = hp
            reg_summary[ctrl]["wins_losses_full"] = [w, l]
            print(
                f"    {ctrl:16s} Loss={reg_summary[ctrl]['loss_mean']:.5f} | "
                f"Delta={d_mean:+.5f} [{b_lo:+.6f}, {b_hi:+.6f}] | p_Holm={hp:.3e} ({w}/{l})"
            )

        summary_out["regimes"][rname] = reg_summary

    with open(os.path.join(RESULTS_DIR, "suite_d_raw.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
        writer.writeheader()
        writer.writerows(raw_rows)
    with open(os.path.join(RESULTS_DIR, "suite_d_summary.json"), "w") as f:
        json.dump(summary_out, f, indent=2)
    return summary_out


# ---------------------------------------------------------------------------
# Suite E: Burst-Budget Exploration on the 50 Independent Burst Replicates
# ---------------------------------------------------------------------------

def run_suite_e() -> Dict:
    print("=== Running Suite E: Burst-Budget Exploration (50 Independent Burst Replicates) ===")
    base_cfg = SimConfig(N=30, B_pr=4, B_pay=4, T=240)
    model, traces, seeds = build_matched_burst_benchmark(base_cfg)

    budgets = [(0, 4), (2, 4), (4, 4), (0, 8)]
    rows = []
    for b_pr, b_pay in budgets:
        cfg = SimConfig(N=30, B_pr=b_pr, B_pay=b_pay, T=240)
        e_slot, _ = radio_energy_model(cfg.N, b_pr, b_pay)
        losses, ages, gaps = [], [], []
        for Xw, sd in zip(traces, seeds):
            m = simulate_window(Xw, model, cfg, policy="CAW-VoU", seed=sd)
            losses.append(m.mean_loss)
            ages.append(m.max_phys_age)
            gaps.append(m.max_sel_gap_pay)
        row = {
            "B_pr": b_pr,
            "B_pay": b_pay,
            "energy_mJ": float(e_slot),
            "loss_mean": float(np.mean(losses)),
            "loss_ci95": t_ci_95(np.asarray(losses))[1],
            "max_age_mean": float(np.mean(ages)),
            "max_payload_gap": int(np.max(gaps)),
        }
        rows.append(row)
        print(
            f"  ({b_pr},{b_pay}) Energy={e_slot:.4f} mJ/slot | Loss={row['loss_mean']:.5f} "
            f"| MeanMaxAge={row['max_age_mean']:.1f} | MaxPayGap={row['max_payload_gap']}"
        )

    out_e = {"seeds": seeds, "trace_seed_offset": 500, "training_seed": 202610, "budgets": rows}
    with open(os.path.join(RESULTS_DIR, "suite_e_budget.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with open(os.path.join(RESULTS_DIR, "suite_e_summary.json"), "w") as f:
        json.dump(out_e, f, indent=2)
    return out_e


def write_checksum_manifest() -> str:
    """Write deterministic SHA-256 manifest for all result artifacts in RESULTS_DIR."""
    manifest_path = os.path.join(RESULTS_DIR, "SHA256SUMS.txt")
    files = sorted(
        fn for fn in os.listdir(RESULTS_DIR)
        if fn != "SHA256SUMS.txt" and os.path.isfile(os.path.join(RESULTS_DIR, fn))
    )
    lines = []
    for fn in files:
        fpath = os.path.join(RESULTS_DIR, fn)
        h = hashlib.sha256()
        with open(fpath, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        lines.append(f"{h.hexdigest()}  {fn}\n")
    with open(manifest_path, "w") as f:
        f.writelines(lines)
    return manifest_path


if __name__ == "__main__":
    run_suite_a()
    run_suite_b()
    run_suite_c()
    run_suite_d()
    run_suite_e()
    manifest = write_checksum_manifest()
    print(f"=== All 5 suites (A-E) finished successfully! Checksums: {manifest} ===")
