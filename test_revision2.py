"""
Regression tests for the Revise-2 controlled stress, physical-episode
detection, Theorem 1 selection-gap bound, moving-block bootstrap, matched
component controls, CC2420 WuR energy, and strict runtime causality.
"""

from __future__ import annotations
import math
import os
import sys
import numpy as np

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from caw_vou_sim import (
    SimConfig,
    circular_moving_block_bootstrap_ci_95,
    evaluate_physical_episodes,
    fit_ar1_and_ecdf,
    simulate_window,
)
from run_experiments import (
    build_matched_burst_benchmark,
    gen_ar1_with_params,
    gen_base_ar1_t3,
    radio_energy_model,
    run_adversarial_gap_check,
    theorem1_bound,
)


def test_onset_slot_delivery_has_zero_delay():
    """Delivery on the physical excursion onset slot yields delay == 0."""
    X = np.full((11, 1), 24.0)
    X[3:6, 0] = 33.5
    delivered = np.zeros((11, 1), dtype=bool)
    delivered[3, 0] = True
    held_unsafe = np.zeros((11, 1), dtype=bool)

    events = evaluate_physical_episodes(X, delivered, held_unsafe, 18.0, 32.0, eval_start=1)
    assert len(events) == 1
    assert events[0]["onset_slot"] == 3
    assert events[0]["end_slot"] == 5
    assert events[0]["outcome"] == "detected"
    assert events[0]["delay"] == 0
    assert events[0]["held_unsafe_at_onset"] is False


def test_undetected_return_to_safety():
    """An episode returning inside [S_min, S_max] without delivery is labeled undetected_return."""
    X = np.full((11, 1), 24.0)
    X[2:5, 0] = 17.0
    delivered = np.zeros((11, 1), dtype=bool)
    delivered[6, 0] = True
    held_unsafe = np.zeros((11, 1), dtype=bool)

    events = evaluate_physical_episodes(X, delivered, held_unsafe, 18.0, 32.0, eval_start=1)
    assert len(events) == 1
    assert events[0]["outcome"] == "undetected_return"
    assert events[0]["delay"] is None


def test_horizon_censored_episode():
    """An undetected episode still out-of-band at the final slot is labeled censored."""
    X = np.full((11, 1), 24.0)
    X[7:, 0] = 34.0
    delivered = np.zeros((11, 1), dtype=bool)
    held_unsafe = np.zeros((11, 1), dtype=bool)

    events = evaluate_physical_episodes(X, delivered, held_unsafe, 18.0, 32.0, eval_start=1)
    assert len(events) == 1
    assert events[0]["onset_slot"] == 7
    assert events[0]["end_slot"] == 10
    assert events[0]["outcome"] == "censored"
    assert events[0]["delay"] is None


def test_left_censored_episode_excluded_and_genuine_boundary_onset_kept():
    """Episodes already unsafe at eval_start - 1 are excluded; genuine onset at eval_start is kept."""
    X = np.full((13, 1), 24.0)
    X[0:3, 0] = 33.0  # already unsafe at t = 0 -> left-censored for eval_start = 1
    X[6:9, 0] = 33.0  # safe at t = 5, unsafe at t = 6 -> genuine observed onset
    delivered = np.zeros((13, 1), dtype=bool)
    delivered[8, 0] = True
    held_unsafe = np.zeros((13, 1), dtype=bool)

    events = evaluate_physical_episodes(X, delivered, held_unsafe, 18.0, 32.0, eval_start=1)
    assert len(events) == 1
    assert events[0]["onset_slot"] == 6
    assert events[0]["outcome"] == "detected"
    assert events[0]["delay"] == 2

    # With eval_start = 6 and slot 5 safe, onset at 6 is a genuine observed onset
    events_e6 = evaluate_physical_episodes(X, delivered, held_unsafe, 18.0, 32.0, eval_start=6)
    assert len(events_e6) == 1 and events_e6[0]["onset_slot"] == 6

    # With eval_start = 7 and slot 6 unsafe, episode is left-censored and excluded
    events_e7 = evaluate_physical_episodes(X, delivered, held_unsafe, 18.0, 32.0, eval_start=7)
    assert len(events_e7) == 0


def test_episode_with_held_unsafe_record_included_and_flagged():
    """Episodes beginning while held record is already unsafe stay in denominator and are flagged."""
    X = np.full((11, 1), 24.0)
    X[4:7, 0] = 33.2
    delivered = np.zeros((11, 1), dtype=bool)
    delivered[5, 0] = True
    held_unsafe = np.zeros((11, 1), dtype=bool)
    held_unsafe[4, 0] = True

    events = evaluate_physical_episodes(X, delivered, held_unsafe, 18.0, 32.0, eval_start=1)
    assert len(events) == 1
    assert events[0]["outcome"] == "detected"
    assert events[0]["delay"] == 1
    assert events[0]["held_unsafe_at_onset"] is True


def test_physical_denominator_invariant_and_t1_start_semantics():
    """Different debt weights see identical physical episodes, and t=0 is init only (no dummy zero-loss slot)."""
    cfg_base = SimConfig(N=30, B_pr=4, B_pay=4, T=240)
    model, traces, seeds = build_matched_burst_benchmark(cfg_base, n_win=1)
    X_w = traces[0]
    assert X_w.shape == (241, 30)

    m0 = simulate_window(
        X_w, model, SimConfig(N=30, B_pr=4, B_pay=4, T=240, w_debt_pay=0.0, c_grace=2.0),
        policy="CAW-VoU", seed=seeds[0], record_episodes=True,
    )
    m1 = simulate_window(
        X_w, model, SimConfig(N=30, B_pr=4, B_pay=4, T=240, w_debt_pay=1.0, c_grace=2.0),
        policy="CAW-VoU", seed=seeds[0], record_episodes=True,
    )
    m2 = simulate_window(
        X_w, model, SimConfig(N=30, B_pr=4, B_pay=4, T=240, w_debt_pay=1.0, c_grace=0.0),
        policy="CAW-VoU", seed=seeds[0], record_episodes=True,
    )

    sig0 = [(e["sensor"], e["onset_slot"], e["end_slot"]) for e in m0.physical_episodes]
    sig1 = [(e["sensor"], e["onset_slot"], e["end_slot"]) for e in m1.physical_episodes]
    sig2 = [(e["sensor"], e["onset_slot"], e["end_slot"]) for e in m2.physical_episodes]
    assert len(sig0) > 0
    assert sig0 == sig1 == sig2

    # 1-slot check: X_true[0]=24, X_true[1]=35 with B_pay=0 -> slot 1 must incur exact loss ((11/14)^2 + 6)
    cfg_1 = SimConfig(N=1, B_pr=0, B_pay=0, T=1)
    X_tr_1, a1, b1, sw1 = gen_base_ar1_t3(50, 1, np.random.default_rng(1))
    mod_1 = fit_ar1_and_ecdf(X_tr_1, cfg_1)
    X_one = np.array([[24.0], [35.0]])
    m_one = simulate_window(X_one, mod_1, cfg_1, policy="CAW-VoU", seed=0)
    expected_loss = ((35.0 - 24.0) / 14.0) ** 2 + 6.0
    assert math.isclose(m_one.mean_loss, expected_loss, rel_tol=1e-12)


def test_theorem1_selection_gap_bound_including_zero_delta_v():
    """Theorem 1 conservative bound holds across (N, B, w, c) and Delta V = 0 (worst tie-break sensor N-1)."""
    for N_v, B_v, w_v, c_v, dv in [
        (30, 4, 1.0, 2.0, 7.0),
        (30, 4, 1.0, 0.0, 7.0),
        (30, 4, 0.25, 2.0, 7.0),
        (10, 2, 1.0, 2.0, 7.0),
        (50, 4, 1.0, 2.0, 7.0),
        (100, 13, 1.0, 2.0, 7.0),
        (30, 4, 1.0, 2.0, 0.0),
        (30, 4, 1.0, 0.0, 0.0),
    ]:
        obs, bound = run_adversarial_gap_check(N_v, B_v, w_v, c_v, delta_V=dv, T_adv=800)
        assert obs <= bound, f"Violated Theorem 1 bound for {(N_v, B_v, w_v, c_v, dv)}: {obs} > {bound}"
        if dv == 0.0:
            expected_h = int(math.floor(c_v * N_v / B_v)) + 1 + (N_v - 1) // B_v
            assert bound == expected_h
            assert obs == int(math.ceil(N_v / B_v))

    # Exact rational edge case where float 12.0 / (0.8 * 3 / 18) = 89.99999999999999 < 90
    obs_rat, bound_rat = run_adversarial_gap_check(18, 3, 0.8, 1.5, delta_V=12.0, T_adv=400)
    assert bound_rat == 105 and theorem1_bound(18, 3, 0.8, 1.5, 12.0) == 105
    assert obs_rat <= bound_rat


def test_cc2420_energy_and_moving_block_bootstrap():
    """CC2420 energy matches closed-form model and circular moving-block bootstrap is deterministic."""
    e_44, e_push = radio_energy_model(30, 4, 4, P_wur_uW=2.0, t_wu_ms=2.0, false_wake_prob=0.0)
    e_08, _ = radio_energy_model(30, 0, 8, P_wur_uW=2.0, t_wu_ms=2.0, false_wake_prob=0.0)
    savings_pct = 100.0 * (1.0 - e_44 / e_push)

    assert math.isclose(e_44, 0.2135, abs_tol=1e-4)
    assert math.isclose(e_08, 0.2260, abs_tol=1e-4)
    assert math.isclose(e_push, 0.3479, abs_tol=1e-4)
    assert math.isclose(savings_pct, 38.6, abs_tol=0.1)

    sample = np.linspace(0.0, 1.0, 50)
    r1 = circular_moving_block_bootstrap_ci_95(sample, block_len=5, n_boot=4000, seed=42)
    r2 = circular_moving_block_bootstrap_ci_95(sample, block_len=5, n_boot=4000, seed=42)
    assert r1 == r2
    assert r1[1] < r1[0] < r1[2]


def test_strict_causality_no_future_leakage():
    """Mutating future states X[31:] inside the full trace cannot alter decisions/outcomes on slots 1..30."""
    cfg = SimConfig(N=12, B_pr=2, B_pay=2, T=50)
    rng = np.random.default_rng(2026)
    X_tr, a, b, sw = gen_base_ar1_t3(200, 12, rng, df=3.0)
    mod = fit_ar1_and_ecdf(X_tr, cfg)

    X_full = gen_ar1_with_params(51, a, b, sw, rng, df=3.0)
    # Inject deterministic early excursions ending strictly before slot 30
    X_full[10:15, 0] = 35.0
    X_full[18:24, 3] = 15.0
    X_mut = X_full.copy()
    X_mut[31:, :] = 1000.0  # extreme future perturbation passed inside X_true

    for pol in ("CAW-VoU", "CAW-VoU-nodebt", "MaxWeight-VoU", "MaxAoI", "AoII-belief"):
        m_clean = simulate_window(X_full, mod, cfg, policy=pol, seed=77, record_episodes=True)
        m_mut = simulate_window(X_mut, mod, cfg, policy=pol, seed=77, record_episodes=True)
        early_clean = [e for e in (m_clean.physical_episodes or []) if int(e["end_slot"]) < 30]
        early_mut = [e for e in (m_mut.physical_episodes or []) if int(e["end_slot"]) < 30]
        assert len(early_clean) >= 2
        assert early_clean == early_mut


def test_matched_controls_modes_run_and_preserve_parity():
    """Matched control modes (gaussian fusion, prior_vou, age probe) execute cleanly on paired traces."""
    cfg = SimConfig(N=12, B_pr=2, B_pay=2, T=40)
    rng = np.random.default_rng(123)
    X_tr, a, b, sw = gen_base_ar1_t3(200, 12, rng, df=3.0)
    mod = fit_ar1_and_ecdf(X_tr, cfg)
    X_te = gen_ar1_with_params(41, a, b, sw, rng, df=3.0)
    for fm, s1 in [
        ("student_t", "shadow_voi"),
        ("gaussian", "shadow_voi"),
        ("student_t", "prior_vou"),
        ("gaussian", "prior_vou"),
        ("student_t", "age"),
    ]:
        m = simulate_window(X_te, mod, cfg, policy="CAW-VoU", seed=77, fusion_mode=fm, stage1_mode=s1)
        assert math.isfinite(m.mean_loss) and m.mean_loss >= 0.0
        assert m.max_sel_gap_pay <= cfg.T
