"""
Regression tests for the Revise-2 controlled stress, physical-episode
detection, Theorem 1 selection-gap bound, moving-block bootstrap, and CC2420
WuR energy suites.
"""

from __future__ import annotations
import math
import os
import sys
import numpy as np

SUITE_DIR = os.path.dirname(os.path.abspath(__file__))
if SUITE_DIR not in sys.path:
    sys.path.insert(0, SUITE_DIR)

from caw_vou_sim import (
    SimConfig,
    circular_moving_block_bootstrap_ci_95,
    evaluate_physical_episodes,
    fit_ar1_and_ecdf,
    simulate_window,
)
from run_experiments import (
    gen_base_ar1_t3,
    gen_multi_excursion_trace,
    radio_energy_model,
    run_adversarial_gap_check,
)


def test_onset_slot_delivery_has_zero_delay():
    """Delivery on the physical excursion onset slot yields delay == 0."""
    X = np.full((10, 1), 24.0)
    X[3:6, 0] = 33.5
    delivered = np.zeros((10, 1), dtype=bool)
    delivered[3, 0] = True
    held_unsafe = np.zeros((10, 1), dtype=bool)

    events = evaluate_physical_episodes(X, delivered, held_unsafe, 18.0, 32.0)
    assert len(events) == 1
    assert events[0]["onset_slot"] == 3
    assert events[0]["end_slot"] == 5
    assert events[0]["outcome"] == "detected"
    assert events[0]["delay"] == 0
    assert events[0]["held_unsafe_at_onset"] is False


def test_undetected_return_to_safety():
    """An episode returning inside [S_min, S_max] without delivery is labeled undetected_return."""
    X = np.full((10, 1), 24.0)
    X[2:5, 0] = 17.0  # below S_min
    delivered = np.zeros((10, 1), dtype=bool)
    delivered[6, 0] = True  # after returning inside band
    held_unsafe = np.zeros((10, 1), dtype=bool)

    events = evaluate_physical_episodes(X, delivered, held_unsafe, 18.0, 32.0)
    assert len(events) == 1
    assert events[0]["outcome"] == "undetected_return"
    assert events[0]["delay"] is None


def test_horizon_censored_episode():
    """An undetected episode still out-of-band at slot T - 1 is labeled censored."""
    X = np.full((10, 1), 24.0)
    X[7:, 0] = 34.0
    delivered = np.zeros((10, 1), dtype=bool)
    held_unsafe = np.zeros((10, 1), dtype=bool)

    events = evaluate_physical_episodes(X, delivered, held_unsafe, 18.0, 32.0)
    assert len(events) == 1
    assert events[0]["onset_slot"] == 7
    assert events[0]["end_slot"] == 9
    assert events[0]["outcome"] == "censored"
    assert events[0]["delay"] is None


def test_left_censored_t0_episode_excluded():
    """An episode already out-of-band at t = 0 is excluded as left-censored, while a genuine onset at warmup_slots > 0 is kept."""
    X = np.full((12, 1), 24.0)
    X[0:3, 0] = 33.0  # already unsafe at t = 0 -> excluded
    X[6:9, 0] = 33.0  # observed onset at t = 6 -> included
    delivered = np.zeros((12, 1), dtype=bool)
    delivered[8, 0] = True
    held_unsafe = np.zeros((12, 1), dtype=bool)

    events = evaluate_physical_episodes(X, delivered, held_unsafe, 18.0, 32.0)
    assert len(events) == 1
    assert events[0]["onset_slot"] == 6
    assert events[0]["outcome"] == "detected"
    assert events[0]["delay"] == 2

    # When warmup_slots == 6 and slot 5 was safe, onset at slot 6 is a genuine observed onset
    events_w6 = evaluate_physical_episodes(X, delivered, held_unsafe, 18.0, 32.0, warmup_slots=6)
    assert len(events_w6) == 1
    assert events_w6[0]["onset_slot"] == 6

    # When warmup_slots == 7 and slot 6 was already unsafe, episode is left-censored and excluded
    events_w7 = evaluate_physical_episodes(X, delivered, held_unsafe, 18.0, 32.0, warmup_slots=7)
    assert len(events_w7) == 0


def test_episode_with_held_unsafe_record_included_and_flagged():
    """Episodes beginning while the held record is already unsafe stay in the denominator and are flagged."""
    X = np.full((10, 1), 24.0)
    X[4:7, 0] = 33.2
    delivered = np.zeros((10, 1), dtype=bool)
    delivered[5, 0] = True
    held_unsafe = np.zeros((10, 1), dtype=bool)
    held_unsafe[4, 0] = True

    events = evaluate_physical_episodes(X, delivered, held_unsafe, 18.0, 32.0)
    assert len(events) == 1
    assert events[0]["outcome"] == "detected"
    assert events[0]["delay"] == 1
    assert events[0]["held_unsafe_at_onset"] is True


def test_physical_denominator_invariant_across_debt_weights():
    """Different debt weights see the exact same physical episode denominator on identical traces."""
    cfg_base = SimConfig(N=30, B_pr=4, B_pay=4, T=240)
    X_tr, _, _, _ = gen_base_ar1_t3(400, cfg_base.N, np.random.default_rng(202610))
    model = fit_ar1_and_ecdf(X_tr, cfg_base)
    X_w = gen_multi_excursion_trace(240, 30, np.random.default_rng(2500), burst_size=5)

    m0 = simulate_window(
        X_w, model, SimConfig(N=30, B_pr=4, B_pay=4, T=240, w_debt_pay=0.0, c_grace=2.0),
        policy="CAW-VoU", seed=2000, record_episodes=True,
    )
    m1 = simulate_window(
        X_w, model, SimConfig(N=30, B_pr=4, B_pay=4, T=240, w_debt_pay=1.0, c_grace=2.0),
        policy="CAW-VoU", seed=2000, record_episodes=True,
    )
    m2 = simulate_window(
        X_w, model, SimConfig(N=30, B_pr=4, B_pay=4, T=240, w_debt_pay=1.0, c_grace=0.0),
        policy="CAW-VoU", seed=2000, record_episodes=True,
    )

    sig0 = [(e["sensor"], e["onset_slot"], e["end_slot"]) for e in m0.physical_episodes]
    sig1 = [(e["sensor"], e["onset_slot"], e["end_slot"]) for e in m1.physical_episodes]
    sig2 = [(e["sensor"], e["onset_slot"], e["end_slot"]) for e in m2.physical_episodes]
    assert len(sig0) > 0
    assert sig0 == sig1 == sig2


def test_theorem1_selection_gap_bound_including_zero_delta_v():
    """Theorem 1 conservative bound holds across (N, B, w, c) and the Delta V = 0 edge case."""
    for N_v, B_v, w_v, c_v, dv in [
        (30, 4, 1.0, 2.0, 7.0),
        (30, 4, 1.0, 0.0, 7.0),
        (30, 4, 0.25, 2.0, 7.0),
        (10, 2, 1.0, 2.0, 7.0),
        (50, 4, 1.0, 2.0, 7.0),
        (100, 13, 1.0, 2.0, 7.0),
        (30, 4, 1.0, 2.0, 0.0),  # Delta V = 0 edge case
        (30, 4, 1.0, 0.0, 0.0),  # Delta V = 0, no grace
    ]:
        obs, bound = run_adversarial_gap_check(N_v, B_v, w_v, c_v, delta_V=dv, T_adv=800)
        assert obs <= bound, f"Violated Theorem 1 bound for {(N_v, B_v, w_v, c_v, dv)}: {obs} > {bound}"
        if dv == 0.0:
            expected_h = int(math.floor(c_v * N_v / B_v)) + 1 + (N_v - 1) // B_v
            assert bound == expected_h


def test_cc2420_energy_and_block_bootstrap_reproducibility():
    """CC2420 WuR energy values match the manuscript and moving-block bootstrap is deterministic."""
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
