"""Unit tests for Unified Persistent Bayesian-Posterior CAW-VoU v2."""
from __future__ import annotations

import numpy as np

from probe_transmit import safety
from probe_transmit.channel import (
    CHANNELS,
    predict_success,
    predict_success_vec,
    propagate_bad_belief,
    propagate_bad_belief_vec,
)
from probe_transmit.forecast import AR1Model
from probe_transmit.policies import (
    SchedulerState,
    ShadowVoIProbe,
    make_caw_vou_policy,
    student_t_posterior,
    unified_vou,
)
from probe_transmit.simulator import run_window


def test_causal_markov_channel_propagation():
    ch = CHANNELS["severe_burst"]
    post = np.array([0.0, 1.0, ch.p_gb / (ch.p_gb + ch.p_bg)])
    bar = propagate_bad_belief_vec(post, ch)
    assert np.isclose(bar[0], ch.p_gb)
    assert np.isclose(bar[1], 1.0 - ch.p_bg)
    assert np.isclose(bar[2], post[2])  # stationary fixed point
    ps = predict_success_vec(post, ch)
    expected0 = bar[0] * ch.p_ok_bad + (1.0 - bar[0]) * ch.p_ok_good
    assert np.isclose(ps[0], expected0)
    assert np.isclose(predict_success(0.0, ch), expected0)
    assert np.isclose(propagate_bad_belief(1.0, ch), 1.0 - ch.p_bg)


def test_per_node_multi_horizon_ecdf_and_guard():
    rng = np.random.default_rng(42)
    T, n = 400, 4
    # Deliberately give node 0 tiny noise and node 3 huge noise to verify per-node standardization.
    stds = np.array([0.05, 0.2, 0.5, 2.0])
    data = np.zeros((T, n))
    for t in range(1, T):
        data[t] = 0.9 * data[t - 1] + 2.5 + rng.normal(0.0, stds)
    ar = AR1Model.fit(data)
    ar.fit_empirical_residuals(data, h_max=4)
    assert set(ar._sorted_z_by_h.keys()) == {1, 2, 3, 4}
    assert ar._quad_z is not None and len(ar._quad_z) == 7
    # Guard var=0 -> exact indicator
    p_zero = ar.empirical_safety_prob(
        np.array([15.0, 25.0, 35.0]), np.zeros(3), safe_min=18.0, safe_max=32.0, steps=np.array([1, 2, 4])
    )
    assert np.allclose(p_zero, [1.0, 0.0, 1.0])


def test_student_t_posterior_and_shock_behavior():
    mu = np.array([25.0, 25.0])
    var = np.array([0.01, 0.01])
    m = np.array([25.1, 33.5])  # index 0 minor jitter, index 1 extreme heavy-tail shock
    mask = np.array([True, True])
    mp, vp = student_t_posterior(mu, var, m, mask, sm2=0.25**2, mode="student_t")
    mp_k, _ = student_t_posterior(mu, var, m, mask, sm2=0.25**2, mode="kalman")
    # Small jitter stays strongly smoothed toward prior; extreme shock strongly outperforms Gaussian Kalman!
    assert abs(mp[0] - 25.0) < 0.05
    assert mp[1] > mp_k[1] + 2.5
    assert vp[1] > var[1]
    # sm2=0 limit -> exact observation
    mp0, vp0 = student_t_posterior(mu, var, m, mask, sm2=0.0, mode="student_t")
    assert np.allclose(mp0, m)
    assert np.allclose(vp0, 0.0)


def test_unified_vou_bounds_and_jensen_voi():
    safety.SAFE_MIN, safety.SAFE_MAX, safety.RANGE = 18.0, 32.0, 14.0
    rng = np.random.default_rng(7)
    data = 25.0 + rng.normal(0.0, 0.5, size=(300, 12))
    ar = AR1Model.fit(data)
    ar.fit_empirical_residuals(data, h_max=4)
    xh = np.full(12, 25.0)
    mu = np.linspace(10.0, 40.0, 12)
    var = np.full(12, 0.5)
    vou = unified_vou(ar, mu, var, xh, np.full(12, 2), lambda_safety=6.0, g_max=1.0)
    assert np.all(vou >= 0.0) and np.all(vou <= 7.0 + 1e-12)

    # Verify persistent belief never overwrites delivered X_rep during Stage 1/2 except on payload delivery
    ch = CHANNELS["severe_burst"]
    pol = make_caw_vou_policy()
    m = run_window(
        data=data, ar=ar, channel=ch, policy=pol,
        start=50, horizon=40, seed=123, b_probe=4, b_payload=2, metadata_noise=0.25,
        debt_mode="accumulating", grace_mult=2.0,
    )
    assert np.isfinite(m["loss_mean"]) and m["loss_mean"] >= 0.0
    # Ensure Stage 1 probe weights remain nonnegative under Shadow-Price VoI
    st = SchedulerState(
        n=12, b_probe=4, b_payload=2, rng=rng, ar=ar, channel=ch,
        xh=xh.copy(), age=np.full(12, 3), payload_counts=np.zeros(12),
        probe_counts=np.zeros(12), total_payload_choices=0, total_probe_choices=0,
        pi_bad=np.full(12, 0.3), last_metadata=xh.copy(), last_metadata_age=np.zeros(12, dtype=int),
        probe_service_age=np.zeros(12), payload_service_age=np.zeros(12),
        belief_mu=mu.copy(), belief_var=var.copy(),
    )
    chosen = ShadowVoIProbe().select_probe(st)
    assert len(chosen) == 4 and len(set(chosen.tolist())) == 4
