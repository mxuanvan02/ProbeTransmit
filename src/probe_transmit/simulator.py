"""Two-stage probe-then-transmit simulator.

Runs a single window for a chosen policy. Records per-step diagnostics so the
research wiki can document not only summary metrics but also how often the
debt term changed decisions, how metadata mask varied, and what service-debt
backlogs were observed.
"""
from __future__ import annotations

from dataclasses import asdict
import numpy as np
import pandas as pd

from . import safety
from .channel import (
    CHANNELS,
    ChannelParams,
    step_state,
    stationary_bad_belief,
    update_bad_belief,
    step_state_vec,
    step_state_correlated_vec,
    stationary_bad_belief_vec,
    update_bad_belief_vec,
)
from .forecast import AR1Model
from .policies import SchedulerState, TwoStagePolicy, build


def run_window(
    *,
    data: np.ndarray,
    ar: AR1Model,
    channel: ChannelParams,
    policy: TwoStagePolicy,
    start: int,
    horizon: int,
    seed: int,
    b_probe: int,
    b_payload: int,
    metadata_noise: float = 0.0,
    metadata_loss: float = 0.0,
    debt_mode: str = "accumulating",
    grace_mult: float = 2.0,
    rho_ch: float = 0.0,
    compute_diagnostics: bool = True,
) -> dict:
    rng = np.random.default_rng(seed)
    meta_rng = np.random.default_rng(seed + 999999)
    n = data.shape[1]
    end = start + horizon
    xh = data[start].copy()
    age = np.zeros(n, dtype=int)
    payload_counts = np.zeros(n)
    probe_counts = np.zeros(n)
    last_metadata = data[start].copy()
    last_metadata_age = np.zeros(n, dtype=int)
    pi_bad = stationary_bad_belief_vec(channel, n)
    bad = np.zeros(n, dtype=bool)

    state = SchedulerState(
        n=n,
        b_probe=b_probe,
        b_payload=b_payload,
        rng=rng,
        ar=ar,
        channel=channel,
        xh=xh,
        age=age,
        payload_counts=payload_counts,
        probe_counts=probe_counts,
        total_payload_choices=0,
        total_probe_choices=0,
        pi_bad=pi_bad,
        last_metadata=last_metadata,
        last_metadata_age=last_metadata_age,
        debt_mode=debt_mode,
        grace_mult=grace_mult,
        probe_service_age=np.zeros(n, dtype=float),
        payload_service_age=np.zeros(n, dtype=float),
        meta_rng=meta_rng,
        belief_mu=data[start].copy(),
        belief_var=np.zeros(n, dtype=float),
    )
    err_history = []
    losses = []
    missed = []
    overshoot_history = []
    metadata_seen = []
    payload_success_history = []
    debt_changes = 0
    payload_steps = 0
    max_payload_service_age = 0.0

    for k in range(start + 1, end):
        x_true = data[k]
        # Propagate decoupled gateway predictive belief one AR(1) step (never touches xh).
        if state.belief_mu is not None and state.belief_var is not None and hasattr(ar, "alpha"):
            state.belief_mu = ar.alpha * state.belief_mu + ar.beta
            state.belief_var = (ar.alpha ** 2) * state.belief_var + ar.sigma ** 2
        # Advance stage service ages at the start of slot k (matching t - ell_i(t))
        if state.probe_service_age is not None and b_probe > 0:
            state.probe_service_age += 1.0
        if state.payload_service_age is not None:
            state.payload_service_age += 1.0
            max_payload_service_age = max(max_payload_service_age, float(state.payload_service_age.max()))

        probe_set, payload_set, metadata, mask = policy.step(
            state,
            x_true,
            metadata_noise=metadata_noise,
            metadata_loss=metadata_loss,
        )
        # Record probe usage and reset selected nodes' probe service age
        for i in probe_set:
            state.probe_counts[i] += 1
            state.total_probe_choices += 1
        if state.probe_service_age is not None and b_probe > 0 and len(probe_set) > 0:
            state.probe_service_age[np.asarray(probe_set, dtype=int)] = 0.0
        if compute_diagnostics:
            metadata_seen.append(float(mask.mean()) if state.b_probe > 0 else 0.0)
            from .policies import metadata_safety_value
            values_only = metadata_safety_value(state, metadata, mask)
            safety_only_top = tuple(np.argsort(values_only)[::-1][: state.b_payload])
            actual_top = tuple(payload_set)
            if safety_only_top != actual_top:
                debt_changes += 1
            payload_steps += 1

        # Apply payload deliveries through PER-ARM independent channels.
        state.age += 1
        payload_idx = np.asarray(payload_set, dtype=int)
        served = np.zeros(n, dtype=bool)
        if payload_idx.size > 0:
            served[payload_idx] = True
            state.payload_counts[payload_idx] += 1
            state.total_payload_choices += int(payload_idx.size)
        # Advance all N latent G-E modes (restless) and draw delivery outcomes
        # for served sensors; unserved sensors' modes still drift.
        if rho_ch > 0.0:
            ok_vec, bad = step_state_correlated_vec(channel, rng, bad, served, rho_ch=rho_ch)
        else:
            ok_vec, bad = step_state_vec(channel, rng, bad, served)
        # Per-arm belief filter (predict-all, update-served).
        state.pi_bad = update_bad_belief_vec(state.pi_bad, ok_vec, served, channel)
        # Successful deliveries refresh the held estimate and reset age.
        success_idx = np.where(ok_vec & served)[0]
        for i in success_idx:
            payload_success_history.append(1)
            state.xh[i] = x_true[i]
            state.age[i] = 0
            if state.belief_mu is not None and state.belief_var is not None:
                state.belief_mu[i] = x_true[i]
                state.belief_var[i] = 0.0
        # Record the misses among served sensors too (for success-rate metric).
        n_miss = int(served.sum()) - int(success_idx.size)
        payload_success_history.extend([0] * n_miss)
        # Reset selected nodes' payload service age immediately after Stage-2 selection.
        if state.payload_service_age is not None and len(payload_set) > 0:
            state.payload_service_age[np.asarray(payload_set, dtype=int)] = 0.0

        # Per-step metrics
        step_loss, step_missed, _ = safety.loss_terms(x_true, state.xh)
        losses.append(step_loss)
        missed.append(step_missed)
        err_history.append((state.xh - x_true).copy())
        # Tail metric: severity of UNDETECTED violations (policy-dependent).
        # A violation at sensor i is "missed" when the TRUE value leaves the band
        # but the held estimate xh still reports inside it -> the system fails to
        # see it. We record the overshoot magnitude of x_true ONLY at those
        # missed sensors; detected violations (xh also outside) contribute 0.
        true_over = np.maximum(x_true - safety.SAFE_MAX, 0.0) + np.maximum(safety.SAFE_MIN - x_true, 0.0)
        xh_inside = (state.xh >= safety.SAFE_MIN) & (state.xh <= safety.SAFE_MAX)
        undetected_over = true_over * (true_over > 0) * xh_inside
        overshoot_history.append(undetected_over.copy())

    err_arr = np.asarray(err_history)
    losses_arr = np.asarray(losses)
    missed_arr = np.asarray(missed)
    over_arr = np.asarray(overshoot_history) if overshoot_history else np.zeros((1, n))
    nz_over = over_arr[over_arr > 0.0]
    return {
        "policy": policy.name,
        "channel": channel.name,
        "seed": seed,
        "start": start,
        "horizon": horizon,
        "b_probe": b_probe,
        "b_payload": b_payload,
        "metadata_noise": metadata_noise,
        "metadata_loss": metadata_loss,
        "debt_mode": debt_mode,
        "rmse_mean": float(np.mean(np.sqrt(np.mean(err_arr ** 2, axis=0)))),
        "loss_mean": float(losses_arr.mean()),
        "missed_violation_pct": float(100 * missed_arr.mean()),
        "overshoot_p90": float(np.percentile(over_arr, 90)),
        "overshoot_p99": float(np.percentile(over_arr, 99)),
        "overshoot_max": float(np.max(over_arr)),
        "overshoot_cond_mean": float(nz_over.mean()) if nz_over.size > 0 else 0.0,
        "metadata_seen_frac_mean": float(np.mean(metadata_seen)) if metadata_seen else 0.0,
        "debt_changed_decision_pct": float(100 * debt_changes / max(payload_steps, 1)) if compute_diagnostics else 0.0,
        "payload_success_pct": float(100 * np.mean(payload_success_history)) if payload_success_history else 100.0,
        "payload_fairness_jain": safety.jain(state.payload_counts),
        "probe_fairness_jain": safety.jain(state.probe_counts) if state.b_probe > 0 else 1.0,
        "max_age": float(state.age.max()),
        "avg_age": float(state.age.mean()),
        "max_payload_service_age": float(max_payload_service_age),
        "max_payload_debt": float(np.max(np.maximum((1.0 / max(n, 1)) * state.total_payload_choices - state.payload_counts, 0.0)) / max(state.total_payload_choices, 1)),
    }


def make_policies(b_probe: int) -> list[TwoStagePolicy]:
    rules = ["active", "random", "round_robin", "max_aoi"] if b_probe > 0 else ["active"]
    return [build(name) for name in rules]
