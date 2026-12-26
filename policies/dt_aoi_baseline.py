"""Drift-Aware Age-of-Information (Drift-AoI) baseline for probe-then-transmit.

This baseline adapts edge-state synchronization scheduling (Guo et al.,
"Age-of-Information and Energy Optimization in Digital Twin Edge Networks,"
Proc. IEEE GLOBECOM, 2024, pp. 3194-3200). The gateway maintains a per-sensor
AR(1) predictive replica ``xh_i`` and prioritizes sensors that are **stale and
have drifted**, weighted by channel quality so scarce slots target links likely
to succeed.

Drift-AoI index (channel-aware AoI and forecast drift, *no* threshold term):

    DriftAoI_i = p_succ_i * age_i * (1 + kappa * drift_i)

where
  - ``age_i``    : Age-of-Information of replica i (steps since last sync).
  - ``drift_i``  : |mu_i - xh_i| / RANGE, normalized expected divergence between
                   the replica and the AR(1) forecast.
  - ``p_succ_i`` : predictive channel-success probability (same per-arm belief
                   filter used by CAW-VoU).
  - ``kappa``    : weight on drift relative to pure age (default 1.0).

This rule is **threshold-agnostic** and serves as the strongest freshness-and-
fidelity baseline without CAW-VoU's threshold-aware VoU term, isolating the
contribution of the threshold-exit term.

Two variants (runtime labels ``DT+AoI`` and ``DT+AoI+debt`` kept for CSV parity)
--------------------------------------------------------------------------------
1. ``greedy`` (``Drift-AoI``)     : pure channel-aware AoI-drift ranking.
2. ``debt``   (``Drift-AoI+debt``): adds the same w_debt=0.05 fairness floor used
                                    by CAW-VoU so quiet sensors are not starved.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from probe_transmit import safety  # noqa: E402
from probe_transmit.policies import (  # noqa: E402
    Policy,
    SchedulerState,
    TwoStagePolicy,
    predict_success_vec,
    service_debt,
    topk,
)

_KAPPA = 1.0


def _twin_score(state: SchedulerState, h: int) -> np.ndarray:
    """Channel-aware twin-AoI index (no threshold term)."""
    mu, _ = state.ar.forecast_stats(state.xh, state.age, h=h)
    drift = np.abs(mu - state.xh) / safety.RANGE
    age = state.age.astype(float)
    p_succ = np.clip(predict_success_vec(state.pi_bad, state.channel), 0.25, 1.0)
    return p_succ * age * (1.0 + _KAPPA * drift)


class DTAoIProbe(Policy):
    """Probe stage: top-B by channel-aware twin Age-of-Information."""

    name = "dt_aoi_probe"

    def __init__(self, variant: str = "greedy", w_debt: float = 0.05, h: int = 4):
        assert variant in {"greedy", "debt"}
        self.variant = variant
        self.w_debt = float(w_debt)
        self.h = int(h)

    def select_probe(self, state: SchedulerState) -> np.ndarray:
        b = min(state.b_probe, state.n)
        if b <= 0:
            return np.empty(0, dtype=int)
        score = _twin_score(state, self.h)
        if self.variant == "debt":
            debt = service_debt(
                state.probe_counts, state.total_probe_choices,
                state.probe_target_share(),
            )
            score = score + self.w_debt * debt * (float(np.max(score)) + 1e-9)
        return topk(score, b)


class DTAoIPayload:
    """Payload stage: sync the twins with the largest revealed divergence + AoI."""

    name = "dt_aoi_payload"

    def __init__(self, variant: str = "greedy", w_debt: float = 0.05, h: int = 4):
        assert variant in {"greedy", "debt"}
        self.variant = variant
        self.w_debt = float(w_debt)
        self.h = int(h)

    def select(self, state: SchedulerState, probe_set: np.ndarray,
               metadata: np.ndarray, mask: np.ndarray) -> np.ndarray:
        b = min(state.b_payload, state.n)
        if b <= 0:
            return np.empty(0, dtype=int)
        mu, _ = state.ar.forecast_stats(state.xh, state.age, h=self.h)
        age = state.age.astype(float)
        # For probed twins, use the revealed metadata to measure true drift;
        # for unprobed twins fall back to the forecast drift.
        drift = np.where(
            mask,
            np.abs(metadata - state.xh) / safety.RANGE,
            np.abs(mu - state.xh) / safety.RANGE,
        )
        score = age * (1.0 + _KAPPA * drift)
        if self.variant == "debt":
            debt = service_debt(
                state.payload_counts, state.total_payload_choices,
                state.payload_target_share(),
            )
            score = score + self.w_debt * debt * (float(np.max(score)) + 1e-9)
        return topk(score, b)


def make_dt_aoi_policy(variant: str = "greedy", w_debt: float = 0.05) -> TwoStagePolicy:
    label = {"greedy": "DT+AoI", "debt": "DT+AoI+debt"}[variant]
    return TwoStagePolicy(
        name=label,
        probe_policy=DTAoIProbe(variant=variant, w_debt=w_debt),
        payload_policy=DTAoIPayload(variant=variant, w_debt=w_debt),
    )
