"""Whittle-EXACT baseline via per-node belief-MDP value iteration.

This module implements a *true* Whittle index for the probe-then-transmit
restless bandit, in contrast to the closed-form heuristic surrogate in
``whittle_baseline.py``. The point is a FAIR, transparent comparison: the
heuristic Whittle is fast but ignores the value-of-information of a probe;
CAW-VoU is the middle ground (correlation-aware, tractable); Whittle-exact is
the principled-but-expensive reference that must solve a belief-MDP per node.

Formulation (per node, Lagrangian / subsidy relaxation)
-------------------------------------------------------
We follow the standard restless-bandit relaxation (Whittle 1988; Liu & Zhao
2010 for POMDP restless bandits). For a single node the belief about its
greenhouse state is summarised by the AR(1) posterior variance ``sigma2``
(the mean is tracked separately and enters the per-step urgency / VoU). The
node is "active" when probed.

State (per node): the belief uncertainty ``sigma2`` (we discretise it on a
grid). The mean ``mu`` and held estimate ``xh`` enter only through the
instantaneous urgency / value-of-update, which we precompute per node.

Actions: ``probe`` (active) or ``no-probe`` (passive).

Reward: ``-VoU``-style cost. We use the SAME safety-priced cost the simulator
optimises, ``track + lambda * p_vio``, where ``p_vio`` is the empirical
violation probability and grows with ``sigma2``. Probing pays a subsidy
``lam`` (the Lagrange multiplier) and collapses ``sigma2`` toward the metadata
noise floor. Not probing lets ``sigma2`` grow under the AR(1) dynamics.

Transition (Gaussian belief / AR(1)):
    probe   : sigma2 -> sigma_meta^2            (observation collapses belief)
    no-probe: sigma2 -> alpha^2 * sigma2 + s^2  (one AR(1) step of growth),
              saturating at the node's stationary forecast variance.

Whittle index: the subsidy ``lam*`` that makes the node indifferent between
probing and not probing at its CURRENT belief state, i.e. the root of
    Q_probe(s, lam) - Q_noprobe(s, lam) = 0.
We solve the per-node belief-MDP by value iteration for a given ``lam`` and
root-find ``lam*`` with Brent's method.

Honesty note (for Q1 review)
----------------------------
This is genuinely more expensive than CAW-VoU: each node requires a value
iteration (O(|grid| * iters)) inside a 1-D root find (O(brent_iters))
*per scheduling step*. We report the measured runtime; if it is far slower
than CAW-VoU, that is the intended evidence that the exact index is not
real-time on a gateway, which is precisely the gap CAW-VoU closes.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

try:
    from scipy.optimize import brentq
    _HAVE_SCIPY = True
except Exception:  # pragma: no cover
    _HAVE_SCIPY = False

# Make the in-repo package importable when run as a script.
_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from probe_transmit import safety  # noqa: E402
from probe_transmit.channel import predict_success, predict_success_vec  # noqa: E402
from probe_transmit.policies import Policy, SchedulerState, topk  # noqa: E402

from math import erf, sqrt  # noqa: E402


def _empirical_pvio(node_params: dict, mu: float, sigma2: float) -> float:
    """P(state outside [SAFE_MIN, SAFE_MAX]) for belief (mu, sigma2).

    Uses the fitted empirical residual ECDF when available (matching deployed
    CAW-VoU), falling back to a Gaussian tail in standalone unit tests.
    """
    ar_model = node_params.get("ar_model")
    if ar_model is not None:
        val = ar_model.empirical_safety_prob(
            np.array([mu], dtype=float),
            np.array([max(sigma2, 1e-12)], dtype=float),
            safe_min=safety.SAFE_MIN,
            safe_max=safety.SAFE_MAX,
        )
        return float(val[0])
    sd = sqrt(max(sigma2, 1e-12))
    z_lo = (safety.SAFE_MIN - mu) / (sd * sqrt(2.0))
    z_hi = (safety.SAFE_MAX - mu) / (sd * sqrt(2.0))
    cdf_lo = 0.5 * (1.0 + erf(z_lo))
    cdf_hi = 0.5 * (1.0 + erf(z_hi))
    return float(min(max(cdf_lo + (1.0 - cdf_hi), 0.0), 1.0))


# --------------------------------------------------------------------------- #
# Core per-node belief-MDP Whittle index engine.                              #
# --------------------------------------------------------------------------- #
class WhittleExact:
    """Exact Whittle index via per-node belief-MDP value iteration.

    The engine is agnostic to where the per-node parameters come from: the
    simulator-facing :class:`WhittleExactProbe` extracts them from
    :class:`SchedulerState`. This class is self-contained so it can be unit
    tested in isolation (matches the task skeleton API).
    """

    def __init__(self, N: int, B_probe: int, B_payload: int,
                 gamma: float = 0.95, n_grid: int = 20,
                 sigma_meta: float = 0.25, vi_max_iter: int = 60,
                 vi_tol: float = 1e-4, brent_iter: int = 40):
        self.N = int(N)
        self.B_probe = int(B_probe)
        self.B_payload = int(B_payload)
        self.gamma = float(gamma)
        self.n_grid = int(n_grid)
        self.sigma_meta_var = float(sigma_meta) ** 2
        self.vi_max_iter = int(vi_max_iter)
        self.vi_tol = float(vi_tol)
        self.brent_iter = int(brent_iter)
        self.belief_grid = self._discretize_belief(self.n_grid)

    # -- belief grid (discretised posterior variance) ----------------------- #
    def _discretize_belief(self, n_points: int = 20) -> np.ndarray:
        """Default reference belief grid across decades of posterior variance."""
        return np.geomspace(1e-4, 4.0, n_points)

    def _node_grid(self, node_params: dict) -> np.ndarray:
        """Adaptive per-node log-spaced grid spanning posterior uncertainty."""
        innov_var = max(float(node_params["innov_var"]), 1e-9)
        sigma2 = max(float(node_params["sigma2"]), 1e-9)
        var_cap = max(float(node_params["var_cap"]), innov_var * 1.5, 1e-5)
        post_lo = (sigma2 * self.sigma_meta_var) / max(sigma2 + self.sigma_meta_var, 1e-12)
        lo = max(min(innov_var * 0.25, post_lo, sigma2 * 0.5), 1e-6)
        hi = max(var_cap, sigma2 * 1.05, lo * 10.0)
        return np.geomspace(lo, hi, self.n_grid)

    # -- belief dynamics ---------------------------------------------------- #
    def _belief_update(self, sigma2: float, probe: bool,
                       alpha: float, innov_var: float,
                       var_cap: float) -> float:
        """Gaussian/Kalman belief update for one step.

        probe   -> scalar Kalman posterior contraction (always <= prior sigma2).
        no-probe-> one AR(1) variance-growth step, saturating at ``var_cap``.
        """
        if probe:
            return float((sigma2 * self.sigma_meta_var) / max(sigma2 + self.sigma_meta_var, 1e-12))
        nxt = (alpha ** 2) * sigma2 + innov_var
        return float(min(nxt, var_cap))

    @staticmethod
    def _interp_value(V: np.ndarray, grid: np.ndarray, s: float) -> float:
        """Linear interpolation of the value function at belief ``s``."""
        return float(np.interp(s, grid, V))

    # -- instantaneous cost (negative reward) ------------------------------- #
    def _vou_cost(self, node_params: dict, sigma2: float) -> float:
        """Instantaneous expected cost at belief ``sigma2`` for this node.

        cost(sigma2) = track + lambda * p_vio(mu, sigma2) * I(xh safe),
        the SAME safety-priced objective the simulator minimises. ``p_vio``
        rises with ``sigma2`` (a more uncertain belief has a fatter tail across
        the safety threshold), so a stale node accrues more expected cost.
        """
        mu = node_params["mu"]
        track = node_params["track"]
        xh_safe = node_params["xh_safe"]
        lam_safety = node_params["lambda_safety"]
        p_vio = _empirical_pvio(node_params, mu, sigma2)
        return float(track + lam_safety * p_vio * xh_safe)

    @staticmethod
    def _prep_interp(grid: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        targets = np.clip(targets, grid[0], grid[-1])
        hi = np.clip(np.searchsorted(grid, targets, side="right"), 1, len(grid) - 1)
        lo = hi - 1
        denom = np.maximum(grid[hi] - grid[lo], 1e-18)
        w = (targets - grid[lo]) / denom
        return lo, hi, w

    def _prepare_node_mdp(self, node_params: dict) -> dict:
        grid = self._node_grid(node_params)
        alpha = float(node_params["alpha"])
        innov_var = float(node_params["innov_var"])
        var_cap = float(node_params["var_cap"])
        costs = np.array([self._vou_cost(node_params, float(s)) for s in grid], dtype=float)
        sp_targets = np.array([self._belief_update(float(s), True, alpha, innov_var, var_cap) for s in grid])
        sn_targets = np.array([self._belief_update(float(s), False, alpha, innov_var, var_cap) for s in grid])
        ip_lo, ip_hi, wp = self._prep_interp(grid, sp_targets)
        in_lo, in_hi, wn = self._prep_interp(grid, sn_targets)
        s0 = float(node_params["sigma2"])
        c0 = self._vou_cost(node_params, s0)
        s0_p = self._belief_update(s0, True, alpha, innov_var, var_cap)
        s0_n = self._belief_update(s0, False, alpha, innov_var, var_cap)
        return {
            "grid": grid, "costs": costs,
            "ip_lo": ip_lo, "ip_hi": ip_hi, "wp": wp,
            "in_lo": in_lo, "in_hi": in_hi, "wn": wn,
            "c0": c0, "s0_p": s0_p, "s0_n": s0_n,
        }

    # -- per-node belief-MDP value iteration -------------------------------- #
    def _value_iteration_precomp(self, prep: dict, lam: float) -> np.ndarray:
        costs = prep["costs"]
        ip_lo, ip_hi, wp = prep["ip_lo"], prep["ip_hi"], prep["wp"]
        in_lo, in_hi, wn = prep["in_lo"], prep["in_hi"], prep["wn"]
        g = self.gamma
        V = np.zeros_like(costs)
        c_noprobe = costs - lam
        for _ in range(self.vi_max_iter):
            vp = V[ip_lo] + wp * (V[ip_hi] - V[ip_lo])
            vn = V[in_lo] + wn * (V[in_hi] - V[in_lo])
            qp = costs + g * vp
            qn = c_noprobe + g * vn
            V_new = np.minimum(qp, qn)
            if np.max(np.abs(V_new - V)) < self.vi_tol:
                return V_new
            V = V_new
        return V

    def _value_iteration(self, node_params: dict, lam: float):
        prep = self._prepare_node_mdp(node_params)
        V = self._value_iteration_precomp(prep, lam)
        qp = prep["costs"] + self.gamma * (V[prep["ip_lo"]] + prep["wp"] * (V[prep["ip_hi"]] - V[prep["ip_lo"]]))
        qn = (prep["costs"] - lam) + self.gamma * (V[prep["in_lo"]] + prep["wn"] * (V[prep["in_hi"]] - V[prep["in_lo"]]))
        return V, qp, qn

    def _q_diff_at_precomp(self, prep: dict, lam: float) -> float:
        V = self._value_iteration_precomp(prep, lam)
        grid = prep["grid"]
        qp = prep["c0"] + self.gamma * self._interp_value(V, grid, prep["s0_p"])
        qn = (prep["c0"] - lam) + self.gamma * self._interp_value(V, grid, prep["s0_n"])
        return float(qp - qn)

    def _q_diff_at(self, node_params: dict, lam: float) -> float:
        """Q_probe - Q_noprobe at the node's CURRENT belief, for subsidy lam."""
        return self._q_diff_at_precomp(self._prepare_node_mdp(node_params), lam)

    def whittle_index(self, node_id: int, node_params: dict) -> float:
        """Whittle index = subsidy lam* making the node indifferent."""
        prep = self._prepare_node_mdp(node_params)
        lo, hi = -20.0, 20.0
        f = lambda lam: self._q_diff_at_precomp(prep, lam)
        f_lo, f_hi = f(lo), f(hi)
        if f_lo == 0.0:
            return lo
        if f_hi == 0.0:
            return hi
        if np.sign(f_lo) == np.sign(f_hi):
            return hi if abs(f_hi) < abs(f_lo) else lo
        if _HAVE_SCIPY:
            try:
                return float(brentq(f, lo, hi, maxiter=self.brent_iter,
                                    xtol=1e-3, rtol=1e-3))
            except Exception:
                pass
        for _ in range(self.brent_iter):
            mid = 0.5 * (lo + hi)
            fm = f(mid)
            if abs(fm) < 1e-4:
                return float(mid)
            if np.sign(fm) == np.sign(f_lo):
                lo, f_lo = mid, fm
            else:
                hi, f_hi = mid, fm
        return float(0.5 * (lo + hi))

    def indices_from_params(self, node_params_list: list[dict]) -> np.ndarray:
        """Vector of Whittle indices for a list of per-node parameter dicts."""
        return np.array(
            [self.whittle_index(i, p) for i, p in enumerate(node_params_list)],
            dtype=float,
        )

    def select_probe(self, node_params_list: list[dict]) -> np.ndarray:
        """Select top-B_probe nodes by exact Whittle index."""
        idx = self.indices_from_params(node_params_list)
        return np.argsort(idx)[-self.B_probe:][::-1]


# --------------------------------------------------------------------------- #
# Simulator-compatible Whittle-EXACT policy (used for the 3-way comparison).   #
# --------------------------------------------------------------------------- #
def _node_params_from_state(state: SchedulerState, lambda_safety: float,
                            h: int) -> list[dict]:
    """Build per-node belief-MDP parameters from the scheduler state."""
    h_eff = int(h) if int(h) > 0 else max(int(state.age.max()), 1)
    mu, var = state.ar.forecast_stats(state.xh, state.age, h=h_eff)
    var = np.maximum(var, 1e-12)
    track = (mu - state.xh) ** 2 / (safety.RANGE ** 2)
    xh_safe = ((state.xh >= safety.SAFE_MIN) &
               (state.xh <= safety.SAFE_MAX)).astype(float)
    alpha = state.ar.alpha
    sigma = state.ar.sigma
    denom = np.maximum(1.0 - alpha ** 2, 1e-3)
    var_cap = np.maximum(np.minimum(sigma ** 2 / denom, 10.0), var * 1.1)
    params = []
    for i in range(state.n):
        params.append({
            "mu": float(mu[i]),
            "sigma2": float(var[i]),
            "track": float(track[i]),
            "xh_safe": float(xh_safe[i]),
            "lambda_safety": float(lambda_safety),
            "alpha": float(alpha[i]),
            "innov_var": float(sigma[i] ** 2),
            "var_cap": float(max(var_cap[i], var[i] * 1.1, 1e-5)),
            "ar_model": state.ar,
        })
    return params


class WhittleExactProbe(Policy):
    """Probe stage: activate top-B_probe nodes by EXACT Whittle index."""

    name = "whittle_exact_probe"

    def __init__(self, lambda_safety: float = 6.0, h: int = 0,
                 gamma: float = 0.95, n_grid: int = 20,
                 sigma_meta: float = 0.25, vi_max_iter: int = 60):
        self.lambda_safety = float(lambda_safety)
        self.h = int(h)
        self.gamma = float(gamma)
        self.n_grid = int(n_grid)
        self.sigma_meta = float(sigma_meta)
        self.vi_max_iter = int(vi_max_iter)
        self._engine = None

    def _ensure_engine(self, state: SchedulerState) -> WhittleExact:
        if self._engine is None or self._engine.N != state.n:
            self._engine = WhittleExact(
                N=state.n, B_probe=state.b_probe, B_payload=state.b_payload,
                gamma=self.gamma, n_grid=self.n_grid,
                sigma_meta=self.sigma_meta, vi_max_iter=self.vi_max_iter,
            )
        return self._engine

    def select_probe(self, state: SchedulerState) -> np.ndarray:
        engine = self._ensure_engine(state)
        params = _node_params_from_state(state, self.lambda_safety, self.h)
        idx = engine.indices_from_params(params)
        p_succ = np.clip(predict_success_vec(state.pi_bad, state.channel), 0.25, 1.0)
        return topk(p_succ * idx, min(state.b_probe, state.n), tie_breaker=state.probe_service_age)


class WhittleExactPayload:
    """Payload stage ranked by exact belief-MDP Whittle index."""

    name = "whittle_exact_payload"

    def __init__(self, lambda_safety: float = 6.0, h: int = 0,
                 gamma: float = 0.95, n_grid: int = 20,
                 sigma_meta: float = 0.25, vi_max_iter: int = 60):
        self._probe = WhittleExactProbe(lambda_safety, h, gamma, n_grid,
                                        sigma_meta, vi_max_iter)

    def select(self, state: SchedulerState, probe_set: np.ndarray,
               metadata: np.ndarray, mask: np.ndarray) -> np.ndarray:
        engine = self._probe._ensure_engine(state)
        params = _node_params_from_state(state, self._probe.lambda_safety,
                                         self._probe.h)
        sm2 = float(self._probe.sigma_meta ** 2)
        for i in range(state.n):
            if mask[i]:
                s2 = params[i]["sigma2"]
                params[i]["mu"] = float(metadata[i])
                params[i]["sigma2"] = float((s2 * sm2) / max(s2 + sm2, 1e-12))
                params[i]["track"] = float(
                    (metadata[i] - state.xh[i]) ** 2 / (safety.RANGE ** 2))
        idx = engine.indices_from_params(params)
        return topk(idx, min(state.b_payload, state.n), tie_breaker=state.payload_service_age)


# --------------------------------------------------------------------------- #
# Self-contained smoke test.                                                   #
# --------------------------------------------------------------------------- #
def _smoke() -> int:
    print("== Whittle-EXACT smoke test ==")
    eng = WhittleExact(N=4, B_probe=2, B_payload=2, n_grid=15, vi_max_iter=40)
    # Two stale/uncertain near-threshold nodes vs two fresh safe nodes.
    base = dict(track=0.0, xh_safe=1.0, lambda_safety=6.0,
                alpha=0.9, innov_var=0.3, var_cap=3.0)
    params = [
        {**base, "mu": 31.5, "sigma2": 2.5},   # near upper threshold, uncertain
        {**base, "mu": 31.0, "sigma2": 2.0},   # near threshold, uncertain
        {**base, "mu": 25.0, "sigma2": 0.1},   # mid-band, fresh
        {**base, "mu": 24.5, "sigma2": 0.1},   # mid-band, fresh
    ]
    idx = eng.indices_from_params(params)
    print("Whittle indices:", np.round(idx, 4))
    sel = sorted(eng.select_probe(params).tolist())
    print("selected probes:", sel)
    ok = set(sel) == {0, 1}
    print("PASS: prioritises near-threshold uncertain nodes." if ok
          else f"NOTE: selected {sel} (expected {{0,1}}).")
    print("== smoke done ==")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(_smoke())
