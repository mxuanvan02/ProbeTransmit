"""
Reproducible CAW-VoU Simulator and Baselines
============================================
Implements Algorithm 1 (Unified CAW-VoU) and causal baselines matching
"Threshold-Aware Probe-Then-Transmit Scheduling for Threshold-Critical IoT Monitoring".

All experiments use explicit deterministic NumPy Generator seeds and export
machine-readable CSV/JSON logs for full reproducibility.
"""

from __future__ import annotations
import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np


# ---------------------------------------------------------------------------
# Statistical utilities (pure NumPy / stdlib, no SciPy dependency)
# ---------------------------------------------------------------------------

def norm_cdf(x: np.ndarray) -> np.ndarray:
    """Standard normal CDF via math.erf (vectorized)."""
    v_erf = np.vectorize(math.erf, otypes=[np.float64])
    return 0.5 * (1.0 + v_erf(x / math.sqrt(2.0)))


def t_ci_95(samples: np.ndarray) -> Tuple[float, float]:
    """Return (mean, half-width of nominal 95% t-CI)."""
    arr = np.asarray(samples, dtype=np.float64)
    n = len(arr)
    mean = float(np.mean(arr))
    if n < 2:
        return mean, 0.0
    sd = float(np.std(arr, ddof=1))
    # Accurate t_{0.975, n-1} for common n, with Cornish-Fisher approx otherwise
    t_table = {
        5: 2.5706, 9: 2.2622, 19: 2.0930, 29: 2.0452,
        49: 2.0096, 99: 1.9842,
    }
    df = n - 1
    if df in t_table:
        t_crit = t_table[df]
    else:
        z = 1.959963984540054
        t_crit = z + (z**3 + z) / (4 * df) + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * df**2)
    return mean, t_crit * sd / math.sqrt(n)


def bootstrap_ci_95(samples: np.ndarray, n_boot: int = 2000, seed: int = 42) -> Tuple[float, float, float]:
    """Return (mean, lo, hi) percentile 95% bootstrap CI."""
    arr = np.asarray(samples, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(np.mean(arr)), float(lo), float(hi)


def circular_moving_block_bootstrap_ci_95(
    samples: np.ndarray,
    block_len: int,
    n_boot: int = 4000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Return (mean, lo, hi) 95% percentile circular moving-block bootstrap CI."""
    arr = np.asarray(samples, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return 0.0, 0.0, 0.0
    bl = max(1, min(int(block_len), n))
    rng = np.random.default_rng(seed)
    n_blocks = int(math.ceil(n / bl))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    offsets = np.arange(bl, dtype=np.int64)[None, None, :]
    idx = (starts[:, :, None] + offsets) % n
    idx = idx.reshape(n_boot, -1)[:, :n]
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(np.mean(arr)), float(lo), float(hi)


def wilcoxon_signed_rank(x: np.ndarray, y: np.ndarray) -> Tuple[float, int, int]:
    """
    Two-sided paired Wilcoxon signed-rank test (zero differences dropped,
    tie-corrected normal approximation with continuity correction).
    Returns (p_value, wins_for_x, losses_for_x) where x < y is a win for x.
    """
    diff = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    wins = int(np.sum(diff < -1e-15))
    losses = int(np.sum(diff > 1e-15))
    nz = diff[np.abs(diff) > 1e-15]
    n = len(nz)
    if n == 0:
        return 1.0, wins, losses
    abs_d = np.abs(nz)
    order = np.argsort(abs_d)
    sorted_abs = abs_d[order]
    ranks = np.empty(n, dtype=np.float64)
    tie_corr = 0.0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_abs[j + 1] == sorted_abs[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i:j + 1]] = avg_rank
        t_cnt = j - i + 1
        if t_cnt > 1:
            tie_corr += t_cnt * (t_cnt**2 - 1)
        i = j + 1
    w_pos = float(np.sum(ranks[nz > 0]))
    w_neg = float(np.sum(ranks[nz < 0]))
    w = min(w_pos, w_neg)
    mu = n * (n + 1) / 4.0
    var = (n * (n + 1) * (2 * n + 1) - 0.5 * tie_corr) / 24.0
    if var <= 0:
        return 1.0, wins, losses
    z = (abs(w - mu) - 0.5) / math.sqrt(var)
    z = max(z, 0.0)
    p = math.erfc(z / math.sqrt(2.0))
    return float(min(max(p, 0.0), 1.0)), wins, losses


def holm_adjust(p_values: List[float]) -> List[float]:
    """Holm-Bonferroni step-down adjusted p-values."""
    m = len(p_values)
    order = np.argsort(p_values)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = p_values[idx] * (m - rank)
        running_max = max(running_max, val)
        adj[idx] = min(running_max, 1.0)
    return adj.tolist()


# ---------------------------------------------------------------------------
# Configuration matching Table 1 of the manuscript
# ---------------------------------------------------------------------------

@dataclass
class SimConfig:
    N: int = 30
    B_pr: int = 4
    B_pay: int = 4
    T: int = 240
    S_min: float = 18.0
    S_max: float = 32.0
    lambda_safety: float = 6.0
    c_grace: float = 2.0
    w_debt_pr: float = 0.05
    w_debt_pay: float = 1.0
    G_max: float = 1.0
    nu: float = 3.0
    p_min: float = 0.25
    h_ecdf: int = 4
    sigma_meta: float = 0.25
    # Gilbert-Elliott channel
    p_gb: float = 0.12
    p_bg: float = 0.20
    p_ok_G: float = 0.97
    p_ok_B: float = 0.30
    q_pr: float = 0.0
    # Quadrature nodes/weights (Section IV-D)
    quad_probs: Tuple[float, ...] = (0.01, 0.05, 0.20, 0.50, 0.80, 0.95, 0.99)
    quad_weights: Tuple[float, ...] = (0.03, 0.095, 0.225, 0.30, 0.225, 0.095, 0.03)

    @property
    def delta_S(self) -> float:
        return self.S_max - self.S_min

    @property
    def pi_B(self) -> float:
        return self.p_gb / (self.p_gb + self.p_bg)


# ---------------------------------------------------------------------------
# Offline AR(1) and multi-horizon ECDF fitting
# ---------------------------------------------------------------------------

@dataclass
class FittedModel:
    alpha: np.ndarray          # (N,)
    beta: np.ndarray           # (N,)
    sigma_w: np.ndarray        # (N,)
    ecdfs: List[np.ndarray]    # list of h sorted 1D arrays (for k=1..h)
    quad_z: np.ndarray         # (Q,) quantiles from ecdfs[-1]


def fit_ar1_and_ecdf(X_train: np.ndarray, cfg: SimConfig) -> FittedModel:
    """
    Fit per-sensor AR(1) (OLS) and pooled k-step standardized residual ECDFs
    strictly on X_train of shape (T_train, N).
    """
    T_tr, N = X_train.shape
    alpha = np.empty(N, dtype=np.float64)
    beta = np.empty(N, dtype=np.float64)
    sigma_w = np.empty(N, dtype=np.float64)

    for i in range(N):
        x_prev = X_train[:-1, i]
        x_next = X_train[1:, i]
        mx = np.mean(x_prev)
        my = np.mean(x_next)
        denom = np.sum((x_prev - mx) ** 2)
        a = float(np.sum((x_prev - mx) * (x_next - my)) / denom) if denom > 1e-12 else 0.95
        a = float(np.clip(a, 0.0, 0.999))
        b = float(my - a * mx)
        res = x_next - (a * x_prev + b)
        sw = float(np.std(res, ddof=1)) if len(res) > 1 else 0.1
        alpha[i] = a
        beta[i] = b
        sigma_w[i] = max(sw, 1e-4)

    ecdfs: List[np.ndarray] = []
    for k in range(1, cfg.h_ecdf + 1):
        # k-step forecast mean from X_train[:-k]
        # mu^(k)(t) = alpha^k * X(t-k) + beta * sum_{r=0}^{k-1} alpha^r
        a_pow = alpha ** k
        geom = np.ones(N, dtype=np.float64)
        geom_sq = np.ones(N, dtype=np.float64)
        for r in range(1, k):
            geom += alpha ** r
            geom_sq += alpha ** (2 * r)
        mu_k = X_train[:-k, :] * a_pow[None, :] + (beta * geom)[None, :]
        sig_k = sigma_w * np.sqrt(geom_sq) + 1e-9
        z_k = (X_train[k:, :] - mu_k) / sig_k[None, :]
        z_sorted = np.sort(z_k.ravel())
        ecdfs.append(z_sorted)

    quad_z = np.quantile(ecdfs[-1], cfg.quad_probs)
    return FittedModel(alpha=alpha, beta=beta, sigma_w=sigma_w, ecdfs=ecdfs, quad_z=quad_z)


# ---------------------------------------------------------------------------
# ECDF & VoU primitives
# ---------------------------------------------------------------------------

def ecdf_pvio_vec(mu: np.ndarray, sig2: np.ndarray, k_idx: np.ndarray,
                  ecdfs: List[np.ndarray], S_min: float, S_max: float) -> np.ndarray:
    """Vectorized multi-horizon ECDF exit probability (Eq. 19)."""
    sigma = np.sqrt(np.maximum(sig2, 0.0))
    out = np.empty_like(mu, dtype=np.float64)
    small = sigma <= 1e-9
    if np.any(small):
        out[small] = ((mu[small] < S_min) | (mu[small] > S_max)).astype(np.float64)
    big = ~small
    if np.any(big):
        z_min = (S_min - mu[big]) / sigma[big]
        z_max = (S_max - mu[big]) / sigma[big]
        k_big = k_idx[big]
        res_big = np.empty(np.sum(big), dtype=np.float64)
        for k_val in range(1, len(ecdfs) + 1):
            mask = k_big == k_val
            if not np.any(mask):
                continue
            arr = ecdfs[k_val - 1]
            m = float(len(arr))
            # F(z_min^-) = count(z_j < z_min) / m -> side='left'
            f_left = np.searchsorted(arr, z_min[mask], side="left") / m
            # 1 - F(z_max) = count(z_j > z_max) / m -> 1 - side='right'/m
            f_right = 1.0 - np.searchsorted(arr, z_max[mask], side="right") / m
            res_big[mask] = np.clip(f_left + f_right, 0.0, 1.0)
        out[big] = res_big
    return out


def ecdf_pvio_fixed_k(mu: np.ndarray, sig2: np.ndarray, arr: np.ndarray,
                      S_min: float, S_max: float) -> np.ndarray:
    """Vectorized ECDF exit probability for a single fixed ECDF array (shape arbitrary)."""
    sigma = np.sqrt(np.maximum(sig2, 0.0))
    out = np.empty_like(mu, dtype=np.float64)
    small = sigma <= 1e-9
    if np.any(small):
        out[small] = ((mu[small] < S_min) | (mu[small] > S_max)).astype(np.float64)
    big = ~small
    if np.any(big):
        z_min = (S_min - mu[big]) / sigma[big]
        z_max = (S_max - mu[big]) / sigma[big]
        m = float(len(arr))
        f_left = np.searchsorted(arr, z_min, side="left") / m
        f_right = 1.0 - np.searchsorted(arr, z_max, side="right") / m
        out[big] = np.clip(f_left + f_right, 0.0, 1.0)
    return out


def student_t_irls_vec(mu_prior: np.ndarray, sig2_prior: np.ndarray,
                       m_obs: np.ndarray, sigma_meta: float, nu: float) -> Tuple[np.ndarray, np.ndarray]:
    """2-iteration Student-t IRLS fusion (Eqs. 24-25)."""
    if sigma_meta <= 0.0:
        return m_obs.copy(), np.zeros_like(sig2_prior)
    s2_meta = sigma_meta ** 2
    v0 = np.maximum(sig2_prior, 1e-12)
    diff2 = (m_obs - mu_prior) ** 2
    v_eff = v0
    for _ in range(2):
        xi = (nu + 1.0) / (nu + diff2 / (v_eff + s2_meta))
        v_eff = np.maximum(v0 / np.maximum(xi, 1e-4), v0)
    K = v_eff / (v_eff + s2_meta)
    mu_post = mu_prior + K * (m_obs - mu_prior)
    sig2_post = (1.0 - K) * v_eff
    return mu_post, sig2_post


def top_b_with_age_tiebreak(scores: np.ndarray, ages: np.ndarray, B: int) -> np.ndarray:
    """
    Deterministic top-B selection: descending score, ties broken by larger age,
    then lower sensor index.
    """
    if B <= 0:
        return np.empty(0, dtype=np.int64)
    N = len(scores)
    if B >= N:
        return np.arange(N, dtype=np.int64)
    # lexsort sorts by last key first -> primary key = -scores, secondary = -ages, tertiary = idx
    idx = np.arange(N, dtype=np.int64)
    order = np.lexsort((idx, -ages, -scores))
    return order[:B]


# ---------------------------------------------------------------------------
# Core simulation runner for CAW-VoU and causal baselines
# ---------------------------------------------------------------------------

def evaluate_physical_episodes(
    X_true: np.ndarray,
    delivered_mat: np.ndarray,
    held_unsafe_pre: np.ndarray,
    S_min: float,
    S_max: float,
    warmup_slots: int = 0,
) -> List[Dict[str, object]]:
    """
    Evaluate maximal physical out-of-band episodes with observed onset.

    An episode starts at slot t >= max(1, warmup_slots) when sensor i is inside
    [S_min, S_max] at t - 1 and outside at t (episodes already underway at
    t = warmup_slots are excluded as left-censored). Detection occurs at the
    first successful exact payload delivery during [onset, end]; delivery on the
    onset slot yields delay 0. Undetected episodes that return inside the safe
    band before T - 1 are labeled 'undetected_return'; undetected episodes still
    open at t = T - 1 are labeled 'censored'. Episodes beginning when the held
    record is already unsafe remain in the fixed physical denominator and are
    flagged via 'held_unsafe_at_onset'.
    """
    T, N = X_true.shape
    unsafe = (X_true < S_min) | (X_true > S_max)
    events: List[Dict[str, object]] = []
    start_t = max(0, int(warmup_slots))
    for i in range(N):
        t = start_t
        while t < T:
            if not unsafe[t, i]:
                t += 1
                continue
            onset = t
            while t < T and unsafe[t, i]:
                t += 1
            end = t - 1
            # Exclude left-censored episodes already underway at evaluation start
            if onset == start_t and (start_t == 0 or unsafe[start_t - 1, i]):
                continue
            del_rel = np.where(delivered_mat[onset : end + 1, i])[0]
            if len(del_rel) > 0:
                outcome = "detected"
                delay: Optional[int] = int(del_rel[0])
            elif end == T - 1:
                outcome = "censored"
                delay = None
            else:
                outcome = "undetected_return"
                delay = None
            events.append({
                "sensor": int(i),
                "onset_slot": int(onset),
                "end_slot": int(end),
                "outcome": outcome,
                "delay": delay,
                "held_unsafe_at_onset": bool(held_unsafe_pre[onset, i]),
            })
    return events


@dataclass
class RunMetrics:
    mean_loss: float
    rmse: float
    missed_vio_pct: float
    max_overshoot: float
    max_phys_age: int
    max_sel_gap_pay: int
    max_sel_gap_pr: int
    det_delay_mean: float
    det_delay_p95: float
    det_delay_max: int
    n_excursions: int
    slot_times_ms: Optional[np.ndarray] = None
    component_times_ms: Optional[Dict[str, float]] = None
    physical_episodes: Optional[List[Dict[str, object]]] = None


def simulate_window(
    X_true: np.ndarray,
    model: FittedModel,
    cfg: SimConfig,
    policy: str = "CAW-VoU",
    seed: int = 0,
    state_dep_drop: float = 0.0,
    profile_components: bool = False,
    warmup_slots: int = 0,
    record_episodes: bool = False,
) -> RunMetrics:
    """
    Simulate one T-slot window of shape (T, N) under the specified policy.

    Policies supported:
      - "CAW-VoU": canonical Algorithm 1 (grace debt c=2, w_pay=1.0, w_pr=0.05)
      - "CAW-VoU-nodebt": Algorithm 1 with w_debt_pay = w_debt_pr = 0
      - "CAW-VoU-c0": Algorithm 1 with c_grace = 0
      - "MaxWeight-VoU": age-weighted VoU without persistent Student-t / VoI
      - "MaxAoI": Stage-1 MaxAoI probing + baseline Stage-2 VoU
      - "AoII-belief": belief-based AoII probing + baseline Stage-2
      - "VoU-nodebt": Stage-1 prior VoU + Stage-2 VoU without persistent belief/debt
    """
    T, N = X_true.shape
    rng = np.random.default_rng(seed)

    B_pr = cfg.B_pr
    B_pay = cfg.B_pay
    S_min, S_max = cfg.S_min, cfg.S_max
    dS = cfg.delta_S
    dS2 = dS * dS

    # Pre-generate paired Gilbert-Elliott channel states, probe noise, and uniform draws
    # so all policies see identical channel/noise realizations for the same seed!
    ch_bad = np.zeros((T, N), dtype=bool)
    ch_bad[0] = rng.random(N) < cfg.pi_B
    u_trans = rng.random((T, N))
    for t in range(1, T):
        stay_bad = ch_bad[t - 1] & (u_trans[t] >= cfg.p_bg)
        go_bad = (~ch_bad[t - 1]) & (u_trans[t] < cfg.p_gb)
        ch_bad[t] = stay_bad | go_bad

    u_pay_ok = rng.random((T, N))
    u_pr_ok = rng.random((T, N))
    eta_meta = rng.normal(0.0, cfg.sigma_meta, size=(T, N))

    # Policy-specific debt parameters
    if policy == "CAW-VoU-nodebt":
        w_pay, w_pr, c_gr = 0.0, 0.0, cfg.c_grace
    elif policy == "CAW-VoU-c0":
        w_pay, w_pr, c_gr = cfg.w_debt_pay, cfg.w_debt_pr, 0.0
    else:
        w_pay, w_pr, c_gr = cfg.w_debt_pay, cfg.w_debt_pr, cfg.c_grace

    tau0_pr = int(math.floor(c_gr * N / B_pr)) if B_pr > 0 else 0
    tau0_pay = int(math.floor(c_gr * N / B_pay)) if B_pay > 0 else 0
    quad_w = np.asarray(cfg.quad_weights, dtype=np.float64)
    quad_z = model.quad_z
    Q = len(quad_z)

    # Initial state at t=0
    X_rep = X_true[0].copy()
    mu = X_true[0].copy()
    sig2 = np.zeros(N, dtype=np.float64)
    a_phys = np.zeros(N, dtype=np.int64)
    a_pr = np.zeros(N, dtype=np.int64)
    a_pay = np.zeros(N, dtype=np.int64)
    p_hat_B = np.full(N, cfg.pi_B, dtype=np.float64)

    # Metrics accumulators
    total_loss = 0.0
    total_sq_err = 0.0
    total_missed = 0
    max_over = 0.0
    max_phys_age = 0
    max_sel_gap_pay = 0
    max_sel_gap_pr = 0

    # Excursion detection delay tracking:
    # When sensor i exits [S_min, S_max] while X_rep is safe, record onset slot.
    # Delay ends when delivered (o_i=1) or when sensor returns inside band.
    in_undetected_exc = np.zeros(N, dtype=bool)
    exc_start = np.zeros(N, dtype=np.int64)
    det_delays: List[int] = []
    delivered_mat = np.zeros((T, N), dtype=bool) if record_episodes else None
    held_unsafe_pre = np.zeros((T, N), dtype=bool) if record_episodes else None

    slot_times = np.empty(T, dtype=np.float64) if profile_components else None
    comp_acc = {
        "ch_prior": 0.0,
        "ar1_belief": 0.0,
        "debt": 0.0,
        "stage1_voi": 0.0,
        "stage1_sort": 0.0,
        "irls_fusion": 0.0,
        "stage2_vou_sort": 0.0,
        "ch_post": 0.0,
    }

    is_caw = policy.startswith("CAW-VoU")

    for t in range(T):
        t_slot_0 = time.perf_counter()
        if record_episodes:
            held_unsafe_pre[t] = (X_rep < S_min) | (X_rep > S_max)

        # 1. Channel prior update
        t0 = time.perf_counter() if profile_components else 0.0
        p_bar_B = p_hat_B * (1.0 - cfg.p_bg) + (1.0 - p_hat_B) * cfg.p_gb
        p_succ = np.maximum(cfg.p_min, p_bar_B * cfg.p_ok_B + (1.0 - p_bar_B) * cfg.p_ok_G)
        if B_pr > 0:
            a_pr += 1
        a_pay += 1
        if t >= warmup_slots:
            if B_pr > 0:
                max_sel_gap_pr = max(max_sel_gap_pr, int(np.max(a_pr)))
            max_sel_gap_pay = max(max_sel_gap_pay, int(np.max(a_pay)))
        if profile_components and t >= warmup_slots:
            comp_acc["ch_prior"] += (time.perf_counter() - t0) * 1e3

        # 2. Prior state belief propagation
        t0 = time.perf_counter() if profile_components else 0.0
        if is_caw:
            mu_minus = model.alpha * mu + model.beta
            sig2_minus = (model.alpha ** 2) * sig2 + (model.sigma_w ** 2)
        else:
            # Non-persistent baselines propagate from held X_rep using payload age
            age_eff = np.maximum(a_phys, 1)
            a_pow = model.alpha ** age_eff
            # sum_{r=0}^{age-1} alpha^r = (1 - alpha^age)/(1 - alpha)
            denom1 = np.maximum(1.0 - model.alpha, 1e-6)
            denom2 = np.maximum(1.0 - model.alpha ** 2, 1e-6)
            mu_minus = a_pow * X_rep + model.beta * (1.0 - a_pow) / denom1
            sig2_minus = (model.sigma_w ** 2) * (1.0 - model.alpha ** (2 * age_eff)) / denom2
        k_minus = np.clip(np.maximum(a_phys, 1), 1, cfg.h_ecdf)
        if profile_components and t >= warmup_slots:
            comp_acc["ar1_belief"] += (time.perf_counter() - t0) * 1e3

        # 3. Grace-period debt
        t0 = time.perf_counter() if profile_components else 0.0
        D_pr = np.maximum(a_pr - tau0_pr, 0) * (B_pr / N) if B_pr > 0 else np.zeros(N)
        D_pay = np.maximum(a_pay - tau0_pay, 0) * (B_pay / N) if B_pay > 0 else np.zeros(N)
        if profile_components and t >= warmup_slots:
            comp_acc["debt"] += (time.perf_counter() - t0) * 1e3

        safe_ind = ((X_rep >= S_min) & (X_rep <= S_max)).astype(np.float64)

        # 4. Stage 1: Probing selection
        t0 = time.perf_counter() if profile_components else 0.0
        if B_pr <= 0:
            P_set = np.empty(0, dtype=np.int64)
        else:
            if is_caw:
                track_gap_prior = np.minimum(((mu_minus - X_rep) ** 2) / dS2, cfg.G_max)
                pvio_prior = ecdf_pvio_vec(mu_minus, sig2_minus, k_minus, model.ecdfs, S_min, S_max)
                vou_prior = track_gap_prior + cfg.lambda_safety * pvio_prior * safe_ind
                if 1 <= B_pay < N:
                    S_prior = p_succ * vou_prior + w_pay * D_pay
                    # B_pay-th largest score
                    theta = float(np.partition(S_prior, N - B_pay)[N - B_pay])
                    # Vectorized Q-point quadrature over (N, Q)
                    sig_minus = np.sqrt(np.maximum(sig2_minus, 0.0))
                    m_cand = mu_minus[:, None] + sig_minus[:, None] * quad_z[None, :]
                    mu_q, sig2_q = student_t_irls_vec(
                        mu_minus[:, None], sig2_minus[:, None], m_cand, cfg.sigma_meta, cfg.nu
                    )
                    tg_q = np.minimum(((mu_q - X_rep[:, None]) ** 2) / dS2, cfg.G_max)
                    pvio_q = ecdf_pvio_fixed_k(mu_q, sig2_q, model.ecdfs[0], S_min, S_max)
                    vou_q = tg_q + cfg.lambda_safety * pvio_q * safe_ind[:, None]
                    S_post_q = p_succ[:, None] * vou_q + (w_pay * D_pay)[:, None]
                    exp_excess = np.sum(quad_w[None, :] * np.maximum(S_post_q - theta, 0.0), axis=1)
                    voi = np.maximum(exp_excess - np.maximum(S_prior - theta, 0.0), 0.0)
                else:
                    voi = p_succ * vou_prior
                idx_pr = voi + w_pr * D_pr
            elif policy == "MaxAoI":
                idx_pr = a_phys.astype(np.float64)
            elif policy == "AoII-belief":
                pvio_prior = ecdf_pvio_vec(mu_minus, sig2_minus, k_minus, model.ecdfs, S_min, S_max)
                idx_pr = a_phys * np.maximum(pvio_prior, 0.05)
            elif policy == "MaxWeight-VoU":
                track_gap_prior = np.minimum(((mu_minus - X_rep) ** 2) / dS2, cfg.G_max)
                pvio_prior = ecdf_pvio_vec(mu_minus, sig2_minus, k_minus, model.ecdfs, S_min, S_max)
                vou_prior = track_gap_prior + cfg.lambda_safety * pvio_prior * safe_ind
                idx_pr = p_succ * vou_prior * np.maximum(a_phys, 1)
            else:  # VoU-nodebt
                track_gap_prior = np.minimum(((mu_minus - X_rep) ** 2) / dS2, cfg.G_max)
                pvio_prior = ecdf_pvio_vec(mu_minus, sig2_minus, k_minus, model.ecdfs, S_min, S_max)
                idx_pr = p_succ * (track_gap_prior + cfg.lambda_safety * pvio_prior * safe_ind)

            if profile_components and t >= warmup_slots:
                comp_acc["stage1_voi"] += (time.perf_counter() - t0) * 1e3
            t0 = time.perf_counter() if profile_components else 0.0
            P_set = top_b_with_age_tiebreak(idx_pr, a_pr, B_pr)
            if profile_components and t >= warmup_slots:
                comp_acc["stage1_sort"] += (time.perf_counter() - t0) * 1e3

        # 5. Stage 1 reception & Student-t IRLS fusion
        t0 = time.perf_counter() if profile_components else 0.0
        mu_plus = mu_minus.copy()
        sig2_plus = sig2_minus.copy()
        k_plus = k_minus.copy()

        if len(P_set) > 0:
            # Check probe erasures
            pr_recv = u_pr_ok[t, P_set] >= cfg.q_pr
            recv_ids = P_set[pr_recv]
            if len(recv_ids) > 0:
                m_obs = X_true[t, recv_ids] + eta_meta[t, recv_ids]
                if is_caw:
                    mp, sp2 = student_t_irls_vec(
                        mu_minus[recv_ids], sig2_minus[recv_ids], m_obs, cfg.sigma_meta, cfg.nu
                    )
                    mu_plus[recv_ids] = mp
                    sig2_plus[recv_ids] = sp2
                else:
                    # Simple direct/Kalman fusion for baseline Stage 2
                    s2m = cfg.sigma_meta ** 2
                    K = sig2_minus[recv_ids] / (sig2_minus[recv_ids] + s2m + 1e-12)
                    mu_plus[recv_ids] = mu_minus[recv_ids] + K * (m_obs - mu_minus[recv_ids])
                    sig2_plus[recv_ids] = (1.0 - K) * sig2_minus[recv_ids]
                k_plus[recv_ids] = 1
        if profile_components and t >= warmup_slots:
            comp_acc["irls_fusion"] += (time.perf_counter() - t0) * 1e3

        # 6. Stage 2: Payload index & selection
        t0 = time.perf_counter() if profile_components else 0.0
        track_gap_post = np.minimum(((mu_plus - X_rep) ** 2) / dS2, cfg.G_max)
        pvio_post = ecdf_pvio_vec(mu_plus, sig2_plus, k_plus, model.ecdfs, S_min, S_max)
        vou_post = track_gap_post + cfg.lambda_safety * pvio_post * safe_ind

        if is_caw:
            idx_pay = p_succ * vou_post + w_pay * D_pay
        elif policy == "MaxWeight-VoU":
            idx_pay = p_succ * vou_post + 0.02 * (a_phys ** 2) / N
        elif policy == "AoII-belief":
            idx_pay = p_succ * (a_phys * pvio_post + track_gap_post)
        else:  # MaxAoI / VoU-nodebt shared baseline Stage 2
            idx_pay = p_succ * vou_post

        U_set = top_b_with_age_tiebreak(idx_pay, a_pay, B_pay)
        if profile_components and t >= warmup_slots:
            comp_acc["stage2_vou_sort"] += (time.perf_counter() - t0) * 1e3

        # 7. Payload transmission outcomes (with optional state-dependent failure)
        t0 = time.perf_counter() if profile_components else 0.0
        delivered = np.zeros(N, dtype=bool)
        if len(U_set) > 0:
            p_true_u = np.where(ch_bad[t, U_set], cfg.p_ok_B, cfg.p_ok_G)
            if state_dep_drop > 0.0:
                out_band_u = (X_true[t, U_set] < S_min) | (X_true[t, U_set] > S_max)
                p_true_u = np.where(out_band_u, np.maximum(0.05, p_true_u - state_dep_drop), p_true_u)
            ok_u = u_pay_ok[t, U_set] < p_true_u
            delivered[U_set] = ok_u

            # Update channel belief for U_set (nominal filter Eq. 9)
            o_u = ok_u.astype(np.float64)
            L_B = np.clip((cfg.p_ok_B ** o_u) * ((1.0 - cfg.p_ok_B) ** (1.0 - o_u)), 1e-3, 1.0 - 1e-3)
            L_G = np.clip((cfg.p_ok_G ** o_u) * ((1.0 - cfg.p_ok_G) ** (1.0 - o_u)), 1e-3, 1.0 - 1e-3)
            num = L_B * p_bar_B[U_set]
            den = num + L_G * (1.0 - p_bar_B[U_set])
            p_hat_B = p_bar_B.copy()
            p_hat_B[U_set] = num / np.maximum(den, 1e-12)
        else:
            p_hat_B = p_bar_B.copy()

        # Update held state, persistent belief, and ages
        if record_episodes:
            delivered_mat[t] = delivered
        if np.any(delivered):
            X_rep[delivered] = X_true[t, delivered]
            mu_plus[delivered] = X_true[t, delivered]
            sig2_plus[delivered] = 0.0
            a_phys[delivered] = 0
        a_phys[~delivered] += 1

        if len(P_set) > 0:
            a_pr[P_set] = 0
        if len(U_set) > 0:
            a_pay[U_set] = 0

        mu = mu_plus
        sig2 = sig2_plus
        if profile_components and t >= warmup_slots:
            comp_acc["ch_post"] += (time.perf_counter() - t0) * 1e3

        if profile_components:
            slot_times[t] = (time.perf_counter() - t_slot_0) * 1e3

        # 8. Evaluate end-of-slot safety-critical loss (Eq. 15) & detection delay
        if t >= warmup_slots:
            err = X_true[t] - X_rep
            out_true = (X_true[t] < S_min) | (X_true[t] > S_max)
            in_rep = (X_rep >= S_min) & (X_rep <= S_max)
            missed = out_true & in_rep

            slot_loss = np.mean((err ** 2) / dS2 + cfg.lambda_safety * missed.astype(np.float64))
            total_loss += float(slot_loss)
            total_sq_err += float(np.mean(err ** 2))
            total_missed += int(np.sum(missed))

            over = np.where(
                missed,
                np.maximum(X_true[t] - S_max, 0.0) + np.maximum(S_min - X_true[t], 0.0),
                0.0,
            )
            max_over = max(max_over, float(np.max(over)))
            max_phys_age = max(max_phys_age, int(np.max(a_phys)))

            # Detection delay tracking
            new_exc = missed & (~in_undetected_exc)
            if np.any(new_exc):
                in_undetected_exc[new_exc] = True
                exc_start[new_exc] = t
            resolved = in_undetected_exc & (~missed)
            if np.any(resolved):
                for idx_r in np.where(resolved)[0]:
                    det_delays.append(int(t - exc_start[idx_r]))
                in_undetected_exc[resolved] = False

    # Close any still-open excursions at horizon end
    if np.any(in_undetected_exc):
        for idx_r in np.where(in_undetected_exc)[0]:
            det_delays.append(int(T - exc_start[idx_r]))

    eval_slots = max(T - warmup_slots, 1)
    if len(det_delays) > 0:
        dd_arr = np.asarray(det_delays, dtype=np.float64)
        dd_mean = float(np.mean(dd_arr))
        dd_p95 = float(np.percentile(dd_arr, 95))
        dd_max = int(np.max(dd_arr))
    else:
        dd_mean, dd_p95, dd_max = 0.0, 0.0, 0

    comp_means = None
    if profile_components:
        comp_means = {k: v / eval_slots for k, v in comp_acc.items()}

    phys_episodes = None
    if record_episodes:
        phys_episodes = evaluate_physical_episodes(
            X_true, delivered_mat, held_unsafe_pre, S_min, S_max, warmup_slots=warmup_slots
        )

    return RunMetrics(
        mean_loss=total_loss / eval_slots,
        rmse=math.sqrt(total_sq_err / eval_slots),
        missed_vio_pct=100.0 * total_missed / (eval_slots * N),
        max_overshoot=max_over,
        max_phys_age=max_phys_age,
        max_sel_gap_pay=max_sel_gap_pay,
        max_sel_gap_pr=max_sel_gap_pr,
        det_delay_mean=dd_mean,
        det_delay_p95=dd_p95,
        det_delay_max=dd_max,
        n_excursions=len(det_delays),
        slot_times_ms=slot_times[warmup_slots:] if profile_components else None,
        component_times_ms=comp_means,
        physical_episodes=phys_episodes,
    )
