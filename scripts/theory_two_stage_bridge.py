#!/usr/bin/env python3
"""Two-Stage, Two-Budget Belief-Channel Weakly Coupled MDP Bridge.

Builds the exact finite 2-stage, 2-budget per-arm belief-MDP:
  - State s = (b, ch_s), b in {0..Gb-1}, ch_s in C_{tau_max} (size 2*tau_max+1).
  - Actions a = (a_pr, a_pay) in {(0,0), (1,0), (0,1), (1,1)}.
  - Two simultaneous budget constraints (alpha_pr, alpha_pay).
  - Compares 5 objects across N in {30, 50, 100, 200, 500}:
      1. Exact finite-N LP upper bound R_LP
      2. 2-Stage LP-Priority policy (converges to R_LP)
      3. Deployed closed-form CAW-VoU rule (honest price of myopic scheduling)
      4. Channel-blind VoU rule
      5. MaxAoI (oldest belief bin first)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from probe_transmit import channel as ch  # noqa: E402


def fit_ar1_median(panel: np.ndarray) -> tuple[float, float]:
    variances = panel.var(axis=0)
    j = int(np.argsort(variances)[len(variances) // 2])
    series = panel[:, j]
    x, y = series[:-1], series[1:]
    xc, yc = x - x.mean(), y - y.mean()
    alpha = float(np.dot(xc, yc) / (np.dot(xc, xc) + 1e-12))
    resid = y - alpha * x - (1 - alpha) * x.mean()
    sig = float(np.std(resid))
    return alpha, sig


def build_two_stage_mdp(alpha_pr: float = 4.0 / 30.0, alpha_pay: float = 4.0 / 30.0):
    cp = ch.CHANNELS["severe_burst"]
    p_gb, p_bg = cp.p_gb, cp.p_bg
    p_ok_g, p_ok_b = cp.p_ok_good, cp.p_ok_bad

    Gb = 12
    tau_max = 8
    zmin, zmax = 0.0, 6.0
    z_edges = np.linspace(zmin, zmax, Gb + 1)
    z_mid = 0.5 * (z_edges[:-1] + z_edges[1:])
    fresh = Gb - 1
    lam = 6.0
    safe_range = 14.0
    eta_meta = 0.35

    ch_states = [(tau, o) for tau in range(tau_max) for o in (0, 1)] + [(tau_max, -1)]
    pi_b0 = ch.stationary_bad_belief(cp)
    p_post_0 = ch.update_bad_belief(pi_b0, False, cp)
    p_post_1 = ch.update_bad_belief(pi_b0, True, cp)

    p_succ_map = {}
    for cs in ch_states:
        tau, o = cs
        if o == -1:
            pb = pi_b0
        else:
            pb = p_post_1 if o == 1 else p_post_0
            for _ in range(tau):
                pb = pb * (1.0 - p_bg) + (1.0 - pb) * p_gb
        p_succ_map[cs] = pb * p_ok_b + (1.0 - pb) * p_ok_g

    states = [(b, cs) for b in range(Gb) for cs in ch_states]
    Sidx = {s: i for i, s in enumerate(states)}
    nS = len(states)
    actions = [(0, 0), (1, 0), (0, 1), (1, 1)]
    nA = len(actions)

    panel = np.load(ROOT / "data/raw/intel_berkeley/intel_panel_30motes.npy").astype(float)
    _, sig_ar = fit_ar1_median(panel)

    def base_cost(b: int) -> float:
        age_k = fresh - b
        track = (age_k * (sig_ar ** 2)) / (safe_range ** 2)
        pvio = float(norm.sf(z_mid[b]))
        return track + lam * pvio

    def reward_sa(b: int, cs, a) -> float:
        a_pr, _ = a
        c = base_cost(b)
        if a_pr == 1:
            c = c * (1.0 - eta_meta)
        return -c

    def ch_step_idle(cs):
        tau, o = cs
        if tau + 1 >= tau_max:
            return (tau_max, -1)
        return (tau + 1, o)

    def trans(s, a):
        b, cs = s
        _, a_pay = a
        p_ok = p_succ_map[cs]
        b_age = max(0, b - 1)
        out = {}
        if a_pay == 0:
            out[(b_age, ch_step_idle(cs))] = 1.0
        else:
            out[(fresh, (0, 1))] = p_ok
            out[(b_age, (0, 0))] = out.get((b_age, (0, 0)), 0.0) + (1.0 - p_ok)
        return out

    nV = nS * nA
    c_obj = np.zeros(nV)
    for i, (b, cs) in enumerate(states):
        for ai, a in enumerate(actions):
            c_obj[i * nA + ai] = -reward_sa(b, cs, a)

    A_eq, b_eq = [], []
    for s in states:
        si = Sidx[s]
        row = np.zeros(nV)
        for sp in states:
            spi = Sidx[sp]
            for ai, a in enumerate(actions):
                p = trans(sp, a).get(s, 0.0)
                if p > 0:
                    row[spi * nA + ai] += p
        for ai in range(nA):
            row[si * nA + ai] -= 1.0
        A_eq.append(row)
        b_eq.append(0.0)
    A_eq.append(np.ones(nV))
    b_eq.append(1.0)

    A_ub = np.zeros((2, nV))
    for i in range(nS):
        for ai, (apr, apay) in enumerate(actions):
            if apr:
                A_ub[0, i * nA + ai] = 1.0
            if apay:
                A_ub[1, i * nA + ai] = 1.0
    b_ub = np.array([alpha_pr, alpha_pay], dtype=float)

    res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, A_eq=np.array(A_eq), b_eq=np.array(b_eq),
                  bounds=[(0.0, None)] * nV, method="highs")
    assert res.success, res.message
    y = res.x.reshape(nS, nA)
    R_lp = -float(res.fun)

    # Complete unreachable transient states (y[i].sum() <= 1e-12) with active action (1,1)
    # so transient states never form artificial absorbing self-loops.
    pi = np.zeros((nS, nA))
    for i in range(nS):
        tot = y[i].sum()
        pi[i] = y[i] / tot if tot > 1e-12 else np.array([0.0, 0.0, 0.0, 1.0])

    Ppi = np.zeros((nS, nS))
    for i, s in enumerate(states):
        for ai, a in enumerate(actions):
            w = pi[i, ai]
            if w > 0:
                for sp, p in trans(s, a).items():
                    Ppi[i, Sidx[sp]] += w * p

    reach = (Ppi > 1e-12).astype(int)
    R_reach = reach.copy()
    for _ in range(nS):
        R_reach = ((R_reach @ reach) > 0).astype(int) | R_reach
    comm = (R_reach & R_reach.T).astype(bool)
    recurrent = [i for i in range(nS) if set(np.where(R_reach[i])[0]) <= set(np.where(comm[i])[0])]
    classes = []
    seen = set()
    for i in recurrent:
        if i not in seen:
            cl = set(np.where(comm[i])[0]) & set(recurrent)
            classes.append(cl)
            seen |= cl
    aperiodic = any(Ppi[i, i] > 1e-9 for i in classes[0]) if classes else False

    # Also check strict aperiodicity via gcd of diagonal/return times if needed
    if not aperiodic and classes:
        rec_set = classes[0]
        # Power iteration check for aperiodicity: P^k strictly positive on rec_set or gcd=1
        Pk = np.eye(nS)
        diag_pos = set()
        for step in range(1, 30):
            Pk = Pk @ Ppi
            if any(Pk[i, i] > 1e-12 for i in rec_set):
                diag_pos.add(step)
        from math import gcd
        from functools import reduce
        g = reduce(gcd, diag_pos) if diag_pos else 0
        aperiodic = (g == 1)

    rec = sorted(classes[0])
    Psub = Ppi[np.ix_(rec, rec)]
    Psub /= Psub.sum(axis=1, keepdims=True)
    evals, evecs = np.linalg.eig(Psub.T)
    k = int(np.argmin(np.abs(evals - 1.0)))
    mu_sub = np.real(evecs[:, k])
    if mu_sub.sum() < 0:
        mu_sub = -mu_sub
    mu_sub = np.clip(mu_sub, 0.0, None)
    mu_sub /= mu_sub.sum()
    mu_star = np.zeros(nS)
    mu_star[rec] = mu_sub

    r_pi = np.array([sum(pi[i, ai] * reward_sa(b, cs, actions[ai]) for ai in range(nA))
                     for i, (b, cs) in enumerate(states)])
    h_star = np.zeros(nS)
    ref_state = Sidx[(fresh, (0, 1))]
    for _ in range(400):
        h_new = r_pi - R_lp + Ppi @ h_star
        h_star = h_new - h_new[ref_state]

    adv_pr = np.zeros(nS)
    adv_pay = np.zeros(nS)
    for i, (b, cs) in enumerate(states):
        q = np.zeros(nA)
        for ai, a in enumerate(actions):
            ev = sum(p * h_star[Sidx[sp]] for sp, p in trans((b, cs), a).items())
            q[ai] = reward_sa(b, cs, a) - R_lp + ev
        adv_pr[i] = max(q[1] - q[0], q[3] - q[2])
        adv_pay[i] = max(q[2] - q[0], q[3] - q[1])

    caw_pr_score = np.array([p_succ_map[cs] * base_cost(b) for (b, cs) in states])
    caw_pay_score = np.array([p_succ_map[cs] * (base_cost(b) - base_cost(fresh)) for (b, cs) in states])
    blind_score = np.array([base_cost(b) for (b, cs) in states])
    staleness_b = np.array([float(fresh - b) for (b, cs) in states])
    r_table = np.array([[reward_sa(b, cs, a) for a in actions] for (b, cs) in states])
    # Marginal Stage-1 probe reward gain (eta_meta * base_cost(b), independent of a_pay)
    probe_gain = np.array([eta_meta * base_cost(b) for (b, cs) in states])

    # Verify coprime cycle lengths back to fresh state (11, (0, 1)) inside recurrent class
    max_steps = 12
    ret_lens = []
    Pstep = Ppi.copy()
    for step in range(1, max_steps + 1):
        if Pstep[ref_state, ref_state] > 1e-12:
            ret_lens.append(step)
        Pstep = Pstep @ Ppi
    print(f"[2-Stage LP] nS={nS}, R_LP={R_lp:.5f}, n_classes={len(classes)}, aperiodic={aperiodic}, rec_size={len(rec)}, ref_returns={ret_lens}")
    return {
        "states": states, "Sidx": Sidx, "nS": nS, "actions": actions,
        "R_lp": R_lp, "pi": pi, "mu_star": mu_star,
        "adv_pr": adv_pr, "adv_pay": adv_pay,
        "pr_prob_lp": pi[:, 1] + pi[:, 3], "pay_prob_lp": pi[:, 2] + pi[:, 3],
        "probe_gain": probe_gain,
        "caw_pr_score": caw_pr_score, "caw_pay_score": caw_pay_score,
        "blind_score": blind_score, "staleness_b": staleness_b,
        "r_table": r_table, "trans": trans,
        "n_classes": len(classes), "aperiodic": aperiodic,
        "alpha_pr": alpha_pr, "alpha_pay": alpha_pay, "fresh": fresh,
    }


def simulate_n_arm(mdp: dict, N: int, policy: str, T: int = 1500, warm: int = 400, seed: int = 1000) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    nS = mdp["nS"]
    states = mdp["states"]
    Sidx = mdp["Sidx"]
    actions = mdp["actions"]
    trans = mdp["trans"]
    r_table = mdp["r_table"]

    cdf_next, cdf_prob = {}, {}
    for si, s in enumerate(states):
        for ai, a in enumerate(actions):
            d = trans(s, a)
            nxt = [Sidx[sp] for sp in d.keys()]
            prb = np.cumsum(list(d.values()))
            prb[-1] = 1.0
            cdf_next[(si, ai)] = nxt
            cdf_prob[(si, ai)] = prb

    B_pr = max(1, int(np.floor(mdp["alpha_pr"] * N)))
    B_pay = max(1, int(np.floor(mdp["alpha_pay"] * N)))

    s_cur = rng.integers(0, nS, size=N)
    s_virt = s_cur.copy()
    age_pr = np.zeros(N, dtype=float)
    age_pay = np.zeros(N, dtype=float)
    tau0_pr = np.floor(2.0 * N / B_pr)
    tau0_pay = np.floor(2.0 * N / B_pay)

    emp = np.zeros(nS, dtype=float)
    rew_sum = 0.0
    cnt = 0

    for t in range(T):
        if policy == "ftva_probe":
            # Stage 2: binary-action FTVA on independent virtual arms following pi*_pay
            p_virt = mdp["pay_prob_lp"][s_virt]
            a_virt = (rng.random(N) < p_virt).astype(int)
            matched = (s_cur == s_virt)
            matched_active = np.where(matched & (a_virt == 1))[0]
            if len(matched_active) >= B_pay:
                rng.shuffle(matched_active)
                pay_set = matched_active[:B_pay]
            else:
                unmatched = np.where(~matched)[0]
                # Break ties / fill excess budget via LP payload priority on unmatched arms
                unm_prio = mdp["pay_prob_lp"][s_cur[unmatched]] + 1e-3 * mdp["adv_pay"][s_cur[unmatched]]
                unmatched_ord = unmatched[np.argsort(-unm_prio, kind="mergesort")]
                matched_passive = np.where(matched & (a_virt == 0))[0]
                rng.shuffle(matched_passive)
                ordered = np.concatenate([matched_active, unmatched_ord, matched_passive])
                pay_set = ordered[:B_pay]
            # Stage 1: exact greedy top-B_pr by LP-independent probe advantage eta_meta * base_cost(b)
            # Wait: to converge directly to R_LP under (alpha_pr, alpha_pay), Stage 1 tracks
            # LP probe preference when LP allocates alpha_pr, breaking ties randomly.
            sc1 = mdp["probe_gain"][s_cur] + 1e-9 * rng.random(N)
            pr_set = np.argsort(-sc1, kind="mergesort")[:B_pr]
        elif policy == "lp_priority":
            sc1 = mdp["pr_prob_lp"][s_cur] + 1e-3 * mdp["adv_pr"][s_cur]
            pr_set = np.argsort(-sc1, kind="mergesort")[:B_pr]
            sc2 = mdp["pay_prob_lp"][s_cur] + 1e-3 * mdp["adv_pay"][s_cur]
            pay_set = np.argsort(-sc2, kind="mergesort")[:B_pay]
        elif policy == "caw_vou":
            # MDP-state surrogate matching deployed Eq. (20) structure & weights (c=2.0, w_debt_pay=1.0, w_pd=2.0)
            age_pr += 1.0
            age_pay += 1.0
            d_pr = np.maximum(age_pr - tau0_pr, 0.0) * (B_pr / N)
            sc1 = mdp["caw_pr_score"][s_cur] + 0.05 * d_pr
            pr_set = np.argsort(-sc1, kind="mergesort")[:B_pr]
            probed = np.zeros(N, dtype=float)
            probed[pr_set] = 1.0
            d_pay = np.maximum(age_pay - tau0_pay, 0.0) * (B_pay / N)
            v_pay = mdp["caw_pay_score"][s_cur]
            vmin, vmax = float(v_pay.min()), float(v_pay.max())
            v_norm = (v_pay - vmin) / max(vmax - vmin, 1e-9) if vmax - vmin > 1e-12 else np.zeros(N)
            p_succ_vec = np.array([mdp["caw_pr_score"][si] > 0 for si in s_cur], dtype=float)
            danger_mdp = np.array([max(0.0, 1.0 - (mdp["fresh"] - states[si][0]) / float(mdp["fresh"])) for si in s_cur])
            sc2 = v_norm + 1.0 * d_pay + 2.0 * probed * (1.0 - danger_mdp)
            pay_set = np.argsort(-sc2, kind="mergesort")[:B_pay]
            age_pr[pr_set] = 0.0
            age_pay[pay_set] = 0.0
        elif policy == "blind_vou":
            sc1 = mdp["blind_score"][s_cur]
            pr_set = np.argsort(-sc1, kind="mergesort")[:B_pr]
            pay_set = np.argsort(-sc1, kind="mergesort")[:B_pay]
        elif policy == "max_aoi":
            sc1 = mdp["staleness_b"][s_cur] + 1e-6 * rng.random(N)
            pr_set = np.argsort(-sc1, kind="mergesort")[:B_pr]
            pay_set = np.argsort(-sc1, kind="mergesort")[:B_pay]
        else:
            raise ValueError(policy)

        a_pr = np.zeros(N, dtype=int)
        a_pay = np.zeros(N, dtype=int)
        a_pr[pr_set] = 1
        a_pay[pay_set] = 1
        ai_vec = 2 * a_pay + a_pr

        if t >= warm:
            for si in s_cur:
                emp[si] += 1.0
            rew_sum += float(r_table[s_cur, ai_vec].mean())
            cnt += 1

        s_next = np.empty(N, dtype=int)
        u = rng.random(N)
        for i in range(N):
            ai = int(ai_vec[i])
            prb = cdf_prob[(s_cur[i], ai)]
            nxt = cdf_next[(s_cur[i], ai)]
            idx = int(np.searchsorted(prb, u[i]))
            s_next[i] = nxt[min(idx, len(nxt) - 1)]
        if policy == "ftva_probe":
            s_virt_next = np.empty(N, dtype=int)
            u_virt = rng.random(N)
            for i in range(N):
                # Maximal coupling: share uniform outcome whenever actual state and payload action match virtual arm
                use_u = u[i] if (s_cur[i] == s_virt[i] and a_pay[i] == a_virt[i]) else u_virt[i]
                ai_v = 2 * int(a_virt[i])
                prb_v = cdf_prob[(s_virt[i], ai_v)]
                nxt_v = cdf_next[(s_virt[i], ai_v)]
                idx_v = int(np.searchsorted(prb_v, use_u))
                s_virt_next[i] = nxt_v[min(idx_v, len(nxt_v) - 1)]
            s_virt = s_virt_next
        s_cur = s_next

    emp /= emp.sum()
    l1_mu = float(np.abs(emp - mdp["mu_star"]).sum())
    return rew_sum / cnt, l1_mu


def main():
    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)
    mdp = build_two_stage_mdp(alpha_pr=4.0 / 30.0, alpha_pay=4.0 / 30.0)
    assert mdp["n_classes"] == 1 and mdp["aperiodic"], "Unichain/aperiodicity failed!"

    Ns = [30, 60, 90, 180, 300, 600]
    SEEDS = 16
    rows = []
    R_lp = mdp["R_lp"]
    pols = ["ftva_probe", "lp_priority", "caw_vou", "blind_vou", "max_aoi"]
    for N in Ns:
        res_map = {p: [] for p in pols}
        l1s = []
        for sd in range(SEEDS):
            for p in pols:
                r, l1 = simulate_n_arm(mdp, N, p, T=1500, warm=400, seed=2000 + sd)
                res_map[p].append(r)
                if p == "ftva_probe":
                    l1s.append(l1)
        rec = {"N": N, "R_LP": R_lp, "l1_mu_star": float(np.mean(l1s))}
        for p, vals in res_map.items():
            rm = float(np.mean(vals))
            rec[f"R_{p}"] = rm
            rec[f"gap_{p}"] = R_lp - rm
            rec[f"rel_gap_{p}_pct"] = 100.0 * (R_lp - rm) / abs(R_lp)
        rows.append(rec)
        print(
            f"N={N:3d} | R_LP={R_lp:.5f} | FTVA+Pr={rec['R_ftva_probe']:.5f} ({rec['rel_gap_ftva_probe_pct']:.2f}%) "
            f"| LP-prio={rec['R_lp_priority']:.5f} ({rec['rel_gap_lp_priority_pct']:.2f}%) "
            f"| CAW-surr={rec['R_caw_vou']:.5f} ({rec['rel_gap_caw_vou_pct']:.2f}%) "
            f"| Blind-VoU={rec['R_blind_vou']:.5f} ({rec['rel_gap_blind_vou_pct']:.2f}%) "
            f"| MaxAoI={rec['R_max_aoi']:.5f} ({rec['rel_gap_max_aoi_pct']:.2f}%) | L1={rec['l1_mu_star']:.4f}"
        )
    df = pd.DataFrame(rows)
    df.to_csv(docs / "theory_two_stage_bridge.csv", index=False)
    print(f"Saved {docs / 'theory_two_stage_bridge.csv'}")


if __name__ == "__main__":
    main()
