#!/usr/bin/env python3
"""Generate all 5 publication-quality vector PDF figures for the revised IEEE IoT-J manuscript."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
DEFAULT_FIG_DIR = ROOT / "figures"

# Paper color-blind-safe palette aligned with main.tex
BLUE = "#3366CC"     # vouBlue (CAW-VoU / Exit-Prob)
ORANGE = "#E6801A"   # debtOrange (bounded / LP-prio)
RED = "#CC3333"      # dangerRed (MaxAoI / ev-cost / no-debt upper)
GREEN = "#268C59"    # chanGreen (Severity / accum c=0 / prop scaling)
PURPLE = "#7E3F8F"   # MaxWeight-VoU / AoII-belief
GRAY = "#666666"     # VoU / Blind-VoU
DARK = "#1F2937"     # R_LP / reference


def _setup_rc():
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.titlesize": 10.0,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def plot_fig4_sensitivity(fig_dir: Path):
    df = pd.read_csv(DOCS / "exp2_sensitivity_summary.csv")
    sweeps = [
        ("b_probe", r"Probe budget $B_{\mathrm{pr}}$", "(a) Probe budget sweep"),
        ("lambda_safety", r"Safety weight $\lambda_{\mathrm{safety}}$", "(b) Safety weight sweep"),
        ("packet_loss", r"Channel packet-loss rate $q_{\mathrm{loss}}$", "(c) Channel packet-loss sweep"),
        ("metadata_noise", r"Metadata noise std $\sigma_{\mathrm{meta}}$", "(d) Metadata noise sweep"),
    ]
    styles = [
        ("CAW-VoU", BLUE, "o", "-", 2.1, "CAW-VoU"),
        ("CAW-VoU (bounded)", ORANGE, "s", "--", 1.7, "CAW-VoU (bounded)"),
        ("MaxAoI", RED, "^", "-.", 1.7, "MaxAoI"),
        ("VoU", GRAY, "d", ":", 1.8, "VoU (no debt)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(5.6, 4.25), constrained_layout=True)
    for ax, (sw, xlabel, title) in zip(axes.flat, sweeps):
        sub_sw = df[df.sweep == sw]
        for pol, col, mk, ls, lw, lab in styles:
            s = sub_sw[sub_sw.policy == pol].sort_values("val")
            x = s["val"].to_numpy()
            y = s["loss_mean"].to_numpy()
            ci = s["loss_ci95"].to_numpy()
            ax.plot(x, y, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=4.8, label=lab)
            if pol == "CAW-VoU":
                lo = np.maximum(y - ci, 0.0)
                hi = y + ci
                ax.fill_between(x, lo, hi, color=col, alpha=0.18)
            elif pol == "MaxAoI":
                lo = np.maximum(y - ci, 0.0)
                hi = y + ci
                ax.fill_between(x, lo, hi, color=col, alpha=0.09)
        ax.set_title(title, pad=4, fontsize=9.5)
        ax.set_xlabel(xlabel, fontsize=9.0)
        ax.set_ylabel(r"Safety loss $J$ ($\downarrow$)", fontsize=9.0)
        ax.tick_params(labelsize=8.2)
        ax.set_xticks(sorted(sub_sw["val"].unique()))
        ax.set_ylim(bottom=-0.0005)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=2,
               frameon=True, framealpha=0.95, edgecolor="#CCCCCC", fontsize=8.2, columnspacing=1.2)
    out = fig_dir / "fig_sensitivity.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_fig5_lp_bridge(fig_dir: Path):
    df = pd.read_csv(DOCS / "theory_two_stage_bridge.csv").sort_values("N")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 2.80), constrained_layout=True)

    N = df["N"].to_numpy()
    R_lp = float(df["R_LP"].iloc[0])

    # Panel (a): Average per-arm reward vs N
    ax1.axhline(R_lp, color=DARK, linestyle="--", linewidth=1.6, label=rf"Exact LP bound $R_{{\mathrm{{LP}}}}={R_lp:.4f}$")
    ax1.plot(N, df["R_ftva_probe"], color=GREEN, marker="o", linewidth=2.0, markersize=5, label="2-Stage FTVA+Probe (Thm. 1b)")
    ax1.plot(N, df["R_lp_priority"], color=PURPLE, marker="^", linestyle="-.", linewidth=1.6, markersize=4.8, label="2-Stage LP-Priority")
    ax1.plot(N, df["R_caw_vou"], color=BLUE, marker="s", linewidth=2.0, markersize=5, label="CAW-VoU (MDP surrogate)")
    ax1.plot(N, df["R_max_aoi"], color=RED, marker="v", linestyle="-.", linewidth=1.6, markersize=4.8, label="MaxAoI")
    ax1.plot(N, df["R_blind_vou"], color=GRAY, marker="d", linestyle=":", linewidth=1.7, markersize=4.8, label="Channel-Blind VoU")
    ax1.set_xscale("log")
    ax1.set_xticks(N)
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.minorticks_on()
    ax1.grid(True, which="both", alpha=0.22)
    ax1.set_ylim(-0.76, -0.245)
    ax1.set_xlabel(r"Number of sensors $N$ ($B=\alpha N$, $\alpha=4/30$)")
    ax1.set_ylabel(r"Per-arm average reward ($\uparrow$)")
    ax1.set_title(r"(a) Two-stage reward vs. finite-$N$ LP ceiling")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor="#CCCCCC",
               fontsize=6.4, ncol=2, columnspacing=0.5, handletextpad=0.35)

    # Panel (b): Optimality gap & L1 occupancy convergence vs 1/sqrt(N)
    inv_sqrt = 1.0 / np.sqrt(N)
    g_ftva0, g_ftva1 = df["rel_gap_ftva_probe_pct"].iloc[0], df["rel_gap_ftva_probe_pct"].iloc[-1]
    g_lp0, g_lp1 = df["rel_gap_lp_priority_pct"].iloc[0], df["rel_gap_lp_priority_pct"].iloc[-1]
    g_caw0, g_caw1 = df["rel_gap_caw_vou_pct"].iloc[0], df["rel_gap_caw_vou_pct"].iloc[-1]
    g_aoi0, g_aoi1 = df["rel_gap_max_aoi_pct"].iloc[0], df["rel_gap_max_aoi_pct"].iloc[-1]
    g_bl0, g_bl1 = df["rel_gap_blind_vou_pct"].iloc[0], df["rel_gap_blind_vou_pct"].iloc[-1]
    l1_0, l1_1 = df["l1_mu_star"].iloc[0], df["l1_mu_star"].iloc[-1]

    ax2.plot(inv_sqrt, df["rel_gap_ftva_probe_pct"], color=GREEN, marker="o", linewidth=2.0, markersize=5,
             label=rf"FTVA+Probe (${g_ftva0:.1f}\%\to {g_ftva1:.1f}\%$)")
    ax2.plot(inv_sqrt, df["rel_gap_lp_priority_pct"], color=PURPLE, marker="^", linestyle="-.", linewidth=1.5, markersize=4.5,
             label=rf"LP-Priority (${g_lp0:.1f}\%\to {g_lp1:.1f}\%$)")
    ax2.plot(inv_sqrt, df["rel_gap_caw_vou_pct"], color=BLUE, marker="s", linewidth=2.0, markersize=5,
             label=rf"CAW-VoU surr. (${g_caw0:.1f}\%\to {g_caw1:.1f}\%$)")
    ax2.plot(inv_sqrt, df["rel_gap_max_aoi_pct"], color=RED, marker="v", linestyle="-.", linewidth=1.5, markersize=4.5,
             label=rf"MaxAoI (${g_aoi0:.1f}\%\to {g_aoi1:.1f}\%$)")
    ax2.plot(inv_sqrt, df["rel_gap_blind_vou_pct"], color=GRAY, marker="d", linestyle=":", linewidth=1.5, markersize=4.5,
             label=rf"Blind-VoU (${g_bl0:.1f}\%\to {g_bl1:.1f}\%$)")
    ax2.set_xlabel(r"$1/\sqrt{N}$ ($N=600$ left $\to$ $N=30$ right)")
    ax2.set_ylabel(r"Relative gap $(R_{\mathrm{LP}} - R)/|R_{\mathrm{LP}}|$ (%)")
    ax2.set_title(r"(b) Empirical gap and $O(1/\sqrt{N})$ convergence")
    ax2.set_ylim(-3, 186)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(inv_sqrt, df["l1_mu_star"], color=ORANGE, marker="x", linestyle="--", linewidth=1.5, markersize=5,
               label=rf"$\|\hat{{\mu}}_N - \mu^\star\|_1$ (${l1_0:.3f}\to {l1_1:.3f}$)")
    ax2_r.set_ylabel(r"Occupancy error $\|\hat{\mu}_N - \mu^\star\|_1$", color=ORANGE)
    ax2_r.tick_params(axis="y", colors=ORANGE)
    ax2_r.set_ylim(0, 0.165)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, framealpha=0.95, edgecolor="#CCCCCC",
               fontsize=6.2, ncol=2, columnspacing=0.45, handletextpad=0.35)

    out = fig_dir / "fig_theory_lp_bridge.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def _two_sided_wilcoxon(raw: pd.DataFrame, dist: str, eps: float, col: str) -> float:
    """Exact two-sided paired Wilcoxon p-value comparing Exit-Prob VoU vs. Severity VoU."""
    a = raw[(raw.dist == dist) & (raw.eps == eps) & (raw.policy == "Exit-Prob VoU")].sort_values("window_id")
    b = raw[(raw.dist == dist) & (raw.eps == eps) & (raw.policy == "Severity VoU")].sort_values("window_id")
    diff = a[col].to_numpy() - b[col].to_numpy()
    nz = diff[diff != 0]
    return float(wilcoxon(nz, alternative="two-sided").pvalue) if len(nz) > 0 else 1.0


def plot_fig6_volatile_crossover(fig_dir: Path):
    df = pd.read_csv(DOCS / "exp4_volatile_summary.csv")
    raw_path = DOCS / "exp4_volatile_raw.csv"
    raw = pd.read_csv(raw_path) if raw_path.exists() else None
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 2.60), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.08, wspace=0.06)

    pol_styles = [
        ("Exit-Prob VoU", BLUE, "o", "-", "Exit-Prob VoU (default)"),
        ("Severity VoU", GREEN, "s", "--", "Severity VoU (with ES)"),
        ("ev-cost VoU", RED, "^", ":", "ev-cost VoU (var. red.)"),
    ]

    # Panel (a): Gaussian loss vs eps
    g = df[df.dist == "gaussian"]
    for pol, col, mk, ls, lab in pol_styles:
        s = g[g.policy == pol].sort_values("eps")
        x = s["eps"].to_numpy()
        y = s["loss_mean"].to_numpy()
        ci = s["loss_ci95"].to_numpy()
        ax1.errorbar(x, y, yerr=ci, color=col, marker=mk, linestyle=ls, linewidth=1.9, markersize=5, capsize=3, label=lab)
    ax1.axvline(0.65, color=GRAY, linestyle="--", linewidth=1.0, alpha=0.8)
    ax1.annotate(r"Parity ($\varepsilon \leq 0.65$)", xy=(0.24, 0.035), fontsize=8.2, color=DARK)
    row_g10 = g[(g.policy == "Severity VoU") & (g.eps == 1.0)].iloc[0]
    if raw is not None:
        p_g10_loss = _two_sided_wilcoxon(raw, "gaussian", 1.0, "loss_mean")
        p_g10_max = _two_sided_wilcoxon(raw, "gaussian", 1.0, "overshoot_max")
        ax1.annotate(
            rf"$\varepsilon=1.0$: $p_{{\mathrm{{loss}}}}={p_g10_loss:.3f}$" + "\n" + rf"$p_{{\max}}={p_g10_max:.3f}$",
            xy=(1.0, float(row_g10["loss_mean"])), xytext=(0.76, 0.008),
            arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.1),
            fontsize=8.0, color=GREEN,
        )
    ax1.set_title(r"(a) Gaussian field: loss vs. volatility $\varepsilon$", fontsize=10.2)
    ax1.set_xlabel(r"Innovation-to-distance scale $\varepsilon = \sigma_{\omega}/(u-\mu_{\mathrm{base}})$", fontsize=9.8)
    ax1.set_ylabel(r"Safety-critical loss $J$ ($\downarrow$)", fontsize=9.8)
    ax1.tick_params(labelsize=8.8)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=8.2)

    # Panel (b): Student-t worst-case overshoot vs eps
    st = df[df.dist == "student_t"]
    for pol, col, mk, ls, lab in pol_styles:
        s = st[st.policy == pol].sort_values("eps")
        x = s["eps"].to_numpy()
        y = s["overshoot_max"].to_numpy()
        ax2.plot(x, y, color=col, marker=mk, linestyle=ls, linewidth=1.9, markersize=5, label=lab)
    row_t14 = st[(st.policy == "Severity VoU") & (st.eps == 1.4)].iloc[0]
    row_ep14 = st[(st.policy == "Exit-Prob VoU") & (st.eps == 1.4)].iloc[0]
    if raw is not None:
        p_t14_max = _two_sided_wilcoxon(raw, "student_t", 1.4, "overshoot_max")
        annot_txt = (
            rf"$\varepsilon=1.4$: $\max$ {float(row_t14['overshoot_max']):.2f} ($p={p_t14_max:.3f}$)"
            + "\n"
            + rf"P99 over.: {float(row_t14['overshoot_p99']):.4f}$^\circ$C vs. {float(row_ep14['overshoot_p99']):.4f}$^\circ$C"
        )
    else:
        annot_txt = (
            rf"$\varepsilon=1.4$: $\max$ {float(row_t14['overshoot_max']):.2f}$^\circ$C vs. {float(row_ep14['overshoot_max']):.2f}$^\circ$C"
            + "\n"
            + rf"P99 over.: {float(row_t14['overshoot_p99']):.4f}$^\circ$C vs. {float(row_ep14['overshoot_p99']):.4f}$^\circ$C"
        )
    ax2.annotate(
        annot_txt,
        xy=(1.4, float(row_t14["overshoot_max"])), xytext=(0.14, 5.2),
        arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.1),
        fontsize=8.0, color=GREEN,
        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.88),
    )
    ax2.set_title(r"(b) Student-$t$ ($\nu=3$): worst-case overshoot", fontsize=10.2)
    ax2.set_xlabel(r"Innovation-to-distance scale $\varepsilon$", fontsize=9.8)
    ax2.set_ylabel(r"Worst-case overshoot ($^\circ$C)", fontsize=9.8)
    ax2.tick_params(labelsize=8.8)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=8.2)

    out = fig_dir / "fig_volatile_crossover.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_fig7_channel_energy(fig_dir: Path):
    df_ch = pd.read_csv(DOCS / "exp3b_correlated_fading_summary.csv")
    df_en = pd.read_csv(DOCS / "exp5_energy_pareto.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 2.85), constrained_layout=True)

    # Panel (a): Correlated fading rho_ch
    styles_ch = [
        ("CAW-VoU", BLUE, "o", "-", 2.1, "CAW-VoU"),
        ("CAW-VoU (bounded)", ORANGE, "s", "--", 1.7, "CAW-VoU (bounded)"),
        ("MaxWeight-VoU", PURPLE, "P", "-.", 1.7, "MaxWeight-VoU"),
        ("MaxAoI", RED, "^", "-.", 1.7, "MaxAoI"),
        ("VoU", GRAY, "d", ":", 1.8, "VoU (no debt)"),
    ]
    for pol, col, mk, ls, lw, lab in styles_ch:
        s = df_ch[df_ch.policy == pol].sort_values("rho_ch")
        x = s["rho_ch"].to_numpy()
        y = s["loss_mean"].to_numpy()
        ci = s["loss_ci95"].to_numpy()
        ax1.plot(x, y, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=5.0, label=lab)
        if pol in ("CAW-VoU", "MaxAoI"):
            ax1.fill_between(x, np.maximum(y - ci, 0.0), y + ci, color=col, alpha=0.14)
    ax1.set_xticks([0.0, 0.3, 0.6, 0.9])
    ax1.set_title(r"(a) Robustness to spatially correlated fading $\rho_{\mathrm{ch}}$", fontsize=10.2)
    ax1.set_xlabel(r"Cross-link correlation $\rho_{\mathrm{ch}}$", fontsize=9.8)
    ax1.set_ylabel(r"Safety-critical loss $J$ ($\downarrow$)", fontsize=9.8)
    ax1.tick_params(labelsize=8.8)
    ax1.set_ylim(bottom=0.0)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=8.2)

    # Panel (b): Energy-Loss Pareto (CC2420 + 2 uW WuR)
    caw_rows = df_en[df_en.config.str.startswith("CAW-VoU")].sort_values("energy_mj_per_slot")
    one_rows = df_en[df_en.config.str.startswith("1-Stage VoU")].sort_values("energy_mj_per_slot")
    all_push = df_en[df_en.config.str.startswith("All-Push")]
    base_2s = df_en[df_en.config.isin([
        "VoU (B_pr=4,B_pay=4)", "MaxAoI (B_pr=4,B_pay=4)",
        "MaxWeight-VoU (B_pr=4,B_pay=4)", "AoII-belief (B_pr=4,B_pay=4)",
    ])]

    ax2.plot(caw_rows["energy_mj_per_slot"], caw_rows["loss_mean"], color=BLUE, marker="o", linewidth=2.1,
             markersize=5.8, label=r"CAW-VoU ($B_{\mathrm{pr}}\in\{2,4,6,8\}, B_{\mathrm{pay}}=4$)")
    caw_offsets = {2: (-26, -12), 4: (-10, 12), 6: (6, 9), 8: (7, -6)}
    for _, r in caw_rows.iterrows():
        bp = int(r["b_probe"])
        dx, dy = caw_offsets.get(bp, (5, 5))
        ax2.annotate(f"({bp},{int(r['b_payload'])})",
                     (r["energy_mj_per_slot"], r["loss_mean"]),
                     textcoords="offset points", xytext=(dx, dy),
                     fontsize=8.2, color=BLUE, fontweight="bold" if bp == 4 else "normal")

    ax2.plot(one_rows["energy_mj_per_slot"], one_rows["loss_mean"], color=GREEN, marker="s", linestyle="--",
             linewidth=1.8, markersize=5.2, label=r"1-Stage VoU ($B_{\mathrm{pr}}=0, B_{\mathrm{pay}}\in\{4,6,8\}$)")
    one_offsets = {4: (-22, 8), 6: (-4, -15), 8: (-4, -16)}
    for _, r in one_rows.iterrows():
        bpay = int(r["b_payload"])
        dx, dy = one_offsets.get(bpay, (4, 6))
        ax2.annotate(f"(0,{bpay})",
                     (r["energy_mj_per_slot"], r["loss_mean"]),
                     textcoords="offset points", xytext=(dx, dy),
                     arrowprops=dict(arrowstyle="-", color=GREEN, lw=0.8) if bpay == 8 else None,
                     fontsize=8.2, color=GREEN)

    e_caw = float(caw_rows[caw_rows.b_probe == 4]["energy_mj_per_slot"].iloc[0])
    l_caw = float(caw_rows[caw_rows.b_probe == 4]["loss_mean"].iloc[0])
    e_all = float(all_push["energy_mj_per_slot"].iloc[0])
    sav_pct = 100.0 * (1.0 - e_caw / e_all)

    ax2.scatter(all_push["energy_mj_per_slot"], all_push["loss_mean"], color=DARK, marker="*", s=125, zorder=5,
                label=r"All-Push ($B_{\mathrm{pay}}=30$)")
    ax2.annotate(f"{sav_pct:.1f}% energy savings\n(w/ WuR) vs. All-Push", xy=(e_caw, l_caw), xytext=(0.252, 0.0020),
                 arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.2),
                 fontsize=8.4, color=BLUE)

    # Iso-energy 2-stage baselines at e_caw
    base_markers = {
        "MaxWeight-VoU (B_pr=4,B_pay=4)": (PURPLE, "P", "MaxWeight-VoU (4,4)"),
        "MaxAoI (B_pr=4,B_pay=4)": (RED, "^", "MaxAoI (4,4)"),
        "VoU (B_pr=4,B_pay=4)": (GRAY, "d", "VoU (4,4)"),
        "AoII-belief (B_pr=4,B_pay=4)": (ORANGE, "v", "AoII-belief (4,4)"),
    }
    for _, r in base_2s.iterrows():
        c, m, lb = base_markers[r["config"]]
        ax2.scatter([r["energy_mj_per_slot"]], [r["loss_mean"]], color=c, marker=m, s=50, zorder=4, label=lb)

    ax2.set_yscale("log")
    ax2.set_ylim(0.00050, 0.040)
    ax2.set_title("(b) IEEE 802.15.4 / CC2420 energy–safety Pareto", fontsize=10.2)
    ax2.set_xlabel(r"Mean per-sensor energy per slot (mJ/slot)", fontsize=9.8)
    ax2.set_ylabel(r"Safety-critical loss $J$ (log scale, $\downarrow$)", fontsize=9.8)
    ax2.tick_params(labelsize=8.8)
    ax2.set_xlim(0.168, 0.365)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.93, edgecolor="#CCCCCC", fontsize=7.8, ncol=1)

    out = fig_dir / "fig_channel_energy.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_fig8_theory_debt(fig_dir: Path):
    df_t2 = pd.read_csv(DOCS / "theory_debt_theorem2.csv")
    df_p3 = pd.read_csv(DOCS / "theory_debt_prop3.csv")
    df_in = pd.read_csv(DOCS / "theory_debt_intel.csv")

    fig, axes = plt.subplots(2, 2, figsize=(5.6, 4.05), constrained_layout=True)

    # (a) N=30, B=4 adversarial worst-case gap vs w_debt
    ax = axes[0, 0]
    s30 = df_t2[(df_t2.N == 30) & (df_t2.B == 4)]
    for gc, col, mk, ls, lab in [
        (0.0, GREEN, "o", "-", "Accum. ($c=0$) obs. = bound"),
        (2.0, BLUE, "s", "-", "Accum. ($c=2$) observed"),
    ]:
        sub = s30[s30.grace_c == gc].sort_values("w_debt")
        ax.plot(sub["w_debt"], sub["observed_max_gap"], color=col, marker=mk, linestyle=ls, linewidth=1.9, label=lab)
        if gc == 2.0:
            ax.plot(sub["w_debt"], sub["theorem_bound"], color=DARK, marker="^", linestyle="--", linewidth=1.5,
                    label="Theorem 2 bound ($c=2$)")
    ax.set_title(r"(a) Gap vs. $w_{\mathrm{debt}}$ ($N{=}30, B{=}4$)", fontsize=9.5)
    ax.set_xlabel(r"Payload debt weight $w_{\mathrm{debt}}^{\mathrm{pay}}$", fontsize=8.8)
    ax.set_ylabel("Worst gap (slots)", fontsize=8.8)
    ax.tick_params(labelsize=7.8)
    ax.set_xticks([0.25, 0.5, 1.0, 2.0])
    ax.set_ylim(15, 270)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=7.0)

    # (b) Scaling across (N, B) at w_debt=1.0
    ax = axes[0, 1]
    sw1 = df_t2[df_t2.w_debt == 1.0].sort_values(["N", "grace_c"])
    labels = ["(10,2)", "(20,4)", "(30,4)", "(50,4)"]
    x = np.arange(len(labels))
    w = 0.25
    obs0 = sw1[sw1.grace_c == 0.0]["observed_max_gap"].to_numpy()
    obs2 = sw1[sw1.grace_c == 2.0]["observed_max_gap"].to_numpy()
    bnd2 = sw1[sw1.grace_c == 2.0]["theorem_bound"].to_numpy()
    ax.bar(x - w, obs0, width=w, color=GREEN, label="Obs. = Bound ($c=0$)")
    ax.bar(x, obs2, width=w, color=BLUE, label="Observed ($c=2$)")
    ax.bar(x + w, bnd2, width=w, color=GRAY, alpha=0.75, label="Theorem 2 bound ($c=2$)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title(r"(b) Scaling across $(N, B)$ ($w_{\mathrm{debt}}{=}1$)", fontsize=9.5)
    ax.set_xlabel(r"Config $(N, B)$", fontsize=8.8)
    ax.set_ylabel("Max gap (slots)", fontsize=8.8)
    ax.tick_params(labelsize=8.0)
    ax.set_ylim(0, 162)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=7.0)

    # (c) Proposition 4 bounded deficit wait vs t0
    ax = axes[1, 0]
    p3_styles = [
        (1.0, RED, "o", "--", r"$w=1 \leq \Delta V$ (hits cap 2000)"),
        (2.0, ORANGE, "s", "-.", r"$w=2$ observed vs. LB"),
        (5.0, BLUE, "^", "-", r"$w=5$ observed vs. LB"),
    ]
    for wd, col, mk, ls, lab in p3_styles:
        sub = df_p3[df_p3.w_debt == wd].sort_values("t0")
        ax.plot(sub["t0"], sub["observed_wait"], color=col, marker=mk, linestyle=ls, linewidth=1.9, label=lab)
        if wd > 1.0:
            ax.plot(sub["t0"], sub["lower_bound"], color=col, linestyle=":", linewidth=1.3, alpha=0.8)
    ax.set_title(r"(c) Bounded deficit vs. $t_0$ (Prop. 4)", fontsize=9.5)
    ax.set_xlabel(r"Start age $t_0$ (slots)", fontsize=8.8)
    ax.set_ylabel("Wait (cap 2000)", fontsize=8.8)
    ax.tick_params(labelsize=8.0)
    ax.legend(loc="center left", frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=7.0)

    # (d) Real Intel 50-window trace: worst_max_age & mean_loss
    ax = axes[1, 1]
    order = ["VoU (no debt)", "CAW-VoU (bounded)", "CAW-VoU (accum, c=0)", "CAW-VoU (accum, c=2)"]
    short = ["VoU\n(no debt)", "Bounded\ndeficit", "Accum.\n($c=0$)", "CAW-VoU\n($c=2$)"]
    cols = [GRAY, ORANGE, GREEN, BLUE]
    df_in = df_in.set_index("variant").loc[order].reset_index()
    xi = np.arange(len(order))
    thm2_ceil = int(df_t2[(df_t2.N == 30) & (df_t2.B == 4) & (df_t2.w_debt == 1.0) & (df_t2.grace_c == 2.0)]["theorem_bound"].iloc[0])
    bars = ax.bar(xi, df_in["worst_max_age"], width=0.52, color=cols, alpha=0.88)
    for idx_b, (b, val) in enumerate(zip(bars, df_in["worst_max_age"])):
        # Annotate observed selection gaps on accum. bars so physical age > ceil is not misread as a violation
        sel_gap = int(df_in.loc[idx_b, "worst_service_age"])
        lbl = f"{int(val)}\n(sel. {sel_gap})" if idx_b >= 2 else f"{int(val)}"
        y_txt = 12 if idx_b == 2 else (val + 14 if idx_b == 3 else val + 6)
        ax.text(b.get_x() + b.get_width() / 2, y_txt, lbl, ha="center", va="bottom",
                fontsize=7.2 if idx_b >= 2 else 7.8,
                bbox=dict(boxstyle="round,pad=0.1", facecolor="white", edgecolor="none", alpha=0.88))
    ax.axhline(thm2_ceil, color=BLUE, linestyle="--", linewidth=1.2, alpha=0.85, zorder=2,
               label=f"Thm. 2 gap ($c=2$: {thm2_ceil})")
    ax.set_xticks(xi)
    ax.set_xticklabels(short, fontsize=7.6)
    ax.set_ylabel("Worst phys. age (slots)", fontsize=8.8)
    ax.tick_params(axis="y", labelsize=8.0)
    ax.set_ylim(0, 355)
    ax.set_title("(d) Intel 50-win. age & loss", fontsize=9.5)

    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.plot(xi, df_in["mean_loss"], color=RED, marker="D", linewidth=1.8, markersize=5.5, label="Mean Loss")
    ax_r.set_ylabel(r"Mean loss ($\downarrow$)", color=RED, fontsize=8.8)
    ax_r.tick_params(axis="y", colors=RED, labelsize=8.0)
    ax_r.set_ylim(0, 0.0175)
    offsets = [(0, -14), (0, 11), (0, 12), (0, 11)]
    for idx, val in enumerate(df_in["mean_loss"]):
        ax_r.annotate(f"{val:.4f}", (xi[idx], val), textcoords="offset points", xytext=offsets[idx],
                      ha="center", va="center", fontsize=7.4, color=RED,
                      bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.88))
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=6.8)

    out = fig_dir / "fig_theory_debt.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def main():
    ap = argparse.ArgumentParser(description="Generate archived real-trace summary PDF figures from docs/*.csv.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_FIG_DIR,
                    help="Output directory for generated PDF figures (default: figures/)")
    args = ap.parse_args()
    fig_dir = args.out_dir
    fig_dir.mkdir(parents=True, exist_ok=True)
    _setup_rc()
    plot_fig4_sensitivity(fig_dir)
    plot_fig6_volatile_crossover(fig_dir)
    plot_fig7_channel_energy(fig_dir)
    plot_fig8_theory_debt(fig_dir)


if __name__ == "__main__":
    main()
