"""
Generate clean, publication-ready, IEEE two-column figures (7.16 in wide)
with large legible typography, external legends, and zero overlapping text.
"""

from __future__ import annotations
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(os.path.dirname(BASE_DIR), "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# Consistent IEEE-ready typography and color-blind-safe palette
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.6,
    "axes.linewidth": 0.8,
    "grid.linewidth": 0.5,
    "grid.alpha": 0.35,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_BLUE = "#2B5B9E"
C_ORANGE = "#E07A22"
C_GREEN = "#258A5B"
C_RED = "#C83737"
C_PURPLE = "#7A4B9E"
C_GRAY = "#6E6E6E"


def load_json(name: str):
    with open(os.path.join(RES_DIR, name), "r") as f:
        return json.load(f)


def make_fig_robustness_delay():
    sa = load_json("suite_a_summary.json")
    sb = load_json("suite_b_summary.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 3.05), dpi=300)
    plt.subplots_adjust(wspace=0.34, top=0.73, bottom=0.18, left=0.08, right=0.92)

    # --- Panel (a): Suite A relative loss ratio vs CAW-VoU ---
    sc_keys = ["A1_Nonlinear", "A2_Nonstationary", "A3_ParamMismatch", "A4_StateDepChannel"]
    sc_labels = ["Nonlinear\nRunaway", "Nonstat.\nDrift", "Param.\nMismatch", "State-Dep.\nChannel"]
    pols = ["CAW-VoU", "CAW-VoU-nodebt", "MaxWeight-VoU", "MaxAoI", "AoII-belief"]
    pol_labels = ["CAW-VoU", "CAW (no debt)", "MaxWeight-VoU", "MaxAoI", "AoII-belief"]
    colors = [C_BLUE, C_GREEN, C_PURPLE, C_ORANGE, C_RED]

    x = np.arange(len(sc_keys))
    width = 0.155
    for idx, (pol, plab, col) in enumerate(zip(pols, pol_labels, colors)):
        ratios = []
        errs = []
        for sk in sc_keys:
            base = sa["scenarios"][sk]["CAW-VoU"]["loss_mean"]
            val = sa["scenarios"][sk][pol]["loss_mean"]
            ci = sa["scenarios"][sk][pol]["loss_t_ci95"]
            ratios.append(val / base)
            errs.append(ci / base)
        offset = (idx - 2.0) * width
        ax1.bar(
            x + offset, ratios, width=width * 0.92, label=plab, color=col,
            yerr=errs, capsize=1.8, error_kw={"elinewidth": 0.7, "ecolor": "#333333"},
            edgecolor="white", linewidth=0.4, zorder=3
        )

    ax1.axhline(1.0, color=C_BLUE, linestyle="--", linewidth=0.8, alpha=0.6, zorder=2)
    ax1.set_yscale("log")
    ax1.set_ylim(0.7, 15.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(sc_labels)
    ax1.set_ylabel("Loss Ratio vs. CAW-VoU (log, $\\downarrow$)")
    ax1.set_title("(a) Model-Mismatch & Non-Ideal Stress Tests", pad=34)
    ax1.grid(axis="y", zorder=0)
    ax1.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3,
        frameon=False, columnspacing=0.8, handletextpad=0.4
    )

    # --- Panel (b): Suite B debt weight vs detection delay & max physical age ---
    rows = [r for r in sb["multi_excursion_delay"] if r["c_grace"] == 2.0]
    ws = [r["w_debt_pay"] for r in rows]
    x2 = np.arange(len(ws))
    dd_mean = [r["det_delay_mean"] for r in rows]
    dd_ci = [r["det_delay_ci95"] for r in rows]
    dd_p95 = [r["det_delay_p95_mean"] for r in rows]
    phys_age = [r["max_phys_age_mean"] for r in rows]
    sel_gap = [r["max_sel_gap_overall"] for r in rows]

    l1 = ax2.errorbar(
        x2, dd_mean, yerr=dd_ci, fmt="-o", color=C_BLUE, markersize=4.5,
        capsize=2.5, linewidth=1.4, label="Mean det. delay (slots)"
    )
    l2 = ax2.plot(
        x2, dd_p95, "--s", color=C_ORANGE, markersize=4.0,
        linewidth=1.2, label="P95 det. delay (slots)"
    )
    ax2.set_xticks(x2)
    ax2.set_xticklabels([f"{w:g}" for w in ws])
    ax2.set_xlabel("Payload Debt Weight $w_{\\mathrm{debt}}^{\\mathrm{pay}}$ ($c{=}2$)")
    ax2.set_ylabel("Excursion Detection Delay (slots, $\\downarrow$)", color=C_BLUE)
    ax2.tick_params(axis="y", labelcolor=C_BLUE)
    ax2.set_ylim(0.0, 9.5)
    ax2.grid(axis="y", zorder=0)
    ax2.set_title("(b) Safety Delay vs. Starvation Trade-Off", pad=34)

    ax2r = ax2.twinx()
    l3 = ax2r.plot(
        x2, phys_age, "-^", color=C_RED, markersize=4.8,
        linewidth=1.3, label="Mean max phys. age"
    )
    l4 = ax2r.plot(
        x2, sel_gap, ":d", color=C_GREEN, markersize=4.2,
        linewidth=1.2, label="Max sel. gap (Thm. 2)"
    )
    ax2r.set_ylabel("Age / Selection Gap (slots, $\\downarrow$)", color=C_RED)
    ax2r.tick_params(axis="y", labelcolor=C_RED)
    ax2r.set_ylim(0, 270)

    # Combined external legend above panel (b)
    lines = [l1, l2[0], l3[0], l4[0]]
    labels = [l.get_label() for l in lines]
    ax2.legend(
        lines, labels, loc="lower center", bbox_to_anchor=(0.54, 1.01),
        ncol=2, frameon=False, columnspacing=0.8, handletextpad=0.4
    )

    out_path = os.path.join(FIG_DIR, "fig_robustness_delay.pdf")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out_path)


def make_fig_scalability_energy():
    sc = load_json("suite_c_summary.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 3.00), dpi=300)
    plt.subplots_adjust(wspace=0.38, top=0.73, bottom=0.18, left=0.08, right=0.92)

    # --- Panel (a): Runtime & Peak Memory Scaling (N = 30 .. 1000) ---
    srows = sc["scalability"]
    Ns = [r["N"] for r in srows]
    mean_ms = [r["mean_ms"] for r in srows]
    p99_ms = [r["p99_ms"] for r in srows]
    mem_mb = [r["peak_mem_MB"] for r in srows]

    l1 = ax1.plot(Ns, mean_ms, "-o", color=C_BLUE, markersize=4.5, linewidth=1.4, label="Mean runtime (ms)")
    l2 = ax1.plot(Ns, p99_ms, "--s", color=C_ORANGE, markersize=4.0, linewidth=1.2, label="P99 runtime (ms)")
    ax1.set_xlabel("Number of Sensors $N$ (proportional $B$)")
    ax1.set_ylabel("Per-Slot Latency (ms, $\\downarrow$)", color=C_BLUE)
    ax1.tick_params(axis="y", labelcolor=C_BLUE)
    ax1.set_ylim(0, 0.90)
    ax1.set_xlim(0, 1050)
    ax1.grid(True, zorder=0)
    ax1.set_title("(a) Runtime & Dynamic Memory Scaling", pad=34)

    ax1r = ax1.twinx()
    l3 = ax1r.plot(Ns, mem_mb, ":^", color=C_GREEN, markersize=4.5, linewidth=1.3, label="Peak traced mem. (MB)")
    ax1r.set_ylabel("Peak Traced Memory (MB)", color=C_GREEN)
    ax1r.tick_params(axis="y", labelcolor=C_GREEN)
    ax1r.set_ylim(0, 3.6)

    lines = l1 + l2 + l3
    labels = [l.get_label() for l in lines]
    ax1.legend(
        lines, labels, loc="lower center", bbox_to_anchor=(0.5, 1.01),
        ncol=2, frameon=False, columnspacing=0.8, handletextpad=0.4
    )

    # --- Panel (b): CC2420 WuR Energy Savings Sensitivity ---
    # Sweep P_wur from 0.5 to 12 uW for false wake = 0%, 5%, 15%
    from caw_vou_sim import SimConfig
    import sys
    sys.path.insert(0, BASE_DIR)
    from run_experiments import radio_energy_model

    p_wurs = np.linspace(0.5, 12.0, 50)
    for fw, col, ls, lab in [
        (0.0, C_BLUE, "-", "False wake $f_{\\mathrm{fw}}{=}0\\%$"),
        (0.05, C_ORANGE, "--", "False wake $f_{\\mathrm{fw}}{=}5\\%$"),
        (0.15, C_RED, ":", "False wake $f_{\\mathrm{fw}}{=}15\\%$"),
    ]:
        savs = []
        for pw in p_wurs:
            e44, ep = radio_energy_model(30, 4, 4, P_wur_uW=float(pw), t_wu_ms=2.0, false_wake_prob=fw)
            savs.append(100.0 * (1.0 - e44 / ep))
        ax2.plot(p_wurs, savs, linestyle=ls, color=col, linewidth=1.5, label=lab)

    ax2.axhline(0.0, color="#333333", linestyle="-", linewidth=0.8, alpha=0.7)
    # Mark nominal point (2 uW, +38.6%)
    ax2.scatter([2.0], [38.6], color=C_BLUE, s=36, zorder=5)
    ax2.annotate(
        "Nominal (2 $\\mu$W)\n+38.6%",
        xy=(2.0, 38.6), xytext=(3.6, 36.0),
        fontsize=7.3, color=C_BLUE, fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": C_BLUE, "lw": 0.9},
    )
    # Mark break-even (~6.5 uW)
    ax2.scatter([6.48], [0.0], color=C_GRAY, s=26, zorder=5)
    ax2.annotate(
        "Break-even\n$\\approx 6.5\\,\\mu$W",
        xy=(6.48, 0.0), xytext=(7.2, 13.0),
        fontsize=7.3, color="#444444",
        arrowprops={"arrowstyle": "->", "color": "#444444", "lw": 0.8},
    )
    ax2.set_xlabel("WuR Standby Power $P_{\\mathrm{WuR}}$ ($\\mu$W)")
    ax2.set_ylabel("Modeled Savings vs. All-Push (%)")
    ax2.set_xlim(0.2, 12.2)
    ax2.set_ylim(-55, 60)
    ax2.grid(True, zorder=0)
    ax2.set_title("(b) CC2420 WuR Radio-Energy Sensitivity", pad=34)
    ax2.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2,
        frameon=False, columnspacing=0.8, handletextpad=0.4
    )

    out_path = os.path.join(FIG_DIR, "fig_scalability_energy.pdf")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out_path)


def make_fig_thm2_validation():
    sb = load_json("suite_b_summary.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.95), dpi=300)
    plt.subplots_adjust(wspace=0.28, top=0.73, bottom=0.18, left=0.08, right=0.97)

    # --- Panel (a): Adversarial worst selection gap vs w_debt ---
    aw = sb["adversarial_vs_w"]
    ws = [r["w_debt"] for r in aw]
    x = np.arange(len(ws))
    ax1.plot(x, [r["H_c2"] for r in aw], "--^", color="#222222", markersize=5.0, linewidth=1.3, label="Thm. 2 bound ($c{=}2$)")
    ax1.plot(x, [r["obs_c2"] for r in aw], "-s", color=C_BLUE, markersize=5.0, linewidth=1.5, label="Observed ($c{=}2$)")
    ax1.plot(x, [r["H_c0"] for r in aw], ":d", color=C_GRAY, markersize=4.5, linewidth=1.1, label="Thm. 2 bound ($c{=}0$)")
    ax1.plot(x, [r["obs_c0"] for r in aw], "-o", color=C_GREEN, markersize=4.5, linewidth=1.4, label="Observed ($c{=}0$)")

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{w:g}" for w in ws])
    ax1.set_xlabel("Payload Debt Weight $w_{\\mathrm{debt}}^{\\mathrm{pay}}$ ($N{=}30, B{=}4$)")
    ax1.set_ylabel("Worst Selection Gap (slots)")
    ax1.set_ylim(0, 260)
    ax1.grid(True, zorder=0)
    ax1.set_title("(a) Adversarial Gap vs. Debt Weight", pad=34)
    ax1.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2,
        frameon=False, columnspacing=0.9, handletextpad=0.4
    )

    # --- Panel (b): Adversarial worst selection gap across (N, B) ---
    anb = sb["adversarial_vs_nb"]
    nb_labels = [f"({r['N']},{r['B']})" for r in anb]
    x2 = np.arange(len(anb))
    w = 0.24
    b1 = ax2.bar(x2 - w, [r["obs_c0"] for r in anb], width=w * 0.92, color=C_GREEN, label="Obs. ($c{=}0$)", zorder=3)
    b2 = ax2.bar(x2, [r["obs_c2"] for r in anb], width=w * 0.92, color=C_BLUE, label="Obs. ($c{=}2$)", zorder=3)
    b3 = ax2.bar(x2 + w, [r["H_c2"] for r in anb], width=w * 0.92, color="#888888", label="Thm. 2 bound ($c{=}2$)", zorder=3)

    for bars in (b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0, h + 2.5, f"{int(h)}",
                ha="center", va="bottom", fontsize=6.6, color="#333333"
            )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(nb_labels)
    ax2.set_xlabel("Network Configuration $(N, B)$ ($w_{\\mathrm{debt}}{=}1.0$)")
    ax2.set_ylabel("Worst Selection Gap (slots)")
    ax2.set_ylim(0, 145)
    ax2.grid(axis="y", zorder=0)
    ax2.set_title("(b) Adversarial Gap vs. $(N, B)$ Scaling", pad=24)
    ax2.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3,
        frameon=False, columnspacing=0.8, handletextpad=0.4
    )

    out_path = os.path.join(FIG_DIR, "fig_thm2_validation.pdf")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out_path)


if __name__ == "__main__":
    make_fig_robustness_delay()
    make_fig_scalability_energy()
    make_fig_thm2_validation()
