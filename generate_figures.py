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
FIG_DIR = os.path.join(BASE_DIR, "figures")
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

    # --- Panel (a): Suite A mean loss (log scale) ---
    sc_keys = ["A1_Nonlinear", "A2_Nonstationary", "A3_ParamMismatch", "A4_StateDepChannel"]
    sc_labels = ["Nonlinear\nRunaway", "Nonstat.\nDrift", "Param.\nMismatch", "State-Dep.\nChannel"]
    pols = ["CAW-VoU", "CAW-VoU-nodebt", "MaxWeight-VoU", "MaxAoI", "AoII-belief"]
    pol_labels = ["CAW-VoU", "CAW (no debt)", "MaxWeight-VoU", "MaxAoI", "AoII-belief"]
    colors = [C_BLUE, C_GREEN, C_PURPLE, C_ORANGE, C_RED]

    x = np.arange(len(sc_keys))
    width = 0.155
    for idx, (pol, plab, col) in enumerate(zip(pols, pol_labels, colors)):
        vals = []
        errs = []
        for sk in sc_keys:
            val = sa["scenarios"][sk][pol]["loss_mean"]
            ci = sa["scenarios"][sk][pol]["loss_t_ci95"]
            vals.append(val)
            errs.append(ci)
        offset = (idx - 2.0) * width
        ax1.bar(
            x + offset, vals, width=width * 0.92, label=plab, color=col,
            yerr=errs, capsize=1.8, error_kw={"elinewidth": 0.7, "ecolor": "#333333"},
            edgecolor="white", linewidth=0.4, zorder=3
        )

    ax1.set_yscale("log")
    all_vals = [sa["scenarios"][sk][p]["loss_mean"] for sk in sc_keys for p in pols]
    ax1.set_ylim(min(1e-3, min(all_vals) * 0.5), max(0.7, max(all_vals) * 1.6))
    ax1.set_xticks(x)
    ax1.set_xticklabels(sc_labels)
    ax1.set_ylabel("Mean loss (log scale)")
    ax1.set_title("(a) Model-Mismatch & Non-Ideal Stress Tests", pad=34)
    ax1.grid(axis="y", zorder=0)
    ax1.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3,
        frameon=False, columnspacing=0.8, handletextpad=0.4
    )

    # --- Panel (b): Suite B physical-episode detection outcomes (fixed physical denominator) ---
    rows = [r for r in sb["multi_excursion_delay"] if r["c_grace"] == 2.0]
    ws = [r["w_debt_pay"] for r in rows]
    x2 = np.arange(len(ws))
    dd_mean = [r["cond_delay_mean"] for r in rows]
    dd_p95 = [r["cond_delay_p95"] for r in rows]
    det_pct = [r["detected_pct"] for r in rows]

    l1 = ax2.plot(
        x2, dd_mean, "-o", color=C_BLUE, markersize=4.5,
        linewidth=1.5, label="Conditional mean"
    )
    l2 = ax2.plot(
        x2, dd_p95, "--s", color=C_ORANGE, markersize=4.2,
        linewidth=1.3, label="Conditional p95"
    )
    ax2.set_xticks(x2)
    ax2.set_xticklabels([f"{w:g}" for w in ws])
    ax2.set_xlabel("Payload debt weight ($c = 2$)")
    ax2.set_ylabel("Delay among detected episodes (slots)")
    ax2.set_ylim(0.0, max(8.8, max(dd_p95) * 1.15))
    ax2.grid(axis="y", zorder=0)
    ax2.set_title("(b) Physical-Episode Detection Outcomes", pad=34)

    ax2r = ax2.twinx()
    l3 = ax2r.plot(
        x2, det_pct, ":^", color=C_GREEN, markersize=4.8,
        linewidth=1.4, label="Detected (%)"
    )
    ax2r.set_ylabel("Episodes detected (%)", color=C_GREEN)
    ax2r.tick_params(axis="y", labelcolor=C_GREEN)
    ax2r.set_ylim(0.0, 105.0)

    # Combined external legend above panel (b)
    lines = l1 + l2 + l3
    labels = [l.get_label() for l in lines]
    ax2.legend(
        lines, labels, loc="lower center", bbox_to_anchor=(0.5, 1.01),
        ncol=2, frameon=False, columnspacing=0.9, handletextpad=0.4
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
    l2 = ax1.plot(Ns, p99_ms, "--s", color=C_ORANGE, markersize=4.0, linewidth=1.2, label="p99 runtime (ms)")
    ax1.set_xlabel("Number of Sensors $N$ (proportional $B$)")
    ax1.set_ylabel("Per-Slot Latency (ms, $\\downarrow$)", color=C_BLUE)
    ax1.tick_params(axis="y", labelcolor=C_BLUE)
    ax1.set_ylim(0, max(1.35, max(p99_ms) * 1.15))
    ax1.set_xlim(0, max(Ns) * 1.05)
    ax1.grid(True, zorder=0)
    ax1.set_title("(a) Runtime & Dynamic Memory Scaling", pad=34)

    ax1r = ax1.twinx()
    l3 = ax1r.plot(Ns, mem_mb, ":^", color=C_GREEN, markersize=4.5, linewidth=1.3, label="Peak traced mem. (MiB)")
    ax1r.set_ylabel("Peak traced memory (MiB)", color=C_GREEN)
    ax1r.tick_params(axis="y", labelcolor=C_GREEN)
    ax1r.set_ylim(0, max(3.6, max(mem_mb) * 1.2))

    lines = l1 + l2 + l3
    labels = [l.get_label() for l in lines]
    ax1.legend(
        lines, labels, loc="lower center", bbox_to_anchor=(0.5, 1.01),
        ncol=2, frameon=False, columnspacing=0.8, handletextpad=0.4
    )

    # --- Panel (b): CC2420 WuR Energy Savings Sensitivity ---
    # Sweep P_wur from 0.5 to 12 uW for false wake = 0%, 5%, 15%
    import sys
    sys.path.insert(0, BASE_DIR)
    from caw_vou_sim import SimConfig
    from run_experiments import radio_energy_model

    cfg_nom = SimConfig()
    slot_sec = 30.0
    nom_p_wur = 2.0
    nom_t_wu = 2.0
    p_wurs = np.linspace(0.5, 12.0, 50)
    for fw, col, ls, lab in [
        (0.0, C_BLUE, "-", "False wake $f_{\\mathrm{fw}}{=}0\\%$"),
        (0.05, C_ORANGE, "--", "False wake $f_{\\mathrm{fw}}{=}5\\%$"),
        (0.15, C_RED, ":", "False wake $f_{\\mathrm{fw}}{=}15\\%$"),
    ]:
        savs = []
        for pw in p_wurs:
            e44, ep = radio_energy_model(
                cfg_nom.N, cfg_nom.B_pr, cfg_nom.B_pay,
                P_wur_uW=float(pw), t_wu_ms=nom_t_wu, false_wake_prob=fw, delta_t=slot_sec
            )
            savs.append(100.0 * (1.0 - e44 / ep))
        ax2.plot(p_wurs, savs, linestyle=ls, color=col, linewidth=1.5, label=lab)

    ax2.axhline(0.0, color="#333333", linestyle="-", linewidth=0.8, alpha=0.7)
    # Compute nominal point and exact analytical break-even from radio_energy_model
    e_nom, e_push_nom = radio_energy_model(
        cfg_nom.N, cfg_nom.B_pr, cfg_nom.B_pay,
        P_wur_uW=nom_p_wur, t_wu_ms=nom_t_wu, false_wake_prob=0.0, delta_t=slot_sec
    )
    nom_sav = 100.0 * (1.0 - e_nom / e_push_nom)
    e_zero_wur, _ = radio_energy_model(
        cfg_nom.N, cfg_nom.B_pr, cfg_nom.B_pay,
        P_wur_uW=0.0, t_wu_ms=nom_t_wu, false_wake_prob=0.0, delta_t=slot_sec
    )
    p_wur_be = ((e_push_nom - e_zero_wur) / slot_sec) * 1e3  # mW -> uW

    ax2.scatter([nom_p_wur], [nom_sav], color=C_BLUE, s=36, zorder=5)
    ax2.annotate(
        f"Nominal ({nom_p_wur:g} $\\mu$W)\n+{nom_sav:.1f}%",
        xy=(nom_p_wur, nom_sav), xytext=(3.6, 36.0),
        fontsize=7.3, color=C_BLUE, fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": C_BLUE, "lw": 0.9},
    )
    ax2.scatter([p_wur_be], [0.0], color=C_GRAY, s=26, zorder=5)
    ax2.annotate(
        f"Break-even\n$\\approx {p_wur_be:.1f}\\,\\mu$W",
        xy=(p_wur_be, 0.0), xytext=(7.2, 13.0),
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


def make_fig_thm1_validation():
    sb = load_json("suite_b_summary.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.95), dpi=300)
    plt.subplots_adjust(wspace=0.28, top=0.73, bottom=0.18, left=0.08, right=0.97)

    # --- Panel (a): Adversarial worst selection gap vs w_debt ---
    aw = sb["adversarial_vs_w"]
    ws = [r["w_debt"] for r in aw]
    x = np.arange(len(ws))
    ax1.plot(x, [r["H_c2"] for r in aw], "--^", color="#222222", markersize=5.0, linewidth=1.3, label="Bound ($c = 2$)")
    ax1.plot(x, [r["obs_c2"] for r in aw], "-s", color=C_BLUE, markersize=5.0, linewidth=1.5, label="Observed ($c = 2$)")
    ax1.plot(x, [r["H_c0"] for r in aw], ":d", color=C_GRAY, markersize=4.5, linewidth=1.1, label="Bound ($c = 0$)")
    ax1.plot(x, [r["obs_c0"] for r in aw], "-o", color=C_GREEN, markersize=4.5, linewidth=1.4, label="Observed ($c = 0$)")

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{w:g}" for w in ws])
    ax1.set_xlabel("Payload Debt Weight $w_{\\mathrm{debt}}^{\\mathrm{pay}}$ ($N = 30, B = 4$)")
    ax1.set_ylabel("Largest observed gap (slots)")
    ax1.set_ylim(0, max(260, max(r["H_c2"] for r in aw) * 1.12))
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
    b1 = ax2.bar(x2 - w, [r["obs_c0"] for r in anb], width=w * 0.92, color=C_GREEN, label="Obs. ($c = 0$)", zorder=3)
    b2 = ax2.bar(x2, [r["obs_c2"] for r in anb], width=w * 0.92, color=C_BLUE, label="Obs. ($c = 2$)", zorder=3)
    b3 = ax2.bar(x2 + w, [r["H_c2"] for r in anb], width=w * 0.92, color="#888888", label="Bound ($c = 2$)", zorder=3)

    for bars, dx in ((b2, -0.04), (b3, 0.04)):
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0 + dx, h + 2.5, f"{int(h)}",
                ha="center", va="bottom", fontsize=6.5, color="#333333"
            )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(nb_labels)
    ax2.set_xlabel("Network Configuration $(N, B)$ ($w_{\\mathrm{debt}}^{\\mathrm{pay}} = 1.0$)")
    ax2.set_ylabel("Largest observed gap (slots)")
    ax2.set_ylim(0, max(145, max(r["H_c2"] for r in anb) * 1.16))
    ax2.grid(axis="y", zorder=0)
    ax2.set_title("(b) Adversarial Gap vs. $(N, B)$ Scaling", pad=24)
    ax2.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3,
        frameon=False, columnspacing=0.8, handletextpad=0.4
    )

    out_path = os.path.join(FIG_DIR, "fig_thm1_validation.pdf")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out_path)


if __name__ == "__main__":
    make_fig_robustness_delay()
    make_fig_scalability_energy()
    make_fig_thm1_validation()
