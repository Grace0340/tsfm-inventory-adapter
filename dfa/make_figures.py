"""Figures, built directly from the result files.

Fig2  savings in every test window (main world and fresh sample)
Fig3  forest plot of paired differences in all settings: DFA-S against the scalar, DFA and PPO
Fig4  test cost by recovery method in five worlds
Fig5  savings by quartiles of series characteristics (needs facts.json)
FigA1 share of zero orders during training
"""
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from make_tables import RES, by_window, cost, saving, sv

HERE = Path(__file__).resolve().parent
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7.5, "axes.titlesize": 8,
                     "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42, "legend.frameon": False})
S = "full+segments"
C = {S: "#0B4F8A", "full": "#E08A1E", "segments": "#8C8C8C", "PPO": "#7A4B9C", "direct": "#4C9A6A", "scalar": "#8C8C8C"}
NAME = {S: "DFA-S", "full": "DFA", "segments": "Segment-wise scalar", "PPO": "PPO", "direct": "End-to-end policy", "scalar": "Global scalar"}
WIDTH = 6.85


def save(fig, name):
    fig.savefig(HERE / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(HERE / f"_{name}.png", dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", name)


def windows():
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.35), sharey=True)
    for ax, w, title in zip(axes, ("main", "fresh"), ("a  Main world", "b  Fresh sample")):
        for j, m in enumerate(["segments", "direct", "PPO", "full", S]):
            run = f"base_{w}" if m == "PPO" else w
            r, x = cost(run, "scalar"), cost(run, m)
            v = np.array([saving(r[i], x[i]) for i in range(6)])
            pos = np.arange(6) + 0.13 * (j - 2)
            ax.errorbar(pos, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="o", ms=3.4 if m != S else 4.2, color=C[m], elinewidth=0.9, label=NAME[m])
        ax.axhline(0, color="0.3", lw=0.6)
        ax.set_xticks(range(6), ["41–49", "50–58", "59–67", "68–76", "77–85", "86–94"])
        ax.set_xlabel("Scored days of the test window")
        ax.set_title(title, loc="left", fontweight="bold")
    axes[0].set_ylabel("Saving over global scalar (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.06), handletextpad=0.2, columnspacing=1.4)
    fig.tight_layout(w_pad=1.5)
    save(fig, "Fig2")


SETTINGS = [("Main", "main"), ("Fresh sample", "fresh"), ("10% stocked-out hours", "oos10"), ("30% stocked-out hours", "oos30"), ("Shelf life 2 days", "m2"), ("Shelf life 5 days", "m5"),
            ("Waste cost 0.25", "waste025"), ("Waste cost 1.0", "waste100"), ("Lead time 1 day", "lead1"), ("Lead time 3 days", "lead3"), None,
            ("Day-specific profiles, mild", "mis1"), ("Day-specific profiles, strong", "mis2"), ("Shifted peaks", "peak"), ("Promotion-dependent profiles", "promo"),
            ("Stochastic substitution", "subst"), ("Parametric demand", "param"), ("Parametric, 430 days", "year")]


def forest():
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 3.5), sharey=True, gridspec_kw={"width_ratios": [1, 1, 1]})
    for ax, ref, title in zip(axes, ("scalar", "full", "PPO"), ("a  vs. global scalar", "b  vs. DFA", "c  vs. PPO")):
        for y, s in enumerate(SETTINGS):
            if s is None:
                continue
            run = f"base_{s[1]}" if ref == "PPO" else s[1]
            if not (RES / f"roll_{run}.npz").exists():
                continue
            v = sv(run, S, ref)
            col = C[S] if v[1] > 0 else "#B5342B" if v[2] < 0 else "0.5"
            ax.errorbar(v[0], y, xerr=[[v[0] - v[1]], [v[2] - v[0]]], fmt="o", ms=3.6, color=col, elinewidth=1)
        ax.axvline(0, color="0.3", lw=0.6)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlabel("Paired saving of DFA-S (%)")
        ax.grid(axis="y", color="0.92", lw=0.5)
        ax.set_axisbelow(True)
    axes[0].set_xlim(-0.5, 9.5)
    axes[0].set_yticks([i for i, s in enumerate(SETTINGS) if s], [s[0] for s in SETTINGS if s])
    axes[0].invert_yaxis()
    fig.tight_layout(w_pad=1.0)
    save(fig, "Fig3")


def recovery():
    fig, ax = plt.subplots(figsize=(WIDTH * 0.8, 2.4))
    worlds = [("Main", "main"), ("Day-specific\nprofiles, mild", "mis1"), ("Day-specific\nprofiles, strong", "mis2"), ("Promotion-dep.\nprofiles", "promo"), ("Parametric\ndemand", "param")]
    cols = {"": "#0B4F8A", "_tilt": "#6FA8D6", "_tobit": "#E08A1E", "truth": "0.55"}
    labels = {"": "Profile", "_tilt": "Tilted profile", "_tobit": "Censored regression", "truth": "True demand as labels"}
    for i, (_, w) in enumerate(worlds):
        for j, k in enumerate(cols):
            run = f"truth_{w}" if k == "truth" else w + k
            if not (RES / f"roll_{run}.npz").exists():
                continue
            x = i + 0.19 * (j - 1.5)
            a, b = cost(run, "scalar").sum() / 1000, cost(run, S).sum() / 1000
            ax.plot([x, x], [a, b], color=cols[k], lw=1.1, zorder=1)
            ax.scatter(x, a, s=17, facecolor="white", edgecolor=cols[k], lw=1.1, zorder=2)
            ax.scatter(x, b, s=17, color=cols[k], zorder=2)
    for k in cols:
        ax.scatter([], [], s=17, color=cols[k], label=labels[k])
    ax.scatter([], [], s=17, facecolor="white", edgecolor="0.2", label="Global scalar")
    ax.scatter([], [], s=17, color="0.2", label="DFA-S")
    ax.set_xticks(range(5), [x[0] for x in worlds])
    ax.set_ylabel("Test cost (thousand)")
    ax.set_ylim(110, 215)
    ax.legend(ncol=1, loc="center left", bbox_to_anchor=(1.0, 0.5), handletextpad=0.2)
    save(fig, "Fig4")


def types():
    facts = json.load(open(RES / "facts.json"))["types"]["main"]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.2), sharey=True)
    for ax, (g, title) in zip(axes, [("volume", "a  Mean recovered demand"), ("stockout", "b  Stocked-out share"), ("cv", "c  Variability of demand")]):
        for j, m in enumerate(["segments", "full", S]):
            v = np.array([row[m] for row in facts[g]])
            ax.errorbar(np.arange(4) + 0.16 * (j - 1), v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="o", ms=3.8, color=C[m], elinewidth=0.9, label=NAME[m])
        ax.axhline(0, color="0.3", lw=0.6)
        ax.set_xticks(range(4), ["Q1\n(low)", "Q2", "Q3", "Q4\n(high)"])
        ax.set_title(title, loc="left", fontweight="bold")
    axes[0].set_ylabel("Saving over global scalar (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07), handletextpad=0.2)
    fig.tight_layout(w_pad=1.2)
    save(fig, "Fig5")


def zero_orders():
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH * 0.75, 2.0), sharey=True)
    for ax, w, title in zip(axes, ("main", "param"), ("a  Main world", "b  Parametric demand")):
        info = json.load(open(RES / f"roll_extra_{w}.json"))["windows"]
        for k, col, lab in [("relu", C[S], "Zero-shot initialisation"), ("random init", C["full"], "Random initialisation")]:
            for i, v in enumerate(info.values()):
                t = v["zero_orders_training"][k]
                ax.plot(np.arange(len(t)) * 25, 100 * np.array(t), color=col, lw=0.9, alpha=0.8, label=lab if i == 0 else None)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlabel("Training iteration")
        ax.set_ylim(0, 5)
    axes[0].set_ylabel("Zero orders (%)")
    axes[1].legend(loc="upper right")
    fig.tight_layout()
    save(fig, "FigA1")


if __name__ == "__main__":
    windows()
    forest()
    recovery()
    zero_orders()
    if (RES / "facts.json").exists():
        types()
