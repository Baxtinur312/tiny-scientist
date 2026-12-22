#!/usr/bin/env python3
"""Generate publication-quality figures from measured Phase A & Phase B CSV/JSON results."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "docs" / "figures"


def setup_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#fafbfc",
        "axes.edgecolor": "#cbd5e1",
        "axes.grid": True,
        "grid.color": "#e2e8f0",
        "grid.linestyle": "--",
        "grid.alpha": 0.85,
        "font.size": 10.2,
        "axes.titlesize": 12.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.6,
        "legend.frameon": True,
        "legend.facecolor": "#ffffff",
        "legend.edgecolor": "#cbd5e1",
    })


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_phase_a() -> None:
    rows_cmp = load_csv(RESULTS / "phase_a_compare" / "metrics.csv")
    rows_no = load_csv(RESULTS / "phase_a_no_aux" / "metrics.csv")

    def avg_nll(rows, arch, samp):
        vals = [float(r["learned"]) for r in rows if r["arch"] == arch and r["sampling"] == samp]
        return float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0

    blind = float(rows_cmp[0]["blind"])
    exact = float(rows_cmp[0]["exact"])

    labels = [
        "Flat\nCausal",
        "History-\nBlind",
        "Axial\n(aux=0)",
        "Axial+Twins\n(aux=0)",
        "Axial\n(aux=0.25)",
        "Axial+Twins\n(aux=0.25)",
        "Exact\nBayes",
    ]
    means = [
        avg_nll(rows_cmp, "flat", "natural")[0],
        blind,
        avg_nll(rows_no, "axial", "natural")[0],
        avg_nll(rows_no, "axial", "twins")[0],
        avg_nll(rows_cmp, "axial", "natural")[0],
        avg_nll(rows_cmp, "axial", "twins")[0],
        exact,
    ]
    colors = ["#dc2626", "#94a3b8", "#38bdf8", "#0284c7", "#2563eb", "#059669", "#15803d"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8), dpi=160)
    x = np.arange(len(labels))
    bars = ax1.bar(x, means, 0.58, color=colors)
    ax1.axhline(exact, color="#15803d", ls="--", lw=1.2, alpha=0.8)
    ax1.axhline(blind, color="#64748b", ls=":", lw=1.2, alpha=0.8)
    ax1.bar_label(bars, fmt="%.3f", padding=3, fontsize=8.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylim(0.32, 0.76)
    ax1.set_ylabel("Unseen-Row Log Loss (nats, ↓ better)")
    ax1.set_title("Phase A: Belief Updating (3-Seed Mean, 192K Params)")

    # Panel B: Zero-shot size & Boolean OOD transfer across 3 seeds
    t_keys = [
        ("size_10x10", "Zero-Shot\n10×10"),
        ("size_12x12", "Zero-Shot\n12×12"),
        ("bool_and_or_not", "Boolean\nAND/OR/NOT"),
        ("bool_xor_majority_ood", "OOD Boolean\nXOR/Majority"),
    ]
    gaps = []
    for k, _ in t_keys:
        vals = []
        for s in (11, 22, 33):
            data = json.loads((RESULTS / "phase_a_compare" / f"axial-twins-{s}-transfer.json").read_text())
            vals.append(data[k]["gap"] * 100.0)
        gaps.append(float(np.mean(vals)))
    # Include in-distribution 8x8 first
    in_dist = float(np.mean([float(r["gap"]) * 100.0 for r in rows_cmp if r["arch"] == "axial" and r["sampling"] == "twins"]))
    t_labels = ["In-Dist\n8×8"] + [lbl for _, lbl in t_keys]
    t_vals = [in_dist] + gaps
    x2 = np.arange(len(t_labels))
    b2 = ax2.bar(x2, t_vals, 0.56, color=["#059669", "#2563eb", "#1d4ed8", "#0d9488", "#7c3aed"])
    ax2.bar_label(b2, fmt="%.1f%%", padding=3, fontsize=9)
    ax2.axhline(50.0, color="#dc2626", ls="--", lw=1.2, label="Phase A Gate (50%)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(t_labels, fontsize=9)
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Bayesian Gap Closed (%)")
    ax2.set_title("Zero-Shot Size & Unseen Boolean-Family Belief Transfer")
    ax2.legend(loc="lower right", fontsize=9)

    fig.tight_layout()
    fig.savefig(FIGURES / "phase_a_belief.png")
    plt.close(fig)


def plot_phase_b() -> None:
    baselines = json.loads((RESULTS / "phase_b" / "baselines.json").read_text(encoding="utf-8"))
    rows = load_csv(RESULTS / "phase_b" / "scores.csv")
    dev_ref = baselines["random_mixed_cost"]
    ood_ref = baselines["ood_xor_majority_mixed_cost"]

    def arm_mean(arm: str, col: str) -> float:
        vals = [float(r[col]) * 100.0 for r in rows if r["arm"] == arm]
        return float(np.mean(vals)) if vals else 0.0

    methods = [
        ("Random\nActions", dev_ref["random"] * 100, ood_ref["random"] * 100, "#94a3b8"),
        ("Cheap-Only\n/ B0 Plain", arm_mean("b0_plain_rloo", "dev_best"), arm_mean("b0_plain_rloo", "ood_bool_best"), "#f59e0b"),
        ("Learned\nGreedy/Cost", dev_ref["learned_eig_cost"] * 100, ood_ref["learned_eig_cost"] * 100, "#3b82f6"),
        ("B1-Pair\n(t=0 + RLOO)", arm_mean("b1_pair_t0", "dev_best"), arm_mean("b1_pair_t0", "ood_bool_best"), "#0891b2"),
        ("B1-Axial-PI\n(Upgraded)", arm_mean("b1_axial_pi", "dev_best"), arm_mean("b1_axial_pi", "ood_bool_best"), "#059669"),
        ("Exact DP\nUpper Bound", dev_ref["exact_dp"] * 100, ood_ref["exact_dp"] * 100, "#15803d"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), dpi=160)
    x = np.arange(len(methods))
    w = 0.36
    b1 = ax1.bar(x - w / 2, [m[1] for m in methods], w, color="#2563eb", label="Mixed-Cost Random (1,024 eps)")
    b2 = ax1.bar(x + w / 2, [m[2] for m in methods], w, color="#7c3aed", label="OOD XOR/Majority (1,024 eps)")
    ax1.bar_label(b1, fmt="%.1f", padding=2, fontsize=8.2)
    ax1.bar_label(b2, fmt="%.1f", padding=2, fontsize=8.2)
    ax1.axhline(dev_ref["learned_eig_cost"] * 100, color="#2563eb", ls=":", lw=1.1, alpha=0.8)
    ax1.axhline(dev_ref["exact_dp"] * 100, color="#15803d", ls="--", lw=1.1, alpha=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels([m[0] for m in methods], fontsize=8.5)
    ax1.set_ylim(25, 104)
    ax1.set_ylabel("Unique Identification Rate (%)")
    ax1.set_title("Phase B0 vs. Upgraded B1 Planning (3-Seed Mean)")
    ax1.legend(loc="lower right", fontsize=8.8)

    # Panel B: 5-Row Probe-B Trap Avoidance & Full 3-Step Solve Rate
    p_arms = [
        ("B0 Plain\nRLOO", "b0_plain_rloo"),
        ("B0 Prior=8\n(Greedy)", "b0_prior8_rloo"),
        ("B1-Pair\n(t=0)", "b1_pair_t0"),
        ("B1-Axial-PI\n(Upgraded)", "b1_axial_pi"),
    ]
    x2 = np.arange(len(p_arms))
    avoid = [arm_mean(a, "probe_b_avoid") for _, a in p_arms]
    solve = [arm_mean(a, "probe_b_id") for _, a in p_arms]
    p1 = ax2.bar(x2 - 0.18, avoid, 0.35, color="#059669", label="Avoids Trap Probe B (%)")
    p2 = ax2.bar(x2 + 0.18, solve, 0.35, color="#0284c7", label="3-Step Identification Rate (%)")
    ax2.bar_label(p1, fmt="%.1f", padding=2, fontsize=8.5)
    ax2.bar_label(p2, fmt="%.1f", padding=2, fontsize=8.5)
    ax2.axhline(80.0, color="#94a3b8", ls=":", lw=1.2, label="Random Tie-Break Baseline (80%)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for lbl, _ in p_arms], fontsize=9)
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Rate (%)")
    ax2.set_title("5-Row Probe-B Synergy Diagnostic (100 Permutations)")
    ax2.legend(loc="lower right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIGURES / "phase_b_planning.png")
    plt.close(fig)


def main() -> int:
    FIGURES.mkdir(parents=True, exist_ok=True)
    setup_style()
    plot_phase_a()
    plot_phase_b()
    print(f"Saved figures to {FIGURES}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
