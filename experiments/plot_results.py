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


def plot_phase_c() -> None:
    p_scores = RESULTS / "phase_c" / "scores.csv"
    p_base = RESULTS / "phase_c" / "baselines.json"
    if not p_scores.exists() or not p_base.exists():
        return
    rows = load_csv(p_scores)
    base = json.loads(p_base.read_text(encoding="utf-8"))

    arms = [
        ("uniform", "Uniform\n(100% fresh)"),
        ("challenger", "Challenger\n(40% LP)"),
        ("random_replay", "Random\nReplay"),
        ("archive", "Prioritized\nArchive"),
        ("combined", "Combined\n(Chal+Arch)"),
    ]

    def arm_stats(arm: str, col: str) -> tuple[float, float]:
        vals = [float(r[col]) * 100.0 for r in rows if r["arm"] == arm]
        if not vals:
            return 0.0, 0.0
        return float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), dpi=160)
    x = np.arange(len(arms))
    w = 0.35

    fam_m = [arm_stats(a, "sealed_familiar")[0] for a, _ in arms]
    fam_s = [arm_stats(a, "sealed_familiar")[1] for a, _ in arms]
    ood_m = [arm_stats(a, "sealed_ood_xor_maj")[0] for a, _ in arms]
    ood_s = [arm_stats(a, "sealed_ood_xor_maj")[1] for a, _ in arms]

    b1 = ax1.bar(x - w / 2, fam_m, w, yerr=fam_s, capsize=3, color="#2563eb", label="Sealed Familiar (1,536 eps)")
    b2 = ax1.bar(x + w / 2, ood_m, w, yerr=ood_s, capsize=3, color="#7c3aed", label="Sealed OOD XOR/Maj (1,536 eps)")
    ax1.bar_label(b1, fmt="%.1f", padding=3, fontsize=8.2)
    ax1.bar_label(b2, fmt="%.1f", padding=3, fontsize=8.2)
    ax1.axhline(base["sealed_familiar"]["exact_eig_cost"] * 100, color="#2563eb", ls=":", lw=1.2, label="Familiar Exact Greedy")
    ax1.axhline(base["sealed_familiar"]["exact_dp"] * 100, color="#1d4ed8", ls="--", lw=1.2, label="Familiar Exact DP")
    ax1.axhline(base["sealed_ood_xor_maj"]["exact_dp"] * 100, color="#6d28d9", ls="--", lw=1.2, label="OOD Exact DP")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in arms], fontsize=8.5)
    ax1.set_ylim(58, 96)
    ax1.set_ylabel("Unique Identification Rate (%)")
    ax1.set_title("Phase C: 5-Arm Curriculum & Sealed Generalization (5 Seeds)")
    ax1.legend(loc="lower right", fontsize=7.8, ncol=2)

    # Panel B: Direct Forgetting & Recovery on Fixed Retention Cohort
    max_f = [arm_stats(a, "max_forgetting")[0] for a, _ in arms]
    fin_f = [arm_stats(a, "final_forgetting")[0] for a, _ in arms]
    rec_r = [arm_stats(a, "recovery_rate")[0] for a, _ in arms]
    p1 = ax2.bar(x - 0.25, max_f, 0.24, color="#f59e0b", label="Peak Forgetting (%)")
    p2 = ax2.bar(x, fin_f, 0.24, color="#dc2626", label="Final Forgetting (%)")
    p3 = ax2.bar(x + 0.25, rec_r, 0.24, color="#059669", label="Recovery Rate (%)")
    ax2.bar_label(p2, fmt="%.1f", padding=2, fontsize=8)
    ax2.bar_label(p3, fmt="%.1f", padding=2, fontsize=8)
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in arms], fontsize=8.5)
    ax2.set_ylim(0, max(rec_r + max_f + [20]) + 18)
    ax2.set_ylabel("Retention Cohort Rate (%)")
    ax2.set_title("Direct Forgetting & Recovery (512 Episodes, Persistent AdamW)", fontsize=11.0)
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIGURES / "phase_c_curriculum.png")
    plt.close(fig)


def plot_phase_de() -> None:
    p_rsi = RESULTS / "phase_de_rsi" / "rsi_summary.json"
    if not p_rsi.exists():
        return
    data = json.loads(p_rsi.read_text(encoding="utf-8"))
    tt = data["teacher_transfer"]
    rt = data["recursive_transfer"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), dpi=160)

    # Panel A: Teacher Transfer F(C) in percentage points
    t_items = [
        ("Uniform", tt["F_uniform"] * 100, "#94a3b8"),
        ("C0", tt["F_C0"] * 100, "#38bdf8"),
        ("C1\n(by C0)", tt["F_C1"] * 100, "#2563eb"),
        ("C2\n(by C1)", tt["F_C2"] * 100, "#059669"),
        ("NonRec\n(matched)", tt["F_nonrec"] * 100, "#f59e0b"),
        ("Shuffled\nParent", tt["F_shuffled"] * 100, "#ea580c"),
        ("C2 + Priv\nArchive", tt["F_C2_private_archive"] * 100, "#7c3aed"),
    ]
    x = np.arange(len(t_items))
    vals = [v for _, v, _ in t_items]
    bars = ax1.bar(x, vals, 0.58, color=[c for _, _, c in t_items])
    ax1.axhline(0.0, color="#334155", lw=1.0)
    ax1.bar_label(bars, fmt="%+.2f", padding=3, fontsize=8.2)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for lbl, _, _ in t_items], fontsize=8.4)
    lo_y = min(vals + [0.0]) - 2.2
    hi_y = max(vals + [2.0]) + 2.5
    ax1.set_ylim(lo_y, hi_y)
    ax1.set_ylabel("Mean Solver Gain F(C) (pp)")
    ax1.set_title("Phase D-E Test 1: Independent Fresh-Solver Teacher Transfer")

    # Panel B: Stronger Recursive Transfer across identical fresh child starts
    children = rt["children"]
    xc = np.arange(len(children))
    w = 0.35
    c0_vals = [ch["f_child_by_c0"] * 100 for ch in children]
    c1_vals = [ch["f_child_by_c1"] * 100 for ch in children]
    b0 = ax2.bar(xc - w / 2, c0_vals, w, color="#38bdf8", label="Child trained by C0")
    b1 = ax2.bar(xc + w / 2, c1_vals, w, color="#059669", label="Child trained by C1")
    ax2.bar_label(b0, fmt="%+.1f", padding=2, fontsize=8.3)
    ax2.bar_label(b1, fmt="%+.1f", padding=2, fontsize=8.3)
    ax2.axhline(0.0, color="#334155", lw=1.0)
    d_m = rt["D_recursive_mean"] * 100
    d_lo, d_hi = rt["D_recursive_ci95"][0] * 100, rt["D_recursive_ci95"][1] * 100
    ax2.set_xticks(xc)
    ax2.set_xticklabels([f"Fresh Child {ch['child_id']}" for ch in children], fontsize=9)
    ax2.set_ylim(min(c0_vals + c1_vals + [0.0]) - 2.5, max(c0_vals + c1_vals + [2.0]) + 3.2)
    ax2.set_ylabel("Child Teaching Gain F(Child) (pp)")
    ax2.set_title(f"Test 2: Recursive Transfer (Δ_RSI = {d_m:+.2f} pp, CI [{d_lo:+.2f}, {d_hi:+.2f}])", fontsize=11.0)
    ax2.legend(loc="lower right", fontsize=8.8)

    fig.tight_layout()
    fig.savefig(FIGURES / "phase_de_rsi.png")
    plt.close(fig)


def plot_phase_b1_audit() -> None:
    p_scores = RESULTS / "phase_b1_audit" / "scores.csv"
    p_base = RESULTS / "phase_b1_audit" / "baselines.json"
    if not p_scores.exists() or not p_base.exists():
        return
    rows = load_csv(p_scores)
    base = json.loads(p_base.read_text(encoding="utf-8"))
    g = base["learned_greedy"]
    dp = base["exact_dp"]

    arms = [
        ("pair_t0_37k", "Pair 37K\n(t=0)"),
        ("pair_d02_37k", "Pair 37K\n(d=0..2)"),
        ("axial_d02_37k", "Axial 38K\n(d=0..2)"),
        ("axial_d02_120k_pi1", "Axial 120K\n(PI-1)"),
        ("axial_d02_120k_pi2", "Axial 120K\n(PI-2)"),
        ("axial_multiregime_120k", "Axial 120K\n(Multi-Reg)"),
    ]

    def avg(arm: str, col: str) -> float:
        vals = [float(r[col]) * 100.0 for r in rows if r["arm"] == arm]
        return float(np.mean(vals)) if vals else 0.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.9), dpi=160)
    x = np.arange(len(arms))
    w = 0.35

    r512 = [avg(a, "fresh_rand512_best") for a, _ in arms]
    o512 = [avg(a, "fresh_ood512_best") for a, _ in arms]
    r512_fin = [avg(a, "fresh_rand512_final") for a, _ in arms]

    b1 = ax1.bar(x - w / 2, r512, w, color="#2563eb", label="Fresh 512 Mixed-Cost (best)")
    b2 = ax1.bar(x + w / 2, o512, w, color="#7c3aed", label="Fresh 512 OOD XOR/Maj (best)")
    ax1.scatter(x - w / 2, r512_fin, color="#f59e0b", zorder=5, s=34, marker="D", label="Fresh 512 Mixed-Cost (final)")
    for xi, vb, vf in zip(x, r512, r512_fin):
        ax1.text(xi - w / 2, max(vb, vf) + 0.32, f"{vf:.1f}", ha="center", va="bottom", fontsize=7.6, color="#b45309", fontweight="bold")
    ax1.bar_label(b2, fmt="%.1f", padding=2, fontsize=7.8)
    ax1.axhline(g["fresh_rand512"] * 100, color="#2563eb", ls=":", lw=1.2, label="Greedy (rand512)")
    ax1.axhline(dp["fresh_rand512"] * 100, color="#15803d", ls="--", lw=1.2, label="Exact DP (rand512)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in arms], fontsize=8.1)
    ax1.set_ylim(78, 94)
    ax1.set_ylabel("Unique Identification Rate (%)")
    ax1.set_title("Matched-Budget (32,768 eps) 1-Factor B1 Ablations (3 Seeds)")
    ax1.legend(loc="lower right", fontsize=7.5, ncol=2)

    # Panel B: Sealed 52 Balanced Puzzles & Held-Out 5x8 Equal-Cost Random Boards
    p52_opt = [avg(a, "p52_opt_first_best") for a, _ in arms]
    p52_id = [avg(a, "p52_secret_id_best") for a, _ in arms]
    eq5 = [avg(a, "fresh_eq5x8_best") for a, _ in arms]
    p1 = ax2.bar(x - 0.26, p52_opt, 0.25, color="#ea580c", label="52 Puzzles: Optimal 1st Move")
    p2 = ax2.bar(x, p52_id, 0.25, color="#059669", label="52 Puzzles: Secret ID")
    p3 = ax2.bar(x + 0.26, eq5, 0.25, color="#0284c7", label="256 Random 5×8 Equal-Cost")
    ax2.bar_label(p1, fmt="%.1f", padding=2, fontsize=7.4)
    ax2.bar_label(p2, fmt="%.1f", padding=2, fontsize=7.4)
    ax2.axhline(g["p52_opt_first"] * 100, color="#ea580c", ls=":", lw=1.2, label="Greedy 52-Puz 1st Move")
    ax2.axhline(g["p52_secret_id"] * 100, color="#059669", ls=":", lw=1.2, label="Greedy 52-Puz Secret ID")
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in arms], fontsize=8.1)
    ax2.set_ylim(55, 102)
    ax2.set_ylabel("Accuracy / Identification Rate (%)")
    ax2.set_title("Sealed 52 Balanced-Probe Puzzles & 5×8 Equal-Cost Transfer")
    ax2.legend(loc="lower right", fontsize=7.4, ncol=2)

    fig.tight_layout()
    fig.savefig(FIGURES / "phase_b1_audit.png")
    plt.close(fig)


def plot_phase_b2_b3() -> None:
    p_b2 = RESULTS / "phase_b2_b3" / "b2_endgame.csv"
    p_b3 = RESULTS / "phase_b2_b3" / "b3_search.csv"
    p_topk = RESULTS / "phase_b2_b3" / "b3_unsafe_topk.csv"
    if not p_b2.exists() or not p_b3.exists():
        return

    b2_rows = load_csv(p_b2)
    b3_rows = load_csv(p_b3)
    topk_rows = load_csv(p_topk) if p_topk.exists() else []

    # 3-panel figure:
    #   (A) Phase B2 Objective Misalignment Recovery across 8x8..32x32 (budget=4)
    #   (B) Phase B3 Lossless Exact Search Latency (ms, log scale) across sizes & budgets
    #   (C) Phase B3 Unsafe Top-2 Neural Pruning Failure Rate vs. Admissible B&B (0%)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 4.9), dpi=160)

    # Panel A: Budget=4 scaling curve (Objective Alignment & Exact Endgame)
    b4 = [r for r in b2_rows if int(r["budget"]) == 4]
    xs = np.arange(len(b4))
    lbls = [r["board"] for r in b4]
    ax1.plot(xs, [float(r["exact_dp"]) * 100 for r in b4], "o-", color="#15803d", lw=2.2, label="Exact DP Ceiling")
    ax1.plot(xs, [float(r["ub_peeling_plus_b2"]) * 100 for r in b4], "s-", color="#059669", lw=2.0, label="UB-Peeling + Exact b≤2")
    ax1.plot(xs, [float(r["ub_peeling_greedy"]) * 100 for r in b4], "D--", color="#0891b2", lw=1.8, label="UB-Peeling Greedy (0 search)")
    ax1.plot(xs, [float(r["entropy_plus_b2"]) * 100 for r in b4], "^:", color="#2563eb", lw=1.8, label="Entropy + Exact b≤2")
    ax1.plot(xs, [float(r["pair_5seed_plus_b2"]) * 100 for r in b4], "v-.", color="#7c3aed", lw=1.8, label="Pair 5-Seed + Exact b≤2")
    ax1.plot(xs, [float(r["pair_5seed"]) * 100 for r in b4], "x--", color="#d97706", lw=1.6, label="Pure Neural Pair (8×8 trained)")
    ax1.plot(xs, [float(r["entropy_greedy"]) * 100 for r in b4], "o:", color="#dc2626", lw=1.6, label="Pure Entropy Greedy")
    ax1.set_xticks(xs)
    ax1.set_xticklabels(lbls, fontsize=8.8)
    ax1.set_ylim(-2, 104)
    ax1.set_ylabel("Unique Identification Rate (%)")
    ax1.set_title("Phase B2: Objective Alignment (Budget = 4)")
    ax1.legend(loc="lower left", fontsize=7.2)

    # Panel B: Lossless Exact Search Median Latency (ms, log scale)
    configs = []
    for r in b3_rows:
        cfg = (r["board"], int(r["budget"]))
        if cfg not in configs:
            configs.append(cfg)
    x2 = np.arange(len(configs))
    cfg_lbls = [f"{b}\nb={bg}" for b, bg in configs]

    def series_ms(method: str) -> list[float]:
        out = []
        for b, bg in configs:
            hit = [float(r["median_ms"]) for r in b3_rows if r["board"] == b and int(r["budget"]) == bg and r["method"] == method]
            out.append(hit[0] if hit else np.nan)
        return out

    ax2.plot(x2, series_ms("exact_dp_unordered"), "o-", color="#dc2626", lw=2.1, label="Unordered Exact DP")
    ax2.plot(x2, series_ms("bnb_entropy"), "^--", color="#2563eb", lw=1.8, label="Admissible B&B (Entropy)")
    ax2.plot(x2, series_ms("bnb_ub_peeling"), "s-", color="#059669", lw=2.2, label="Admissible B&B (UB-Peeling)")
    ax2.plot(x2, series_ms("bnb_neural_pair_root"), "D-.", color="#7c3aed", lw=1.8, label="B&B + Neural Pair Root (incl. NN)")
    ax2.set_yscale("log")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cfg_lbls, fontsize=7.8)
    ax2.set_ylabel("Median Exact Solve Latency (ms, ↓ better)")
    ax2.set_title("Phase B3: 100% Lossless Search Latency (1-Thread CPU)")
    ax2.legend(loc="upper left", fontsize=7.4)

    # Panel C: Unsafe Top-2 Neural Pruning Drop Rate vs. Admissible B&B (0%)
    if topk_rows:
        p_t2 = [r for r in topk_rows if r["model"] == "pair_5seed" and int(r["top_k"]) == 2]
        a_t2 = [r for r in topk_rows if r["model"] == "axial_3seed" and int(r["top_k"]) == 2]
        suites = [r["suite"].replace("_random", "").replace("_ood_bool", "\nOOD Bool") for r in p_t2]
        x3 = np.arange(len(suites))
        w = 0.34
        b_p = ax3.bar(x3 - w / 2, [float(r["drop_all_optimal_rate"]) * 100 for r in p_t2], w, color="#ea580c", label="Unsafe Top-2 (Pair 5-Seed)")
        b_a = ax3.bar(x3 + w / 2, [float(r["drop_all_optimal_rate"]) * 100 for r in a_t2], w, color="#dc2626", label="Unsafe Top-2 (Axial 3-Seed)")
        ax3.bar_label(b_p, fmt="%.1f", padding=2, fontsize=7.6)
        ax3.bar_label(b_a, fmt="%.1f", padding=2, fontsize=7.6)
        ax3.axhline(0.0, color="#059669", lw=2.2, label="Admissible B&B (0.0% Optimal Loss)")
        ax3.set_xticks(x3)
        ax3.set_xticklabels(suites, fontsize=8.3)
        ax3.set_ylim(-3, 98)
        ax3.set_ylabel("Boards Dropping ALL Optimal Openings (%)")
        ax3.set_title("Unsafe Top-2 Pruning vs. Admissible B&B")
        ax3.legend(loc="upper left", fontsize=7.5)

    fig.tight_layout()
    fig.savefig(FIGURES / "phase_b2_b3_search.png")
    plt.close(fig)


def plot_phase_b4_b5_b6() -> None:
    p_bel = RESULTS / "phase_b4_b5" / "belief_metrics.csv"
    p_b5 = RESULTS / "phase_b4_b5" / "b5_planning.csv"
    p_b6 = RESULTS / "phase_b4_b5" / "b6_adaptive_compute.csv"
    if not p_bel.exists() or not p_b5.exists() or not p_b6.exists():
        return

    bel_rows = load_csv(p_bel)
    b5_rows = load_csv(p_b5)
    b6_rows = load_csv(p_b6)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.8, 5.0), dpi=160)

    # Panel A: Variable-Size Noisy Belief Transfer (Gap Closed % & Learned vs. Exact MAP Acc %)
    b_suites = [
        ("8x8_fixed10_t2", "8×8\nε=0.10"),
        ("8x8_hetero_t3", "8×8\nHetero"),
        ("12x12_unif030_t3", "12×12\n0–30%"),
        ("16x16_zeroshot_fixed10_t3", "16×16\nZero-Shot"),
    ]
    x1 = np.arange(len(b_suites))
    w1 = 0.28
    gaps = [float(np.mean([float(r["gap_closed"]) * 100 for r in bel_rows if r["suite"] == k])) for k, _ in b_suites]
    map_l = [float(np.mean([float(r["map_acc_learned"]) * 100 for r in bel_rows if r["suite"] == k])) for k, _ in b_suites]
    map_e = [float(np.mean([float(r["map_acc_exact"]) * 100 for r in bel_rows if r["suite"] == k])) for k, _ in b_suites]
    b1 = ax1.bar(x1 - w1, gaps, w1, color="#059669", label="Bayesian Gap Closed (%)")
    b2 = ax1.bar(x1, map_l, w1, color="#2563eb", label="Learned MAP Acc (%)")
    b3 = ax1.bar(x1 + w1, map_e, w1, color="#94a3b8", label="Exact Bayes MAP Acc (%)")
    ax1.bar_label(b1, fmt="%.1f", padding=2, fontsize=7.6)
    ax1.bar_label(b2, fmt="%.1f", padding=2, fontsize=7.6)
    ax1.bar_label(b3, fmt="%.1f", padding=2, fontsize=7.6)
    ax1.set_xticks(x1)
    ax1.set_xticklabels([lbl for _, lbl in b_suites], fontsize=8.6)
    ax1.set_ylim(0, 124)
    ax1.set_ylabel("Score (%)")
    ax1.set_title("Phase B4/B5: Noisy Variable-Size Belief (3 Seeds)")
    ax1.legend(loc="upper center", fontsize=7.3, ncol=2)

    # Panel B: Phase B5.2 Noisy Planning Expected Return (100% Equal-Board Parity + VOI Search Baseline!)
    x2 = np.arange(len(b5_rows))
    s_lbls = [
        r["suite"]
        .replace("8x8_fixed10", "8×8\nε=0.10")
        .replace("8x8_hetero_stop12", "8×8 Het\nλ=0.12")
        .replace("8x8_hetero_stop", "8×8 Het\nλ=0.04")
        .replace("8x8_hetero", "8×8\nHetero")
        .replace("12x12_hetero", "12×12\nHetero")
        .replace("16x16_zeroshot_hetero", "16×16\nZero-Shot")
        for r in b5_rows
    ]
    w2 = 0.135
    ax2.bar(x2 - 2.5 * w2, [float(r["exact_ig_ret"]) * 100 for r in b5_rows], w2, color="#94a3b8", label="Exact IG")
    ax2.bar(x2 - 1.5 * w2, [float(r["exact_voi_search_n12_ret"]) * 100 for r in b5_rows], w2, color="#0284c7", label="Exact VOI+Srch12")
    ax2.bar(x2 - 0.5 * w2, [float(r["dp_free_ret"]) * 100 for r in b5_rows], w2, color="#f59e0b", label="DP-Free B5.2 (0 srch)")
    ax2.bar(x2 + 0.5 * w2, [float(r["dp_free_search_n12_ret"]) * 100 for r in b5_rows], w2, color="#7c3aed", label="DP-Free+Srch12")
    ax2.bar(x2 + 1.5 * w2, [float(r["hybrid_neural_voi_search_n12_ret"]) * 100 for r in b5_rows], w2, color="#db2777", label="Hybrid N+VOI+Srch12")
    ax2.bar(x2 + 2.5 * w2, [float(r["exact_dp_ret"]) * 100 for r in b5_rows], w2, color="#15803d", label="Exact Noisy DP")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(s_lbls, fontsize=7.6)
    ax2.set_ylim(5, 86)
    ax2.set_ylabel("Expected Net Return (%)")
    ax2.set_title("Phase B5.2: 64-Board Equal Parity (6 Suites)")
    ax2.legend(loc="upper right", fontsize=6.5, ncol=2)

    # Panel C: Phase B6 Adaptive Test-Time Compute Frontier (Uniform vs. Binary vs. 2-Tier on 8x8 & 12x12)
    node_col = "mean_episode_search_nodes" if "mean_episode_search_nodes" in b6_rows[0] else "mean_search_nodes"
    for suite_k, c_u, c_b, c_t, tag in [
        ("8x8_hetero", "#2563eb", "#dc2626", "#059669", "8×8"),
        ("12x12_hetero", "#d97706", "#9333ea", "#0d9488", "12×12"),
    ]:
        for mode_k, col, mk, m_lbl in [
            ("uniform", c_u, "o--", f"{tag} Uniform"),
            ("adaptive_binary", c_b, "x:", f"{tag} Binary {{0,12}}"),
            ("adaptive_two_tier", c_t, "s-", f"{tag} 2-Tier {{1,12}}"),
        ]:
            sub = sorted(
                [r for r in b6_rows if r["suite"] == suite_k and r["mode"] == mode_k],
                key=lambda r: float(r[node_col]),
            )
            if sub:
                ax3.plot(
                    [float(r[node_col]) for r in sub],
                    [float(r["expected_return"]) * 100 for r in sub],
                    mk, color=col, lw=1.8 if mode_k != "adaptive_binary" else 1.4, label=m_lbl,
                )
    ax3.set_xlabel("Average Search Nodes Expanded per Episode")
    ax3.set_ylabel("Expected Net Return (%)")
    ax3.set_title("Phase B6.1: Adaptive Compute (≤12/step)", fontsize=10.8)
    ax3.legend(loc="center right", bbox_to_anchor=(0.99, 0.50), fontsize=7.0, ncol=1)

    fig.tight_layout()
    fig.savefig(FIGURES / "phase_b4_b5_b6_noisy.png")
    plt.close(fig)


def plot_phase_b5_3_and_b6_2() -> None:
    p_ub = RESULTS / "phase_b5_3_unknown" / "unknown_belief_metrics.csv"
    p_up = RESULTS / "phase_b5_3_unknown" / "confirm_128.csv"
    if not p_up.exists():
        p_up = RESULTS / "phase_b5_3_unknown" / "unknown_planning.csv"
    p_voc = RESULTS / "phase_b6_2_voc" / "voc_pareto.csv"
    if not p_ub.exists() or not p_up.exists() or not p_voc.exists():
        return

    ub_rows = load_csv(p_ub)
    up_rows = load_csv(p_up)
    voc_rows = load_csv(p_voc)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.6, 5.1), dpi=160)

    # Panel A: Phase B5.3 Sensor-Trust Probe AUC vs. Untrained, One-Row Bayes, and Full Exact Bayes
    b_suites = [
        ("6x6_cold_t3", "6×6\nCold"),
        ("8x8_cold_t3", "8×8\nCold"),
        ("8x8_cal2_t2", "8×8\nCal=2"),
        ("12x12_zeroshot_cal2_t3", "12×12\nZero-Shot"),
    ]
    x1 = np.arange(len(b_suites))
    w1 = 0.20
    auc_c = [float(np.mean([float(r["control_trust_auc"]) for r in ub_rows if r["suite"] == k])) for k, _ in b_suites]
    auc_p = [float(np.mean([float(r["probe_trust_auc"]) for r in ub_rows if r["suite"] == k])) for k, _ in b_suites]
    auc_1 = [float(np.mean([float(r["one_row_bayes_auc"]) for r in ub_rows if r["suite"] == k])) for k, _ in b_suites]
    auc_e = [float(np.mean([float(r["exact_trust_auc"]) for r in ub_rows if r["suite"] == k])) for k, _ in b_suites]
    b1 = ax1.bar(x1 - 1.5 * w1, auc_c, w1, color="#94a3b8", label="Untrained Control")
    b2 = ax1.bar(x1 - 0.5 * w1, auc_p, w1, color="#2563eb", label="Frozen Net Probe")
    b3 = ax1.bar(x1 + 0.5 * w1, auc_1, w1, color="#f59e0b", label="One-Row Bayes (0 other rows)")
    b4 = ax1.bar(x1 + 1.5 * w1, auc_e, w1, color="#15803d", label="Full Exact Bayes")
    ax1.bar_label(b2, fmt="%.2f", padding=2, fontsize=7.0)
    ax1.bar_label(b3, fmt="%.2f", padding=2, fontsize=7.0)
    ax1.bar_label(b4, fmt="%.2f", padding=2, fontsize=7.0)
    ax1.axhline(0.50, color="#64748b", ls=":", lw=1.0)
    ax1.set_xticks(x1)
    ax1.set_xticklabels([lbl for _, lbl in b_suites], fontsize=8.4)
    ax1.set_ylim(0.35, 1.16)
    ax1.set_ylabel("Sensor-Trust ROC-AUC (↑ better)")
    ax1.set_title("Phase B5.3: Trust Probe vs. One-Row Bayes", fontsize=10.6)
    ax1.legend(loc="upper left", fontsize=6.9, ncol=2)

    # Panel B: Phase B5.3 Locked N=128 Confirmation vs. Stronger Classical Comparators
    x2 = np.arange(len(up_rows))
    p_lbls = [
        r["suite"]
        .replace("6x6_cold_b5", "6×6 Cold\nb=5")
        .replace("8x8_cold_b4", "8×8 Cold\nb=4")
        .replace("8x8_cal2_b4", "8×8 Cal=2\nb=4")
        .replace("12x12_zeroshot_cal2_b4", "12×12 ZS\nCal=2 b=4")
        for r in up_rows
    ]
    w2 = 0.145
    ax2.bar(x2 - 2.0 * w2, [float(r["exact_marg_srch12_ret"]) * 100 for r in up_rows], w2, color="#0284c7", label="Exact Marginal +S12")
    ax2.bar(x2 - 1.0 * w2, [float(r["exact_marg_split_ent_srch12_ret"]) * 100 for r in up_rows], w2, color="#f59e0b", label="Split-Entropy +S12")
    ax2.bar(x2 + 0.0 * w2, [float(r["exact_marg_wide_srch12_ret"]) * 100 for r in up_rows], w2, color="#0d9488", label="Wide Classical +S12")
    ax2.bar(x2 + 1.0 * w2, [float(r["hybrid_blind_marg_srch12_ret"]) * 100 for r in up_rows], w2, color="#7c3aed", label="Hybrid Neural +S12")
    ax2.bar(x2 + 2.0 * w2, [float(r["exact_unknown_dp_ret"]) * 100 for r in up_rows], w2, color="#15803d", label="Exact Unknown-ε DP")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(p_lbls, fontsize=8.0)
    ax2.set_ylim(28, 76)
    ax2.set_ylabel("Expected Identification Accuracy (%)")
    ax2.set_title("Phase B5.3: Locked N=128 Confirmation", fontsize=10.6)
    ax2.legend(loc="upper right", fontsize=6.6, ncol=2)

    # Panel C: Phase B6.2 Trained VoC vs. Uniform + Hypothetical Free Selector vs. Attempted Oracle Work
    for suite_k, c_u, c_v0, c_v1, c_or, tag in [
        ("8x8_hetero", "#2563eb", "#059669", "#7c3aed", "#dc2626", "8×8"),
        ("12x12_hetero", "#d97706", "#0d9488", "#db2777", "#991b1b", "12×12"),
    ]:
        for mode_k, col, mk, m_lbl in [
            ("uniform", c_u, "o--", f"{tag} Uniform"),
            ("voc_0_6", c_v0, "s-", f"{tag} VoC {{0,6}}"),
            ("voc_1_6", c_v1, "^-", f"{tag} VoC {{1,6}}"),
        ]:
            sub = sorted(
                [r for r in voc_rows if r["suite"] == suite_k and r["mode"] == mode_k],
                key=lambda r: float(r["mean_episode_search_nodes"]),
            )
            if sub:
                ax3.plot(
                    [float(r["mean_episode_search_nodes"]) for r in sub],
                    [float(r["expected_return"]) * 100 for r in sub],
                    mk, color=col, lw=1.7, markersize=4.8, label=m_lbl,
                )
        orc = [r for r in voc_rows if r["suite"] == suite_k and r["mode"] == "oracle_0_6"]
        if orc:
            o = orc[0]
            y_o = float(o["expected_return"]) * 100
            x_sel = float(o["mean_episode_search_nodes"])
            x_att = float(o["mean_episode_attempted_nodes"])
            ax3.plot([x_sel, x_att], [y_o, y_o], ":", color=c_or, lw=1.2)
            ax3.plot([x_sel], [y_o], "*", color=c_or, markersize=9.0, label=f"{tag} Free-Sel ({x_sel:.1f}n)")
            ax3.plot([x_att], [y_o], "*", color=c_or, markerfacecolor="white", markersize=9.0, label=f"{tag} Oracle Att ({x_att:.1f}n)")
    ax3.set_xlabel("Episode Search Nodes (Selected vs. Attempted)")
    ax3.set_ylabel("Expected Net Return (%)")
    ax3.set_title("Phase B6.2: VoC vs. Uniform & Oracle Work", fontsize=10.6)
    ax3.legend(loc="center right", bbox_to_anchor=(0.99, 0.49), fontsize=6.4, ncol=1)

    fig.tight_layout()
    fig.savefig(FIGURES / "phase_b5_3_unknown_and_b6_2_voc.png")
    plt.close(fig)


def plot_phase_b5_3_prereg_replication() -> None:
    p_rep = RESULTS / "phase_b5_3_unknown" / "rep_8x8_cold_256.csv"
    p_ps = RESULTS / "phase_b5_3_unknown" / "rep_8x8_cold_256_per_seed.csv"
    p_cr = RESULTS / "phase_b5_3_unknown" / "cross_row_trust_audit.csv"
    p_lp = RESULTS / "phase_b5_3_unknown" / "hybrid_latency_profile.json"
    if not (p_rep.exists() and p_ps.exists() and p_cr.exists()):
        return

    rep_rows = load_csv(p_rep)
    ps_rows = load_csv(p_ps)
    cr_rows = [r for r in load_csv(p_cr) if r.get("regime") == "budget_valid_3of4"]
    lp = json.loads(p_lp.read_text(encoding="utf-8")) if p_lp.exists() else None

    rep_map = {(r["cohort"], r["method"]): r for r in rep_rows}
    wide_ret = float(rep_map[("classical", "exact_marg_wide_srch12")]["expected_return"]) * 100
    dp_ret = float(rep_map[("classical", "exact_unknown_dp")]["expected_return"]) * 100
    new5_ret = float(rep_map[("prereg_new_5seeds", "hybrid_blind_marg_srch12")]["expected_return"]) * 100

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.8, 5.2), dpi=160)

    from matplotlib.patches import Patch

    # Panel A: Pre-Registered 8-Seed Accuracy on Locked N=256 (3 Exploratory + 5 Brand-New Seeds)
    seeds = [f"s{r['seed']}" for r in ps_rows]
    vals = [float(r["hybrid_blind_marg_srch12_ret"]) * 100 for r in ps_rows]
    colors = ["#2563eb" if r["cohort"] == "exploratory" else "#7c3aed" for r in ps_rows]
    x1 = np.arange(len(seeds))
    bars = ax1.bar(x1, vals, width=0.62, color=colors, edgecolor="#1e293b", linewidth=0.5, zorder=2)
    l_wide = ax1.axhline(wide_ret, color="#0d9488", ls="--", lw=1.7, zorder=3, label=f"Classical Wide ({wide_ret:.2f}%)")
    l_mean = ax1.axhline(new5_ret, color="#7c3aed", ls=":", lw=1.5, zorder=3, label=f"New 5-Seed Mean ({new5_ret:.2f}%)")
    l_dp = ax1.axhline(dp_ret, color="#15803d", ls="-.", lw=1.4, zorder=3, label=f"Exact Unknown-ε DP ({dp_ret:.2f}%)")
    for idx_v, v in enumerate(vals):
        y_off = 0.14 if abs(v - new5_ret) < 0.15 else 0.05
        ax1.text(idx_v, v + y_off, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, zorder=5,
                 bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.82))
    handles1 = [
        l_wide,
        l_mean,
        l_dp,
        Patch(facecolor="#2563eb", edgecolor="#1e293b", label="Exploratory Seeds (11..33)"),
        Patch(facecolor="#7c3aed", edgecolor="#1e293b", label="Pre-Reg New Seeds (44..88)"),
    ]
    ax1.set_xticks(x1)
    ax1.set_xticklabels(seeds, fontsize=8.4)
    ax1.set_ylim(39.8, 44.9)
    ax1.set_ylabel("Expected Identification Accuracy (%)")
    ax1.set_title("8×8 Cold Locked N=256: 8/8 Seeds Beat Wide", fontsize=10.5)
    ax1.legend(handles=handles1, loc="upper right", fontsize=6.6, ncol=2)

    # Panel B: Budget-Valid (3-of-4) Causal Cross-Row Intervention Across All 8 Seeds
    cr_by_s = {int(r["seed"]): r for r in cr_rows}
    s_ids = [int(r["seed"]) for r in ps_rows]
    x2 = np.arange(len(s_ids))
    w2 = 0.36
    pr_d = [float(cr_by_s[s]["delta_probe_cond"]) for s in s_ids]
    rp_d = [-float(cr_by_s[s]["delta_row0_reprobe_rate_cond"]) for s in s_ids]  # + = re-probes more when contradicted
    ax2.bar(x2 - 0.5 * w2, pr_d, w2, color=["#dc2626" if v < 0 else "#2563eb" for v in pr_d], edgecolor="#1e293b", linewidth=0.4)
    ax2.bar(x2 + 0.5 * w2, rp_d, w2, color="#059669", edgecolor="#1e293b", linewidth=0.4)
    ax2.axhline(0.0, color="#334155", lw=1.0)
    l_ex = ax2.axhline(float(cr_by_s[s_ids[0]]["delta_exact_cond"]), color="#15803d", ls="--", lw=1.3, label="Exact Bayes Δ (+0.144)")
    handles2 = [
        l_ex,
        Patch(facecolor="#2563eb", edgecolor="#1e293b", label="Probe Δ > 0 (7/8 seeds)"),
        Patch(facecolor="#dc2626", edgecolor="#1e293b", label="Probe Δ < 0 (s33 inverted)"),
        Patch(facecolor="#059669", edgecolor="#1e293b", label="Planner Δ Re-probe (8/8 > 0)"),
    ]
    ax2.set_xticks(x2)
    ax2.set_xticklabels([f"s{s}" for s in s_ids], fontsize=8.4)
    ax2.set_ylim(-0.08, 0.28)
    ax2.set_ylabel("Conditional Effect (1,072/2,048 Informative)")
    ax2.set_title("Budget-Valid (3/4) Cross-Row Readout & Action", fontsize=10.5)
    ax2.legend(handles=handles2, loc="upper right", fontsize=6.6)

    # Panel C: Matched End-to-End 1-Thread CPU Latency Distributions (Median + p95 Whiskers)
    lat_entries = [
        ("Marginal\n+S12", float(rep_map[("classical", "exact_marg_srch12")]["median_ms"]), float(rep_map[("classical", "exact_marg_srch12")]["p95_ms"]), "#0284c7"),
        ("Wide\n+S12", float(rep_map[("classical", "exact_marg_wide_srch12")]["median_ms"]), float(rep_map[("classical", "exact_marg_wide_srch12")]["p95_ms"]), "#0d9488"),
        ("Exact\nDP", float(rep_map[("classical", "exact_unknown_dp")]["median_ms"]), float(rep_map[("classical", "exact_unknown_dp")]["p95_ms"]), "#15803d"),
        ("Hybrid\n8-Seed", float(rep_map[("all_8seeds", "hybrid_blind_marg_srch12")]["median_ms"]), float(rep_map[("all_8seeds", "hybrid_blind_marg_srch12")]["p95_ms"]), "#7c3aed"),
    ]
    if lp is not None:
        lat_entries.append(("Root-Only\n(Diag)", float(lp["root_only_hybrid_median_ms"]), float(lp["root_only_hybrid_p95_ms"]), "#d97706"))
    x3 = np.arange(len(lat_entries))
    meds = [e[1] for e in lat_entries]
    p95s = [e[2] for e in lat_entries]
    cols3 = [e[3] for e in lat_entries]
    bars3 = ax3.bar(x3, meds, width=0.55, color=cols3, edgecolor="#1e293b", linewidth=0.5, label="Median (ms)")
    ax3.errorbar(x3, meds, yerr=[[0.0] * len(meds), [max(0.0, p - m) for p, m in zip(p95s, meds)]], fmt="none", ecolor="#0f172a", capsize=4, lw=1.4, label="p95 Upper")
    for idx_b, (m_v, p_v) in enumerate(zip(meds, p95s)):
        ax3.text(idx_b, p_v + 0.10, f"{m_v:.2f}\n(p95 {p_v:.2f})", ha="center", va="bottom", fontsize=7.1)
    ax3.set_xticks(x3)
    ax3.set_xticklabels([e[0] for e in lat_entries], fontsize=8.0)
    ax3.set_ylim(0.0, max(p95s) * 1.28)
    ax3.set_ylabel("1-Thread CPU Latency (ms, ↓ faster)")
    ax3.set_title("Matched End-to-End CPU Latency (Median / p95)", fontsize=10.5)
    ax3.legend(loc="upper left", fontsize=7.3)

    fig.tight_layout()
    fig.savefig(FIGURES / "phase_b5_3_prereg_8seed_replication.png")
    plt.close(fig)


def plot_phase_b5_4_correlated() -> None:
    p_c = RESULTS / "phase_b5_4_correlated" / "corr_confirm128.csv"
    p_b = RESULTS / "phase_b5_4_correlated" / "corr_belief_metrics.csv"
    p_cr = RESULTS / "phase_b5_4_correlated" / "corr_zero_obs_cross_row.csv"
    if not (p_c.exists() and p_b.exists() and p_cr.exists()):
        return

    c_rows = load_csv(p_c)
    b_rows = load_csv(p_b)
    cr_rows = load_csv(p_cr)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18.0, 5.2), dpi=160)

    # Panel A: Locked N=128 Confirmation Across All 5 Correlated-Bank Suites (incl. BankGrid 0-Srch/S12/DP!)
    lbls = [
        r["suite"]
        .replace("8x8_bank2_cold_b5", "8×8 Cold\n2-Bank b=5")
        .replace("8x8_bank2_cal1_b4", "8×8 Cal-1\n2-Bank b=4")
        .replace("8x8_cost_coupled_cal1_b4", "8×8 Cost-\nCoupled b=4")
        .replace("12x12_zs_bank2_cal1_b4", "12×12 ZS\n2-Bank b=4")
        .replace("9x9_zs_bank3_cal1_b4", "9×9 ZS\n3-Bank b=4")
        for r in c_rows
    ]
    x1 = np.arange(len(c_rows))
    w1 = 0.125
    ax1.bar(x1 - 2.5 * w1, [float(r["indep_marg_wide_voi_eig_srch12_ret"]) * 100 for r in c_rows], w1, color="#94a3b8", label="Indep Wide +S12")
    ax1.bar(x1 - 1.5 * w1, [float(r["bankgrid_voi_eig_srch12_ret"]) * 100 for r in c_rows], w1, color="#0d9488", label="BankGrid +S12 (0 rates)")
    ax1.bar(x1 - 0.5 * w1, [float(r["bankgrid_dp_ret"]) * 100 for r in c_rows], w1, color="#0284c7", label="BankGrid +DP (0 rates)")
    ax1.bar(x1 + 0.5 * w1, [float(r["dp_free_corr_0search_ret"]) * 100 for r in c_rows], w1, color="#7c3aed", label="Neural 0-Srch (implicit prior)")
    ax1.bar(x1 + 1.5 * w1, [float(r["learned_belief_1step_ret"]) * 100 for r in c_rows], w1, color="#d97706", label="LearnedBelief 1-Step")
    ax1.bar(x1 + 2.5 * w1, [float(r["exact_joint_corr_dp_ret"]) * 100 for r in c_rows], w1, color="#15803d", label="Exact Joint Corr DP")
    for idx_r, r in enumerate(c_rows):
        y_n = float(r["dp_free_corr_0search_ret"]) * 100
        d_bg = (float(r["dp_free_corr_0search_ret"]) - float(r["bankgrid_voi_eig_srch12_ret"])) * 100
        clr = "#5b21b6" if d_bg >= 0 else "#dc2626"
        ax1.text(
            idx_r + 0.5 * w1, y_n + 1.0, f"{d_bg:+.1f}", ha="center", va="bottom",
            fontsize=6.5, color=clr, fontweight="bold", zorder=5,
            bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.85),
        )
    ax1.set_xticks(x1)
    ax1.set_xticklabels(lbls, fontsize=7.6)
    ax1.set_ylim(25, 79)
    ax1.set_ylabel("Expected Identification Accuracy (%)")
    ax1.set_title("Phase B5.4 Locked N=128: Neural vs. BankGrid & DP (Δ vs BG+S12)", fontsize=9.8)
    ax1.legend(loc="upper right", fontsize=6.1, ncol=2)

    # Panel B: Zero-Observation Cross-Row Trust AUC (One-Row Bayes = 0.500!) + Causal Action Shift
    b_suites = [
        ("8x8_bank2_cold_t3", "8×8 Cold\n2-Bank"),
        ("8x8_bank2_cal1_t2", "8×8 Cal-1\n2-Bank"),
        ("12x12_zs_bank2_cal1_t3", "12×12 ZS\n2-Bank"),
        ("9x9_zs_bank3_cal1_t3", "9×9 ZS\n3-Bank"),
    ]
    x2 = np.arange(len(b_suites))
    w2 = 0.24
    c_auc = [float(np.mean([float(r["unobs_ctrl_auc"]) for r in b_rows if r["suite"] == k])) for k, _ in b_suites]
    p_auc = [float(np.mean([float(r["unobs_probe_auc"]) for r in b_rows if r["suite"] == k])) for k, _ in b_suites]
    e_auc = [float(np.mean([float(r["unobs_exact_auc"]) for r in b_rows if r["suite"] == k])) for k, _ in b_suites]
    ax2.bar(x2 - w2, c_auc, w2, color="#94a3b8", label="Untrained Control")
    bp2 = ax2.bar(x2, p_auc, w2, color="#7c3aed", label="Frozen Probe (0 obs on row!)")
    be2 = ax2.bar(x2 + w2, e_auc, w2, color="#15803d", label="Exact Joint Bayes")
    ax2.bar_label(bp2, fmt="%.2f", padding=2, fontsize=7.3)
    ax2.bar_label(be2, fmt="%.2f", padding=2, fontsize=7.3)
    ax2.axhline(0.50, color="#dc2626", ls="--", lw=1.4, label="One-Row Bayes (Exact 0.50)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([l for _, l in b_suites], fontsize=8.0)
    ax2.set_ylim(0.40, 1.12)
    ax2.set_ylabel("Unobserved-Row Trust ROC-AUC (↑ better)")
    ax2.set_title("Zero-Obs Cross-Row Trust (Action Shift +79–98%)", fontsize=10.2)
    ax2.legend(loc="upper left", fontsize=6.7, ncol=2)

    # Panel C: Matched 1-Thread CPU Median Latency (Log-Scale ms) Including Fast-Table BankGrid!
    lat_suites = [
        ("8x8_bank2_cold_b5", "8×8 Cold\n2-Bank b=5"),
        ("12x12_zs_bank2_cal1_b4", "12×12 ZS\n2-Bank b=4"),
        ("9x9_zs_bank3_cal1_b4", "9×9 ZS\n3-Bank b=4"),
    ]
    c_map = {r["suite"]: r for r in c_rows}
    x3 = np.arange(len(lat_suites))
    w3 = 0.19
    m_bg0 = [float(c_map[k]["bankgrid_0search_med_ms"]) for k, _ in lat_suites]
    m_bg12 = [float(c_map[k]["bankgrid_voi_eig_srch12_med_ms"]) for k, _ in lat_suites]
    m_nn = [float(c_map[k]["dp_free_corr_0search_med_ms"]) for k, _ in lat_suites]
    m_dp = [float(c_map[k]["exact_joint_corr_dp_med_ms"]) for k, _ in lat_suites]
    ax3.bar(x3 - 1.5 * w3, m_bg0, w3, color="#94a3b8", label="BankGrid 0-Srch")
    ax3.bar(x3 - 0.5 * w3, m_bg12, w3, color="#0d9488", label="BankGrid +S12")
    ax3.bar(x3 + 0.5 * w3, m_nn, w3, color="#7c3aed", label="Neural 0-Srch")
    ax3.bar(x3 + 1.5 * w3, m_dp, w3, color="#15803d", label="Exact Joint DP")
    for i_s, (vb, vn, vd) in enumerate(zip(m_bg12, m_nn, m_dp)):
        ax3.text(i_s - 0.5 * w3, vb * 1.16, f"{vb:.1f}", ha="center", va="bottom", fontsize=6.6, color="#0f766e")
        ax3.text(i_s + 0.5 * w3, vn * 1.16, f"{vn:.1f}", ha="center", va="bottom", fontsize=6.8, color="#5b21b6", fontweight="bold")
        ax3.text(i_s + 1.5 * w3, vd * 1.12, f"{vd:.1f}ms\n({vd/vn:.1f}×)", ha="center", va="bottom", fontsize=6.6, color="#15803d")
    ax3.set_yscale("log")
    ax3.set_ylim(0.15, 520.0)
    ax3.set_xticks(x3)
    ax3.set_xticklabels([l for _, l in lat_suites], fontsize=8.0)
    ax3.set_ylabel("1-Thread CPU Median Latency (ms, log ↓)")
    ax3.set_title("Matched 1-Thread CPU Latency: BankGrid vs. Neural0 vs. DP", fontsize=9.8)
    ax3.legend(loc="upper right", fontsize=6.6, ncol=2)

    fig.tight_layout()
    fig.savefig(FIGURES / "phase_b5_4_correlated_banks.png")
    plt.close(fig)


def main() -> int:
    FIGURES.mkdir(parents=True, exist_ok=True)
    setup_style()
    plot_phase_a()
    plot_phase_b()
    plot_phase_b1_audit()
    plot_phase_b2_b3()
    plot_phase_b4_b5_b6()
    plot_phase_b5_3_and_b6_2()
    plot_phase_b5_3_prereg_replication()
    plot_phase_b5_4_correlated()
    plot_phase_c()
    plot_phase_de()
    print(f"Saved figures to {FIGURES}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
