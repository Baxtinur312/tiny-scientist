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


def main() -> int:
    FIGURES.mkdir(parents=True, exist_ok=True)
    setup_style()
    plot_phase_a()
    plot_phase_b()
    plot_phase_b1_audit()
    plot_phase_b2_b3()
    plot_phase_c()
    plot_phase_de()
    print(f"Saved figures to {FIGURES}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
