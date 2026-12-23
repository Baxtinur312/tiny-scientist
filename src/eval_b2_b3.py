"""Phase B2 & Phase B3 Evaluation Suite: Objective Alignment, Exact Endgame, and Safe Branch-and-Bound.

Runs three reproducible, single-threaded-latency-benchmarked studies:
  1. Phase B2 (Objective Alignment & Exact Endgame):
     Compares Entropy Greedy, UB-Peeling Greedy (zero search!), Neural Planners (5-seed pair_t0_37k
     & 3-seed b1_axial_pi), and their +Exact(b<=1) / +Exact(b<=2) hybrids against Exact DP across
     board sizes 8x8, 12x12, 16x16, 24x24, 32x32 (budgets 4 and 5).
  2. Phase B3A (Lossless Exact Search Scaling):
     Benchmarks unordered Exact DP vs. Admissible Branch-and-Bound under 5 move orderings
     (`natural`, `entropy`, `ub_peeling`, `neural_pair_root`, `neural_axial_root`) on exact accuracy,
     nodes expanded, pruned branches, and median/mean wall-clock latency (ms).
  3. Phase B3B & B3C (Anytime Node/Latency Budgets & Unsafe Top-k Neural Pruning Audit):
     Measures accuracy vs. matched node budgets and matched wall-clock time budgets (including neural
     inference overhead!), and quantifies how often unsafe top-2 / top-4 neural pruning drops every
     exact-optimal opening across sizes 8x8..32x32.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from pathlib import Path

import torch
from torch import nn

from src.ablate_b1 import build_planner
from src.envs import (
    device_for,
    generate_boolean_families,
    sample_boolean_boards,
    sample_mixed_cost_boards,
)
from src.models import AxialPlanner, BeliefNetwork
from src.search import (
    compute_neural_root_scores,
    evaluate_b2_hybrid_board,
    execute_policy_tree,
    extract_board_bitmasks,
    plan_bnb,
    solve_bnb,
    solve_exact_dp,
    unsafe_topk_opening_loss,
)
from src.train_planner import load_frozen_belief


def load_pair_checkpoints(
    base_dir: Path,
    ckpt_dir: Path,
    seeds: list[int],
    device: torch.device,
) -> list[tuple[int, BeliefNetwork, nn.Module]]:
    loaded = []
    for s in seeds:
        belief = load_frozen_belief(base_dir, "natural", s, device)
        ckpt_path = ckpt_dir / f"pair_t0_37k-seed{s}-final.pt"
        if ckpt_path.exists():
            planner = build_planner("pair_t0_37k", belief.d).to(device)
            sd = torch.load(ckpt_path, map_location=device, weights_only=False)
            planner.load_state_dict(sd["model"] if "model" in sd else sd)
            planner.eval()
            loaded.append((s, belief, planner))
    return loaded


def load_axial_checkpoints(
    base_dir: Path,
    phase_b_dir: Path,
    seeds: list[int],
    device: torch.device,
) -> list[tuple[int, BeliefNetwork, nn.Module]]:
    loaded = []
    for s in seeds:
        ckpt_path = phase_b_dir / f"b1_axial_pi-seed{s}-best.pt"
        if ckpt_path.exists():
            belief = load_frozen_belief(base_dir, "natural", s, device)
            planner = AxialPlanner(d_cell=belief.d, d_plan=64, ff=128, n_blocks=2).to(device)
            sd = torch.load(ckpt_path, map_location=device, weights_only=False)
            planner.load_state_dict(sd["model"] if "model" in sd else sd)
            planner.eval()
            loaded.append((s, belief, planner))
    return loaded


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", default="results/phase_a_compare")
    p.add_argument("--pair-ckpt-dir", default="results/phase_b1_5seed/checkpoints")
    p.add_argument("--axial-ckpt-dir", default="results/phase_b")
    p.add_argument("--pair-seeds", type=int, nargs="+", default=[11, 22, 33, 44, 55])
    p.add_argument("--axial-seeds", type=int, nargs="+", default=[11, 22, 33])
    p.add_argument("--n-boards", type=int, default=64)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--out", default="results/phase_b2_b3")
    opt = p.parse_args(argv)

    # Single-threaded CPU for clean, reproducible latency comparisons
    torch.set_num_threads(opt.threads)
    device = device_for("cpu")
    out_dir = Path(opt.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    pair_models = load_pair_checkpoints(Path(opt.base), Path(opt.pair_ckpt_dir), opt.pair_seeds, device)
    axial_models = load_axial_checkpoints(Path(opt.base), Path(opt.axial_ckpt_dir), opt.axial_seeds, device)
    assert pair_models, f"No pair_t0_37k checkpoints found in {opt.pair_ckpt_dir}"
    assert axial_models, f"No b1_axial_pi checkpoints found in {opt.axial_ckpt_dir}"
    print(f"Loaded {len(pair_models)} pair_t0_37k seeds and {len(axial_models)} b1_axial_pi seeds.", flush=True)

    # Shared deterministic board grid (fresh seeds disjoint from all training streams)
    grid_specs = [
        ("8x8", 8, 4, 710001),
        ("12x12", 12, 4, 710002),
        ("16x16", 16, 4, 710003),
        ("24x24", 24, 4, 710004),
        ("32x32", 32, 4, 710005),
        ("24x24", 24, 5, 710004),
        ("32x32", 32, 5, 710005),
    ]
    board_cache: dict[tuple[str, int], tuple[torch.Tensor, torch.Tensor]] = {}
    for label, k, _, bseed in grid_specs:
        if (label, bseed) not in board_cache:
            board_cache[(label, bseed)] = sample_mixed_cost_boards(
                opt.n_boards, torch.Generator().manual_seed(bseed), k=k
            )

    # Warmup PyTorch kernels & Python bytecode before latency timing
    w_m, w_c = board_cache[("8x8", 710001)]
    for i in range(4):
        solve_exact_dp(w_m[i], w_c[i], 4)
        solve_bnb(w_m[i], w_c[i], 4, ordering="ub_peeling")
        compute_neural_root_scores(pair_models[0][1], pair_models[0][2], w_m[i], w_c[i], 4, device)
        compute_neural_root_scores(axial_models[0][1], axial_models[0][2], w_m[i], w_c[i], 4, device)

    # =========================================================================
    # PART 1: PHASE B2 — OBJECTIVE ALIGNMENT & EXACT ENDGAME (b <= 1, b <= 2)
    # =========================================================================
    # Use 4 threads for accuracy-only Part 1 & Part 4; switch strictly to opt.threads (1) for timed Parts 2 & 3
    torch.set_num_threads(4)
    print("\n=== PART 1: PHASE B2 OBJECTIVE ALIGNMENT & EXACT ENDGAME ===", flush=True)
    b2_rows: list[dict] = []
    # Also store DP exact results per board so Part 2/3 can reuse root scores cleanly
    dp_root_cache: dict[tuple[str, int], list] = {}

    for label, k, budget, bseed in grid_specs:
        ms, cs = board_cache[(label, bseed)]
        n_b = len(ms)

        # Classical deterministic methods
        acc_eig = []
        acc_eig1 = []
        acc_eig2 = []
        acc_ub = []
        acc_ub2 = []
        acc_dp = []
        dp_res_list = []

        for i in range(n_b):
            need_root = budget == 4 and label in ("8x8", "16x16", "24x24", "32x32")
            r_dp = solve_exact_dp(ms[i], cs[i], budget, record_root_scores=need_root)
            dp_res_list.append(r_dp)
            acc_dp.append(r_dp.accuracy)
            acc_eig.append(evaluate_b2_hybrid_board(ms[i], cs[i], budget, "exact_eig_cost", 0)[0])
            acc_eig1.append(evaluate_b2_hybrid_board(ms[i], cs[i], budget, "exact_eig_cost", 1)[0])
            acc_eig2.append(evaluate_b2_hybrid_board(ms[i], cs[i], budget, "exact_eig_cost", 2)[0])
            acc_ub.append(evaluate_b2_hybrid_board(ms[i], cs[i], budget, "ub_peeling", 0)[0])
            acc_ub2.append(evaluate_b2_hybrid_board(ms[i], cs[i], budget, "ub_peeling", 2)[0])
        dp_root_cache[(label, budget)] = dp_res_list

        # 5-seed Neural Pairwise (pure, +exact b<=1, +exact b<=2) sharing deterministic prefix cache per board
        p0_seeds, p1_seeds, p2_seeds = [], [], []
        for _, belief, planner in pair_models:
            s0 = s1 = s2 = 0.0
            for i in range(n_b):
                ncache: dict[tuple[int, ...], int] = {}
                s0 += evaluate_b2_hybrid_board(ms[i], cs[i], budget, "neural_actor", 0, belief, planner, device, ncache)[0]
                s1 += evaluate_b2_hybrid_board(ms[i], cs[i], budget, "neural_actor", 1, belief, planner, device, ncache)[0]
                s2 += evaluate_b2_hybrid_board(ms[i], cs[i], budget, "neural_actor", 2, belief, planner, device, ncache)[0]
            p0_seeds.append(s0 / n_b)
            p1_seeds.append(s1 / n_b)
            p2_seeds.append(s2 / n_b)

        # 3-seed Neural Axial (pure, +exact b<=2)
        a0_seeds, a2_seeds = [], []
        for _, belief, planner in axial_models:
            s0 = s2 = 0.0
            for i in range(n_b):
                ncache = {}
                s0 += evaluate_b2_hybrid_board(ms[i], cs[i], budget, "neural_actor", 0, belief, planner, device, ncache)[0]
                s2 += evaluate_b2_hybrid_board(ms[i], cs[i], budget, "neural_actor", 2, belief, planner, device, ncache)[0]
            a0_seeds.append(s0 / n_b)
            a2_seeds.append(s2 / n_b)

        row = {
            "board": label,
            "k": k,
            "budget": budget,
            "n_boards": n_b,
            "entropy_greedy": round(sum(acc_eig) / n_b, 5),
            "entropy_plus_b1": round(sum(acc_eig1) / n_b, 5),
            "entropy_plus_b2": round(sum(acc_eig2) / n_b, 5),
            "ub_peeling_greedy": round(sum(acc_ub) / n_b, 5),
            "ub_peeling_plus_b2": round(sum(acc_ub2) / n_b, 5),
            "pair_5seed": round(sum(p0_seeds) / len(p0_seeds), 5),
            "pair_5seed_plus_b1": round(sum(p1_seeds) / len(p1_seeds), 5),
            "pair_5seed_plus_b2": round(sum(p2_seeds) / len(p2_seeds), 5),
            "axial_3seed": round(sum(a0_seeds) / len(a0_seeds), 5),
            "axial_3seed_plus_b2": round(sum(a2_seeds) / len(a2_seeds), 5),
            "exact_dp": round(sum(acc_dp) / n_b, 5),
        }
        b2_rows.append(row)
        print(
            f"{label:5s} b={budget} | EIG {row['entropy_greedy']*100:5.2f} -> +b1 {row['entropy_plus_b1']*100:5.2f} -> +b2 {row['entropy_plus_b2']*100:5.2f}% | "
            f"UB-Peel {row['ub_peeling_greedy']*100:5.2f} -> +b2 {row['ub_peeling_plus_b2']*100:5.2f}% | "
            f"Pair {row['pair_5seed']*100:5.2f} -> +b2 {row['pair_5seed_plus_b2']*100:5.2f}% | DP {row['exact_dp']*100:5.2f}%",
            flush=True,
        )
    write_csv(out_dir / "b2_endgame.csv", b2_rows)

    # =========================================================================
    # PART 2: PHASE B3A — LOSSLESS EXACT BRANCH-AND-BOUND VS. UNORDERED DP
    # =========================================================================
    torch.set_num_threads(opt.threads)
    print("\n=== PART 2: PHASE B3A LOSSLESS ADMISSIBLE BRANCH-AND-BOUND SCALING ===", flush=True)
    b3_rows: list[dict] = []
    pair_b0, pair_p0 = pair_models[0][1], pair_models[0][2]
    axial_b0, axial_p0 = axial_models[0][1], axial_models[0][2]

    for label, k, budget, bseed in grid_specs:
        ms, cs = board_cache[(label, bseed)]
        n_b = len(ms)

        methods = [
            "exact_dp_unordered",
            "bnb_natural",
            "bnb_entropy",
            "bnb_ub_peeling",
            "bnb_neural_pair_root",
            "bnb_neural_axial_root",
        ]
        stats = {mname: {"ms": [], "search_ms": [], "nodes": [], "pruned": [], "acc": []} for mname in methods}

        for i in range(n_b):
            r_dp = solve_exact_dp(ms[i], cs[i], budget, record_root_scores=False)
            stats["exact_dp_unordered"]["ms"].append(r_dp.wall_ms)
            stats["exact_dp_unordered"]["search_ms"].append(r_dp.wall_ms)
            stats["exact_dp_unordered"]["nodes"].append(r_dp.nodes_expanded)
            stats["exact_dp_unordered"]["pruned"].append(0)
            stats["exact_dp_unordered"]["acc"].append(r_dp.accuracy)

            for ord_name, mname in [("natural", "bnb_natural"), ("entropy", "bnb_entropy"), ("ub_peeling", "bnb_ub_peeling")]:
                rb = solve_bnb(ms[i], cs[i], budget, ordering=ord_name)
                assert rb.identifiable == r_dp.identifiable, f"Lossless violation in {mname} on {label} b={budget} #{i}!"
                stats[mname]["ms"].append(rb.wall_ms)
                stats[mname]["search_ms"].append(rb.wall_ms)
                stats[mname]["nodes"].append(rb.nodes_expanded)
                stats[mname]["pruned"].append(rb.pruned_branches)
                stats[mname]["acc"].append(rb.accuracy)

            # Neural root ordering (1 forward pass at root, fast ub_peeling inside)
            for mname, bnet, pln in [
                ("bnb_neural_pair_root", pair_b0, pair_p0),
                ("bnb_neural_axial_root", axial_b0, axial_p0),
            ]:
                r_scores, nn_ms = compute_neural_root_scores(bnet, pln, ms[i], cs[i], budget, device)
                rb = solve_bnb(ms[i], cs[i], budget, ordering="ub_peeling", root_priority=r_scores, include_external_ms=nn_ms)
                assert rb.identifiable == r_dp.identifiable, f"Lossless violation in {mname} on {label} b={budget} #{i}!"
                stats[mname]["ms"].append(rb.wall_ms)
                stats[mname]["search_ms"].append(rb.wall_ms - nn_ms)
                stats[mname]["nodes"].append(rb.nodes_expanded)
                stats[mname]["pruned"].append(rb.pruned_branches)
                stats[mname]["acc"].append(rb.accuracy)

        dp_med = statistics.median(stats["exact_dp_unordered"]["ms"])
        dp_nodes = statistics.mean(stats["exact_dp_unordered"]["nodes"])
        for mname in methods:
            st = stats[mname]
            med_ms = statistics.median(st["ms"])
            mean_ms = statistics.mean(st["ms"])
            med_search_ms = statistics.median(st["search_ms"])
            mean_nodes = statistics.mean(st["nodes"])
            mean_pruned = statistics.mean(st["pruned"])
            row = {
                "board": label,
                "k": k,
                "budget": budget,
                "method": mname,
                "exact_acc": round(statistics.mean(st["acc"]), 5),
                "median_ms": round(med_ms, 4),
                "mean_ms": round(mean_ms, 4),
                "median_search_only_ms": round(med_search_ms, 4),
                "mean_nodes": round(mean_nodes, 2),
                "mean_pruned": round(mean_pruned, 2),
                "speedup_vs_dp_median": round(dp_med / max(med_ms, 1e-9), 2),
                "node_reduction_vs_dp": round(dp_nodes / max(mean_nodes, 1e-9), 2),
            }
            b3_rows.append(row)
        ub_r = [r for r in b3_rows if r["board"] == label and r["budget"] == budget and r["method"] == "bnb_ub_peeling"][0]
        ent_r = [r for r in b3_rows if r["board"] == label and r["budget"] == budget and r["method"] == "bnb_entropy"][0]
        nn_r = [r for r in b3_rows if r["board"] == label and r["budget"] == budget and r["method"] == "bnb_neural_pair_root"][0]
        print(
            f"{label:5s} b={budget} | DP {dp_med:7.3f}ms ({dp_nodes:7.0f}n) | "
            f"BnB-Ent {ent_r['median_ms']:6.3f}ms ({ent_r['mean_nodes']:5.0f}n, {ent_r['speedup_vs_dp_median']:4.1f}x) | "
            f"BnB-UB {ub_r['median_ms']:6.3f}ms ({ub_r['mean_nodes']:5.0f}n, {ub_r['speedup_vs_dp_median']:4.1f}x) | "
            f"BnB-PairRoot {nn_r['median_ms']:6.3f}ms (srch {nn_r['median_search_only_ms']:5.3f}ms, {nn_r['mean_nodes']:5.0f}n)",
            flush=True,
        )
    write_csv(out_dir / "b3_search.csv", b3_rows)

    # =========================================================================
    # PART 3: PHASE B3B — ANYTIME NODE-BUDGETED & WALL-CLOCK TIME-BUDGETED B&B
    # =========================================================================
    print("\n=== PART 3: PHASE B3B ANYTIME NODE & WALL-CLOCK BUDGET CURVES ===", flush=True)
    any_rows: list[dict] = []
    hard_specs = [("24x24", 24, 4, 710004), ("32x32", 32, 4, 710005), ("32x32", 32, 5, 710005)]

    for label, k, budget, bseed in hard_specs:
        ms, cs = board_cache[(label, bseed)]
        n_b = len(ms)
        # Precompute neural root scores once for node-budgeted study (keeping measured nn_ms for time-budgeted!)
        pair_roots = [compute_neural_root_scores(pair_b0, pair_p0, ms[i], cs[i], budget, device) for i in range(n_b)]
        axial_roots = [compute_neural_root_scores(axial_b0, axial_p0, ms[i], cs[i], budget, device) for i in range(n_b)]

        for max_nodes in (8, 32, 128, 512):
            for mname, ord_name, roots in [
                ("bnb_entropy", "entropy", None),
                ("bnb_ub_peeling", "ub_peeling", None),
                ("bnb_neural_pair_root", "ub_peeling", pair_roots),
                ("bnb_neural_axial_root", "ub_peeling", axial_roots),
            ]:
                accs, times, nodes_list = [], [], []
                overruns = 0
                for i in range(n_b):
                    rp = roots[i][0] if roots is not None else None
                    ext = roots[i][1] if roots is not None else 0.0
                    rb = solve_bnb(ms[i], cs[i], budget, ordering=ord_name, root_priority=rp, max_nodes=max_nodes, include_external_ms=ext)
                    if rb.nodes_expanded > max_nodes:
                        overruns += 1
                    accs.append(rb.accuracy)
                    times.append(rb.wall_ms)
                    nodes_list.append(rb.nodes_expanded)
                times_sorted = sorted(times)
                p95_ms = times_sorted[min(len(times_sorted) - 1, int(0.95 * len(times_sorted)))]
                any_rows.append({
                    "board": label,
                    "budget": budget,
                    "limit_type": "max_nodes",
                    "limit_val": max_nodes,
                    "method": mname,
                    "accuracy": round(statistics.mean(accs), 5),
                    "median_ms": round(statistics.median(times), 4),
                    "p95_ms": round(p95_ms, 4),
                    "max_ms": round(max(times), 4),
                    "whole_call_median_ms": round(statistics.median(times), 4),
                    "whole_call_p95_ms": round(p95_ms, 4),
                    "mean_nodes": round(statistics.mean(nodes_list), 2),
                    "max_nodes_observed": max(nodes_list),
                    "strict_feasible_rate": round(1.0 - overruns / n_b, 4),
                    "whole_call_strict_feasible_rate": round(1.0 - overruns / n_b, 4),
                })

        # Matched wall-clock time-limit curves (3 repeated passes; BOTH planner-only `plan_bnb` AND whole-call `solve_bnb`!)
        for tlim in (0.5, 1.5, 5.0, 15.0):
            for mname, ord_name, roots in [
                ("bnb_entropy", "entropy", None),
                ("bnb_ub_peeling", "ub_peeling", None),
                ("bnb_neural_pair_root", "ub_peeling", pair_roots),
            ]:
                accs, plan_times, whole_times, nodes_list = [], [], [], []
                plan_feas = 0
                whole_feas = 0
                n_passes = 3
                for p_idx in range(n_passes):
                    for i in range(n_b):
                        rp = roots[i][0] if roots is not None else None
                        ext = roots[i][1] if roots is not None else 0.0
                        # 1. Timed planner-only boundary (outer timer around `plan_bnb`, scored separately!)
                        tp0 = time.perf_counter()
                        pl = plan_bnb(
                            ms[i], cs[i], budget, ordering=ord_name, root_priority=rp,
                            time_limit_ms=tlim, include_external_ms=ext,
                        )
                        p_outer_ms = (time.perf_counter() - tp0) * 1000.0 + ext
                        if pl.budget_feasible and p_outer_ms <= tlim:
                            plan_feas += 1
                        plan_times.append(p_outer_ms)
                        if p_idx == 0:
                            if pl.exact:
                                accs.append(pl.accuracy)
                            else:
                                rm_i, co_i, nc_i = extract_board_bitmasks(ms[i], cs[i])
                                accs.append(execute_policy_tree(rm_i, co_i, nc_i, budget, pl.policy, "ub_peeling"))
                            nodes_list.append(pl.nodes_expanded)
                        # 2. Whole-call boundary (outer timer around `solve_bnb` incl. `execute_policy_tree`)
                        tw0 = time.perf_counter()
                        rb = solve_bnb(
                            ms[i], cs[i], budget, ordering=ord_name, root_priority=rp,
                            time_limit_ms=tlim, include_external_ms=ext,
                        )
                        w_outer_ms = (time.perf_counter() - tw0) * 1000.0 + ext
                        if rb.budget_feasible and w_outer_ms <= tlim:
                            whole_feas += 1
                        whole_times.append(w_outer_ms)
                pt_s = sorted(plan_times)
                wt_s = sorted(whole_times)
                p95_p = pt_s[min(len(pt_s) - 1, int(0.95 * len(pt_s)))]
                p95_w = wt_s[min(len(wt_s) - 1, int(0.95 * len(wt_s)))]
                tot_calls = n_passes * n_b
                any_rows.append({
                    "board": label,
                    "budget": budget,
                    "limit_type": "time_ms",
                    "limit_val": tlim,
                    "method": mname,
                    "accuracy": round(statistics.mean(accs), 5),
                    "median_ms": round(statistics.median(plan_times), 4),
                    "p95_ms": round(p95_p, 4),
                    "max_ms": round(max(plan_times), 4),
                    "whole_call_median_ms": round(statistics.median(whole_times), 4),
                    "whole_call_p95_ms": round(p95_w, 4),
                    "mean_nodes": round(statistics.mean(nodes_list), 2),
                    "max_nodes_observed": max(nodes_list),
                    "strict_feasible_rate": round(plan_feas / tot_calls, 4),
                    "whole_call_strict_feasible_rate": round(whole_feas / tot_calls, 4),
                })
        print(f"Completed anytime curves for {label} b={budget}.", flush=True)
    write_csv(out_dir / "b3_anytime.csv", any_rows)

    # =========================================================================
    # PART 4: PHASE B3C — UNSAFE TOP-K NEURAL PRUNING FAILURE AUDIT
    # =========================================================================
    torch.set_num_threads(4)
    print("\n=== PART 4: PHASE B3C UNSAFE TOP-K NEURAL PRUNING AUDIT ===", flush=True)
    _, ood_rules = generate_boolean_families()
    o8_m, o8_c = sample_boolean_boards(ood_rules, opt.n_boards, seed=710099)
    o8_dp = [solve_exact_dp(o8_m[i], o8_c[i], 4, record_root_scores=True) for i in range(opt.n_boards)]

    topk_suites = [
        ("8x8_random", board_cache[("8x8", 710001)][0], board_cache[("8x8", 710001)][1], dp_root_cache[("8x8", 4)]),
        ("8x8_ood_bool", o8_m, o8_c, o8_dp),
        ("16x16_random", board_cache[("16x16", 710003)][0], board_cache[("16x16", 710003)][1], dp_root_cache[("16x16", 4)]),
        ("24x24_random", board_cache[("24x24", 710004)][0], board_cache[("24x24", 710004)][1], dp_root_cache[("24x24", 4)]),
        ("32x32_random", board_cache[("32x32", 710005)][0], board_cache[("32x32", 710005)][1], dp_root_cache[("32x32", 4)]),
    ]
    topk_rows: list[dict] = []
    for sname, ms, cs, dp_list in topk_suites:
        n_b = len(ms)
        n_cols = int(ms.size(2))
        for model_name, models in [("pair_5seed", pair_models), ("axial_3seed", axial_models)]:
            # Compute root scores once per (model, board) and evaluate both top_k=2 and top_k=4
            per_seed_scores = [
                [compute_neural_root_scores(belief, planner, ms[i], cs[i], 4, device)[0] for i in range(n_b)]
                for _, belief, planner in models
            ]
            for top_k in (2, 4):
                drop_rates = []
                loss_vals = []
                for seed_scores in per_seed_scores:
                    drops = 0
                    losses = 0.0
                    for i in range(n_b):
                        dropped, loss = unsafe_topk_opening_loss(dp_list[i].root_scores, seed_scores[i], n_cols, top_k=top_k)
                        drops += int(dropped)
                        losses += loss
                    drop_rates.append(drops / n_b)
                    loss_vals.append(losses / n_b)
                row = {
                    "suite": sname,
                    "model": model_name,
                    "top_k": top_k,
                    "drop_all_optimal_rate": round(statistics.mean(drop_rates), 5),
                    "unavoidable_loss_pp": round(statistics.mean(loss_vals) * 100.0, 3),
                    "admissible_bnb_drop_rate": 0.0,
                    "admissible_bnb_loss_pp": 0.0,
                }
                topk_rows.append(row)
                if top_k == 2:
                    print(
                        f"{sname:13s} | {model_name:11s} top-2 unsafe pruning drops ALL optimal openings: "
                        f"{row['drop_all_optimal_rate']*100:5.2f}% (unavoidable loss {row['unavoidable_loss_pp']:.2f} pp) vs. BnB 0.00%",
                        flush=True,
                    )
    write_csv(out_dir / "b3_unsafe_topk.csv", topk_rows)

    summary = {
        "n_boards": opt.n_boards,
        "threads": opt.threads,
        "pair_seeds": [s for s, _, _ in pair_models],
        "axial_seeds": [s for s, _, _ in axial_models],
        "b2_endgame": b2_rows,
        "b3_unsafe_top2_pair": [r for r in topk_rows if r["model"] == "pair_5seed" and r["top_k"] == 2],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved all Phase B2/B3 benchmarks to {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
