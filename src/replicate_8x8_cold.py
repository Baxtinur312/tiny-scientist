"""Pre-registered multi-seed replication (5 new seeds + 3 exploratory = 8 seeds) on locked N=256 8x8 cold-start boards.

Also runs:
  - Dual causal cross-row trust audit (stress 7-obs + strictly budget-valid 3-of-4) across all 8 seeds,
  - Per-seed diagnostic correlates explaining Seed-33 underperformance,
  - Matched end-to-end single-threaded CPU latency distributions (mean, median, p95) for every method,
  - Component-level CPU latency decomposition (BeliefNet vs. Planner vs. Search) + root-only latency diagnostic.

Architecture, hyperparameters, and model defaults are 100% identical to commit f49c913.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import time
from pathlib import Path

import torch
from torch import nn

from src.envs import device_for
from src.unknown_noise import (
    UnknownNoiseBeliefNet,
    UnknownNoisePlanner,
    _boards_digest,
    _row_p_clean_scalar,
    evaluate_budget_valid_cross_row_intervention,
    evaluate_classical_unknown_policy_full,
    evaluate_cross_row_trust_intervention,
    evaluate_simple_fixed_4cheap,
    evaluate_unknown_belief_suite,
    evaluate_unknown_neural_exact_tree,
    exact_unknown_step_posterior,
    fit_frozen_trust_probe,
    paired_bootstrap_ci,
    sample_unknown_noise_boards,
    solve_exact_unknown_dp,
    train_dp_free_unknown_planner,
    train_unknown_belief,
    unknown_prob_search_choose_action,
    write_csv,
)
from src.verify_paired_results import crossed_seed_board_bootstrap_ci

ROOT = Path(__file__).resolve().parent.parent


def _pct95(xs: list[float]) -> float:
    s = sorted(xs)
    return s[min(len(s) - 1, int(0.95 * len(s)))]


def _fmt_ci(lo: float, hi: float) -> str:
    return f"[{lo * 100:+.2f}, {hi * 100:+.2f}]"


@torch.no_grad()
def _seed_behavioral_diagnostics(
    bnet: UnknownNoiseBeliefNet,
    pln: UnknownNoisePlanner,
    ms: torch.Tensor,
    cs: torch.Tensor,
    device: torch.device,
) -> dict[str, float]:
    """Measure root opening entropy, cheap-probe opening rate, and logit spread on 8x8 cold boards."""
    n = int(ms.size(0))
    z = torch.zeros((n, 8), dtype=torch.long, device=device)
    bud = torch.full((n,), 4, dtype=torch.long, device=device)
    leg = cs.to(device) <= bud[:, None]
    rl, cl, cells, _ = bnet.forward_with_cells(ms.to(device), z, z, z, z)
    logits, _ = pln(ms.to(device), z, z, z, z, cells, rl.sigmoid(), cl.softmax(-1), cs.to(device), bud, leg)
    logits = logits.masked_fill(~leg, -1e9).cpu()
    probs = logits.softmax(dim=-1).clamp_min(1e-9)
    ent = float((-(probs * probs.log()).sum(dim=-1)).mean().item())
    top1 = logits.argmax(dim=-1)
    top_cost = cs[torch.arange(n), top1]
    cheap_rate = float((top_cost == 1).float().mean().item())
    top2 = logits.topk(2, dim=-1).values
    margin = float((top2[:, 0] - top2[:, 1]).mean().item())
    return {
        "opening_entropy": round(ent, 4),
        "opening_cheap_rate": round(cheap_rate, 4),
        "opening_logit_margin": round(margin, 4),
    }


@torch.no_grad()
def _profile_hybrid_latency_and_root_only(
    models: list[tuple[int, UnknownNoiseBeliefNet, nn.Linear, UnknownNoisePlanner]],
    ms: torch.Tensor,
    cs: torch.Tensor,
    ces: torch.Tensor,
    cns: torch.Tensor,
    n_prof: int = 64,
    device: torch.device = torch.device("cpu"),
) -> dict:
    """Decompose hybrid episode CPU latency into BeliefNet / Planner / Search + test root-only guidance."""
    bnet, pln = models[0][1], models[0][3]
    bel_ms_l, pln_ms_l, srch_ms_l = [], [], []
    root_only_rets, root_only_ms = [], []
    full_hyb_rets, full_hyb_ms = [], []

    for i in range(n_prof):
        m = ms[i]; cost = cs[i]; cal_eq = ces[i]; cal_neq = cns[i]
        m_rows = m.tolist(); costs = [int(x) for x in cost.tolist()]
        p_cleans = [_row_p_clean_scalar(int(cal_eq[r].item()), int(cal_neq[r].item())) for r in range(8)]
        m_b = m.unsqueeze(0).to(device); c_b = cost.unsqueeze(0).to(device)
        ce_b = cal_eq.unsqueeze(0).to(device); cn_b = cal_neq.unsqueeze(0).to(device)

        # 1. Exact decomposition of full per-step hybrid episode
        cache: dict[tuple[tuple[int, ...], tuple[int, ...], int], tuple[int, int, float, float, float]] = {}

        def decide_decomp(n0_t, n1_t, b):
            ck = (n0_t, n1_t, b)
            if ck in cache:
                return cache[ck]
            n0_b = torch.tensor([list(n0_t)], dtype=torch.long, device=device)
            n1_b = torch.tensor([list(n1_t)], dtype=torch.long, device=device)
            t0 = time.perf_counter()
            rl, cl, cells, _ = bnet.forward_with_cells(m_b, n0_b, n1_b, ce_b, cn_b)
            t1 = time.perf_counter()
            rp, cp = rl.sigmoid(), cl.softmax(dim=-1)
            b_t = torch.tensor([b], dtype=torch.long, device=device)
            legal = c_b <= b_t[:, None]
            logits, _ = pln(m_b, n0_b, n1_b, ce_b, cn_b, cells, rp, cp, c_b, b_t, legal)
            t2 = time.perf_counter()
            commit_col = int(cp[0].argmax().item())
            legal_rows = [r for r in range(8) if costs[r] <= b]
            if not legal_rows or b <= 0:
                res = (-1, commit_col, (t1 - t0) * 1e3, (t2 - t1) * 1e3, 0.0)
                cache[ck] = res
                return res
            act, _, sms = unknown_prob_search_choose_action(
                m_rows, costs, p_cleans, cp[0].detach().cpu().tolist(), list(n0_t), list(n1_t), b,
                max_nodes=12, max_depth=3, branch_k=3, root_scores=logits[0].detach().cpu().tolist(),
                use_naive_fixed_eps=False,
            )
            res = (act, commit_col, (t1 - t0) * 1e3, (t2 - t1) * 1e3, sms)
            cache[ck] = res
            return res

        def rec_decomp(n0_t, n1_t, b, true_p):
            act, commit_col, mb, mp, ms_s = decide_decomp(n0_t, n1_t, b)
            if act < 0:
                return true_p[commit_col], mb, mp, ms_s
            c0, c1 = n0_t[act], n1_t[act]
            q1, p1, p0 = exact_unknown_step_posterior(true_p, m_rows[act], c0, c1, p_cleans[act])
            nb = b - costs[act]
            r1, mb1, mp1, ms1 = rec_decomp(n0_t, n1_t[:act] + (c1 + 1,) + n1_t[act + 1 :], nb, p1)
            r0, mb0, mp0, ms0 = rec_decomp(n0_t[:act] + (c0 + 1,) + n0_t[act + 1 :], n1_t, nb, p0)
            return (
                q1 * r1 + (1.0 - q1) * r0,
                mb + q1 * mb1 + (1.0 - q1) * mb0,
                mp + q1 * mp1 + (1.0 - q1) * mp0,
                ms_s + q1 * ms1 + (1.0 - q1) * ms0,
            )

        z = tuple([0] * 8)
        r_f, mb_e, mp_e, ms_e = rec_decomp(z, z, 4, [0.125] * 8)
        full_hyb_rets.append(r_f)
        bel_ms_l.append(mb_e); pln_ms_l.append(mp_e); srch_ms_l.append(ms_e)
        full_hyb_ms.append(mb_e + mp_e + ms_e)

        # 2. Root-only neural guidance (1 NN pass at b=4, exact marginal + classical search for b<4)
        cache_ro: dict[tuple[tuple[int, ...], tuple[int, ...], int], tuple[int, float]] = {}

        def rec_ro(n0_t, n1_t, b, true_p):
            ck = (n0_t, n1_t, b)
            if ck not in cache_ro:
                if b == 4:
                    t0 = time.perf_counter()
                    n0_b = torch.zeros((1, 8), dtype=torch.long, device=device)
                    rl, cl, cells, _ = bnet.forward_with_cells(m_b, n0_b, n0_b, ce_b, cn_b)
                    rp, cp = rl.sigmoid(), cl.softmax(dim=-1)
                    b_t = torch.tensor([4], dtype=torch.long, device=device)
                    logits, _ = pln(m_b, n0_b, n0_b, ce_b, cn_b, cells, rp, cp, c_b, b_t, c_b <= b_t[:, None])
                    nn_ms = (time.perf_counter() - t0) * 1e3
                    act, _, sms = unknown_prob_search_choose_action(
                        m_rows, costs, p_cleans, true_p, list(n0_t), list(n1_t), b,
                        max_nodes=12, max_depth=3, branch_k=3, root_scores=logits[0].detach().cpu().tolist(),
                        use_naive_fixed_eps=False,
                    )
                    cache_ro[ck] = (act, nn_ms + sms)
                else:
                    act, _, sms = unknown_prob_search_choose_action(
                        m_rows, costs, p_cleans, true_p, list(n0_t), list(n1_t), b,
                        max_nodes=12, max_depth=3, branch_k=3, root_scores=None,
                        use_naive_fixed_eps=False,
                    )
                    cache_ro[ck] = (act, sms)
            act, ms_step = cache_ro[ck]
            if act < 0:
                return max(true_p), ms_step
            c0, c1 = n0_t[act], n1_t[act]
            q1, p1, p0 = exact_unknown_step_posterior(true_p, m_rows[act], c0, c1, p_cleans[act])
            nb = b - costs[act]
            r1, ms1 = rec_ro(n0_t, n1_t[:act] + (c1 + 1,) + n1_t[act + 1 :], nb, p1)
            r0, ms0 = rec_ro(n0_t[:act] + (c0 + 1,) + n0_t[act + 1 :], n1_t, nb, p0)
            return q1 * r1 + (1.0 - q1) * r0, ms_step + q1 * ms1 + (1.0 - q1) * ms0

        r_ro, ms_ro = rec_ro(z, z, 4, [0.125] * 8)
        root_only_rets.append(r_ro); root_only_ms.append(ms_ro)

    tot_m = statistics.mean(full_hyb_ms)
    return {
        "n_boards": n_prof,
        "seed_profiled": models[0][0],
        "full_hybrid_mean_ret": round(statistics.mean(full_hyb_rets), 5),
        "full_hybrid_mean_ms": round(tot_m, 3),
        "full_hybrid_median_ms": round(statistics.median(full_hyb_ms), 3),
        "full_hybrid_p95_ms": round(_pct95(full_hyb_ms), 3),
        "breakdown_belief_net_ms": round(statistics.mean(bel_ms_l), 3),
        "breakdown_planner_net_ms": round(statistics.mean(pln_ms_l), 3),
        "breakdown_search_tree_ms": round(statistics.mean(srch_ms_l), 3),
        "breakdown_belief_pct": round(100.0 * statistics.mean(bel_ms_l) / max(tot_m, 1e-9), 1),
        "breakdown_planner_pct": round(100.0 * statistics.mean(pln_ms_l) / max(tot_m, 1e-9), 1),
        "breakdown_search_pct": round(100.0 * statistics.mean(srch_ms_l) / max(tot_m, 1e-9), 1),
        "root_only_hybrid_mean_ret": round(statistics.mean(root_only_rets), 5),
        "root_only_hybrid_mean_ms": round(statistics.mean(root_only_ms), 3),
        "root_only_hybrid_median_ms": round(statistics.median(root_only_ms), 3),
        "root_only_hybrid_p95_ms": round(_pct95(root_only_ms), 3),
        "speedup_root_only_vs_full": round(tot_m / max(statistics.mean(root_only_ms), 1e-9), 2),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--threads-train", type=int, default=4)
    p.add_argument("--belief-steps", type=int, default=1800)
    p.add_argument("--pi-steps", type=int, default=300)
    p.add_argument("--rloo-steps", type=int, default=180)
    p.add_argument("--force-retrain-new", action="store_true")
    p.add_argument("--out", default="results/phase_b5_3_unknown")
    opt = p.parse_args(argv)

    manifest = json.loads((ROOT / "results" / "split_manifest.json").read_text(encoding="utf-8"))
    spec = manifest["splits"]["phase_b5_3_prereg_8x8_cold_rep256"]
    exp_seeds: list[int] = list(spec["exploratory_seeds"])
    new_seeds: list[int] = list(spec["prereg_new_seeds"])
    all_seeds: list[int] = list(spec["all_seeds"])
    cfg = spec["suites"]["8x8_cold_b4_rep256"]
    n_boards = int(cfg["n_boards"])
    board_seed = int(cfg["seed"])

    out_dir = ROOT / opt.out
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    device = device_for("cpu")

    # 1. Reload exploratory seeds (unchanged f49c913 checkpoints) & train/load 5 pre-registered new seeds
    torch.set_num_threads(opt.threads_train)
    models: list[tuple[int, UnknownNoiseBeliefNet, nn.Linear, UnknownNoisePlanner]] = []
    seed_belief_stats: dict[int, dict[str, float]] = {}

    print(f"=== PRE-REGISTERED 8-SEED REPLICATION: EXP={exp_seeds} + NEW={new_seeds} ON LOCKED N={n_boards} (seed={board_seed}) ===", flush=True)
    for seed in all_seeds:
        ck_b_path = ckpt_dir / f"unknown_belief-seed{seed}.pt"
        ck_p_path = ckpt_dir / f"unknown_planner_dp_free-seed{seed}.pt"
        must_train = (seed in new_seeds) and (opt.force_retrain_new or not (ck_b_path.exists() and ck_p_path.exists()))
        if must_train:
            print(f"\n--- Training pre-registered NEW seed={seed} (unmodified f49c913 protocol) ---", flush=True)
            bnet, probe, _ = train_unknown_belief(seed, opt.belief_steps, device, out_dir)
            pln, t_pln = train_dp_free_unknown_planner(bnet, seed, device, out_dir, opt.pi_steps, opt.rloo_steps)
            print(f"Trained NEW seed={seed}: planner {t_pln:.1f}s (0 DP, 0 exact Bayes, 0 eps)", flush=True)
        else:
            ck_b = torch.load(ck_b_path, map_location=device, weights_only=False)
            bnet = UnknownNoiseBeliefNet(d=64, ff=160, depth=3).to(device)
            bnet.load_state_dict(ck_b["model"])
            bnet.eval().requires_grad_(False)
            probe = nn.Linear(64, 1).to(device)
            probe.load_state_dict(ck_b["probe"])
            probe.eval().requires_grad_(False)
            ck_p = torch.load(ck_p_path, map_location=device, weights_only=False)
            pln = UnknownNoisePlanner(d_cell=64, d_plan=64, ff=128, n_blocks=2).to(device)
            pln.load_state_dict(ck_p["model"])
            pln.eval().requires_grad_(False)
            tag = "EXP" if seed in exp_seeds else "NEW(cached)"
            print(f"Loaded {tag} seed={seed}", flush=True)

        # Consistent 8x8_cold_t3 belief diagnostic for every seed
        torch.manual_seed(seed + 500)
        ctrl_net = UnknownNoiseBeliefNet(d=64, ff=160, depth=3).to(device).eval().requires_grad_(False)
        ctrl_probe = fit_frozen_trust_probe(ctrl_net, seed + 999, device)
        seed_belief_stats[seed] = evaluate_unknown_belief_suite(bnet, probe, ctrl_net, ctrl_probe, 256, 8, 8, 3, 0, 88002, device)
        models.append((seed, bnet, probe, pln))

    # 2. Single-threaded CPU for clean matched timing distributions & causal diagnostics
    torch.set_num_threads(1)

    print("\n=== DUAL CROSS-ROW TRUST INTERVENTION ACROSS ALL 8 SEEDS (STRESS 7-OBS + BUDGET-VALID 3-OF-4) ===", flush=True)
    cross_rows: list[dict] = []
    bv_by_seed: dict[int, dict] = {}
    for seed, bnet, probe, pln in models:
        cr_st = evaluate_cross_row_trust_intervention(bnet, probe, pln, n_boards=512, seed=2988002, device=device)
        cr_bv = evaluate_budget_valid_cross_row_intervention(bnet, probe, pln, n_boards=2048, seed=6390003, device=device)
        bv_by_seed[seed] = cr_bv
        for cr in (cr_st, cr_bv):
            cross_rows.append({"seed": seed, **cr})
            print(
                f"CrossRow[{cr['regime']:18s}] s={seed} | sel {cr['n_informative_shift']:4d}/{cr['n_boards']} | "
                f"Ex {cr['delta_exact_cond']:+.3f} | Pr {cr['delta_probe_cond']:+.3f} (conc {cr['probe_sign_concordance']*100:4.1f}%) | "
                f"r0_reprobe {cr['delta_row0_reprobe_rate_cond']:+.3f} | act_chg {cr['any_action_change_rate_cond']*100:4.1f}%",
                flush=True,
            )
    write_csv(out_dir / "cross_row_trust_audit.csv", cross_rows)

    # 3. Generate locked N=256 boards from manifest and verify exact SHA-256!
    ms, cs, _, _, ces, cns = sample_unknown_noise_boards(
        n_boards, 8, 8, torch.Generator().manual_seed(board_seed), cost_regime="mixed", k_cal=0
    )
    digest = _boards_digest(ms, cs, ces, cns)
    assert digest == cfg["boards_sha256"], f"Board digest mismatch: {digest} != {cfg['boards_sha256']}"
    print(f"\n=== LOCKED N={n_boards} BOARDS VERIFIED (seed={board_seed}, sha256={digest}) ===", flush=True)

    # Warmup 4 boards to avoid cold-cache timing skew
    for i in range(4):
        evaluate_classical_unknown_policy_full(ms[i], cs[i], ces[i], cns[i], 4, False, 12, "voi", 8)
        solve_exact_unknown_dp(ms[i], cs[i], ces[i], cns[i], 4)
        evaluate_unknown_neural_exact_tree(models[0][1], models[0][3], ms[i], cs[i], ces[i], cns[i], 4, device, 12, None)

    # 4. Evaluate all 9 classical/reference methods with matched end-to-end timing distributions
    classical_specs = [
        ("simple_fixed_4cheap", None),
        ("naive_fixed_eps_voi", (True, 0, "voi", 3, False)),
        ("naive_fixed_eps_srch12", (True, 12, "voi", 3, False)),
        ("exact_marg_voi", (False, 0, "voi", 3, False)),
        ("exact_marg_srch12", (False, 12, "voi", 3, False)),
        ("exact_marg_split_ent_srch12", (False, 12, "split_entropy", 3, False)),
        ("exact_marg_wide_srch12", (False, 12, "voi", 8, False)),
        ("exact_scalar_trust_srch12", (False, 12, "voi", 3, True)),
        ("exact_unknown_dp", "dp"),
    ]
    cls_scores: dict[str, list[float]] = {k: [] for k, _ in classical_specs}
    cls_ms: dict[str, list[float]] = {k: [] for k, _ in classical_specs}
    cls_nodes: dict[str, list[float]] = {k: [] for k, _ in classical_specs}
    cls_max_nd: dict[str, int] = {k: 0 for k, _ in classical_specs}

    for i in range(n_boards):
        r_sf, ms_sf = evaluate_simple_fixed_4cheap(ms[i], cs[i], ces[i], cns[i], 4)
        cls_scores["simple_fixed_4cheap"].append(r_sf)
        cls_ms["simple_fixed_4cheap"].append(ms_sf)
        cls_nodes["simple_fixed_4cheap"].append(0.0)

        for cname, cspec in classical_specs:
            if cname in ("simple_fixed_4cheap", "exact_unknown_dp"):
                continue
            use_n, mnd, rmode, bk, use_sc = cspec
            ev = evaluate_classical_unknown_policy_full(ms[i], cs[i], ces[i], cns[i], 4, use_n, mnd, rmode, bk, use_sc)
            cls_scores[cname].append(ev["expected_return"])
            cls_ms[cname].append(ev["expected_latency_ms"])
            cls_nodes[cname].append(ev["mean_episode_nodes"])
            cls_max_nd[cname] = max(cls_max_nd[cname], int(ev["max_step_nodes_observed"]))

        dp = solve_exact_unknown_dp(ms[i], cs[i], ces[i], cns[i], 4)
        cls_scores["exact_unknown_dp"].append(dp.expected_return)
        cls_ms["exact_unknown_dp"].append(dp.wall_ms)
        cls_nodes["exact_unknown_dp"].append(float(dp.states_visited))
        cls_max_nd["exact_unknown_dp"] = max(cls_max_nd["exact_unknown_dp"], int(dp.states_visited))

    wide_scores = cls_scores["exact_marg_wide_srch12"]
    print(
        f"Classical N={n_boards} | Fixed4 {statistics.mean(cls_scores['simple_fixed_4cheap'])*100:.2f}% | "
        f"SplitEnt {statistics.mean(cls_scores['exact_marg_split_ent_srch12'])*100:.2f}% | "
        f"Marg {statistics.mean(cls_scores['exact_marg_srch12'])*100:.2f}% | "
        f"Scalar {statistics.mean(cls_scores['exact_scalar_trust_srch12'])*100:.2f}% | "
        f"Wide {statistics.mean(wide_scores)*100:.2f}% (med {statistics.median(cls_ms['exact_marg_wide_srch12']):.3f} / "
        f"mean {statistics.mean(cls_ms['exact_marg_wide_srch12']):.3f} / p95 {_pct95(cls_ms['exact_marg_wide_srch12']):.3f} ms) | "
        f"ExactDP {statistics.mean(cls_scores['exact_unknown_dp'])*100:.2f}% (med {statistics.median(cls_ms['exact_unknown_dp']):.3f} / "
        f"mean {statistics.mean(cls_ms['exact_unknown_dp']):.3f} / p95 {_pct95(cls_ms['exact_unknown_dp']):.3f} ms)",
        flush=True,
    )

    # 5. Evaluate all 3 neural arms across all 8 seeds with matched end-to-end timing distributions
    neural_specs = [
        ("dp_free_blind_0search", 0, False),
        ("hybrid_blind_probed_srch12", 12, True),
        ("hybrid_blind_marg_srch12", 12, False),
    ]
    per_seed_scores: dict[str, dict[str, list[float]]] = {a: {} for a, _, _ in neural_specs}
    per_seed_ms: dict[str, dict[str, list[float]]] = {a: {} for a, _, _ in neural_specs}
    per_seed_nodes: dict[str, dict[str, list[float]]] = {a: {} for a, _, _ in neural_specs}
    per_seed_reps: dict[str, dict[str, list[float]]] = {a: {} for a, _, _ in neural_specs}
    per_seed_max_nd: dict[str, dict[str, int]] = {a: {} for a, _, _ in neural_specs}

    for seed, bnet, probe, pln in models:
        for aname, s_nd, use_probe in neural_specs:
            rs, mss, nds, reps = [], [], [], []
            m_st = 0
            for i in range(n_boards):
                ev = evaluate_unknown_neural_exact_tree(
                    bnet, pln, ms[i], cs[i], ces[i], cns[i], 4, device,
                    search_max_nodes=s_nd, probe=(probe if use_probe else None),
                )
                rs.append(float(ev["expected_return"]))
                mss.append(float(ev["expected_latency_ms"]))
                nds.append(float(ev["mean_episode_nodes"]))
                reps.append(float(ev["expected_repeats"]))
                m_st = max(m_st, int(ev["max_step_nodes_observed"]))
            per_seed_scores[aname][str(seed)] = rs
            per_seed_ms[aname][str(seed)] = mss
            per_seed_nodes[aname][str(seed)] = nds
            per_seed_reps[aname][str(seed)] = reps
            per_seed_max_nd[aname][str(seed)] = m_st

        hm_mean = statistics.mean(per_seed_scores["hybrid_blind_marg_srch12"][str(seed)])
        diff_pp = (hm_mean - statistics.mean(wide_scores)) * 100.0
        tag = "EXP" if seed in exp_seeds else "NEW"
        print(
            f"Seed {seed:2d} [{tag}] | Blind0 {statistics.mean(per_seed_scores['dp_free_blind_0search'][str(seed)])*100:.2f}% | "
            f"HybPrb {statistics.mean(per_seed_scores['hybrid_blind_probed_srch12'][str(seed)])*100:.2f}% | "
            f"HybMrg {hm_mean*100:.2f}% (vs Wide {diff_pp:+.2f} pp) | "
            f"med {statistics.median(per_seed_ms['hybrid_blind_marg_srch12'][str(seed)]):.3f} / "
            f"mean {statistics.mean(per_seed_ms['hybrid_blind_marg_srch12'][str(seed)]):.3f} / "
            f"p95 {_pct95(per_seed_ms['hybrid_blind_marg_srch12'][str(seed)]):.3f} ms",
            flush=True,
        )

    # 6. Build rep_8x8_cold_256.csv (classical + exploratory_3seeds + prereg_new_5seeds + all_8seeds)
    summary_rows: list[dict] = []
    wide_mean = statistics.mean(wide_scores)
    for cname, _ in classical_specs:
        arr = cls_scores[cname]
        _, lo_b, hi_b = paired_bootstrap_ci([arr[i] - wide_scores[i] for i in range(n_boards)])
        summary_rows.append({
            "cohort": "classical",
            "method": cname,
            "boards_sha256": digest,
            "n_boards": n_boards,
            "n_seeds": 1,
            "expected_return": round(statistics.mean(arr), 5),
            "delta_vs_wide_pp": round((statistics.mean(arr) - wide_mean) * 100.0, 3),
            "ci95_board_vs_wide_pp": _fmt_ci(lo_b, hi_b),
            "ci95_crossed_seed_board_vs_wide_pp": "N/A",
            "seeds_beating_wide": "N/A",
            "mean_ms": round(statistics.mean(cls_ms[cname]), 3),
            "median_ms": round(statistics.median(cls_ms[cname]), 3),
            "p95_ms": round(_pct95(cls_ms[cname]), 3),
            "mean_episode_nodes": round(statistics.mean(cls_nodes[cname]), 2),
            "max_step_nodes_observed": cls_max_nd[cname],
        })

    for cohort_name, cseeds in [
        ("exploratory_3seeds", exp_seeds),
        ("prereg_new_5seeds", new_seeds),
        ("all_8seeds", all_seeds),
    ]:
        for aname, _, _ in neural_specs:
            ps_list = [per_seed_scores[aname][str(s)] for s in cseeds]
            b_means = [statistics.mean(ps_list[k][i] for k in range(len(cseeds))) for i in range(n_boards)]
            all_ms = [v for s in cseeds for v in per_seed_ms[aname][str(s)]]
            all_nd = [v for s in cseeds for v in per_seed_nodes[aname][str(s)]]
            max_st = max(per_seed_max_nd[aname][str(s)] for s in cseeds)
            _, lo_b, hi_b = paired_bootstrap_ci([b_means[i] - wide_scores[i] for i in range(n_boards)])
            _, lo_c, hi_c = crossed_seed_board_bootstrap_ci(ps_list, wide_scores)
            n_win = sum(1 for arr in ps_list if statistics.mean(arr) > wide_mean)
            summary_rows.append({
                "cohort": cohort_name,
                "method": aname,
                "boards_sha256": digest,
                "n_boards": n_boards,
                "n_seeds": len(cseeds),
                "expected_return": round(statistics.mean(b_means), 5),
                "delta_vs_wide_pp": round((statistics.mean(b_means) - wide_mean) * 100.0, 3),
                "ci95_board_vs_wide_pp": _fmt_ci(lo_b, hi_b),
                "ci95_crossed_seed_board_vs_wide_pp": _fmt_ci(lo_c, hi_c),
                "seeds_beating_wide": f"{n_win}/{len(cseeds)}",
                "mean_ms": round(statistics.mean(all_ms), 3),
                "median_ms": round(statistics.median(all_ms), 3),
                "p95_ms": round(_pct95(all_ms), 3),
                "mean_episode_nodes": round(statistics.mean(all_nd), 2),
                "max_step_nodes_observed": max_st,
            })

    write_csv(out_dir / "rep_8x8_cold_256.csv", summary_rows)

    # 7. Per-seed diagnostic table (explaining Seed-33 & seed-to-seed variance across all 8 seeds)
    per_seed_rows: list[dict] = []
    for seed, bnet, probe, pln in models:
        beh = _seed_behavioral_diagnostics(bnet, pln, ms, cs, device)
        hm_arr = per_seed_scores["hybrid_blind_marg_srch12"][str(seed)]
        _, lo_s, hi_s = paired_bootstrap_ci([hm_arr[i] - wide_scores[i] for i in range(n_boards)])
        bs = seed_belief_stats[seed]
        bv = bv_by_seed[seed]
        hm_ms_l = per_seed_ms["hybrid_blind_marg_srch12"][str(seed)]
        per_seed_rows.append({
            "seed": seed,
            "cohort": "exploratory" if seed in exp_seeds else "prereg_new",
            "boards_sha256": digest,
            "dp_free_blind_0search_ret": round(statistics.mean(per_seed_scores["dp_free_blind_0search"][str(seed)]), 5),
            "hybrid_blind_probed_srch12_ret": round(statistics.mean(per_seed_scores["hybrid_blind_probed_srch12"][str(seed)]), 5),
            "hybrid_blind_marg_srch12_ret": round(statistics.mean(hm_arr), 5),
            "delta_vs_wide_pp": round((statistics.mean(hm_arr) - wide_mean) * 100.0, 3),
            "ci95_hyb_marg_vs_wide_pp": _fmt_ci(lo_s, hi_s),
            "mean_ms": round(statistics.mean(hm_ms_l), 3),
            "median_ms": round(statistics.median(hm_ms_l), 3),
            "p95_ms": round(_pct95(hm_ms_l), 3),
            "expected_repeats": round(statistics.mean(per_seed_reps["hybrid_blind_marg_srch12"][str(seed)]), 3),
            "opening_entropy": beh["opening_entropy"],
            "opening_cheap_rate": beh["opening_cheap_rate"],
            "opening_logit_margin": beh["opening_logit_margin"],
            "belief_gap_closed": bs["gap_closed"],
            "belief_kl": bs["posterior_kl"],
            "belief_ece": bs["ece_learned"],
            "probe_trust_auc": bs["probe_trust_auc"],
            "cross_row_bv_probe_delta": bv["delta_probe_cond"],
            "cross_row_bv_reprobe_delta": bv["delta_row0_reprobe_rate_cond"],
            "cross_row_bv_act_change": bv["any_action_change_rate_cond"],
        })
    write_csv(out_dir / "rep_8x8_cold_256_per_seed.csv", per_seed_rows)

    # 8. Save full-precision raw JSON for independent verification
    raw_payload = {
        "boards_sha256": digest,
        "seed": board_seed,
        "n_boards": n_boards,
        "exploratory_seeds": exp_seeds,
        "prereg_new_seeds": new_seeds,
        "all_seeds": all_seeds,
        **{cname: [float(x) for x in cls_scores[cname]] for cname, _ in classical_specs},
        "per_seed": per_seed_scores,
    }
    (out_dir / "rep_8x8_cold_256_boards.json").write_text(json.dumps(raw_payload, indent=2), encoding="utf-8")

    # 9. Component-level CPU latency decomposition + root-only efficiency diagnostic
    print("\n=== CPU LATENCY DECOMPOSITION & ROOT-ONLY DIAGNOSTIC (64 BOARDS, 1-THREAD CPU) ===", flush=True)
    lat_prof = _profile_hybrid_latency_and_root_only(models, ms, cs, ces, cns, n_prof=64, device=device)
    (out_dir / "hybrid_latency_profile.json").write_text(json.dumps(lat_prof, indent=2), encoding="utf-8")
    print(json.dumps(lat_prof, indent=2), flush=True)

    # Print final pre-registered cohort verdicts
    print("\n=== PRE-REGISTERED COHORT SUMMARY (HYBRID vs. WIDE ON LOCKED N=256) ===", flush=True)
    for row in summary_rows:
        if row["method"] == "hybrid_blind_marg_srch12":
            print(
                f"{row['cohort']:18s} | HybMrg {row['expected_return']*100:.2f}% vs Wide {wide_mean*100:.2f}% "
                f"({row['delta_vs_wide_pp']:+.3f} pp) | wins {row['seeds_beating_wide']} | "
                f"board CI {row['ci95_board_vs_wide_pp']} | crossed seed×board CI {row['ci95_crossed_seed_board_vs_wide_pp']} | "
                f"med {row['median_ms']:.3f} / mean {row['mean_ms']:.3f} / p95 {row['p95_ms']:.3f} ms",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
