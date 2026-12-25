"""Phase B5.4 Stage 2 (isolated dev64 diagnostics & Claude Opus 5.6 Arm A/B teacher controls)
and Stage 3 (100% DP-free multi-round self-play PI 2x2 ablation + locked confirm128_v2 evaluation).

Strict purity guarantee:
- `train_dp_free_corr_planner_v2()` (used for Stage 3) is 100% DP-free, exact-Bayes-free, and zero-input-eps.
  It calls ONLY `CorrBankBeliefNet`, `CorrBankPlanner`, `_amortized_corr_rollout_score`, and `simulate_corr_episodes`.
- Stage 2 oracle-target diagnostic controls (`S2_2`, `S2_4` Arm A, `S2_5` Arm B) live in separate functions
  clearly tagged as *diagnostics only* and are NEVER used to train Stage-3 DP-free checkpoints.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
import torch.nn.functional as F

from src.corr_diagnostics import (
    evaluate_corr_learned_belief_lookahead,
    evaluate_fitted_two_bank_on_corr,
    fit_corr_two_bank_moments,
)
from src.corr_unknown import (
    CorrBankBeliefNet,
    CorrBankPlanner,
    _amortized_corr_rollout_score,
    _col_marg_from_joint,
    _corr_boards_digest,
    _fmt_ci,
    evaluate_bankgrid_on_corr,
    evaluate_classical_on_corr,
    evaluate_corr_learned_belief_1step,
    evaluate_corr_neural_exact_tree,
    exact_corr_posterior_batch,
    exact_corr_step_posterior,
    init_corr_joint_p,
    sample_corr_bank_boards,
    seed_level_paired_t_ci,
    simulate_corr_episodes,
    solve_exact_corr_dp,
)
from src.unknown_noise import paired_bootstrap_ci, rloo_advantages
from src.verify_paired_results import crossed_seed_board_bootstrap_ci

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "phase_b5_4_correlated"
SEEDS = [11, 22, 33, 44, 55]

PLANNER_SPECS = [
    (8, 5, "uniform", 0, False),
    (8, 5, "uniform", 0, False),
    (8, 4, "mixed", 2, False),
    (8, 4, "mixed", 2, True),
    (10, 4, "mixed", 2, False),
]

CONFIRM_V2_SUITES = {
    "8x8_bank2_cold_b5": {"size": 8, "n_banks": 2, "budget": 5, "cost_regime": "uniform", "k_cal_single": 0, "cost_coupled": False, "n_boards": 128, "seed": 8200001},
    "8x8_bank2_cal1_b4": {"size": 8, "n_banks": 2, "budget": 4, "cost_regime": "mixed", "k_cal_single": 2, "cost_coupled": False, "n_boards": 128, "seed": 8200002},
    "8x8_cost_coupled_cal1_b4": {"size": 8, "n_banks": 2, "budget": 4, "cost_regime": "mixed", "k_cal_single": 2, "cost_coupled": True, "n_boards": 128, "seed": 8200003},
    "12x12_zs_bank2_cal1_b4": {"size": 12, "n_banks": 2, "budget": 4, "cost_regime": "mixed", "k_cal_single": 2, "cost_coupled": False, "n_boards": 128, "seed": 8200004},
    "9x9_zs_bank3_cal1_b4": {"size": 9, "n_banks": 3, "budget": 4, "cost_regime": "uniform", "k_cal_single": 2, "cost_coupled": False, "n_boards": 128, "seed": 8200005},
}


def _load_frozen_belief(seed: int, device: torch.device = torch.device("cpu")) -> CorrBankBeliefNet:
    bnet = CorrBankBeliefNet(d=64, ff=160, depth=3).to(device).eval()
    ck = torch.load(OUT_DIR / "checkpoints" / f"corr_belief-seed{seed}.pt", map_location=device, weights_only=True)
    bnet.load_state_dict(ck["model"])
    bnet.requires_grad_(False)
    return bnet


@torch.no_grad()
def eval_planner_on_split(
    bnet: CorrBankBeliefNet,
    planner: CorrBankPlanner,
    suites: dict[str, dict],
    device: torch.device = torch.device("cpu"),
) -> dict[str, dict[str, list[float] | float]]:
    """Evaluate a `(bnet, planner)` pair across all suites with exact probability-tree scoring + Step-2 repeat rate."""
    planner.eval()
    out: dict[str, dict[str, list[float] | float]] = {}
    for sname, cfg in suites.items():
        nb = int(cfg["n_boards"])
        nr = int(cfg["size"])
        bud = int(cfg["budget"])
        nbk = int(cfg["n_banks"])
        rng = torch.Generator().manual_seed(int(cfg["seed"]))
        m, cost, bank, _, _, ce, cn = sample_corr_bank_boards(
            nb, nr, nr, rng,
            cost_regime=cfg["cost_regime"], n_banks=nbk,
            k_cal_single=int(cfg["k_cal_single"]), cost_coupled=bool(cfg["cost_coupled"]),
        )
        rets: list[float] = []
        ms_list: list[float] = []
        s2_reps: list[float] = []
        for i in range(nb):
            ev = evaluate_corr_neural_exact_tree(bnet, planner, m[i], cost[i], bank[i], ce[i], cn[i], bud, nbk, device)
            rets.append(float(ev["expected_return"]))
            ms_list.append(float(ev["expected_latency_ms"]))
            # Compute Step-2 repeat prob on cold start
            if sname == "8x8_bank2_cold_b5":
                m_d = m[i:i+1].to(device); bk_d = bank[i:i+1].to(device)
                ce_d = ce[i:i+1].to(device); cn_d = cn[i:i+1].to(device); co_d = cost[i:i+1].to(device)
                z0 = torch.zeros((1, nr), dtype=torch.long, device=device)
                rl0, cl0, c0, _ = bnet.forward_with_cells(m_d, bk_d, z0, z0, ce_d, cn_d, co_d)
                b0 = torch.tensor([bud], dtype=torch.long, device=device)
                l0 = co_d <= b0[:, None]
                a0 = int(planner(m_d, bk_d, z0, z0, ce_d, cn_d, c0, rl0.sigmoid(), cl0.softmax(-1), co_d, b0, l0)[0].masked_fill(~l0, -torch.inf).argmax(-1).item())
                jp0 = init_corr_joint_p(nr, bank[i].tolist(), ce[i].tolist(), cn[i].tolist(), nbk)
                q1, _, _ = exact_corr_step_posterior(jp0, m[i, a0].tolist(), int(bank[i, a0].item()), nbk)
                rep_p = 0.0
                for ob_val, prob_ob in ((1, q1), (0, 1.0 - q1)):
                    n0_1 = z0.clone(); n1_1 = z0.clone()
                    if ob_val == 1: n1_1[0, a0] = 1
                    else: n0_1[0, a0] = 1
                    rl1, cl1, c1, _ = bnet.forward_with_cells(m_d, bk_d, n0_1, n1_1, ce_d, cn_d, co_d)
                    b1 = torch.tensor([bud - int(cost[i, a0].item())], dtype=torch.long, device=device)
                    l1 = co_d <= b1[:, None]
                    a1 = int(planner(m_d, bk_d, n0_1, n1_1, ce_d, cn_d, c1, rl1.sigmoid(), cl1.softmax(-1), co_d, b1, l1)[0].masked_fill(~l1, -torch.inf).argmax(-1).item())
                    if a1 == a0:
                        rep_p += prob_ob
                s2_reps.append(rep_p)
        out[sname] = {
            "scores": rets,
            "mean": statistics.mean(rets),
            "med_ms": statistics.median(ms_list),
            "step2_repeat": statistics.mean(s2_reps) if s2_reps else 0.0,
        }
    return out


# ---------------------------------------------------------------------------
# Stage 2 Diagnostic Helpers (Exact Heur Labels, Arm A 1-Step VOI+EIG, Arm B DP)
# ---------------------------------------------------------------------------
@torch.no_grad()
def _exact_expected_heur_shaped_reward(
    bnet: CorrBankBeliefNet,
    m: torch.Tensor,
    cost: torch.Tensor,
    bank: torch.Tensor,
    ce: torch.Tensor,
    cn: torch.Tensor,
    n0: torch.Tensor,
    n1: torch.Tensor,
    bud: torch.Tensor,
    actions: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Exact posterior-expected shaped reward under `_amortized_corr_rollout_score` continuation (DIAGNOSTIC ONLY).
    Eliminates single-world `(z, h)` and `k_mc=4` Monte Carlo noise while keeping the exact same continuation heuristic.
    """
    nb, nr, nc = int(m.shape[0]), int(m.shape[1]), int(m.shape[2])
    out = torch.zeros(nb, dtype=torch.float32, device=device)
    # Build exact initial joint posterior per board from observable counts `(n0, n1, ce, cn)`
    for i in range(nb):
        m_rows = [[int(m[i, r, h].item()) for h in range(nc)] for r in range(nr)]
        costs_i = [int(cost[i, r].item()) for r in range(nr)]
        banks_i = [int(bank[i, r].item()) for r in range(nr)]
        jp = init_corr_joint_p(nc, banks_i, ce[i].tolist(), cn[i].tolist(), 2)
        for r in range(nr):
            for _ in range(int(n1[i, r].item())):
                _, jp, _ = exact_corr_step_posterior(jp, m_rows[r], banks_i[r], 2)
            for _ in range(int(n0[i, r].item())):
                _, _, jp = exact_corr_step_posterior(jp, m_rows[r], banks_i[r], 2)

        a0 = int(actions[i].item())
        rem0 = int(bud[i].item()) - costs_i[a0]
        n0_base = n0[i].tolist()
        n1_base = n1[i].tolist()
        q1, jp1, jp0 = exact_corr_step_posterior(jp, m_rows[a0], banks_i[a0], 2)
        frontier: list[tuple[list[int], list[int], int, list[float], float]] = []
        if q1 > 1e-12:
            n1_c = list(n1_base); n1_c[a0] += 1
            frontier.append((list(n0_base), n1_c, rem0, jp1, q1))
        if 1.0 - q1 > 1e-12:
            n0_c = list(n0_base); n0_c[a0] += 1
            frontier.append((n0_c, list(n1_base), rem0, jp0, 1.0 - q1))

        ev_total = 0.0
        m_1 = m[i:i+1]; bk_1 = bank[i:i+1]; ce_1 = ce[i:i+1]; cn_1 = cn[i:i+1]; co_1 = cost[i:i+1]
        while frontier:
            bs = len(frontier)
            n0_t = torch.tensor([f[0] for f in frontier], dtype=torch.long, device=device)
            n1_t = torch.tensor([f[1] for f in frontier], dtype=torch.long, device=device)
            rem_t = torch.tensor([f[2] for f in frontier], dtype=torch.long, device=device)
            rl, cl, _, _ = bnet.forward_with_cells(
                m_1.expand(bs, -1, -1), bk_1.expand(bs, -1), n0_t, n1_t,
                ce_1.expand(bs, -1), cn_1.expand(bs, -1), co_1.expand(bs, -1),
            )
            rp = rl.sigmoid()
            cp = cl.softmax(dim=-1)
            leg = co_1.expand(bs, -1) <= rem_t[:, None]
            has_leg = leg.any(dim=1)
            acts = _amortized_corr_rollout_score(m_1.expand(bs, -1, -1), rp, cp, co_1.expand(bs, -1), leg).argmax(dim=1).tolist()
            cp_cpu = cp.cpu().tolist()
            nxt: list[tuple[list[int], list[int], int, list[float], float]] = []
            for j, (fn0, fn1, frem, fjp, fw) in enumerate(frontier):
                if not bool(has_leg[j].item()):
                    true_cm = _col_marg_from_joint(fjp, nc, 2)
                    cp_j = cp_cpu[j]
                    guess = max(range(nc), key=lambda h: cp_j[h])
                    sh_exp = 0.5 * true_cm[guess] + 0.5 * sum(tc * pc for tc, pc in zip(true_cm, cp_j))
                    ev_total += fw * sh_exp
                else:
                    act_j = acts[j]
                    fq1, fjp1, fjp0 = exact_corr_step_posterior(fjp, m_rows[act_j], banks_i[act_j], 2)
                    if fq1 > 1e-12:
                        nn1 = list(fn1); nn1[act_j] += 1
                        nxt.append((list(fn0), nn1, frem - costs_i[act_j], fjp1, fw * fq1))
                    if 1.0 - fq1 > 1e-12:
                        nn0 = list(fn0); nn0[act_j] += 1
                        nxt.append((nn0, list(fn1), frem - costs_i[act_j], fjp0, fw * (1.0 - fq1)))
            frontier = nxt
        out[i] = ev_total
    return out


def _compute_exact_1step_voi_eig_targets(
    m: torch.Tensor,
    cost: torch.Tensor,
    bank: torch.Tensor,
    ce: torch.Tensor,
    cn: torch.Tensor,
    n0: torch.Tensor,
    n1: torch.Tensor,
    bud: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact 1-step `VOI/cost + 0.01*EIG/cost` targets for ALL legal actions (Arm A diagnostic)."""
    nb, nr, nc = int(m.shape[0]), int(m.shape[1]), int(m.shape[2])
    q_targ = torch.full((nb, nr), -1.0, dtype=torch.float32)
    v_targ = torch.zeros(nb, dtype=torch.float32)
    for i in range(nb):
        m_rows = [[int(m[i, r, h].item()) for h in range(nc)] for r in range(nr)]
        costs_i = [int(cost[i, r].item()) for r in range(nr)]
        banks_i = [int(bank[i, r].item()) for r in range(nr)]
        rem = int(bud[i].item())
        jp = init_corr_joint_p(nc, banks_i, ce[i].tolist(), cn[i].tolist(), 2)
        for r in range(nr):
            for _ in range(int(n1[i, r].item())):
                _, jp, _ = exact_corr_step_posterior(jp, m_rows[r], banks_i[r], 2)
            for _ in range(int(n0[i, r].item())):
                _, _, jp = exact_corr_step_posterior(jp, m_rows[r], banks_i[r], 2)
        cm = _col_marg_from_joint(jp, nc, 2)
        cur_max = max(cm)
        h_cur = -sum(x * math.log2(x) for x in cm if x > 1e-12)
        best_v = cur_max
        for r in range(nr):
            if costs_i[r] > rem:
                continue
            q1, jp1, jp0 = exact_corr_step_posterior(jp, m_rows[r], banks_i[r], 2)
            q0 = 1.0 - q1
            cm1 = _col_marg_from_joint(jp1, nc, 2)
            cm0 = _col_marg_from_joint(jp0, nc, 2)
            ev1 = q1 * max(cm1) + q0 * max(cm0)
            voi = (ev1 - cur_max) / float(costs_i[r])
            h1 = -sum(x * math.log2(x) for x in cm1 if x > 1e-12)
            h0 = -sum(x * math.log2(x) for x in cm0 if x > 1e-12)
            eig = (h_cur - (q1 * h1 + q0 * h0)) / float(costs_i[r])
            # Composite exact target: VOI/cost primary, 0.005 * EIG/cost breaks all ties cleanly without overriding VOI!
            q_targ[i, r] = voi + 0.005 * eig
            if ev1 > best_v:
                best_v = ev1
        v_targ[i] = best_v
    return q_targ, v_targ


def _worker_dp_chunk(args: tuple) -> list[dict]:
    nr, b_init, creg, kc, cc, nb, seed = args
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(seed)
    m, cost, bank, _, _, ce, cn = sample_corr_bank_boards(nb, nr, nr, rng, creg, 2, kc, cc)
    examples: list[dict] = []
    for i in range(nb):
        m_rows = [[int(m[i, r, h].item()) for h in range(nr)] for r in range(nr)]
        costs_i = [int(cost[i, r].item()) for r in range(nr)]
        banks_i = [int(bank[i, r].item()) for r in range(nr)]
        p0 = init_corr_joint_p(nr, banks_i, ce[i].tolist(), cn[i].tolist(), 2)
        dp_v: dict[tuple, float] = {}
        dp_q: dict[tuple, list[float]] = {}

        def solve(n0_t: tuple[int, ...], n1_t: tuple[int, ...], rem: int, jp: list[float]) -> float:
            k = (n0_t, n1_t, rem)
            if k in dp_v:
                return dp_v[k]
            best = max(_col_marg_from_joint(jp, nr, 2))
            qs = [-1.0] * nr
            for r in range(nr):
                cr = costs_i[r]
                if cr > rem:
                    continue
                q1, jp1, jp0 = exact_corr_step_posterior(jp, m_rows[r], banks_i[r], 2)
                q0 = 1.0 - q1
                ev = (q1 * solve(n0_t, n1_t[:r] + (n1_t[r] + 1,) + n1_t[r + 1:], rem - cr, jp1) if q1 > 1e-12 else 0.0) + (
                    q0 * solve(n0_t[:r] + (n0_t[r] + 1,) + n0_t[r + 1:], n1_t, rem - cr, jp0) if q0 > 1e-12 else 0.0
                )
                qs[r] = ev
                if ev > best:
                    best = ev
            dp_v[k] = best
            dp_q[k] = qs
            return best

        zero_t = (0,) * nr
        solve(zero_t, zero_t, b_init, p0)

        for traj_idx in range(2):
            n0_t, n1_t, rem, jp = zero_t, zero_t, b_init, p0
            while rem > 0 and any(costs_i[r] <= rem for r in range(nr)):
                qs = dp_q[(n0_t, n1_t, rem)]
                leg_r = [r for r in range(nr) if costs_i[r] <= rem]
                cm = _col_marg_from_joint(jp, nr, 2)
                h_cur = -sum(x * math.log2(x) for x in cm if x > 1e-12)
                q_tie = list(qs)
                for r in leg_r:
                    q1, jp1, jp0 = exact_corr_step_posterior(jp, m_rows[r], banks_i[r], 2)
                    cm1 = _col_marg_from_joint(jp1, nr, 2)
                    cm0 = _col_marg_from_joint(jp0, nr, 2)
                    h1 = -sum(x * math.log2(x) for x in cm1 if x > 1e-12)
                    h0 = -sum(x * math.log2(x) for x in cm0 if x > 1e-12)
                    eig = (h_cur - (q1 * h1 + (1.0 - q1) * h0)) / float(costs_i[r])
                    q_tie[r] = qs[r] + 1e-4 * eig
                examples.append({
                    "nr": nr,
                    "m": m[i].clone(),
                    "cost": cost[i].clone(),
                    "bank": bank[i].clone(),
                    "ce": ce[i].clone(),
                    "cn": cn[i].clone(),
                    "n0": torch.tensor(n0_t, dtype=torch.long),
                    "n1": torch.tensor(n1_t, dtype=torch.long),
                    "bud": rem,
                    "q_star": torch.tensor(q_tie, dtype=torch.float32),
                    "v_star": float(dp_v[(n0_t, n1_t, rem)]),
                })
                if traj_idx == 1 and float(torch.rand(1, generator=rng).item()) < 0.35:
                    act = leg_r[int(torch.randint(len(leg_r), (1,), generator=rng).item())]
                else:
                    act = max(leg_r, key=lambda r: q_tie[r])
                q1, jp1, jp0 = exact_corr_step_posterior(jp, m_rows[act], banks_i[act], 2)
                ob = 1 if float(torch.rand(1, generator=rng).item()) < q1 else 0
                if ob == 1:
                    n1_t = n1_t[:act] + (n1_t[act] + 1,) + n1_t[act + 1:]
                    jp = jp1
                else:
                    n0_t = n0_t[:act] + (n0_t[act] + 1,) + n0_t[act + 1:]
                    jp = jp0
                rem -= costs_i[act]
    return examples


def _build_exact_dp_teacher_dataset(n_boards_per_spec: int = 400, seed: int = 860000) -> list[dict]:
    """Generate offline Exact DP `(state -> Q*(s, all legal a))` training examples across 8 CPU workers."""
    chunks = []
    specs = [
        (8, 5, "uniform", 0, False, n_boards_per_spec),
        (8, 4, "mixed", 2, False, n_boards_per_spec),
        (8, 4, "mixed", 2, True, n_boards_per_spec),
        (10, 4, "mixed", 2, False, n_boards_per_spec // 2),
    ]
    c_id = 0
    for nr, b_init, creg, kc, cc, nb in specs:
        n_parts = 4
        per = nb // n_parts
        for p in range(n_parts):
            chunks.append((nr, b_init, creg, kc, cc, per, seed + c_id * 101))
            c_id += 1
    examples: list[dict] = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for part in ex.map(_worker_dp_chunk, chunks):
            examples.extend(part)
    return examples


def _worker_stage2_arm(args: tuple) -> tuple[str, int, dict]:
    arm_name, seed, suites_dev, dp_examples = args
    torch.set_num_threads(1)
    device = torch.device("cpu")
    bnet = _load_frozen_belief(seed, device)
    t0 = time.perf_counter()

    if arm_name in ("S2_1_no_rloo", "S2_2_exact_heur_labels", "S2_3_scale_4x", "S2_3_scale_16x"):
        pi_steps = {"S2_1_no_rloo": 320, "S2_2_exact_heur_labels": 320, "S2_3_scale_4x": 1280, "S2_3_scale_16x": 5120}[arm_name]
        # Note: k_mc=1 for 4x/16x state scaling keeps wall-clock feasible (~2.5m / ~9.5m) while drawing 4x/16x independent (board, z, h) states!
        k_mc = 4 if arm_name == "S2_1_no_rloo" else 1
        exact_lbl = (arm_name == "S2_2_exact_heur_labels")
        torch.manual_seed(seed + 900)
        rng = torch.Generator().manual_seed(840000 + seed)
        planner = CorrBankPlanner(d_cell=bnet.d, d_plan=64, ff=128, n_blocks=2).to(device)
        opt = torch.optim.AdamW(planner.parameters(), lr=0.0012, weight_decay=0.01)
        warm = max(1, round(pi_steps * 0.08))
        for step in range(1, pi_steps + 1):
            u = max(0.0, (step - warm) / max(pi_steps - warm, 1))
            opt.param_groups[0]["lr"] = 0.0012 * min(step / warm, 1.0) * (0.55 + 0.45 * math.cos(math.pi * u))
            nr, b_init, creg, kc, cc = PLANNER_SPECS[step % len(PLANNER_SPECS)]
            nb = 16 if nr <= 8 else 10
            m, cost, bank, _, teps, ce, cn = sample_corr_bank_boards(nb, nr, nr, rng, creg, 2, kc, cc)
            h = torch.randint(nr, (nb,), generator=rng)
            n0 = torch.zeros((nb, nr), dtype=torch.long)
            n1 = torch.zeros((nb, nr), dtype=torch.long)
            bud = m.new_full((nb,), b_init)
            idx = torch.arange(nb)
            td = torch.randint(0, max(1, b_init - 1), (nb,), generator=rng)
            with torch.no_grad():
                for ps in range(max(0, b_init - 2)):
                    leg = cost <= bud[:, None]
                    live = (td > ps) & (leg.sum(dim=1) >= 2)
                    if not live.any():
                        break
                    rl, cl, _, _ = bnet.forward_with_cells(m, bank, n0, n1, ce, cn, cost)
                    pk = _amortized_corr_rollout_score(m, rl.sigmoid(), cl.softmax(-1), cost, leg).argmax(dim=1)
                    nb_new = bud - cost[idx, pk] * live.long()
                    com = live & ((cost <= nb_new[:, None]).sum(dim=1) >= 2)
                    fl = (torch.rand(nb, generator=rng) < teps[idx, pk]).float()
                    ob = (m[idx, pk, h].float() + fl) % 2.0
                    n1[idx, pk] += (com & (ob > 0.5)).long()
                    n0[idx, pk] += (com & (ob <= 0.5)).long()
                    bud = torch.where(com, nb_new, bud)

                legal = cost <= bud[:, None]
                rl_now, cl_now, cells_now, _ = bnet.forward_with_cells(m, bank, n0, n1, ce, cn, cost)
                rp_now, cp_now = rl_now.sigmoid(), cl_now.softmax(dim=-1)
                heur_sc = _amortized_corr_rollout_score(m, rp_now, cp_now, cost, legal)
                top1 = heur_sc.argmax(dim=1)
                u_r = torch.rand(nb, nr, generator=rng).masked_fill(~legal, -1.0)
                rpair = u_r.topk(2, dim=1).indices
                alt = torch.where(rpair[:, 0] != top1, rpair[:, 0], rpair[:, 1])
                pair_h = torch.stack((top1, alt), dim=1)
                top2 = torch.where((torch.arange(nb) % 2 == 0)[:, None], pair_h, rpair)

                r_est = torch.zeros((nb, 2), dtype=torch.float32)
                if exact_lbl:
                    for aj in range(2):
                        r_est[:, aj] = _exact_expected_heur_shaped_reward(bnet, m, cost, bank, ce, cn, n0, n1, bud, top2[:, aj], device)
                else:
                    for aj in range(2):
                        mk = m.repeat_interleave(k_mc, 0); ck = cost.repeat_interleave(k_mc, 0); bkk = bank.repeat_interleave(k_mc, 0)
                        ek = teps.repeat_interleave(k_mc, 0); cek = ce.repeat_interleave(k_mc, 0); cnk = cn.repeat_interleave(k_mc, 0)
                        hk = h.repeat_interleave(k_mc, 0); n0k = n0.repeat_interleave(k_mc, 0).clone(); n1k = n1.repeat_interleave(k_mc, 0).clone()
                        bk = bud.repeat_interleave(k_mc, 0).clone(); ak = top2[:, aj].repeat_interleave(k_mc, 0); ik = torch.arange(nb * k_mc)
                        fl = (torch.rand(nb * k_mc, generator=rng) < ek[ik, ak]).float()
                        ob = (mk[ik, ak, hk].float() + fl) % 2.0
                        n1k[ik, ak] += (ob > 0.5).long(); n0k[ik, ak] += (ob <= 0.5).long(); bk = bk - ck[ik, ak]
                        for _ in range(b_init - 1):
                            lg = ck <= bk[:, None]; lv = lg.any(dim=1)
                            if not lv.any(): break
                            rlk, clk, _, _ = bnet.forward_with_cells(mk, bkk, n0k, n1k, cek, cnk, ck)
                            pk = _amortized_corr_rollout_score(mk, rlk.sigmoid(), clk.softmax(-1), ck, lg).argmax(dim=1)
                            fl = (torch.rand(nb * k_mc, generator=rng) < ek[ik, pk]).float()
                            ob = (mk[ik, pk, hk].float() + fl) % 2.0
                            n1k[ik, pk] += (lv & (ob > 0.5)).long(); n0k[ik, pk] += (lv & (ob <= 0.5)).long(); bk = bk - ck[ik, pk] * lv.long()
                        _, cl_end = bnet(mk, bkk, n0k, n1k, cek, cnk, ck)
                        cp_end = cl_end.softmax(dim=-1)
                        rb = 0.5 * (cp_end.argmax(dim=-1) == hk).float() + 0.5 * cp_end[ik, hk]
                        r_est[:, aj] = rb.view(nb, k_mc).mean(dim=1)

            logits, v_pred = planner(m, bank, n0, n1, ce, cn, cells_now, rp_now, cp_now, cost, bud, legal)
            qp = logits.gather(1, top2)
            diff = r_est[:, 0] - r_est[:, 1]
            loss_bce = F.binary_cross_entropy_with_logits(qp, r_est.clamp(0.0, 1.0))
            hd = diff.abs() > 0.005
            if hd.any():
                wd = (diff[hd].abs() * float(nr)).clamp(0.25, 4.0)
                loss_rk = (wd * F.softplus(-diff[hd].sign() * (qp[hd, 0] - qp[hd, 1]))).mean()
            else:
                loss_rk = logits.new_tensor(0.0)
            loss = loss_bce + 0.75 * loss_rk + 0.50 * F.smooth_l1_loss(v_pred, r_est.max(dim=1).values)
            opt.zero_grad(set_to_none=True); loss.backward()
            nn_clip = torch.nn.utils.clip_grad_norm_(planner.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()

    elif arm_name == "S2_4_arm_a_1step_voi_eig":
        # Claude Arm A: Exact 1-step VOI + EIG tie-break across ALL legal actions!
        steps = 1200
        torch.manual_seed(seed + 900)
        rng = torch.Generator().manual_seed(850000 + seed)
        planner = CorrBankPlanner(d_cell=bnet.d, d_plan=64, ff=128, n_blocks=2).to(device)
        opt = torch.optim.AdamW(planner.parameters(), lr=0.0015, weight_decay=0.01)
        warm = 80
        for step in range(1, steps + 1):
            u = max(0.0, (step - warm) / max(steps - warm, 1))
            opt.param_groups[0]["lr"] = 0.0015 * min(step / warm, 1.0) * (0.55 + 0.45 * math.cos(math.pi * u))
            nr, b_init, creg, kc, cc = PLANNER_SPECS[step % len(PLANNER_SPECS)]
            nb = 16 if nr <= 8 else 10
            m, cost, bank, _, teps, ce, cn = sample_corr_bank_boards(nb, nr, nr, rng, creg, 2, kc, cc)
            h = torch.randint(nr, (nb,), generator=rng)
            n0 = torch.zeros((nb, nr), dtype=torch.long); n1 = torch.zeros((nb, nr), dtype=torch.long)
            bud = m.new_full((nb,), b_init); idx = torch.arange(nb)
            td = torch.randint(0, b_init, (nb,), generator=rng)
            with torch.no_grad():
                for ps in range(b_init - 1):
                    leg = cost <= bud[:, None]
                    live = (td > ps) & (leg.sum(dim=1) >= 1)
                    if not live.any(): break
                    # Mix random legal actions so all states (including post-repeat states) are covered
                    u_r = torch.rand(nb, nr, generator=rng).masked_fill(~leg, -1.0)
                    pk = u_r.argmax(dim=1)
                    nb_new = bud - cost[idx, pk] * live.long()
                    com = live & ((cost <= nb_new[:, None]).sum(dim=1) >= 1)
                    fl = (torch.rand(nb, generator=rng) < teps[idx, pk]).float()
                    ob = (m[idx, pk, h].float() + fl) % 2.0
                    n1[idx, pk] += (com & (ob > 0.5)).long(); n0[idx, pk] += (com & (ob <= 0.5)).long()
                    bud = torch.where(com, nb_new, bud)
                legal = cost <= bud[:, None]
                rl_now, cl_now, cells_now, _ = bnet.forward_with_cells(m, bank, n0, n1, ce, cn, cost)
                rp_now, cp_now = rl_now.sigmoid(), cl_now.softmax(dim=-1)
                q_targ, v_targ = _compute_exact_1step_voi_eig_targets(m, cost, bank, ce, cn, n0, n1, bud)

            logits, v_pred = planner(m, bank, n0, n1, ce, cn, cells_now, rp_now, cp_now, cost, bud, legal)
            masked_q = q_targ.masked_fill(~legal, -1e9)
            q_max = masked_q.max(dim=1, keepdim=True).values
            # Sharp listwise KL on ALL legal actions + pairwise rank loss on all legal pairs
            t_prob = F.softmax((masked_q - q_max) / 0.002, dim=-1)
            log_p = F.log_softmax(logits.masked_fill(~legal, -1e9), dim=-1)
            loss_kl = -(t_prob * log_p.masked_fill(~legal, 0.0)).sum(dim=-1).mean()
            loss = loss_kl + 0.50 * F.smooth_l1_loss(v_pred, v_targ)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(planner.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()

    elif arm_name == "S2_5_arm_b_exact_dp":
        # Claude Arm B: Exact DP Q*(s, a) over ALL legal actions, trained until curve flattens!
        torch.manual_seed(seed + 900)
        rng = torch.Generator().manual_seed(870000 + seed)
        planner = CorrBankPlanner(d_cell=bnet.d, d_plan=64, ff=128, n_blocks=2).to(device)
        opt = torch.optim.AdamW(planner.parameters(), lr=0.0015, weight_decay=0.01)
        by_nr: dict[int, list[dict]] = {}
        for ex in dp_examples:
            by_nr.setdefault(ex["nr"], []).append(ex)

        # Precompute frozen belief features once per seed so training 24 epochs takes ~25s!
        cached_batches: list[tuple] = []
        with torch.no_grad():
            for nr, exs in sorted(by_nr.items()):
                bs = 32 if nr <= 8 else 16
                for start in range(0, len(exs), bs):
                    chunk = exs[start: start + bs]
                    if len(chunk) < 4:
                        continue
                    m = torch.stack([e["m"] for e in chunk])
                    cost = torch.stack([e["cost"] for e in chunk])
                    bank = torch.stack([e["bank"] for e in chunk])
                    ce = torch.stack([e["ce"] for e in chunk])
                    cn = torch.stack([e["cn"] for e in chunk])
                    n0 = torch.stack([e["n0"] for e in chunk])
                    n1 = torch.stack([e["n1"] for e in chunk])
                    bud = torch.tensor([e["bud"] for e in chunk], dtype=torch.long)
                    leg = cost <= bud[:, None]
                    q_st = torch.stack([e["q_star"] for e in chunk])
                    v_st = torch.tensor([e["v_star"] for e in chunk], dtype=torch.float32)
                    rl, cl, cells, _ = bnet.forward_with_cells(m, bank, n0, n1, ce, cn, cost)
                    cached_batches.append((m, cost, bank, ce, cn, n0, n1, bud, leg, cells, rl.sigmoid(), cl.softmax(-1), q_st, v_st))

        epochs = 24
        total_steps = epochs * len(cached_batches)
        step_i = 0
        curve: dict[str, float] = {}
        for ep in range(1, epochs + 1):
            perm = torch.randperm(len(cached_batches), generator=rng).tolist()
            for bi in perm:
                step_i += 1
                u = step_i / max(total_steps, 1)
                opt.param_groups[0]["lr"] = 0.0015 * min(step_i / 40.0, 1.0) * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * u)))
                m, cost, bank, ce, cn, n0, n1, bud, leg, cells, rp, cp, q_st, v_st = cached_batches[bi]
                logits, v_pred = planner(m, bank, n0, n1, ce, cn, cells, rp, cp, cost, bud, leg)
                mq = q_st.masked_fill(~leg, -1e9)
                q_max = mq.max(dim=1, keepdim=True).values
                # Sharp listwise softmax KL + direct Q-value BCE on all legal actions
                t_prob = F.softmax((mq - q_max) / 0.005, dim=-1)
                log_p = F.log_softmax(logits.masked_fill(~leg, -1e9), dim=-1)
                loss_kl = -(t_prob * log_p.masked_fill(~leg, 0.0)).sum(dim=-1).mean()
                loss_bce = F.binary_cross_entropy_with_logits(logits[leg], q_st[leg].clamp(0.0, 1.0))
                loss = loss_kl + 0.50 * loss_bce + 0.50 * F.smooth_l1_loss(v_pred, v_st)
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(planner.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
            if ep in (4, 8, 16, 24):
                c_ev = eval_planner_on_split(bnet, planner, {"8x8_bank2_cold_b5": suites_dev["8x8_bank2_cold_b5"]}, device)
                curve[f"ep{ep}_cold"] = round(float(c_ev["8x8_bank2_cold_b5"]["mean"]), 5)
        ev_all = eval_planner_on_split(bnet, planner, suites_dev, device)
        ev_all["_curve"] = curve
        ev_all["_train_sec"] = round(time.perf_counter() - t0, 2)
        return arm_name, seed, ev_all

    ev_all = eval_planner_on_split(bnet, planner, suites_dev, device)
    ev_all["_train_sec"] = round(time.perf_counter() - t0, 2)
    return arm_name, seed, ev_all


def run_stage2() -> None:
    t0 = time.perf_counter()
    manifest = json.loads((ROOT / "results" / "split_manifest.json").read_text(encoding="utf-8"))
    suites_dev = manifest["splits"]["phase_b5_4_corr_dev64"]["suites"]
    orig_dev = json.loads((ROOT / manifest["splits"]["phase_b5_4_corr_dev64"]["raw_json"]).read_text(encoding="utf-8"))

    print("Building Exact DP teacher dataset for Stage 2 Arm B (diagnostic only)...", flush=True)
    dp_examples = _build_exact_dp_teacher_dataset(n_boards_per_spec=400, seed=860000)
    print(f"  Built {len(dp_examples)} exact (state, Q*_all_legal) teacher states.", flush=True)

    arms = [
        "S2_5_arm_b_exact_dp",
        "S2_4_arm_a_1step_voi_eig",
        "S2_1_no_rloo",
        "S2_2_exact_heur_labels",
        "S2_3_scale_4x",
        "S2_3_scale_16x",
    ]
    cache_p = OUT_DIR / "corr_stage2_dev64_cache.json"
    results: dict[str, dict[str, dict]] = json.loads(cache_p.read_text(encoding="utf-8")) if cache_p.exists() else {}
    for arm in arms:
        if arm in results and len(results[arm]) == len(SEEDS):
            print(f"[Stage 2] {arm:24s} (cached)", flush=True)
            continue
        t_arm = time.perf_counter()
        tasks = [(arm, s, suites_dev, dp_examples if arm == "S2_5_arm_b_exact_dp" else None) for s in SEEDS]
        with ProcessPoolExecutor(max_workers=5) as ex:
            for a_name, s, ev in ex.map(_worker_stage2_arm, tasks):
                results.setdefault(a_name, {})[str(s)] = ev
        cache_p.write_text(json.dumps(results), encoding="utf-8")
        cold_m = statistics.mean(results[arm][str(s)]["8x8_bank2_cold_b5"]["mean"] for s in SEEDS)
        cal_m = statistics.mean(results[arm][str(s)]["8x8_bank2_cal1_b4"]["mean"] for s in SEEDS)
        cc_m = statistics.mean(results[arm][str(s)]["8x8_cost_coupled_cal1_b4"]["mean"] for s in SEEDS)
        z12_m = statistics.mean(results[arm][str(s)]["12x12_zs_bank2_cal1_b4"]["mean"] for s in SEEDS)
        b3_m = statistics.mean(results[arm][str(s)]["9x9_zs_bank3_cal1_b4"]["mean"] for s in SEEDS)
        rep_m = statistics.mean(results[arm][str(s)]["8x8_bank2_cold_b5"]["step2_repeat"] for s in SEEDS)
        print(
            f"[Stage 2] {arm:24s} ({time.perf_counter()-t_arm:5.1f}s) | cold:{cold_m*100:5.2f}% (s2rep:{rep_m*100:4.1f}%) "
            f"| cal1:{cal_m*100:5.2f}% | cc:{cc_m*100:5.2f}% | 12x12:{z12_m*100:5.2f}% | 3bank:{b3_m*100:5.2f}%",
            flush=True,
        )
        if arm == "S2_5_arm_b_exact_dp":
            print(f"   Arm B curve (seed 11): {results[arm]['11'].get('_curve')}", flush=True)

    # Write Stage 2 summary CSV & raw per-seed JSON
    csv_rows = []
    raw_out: dict[str, dict] = {}
    for arm in arms:
        raw_out[arm] = {}
        for sname in suites_dev:
            ps = [results[arm][str(s)][sname]["scores"] for s in SEEDS]
            base_ps = [orig_dev[sname]["per_seed"]["dp_free_corr_0search"][str(s)] for s in SEEDS]
            nb = len(ps[0])
            mean_v = statistics.mean(statistics.mean(a) for a in ps)
            base_v = statistics.mean(statistics.mean(a) for a in base_ps)
            diff_ps = [[ps[si][i] - base_ps[si][i] for i in range(nb)] for si in range(5)]
            _, clo, chi = crossed_seed_board_bootstrap_ci(diff_ps, [0.0] * nb)
            _, tlo, thi = seed_level_paired_t_ci(diff_ps, [0.0] * nb)
            csv_rows.append({
                "arm": arm,
                "suite": sname,
                "n_boards": nb,
                "ret": round(mean_v, 5),
                "min_seed": round(min(statistics.mean(a) for a in ps), 5),
                "max_seed": round(max(statistics.mean(a) for a in ps), 5),
                "nn0_71b0edc_ret": round(base_v, 5),
                "delta_vs_nn0_pp": round((mean_v - base_v) * 100.0, 3),
                "ci95_crossed_vs_nn0_pp": _fmt_ci(clo, chi),
                "ci95_seed_t_vs_nn0_pp": _fmt_ci(tlo, thi),
                "step2_repeat_rate": round(statistics.mean(results[arm][str(s)][sname]["step2_repeat"] for s in SEEDS), 4),
                "mean_train_sec": round(statistics.mean(results[arm][str(s)]["_train_sec"] for s in SEEDS), 2),
            })
            raw_out[arm][sname] = {
                "per_seed": {str(s): [round(x, 6) for x in results[arm][str(s)][sname]["scores"]] for s in SEEDS},
                "curve_seed11": results[arm]["11"].get("_curve") if sname == "8x8_bank2_cold_b5" else None,
            }

    p_csv = OUT_DIR / "corr_stage2_dev64_ablations.csv"
    with p_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    (OUT_DIR / "corr_stage2_dev64_boards.json").write_text(json.dumps(raw_out), encoding="utf-8")
    if cache_p.exists():
        cache_p.unlink()
    print(f"Saved {p_csv} in {time.perf_counter()-t0:.1f}s.", flush=True)


# ---------------------------------------------------------------------------
# Stage 3: 100% DP-FREE Multi-Round Self-Play PI 2x2 Ablation (Gate-10 Pure!)
# ---------------------------------------------------------------------------
def train_dp_free_corr_planner_v2(
    belief_net: CorrBankBeliefNet,
    seed: int,
    device: torch.device,
    continuation_mode: str = "selfplay3",   # "heur1" or "selfplay3"
    loss_mode: str = "bce_only",            # "bce_only" or "bce_plus_rank"
    total_pi_steps: int = 1800,
    rloo_steps: int = 180,
    n_candidates: int = 4,
    k_mc: int = 1,
    return_optimizers: bool = False,
):
    """100% DP-free, exact-Bayes-free, zero-input-eps planner training for Stage 3 controlled 2x2.

    Returns `(pre_rloo_planner, post_rloo_planner, telemetry)` with identical initialization,
    total gradient steps, batch schedule, and candidate budget across all 4 arms of the 2x2.
    """
    assert continuation_mode in ("heur1", "selfplay3")
    assert loss_mode in ("bce_only", "bce_plus_rank")

    torch.manual_seed(seed + 900)
    rng = torch.Generator().manual_seed(840000 + seed)
    planner = CorrBankPlanner(d_cell=belief_net.d, d_plan=64, ff=128, n_blocks=2).to(device)
    opt = torch.optim.AdamW(planner.parameters(), lr=0.0012, weight_decay=0.01)

    n_rounds = 3 if continuation_mode == "selfplay3" else 1
    round_len = total_pi_steps // 3
    round_lrs = (0.0012, 0.0008, 0.0005)
    ref_pi: CorrBankPlanner | None = None

    t0 = time.perf_counter()
    cold_s2_total = 0
    cold_s2_rep_in_cand = 0

    for step in range(1, total_pi_steps + 1):
        # Identical 3-phase LR schedule across ALL 4 arms so ONLY continuation_mode & loss_mode vary!
        ph = min(2, (step - 1) // max(round_len, 1))
        if continuation_mode == "selfplay3" and ph > 0 and (step - 1) == ph * round_len:
            ref_pi = copy.deepcopy(planner).eval().requires_grad_(False)
        ph_step = (step - 1) - ph * round_len + 1
        ph_warm = max(1, round(round_len * 0.08))
        u = max(0.0, (ph_step - ph_warm) / max(round_len - ph_warm, 1))
        opt.param_groups[0]["lr"] = round_lrs[ph] * min(ph_step / ph_warm, 1.0) * (0.50 + 0.50 * math.cos(math.pi * u))

        nr, b_init, creg, kc, cc = PLANNER_SPECS[step % len(PLANNER_SPECS)]
        nb = 16 if nr <= 8 else 10
        m, cost, bank, _, teps, ce, cn = sample_corr_bank_boards(nb, nr, nr, rng, creg, 2, kc, cc)
        h = torch.randint(nr, (nb,), generator=rng)
        m, cost, bank, teps, ce, cn, h = (
            m.to(device), cost.to(device), bank.to(device), teps.to(device), ce.to(device), cn.to(device), h.to(device)
        )
        n0 = torch.zeros((nb, nr), dtype=torch.long, device=device)
        n1 = torch.zeros((nb, nr), dtype=torch.long, device=device)
        bud = m.new_full((nb,), b_init)
        idx = torch.arange(nb, device=device)
        td = torch.randint(0, max(1, b_init - 1), (nb,), generator=rng).to(device)
        first_pk = torch.full((nb,), -1, dtype=torch.long, device=device)

        with torch.no_grad():
            for ps in range(max(0, b_init - 2)):
                leg = cost <= bud[:, None]
                live = (td > ps) & (leg.sum(dim=1) >= 2)
                if not live.any():
                    break
                rl, cl, c_p, _ = belief_net.forward_with_cells(m, bank, n0, n1, ce, cn, cost)
                rp_p, cp_p = rl.sigmoid(), cl.softmax(-1)
                if ref_pi is None:
                    pk_pi = _amortized_corr_rollout_score(m, rp_p, cp_p, cost, leg).argmax(dim=1)
                else:
                    lg_p, _ = ref_pi(m, bank, n0, n1, ce, cn, c_p, rp_p, cp_p, cost, bud, leg)
                    pk_pi = lg_p.masked_fill(~leg, -torch.inf).argmax(dim=1)
                # Identical 25% random exploration in prefix across ALL 4 arms to preserve off-policy state coverage
                u_ex = torch.rand(nb, nr, generator=rng).to(device).masked_fill(~leg, -1.0)
                pk_rnd = u_ex.argmax(dim=1)
                use_rnd = torch.rand(nb, generator=rng).to(device) < 0.25
                pk = torch.where(use_rnd, pk_rnd, pk_pi)
                if ps == 0:
                    first_pk = pk.clone()
                nb_new = bud - cost[idx, pk] * live.long()
                com = live & ((cost <= nb_new[:, None]).sum(dim=1) >= 2)
                fl = (torch.rand(nb, generator=rng).to(device) < teps[idx, pk]).float()
                ob = (m[idx, pk, h].float() + fl) % 2.0
                n1[idx, pk] += (com & (ob > 0.5)).long()
                n0[idx, pk] += (com & (ob <= 0.5)).long()
                bud = torch.where(com, nb_new, bud)

            legal = cost <= bud[:, None]
            rl_now, cl_now, cells_now, _ = belief_net.forward_with_cells(m, bank, n0, n1, ce, cn, cost)
            rp_now, cp_now = rl_now.sigmoid(), cl_now.softmax(dim=-1)
            if ref_pi is None:
                ref_sc = _amortized_corr_rollout_score(m, rp_now, cp_now, cost, legal)
            else:
                ref_lg, _ = ref_pi(m, bank, n0, n1, ce, cn, cells_now, rp_now, cp_now, cost, bud, legal)
                ref_sc = ref_lg.masked_fill(~legal, -1e9)
            top1 = ref_sc.argmax(dim=1)

            # Candidate set of size `n_candidates` (default 2: matched to 71b0edc; optional 4):
            # Half batch anchors on current ref policy `top1` + random distinct alternatives; half batch draws purely random legal actions.
            u_r = torch.rand(nb, nr, generator=rng).to(device).masked_fill(~legal, -1.0)
            rcand = u_r.topk(n_candidates, dim=1).indices
            if n_candidates == 2:
                alt = torch.where(rcand[:, 0] != top1, rcand[:, 0], rcand[:, 1])
                pair_h = torch.stack((top1, alt), dim=1)
                cands = torch.where((torch.arange(nb, device=device) % 2 == 0)[:, None], pair_h, rcand)
            else:
                # Replace slot 0 with top1 (avoiding duplicates) on even rows
                u_no1 = u_r.clone()
                u_no1.scatter_(1, top1[:, None], -2.0)
                alts = u_no1.topk(n_candidates - 1, dim=1).indices
                cand_h = torch.cat((top1[:, None], alts), dim=1)
                cands = torch.where((torch.arange(nb, device=device) % 2 == 0)[:, None], cand_h, rcand)

            if creg == "uniform" and kc == 0 and nr == 8:
                s2_mask = (td == 1) & (first_pk >= 0)
                cold_s2_total += int(s2_mask.sum().item())
                in_c = (cands == first_pk[:, None]).any(dim=1) & s2_mask
                cold_s2_rep_in_cand += int(in_c.sum().item())

            r_est = torch.zeros((nb, n_candidates), dtype=torch.float32, device=device)
            for aj in range(n_candidates):
                mk = m.repeat_interleave(k_mc, 0)
                ck = cost.repeat_interleave(k_mc, 0)
                bkk = bank.repeat_interleave(k_mc, 0)
                ek = teps.repeat_interleave(k_mc, 0)
                cek = ce.repeat_interleave(k_mc, 0)
                cnk = cn.repeat_interleave(k_mc, 0)
                hk = h.repeat_interleave(k_mc, 0)
                n0k = n0.repeat_interleave(k_mc, 0).clone()
                n1k = n1.repeat_interleave(k_mc, 0).clone()
                bk = bud.repeat_interleave(k_mc, 0).clone()
                ak = cands[:, aj].repeat_interleave(k_mc, 0)
                ik = torch.arange(nb * k_mc, device=device)

                fl = (torch.rand(nb * k_mc, generator=rng).to(device) < ek[ik, ak]).float()
                ob = (mk[ik, ak, hk].float() + fl) % 2.0
                n1k[ik, ak] += (ob > 0.5).long()
                n0k[ik, ak] += (ob <= 0.5).long()
                bk = bk - ck[ik, ak]

                for _ in range(b_init - 1):
                    lg = ck <= bk[:, None]
                    lv = lg.any(dim=1)
                    if not lv.any():
                        break
                    rlk, clk, ck_cells, _ = belief_net.forward_with_cells(mk, bkk, n0k, n1k, cek, cnk, ck)
                    rpk, cpk = rlk.sigmoid(), clk.softmax(-1)
                    if ref_pi is None:
                        pk = _amortized_corr_rollout_score(mk, rpk, cpk, ck, lg).argmax(dim=1)
                    else:
                        plg, _ = ref_pi(mk, bkk, n0k, n1k, cek, cnk, ck_cells, rpk, cpk, ck, bk, lg)
                        pk = plg.masked_fill(~lg, -torch.inf).argmax(dim=1)
                    fl = (torch.rand(nb * k_mc, generator=rng).to(device) < ek[ik, pk]).float()
                    ob = (mk[ik, pk, hk].float() + fl) % 2.0
                    n1k[ik, pk] += (lv & (ob > 0.5)).long()
                    n0k[ik, pk] += (lv & (ob <= 0.5)).long()
                    bk = bk - ck[ik, pk] * lv.long()

                _, cl_end = belief_net(mk, bkk, n0k, n1k, cek, cnk, ck)
                cp_end = cl_end.softmax(dim=-1)
                # Shaped posterior-blended reward (improper probability score; belief net is frozen)
                rb = 0.5 * (cp_end.argmax(dim=-1) == hk).float() + 0.5 * cp_end[ik, hk]
                r_est[:, aj] = rb.view(nb, k_mc).mean(dim=1)

        logits, v_pred = planner(m, bank, n0, n1, ce, cn, cells_now, rp_now, cp_now, cost, bud, legal)
        qp = logits.gather(1, cands)
        loss_bce = F.binary_cross_entropy_with_logits(qp, r_est.clamp(0.0, 1.0))
        if loss_mode == "bce_plus_rank":
            rk_terms = []
            for i_a in range(n_candidates):
                for j_a in range(i_a + 1, n_candidates):
                    diff = r_est[:, i_a] - r_est[:, j_a]
                    hd = diff.abs() > 0.005
                    if hd.any():
                        wd = (diff[hd].abs() * float(nr)).clamp(0.25, 4.0)
                        rk_terms.append((wd * F.softplus(-diff[hd].sign() * (qp[hd, i_a] - qp[hd, j_a]))).mean())
            loss_rk = sum(rk_terms) / len(rk_terms) if rk_terms else logits.new_tensor(0.0)
            loss = loss_bce + 0.75 * loss_rk + 0.50 * F.smooth_l1_loss(v_pred, r_est.max(dim=1).values)
        else:
            loss = loss_bce + 0.50 * F.smooth_l1_loss(v_pred, r_est.max(dim=1).values)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(planner.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()

    pi_sec = time.perf_counter() - t0
    pre_rloo = copy.deepcopy(planner).eval()

    # Optional Stage-2 RLOO (evaluate BOTH pre_rloo and post_rloo!)
    opt_rl = None
    if rloo_steps > 0:
        ref_planner = copy.deepcopy(planner).eval().requires_grad_(False)
        opt_rl = torch.optim.AdamW(planner.parameters(), lr=0.00025, weight_decay=0.01)
        warm_rl = max(1, round(rloo_steps * 0.06))
        for step in range(1, rloo_steps + 1):
            u = max(0.0, (step - warm_rl) / max(rloo_steps - warm_rl, 1))
            opt_rl.param_groups[0]["lr"] = 0.00025 * min(step / warm_rl, 1.0) * (0.55 + 0.45 * math.cos(math.pi * u))
            nr, b_init, creg, kc, cc = PLANNER_SPECS[step % len(PLANNER_SPECS)]
            n_b = 4 if nr <= 8 else 2
            m, cost, bank, _, teps, ce, cn = sample_corr_bank_boards(n_b, nr, nr, rng, creg, 2, kc, cc)
            h = torch.randint(nr, (n_b,), generator=rng)
            rew, logp, ent, kl = simulate_corr_episodes(
                belief_net, planner, ref_planner,
                m.repeat_interleave(8, 0).to(device), cost.repeat_interleave(8, 0).to(device),
                bank.repeat_interleave(8, 0).to(device), teps.repeat_interleave(8, 0).to(device),
                ce.repeat_interleave(8, 0).to(device), cn.repeat_interleave(8, 0).to(device),
                h.repeat_interleave(8, 0).to(device), b_init, rng, temperature=0.60,
            )
            adv = rloo_advantages(rew.view(n_b, 8)).flatten()
            loss = -(adv.detach() * logp).mean() - 0.003 * ent.mean() + 0.03 * kl.mean()
            opt_rl.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(planner.parameters(), 1.0, error_if_nonfinite=True)
            opt_rl.step()

    post_rloo = planner.eval()
    telemetry = {
        "pi_sec": round(pi_sec, 2),
        "total_sec": round(time.perf_counter() - t0, 2),
        "cold_s2_states": float(cold_s2_total),
        "cold_s2_repeat_in_cand_rate": round(cold_s2_rep_in_cand / max(cold_s2_total, 1), 4),
    }
    if return_optimizers:
        return pre_rloo, post_rloo, telemetry, opt.state_dict(), (opt_rl.state_dict() if opt_rl is not None else None)
    return pre_rloo, post_rloo, telemetry


def _worker_stage3_arm(args: tuple) -> tuple[str, int, dict]:
    arm_key, cont_mode, loss_mode, total_pi_steps, rloo_steps, n_cand, seed, suites_dev = args
    torch.set_num_threads(1)
    device = torch.device("cpu")
    bnet = _load_frozen_belief(seed, device)
    pre_p, post_p, tel = train_dp_free_corr_planner_v2(
        bnet, seed, device,
        continuation_mode=cont_mode, loss_mode=loss_mode,
        total_pi_steps=total_pi_steps, rloo_steps=rloo_steps, n_candidates=n_cand,
    )
    ev_pre = eval_planner_on_split(bnet, pre_p, suites_dev, device)
    ev_post = eval_planner_on_split(bnet, post_p, suites_dev, device)
    # Save candidate checkpoints in a staging subdir so winner can be frozen without retraining!
    stage_dir = OUT_DIR / "checkpoints" / "stage3_candidates"
    stage_dir.mkdir(parents=True, exist_ok=True)
    for tag, mod in (("pre_rloo", pre_p), ("post_rloo", post_p)):
        torch.save(
            {
                "seed": seed,
                "arm": f"{arm_key}_{tag}",
                "continuation_mode": cont_mode,
                "loss_mode": loss_mode,
                "total_pi_steps": total_pi_steps,
                "rloo_steps": 0 if tag == "pre_rloo" else rloo_steps,
                "n_candidates": n_cand,
                "params": sum(p.numel() for p in mod.parameters()),
                "model": {k: v.detach().cpu() for k, v in mod.state_dict().items()},
            },
            stage_dir / f"{arm_key}_{tag}-seed{seed}.pt",
        )
    return arm_key, seed, {"pre_rloo": ev_pre, "post_rloo": ev_post, "telemetry": tel}


def run_stage3(total_pi_steps: int = 1500, rloo_steps: int = 180, n_candidates: int = 4) -> str:
    """Run controlled 2x2 DP-free ablation on dev64 across all 5 seeds, select winner strictly on dev64."""
    t0 = time.perf_counter()
    manifest = json.loads((ROOT / "results" / "split_manifest.json").read_text(encoding="utf-8"))
    suites_dev = manifest["splits"]["phase_b5_4_corr_dev64"]["suites"]
    orig_dev = json.loads((ROOT / manifest["splits"]["phase_b5_4_corr_dev64"]["raw_json"]).read_text(encoding="utf-8"))

    arms = [
        ("heur1_bce", "heur1", "bce_only"),
        ("heur1_bce_rank", "heur1", "bce_plus_rank"),
        ("selfplay3_bce", "selfplay3", "bce_only"),
        ("selfplay3_bce_rank", "selfplay3", "bce_plus_rank"),
    ]
    s3_cache_p = OUT_DIR / "corr_stage3_dev64_cache.json"
    all_res: dict[str, dict[str, dict]] = json.loads(s3_cache_p.read_text(encoding="utf-8")) if s3_cache_p.exists() else {}
    for arm_key, cm, lm in arms:
        if arm_key in all_res and len(all_res[arm_key]) == len(SEEDS):
            print(f"[Stage 3] {arm_key:18s} (cached)", flush=True)
            continue
        t_a = time.perf_counter()
        tasks = [(arm_key, cm, lm, total_pi_steps, rloo_steps, n_candidates, s, suites_dev) for s in SEEDS]
        with ProcessPoolExecutor(max_workers=5) as ex:
            for ak, s, r in ex.map(_worker_stage3_arm, tasks):
                all_res.setdefault(ak, {})[str(s)] = r
        s3_cache_p.write_text(json.dumps(all_res), encoding="utf-8")
        for stage_tag in ("pre_rloo", "post_rloo"):
            cold_m = statistics.mean(all_res[arm_key][str(s)][stage_tag]["8x8_bank2_cold_b5"]["mean"] for s in SEEDS)
            cal_m = statistics.mean(all_res[arm_key][str(s)][stage_tag]["8x8_bank2_cal1_b4"]["mean"] for s in SEEDS)
            cc_m = statistics.mean(all_res[arm_key][str(s)][stage_tag]["8x8_cost_coupled_cal1_b4"]["mean"] for s in SEEDS)
            z12_m = statistics.mean(all_res[arm_key][str(s)][stage_tag]["12x12_zs_bank2_cal1_b4"]["mean"] for s in SEEDS)
            b3_m = statistics.mean(all_res[arm_key][str(s)][stage_tag]["9x9_zs_bank3_cal1_b4"]["mean"] for s in SEEDS)
            rep_m = statistics.mean(all_res[arm_key][str(s)][stage_tag]["8x8_bank2_cold_b5"]["step2_repeat"] for s in SEEDS)
            cov_m = statistics.mean(all_res[arm_key][str(s)]["telemetry"]["cold_s2_repeat_in_cand_rate"] for s in SEEDS)
            print(
                f"[Stage 3] {arm_key:18s} ({stage_tag:9s}) | cold:{cold_m*100:5.2f}% (s2rep:{rep_m*100:4.1f}%, candCov:{cov_m*100:4.1f}%) "
                f"| cal1:{cal_m*100:5.2f}% | cc:{cc_m*100:5.2f}% | 12x12:{z12_m*100:5.2f}% | 3bank:{b3_m*100:5.2f}% ({time.perf_counter()-t_a:.0f}s)",
                flush=True,
            )

    csv_rows = []
    raw_out: dict[str, dict] = {}
    cand_scores: list[tuple[bool, float, float, str]] = []
    for arm_key, cm, lm in arms:
        for stage_tag in ("pre_rloo", "post_rloo"):
            full_name = f"{arm_key}_{stage_tag}"
            raw_out[full_name] = {}
            non_cold_min_delta = 1e9
            cold_delta = -1e9
            eq_mean_delta = 0.0
            for sname in suites_dev:
                ps = [all_res[arm_key][str(s)][stage_tag][sname]["scores"] for s in SEEDS]
                base_ps = [orig_dev[sname]["per_seed"]["dp_free_corr_0search"][str(s)] for s in SEEDS]
                nb = len(ps[0])
                mean_v = statistics.mean(statistics.mean(a) for a in ps)
                base_v = statistics.mean(statistics.mean(a) for a in base_ps)
                d_pp = (mean_v - base_v) * 100.0
                eq_mean_delta += d_pp / 5.0
                if sname == "8x8_bank2_cold_b5":
                    cold_delta = d_pp
                else:
                    non_cold_min_delta = min(non_cold_min_delta, d_pp)
                diff_ps = [[ps[si][i] - base_ps[si][i] for i in range(nb)] for si in range(5)]
                _, clo, chi = crossed_seed_board_bootstrap_ci(diff_ps, [0.0] * nb)
                _, tlo, thi = seed_level_paired_t_ci(diff_ps, [0.0] * nb)
                csv_rows.append({
                    "arm": full_name,
                    "continuation_mode": cm,
                    "loss_mode": lm,
                    "rloo_stage": stage_tag,
                    "total_pi_steps": total_pi_steps,
                    "n_candidates": n_candidates,
                    "suite": sname,
                    "n_boards": nb,
                    "ret": round(mean_v, 5),
                    "min_seed": round(min(statistics.mean(a) for a in ps), 5),
                    "max_seed": round(max(statistics.mean(a) for a in ps), 5),
                    "nn0_71b0edc_ret": round(base_v, 5),
                    "delta_vs_nn0_pp": round(d_pp, 3),
                    "ci95_crossed_vs_nn0_pp": _fmt_ci(clo, chi),
                    "ci95_seed_t_vs_nn0_pp": _fmt_ci(tlo, thi),
                    "step2_repeat_rate": round(statistics.mean(all_res[arm_key][str(s)][stage_tag][sname]["step2_repeat"] for s in SEEDS), 4),
                    "cold_s2_cand_cov": round(statistics.mean(all_res[arm_key][str(s)]["telemetry"]["cold_s2_repeat_in_cand_rate"] for s in SEEDS), 4),
                })
                raw_out[full_name][sname] = {
                    "per_seed": {str(s): [round(x, 6) for x in all_res[arm_key][str(s)][stage_tag][sname]["scores"]] for s in SEEDS}
                }
            passes_dev_bar = (cold_delta >= 4.0) and (non_cold_min_delta >= -1.0)
            cand_scores.append((passes_dev_bar, cold_delta, eq_mean_delta, full_name))

    cand_scores.sort(key=lambda x: (x[0], x[2], x[1]), reverse=True)
    winner = cand_scores[0][3]
    print(f"\n[Stage 3 dev64 selection] Ranked arms: {[(c[3], f'pass={c[0]}', f'cold={c[1]:+.2f}pp', f'eq5={c[2]:+.2f}pp') for c in cand_scores]}", flush=True)
    print(f"[Stage 3 dev64 WINNER]: {winner}", flush=True)

    # Promote winning checkpoints to canonical frozen winner paths and remove staging dir
    stage_dir = OUT_DIR / "checkpoints" / "stage3_candidates"
    for s in SEEDS:
        src_p = stage_dir / f"{winner}-seed{s}.pt"
        dst_p = OUT_DIR / "checkpoints" / f"corr_planner_s3_winner-seed{s}.pt"
        dst_p.write_bytes(src_p.read_bytes())

    p_csv = OUT_DIR / "corr_stage3_dev64_2x2.csv"
    with p_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    (OUT_DIR / "corr_stage3_dev64_boards.json").write_text(
        json.dumps({"winner_arm": winner, "arms": raw_out}), encoding="utf-8"
    )
    if s3_cache_p.exists():
        s3_cache_p.unlink()
    print(f"Saved {p_csv} and promoted 5 frozen winner checkpoints in {time.perf_counter()-t0:.1f}s.", flush=True)
    return winner


def _worker_confirm_v2_suite(args: tuple) -> tuple[str, dict]:
    sname, cfg, fits = args
    torch.set_num_threads(1)
    nb = int(cfg["n_boards"])
    nr = int(cfg["size"])
    bud = int(cfg["budget"])
    nbk = int(cfg["n_banks"])
    rng = torch.Generator().manual_seed(int(cfg["seed"]))
    m, cost, bank, _, _, ce, cn = sample_corr_bank_boards(
        nb, nr, nr, rng,
        cost_regime=cfg["cost_regime"], n_banks=nbk,
        k_cal_single=int(cfg["k_cal_single"]), cost_coupled=bool(cfg["cost_coupled"]),
    )
    digest = _corr_boards_digest(m, cost, bank, ce, cn)

    # Deterministic classical + Exact DP
    bg0, bg12, bgdp, oracle12, dp_arr = [], [], [], [], []
    for i in range(nb):
        bg0.append(evaluate_bankgrid_on_corr(m[i], cost[i], bank[i], ce[i], cn[i], bud, "0search", nbk, 0, 3)["expected_return"])
        bg12.append(evaluate_bankgrid_on_corr(m[i], cost[i], bank[i], ce[i], cn[i], bud, "s12", nbk, 12, 3)["expected_return"])
        bgdp.append(evaluate_bankgrid_on_corr(m[i], cost[i], bank[i], ce[i], cn[i], bud, "dp", nbk, 12, 3)["expected_return"])
        oracle12.append(evaluate_classical_on_corr(m[i], cost[i], bank[i], ce[i], cn[i], bud, "oracle_prior", nbk, 12, 3)["expected_return"])
        dp_arr.append(solve_exact_corr_dp(m[i], cost[i], bank[i], ce[i], cn[i], bud, nbk)[0])

    # Per-seed neural (71b0edc Neural0 vs frozen Stage-3 Winner) + Fitted Joint (K=2) + LB-3Step
    nn0_ps: dict[str, list[float]] = {}
    s3_ps: dict[str, list[float]] = {}
    s3_ms_all: list[float] = []
    lb3_ps: dict[str, list[float]] = {}
    fj0_ps: dict[str, list[float]] = {}
    fj12_ps: dict[str, list[float]] = {}
    for s in SEEDS:
        bnet = _load_frozen_belief(s)
        p_old = CorrBankPlanner(d_cell=64, d_plan=64, ff=128, n_blocks=2).eval()
        p_old.load_state_dict(torch.load(OUT_DIR / "checkpoints" / f"corr_planner_dp_free-seed{s}.pt", map_location="cpu", weights_only=True)["model"])
        p_new = CorrBankPlanner(d_cell=64, d_plan=64, ff=128, n_blocks=2).eval()
        p_new.load_state_dict(torch.load(OUT_DIR / "checkpoints" / f"corr_planner_s3_winner-seed{s}.pt", map_location="cpu", weights_only=True)["model"])

        nn0_s, s3_s, lb3_s = [], [], []
        for i in range(nb):
            nn0_s.append(evaluate_corr_neural_exact_tree(bnet, p_old, m[i], cost[i], bank[i], ce[i], cn[i], bud, nbk, torch.device("cpu"))["expected_return"])
            r_new = evaluate_corr_neural_exact_tree(bnet, p_new, m[i], cost[i], bank[i], ce[i], cn[i], bud, nbk, torch.device("cpu"))
            s3_s.append(r_new["expected_return"])
            s3_ms_all.append(r_new["expected_latency_ms"])
            lb3_s.append(evaluate_corr_learned_belief_lookahead(bnet, m[i], cost[i], bank[i], ce[i], cn[i], bud, nbk, 3, branch_k=(None if nr == 8 else 4))["expected_return"])
        nn0_ps[str(s)] = nn0_s
        s3_ps[str(s)] = s3_s
        lb3_ps[str(s)] = lb3_s
        if nbk == 2:
            f = fits[s]
            fj0_ps[str(s)] = [evaluate_fitted_two_bank_on_corr(m[i], cost[i], bank[i], ce[i], cn[i], bud, f["lo"], f["hi"], f["rho"], "0search", 0, 3)["expected_return"] for i in range(nb)]
            fj12_ps[str(s)] = [evaluate_fitted_two_bank_on_corr(m[i], cost[i], bank[i], ce[i], cn[i], bud, f["lo"], f["hi"], f["rho"], "s12", 12, 3)["expected_return"] for i in range(nb)]

    rec = {
        "boards_sha256": digest,
        "bankgrid_0search": [round(x, 6) for x in bg0],
        "bankgrid_voi_eig_srch12": [round(x, 6) for x in bg12],
        "bankgrid_dp": [round(x, 6) for x in bgdp],
        "oracle_prior_corr_voi_eig_srch12": [round(x, 6) for x in oracle12],
        "exact_joint_corr_dp": [round(x, 6) for x in dp_arr],
        "dp_free_corr_0search": [round(statistics.mean(nn0_ps[str(s)][i] for s in SEEDS), 6) for i in range(nb)],
        "s3_winner_0search": [round(statistics.mean(s3_ps[str(s)][i] for s in SEEDS), 6) for i in range(nb)],
        "lb_3step": [round(statistics.mean(lb3_ps[str(s)][i] for s in SEEDS), 6) for i in range(nb)],
        "s3_winner_med_ms": round(statistics.median(s3_ms_all), 3),
        "per_seed": {
            "dp_free_corr_0search": {k: [round(x, 6) for x in v] for k, v in nn0_ps.items()},
            "s3_winner_0search": {k: [round(x, 6) for x in v] for k, v in s3_ps.items()},
            "lb_3step": {k: [round(x, 6) for x in v] for k, v in lb3_ps.items()},
        },
    }
    if nbk == 2:
        rec["fitted_joint_0search"] = [round(statistics.mean(fj0_ps[str(s)][i] for s in SEEDS), 6) for i in range(nb)]
        rec["fitted_joint_srch12"] = [round(statistics.mean(fj12_ps[str(s)][i] for s in SEEDS), 6) for i in range(nb)]
        rec["per_seed"]["fitted_joint_0search"] = {k: [round(x, 6) for x in v] for k, v in fj0_ps.items()}
        rec["per_seed"]["fitted_joint_srch12"] = {k: [round(x, 6) for x in v] for k, v in fj12_ps.items()}
    return sname, rec


def run_confirm_v2() -> None:
    """Evaluate frozen Stage-3 winner ONCE on brand-new untouched confirm128_v2 (seeds 8200001..8200005)."""
    t0 = time.perf_counter()
    s3_meta = json.loads((OUT_DIR / "corr_stage3_dev64_boards.json").read_text(encoding="utf-8"))
    winner_arm = s3_meta["winner_arm"]
    print(f"Evaluating frozen Stage-3 winner ({winner_arm}) ONCE on fresh confirm128_v2 (seeds 8200001..8200005)...", flush=True)

    with ProcessPoolExecutor(max_workers=5) as ex:
        fits = {f["seed"]: f for f in ex.map(fit_corr_two_bank_moments, SEEDS)}

    tasks = [(sname, cfg, fits) for sname, cfg in CONFIRM_V2_SUITES.items()]
    raw_v2: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=5) as ex:
        for sname, rec in ex.map(_worker_confirm_v2_suite, tasks):
            raw_v2[sname] = rec

    rows_csv = []
    for sname, cfg in CONFIRM_V2_SUITES.items():
        r = raw_v2[sname]
        nb = int(cfg["n_boards"])
        nn0_ps = [r["per_seed"]["dp_free_corr_0search"][str(s)] for s in SEEDS]
        s3_ps = [r["per_seed"]["s3_winner_0search"][str(s)] for s in SEEDS]
        diff_ps = [[s3_ps[si][i] - nn0_ps[si][i] for i in range(nb)] for si in range(5)]
        _, clo_nn, chi_nn = crossed_seed_board_bootstrap_ci(diff_ps, [0.0] * nb)
        _, tlo_nn, thi_nn = seed_level_paired_t_ci(diff_ps, [0.0] * nb)
        _, clo_bg, chi_bg = crossed_seed_board_bootstrap_ci(s3_ps, r["bankgrid_voi_eig_srch12"])
        _, tlo_bg, thi_bg = seed_level_paired_t_ci(s3_ps, r["bankgrid_voi_eig_srch12"])

        row = {
            "suite": sname,
            "winner_arm": winner_arm,
            "boards_sha256": r["boards_sha256"],
            "n_boards": nb,
            "exact_dp_n_boards": nb,
            "n_seeds": 5,
            "bankgrid_0search_ret": round(statistics.mean(r["bankgrid_0search"]), 5),
            "bankgrid_voi_eig_srch12_ret": round(statistics.mean(r["bankgrid_voi_eig_srch12"]), 5),
            "bankgrid_dp_ret": round(statistics.mean(r["bankgrid_dp"]), 5),
            "fitted_joint_0search_ret": round(statistics.mean(r["fitted_joint_0search"]), 5) if "fitted_joint_0search" in r else "NA",
            "fitted_joint_srch12_ret": round(statistics.mean(r["fitted_joint_srch12"]), 5) if "fitted_joint_srch12" in r else "NA",
            "lb_3step_ret": round(statistics.mean(r["lb_3step"]), 5),
            "dp_free_corr_0search_ret": round(statistics.mean(r["dp_free_corr_0search"]), 5),
            "s3_winner_0search_ret": round(statistics.mean(r["s3_winner_0search"]), 5),
            "s3_winner_min_seed": round(min(statistics.mean(a) for a in s3_ps), 5),
            "s3_winner_max_seed": round(max(statistics.mean(a) for a in s3_ps), 5),
            "s3_winner_med_ms": r["s3_winner_med_ms"],
            "delta_s3_vs_nn0_pp": round((statistics.mean(r["s3_winner_0search"]) - statistics.mean(r["dp_free_corr_0search"])) * 100.0, 3),
            "seeds_beating_nn0": f"{sum(1 for si in range(5) if statistics.mean(s3_ps[si]) > statistics.mean(nn0_ps[si]))}/5",
            "ci95_crossed_s3_vs_nn0_pp": _fmt_ci(clo_nn, chi_nn),
            "ci95_seed_t_s3_vs_nn0_pp": _fmt_ci(tlo_nn, thi_nn),
            "ci95_crossed_s3_vs_bankgrid12_pp": _fmt_ci(clo_bg, chi_bg),
            "ci95_seed_t_s3_vs_bankgrid12_pp": _fmt_ci(tlo_bg, thi_bg),
            "oracle_prior_corr_voi_eig_srch12_ret": round(statistics.mean(r["oracle_prior_corr_voi_eig_srch12"]), 5),
            "exact_joint_corr_dp_ret": round(statistics.mean(r["exact_joint_corr_dp"]), 5),
        }
        if "fitted_joint_0search" in r:
            fj0_ps = [r["per_seed"]["fitted_joint_0search"][str(s)] for s in SEEDS]
            d_fj = [[s3_ps[si][i] - fj0_ps[si][i] for i in range(nb)] for si in range(5)]
            _, clo_f, chi_f = crossed_seed_board_bootstrap_ci(d_fj, [0.0] * nb)
            _, tlo_f, thi_f = seed_level_paired_t_ci(d_fj, [0.0] * nb)
            row["ci95_crossed_s3_vs_fitted_joint0_pp"] = _fmt_ci(clo_f, chi_f)
            row["ci95_seed_t_s3_vs_fitted_joint0_pp"] = _fmt_ci(tlo_f, thi_f)
        else:
            row["ci95_crossed_s3_vs_fitted_joint0_pp"] = "NA"
            row["ci95_seed_t_s3_vs_fitted_joint0_pp"] = "NA"
        rows_csv.append(row)
        print(
            f"[confirm128_v2] {sname:26s} | NN0:{row['dp_free_corr_0search_ret']*100:5.2f}% -> S3:{row['s3_winner_0search_ret']*100:5.2f}% "
            f"({row['delta_s3_vs_nn0_pp']:+.2f}pp, seed-t {row['ci95_seed_t_s3_vs_nn0_pp']}, {row['seeds_beating_nn0']}) "
            f"| BG12:{row['bankgrid_voi_eig_srch12_ret']*100:5.2f}% | FJ0:{row['fitted_joint_0search_ret']} | DP:{row['exact_joint_corr_dp_ret']*100:5.2f}%",
            flush=True,
        )

    p_csv = OUT_DIR / "corr_confirm128_v2.csv"
    with p_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_csv[0].keys()))
        w.writeheader()
        w.writerows(rows_csv)
    (OUT_DIR / "corr_confirm128_v2_boards.json").write_text(json.dumps(raw_v2), encoding="utf-8")

    # Lock confirm128_v2 digests into results/split_manifest.json!
    m_p = ROOT / "results" / "split_manifest.json"
    manifest = json.loads(m_p.read_text(encoding="utf-8"))
    manifest["splits"]["phase_b5_4_corr_confirm128_v2"] = {
        "csv": "results/phase_b5_4_correlated/corr_confirm128_v2.csv",
        "raw_json": "results/phase_b5_4_correlated/corr_confirm128_v2_boards.json",
        "generator": "sample_corr_bank_boards",
        "status": "prereg_locked_confirm_v2",
        "seeds_trained": SEEDS,
        "winner_arm": winner_arm,
        "suites": {
            sn: {**CONFIRM_V2_SUITES[sn], "boards_sha256": raw_v2[sn]["boards_sha256"]}
            for sn in CONFIRM_V2_SUITES
        },
    }
    m_p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {p_csv} and locked digests in split_manifest.json ({time.perf_counter()-t0:.1f}s).", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["2", "3", "confirm_v2"], required=True)
    ap.add_argument("--pi-steps", type=int, default=1500)
    ap.add_argument("--rloo-steps", type=int, default=180)
    ap.add_argument("--n-candidates", type=int, default=4)
    args = ap.parse_args()
    if args.stage == "2":
        run_stage2()
    elif args.stage == "3":
        run_stage3(total_pi_steps=args.pi_steps, rloo_steps=args.rloo_steps, n_candidates=args.n_candidates)
    elif args.stage == "confirm_v2":
        run_confirm_v2()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
