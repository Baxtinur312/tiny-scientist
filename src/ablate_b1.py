"""Step-1 Audit & Repair: 1-Factor-at-a-Time Matched Phase B1 Ablations & 52-Puzzle Diagnosis.

All 6 arms use the EXACT same rollout budget (32,768 trajectories: 24,576 PI + 8,192 G=8 RLOO)
and paired seeds (11, 22, 33), isolating one factor at a time:
  1. `pair_t0_37k`           : Pairwise head (~37K), depth 0 only, BCE only
  2. `pair_d02_37k`          : Pairwise head (~37K), branching depths 0-2 + ranking (isolates sampler/loss)
  3. `axial_d02_37k`         : AxialPlanner (~38K), branching depths 0-2 + ranking (isolates architecture)
  4. `axial_d02_120k_pi1`    : AxialPlanner (120K), PI-1 only + RLOO (isolates scale & no PI-2)
  5. `axial_d02_120k_pi2`    : AxialPlanner (120K), PI-1 + PI-2 + RLOO (isolates PI-2 regression)
  6. `axial_multiregime_120k`: AxialPlanner (120K), trained on generic multi-regime random tables
                               (R in {5,6,8}, budget in {3,4}, equal+mixed cost — guarded by an
                               exact canonical holdout filter excluding all 53 sealed balanced-probe
                               puzzles!) to test whether the 52-puzzle reversal is regime shift.

Reports PI-1, PI-2, RLOO-Best, and RLOO-Final separately across:
  - Original dev (128 boards), Fresh random mixed-cost (512 boards), Fresh OOD XOR/Majority (512 boards),
    Held-out random 5x8 equal-cost boards (256 boards), and Sealed 52 balanced-probe puzzles.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from src.diagnostics import (
    build_sealed_5x8_holdout_set,
    canonical_5x8_tensor,
    enumerate_52_balanced_puzzles,
    evaluate_52_balanced_puzzles,
    summarize_52_puzzle_equivalence,
)
from src.envs import (
    K,
    device_for,
    exact_dp_optimum,
    generate_boolean_families,
    sample_boolean_boards,
    sample_mixed_cost_boards,
    sync_device,
)
from src.models import AxialPlanner, BeliefNetwork, PairwisePolicyHead
from src.train_planner import (
    evaluate_policy,
    load_frozen_belief,
    rloo_advantages,
    run_policy_iteration_stage,
    run_rloo_stage,
    score_actions,
    simulate_episodes,
)


def filter_5x8_holdout(
    m: torch.Tensor,
    holdout_5x8: set[tuple[int, ...]] | None,
    repl_rng: torch.Generator | None,
) -> tuple[torch.Tensor, int]:
    """Replace any (5, 8) board canonically isomorphic to a sealed balanced puzzle.

    Uses a dedicated replacement RNG stream (`repl_rng`) so non-colliding draws stay
    strictly identical to the unguarded stream.
    """
    if holdout_5x8 is None or m.shape[1:] != (5, 8):
        return m, 0
    if repl_rng is None:
        repl_rng = torch.Generator().manual_seed(999111)

    replaced = 0
    row_sums = m.sum(dim=2)  # (N, 5)
    # Necessary condition for matching any of the 53 balanced 5x8 puzzles: all 5 rows sum to 4.
    cand_indices = torch.where((row_sums == 4).all(dim=1))[0].tolist()
    if not cand_indices:
        return m, 0

    m = m.clone()
    for idx in cand_indices:
        while (m[idx].sum(dim=1) == 4).all() and canonical_5x8_tensor(m[idx]) in holdout_5x8:
            m[idx] = torch.randint(2, (5, 8), generator=repl_rng)
            replaced += 1
    return m, replaced


def sample_random_regime_boards(
    n: int,
    n_rows: int,
    equal_cost: bool,
    rng: torch.Generator,
    holdout_5x8: set[tuple[int, ...]] | None = None,
    repl_rng: torch.Generator | None = None,
    replacement_counter: list[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample generic random binary boards of shape (n, n_rows, 8) with optional sealed 5x8 holdout guard."""
    m = torch.randint(2, (n, n_rows, K), generator=rng)
    if holdout_5x8 is not None and n_rows == 5:
        m, n_rep = filter_5x8_holdout(m, holdout_5x8, repl_rng)
        if replacement_counter is not None:
            replacement_counter[0] += n_rep
    if equal_cost:
        cost = torch.ones((n, n_rows), dtype=torch.long)
    else:
        n_cheap = max(1, n_rows // 2)
        cost = 1 + (torch.rand(n, n_rows, generator=rng).argsort(1) < (n_rows - n_cheap)).long()
    return m, cost


@torch.no_grad()
def sample_multiregime_continuation_batch(
    belief_net: BeliefNetwork,
    n_boards: int,
    rng: torch.Generator,
    device: torch.device,
    holdout_5x8: set[tuple[int, ...]] | None = None,
    repl_rng: torch.Generator | None = None,
    replacement_counter: list[int] | None = None,
):
    """Sample a random generic regime (R in {5,6,8}, equal/mixed cost, budget in {3,4}) per batch."""
    regime_id = int(torch.randint(0, 4, (1,), generator=rng).item())
    if regime_id == 0:
        n_rows, equal_cost, budget_init = 8, False, 4  # Standard mixed-cost 8x8
    elif regime_id == 1:
        n_rows, equal_cost, budget_init = 8, False, 4  # Extra weight on primary mixed-cost
    elif regime_id == 2:
        n_rows, equal_cost, budget_init = 5, True, 3   # Random equal-cost 5x8 (guarded by holdout_5x8)
    else:
        n_rows, equal_cost, budget_init = 6, True, 3   # Random equal-cost 6x8

    m, cost = sample_random_regime_boards(
        n_boards, n_rows, equal_cost, rng,
        holdout_5x8=holdout_5x8, repl_rng=repl_rng, replacement_counter=replacement_counter,
    )
    h = torch.randint(K, (n_boards,), generator=rng)
    m, cost, h = m.to(device), cost.to(device), h.to(device)

    budget = m.new_full((n_boards,), budget_init)
    obs = m.new_full((n_boards, n_rows), -1)
    idx = torch.arange(n_boards, device=device)

    max_branch_depth = budget_init - 1  # Depths 0..(budget_init - 2) can leave >= 2 legal actions
    target_depth = torch.randint(0, max_branch_depth, (n_boards,), generator=rng).to(device)
    for step in range(max_branch_depth - 1):
        legal = (obs < 0) & (cost <= budget[:, None])
        step_live = (target_depth > step) & (legal.sum(dim=1) >= 2)
        if not step_live.any():
            break
        scores = score_actions(belief_net, None, m, obs, cost, budget, legal, "learned_eig_cost")
        pick = scores.masked_fill(~legal, -1e9).argmax(dim=1)
        nb = budget - cost[idx, pick] * step_live
        no = obs.clone()
        no[idx, pick] = torch.where(step_live, m[idx, pick, h], obs[idx, pick])
        nl = (no < 0) & (cost <= nb[:, None])
        commit = step_live & (nl.sum(dim=1) >= 2)
        obs = torch.where(commit[:, None], no, obs)
        budget = torch.where(commit, nb, budget)

    legal_t = (obs < 0) & (cost <= budget[:, None])
    u = torch.rand(n_boards, n_rows, generator=rng).to(device).masked_fill(~legal_t, -1.0)
    top2 = u.topk(2, dim=1).indices

    m2 = m.repeat_interleave(2, 0)
    c2 = cost.repeat_interleave(2, 0)
    h2 = h.repeat_interleave(2, 0)
    obs_run = obs.repeat_interleave(2, 0).clone()
    bud_run = budget.repeat_interleave(2, 0).clone()
    act_start = top2.flatten()
    idx2 = torch.arange(2 * n_boards, device=device)
    obs_run[idx2, act_start] = m2[idx2, act_start, h2]
    bud_run = bud_run - c2[idx2, act_start]

    for _ in range(budget_init - 1):
        legal = (obs_run < 0) & (c2 <= bud_run[:, None])
        live = legal.any(dim=1)
        if not live.any():
            break
        scores = score_actions(belief_net, None, m2, obs_run, c2, bud_run, legal, "learned_eig_cost")
        pick = scores.masked_fill(~legal, -1e9).argmax(dim=1)
        obs_run = obs_run.clone()
        obs_run[idx2, pick] = torch.where(live, m2[idx2, pick, h2], obs_run[idx2, pick])
        bud_run = bud_run - c2[idx2, pick] * live

    keep = ((obs_run[:, :, None] < 0) | (obs_run[:, :, None] == m2)).all(dim=1)
    r_pair = (keep.sum(dim=1) == 1).float().view(n_boards, 2)
    return m, cost, obs, budget, legal_t, top2, r_pair


def run_multiregime_pi_and_rloo(
    belief_net: BeliefNetwork,
    planner: nn.Module,
    rng: torch.Generator,
    device: torch.device,
    mdev: torch.Tensor,
    cdev: torch.Tensor,
    holdout_5x8: set[tuple[int, ...]] | None = None,
    repl_rng: torch.Generator | None = None,
):
    """Matched 32,768-rollout multi-regime training (24,576 PI + 8,192 G=8 RLOO) with canonical holdout guard."""
    opt = torch.optim.AdamW(planner.parameters(), lr=0.0012, weight_decay=0.01)
    pi_steps = 384  # 384 * 32 * 2 = 24,576 rollouts
    warm = max(1, round(pi_steps * 0.08))
    rollouts = 0
    rep_counter = [0]
    for step in range(1, pi_steps + 1):
        u = max(0.0, (step - warm) / max(pi_steps - warm, 1))
        opt.param_groups[0]["lr"] = 0.0012 * min(step / warm, 1.0) * (0.55 + 0.45 * math.cos(math.pi * u))
        m, cost, obs, budget, legal, top2, r_pair = sample_multiregime_continuation_batch(
            belief_net, 32, rng, device,
            holdout_5x8=holdout_5x8, repl_rng=repl_rng, replacement_counter=rep_counter,
        )
        rollouts += 64
        with torch.no_grad():
            rl, cl, cells = belief_net.forward_with_cells(m, obs)
            rp, cp = rl.sigmoid(), cl.softmax(dim=-1)
        logits = planner(m, obs, cells, rp, cp, cost, budget, legal)
        q_pair = logits.gather(1, top2)
        loss = F.binary_cross_entropy_with_logits(q_pair, r_pair)
        diff = r_pair[:, 0] - r_pair[:, 1]
        has_diff = diff != 0
        if has_diff.any():
            loss = loss + 0.25 * F.softplus(-diff[has_diff] * (q_pair[has_diff, 0] - q_pair[has_diff, 1])).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(planner.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()

    pi1_dev = evaluate_policy(belief_net, planner, mdev, cdev, "actor", device)

    # 8,192 G=8 RLOO rollouts (256 updates * 4 boards * 8 rollouts) spanning mixed & equal-cost random tables
    opt_rl = torch.optim.AdamW(planner.parameters(), lr=0.00015, weight_decay=0.01)
    best_dev = pi1_dev
    best_sd = copy.deepcopy(planner.state_dict())
    rloo_steps = 256
    warm_rl = max(1, round(rloo_steps * 0.05))
    for step in range(1, rloo_steps + 1):
        u = max(0.0, (step - warm_rl) / max(rloo_steps - warm_rl, 1))
        opt_rl.param_groups[0]["lr"] = 0.00015 * min(step / warm_rl, 1.0) * (0.55 + 0.45 * math.cos(math.pi * u))
        regime = step % 4
        if regime in (0, 1):
            n_rows, eq, b_init = 8, False, 4
        elif regime == 2:
            n_rows, eq, b_init = 5, True, 3
        else:
            n_rows, eq, b_init = 6, True, 3
        m, cost = sample_random_regime_boards(
            4, n_rows, eq, rng,
            holdout_5x8=holdout_5x8, repl_rng=repl_rng, replacement_counter=rep_counter,
        )
        h = torch.randint(K, (4,), generator=rng)
        mg = m.repeat_interleave(8, 0).to(device)
        cg = cost.repeat_interleave(8, 0).to(device)
        hg = h.repeat_interleave(8, 0).to(device)
        reward, logp, ent = simulate_episodes(
            belief_net, planner, mg, cg, hg, "sample", budget_init=b_init, temperature=0.5
        )
        rollouts += 32
        adv = rloo_advantages(reward.view(4, 8)).flatten()
        loss = -(adv.detach() * logp).mean() - 0.003 * ent.mean()
        opt_rl.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(planner.parameters(), 1.0, error_if_nonfinite=True)
        opt_rl.step()
        if step % 64 == 0 or step == rloo_steps:
            dev = evaluate_policy(belief_net, planner, mdev, cdev, "actor", device)
            if dev > best_dev:
                best_dev = dev
                best_sd = copy.deepcopy(planner.state_dict())

    final_sd = copy.deepcopy(planner.state_dict())
    final_dev = evaluate_policy(belief_net, planner, mdev, cdev, "actor", device)
    return pi1_dev, best_sd, best_dev, final_sd, final_dev, rollouts, rep_counter[0]


def build_planner(arm: str, d_cell: int) -> nn.Module:
    if arm in ("pair_t0_37k", "pair_d02_37k"):
        return PairwisePolicyHead(d_cell=d_cell, d_pair=76, d_proj=32)
    if arm == "axial_d02_37k":
        return AxialPlanner(d_cell=d_cell, d_plan=36, ff=64, n_blocks=2)
    if arm in ("axial_d02_120k_pi1", "axial_d02_120k_pi2", "axial_multiregime_120k"):
        return AxialPlanner(d_cell=d_cell, d_plan=64, ff=128, n_blocks=2)
    raise ValueError(arm)


def save_planner_checkpoint(
    path: Path,
    state_dict: dict,
    arm: str,
    seed: int,
    variant: str,
    n_params: int,
    rollouts: int,
    belief_ckpt: str,
    dev_score: float,
    holdout_replacements: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "arm": arm,
            "seed": seed,
            "variant": variant,
            "params": n_params,
            "rollouts": rollouts,
            "belief_ckpt": belief_ckpt,
            "dev_score": dev_score,
            "holdout_replacements": holdout_replacements,
            "sampler_version": "v4_canonical_holdout_guard",
            "model": {k: v.detach().cpu() for k, v in state_dict.items()},
        },
        path,
    )


def run_ablation_arm(
    arm: str,
    seed: int,
    base_dir: Path,
    device: torch.device,
    suites: dict,
    puzzles_52: list,
    out_dir: Path,
    holdout_5x8: set[tuple[int, ...]] | None = None,
    save_ckpts: bool = True,
) -> dict:
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(610000 + seed)
    repl_rng = torch.Generator().manual_seed(910000 + seed)
    belief_ckpt = str(base_dir / f"axial-natural-{seed}.pt")
    belief_net = load_frozen_belief(base_dir, "natural", seed, device)
    planner = build_planner(arm, belief_net.d).to(device)
    n_params = sum(p.numel() for p in planner.parameters())

    mdev, cdev = suites["orig_dev"]
    sync_device(device)
    t0 = time.perf_counter()

    pi1_dev = 0.0
    pi2_dev = 0.0
    rollouts = 0
    holdout_replacements = 0

    if arm == "axial_multiregime_120k":
        pi1_dev, best_sd, best_dev, final_sd, final_dev, rollouts, holdout_replacements = (
            run_multiregime_pi_and_rloo(
                belief_net, planner, rng, device, mdev, cdev,
                holdout_5x8=holdout_5x8, repl_rng=repl_rng,
            )
        )
    else:
        all_depths = arm != "pair_t0_37k"
        rank_w = 0.0 if arm == "pair_t0_37k" else 0.25
        opt = torch.optim.AdamW(planner.parameters(), lr=0.0012, weight_decay=0.01)

        if arm == "axial_d02_120k_pi2":
            # Exact same 24,576 PI rollouts split 12,288 PI-1 + 12,288 PI-2
            rollouts += run_policy_iteration_stage(
                belief_net, planner, opt, None, "learned_eig_cost",
                steps=192, boards_per_step=32, peak_lr=0.0012, rng=rng, device=device,
                all_depths=True, rank_weight=0.25,
            )
            pi1_dev = evaluate_policy(belief_net, planner, mdev, cdev, "actor", device)
            cont_pi1 = copy.deepcopy(planner).eval().requires_grad_(False)
            rollouts += run_policy_iteration_stage(
                belief_net, planner, opt, cont_pi1, "actor",
                steps=192, boards_per_step=32, peak_lr=0.0005, rng=rng, device=device,
                all_depths=True, rank_weight=0.25,
            )
            pi2_dev = evaluate_policy(belief_net, planner, mdev, cdev, "actor", device)
        else:
            # 384 steps * 32 boards * 2 = 24,576 PI-1 rollouts
            rollouts += run_policy_iteration_stage(
                belief_net, planner, opt, None, "learned_eig_cost",
                steps=384, boards_per_step=32, peak_lr=0.0012, rng=rng, device=device,
                all_depths=all_depths, rank_weight=rank_w,
            )
            pi1_dev = evaluate_policy(belief_net, planner, mdev, cdev, "actor", device)

        # Matched 8,192 G=8 RLOO rollouts (256 steps * 4 * 8) -> exact 32,768 total rollouts!
        opt_rl = torch.optim.AdamW(planner.parameters(), lr=0.00015, weight_decay=0.01)
        best_sd, best_dev, _, final_dev, _, r_rl = run_rloo_stage(
            belief_net, planner, opt_rl, steps=256, n_boards=4, group_size=8,
            peak_lr=0.00015, rng=rng, device=device, mdev=mdev, cdev=cdev,
            entropy_coef=0.003, temperature=0.5, eval_every=64,
        )
        final_sd = copy.deepcopy(planner.state_dict())
        rollouts += r_rl

    sync_device(device)
    elapsed = time.perf_counter() - t0
    assert rollouts == 32768, f"Expected exact 32768 rollouts, got {rollouts}"

    if save_ckpts:
        ckpt_dir = out_dir / "checkpoints"
        save_planner_checkpoint(
            ckpt_dir / f"{arm}-seed{seed}-best.pt",
            best_sd, arm, seed, "best", n_params, rollouts, belief_ckpt, best_dev, holdout_replacements,
        )
        save_planner_checkpoint(
            ckpt_dir / f"{arm}-seed{seed}-final.pt",
            final_sd, arm, seed, "final", n_params, rollouts, belief_ckpt, final_dev, holdout_replacements,
        )

    def eval_checkpoint(sd: dict) -> dict[str, float]:
        planner.load_state_dict(sd)
        f512_m, f512_c = suites["fresh_random_512"]
        o512_m, o512_c = suites["fresh_ood_512"]
        eq5_m, eq5_c = suites["fresh_eq5x8_256"]
        res_52 = evaluate_52_balanced_puzzles(
            belief_net, planner, "actor", device, puzzles_52, perms_per_puzzle=16, seed=99001
        )
        return {
            "fresh_rand512": round(evaluate_policy(belief_net, planner, f512_m, f512_c, "actor", device), 5),
            "fresh_ood512": round(evaluate_policy(belief_net, planner, o512_m, o512_c, "actor", device), 5),
            "fresh_eq5x8": round(evaluate_policy(belief_net, planner, eq5_m, eq5_c, "actor", device, budget_init=3), 5),
            "p52_opt_first": res_52["optimal_first_probe"],
            "p52_secret_id": res_52["individual_secret_id"],
        }

    ev_best = eval_checkpoint(best_sd)
    ev_final = eval_checkpoint(final_sd)

    row = dict(
        arm=arm,
        seed=seed,
        params=n_params,
        rollouts=rollouts,
        holdout_replacements=holdout_replacements,
        train_sec=round(elapsed, 2),
        pi1_dev=round(pi1_dev, 5),
        pi2_dev=round(pi2_dev, 5),
        dev_best=round(best_dev, 5),
        dev_final=round(final_dev, 5),
        fresh_rand512_best=ev_best["fresh_rand512"],
        fresh_rand512_final=ev_final["fresh_rand512"],
        fresh_ood512_best=ev_best["fresh_ood512"],
        fresh_ood512_final=ev_final["fresh_ood512"],
        fresh_eq5x8_best=ev_best["fresh_eq5x8"],
        p52_opt_first_best=ev_best["p52_opt_first"],
        p52_secret_id_best=ev_best["p52_secret_id"],
        p52_opt_first_final=ev_final["p52_opt_first"],
        p52_secret_id_final=ev_final["p52_secret_id"],
    )
    print(
        f"{arm:23s} s={seed} ({n_params:6d}p, repl={holdout_replacements}) | dev {best_dev*100:5.2f}/{final_dev*100:5.2f}% | "
        f"rand512 {ev_best['fresh_rand512']*100:5.2f}/{ev_final['fresh_rand512']*100:5.2f}% | "
        f"ood512 {ev_final['fresh_ood512']*100:5.2f}% | "
        f"52-puz {ev_final['p52_opt_first']*100:5.2f}%/{ev_final['p52_secret_id']*100:5.2f}% | {elapsed:.1f}s",
        flush=True,
    )
    return row


ALL_ARMS = [
    "pair_t0_37k",
    "pair_d02_37k",
    "axial_d02_37k",
    "axial_d02_120k_pi1",
    "axial_d02_120k_pi2",
    "axial_multiregime_120k",
]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", default="results/phase_a_compare")
    p.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    p.add_argument("--arms", nargs="+", default=ALL_ARMS, choices=ALL_ARMS)
    p.add_argument("--device", choices=["auto", "mps", "cuda", "cpu"], default="auto")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", default="results/phase_b1_audit")
    p.add_argument("--no-save-ckpts", action="store_true")
    opt = p.parse_args(argv)

    torch.set_num_threads(opt.threads)
    device = device_for(opt.device)
    out_dir = Path(opt.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_dir = Path(opt.base)

    # Sealed 53-board canonical holdout set (52 held-out balanced puzzles + original Probe-B)
    puzzles_52 = enumerate_52_balanced_puzzles()
    assert len(puzzles_52) == 52
    holdout_5x8 = build_sealed_5x8_holdout_set()
    assert len(holdout_5x8) == 53
    p52_equiv = summarize_52_puzzle_equivalence(puzzles_52)

    mdev, cdev = sample_mixed_cost_boards(128, torch.Generator().manual_seed(1900333))
    f512_m, f512_c = sample_mixed_cost_boards(512, torch.Generator().manual_seed(8324017))
    _, ood_rules = generate_boolean_families()
    o512_m, o512_c = sample_boolean_boards(ood_rules, 512, seed=8324018)
    eq5_repl_count = [0]
    eq5_m, eq5_c = sample_random_regime_boards(
        256, 5, True, torch.Generator().manual_seed(8324019),
        holdout_5x8=holdout_5x8,
        repl_rng=torch.Generator().manual_seed(8324999),
        replacement_counter=eq5_repl_count,
    )

    suites = {
        "orig_dev": (mdev, cdev),
        "fresh_random_512": (f512_m, f512_c),
        "fresh_ood_512": (o512_m, o512_c),
        "fresh_eq5x8_256": (eq5_m, eq5_c),
    }

    # Compute Learned Greedy & Exact DP baselines across all 5 evaluation suites
    g_dev, g_f512, g_o512, g_eq5, g_p52_opt, g_p52_id = [], [], [], [], [], []
    for s in opt.seeds:
        net = load_frozen_belief(base_dir, "natural", s, device)
        g_dev.append(evaluate_policy(net, None, mdev, cdev, "learned_eig_cost", device))
        g_f512.append(evaluate_policy(net, None, f512_m, f512_c, "learned_eig_cost", device))
        g_o512.append(evaluate_policy(net, None, o512_m, o512_c, "learned_eig_cost", device))
        g_eq5.append(evaluate_policy(net, None, eq5_m, eq5_c, "learned_eig_cost", device, budget_init=3))
        r52 = evaluate_52_balanced_puzzles(net, None, "learned_eig_cost", device, puzzles_52, perms_per_puzzle=16, seed=99001)
        g_p52_opt.append(r52["optimal_first_probe"])
        g_p52_id.append(r52["individual_secret_id"])

    baselines = {
        "seeds": opt.seeds,
        "p52_equivalence": p52_equiv,
        "learned_greedy": {
            "orig_dev": round(sum(g_dev) / len(g_dev), 5),
            "fresh_rand512": round(sum(g_f512) / len(g_f512), 5),
            "fresh_ood512": round(sum(g_o512) / len(g_o512), 5),
            "fresh_eq5x8": round(sum(g_eq5) / len(g_eq5), 5),
            "p52_opt_first": round(sum(g_p52_opt) / len(g_p52_opt), 5),
            "p52_secret_id": round(sum(g_p52_id) / len(g_p52_id), 5),
        },
        "exact_greedy_uniform_52": {
            "p52_opt_first": p52_equiv["exact_greedy_uniform_opt_first"],
            "p52_secret_id": p52_equiv["exact_greedy_uniform_secret_id"],
        },
        "exact_dp": {
            "orig_dev": round(sum(exact_dp_optimum(x, y, 4) for x, y in zip(mdev, cdev)) / len(mdev), 5),
            "fresh_rand512": round(sum(exact_dp_optimum(x, y, 4) for x, y in zip(f512_m, f512_c)) / len(f512_m), 5),
            "fresh_ood512": round(sum(exact_dp_optimum(x, y, 4) for x, y in zip(o512_m, o512_c)) / len(o512_m), 5),
            "fresh_eq5x8": round(sum(exact_dp_optimum(x, y, 3) for x, y in zip(eq5_m, eq5_c)) / len(eq5_m), 5),
            "p52_opt_first": 1.0,
            "p52_secret_id": 1.0,
        },
    }
    (out_dir / "baselines.json").write_text(json.dumps(baselines, indent=2), encoding="utf-8")
    print("AUDIT BASELINES:", json.dumps(baselines), flush=True)

    rows = []
    for arm in opt.arms:
        for seed in opt.seeds:
            row = run_ablation_arm(
                arm, seed, base_dir, device, suites, puzzles_52, out_dir,
                holdout_5x8=holdout_5x8, save_ckpts=not opt.no_save_ckpts,
            )
            rows.append(row)
            with (out_dir / "scores.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(row.keys()))
                w.writeheader()
                w.writerows(rows)

    manifest = {
        "sampler_version": "v4_canonical_holdout_guard",
        "holdout_5x8_count": len(holdout_5x8),
        "eq5x8_eval_holdout_replacements": eq5_repl_count[0],
        "p52_equivalence": p52_equiv,
        "arms": opt.arms,
        "seeds": opt.seeds,
        "checkpoints_saved": not opt.no_save_ckpts,
        "total_holdout_replacements_during_training": sum(r["holdout_replacements"] for r in rows),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"\n=== {len(opt.seeds)}-SEED MATCHED-BUDGET (32,768 ROLLOUTS) B1 ABLATION SUMMARY ===")
    for arm in opt.arms:
        sub = [r for r in rows if r["arm"] == arm]
        def avg(k): return 100.0 * sum(r[k] for r in sub) / len(sub)
        print(
            f"{arm:23s} ({sub[0]['params']:6d}p) | PI1 {avg('pi1_dev'):5.2f}% | "
            f"best/fin {avg('dev_best'):5.2f}/{avg('dev_final'):5.2f}% | "
            f"rand512 {avg('fresh_rand512_best'):5.2f}/{avg('fresh_rand512_final'):5.2f}% | "
            f"ood512 {avg('fresh_ood512_final'):5.2f}% | "
            f"52-puz(fin) {avg('p52_opt_first_final'):5.2f}%/{avg('p52_secret_id_final'):5.2f}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
