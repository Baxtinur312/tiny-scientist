"""Phase B0 & Upgraded Phase B1: Active Experiment Selection (Planner-Free Outcome Training).

Compares on identical 128 Mixed-Cost development boards (1,024 episodes/seed),
128 Held-Out OOD Boolean XOR/Majority boards (1,024 episodes/seed), and
100 randomly permuted instances of the 5-row Probe-B counterexample:
  - Baselines: random, cheap_only, exact_eig_cost, learned_eig_cost, exact_dp (eval only)
  - B0 Controls: MarginalPolicyHead plain RLOO (shortcut) & prior=8 RLOO (frozen softmax)
  - B1-Pair-t0: Depth-2 PairwisePolicyHead with t=0 warm start + RLOO (draft B1 design)
  - B1-Axial-PI: 2 Axial Planning Blocks + All-Depth 2-Round Policy Iteration + G=8 RLOO

Strict rule: Exact DP and exact Bayesian posteriors are NEVER used during training.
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

from src.envs import (
    K,
    device_for,
    exact_dp_optimum,
    exact_posterior,
    generate_boolean_families,
    probe_b_counterexample_board,
    sample_boolean_boards,
    sample_mixed_cost_boards,
    sync_device,
)
from src.models import (
    AxialPlanner,
    BeliefNetwork,
    MarginalPolicyHead,
    PairwisePolicyHead,
    binary_entropy,
)


def rloo_advantages(r: torch.Tensor) -> torch.Tensor:
    """Leave-one-out baseline across rollout group axis dim=1."""
    return r - (r.sum(dim=1, keepdim=True) - r) / (r.shape[1] - 1)


def greedy_eig_per_cost_scores(prob: torch.Tensor, cost: torch.Tensor) -> torch.Tensor:
    return binary_entropy(prob) / cost.float()


def score_actions(
    belief_net: BeliefNetwork | None,
    planner: nn.Module | None,
    m: torch.Tensor,
    obs: torch.Tensor,
    cost: torch.Tensor,
    budget: torch.Tensor,
    legal: torch.Tensor,
    mode: str,
) -> torch.Tensor:
    """Compute per-row unmasked scores under the requested policy mode."""
    if mode == "random":
        return torch.zeros_like(cost, dtype=torch.float)
    if mode == "exact_eig":
        return binary_entropy(exact_posterior(m, obs)[0])
    if mode == "exact_eig_cost":
        return greedy_eig_per_cost_scores(exact_posterior(m, obs)[0], cost)

    assert belief_net is not None
    with torch.no_grad():
        row_logits, col_logits, cells = belief_net.forward_with_cells(m, obs)
        row_prob = row_logits.sigmoid()
        col_prob = col_logits.softmax(dim=-1)

    if mode == "learned_eig":
        return binary_entropy(row_prob)
    if mode == "learned_eig_cost":
        return greedy_eig_per_cost_scores(row_prob, cost)

    assert planner is not None
    return planner(m, obs, cells, row_prob, col_prob, cost, budget, legal)


def simulate_episodes(
    belief_net: BeliefNetwork | None,
    planner: nn.Module | None,
    m: torch.Tensor,
    cost: torch.Tensor,
    h: torch.Tensor,
    mode: str,
    budget_init: int = 4,
    temperature: float = 1.0,
    record_costs: list[torch.Tensor] | None = None,
):
    """Run full episodes until no legal affordable probes remain; return singleton reward."""
    b, r = m.shape[0], m.shape[1]
    budget = m.new_full((b,), budget_init)
    obs = m.new_full((b, r), -1)
    idx = torch.arange(b, device=m.device)
    logp = torch.zeros(b, device=m.device)
    ent = torch.zeros_like(logp)

    for _ in range(budget_init):
        legal = (obs < 0) & (cost <= budget[:, None])
        live = legal.any(dim=1)
        if not live.any():
            break

        scores = score_actions(belief_net, planner, m, obs, cost, budget, legal, mode)
        if temperature != 1.0 and mode == "sample":
            scores = scores / temperature
        scores = scores.masked_fill(~legal, -1e9)
        lp = scores.log_softmax(dim=-1)

        if mode in ("sample", "random"):
            pick = torch.multinomial(lp.exp(), 1).squeeze(1)
        else:
            pick = scores.argmax(dim=1)

        if record_costs is not None:
            record_costs.append((cost[idx, pick] * live).detach().cpu())

        logp = logp + lp[idx, pick] * live
        ent = ent - (lp.exp() * lp).sum(dim=1) * live
        obs = obs.clone()
        obs[idx, pick] = torch.where(live, m[idx, pick, h], obs[idx, pick])
        budget = budget - cost[idx, pick] * live

    keep = ((obs[:, :, None] < 0) | (obs[:, :, None] == m)).all(dim=1)
    assert keep[idx, h].all() and (budget >= 0).all()
    return (keep.sum(dim=1) == 1).float(), logp, ent


@torch.no_grad()
def evaluate_policy(
    belief_net: BeliefNetwork | None,
    planner: nn.Module | None,
    tables: torch.Tensor,
    costs: torch.Tensor,
    mode: str,
    device: torch.device,
    budget_init: int = 4,
    eval_seed: int = 50505,
) -> float:
    if planner is not None:
        planner.eval()
    rng_state = torch.get_rng_state() if mode == "random" else None
    if mode == "random":
        torch.manual_seed(eval_seed)
    rewards = []
    k = tables.size(2)
    for m, c in zip(tables.split(16), costs.split(16)):
        h = torch.arange(k).repeat(len(m)).to(device)
        r = simulate_episodes(
            belief_net,
            planner,
            m.repeat_interleave(k, 0).to(device),
            c.repeat_interleave(k, 0).to(device),
            h,
            mode,
            budget_init=budget_init,
        )[0]
        rewards.append(r.cpu())
    if rng_state is not None:
        torch.set_rng_state(rng_state)
    if planner is not None:
        planner.train()
    return torch.cat(rewards).mean().item()


@torch.no_grad()
def evaluate_cheap_fraction(
    belief_net: BeliefNetwork,
    planner: nn.Module,
    tables: torch.Tensor,
    costs: torch.Tensor,
    device: torch.device,
) -> float:
    planner.eval()
    masks = []
    k = tables.size(2)
    for m, c in zip(tables.split(16), costs.split(16)):
        h = torch.arange(k).repeat(len(m)).to(device)
        entries: list[torch.Tensor] = []
        simulate_episodes(
            belief_net,
            planner,
            m.repeat_interleave(k, 0).to(device),
            c.repeat_interleave(k, 0).to(device),
            h,
            "actor",
            record_costs=entries,
        )
        while len(entries) < 4:
            entries.append(torch.zeros_like(entries[0]))
        masks.append((torch.stack(entries[:4]) == 1).all(dim=0))
    planner.train()
    return torch.cat(masks).float().mean().item()


@torch.no_grad()
def evaluate_probe_b_avoidance(
    belief_net: BeliefNetwork,
    planner: nn.Module,
    device: torch.device,
    n_perms: int = 100,
    seed: int = 12345,
) -> tuple[float, float]:
    """Check whether the planner avoids trap Probe B (row 1) on permuted 5x8 counterexamples.

    Returns (avoid_probe_b_rate, full_3step_identification_rate).
    """
    planner.eval()
    m_base, c_base, _ = probe_b_counterexample_board()
    rng = torch.Generator().manual_seed(seed)
    avoided = 0
    total_id = 0.0

    for _ in range(n_perms):
        r_perm = torch.randperm(5, generator=rng)
        c_perm = torch.randperm(8, generator=rng)
        m = m_base[r_perm][:, c_perm].unsqueeze(0).to(device)
        cost = c_base[r_perm].unsqueeze(0).to(device)
        budget = torch.tensor([3], dtype=torch.long, device=device)
        obs = torch.full((1, 5), -1, dtype=torch.long, device=device)
        legal = torch.ones((1, 5), dtype=torch.bool, device=device)

        scores = score_actions(belief_net, planner, m, obs, cost, budget, legal, "actor")
        pick = int(scores.argmax(dim=1).item())
        trap_pos = int((r_perm == 1).nonzero(as_tuple=False).item())
        if pick != trap_pos:
            avoided += 1

        h = torch.arange(8, device=device)
        r = simulate_episodes(
            belief_net,
            planner,
            m.expand(8, -1, -1),
            cost.expand(8, -1),
            h,
            "actor",
            budget_init=3,
        )[0]
        total_id += r.mean().item()

    planner.train()
    return avoided / n_perms, total_id / n_perms


@torch.no_grad()
def sample_continuation_batch(
    belief_net: BeliefNetwork,
    cont_planner: nn.Module | None,
    cont_mode: str,
    n_boards: int,
    rng: torch.Generator,
    device: torch.device,
    all_depths: bool,
):
    """Sample paired (s_t, a_1, r_1) and (s_t, a_2, r_2) continuation outcomes (zero DP oracle).

    - When `all_depths=False`: samples only from t=0 (draft B1 control).
    - When `all_depths=True`: rolls out continuation policy across branching depths t in {0, 1, 2}
      (stopping before forced last-move states that have fewer than 2 legal actions), then branches
      on 2 distinct legal probes and finishes with the continuation policy to observe terminal {0, 1} reward.
    """
    m, cost = sample_mixed_cost_boards(n_boards, rng)
    h = torch.randint(K, (n_boards,), generator=rng)
    m, cost, h = m.to(device), cost.to(device), h.to(device)

    budget = m.new_full((n_boards,), 4)
    obs = m.new_full((n_boards, K), -1)
    idx = torch.arange(n_boards, device=device)

    if all_depths:
        target_depth = torch.randint(0, 4, (n_boards,), generator=rng).to(device)
        for step in range(3):
            legal = (obs < 0) & (cost <= budget[:, None])
            # Only advance boards whose target_depth > step and that still have >= 2 legal moves after
            step_live = (target_depth > step) & (legal.sum(dim=1) >= 2)
            if not step_live.any():
                break
            scores = score_actions(belief_net, cont_planner, m, obs, cost, budget, legal, cont_mode)
            pick = scores.masked_fill(~legal, -1e9).argmax(dim=1)
            next_budget = budget - cost[idx, pick] * step_live
            next_obs = obs.clone()
            next_obs[idx, pick] = torch.where(step_live, m[idx, pick, h], obs[idx, pick])
            # Only commit step if next state still has >= 1 legal action so s_t is a valid decision state
            next_legal = (next_obs < 0) & (cost <= next_budget[:, None])
            commit = step_live & (next_legal.sum(dim=1) >= 2)
            obs = torch.where(commit[:, None], next_obs, obs)
            budget = torch.where(commit, next_budget, budget)

    legal_t = (obs < 0) & (cost <= budget[:, None])
    # Sample 2 distinct legal actions uniformly at s_t (guarantees both cost-1 and cost-2 exploration!)
    u = torch.rand(n_boards, K, generator=rng).to(device)
    u = u.masked_fill(~legal_t, -1.0)
    top2 = u.topk(2, dim=1).indices  # (B, 2)

    # Expand into 2*B paired branches sharing exact (m, cost, obs_t, budget_t, h)
    m2 = m.repeat_interleave(2, 0)
    c2 = cost.repeat_interleave(2, 0)
    h2 = h.repeat_interleave(2, 0)
    obs_start = obs.repeat_interleave(2, 0)
    bud_start = budget.repeat_interleave(2, 0)
    leg_start = legal_t.repeat_interleave(2, 0)
    act_start = top2.flatten()

    # Apply forced branching action, then roll out continuation policy deterministically
    idx2 = torch.arange(2 * n_boards, device=device)
    obs_run = obs_start.clone()
    obs_run[idx2, act_start] = m2[idx2, act_start, h2]
    bud_run = bud_start - c2[idx2, act_start]

    for _ in range(3):
        legal = (obs_run < 0) & (c2 <= bud_run[:, None])
        live = legal.any(dim=1)
        if not live.any():
            break
        scores = score_actions(belief_net, cont_planner, m2, obs_run, c2, bud_run, legal, cont_mode)
        pick = scores.masked_fill(~legal, -1e9).argmax(dim=1)
        obs_run = obs_run.clone()
        obs_run[idx2, pick] = torch.where(live, m2[idx2, pick, h2], obs_run[idx2, pick])
        bud_run = bud_run - c2[idx2, pick] * live

    keep = ((obs_run[:, :, None] < 0) | (obs_run[:, :, None] == m2)).all(dim=1)
    rewards = (keep.sum(dim=1) == 1).float()  # (2*B,)
    return m, cost, obs, budget, legal_t, top2, rewards.view(n_boards, 2)


def run_policy_iteration_stage(
    belief_net: BeliefNetwork,
    planner: nn.Module,
    optimizer: torch.optim.Optimizer,
    cont_planner: nn.Module | None,
    cont_mode: str,
    steps: int,
    boards_per_step: int,
    peak_lr: float,
    rng: torch.Generator,
    device: torch.device,
    all_depths: bool,
    rank_weight: float = 0.25,
) -> int:
    """Fit outcome-based Q(s,a) via paired continuation rollouts; returns total rollouts used."""
    planner.train()
    warm = max(1, round(steps * 0.08))
    rollouts = 0
    for step in range(1, steps + 1):
        u = max(0.0, (step - warm) / max(steps - warm, 1))
        lr = peak_lr * min(step / warm, 1.0) * (0.55 + 0.45 * math.cos(math.pi * u))
        optimizer.param_groups[0]["lr"] = lr

        m, cost, obs, budget, legal, top2, r_pair = sample_continuation_batch(
            belief_net, cont_planner, cont_mode, boards_per_step, rng, device, all_depths=all_depths
        )
        rollouts += boards_per_step * 2

        with torch.no_grad():
            rl, cl, cells = belief_net.forward_with_cells(m, obs)
            rp, cp = rl.sigmoid(), cl.softmax(dim=-1)

        logits = planner(m, obs, cells, rp, cp, cost, budget, legal)  # (B, K)
        q_pair = logits.gather(1, top2)  # (B, 2)
        bce = F.binary_cross_entropy_with_logits(q_pair, r_pair)

        # Paired preference signal whenever action 0 and action 1 yield different outcomes on same (s, h)
        diff = r_pair[:, 0] - r_pair[:, 1]  # +1 if a0 won, -1 if a1 won, 0 if tie
        has_diff = diff != 0
        if rank_weight > 0.0 and has_diff.any():
            margin = diff[has_diff] * (q_pair[has_diff, 0] - q_pair[has_diff, 1])
            rank_loss = F.softplus(-margin).mean()
            loss = bce + rank_weight * rank_loss
        else:
            loss = bce

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(planner.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    return rollouts


def run_rloo_stage(
    belief_net: BeliefNetwork,
    planner: nn.Module,
    optimizer: torch.optim.Optimizer,
    steps: int,
    n_boards: int,
    group_size: int,
    peak_lr: float,
    rng: torch.Generator,
    device: torch.device,
    mdev: torch.Tensor,
    cdev: torch.Tensor,
    entropy_coef: float = 0.0,
    temperature: float = 1.0,
    eval_every: int = 64,
):
    """On-policy RLOO policy-gradient stage; returns (best_state, best_dev, best_step, final_dev, metrics, rollouts)."""
    planner.train()
    best_dev = evaluate_policy(belief_net, planner, mdev, cdev, "actor", device)
    best_state = copy.deepcopy(planner.state_dict())
    best_step = 0
    warm = max(1, round(steps * 0.05))
    rollouts = 0
    last_zero_groups = 0.0
    last_ent = 0.0
    window = []

    for step in range(1, steps + 1):
        u = max(0.0, (step - warm) / max(steps - warm, 1))
        lr = peak_lr * min(step / warm, 1.0) * (0.55 + 0.45 * math.cos(math.pi * u))
        optimizer.param_groups[0]["lr"] = lr

        m, cost = sample_mixed_cost_boards(n_boards, rng)
        h = torch.randint(K, (n_boards,), generator=rng)
        mg = m.repeat_interleave(group_size, 0).to(device)
        cg = cost.repeat_interleave(group_size, 0).to(device)
        hg = h.repeat_interleave(group_size, 0).to(device)

        reward, logp, ent = simulate_episodes(
            belief_net, planner, mg, cg, hg, "sample", temperature=temperature
        )
        rollouts += n_boards * group_size
        r = reward.view(n_boards, group_size)
        adv = rloo_advantages(r).flatten()
        loss = -(adv.detach() * logp).mean()
        if entropy_coef > 0.0:
            loss = loss - entropy_coef * ent.mean()

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(planner.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()

        window.append(
            (
                float((adv.view(n_boards, group_size) == 0).all(dim=1).float().mean().item()),
                float(ent.detach().mean().item()),
            )
        )
        if step % eval_every == 0 or step == steps:
            last_zero_groups = sum(x[0] for x in window) / len(window)
            last_ent = sum(x[1] for x in window) / len(window)
            window.clear()
            dev = evaluate_policy(belief_net, planner, mdev, cdev, "actor", device)
            if dev > best_dev:
                best_dev = dev
                best_step = step
                best_state = copy.deepcopy(planner.state_dict())

    final_dev = evaluate_policy(belief_net, planner, mdev, cdev, "actor", device)
    return best_state, best_dev, best_step, final_dev, dict(zero_groups=last_zero_groups, entropy=last_ent), rollouts


def load_frozen_belief(base_dir: Path, sampling: str, seed: int, device: torch.device) -> BeliefNetwork:
    conf = json.loads((base_dir / "config.json").read_text(encoding="utf-8"))
    ckpt = torch.load(base_dir / f"axial-{sampling}-{seed}.pt", map_location="cpu", weights_only=True)
    net = BeliefNetwork("axial", conf["size"])
    net.load_state_dict(ckpt["model"])
    return net.to(device).eval().requires_grad_(False)


def run_arm_for_seed(
    arm: str,
    seed: int,
    base_dir: Path,
    sampling: str,
    device: torch.device,
    mdev: torch.Tensor,
    cdev: torch.Tensor,
    mood: torch.Tensor,
    cood: torch.Tensor,
    out_dir: Path,
) -> dict:
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(450000 + seed)
    belief_net = load_frozen_belief(base_dir, sampling, seed, device)

    sync_device(device)
    t0 = time.perf_counter()
    rollouts = 0

    if arm == "b0_plain_rloo":
        planner = MarginalPolicyHead(prior_scale=0.0).to(device)
        opt = torch.optim.AdamW(planner.parameters(), lr=0.0003, weight_decay=0.01)
        best_sd, best_dev, best_step, final_dev, diag, r_used = run_rloo_stage(
            belief_net, planner, opt, steps=512, n_boards=4, group_size=4,
            peak_lr=0.0003, rng=rng, device=device, mdev=mdev, cdev=cdev,
        )
        rollouts += r_used

    elif arm == "b0_prior8_rloo":
        planner = MarginalPolicyHead(prior_scale=8.0).to(device)
        opt = torch.optim.AdamW(planner.parameters(), lr=0.0003, weight_decay=0.01)
        best_sd, best_dev, best_step, final_dev, diag, r_used = run_rloo_stage(
            belief_net, planner, opt, steps=512, n_boards=4, group_size=4,
            peak_lr=0.0003, rng=rng, device=device, mdev=mdev, cdev=cdev,
        )
        rollouts += r_used

    elif arm == "b1_pair_t0":
        # Draft B1 design: PairwisePolicyHead, t=0 warm start + G=4 RLOO (matched 32K rollout budget)
        planner = PairwisePolicyHead(d_cell=belief_net.d).to(device)
        opt = torch.optim.AdamW(planner.parameters(), lr=0.001, weight_decay=0.01)
        rollouts += run_policy_iteration_stage(
            belief_net, planner, opt, cont_planner=None, cont_mode="learned_eig_cost",
            steps=384, boards_per_step=32, peak_lr=0.001, rng=rng, device=device,
            all_depths=False, rank_weight=0.0,
        )
        opt_rl = torch.optim.AdamW(planner.parameters(), lr=0.0002, weight_decay=0.01)
        best_sd, best_dev, best_step, final_dev, diag, r_used = run_rloo_stage(
            belief_net, planner, opt_rl, steps=512, n_boards=4, group_size=4,
            peak_lr=0.0002, rng=rng, device=device, mdev=mdev, cdev=cdev,
        )
        rollouts += r_used

    elif arm == "b1_axial_pi":
        # Upgraded B1: 2 Axial Planning Blocks + 2-Round All-Depth Policy Iteration + G=8 RLOO
        planner = AxialPlanner(d_cell=belief_net.d, d_plan=64, ff=128, n_blocks=2).to(device)
        opt = torch.optim.AdamW(planner.parameters(), lr=0.0012, weight_decay=0.01)

        # Round 1: Policy Evaluation & Improvement over frozen learned greedy (all depths t=0..3)
        rollouts += run_policy_iteration_stage(
            belief_net, planner, opt, cont_planner=None, cont_mode="learned_eig_cost",
            steps=256, boards_per_step=32, peak_lr=0.0012, rng=rng, device=device,
            all_depths=True, rank_weight=0.25,
        )
        pi1_dev = evaluate_policy(belief_net, planner, mdev, cdev, "actor", device)

        # Round 2: Iterated Policy Improvement over pi_1 (learns multi-step coordinated plans!)
        cont_pi1 = copy.deepcopy(planner).eval().requires_grad_(False)
        rollouts += run_policy_iteration_stage(
            belief_net, planner, opt, cont_planner=cont_pi1, cont_mode="actor",
            steps=256, boards_per_step=32, peak_lr=0.0005, rng=rng, device=device,
            all_depths=True, rank_weight=0.25,
        )
        pi2_dev = evaluate_policy(belief_net, planner, mdev, cdev, "actor", device)

        # Round 3: On-policy G=8 RLOO polishing with mild entropy bonus (no 8x prior freeze!)
        opt_rl = torch.optim.AdamW(planner.parameters(), lr=0.00015, weight_decay=0.01)
        best_sd, best_dev, best_step, final_dev, diag, r_used = run_rloo_stage(
            belief_net, planner, opt_rl, steps=128, n_boards=4, group_size=8,
            peak_lr=0.00015, rng=rng, device=device, mdev=mdev, cdev=cdev,
            entropy_coef=0.003, temperature=0.5, eval_every=32,
        )
        rollouts += r_used
        diag["pi1_dev"] = pi1_dev
        diag["pi2_dev"] = pi2_dev
    else:
        raise ValueError(f"Unknown arm: {arm}")

    sync_device(device)
    elapsed = time.perf_counter() - t0

    # Save best and evaluate on OOD XOR/Majority boards + 5-row Probe-B counterexample
    torch.save(best_sd, out_dir / f"{arm}-seed{seed}-best.pt")
    planner.load_state_dict(best_sd)
    ood_best = evaluate_policy(belief_net, planner, mood, cood, "actor", device)
    cheap_frac = evaluate_cheap_fraction(belief_net, planner, mdev, cdev, device)
    probe_b_avoid, probe_b_id = evaluate_probe_b_avoidance(belief_net, planner, device)

    row = dict(
        arm=arm,
        seed=seed,
        params=sum(p.numel() for p in planner.parameters()),
        rollouts=rollouts,
        train_sec=round(elapsed, 2),
        dev_best=round(best_dev, 5),
        dev_final=round(final_dev, 5),
        ood_bool_best=round(ood_best, 5),
        probe_b_avoid=round(probe_b_avoid, 4),
        probe_b_id=round(probe_b_id, 4),
        all_four_cheap=round(cheap_frac, 4),
        zero_groups=round(diag.get("zero_groups", 0.0), 4),
        pi1_dev=round(diag.get("pi1_dev", 0.0), 5),
        pi2_dev=round(diag.get("pi2_dev", 0.0), 5),
    )
    print(
        f"{arm:15s} s={seed} | dev {best_dev*100:5.2f}% (final {final_dev*100:5.2f}%) | "
        f"OOD-XOR/Maj {ood_best*100:5.2f}% | avoid-B {probe_b_avoid*100:5.1f}% | "
        f"cheap {cheap_frac*100:4.1f}% | {rollouts} eps | {elapsed:.1f}s",
        flush=True,
    )
    return row


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", default="results/phase_a_compare")
    p.add_argument("--sampling", choices=["natural", "twins"], default="natural")
    p.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    p.add_argument(
        "--arms",
        nargs="+",
        default=["b0_plain_rloo", "b0_prior8_rloo", "b1_pair_t0", "b1_axial_pi"],
    )
    p.add_argument("--dev", type=int, default=128)
    p.add_argument("--device", choices=["auto", "mps", "cuda", "cpu"], default="auto")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", default="results/phase_b")
    opt = p.parse_args(argv)

    torch.set_num_threads(opt.threads)
    device = device_for(opt.device)
    out_dir = Path(opt.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_dir = Path(opt.base)

    # Fixed 128 random mixed-cost dev boards (matches TinyScientist-Lab seed 1900333!)
    mdev, cdev = sample_mixed_cost_boards(opt.dev, torch.Generator().manual_seed(1900333))
    # Fixed 128 OOD Boolean XOR/Majority mixed-cost boards (unseen logic family!)
    _, ood_rules = generate_boolean_families()
    mood, cood = sample_boolean_boards(ood_rules, opt.dev, seed=2900333)

    def compute_refs(tables: torch.Tensor, costs: torch.Tensor, label: str) -> dict:
        dp = sum(exact_dp_optimum(x, y, budget=4) for x, y in zip(tables, costs)) / len(tables)
        cheap = []
        for table, cost in zip(tables, costs):
            bits = table[cost == 1].T
            cheap.append(((bits[:, None, :] == bits[None, :, :]).all(-1).sum(-1) == 1).float().mean().item())
        exact_g = evaluate_policy(None, None, tables, costs, "exact_eig", device)
        exact_gc = evaluate_policy(None, None, tables, costs, "exact_eig_cost", device)
        rand_s = evaluate_policy(None, None, tables, costs, "random", device)
        # Mean learned greedy across seeds
        l_gc = []
        for s in opt.seeds:
            net = load_frozen_belief(base_dir, opt.sampling, s, device)
            l_gc.append(evaluate_policy(net, None, tables, costs, "learned_eig_cost", device))
        refs = dict(
            suite=label,
            random=round(rand_s, 5),
            cheap_only=round(sum(cheap) / len(cheap), 5),
            exact_eig=round(exact_g, 5),
            exact_eig_cost=round(exact_gc, 5),
            learned_eig_cost=round(sum(l_gc) / len(l_gc), 5),
            exact_dp=round(dp, 5),
        )
        print(f"BASELINES [{label}]:", json.dumps(refs), flush=True)
        return refs

    dev_refs = compute_refs(mdev, cdev, "random_mixed_cost")
    ood_refs = compute_refs(mood, cood, "ood_xor_majority_mixed_cost")
    (out_dir / "baselines.json").write_text(
        json.dumps({"random_mixed_cost": dev_refs, "ood_xor_majority_mixed_cost": ood_refs}, indent=2),
        encoding="utf-8",
    )

    rows = []
    for arm in opt.arms:
        for seed in opt.seeds:
            row = run_arm_for_seed(arm, seed, base_dir, opt.sampling, device, mdev, cdev, mood, cood, out_dir)
            rows.append(row)
            with (out_dir / "scores.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(row.keys()))
                w.writeheader()
                w.writerows(rows)

    print("\n=== 3-SEED PHASE B SUMMARY ===")
    for arm in opt.arms:
        sub = [r for r in rows if r["arm"] == arm]
        d_mean = sum(r["dev_best"] for r in sub) / len(sub)
        o_mean = sum(r["ood_bool_best"] for r in sub) / len(sub)
        pb_mean = sum(r["probe_b_avoid"] for r in sub) / len(sub)
        delta_greedy = (d_mean - dev_refs["learned_eig_cost"]) * 100.0
        print(
            f"{arm:15s} | dev {d_mean*100:5.2f}% ({delta_greedy:+5.2f} pp vs greedy) | "
            f"OOD-XOR/Maj {o_mean*100:5.2f}% | avoid Probe-B {pb_mean*100:5.1f}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
