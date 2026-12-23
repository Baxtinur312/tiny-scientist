"""Phase C: Controlled 5-Arm Adaptive Curriculum & Direct Forgetting Measurement (RQ2).

Compares equal-budget curricula starting from the EXACT same solver & optimizer snapshot
across 5 paired seeds (11, 22, 33, 44, 55) with persistent AdamW state (zero resets):
  1. `uniform`       : 100% fresh uniform across 4 Boolean strata
  2. `challenger`    : 40% learning-progress-weighted strata + 60% fresh uniform
  3. `archive`       : 40% prioritized failure/staleness replay + 60% fresh uniform
  4. `random_replay` : 40% uniform random replay + 60% fresh uniform (isolates prioritization)
  5. `combined`      : 40% challenger + 40% prioritized archive + 20% fresh uniform

Directly measures forgetting on a fixed 64-board (512-episode) Retention Cohort every 32 updates,
and evaluates sealed Familiar & OOD XOR/Majority test splits strictly post-hoc.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import random
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from src.envs import K, device_for, exact_dp_optimum, sync_device
from src.models import AxialPlanner, BeliefNetwork
from src.splits import STRATUM_NAMES, DisjointBooleanSuite
from src.train_belief import train_seed as train_belief_seed
from src.train_planner import (
    evaluate_policy,
    load_frozen_belief,
    score_actions,
    simulate_episodes,
)


@dataclass
class ArchiveEntry:
    m: torch.Tensor
    cost: torch.Tensor
    stratum: int
    last_fail_rate: float
    last_visit_step: int


class FailureArchive:
    """Bounded historical board reservoir with PLR-style failure + staleness prioritization."""

    def __init__(self, max_size: int = 2048):
        self.max_size = max_size
        self.entries: list[ArchiveEntry] = []

    def __len__(self) -> int:
        return len(self.entries)

    def add(self, m: torch.Tensor, cost: torch.Tensor, stratum: int, fail_rate: float, step: int, py_rng: random.Random) -> None:
        entry = ArchiveEntry(m.cpu().clone(), cost.cpu().clone(), stratum, float(fail_rate), step)
        if len(self.entries) < self.max_size:
            self.entries.append(entry)
        else:
            idx = py_rng.randrange(self.max_size)
            self.entries[idx] = entry

    def sample(self, n: int, step: int, prioritized: bool, py_rng: random.Random) -> list[tuple[int, ArchiveEntry]]:
        if not self.entries:
            return []
        if not prioritized:
            idxs = [py_rng.randrange(len(self.entries)) for _ in range(n)]
        else:
            weights = [
                0.05 + e.last_fail_rate + 0.25 * min(1.0, (step - e.last_visit_step) / 64.0)
                for e in self.entries
            ]
            idxs = py_rng.choices(range(len(self.entries)), weights=weights, k=n)
        return [(i, self.entries[i]) for i in idxs]


class LearningProgressChallenger:
    """Tracks per-stratum on-policy learning progress (no DP oracle)."""

    def __init__(self, n_strata: int = 4, window: int = 32):
        self.n_strata = n_strata
        self.window = window
        self.history: list[deque[float]] = [deque(maxlen=2 * window) for _ in range(n_strata)]
        self.weights: list[float] = [1.0 / n_strata] * n_strata

    def record(self, stratum: int, success: float) -> None:
        self.history[stratum].append(float(success))

    def refresh(self) -> list[float]:
        raw = []
        for s in range(self.n_strata):
            h = list(self.history[s])
            if len(h) < self.window * 2:
                raw.append(0.25)
            else:
                prev_mean = sum(h[: self.window]) / self.window
                curr_mean = sum(h[self.window :]) / self.window
                lp = max(0.0, curr_mean - prev_mean)
                # Blend positive learning progress with residual learnable error (floor 0.05)
                err = max(0.0, 1.0 - curr_mean)
                raw.append(0.05 + 2.0 * lp + 0.15 * err)
        total = sum(raw)
        self.weights = [w / total for w in raw]
        return list(self.weights)

    def sample_stratum(self, py_rng: random.Random) -> int:
        return py_rng.choices(range(self.n_strata), weights=self.weights, k=1)[0]


@torch.no_grad()
def evaluate_episode_vector(
    belief_net: BeliefNetwork,
    planner: nn.Module,
    tables: torch.Tensor,
    costs: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Return boolean vector (N*8,) of whether each (board, secret) episode is uniquely solved."""
    planner.eval()
    solved = []
    for m, c in zip(tables.split(16), costs.split(16)):
        h = torch.arange(K).repeat(len(m)).to(device)
        r = simulate_episodes(
            belief_net,
            planner,
            m.repeat_interleave(K, 0).to(device),
            c.repeat_interleave(K, 0).to(device),
            h,
            "actor",
        )[0]
        solved.append((r > 0.5).cpu())
    planner.train()
    return torch.cat(solved)


@torch.no_grad()
def rollout_paired_batch(
    belief_net: BeliefNetwork,
    planner: nn.Module,
    m: torch.Tensor,
    cost: torch.Tensor,
    rng: torch.Generator,
    device: torch.device,
):
    """Branching-depth (t in {0, 1, 2}) paired continuation-outcome rollout on supplied boards (zero DP oracle)."""
    n_boards = len(m)
    h = torch.randint(K, (n_boards,), generator=rng).to(device)
    m, cost = m.to(device), cost.to(device)
    planner_eval = copy.deepcopy(planner).eval().requires_grad_(False)

    budget = m.new_full((n_boards,), 4)
    obs = m.new_full((n_boards, K), -1)
    idx = torch.arange(n_boards, device=device)

    target_depth = torch.randint(0, 4, (n_boards,), generator=rng).to(device)
    for step in range(3):
        legal = (obs < 0) & (cost <= budget[:, None])
        step_live = (target_depth > step) & (legal.sum(dim=1) >= 2)
        if not step_live.any():
            break
        scores = score_actions(belief_net, planner_eval, m, obs, cost, budget, legal, "actor")
        pick = scores.masked_fill(~legal, -1e9).argmax(dim=1)
        nb = budget - cost[idx, pick] * step_live
        no = obs.clone()
        no[idx, pick] = torch.where(step_live, m[idx, pick, h], obs[idx, pick])
        nl = (no < 0) & (cost <= nb[:, None])
        commit = step_live & (nl.sum(dim=1) >= 2)
        obs = torch.where(commit[:, None], no, obs)
        budget = torch.where(commit, nb, budget)

    legal_t = (obs < 0) & (cost <= budget[:, None])
    u = torch.rand(n_boards, K, generator=rng).to(device).masked_fill(~legal_t, -1.0)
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

    for _ in range(3):
        legal = (obs_run < 0) & (c2 <= bud_run[:, None])
        live = legal.any(dim=1)
        if not live.any():
            break
        scores = score_actions(belief_net, planner_eval, m2, obs_run, c2, bud_run, legal, "actor")
        pick = scores.masked_fill(~legal, -1e9).argmax(dim=1)
        obs_run = obs_run.clone()
        obs_run[idx2, pick] = torch.where(live, m2[idx2, pick, h2], obs_run[idx2, pick])
        bud_run = bud_run - c2[idx2, pick] * live

    keep = ((obs_run[:, :, None] < 0) | (obs_run[:, :, None] == m2)).all(dim=1)
    r_pair = (keep.sum(dim=1) == 1).float().view(n_boards, 2)
    return m, cost, obs, budget, legal_t, top2, r_pair


def planner_step_on_boards(
    belief_net: BeliefNetwork,
    planner: nn.Module,
    optimizer: torch.optim.Optimizer,
    m: torch.Tensor,
    cost: torch.Tensor,
    rng: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    """Run one paired all-depth outcome update on `m, cost`; returns per-board success mean."""
    m_d, c_d, obs, budget, legal, top2, r_pair = rollout_paired_batch(
        belief_net, planner, m, cost, rng, device
    )
    with torch.no_grad():
        rl, cl, cells = belief_net.forward_with_cells(m_d, obs)
        rp, cp = rl.sigmoid(), cl.softmax(dim=-1)

    logits = planner(m_d, obs, cells, rp, cp, c_d, budget, legal)
    q_pair = logits.gather(1, top2)
    loss = F.binary_cross_entropy_with_logits(q_pair, r_pair)
    diff = r_pair[:, 0] - r_pair[:, 1]
    has_diff = diff != 0
    if has_diff.any():
        loss = loss + 0.25 * F.softplus(-diff[has_diff] * (q_pair[has_diff, 0] - q_pair[has_diff, 1])).mean()

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(planner.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return r_pair.mean(dim=1).detach().cpu()


def ensure_belief_checkpoint(base_dir: Path, seed: int, device: torch.device) -> BeliefNetwork:
    ckpt_path = base_dir / f"axial-natural-{seed}.pt"
    if not ckpt_path.exists():
        # Train missing Phase A seed (e.g., seeds 44, 55) with identical config
        class _Opt:
            size = "small"
            steps = 384
            batch = 16
            dev = 1024
            every = 128
            lr = 0.0003
            aux = 0.25
            out = str(base_dir)
            save = True
            resume = False
            transfer = False

        base_dir.mkdir(parents=True, exist_ok=True)
        if not (base_dir / "config.json").exists():
            (base_dir / "config.json").write_text(json.dumps({"size": "small", "steps": 384}), encoding="utf-8")
        train_belief_seed(_Opt(), device, "axial", "natural", seed)
    return load_frozen_belief(base_dir, "natural", seed, device)


def build_initial_solver(
    belief_net: BeliefNetwork,
    suite: DisjointBooleanSuite,
    seed: int,
    device: torch.device,
    warmup_steps: int = 24,
) -> tuple[AxialPlanner, dict]:
    """Create a shared early-stage solver checkpoint with ~12-15 pp learnable headroom."""
    torch.manual_seed(seed + 1000)
    planner = AxialPlanner(d_cell=belief_net.d, d_plan=64, ff=128, n_blocks=2).to(device)
    opt = torch.optim.AdamW(planner.parameters(), lr=0.001, weight_decay=0.01)
    py_rng = random.Random(seed + 2000)
    t_rng = torch.Generator().manual_seed(seed + 3000)
    for _ in range(warmup_steps):
        ms, cs = [], []
        for _ in range(16):
            s_id = py_rng.randrange(4)
            m, c = suite.sample_train_board(s_id, py_rng)
            ms.append(m)
            cs.append(c)
        planner_step_on_boards(belief_net, planner, opt, torch.stack(ms), torch.stack(cs), t_rng, device)
    return planner, copy.deepcopy(opt.state_dict())


ARM_MIXES = {
    "uniform":       (1.0, 0.0, 0.0, False),  # (fresh, challenger, replay, prioritized)
    "challenger":    (0.6, 0.4, 0.0, False),
    "archive":       (0.6, 0.0, 0.4, True),
    "random_replay": (0.6, 0.0, 0.4, False),
    "combined":      (0.2, 0.4, 0.4, True),
}


def run_curriculum_arm(
    arm: str,
    seed: int,
    belief_net: BeliefNetwork,
    init_state: dict,
    init_opt_state: dict,
    suite: DisjointBooleanSuite,
    device: torch.device,
    steps: int = 192,
    boards_per_step: int = 16,
    peak_lr: float = 0.0008,
) -> dict:
    p_fresh, p_chal, p_rep, prioritized = ARM_MIXES[arm]
    planner = AxialPlanner(d_cell=belief_net.d, d_plan=64, ff=128, n_blocks=2).to(device)
    planner.load_state_dict(copy.deepcopy(init_state))
    opt = torch.optim.AdamW(planner.parameters(), lr=peak_lr, weight_decay=0.01)
    opt.load_state_dict(copy.deepcopy(init_opt_state))

    # Paired random streams: common board RNG + separate curriculum selector RNG
    board_rng = random.Random(70000 + seed)
    curric_rng = random.Random(80000 + seed)
    t_rng = torch.Generator().manual_seed(90000 + seed)

    archive = FailureArchive(max_size=2048)
    challenger = LearningProgressChallenger(n_strata=4, window=24)

    init_dev = evaluate_policy(belief_net, planner, suite.dev_m, suite.dev_c, "actor", device)
    best_dev = init_dev
    best_state = copy.deepcopy(planner.state_dict())

    # Direct forgetting tracking on fixed Retention Cohort
    ret_vec = evaluate_episode_vector(belief_net, planner, suite.ret_m, suite.ret_c, device)
    solved_ever = ret_vec.clone()
    ever_forgotten = torch.zeros_like(ret_vec)
    max_forgetting_rate = 0.0
    final_forgetting_rate = 0.0
    final_recovery_rate = 0.0

    sync_device(device)
    t0 = time.perf_counter()
    rollouts = 0

    for step in range(1, steps + 1):
        # Persistent cosine LR decay (zero Adam resets!)
        lr = peak_lr * (0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * step / steps)))
        opt.param_groups[0]["lr"] = lr

        if step % 16 == 0:
            challenger.refresh()

        ms, cs, strata, replay_refs = [], [], [], []
        for _ in range(boards_per_step):
            u = curric_rng.random()
            if u < p_rep and len(archive) >= 16:
                idx_a, entry = archive.sample(1, step, prioritized=prioritized, py_rng=curric_rng)[0]
                ms.append(entry.m)
                cs.append(entry.cost)
                strata.append(entry.stratum)
                replay_refs.append(idx_a)
            elif u < p_rep + p_chal:
                s_id = challenger.sample_stratum(curric_rng)
                m, c = suite.sample_train_board(s_id, board_rng)
                ms.append(m)
                cs.append(c)
                strata.append(s_id)
                replay_refs.append(-1)
            else:
                s_id = curric_rng.randrange(4)
                m, c = suite.sample_train_board(s_id, board_rng)
                ms.append(m)
                cs.append(c)
                strata.append(s_id)
                replay_refs.append(-1)

        succ = planner_step_on_boards(belief_net, planner, opt, torch.stack(ms), torch.stack(cs), t_rng, device)
        rollouts += boards_per_step * 2

        for j in range(boards_per_step):
            sc = float(succ[j].item())
            fail = 1.0 - sc
            challenger.record(strata[j], sc)
            if replay_refs[j] >= 0:
                archive.entries[replay_refs[j]].last_fail_rate = fail
                archive.entries[replay_refs[j]].last_visit_step = step
            else:
                archive.add(ms[j], cs[j], strata[j], fail, step, curric_rng)

        if step % 32 == 0 or step == steps:
            dev = evaluate_policy(belief_net, planner, suite.dev_m, suite.dev_c, "actor", device)
            if dev > best_dev:
                best_dev = dev
                best_state = copy.deepcopy(planner.state_dict())

            cur_ret = evaluate_episode_vector(belief_net, planner, suite.ret_m, suite.ret_c, device)
            lost_now = solved_ever & (~cur_ret)
            ever_forgotten |= lost_now
            f_rate = float(lost_now.sum().item()) / max(int(solved_ever.sum().item()), 1)
            max_forgetting_rate = max(max_forgetting_rate, f_rate)
            solved_ever |= cur_ret
            if step == steps:
                final_forgetting_rate = f_rate
                recovered = ever_forgotten & cur_ret
                final_recovery_rate = float(recovered.sum().item()) / max(int(ever_forgotten.sum().item()), 1)

    sync_device(device)
    elapsed = time.perf_counter() - t0
    final_dev = evaluate_policy(belief_net, planner, suite.dev_m, suite.dev_c, "actor", device)

    # Evaluate sealed splits strictly ONCE after training finishes
    planner.load_state_dict(best_state)
    sealed_fam = evaluate_policy(belief_net, planner, suite.sealed_fam_m, suite.sealed_fam_c, "actor", device)
    sealed_ood = evaluate_policy(belief_net, planner, suite.sealed_ood_m, suite.sealed_ood_c, "actor", device)

    row = dict(
        arm=arm,
        seed=seed,
        rollouts=rollouts,
        train_sec=round(elapsed, 2),
        init_dev=round(init_dev, 5),
        dev_best=round(best_dev, 5),
        dev_final=round(final_dev, 5),
        sealed_familiar=round(sealed_fam, 5),
        sealed_ood_xor_maj=round(sealed_ood, 5),
        max_forgetting=round(max_forgetting_rate, 4),
        final_forgetting=round(final_forgetting_rate, 4),
        recovery_rate=round(final_recovery_rate, 4),
    )
    print(
        f"C | {arm:13s} s={seed} | init {init_dev*100:5.2f}% -> best {best_dev*100:5.2f}% (final {final_dev*100:5.2f}%) | "
        f"sealed fam {sealed_fam*100:5.2f}% / OOD {sealed_ood*100:5.2f}% | forget {final_forgetting_rate*100:4.1f}% | {elapsed:.1f}s",
        flush=True,
    )
    return row


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", default="results/phase_a_compare")
    p.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33, 44, 55])
    p.add_argument("--steps", type=int, default=192)
    p.add_argument("--device", choices=["auto", "mps", "cuda", "cpu"], default="auto")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", default="results/phase_c")
    opt = p.parse_args(argv)

    torch.set_num_threads(opt.threads)
    device = device_for(opt.device)
    out_dir = Path(opt.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_dir = Path(opt.base)

    suite = DisjointBooleanSuite(seed=20261223)
    manifest = suite.save_manifest(out_dir / "split_manifest.json")
    print("Split manifest:", json.dumps(manifest), flush=True)

    # Exact greedy & DP baselines on dev + sealed splits
    def eval_suite_refs(m, c):
        dp = sum(exact_dp_optimum(x, y, budget=4) for x, y in zip(m, c)) / len(m)
        eg = evaluate_policy(None, None, m, c, "exact_eig_cost", device)
        return dict(exact_eig_cost=round(eg, 5), exact_dp=round(dp, 5))

    refs = {
        "dev": eval_suite_refs(suite.dev_m, suite.dev_c),
        "sealed_familiar": eval_suite_refs(suite.sealed_fam_m, suite.sealed_fam_c),
        "sealed_ood_xor_maj": eval_suite_refs(suite.sealed_ood_m, suite.sealed_ood_c),
    }
    (out_dir / "baselines.json").write_text(json.dumps(refs, indent=2), encoding="utf-8")
    print("Phase C baselines:", json.dumps(refs), flush=True)

    rows = []
    for seed in opt.seeds:
        belief_net = ensure_belief_checkpoint(base_dir, seed, device)
        init_planner, init_opt_sd = build_initial_solver(belief_net, suite, seed, device)
        init_sd = copy.deepcopy(init_planner.state_dict())
        for arm in ARM_MIXES:
            row = run_curriculum_arm(
                arm, seed, belief_net, init_sd, init_opt_sd, suite, device, steps=opt.steps
            )
            rows.append(row)
            with (out_dir / "scores.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(row.keys()))
                w.writeheader()
                w.writerows(rows)

    print("\n=== 5-SEED PHASE C SUMMARY ===")
    for arm in ARM_MIXES:
        sub = [r for r in rows if r["arm"] == arm]
        print(
            f"{arm:13s} | dev {100*sum(r['dev_best'] for r in sub)/len(sub):5.2f}% | "
            f"sealed fam {100*sum(r['sealed_familiar'] for r in sub)/len(sub):5.2f}% | "
            f"sealed OOD {100*sum(r['sealed_ood_xor_maj'] for r in sub)/len(sub):5.2f}% | "
            f"forget {100*sum(r['final_forgetting'] for r in sub)/len(sub):4.1f}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
