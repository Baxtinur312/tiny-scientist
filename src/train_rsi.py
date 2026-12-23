"""Phase D-E: Bounded Recursive Self-Improvement (RSI) Controller & Transfer Experiments.

Separates Solver S (`AxialPlanner`) from a compact 10-parameter telemetry-conditioned
Curriculum Controller C (`6` per-stratum/bank telemetry weights + `4` replay weights).

Runs two strict, zero-confound independent tests (with Common Random Numbers & 95% CIs):
  1. Teacher Transfer:   D_teacher   = F(C2) - F(C0)  on independent reset solvers
     (compared against Uniform, Non-Recursive matched-budget C_nonrec, and Memory-Reset controls)
  2. Recursive Transfer: D_recursive = F(Child trained by C1) - F(Child trained by C0)
     from IDENTICAL fresh child controller initializations (eliminating weight inheritance).

Strict rule: Exact DP and sealed evaluation splits are NEVER accessed by any controller.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from src.envs import device_for, sync_device
from src.models import AxialPlanner, BeliefNetwork
from src.splits import DisjointBooleanSuite
from src.train_curriculum import (
    FailureArchive,
    ensure_belief_checkpoint,
    planner_step_on_boards,
)
from src.train_planner import evaluate_policy


@dataclass
class ControllerParams:
    """Compact 10-parameter contextual curriculum controller (6 stratum + 4 replay weights)."""

    w_stratum: list[float]  # [recent_succ, progress, freq, staleness, uncertainty, budget_rem]
    w_replay: list[float]   # [global_fail, archive_fill, mean_staleness, budget_rem]

    @classmethod
    def neutral(cls) -> "ControllerParams":
        return cls(w_stratum=[0.0] * 6, w_replay=[0.0] * 4)

    @classmethod
    def random_fresh(cls, rng: random.Random, scale: float = 0.25) -> "ControllerParams":
        return cls(
            w_stratum=[rng.gauss(0.0, scale) for _ in range(6)],
            w_replay=[rng.gauss(0.0, scale) for _ in range(4)],
        )

    def to_vec(self) -> list[float]:
        return list(self.w_stratum) + list(self.w_replay)

    @classmethod
    def from_vec(cls, vec: list[float]) -> "ControllerParams":
        return cls(w_stratum=list(vec[:6]), w_replay=list(vec[6:10]))

    def score_options(self, feature_rows: list[list[float]]) -> list[float]:
        """Return softmax probabilities over options (strata or teaching banks)."""
        logits = [
            sum(w * f for w, f in zip(self.w_stratum, row))
            for row in feature_rows
        ]
        m = max(logits)
        exps = [math.exp(max(-15.0, min(15.0, z - m))) for z in logits]
        s = sum(exps)
        return [e / s for e in exps]

    def replay_prob(self, global_feats: list[float]) -> float:
        z = sum(w * f for w, f in zip(self.w_replay, global_feats))
        z = max(-10.0, min(10.0, z))
        return 0.55 / (1.0 + math.exp(-z))


def build_telemetry_features(
    recent_succ: list[float],
    prev_succ: list[float],
    visits: list[int],
    last_visit: list[int],
    step: int,
    total_steps: int,
) -> list[list[float]]:
    """Compute the 6 standardized telemetry features per stratum or bank."""
    total_v = max(sum(visits), 1)
    budget_rem = max(0.0, (total_steps - step) / max(total_steps, 1))
    rows = []
    for j in range(len(recent_succ)):
        p = recent_succ[j]
        prog = p - prev_succ[j]
        freq = visits[j] / total_v
        stale = min(1.0, (step - last_visit[j]) / max(total_steps * 0.5, 1.0))
        unc = 4.0 * p * (1.0 - p)
        rows.append([p, prog, freq, stale, unc, budget_rem])
    return rows


def build_bank_solver_snapshot(
    belief_net: BeliefNetwork,
    suite: DisjointBooleanSuite,
    missing_stratum: int,
    seed: int,
    device: torch.device,
    warmup_steps: int = 16,
) -> tuple[dict, dict]:
    """Create an under-exposed solver snapshot for Bank `missing_stratum` (0..3)."""
    torch.manual_seed(seed)
    planner = AxialPlanner(d_cell=belief_net.d, d_plan=64, ff=128, n_blocks=2).to(device)
    opt = torch.optim.AdamW(planner.parameters(), lr=0.001, weight_decay=0.01)
    py_rng = random.Random(seed + 111)
    t_rng = torch.Generator().manual_seed(seed + 222)
    allowed = [s for s in range(4) if s != missing_stratum]
    for _ in range(warmup_steps):
        ms, cs = [], []
        for _ in range(12):
            s_id = py_rng.choice(allowed)
            m, c = suite.sample_train_board(s_id, py_rng)
            ms.append(m)
            cs.append(c)
        planner_step_on_boards(belief_net, planner, opt, torch.stack(ms), torch.stack(cs), t_rng, device)
    return copy.deepcopy(planner.state_dict()), copy.deepcopy(opt.state_dict())


def teach_solver_episode(
    controller: ControllerParams | None,
    belief_net: BeliefNetwork,
    init_solver_sd: dict,
    init_opt_sd: dict,
    suite: DisjointBooleanSuite,
    assess_m: torch.Tensor,
    assess_c: torch.Tensor,
    episode_seed: int,
    device: torch.device,
    blocks: int = 4,
    updates_per_block: int = 10,
    boards_per_update: int = 12,
    initial_archive: FailureArchive | None = None,
) -> tuple[float, float, float, int, FailureArchive]:
    """Run one finite-budget teaching episode under `controller` (or uniform if None).

    Returns (score_before, score_after, gain, rollouts_used, final_archive).
    """
    planner = AxialPlanner(d_cell=belief_net.d, d_plan=64, ff=128, n_blocks=2).to(device)
    planner.load_state_dict(copy.deepcopy(init_solver_sd))
    opt = torch.optim.AdamW(planner.parameters(), lr=0.0008, weight_decay=0.01)
    opt.load_state_dict(copy.deepcopy(init_opt_sd))

    score_before = evaluate_policy(belief_net, planner, assess_m, assess_c, "actor", device)

    board_rng = random.Random(episode_seed + 1000)
    sel_rng = random.Random(episode_seed + 2000)
    t_rng = torch.Generator().manual_seed(episode_seed + 3000)

    archive = copy.deepcopy(initial_archive) if initial_archive is not None else FailureArchive(max_size=512)
    recent_succ = [0.5] * 4
    prev_succ = [0.5] * 4
    visits = [0] * 4
    last_visit = [0] * 4
    total_updates = blocks * updates_per_block
    rollouts = 0
    global_step = 0

    for blk in range(blocks):
        if controller is None:
            stratum_probs = [0.25] * 4
            rep_prob = 0.0
        else:
            feats = build_telemetry_features(recent_succ, prev_succ, visits, last_visit, blk, blocks)
            stratum_probs = controller.score_options(feats)
            mean_fail = 1.0 - sum(recent_succ) / 4.0
            arch_fill = min(1.0, len(archive) / 128.0)
            mean_stale = sum(row[3] for row in feats) / 4.0
            budget_rem = (blocks - blk) / blocks
            rep_prob = controller.replay_prob([mean_fail, arch_fill, mean_stale, budget_rem])

        blk_succ_sum = [0.0] * 4
        blk_succ_cnt = [0] * 4

        for _ in range(updates_per_block):
            global_step += 1
            lr = 0.0008 * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * global_step / total_updates)))
            opt.param_groups[0]["lr"] = lr

            ms, cs, strata, rep_refs = [], [], [], []
            for _ in range(boards_per_update):
                if len(archive) >= 12 and sel_rng.random() < rep_prob:
                    idx_a, entry = archive.sample(1, global_step, prioritized=True, py_rng=sel_rng)[0]
                    ms.append(entry.m)
                    cs.append(entry.cost)
                    strata.append(entry.stratum)
                    rep_refs.append(idx_a)
                else:
                    # 80% controller stratum selection + 20% uniform exploration floor
                    if sel_rng.random() < 0.80:
                        s_id = sel_rng.choices(range(4), weights=stratum_probs, k=1)[0]
                    else:
                        s_id = sel_rng.randrange(4)
                    m, c = suite.sample_train_board(s_id, board_rng)
                    ms.append(m)
                    cs.append(c)
                    strata.append(s_id)
                    rep_refs.append(-1)

            succ = planner_step_on_boards(belief_net, planner, opt, torch.stack(ms), torch.stack(cs), t_rng, device)
            rollouts += boards_per_update * 2

            for j in range(boards_per_update):
                sc = float(succ[j].item())
                s_id = strata[j]
                blk_succ_sum[s_id] += sc
                blk_succ_cnt[s_id] += 1
                if rep_refs[j] >= 0:
                    archive.entries[rep_refs[j]].last_fail_rate = 1.0 - sc
                    archive.entries[rep_refs[j]].last_visit_step = global_step
                else:
                    archive.add(ms[j], cs[j], s_id, 1.0 - sc, global_step, sel_rng)

        for s_id in range(4):
            if blk_succ_cnt[s_id] > 0:
                prev_succ[s_id] = recent_succ[s_id]
                recent_succ[s_id] = blk_succ_sum[s_id] / blk_succ_cnt[s_id]
                visits[s_id] += 1
                last_visit[s_id] = blk + 1

    score_after = evaluate_policy(belief_net, planner, assess_m, assess_c, "actor", device)
    return score_before, score_after, score_after - score_before, rollouts, archive


def meta_train_controller(
    init_ctrl: ControllerParams,
    parent_ctrl: ControllerParams | None,
    belief_net: BeliefNetwork,
    bank_snapshots: list[list[tuple[dict, dict]]],
    suite: DisjointBooleanSuite,
    device: torch.device,
    meta_steps: int,
    seed: int,
    sigma: float = 0.35,
    lr: float = 0.45,
    bank_schedule_override: list[int] | None = None,
) -> tuple[ControllerParams, list[int], int]:
    """Train a child controller for `meta_steps` antithetic CRN-ES updates.

    - If `parent_ctrl` is None: selects Teaching Problem Banks uniformly (nonrecursive).
    - If `parent_ctrl` is provided: frozen parent chooses Teaching Problem Banks dynamically
      from bank-level telemetry (recursive causal path C_parent -> C_child).
    - If `bank_schedule_override` is provided: replays a fixed/shuffled bank sequence.
    """
    theta = init_ctrl.to_vec()
    # Decoupled RNG streams: bank selection draws never perturb ES Gaussian noise `eps`
    # across adaptive, nonrecursive, and shuffled controls for equal seeds.
    bank_rng = random.Random(seed * 2 + 1)
    pert_rng = random.Random(seed * 2 + 2)
    chosen_banks: list[int] = []
    total_rollouts = 0

    bank_recent = [0.5] * 4
    bank_prev = [0.5] * 4
    bank_visits = [0] * 4
    bank_last = [0] * 4

    for step in range(meta_steps):
        if bank_schedule_override is not None:
            bank_id = bank_schedule_override[step % len(bank_schedule_override)]
        elif parent_ctrl is None:
            bank_id = step % 4
        else:
            b_feats = build_telemetry_features(bank_recent, bank_prev, bank_visits, bank_last, step, meta_steps)
            b_probs = parent_ctrl.score_options(b_feats)
            bank_id = bank_rng.choices(range(4), weights=b_probs, k=1)[0]
        chosen_banks.append(bank_id)

        snap_sd, snap_opt = bank_snapshots[bank_id][step % len(bank_snapshots[bank_id])]
        eps = [pert_rng.gauss(0.0, 1.0) for _ in range(len(theta))]
        c_plus = ControllerParams.from_vec([t + sigma * e for t, e in zip(theta, eps)])
        c_minus = ControllerParams.from_vec([t - sigma * e for t, e in zip(theta, eps)])

        # Common Random Numbers: identical episode seed for +eps and -eps!
        ep_seed = seed * 100 + step
        _, _, g_plus, r_p, _ = teach_solver_episode(
            c_plus, belief_net, snap_sd, snap_opt, suite,
            suite.ctrl_assess_m, suite.ctrl_assess_c, ep_seed, device,
        )
        _, _, g_minus, r_m, _ = teach_solver_episode(
            c_minus, belief_net, snap_sd, snap_opt, suite,
            suite.ctrl_assess_m, suite.ctrl_assess_c, ep_seed, device,
        )
        total_rollouts += r_p + r_m

        # Clipped antithetic gradient step
        diff = max(-0.20, min(0.20, g_plus - g_minus))
        step_scale = lr * (diff / (2.0 * sigma))
        theta = [max(-3.0, min(3.0, t + step_scale * e)) for t, e in zip(theta, eps)]

        # Update bank telemetry using normalized teaching gain (mapped into [0, 1])
        mean_g = 0.5 + 2.0 * (0.5 * (g_plus + g_minus))
        bank_prev[bank_id] = bank_recent[bank_id]
        bank_recent[bank_id] = max(0.0, min(1.0, mean_g))
        bank_visits[bank_id] += 1
        bank_last[bank_id] = step + 1

    return ControllerParams.from_vec(theta), chosen_banks, total_rollouts


def paired_bootstrap_ci(diffs: list[float], n_boot: int = 2000, seed: int = 777) -> tuple[float, float, float]:
    """Return (mean, ci_low_95, ci_high_95) via paired bootstrap resampling."""
    rng = random.Random(seed)
    n = len(diffs)
    mean_val = sum(diffs) / n
    samples = []
    for _ in range(n_boot):
        draw = [diffs[rng.randrange(n)] for _ in range(n)]
        samples.append(sum(draw) / n)
    samples.sort()
    return mean_val, samples[int(0.025 * n_boot)], samples[int(0.975 * n_boot)]


def evaluate_controller_transfer(
    controller: ControllerParams | None,
    belief_net: BeliefNetwork,
    eval_solvers: list[tuple[dict, dict]],
    suite: DisjointBooleanSuite,
    device: torch.device,
    eval_seed_base: int,
    memory_mode: str = "reset",
    shared_archive: FailureArchive | None = None,
) -> tuple[list[float], float]:
    """Evaluate a frozen controller on independent freshly reset solvers."""
    gains = []
    private_arch: FailureArchive | None = None
    for idx, (sd, opt_sd) in enumerate(eval_solvers):
        init_arch = None
        if memory_mode == "shared":
            init_arch = shared_archive
        elif memory_mode == "private":
            init_arch = private_arch
        _, _, gain, _, out_arch = teach_solver_episode(
            controller,
            belief_net,
            sd,
            opt_sd,
            suite,
            suite.ctrl_transfer_m,
            suite.ctrl_transfer_c,
            eval_seed_base + idx * 17,
            device,
            initial_archive=init_arch,
        )
        if memory_mode == "private":
            private_arch = out_arch
        gains.append(gain)
    return gains, sum(gains) / len(gains)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", default="results/phase_a_compare")
    p.add_argument("--meta-steps", type=int, default=8)
    p.add_argument("--n-eval-solvers", type=int, default=8)
    p.add_argument("--n-child-starts", type=int, default=4)
    p.add_argument("--device", choices=["auto", "mps", "cuda", "cpu"], default="auto")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", default="results/phase_de_rsi")
    opt = p.parse_args(argv)

    torch.set_num_threads(opt.threads)
    device = device_for(opt.device)
    out_dir = Path(opt.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    suite = DisjointBooleanSuite(seed=20261223)
    belief_net = ensure_belief_checkpoint(Path(opt.base), seed=11, device=device)

    # Build 4 Training Teaching-Problem Banks (2 snapshots per bank)
    print("Building 4 training Teaching Problem Banks + independent evaluation solvers...", flush=True)
    train_banks = [
        [build_bank_solver_snapshot(belief_net, suite, missing_stratum=b, seed=5000 + b * 10 + i, device=device) for i in range(2)]
        for b in range(4)
    ]
    # Completely separate independent solver snapshots for frozen transfer tests
    eval_solvers = [
        build_bank_solver_snapshot(belief_net, suite, missing_stratum=i % 4, seed=6000 + i * 13, device=device)
        for i in range(opt.n_eval_solvers)
    ]
    # Separate bank of reset solvers for Test 2 (Recursive Transfer)
    rec_eval_solvers = [
        build_bank_solver_snapshot(belief_net, suite, missing_stratum=i % 4, seed=7000 + i * 19, device=device)
        for i in range(opt.n_eval_solvers)
    ]

    # --- Phase D: Train C0 (uniform banks) ---
    print("Training C0 (initial teacher)...", flush=True)
    c0, c0_banks, r_c0 = meta_train_controller(
        ControllerParams.neutral(), None, belief_net, train_banks, suite, device,
        meta_steps=opt.meta_steps, seed=101,
    )

    # --- Phase E: Recursive lineage C0 -> C1 -> C2 vs matched nonrecursive & shuffled controls ---
    print("Training C1 (parent=C0), C2 (parent=C1), C_nonrec (uniform), C_shuffled...", flush=True)
    c1, c1_banks, r_c1 = meta_train_controller(
        c0, c0, belief_net, train_banks, suite, device, meta_steps=opt.meta_steps, seed=202,
    )
    c2, c2_banks, r_c2 = meta_train_controller(
        c1, c1, belief_net, train_banks, suite, device, meta_steps=opt.meta_steps, seed=303,
    )
    # Matched-budget non-recursive control: same starting C0, 2 * meta_steps with uniform banks
    c_nonrec, _, r_nonrec = meta_train_controller(
        c0, None, belief_net, train_banks, suite, device, meta_steps=2 * opt.meta_steps, seed=202,
    )
    # Shuffled-parent control: exact same bank multiset chosen by C1, shuffled randomly
    shuf_rng = random.Random(404)
    shuf_schedule = list(c2_banks)
    shuf_rng.shuffle(shuf_schedule)
    c_shuffled, _, r_shuf = meta_train_controller(
        c1, None, belief_net, train_banks, suite, device,
        meta_steps=opt.meta_steps, seed=303, bank_schedule_override=shuf_schedule,
    )

    # Build a small shared archive for the memory-reset control ablation
    _, _, _, _, shared_arch = teach_solver_episode(
        c2, belief_net, train_banks[0][0][0], train_banks[0][0][1],
        suite, suite.ctrl_assess_m, suite.ctrl_assess_c, 9999, device,
    )

    # --- TEST 1: Independent Teacher Transfer (Memory Reset vs Shared vs Private) ---
    print("Running Test 1: Independent Teacher Transfer (reset solvers)...", flush=True)
    g_unif, f_unif = evaluate_controller_transfer(None, belief_net, eval_solvers, suite, device, 81000)
    g_c0, f_c0 = evaluate_controller_transfer(c0, belief_net, eval_solvers, suite, device, 81000)
    g_c1, f_c1 = evaluate_controller_transfer(c1, belief_net, eval_solvers, suite, device, 81000)
    g_c2, f_c2 = evaluate_controller_transfer(c2, belief_net, eval_solvers, suite, device, 81000)
    g_nr, f_nr = evaluate_controller_transfer(c_nonrec, belief_net, eval_solvers, suite, device, 81000)
    g_sh, f_sh = evaluate_controller_transfer(c_shuffled, belief_net, eval_solvers, suite, device, 81000)

    # Memory controls on C2
    _, f_c2_shared = evaluate_controller_transfer(
        c2, belief_net, eval_solvers, suite, device, 81000, memory_mode="shared", shared_archive=shared_arch
    )
    _, f_c2_private = evaluate_controller_transfer(
        c2, belief_net, eval_solvers, suite, device, 81000, memory_mode="private"
    )

    d_teacher_mean, d_teacher_lo, d_teacher_hi = paired_bootstrap_ci([a - b for a, b in zip(g_c2, g_c0)])
    d_vs_unif_mean, d_vs_unif_lo, d_vs_unif_hi = paired_bootstrap_ci([a - b for a, b in zip(g_c2, g_unif)])
    d_vs_nr_mean, d_vs_nr_lo, d_vs_nr_hi = paired_bootstrap_ci([a - b for a, b in zip(g_c2, g_nr)])

    # --- TEST 2: Stronger Recursive Transfer (Equal Fresh Child Initializations!) ---
    print(f"Running Test 2: Stronger Recursive Transfer across {opt.n_child_starts} fresh child starts...", flush=True)
    child_diffs = []
    child_records = []
    rec_rollouts = 0
    for k in range(opt.n_child_starts):
        fresh_child = ControllerParams.random_fresh(random.Random(9000 + k), scale=0.20)
        child_by_c0, banks_0, r0 = meta_train_controller(
            fresh_child, c0, belief_net, train_banks, suite, device, meta_steps=opt.meta_steps, seed=9100 + k
        )
        child_by_c1, banks_1, r1 = meta_train_controller(
            fresh_child, c1, belief_net, train_banks, suite, device, meta_steps=opt.meta_steps, seed=9100 + k
        )
        rec_rollouts += r0 + r1

        gc0, fc0_child = evaluate_controller_transfer(child_by_c0, belief_net, rec_eval_solvers, suite, device, 85000 + k * 50)
        gc1, fc1_child = evaluate_controller_transfer(child_by_c1, belief_net, rec_eval_solvers, suite, device, 85000 + k * 50)
        delta_k = fc1_child - fc0_child
        child_diffs.append(delta_k)
        child_records.append(
            dict(
                child_id=k,
                f_child_by_c0=round(fc0_child, 5),
                f_child_by_c1=round(fc1_child, 5),
                delta_rsi=round(delta_k, 5),
                banks_c0=banks_0,
                banks_c1=banks_1,
            )
        )
        print(
            f"  Child {k} | F(child by C0)={fc0_child*100:+5.2f} pp | F(child by C1)={fc1_child*100:+5.2f} pp | "
            f"D_rsi={delta_k*100:+5.2f} pp",
            flush=True,
        )

    d_rsi_mean, d_rsi_lo, d_rsi_hi = paired_bootstrap_ci(child_diffs)
    elapsed = time.perf_counter() - t_start

    # Honest automated scientific classification per TinyScientist-Training-Plan §6 rubric
    if d_rsi_lo > 0.0 and d_vs_nr_lo > 0.0:
        verdict = "positive_bounded_rsi_signal"
    elif d_teacher_lo > 0.0 and d_rsi_lo <= 0.0:
        verdict = "teacher_transfer_only_no_recursive_gain"
    elif d_vs_unif_lo > 0.0 and d_teacher_lo <= 0.0:
        verdict = "adaptive_controller_beats_uniform_but_generations_flat"
    else:
        verdict = "inconclusive_ci_spans_zero"

    summary = {
        "verdict": verdict,
        "elapsed_sec": round(elapsed, 2),
        "compute_rollouts": {
            "c0": r_c0,
            "c1": r_c1,
            "c2": r_c2,
            "c_nonrec": r_nonrec,
            "c_shuffled": r_shuf,
            "recursive_test": rec_rollouts,
        },
        "teacher_transfer": {
            "F_uniform": round(f_unif, 5),
            "F_C0": round(f_c0, 5),
            "F_C1": round(f_c1, 5),
            "F_C2": round(f_c2, 5),
            "F_nonrec": round(f_nr, 5),
            "F_shuffled": round(f_sh, 5),
            "F_C2_shared_archive": round(f_c2_shared, 5),
            "F_C2_private_archive": round(f_c2_private, 5),
            "D_teacher_C2_minus_C0": {"mean": round(d_teacher_mean, 5), "ci95": [round(d_teacher_lo, 5), round(d_teacher_hi, 5)]},
            "D_C2_minus_uniform": {"mean": round(d_vs_unif_mean, 5), "ci95": [round(d_vs_unif_lo, 5), round(d_vs_unif_hi, 5)]},
            "D_C2_minus_nonrec": {"mean": round(d_vs_nr_mean, 5), "ci95": [round(d_vs_nr_lo, 5), round(d_vs_nr_hi, 5)]},
            "per_solver_gains": {
                "uniform": [round(x, 5) for x in g_unif],
                "C0": [round(x, 5) for x in g_c0],
                "C1": [round(x, 5) for x in g_c1],
                "C2": [round(x, 5) for x in g_c2],
                "nonrec": [round(x, 5) for x in g_nr],
                "shuffled": [round(x, 5) for x in g_sh],
            },
        },
        "recursive_transfer": {
            "D_recursive_mean": round(d_rsi_mean, 5),
            "D_recursive_ci95": [round(d_rsi_lo, 5), round(d_rsi_hi, 5)],
            "children": child_records,
        },
        "learned_weights": {
            "feature_names_stratum": ["recent_succ", "progress", "freq", "staleness", "uncertainty", "budget_rem"],
            "feature_names_replay": ["global_fail", "archive_fill", "mean_staleness", "budget_rem"],
            "C0": {"stratum": [round(x, 4) for x in c0.w_stratum], "replay": [round(x, 4) for x in c0.w_replay]},
            "C1": {"stratum": [round(x, 4) for x in c1.w_stratum], "replay": [round(x, 4) for x in c1.w_replay]},
            "C2": {"stratum": [round(x, 4) for x in c2.w_stratum], "replay": [round(x, 4) for x in c2.w_replay]},
        },
    }
    (out_dir / "rsi_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== PHASE D-E BOUNDED RSI SUMMARY ===")
    print(f"F(Uniform)  = {f_unif*100:+5.2f} pp | F(C0) = {f_c0*100:+5.2f} pp | F(C1) = {f_c1*100:+5.2f} pp | F(C2) = {f_c2*100:+5.2f} pp")
    print(f"F(NonRec)   = {f_nr*100:+5.2f} pp | F(Shuffled) = {f_sh*100:+5.2f} pp")
    print(f"Memory ctrl : reset={f_c2*100:+5.2f} pp | shared={f_c2_shared*100:+5.2f} pp | private={f_c2_private*100:+5.2f} pp")
    print(f"D_teacher   = {d_teacher_mean*100:+5.2f} pp (95% CI [{d_teacher_lo*100:+5.2f}, {d_teacher_hi*100:+5.2f}])")
    print(f"D_recursive = {d_rsi_mean*100:+5.2f} pp (95% CI [{d_rsi_lo*100:+5.2f}, {d_rsi_hi*100:+5.2f}])")
    print(f"Honest Verdict: {verdict} ({elapsed:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
