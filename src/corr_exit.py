"""Stage 1 Closed-Loop Self-Improvement (`ExIt`) on Phase B5.4 (`src/corr_exit.py`).

Implements Amendment 4 of `docs/PREREG_B5_4_CORRELATED_BANKS.md`:
- Branches strictly from persisted, SHA-256-hashed 4x Gen 0 pairs
  (`corr_belief-seed{11..55}.pt` + `corr_planner_4x_gen0-seed{11..55}.pt`).
- Uses ONLY the physically isolated training-only search engine `src/corr_exit_search.py`
  during target generation and training (100% DP-free, exact-Bayes-free, zero eps/z inputs;
  simulator-supervised outcome-only).
- Exact evaluation functions (`eval_planner_on_split`, `evaluate_corr_learned_belief_lookahead`,
  `solve_exact_corr_dp`, `evaluate_bankgrid_on_corr`, `evaluate_fitted_two_bank_on_corr`) are
  strictly quarantined in evaluation-only functions, never called during training.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from src.corr_belief4x import OUT_4X, _load_belief, _measure_tv_drift_on_paths
from src.corr_diagnostics import (
    evaluate_corr_learned_belief_lookahead,
    evaluate_fitted_two_bank_on_corr,
    fit_corr_two_bank_moments,
)
from src.corr_exit_search import search_corr_learned_belief_targets
from src.corr_stage2_3 import SEEDS, eval_planner_on_split
from src.corr_unknown import (
    CorrBankBeliefNet,
    CorrBankPlanner,
    _amortized_corr_rollout_score,
    _col_marg_from_joint,
    _corr_boards_digest,
    _fmt_ci,
    evaluate_bankgrid_on_corr,
    evaluate_corr_neural_exact_tree,
    exact_corr_step_posterior,
    init_corr_joint_p,
    sample_corr_bank_boards,
    seed_level_paired_t_ci,
    simulate_corr_episodes,
    solve_exact_corr_dp,
)
from src.unknown_noise import paired_bootstrap_ci, rloo_advantages
from src.verify_paired_results import crossed_seed_board_bootstrap_ci

ROOT = Path(__file__).resolve().parent.parent
OUT_EXIT = ROOT / "results" / "phase_b5_4_exit"

# Strictly 2-bank training specs (8x8 & 10x10); 12x12 and 9x9 3-bank remain 100% zero-shot!
EXIT_SPECS = (
    # (size, budget, cost_regime, k_cal_single, cost_coupled, branch_k_below_root)
    (8, 5, "uniform", 0, False, None),
    (8, 5, "uniform", 0, False, None),
    (8, 4, "mixed", 2, False, None),
    (8, 4, "mixed", 2, True, None),
    (10, 4, "mixed", 2, False, 5),
)

SUITE_ORDER = (
    "8x8_bank2_cold_b5",
    "8x8_bank2_cal1_b4",
    "8x8_cost_coupled_cal1_b4",
    "12x12_zs_bank2_cal1_b4",
    "9x9_zs_bank3_cal1_b4",
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_gen0_pair(seed: int, device: torch.device = torch.device("cpu")) -> tuple[CorrBankBeliefNet, CorrBankPlanner, dict]:
    bnet, _ = _load_belief(OUT_4X / "checkpoints", seed)
    bnet = bnet.to(device).eval()
    ck_p = OUT_4X / "checkpoints" / f"corr_planner_4x_gen0-seed{seed}.pt"
    ck = torch.load(ck_p, map_location=device, weights_only=True)
    planner = CorrBankPlanner(d_cell=bnet.d, d_plan=64, ff=128, n_blocks=2).to(device).eval()
    planner.load_state_dict(ck["model"])
    return bnet, planner, ck


def _save_exit_checkpoint(
    path: Path,
    model: torch.nn.Module,
    meta: dict[str, Any],
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[int, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(meta)
    payload["pytorch_version"] = str(torch.__version__)
    payload["torch_num_threads"] = int(torch.get_num_threads())
    payload["params"] = sum(p.numel() for p in model.parameters())
    payload["model"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    torch.save(payload, path)
    return path.stat().st_size, _sha256_file(path)


# ---------------------------------------------------------------------------
# 1. TRAINING-ONLY FUNCTIONS (100% Oracle-Free, Gate-10 Trapped!)
#    NEVER call exact_corr_step_posterior, solve_exact_corr_dp, or init_corr_joint_p!
# ---------------------------------------------------------------------------
@torch.no_grad()
def collect_exit_search_dataset(
    bnet: CorrBankBeliefNet,
    rollout_policy: CorrBankPlanner | None,
    leaf_value_planner: CorrBankPlanner | None,
    shortlist_planner: CorrBankPlanner | None,
    seed: int,
    gen_idx: int,
    boards_per_spec: int = 30,
    trajs_per_board: int = 2,
    lookahead_depth: int = 3,
    allow_stop: bool = False,
    device: torch.device = torch.device("cpu"),
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Generate simulator-supervised (outcome-only, zero DP/eps/z) search targets via `corr_exit_search`.

    Walks `trajs_per_board` simulated trajectories per fresh board (trajectory 0 on-policy under
    `rollout_policy` or search-optimal, trajectory 1 with 30% random exploration), sharing `pred_cache`
    and `value_cache` across states of the same board for 100% exact full-width 8x8 search speed.
    """
    bnet.eval()
    if rollout_policy is not None:
        rollout_policy.eval()
    if leaf_value_planner is not None:
        leaf_value_planner.eval()
    if shortlist_planner is not None:
        shortlist_planner.eval()

    rng = torch.Generator().manual_seed(910000 + seed * 100 + gen_idx * 17)
    examples: list[dict[str, Any]] = []
    ledger = {
        "boards_searched": 0,
        "search_calls": 0,
        "belief_forwards": 0,
        "planner_forwards": 0,
        "cold_step2_states": 0,
        "cold_step2_repeat_evaluated": 0,
        "cold_step2_repeat_best": 0,
        "search_sec": 0.0,
    }
    t0 = time.perf_counter()

    for spec_i, (nr, b_init, creg, kc, cc, bk_below) in enumerate(EXIT_SPECS):
        m, cost, bank, _, teps, ce, cn = sample_corr_bank_boards(
            boards_per_spec, nr, nr, rng, creg, 2, kc, cc
        )
        h_all = torch.randint(nr, (boards_per_spec,), generator=rng)
        for bi in range(boards_per_spec):
            ledger["boards_searched"] += 1
            m_i, c_i, bk_i, teps_i, ce_i, cn_i = m[bi], cost[bi], bank[bi], teps[bi], ce[bi], cn[bi]
            h_i = int(h_all[bi].item())
            costs_i = [int(x) for x in c_i.tolist()]
            pred_cache: dict = {}
            val_cache: dict = {}
            short_cache: dict = {}
            seen_states: set[tuple[tuple[int, ...], tuple[int, ...], int]] = set()

            for traj_idx in range(trajs_per_board):
                n0_t = (0,) * nr
                n1_t = (0,) * nr
                rem = b_init
                first_act = -1
                step_num = 0
                while rem > 0 and any(costs_i[r] <= rem for r in range(nr)):
                    sk = (n0_t, n1_t, rem)
                    res = search_corr_learned_belief_targets(
                        bnet, m_i, c_i, bk_i, ce_i, cn_i,
                        n0_t, n1_t, rem,
                        lookahead_depth=lookahead_depth,
                        branch_k=bk_below,
                        root_full_width=True,
                        shortlist_planner=shortlist_planner if bk_below is not None else None,
                        leaf_value_planner=leaf_value_planner,
                        allow_stop=allow_stop,
                        device=device,
                        pred_cache=pred_cache,
                        value_cache=val_cache,
                        shortlist_cache=short_cache,
                    )
                    ledger["search_calls"] += 1
                    ledger["belief_forwards"] += int(res["belief_forwards"])
                    ledger["planner_forwards"] += int(res["planner_forwards"])

                    eval_mask = res["evaluated_mask"]
                    q_tie = [
                        (res["q_actions"][r] + 1e-4 * res["eig_scores"][r]) if eval_mask[r] else -1.0
                        for r in range(nr)
                    ]
                    if sk not in seen_states:
                        seen_states.add(sk)
                        examples.append({
                            "nr": nr,
                            "m": m_i.clone(),
                            "cost": c_i.clone(),
                            "bank": bk_i.clone(),
                            "ce": ce_i.clone(),
                            "cn": cn_i.clone(),
                            "n0": torch.tensor(n0_t, dtype=torch.long),
                            "n1": torch.tensor(n1_t, dtype=torch.long),
                            "bud": rem,
                            "q_targ": torch.tensor(q_tie, dtype=torch.float32),
                            "eval_mask": torch.tensor(eval_mask, dtype=torch.bool),
                            "v_targ": float(res["v_root"]),
                            "q_stop": float(res["q_stop"]),
                        })

                    if nr == 8 and kc == 0 and step_num == 1 and first_act >= 0:
                        ledger["cold_step2_states"] += 1
                        if eval_mask[first_act]:
                            ledger["cold_step2_repeat_evaluated"] += 1
                        if res["best_action"] == first_act:
                            ledger["cold_step2_repeat_best"] += 1

                    # Choose next action along simulated rollout (on-policy + exploration)
                    legal = [r for r in range(nr) if costs_i[r] <= rem]
                    if traj_idx == 1 and float(torch.rand(1, generator=rng).item()) < 0.30:
                        act = legal[int(torch.randint(len(legal), (1,), generator=rng).item())]
                    elif rollout_policy is not None and traj_idx == 0:
                        # On-policy rollout using Policy_g
                        rp_s, cp_s, cells_s = pred_cache[(n0_t, n1_t)]
                        if cells_s is None:
                            rl_s, cl_s, cells_s_t, _ = bnet.forward_with_cells(
                                m_i.unsqueeze(0), bk_i.unsqueeze(0),
                                torch.tensor([n0_t]), torch.tensor([n1_t]),
                                ce_i.unsqueeze(0), cn_i.unsqueeze(0), c_i.unsqueeze(0),
                            )
                            rp_t = rl_s.sigmoid()
                            cp_t = cl_s.softmax(-1)
                            cells_t = cells_s_t
                        else:
                            rp_t = torch.tensor([rp_s], dtype=torch.float32)
                            cp_t = torch.tensor([cp_s], dtype=torch.float32)
                            cells_t = cells_s.unsqueeze(0)
                        leg_t = c_i.unsqueeze(0) <= rem
                        lg_p, _ = rollout_policy(
                            m_i.unsqueeze(0), bk_i.unsqueeze(0),
                            torch.tensor([n0_t]), torch.tensor([n1_t]),
                            ce_i.unsqueeze(0), cn_i.unsqueeze(0),
                            cells_t, rp_t, cp_t, c_i.unsqueeze(0),
                            torch.tensor([rem], dtype=torch.long), leg_t,
                        )
                        act = int(lg_p.masked_fill(~leg_t, -1e9).argmax(dim=-1).item())
                        ledger["planner_forwards"] += 1
                    else:
                        act = int(res["best_action"])
                        if act < 0:
                            act = max(legal, key=lambda r: q_tie[r])

                    if step_num == 0:
                        first_act = act
                    step_num += 1

                    # Pure outcome-only simulator step (never passes h or teps to any model!)
                    flip = float(torch.rand(1, generator=rng).item()) < float(teps_i[act].item())
                    ob = (int(m_i[act, h_i].item()) + (1 if flip else 0)) % 2
                    if ob == 1:
                        n1_t = n1_t[:act] + (n1_t[act] + 1,) + n1_t[act + 1:]
                    else:
                        n0_t = n0_t[:act] + (n0_t[act] + 1,) + n0_t[act + 1:]
                    rem -= costs_i[act]

    ledger["search_sec"] = round(time.perf_counter() - t0, 2)
    ledger["states_collected"] = len(examples)
    return examples, ledger


def distill_planner_from_search_buffer(
    bnet: CorrBankBeliefNet,
    init_planner: CorrBankPlanner,
    examples: list[dict[str, Any]],
    seed: int,
    gen_idx: int,
    epochs: int = 18,
    lr_peak: float = 0.0010,
    temp_soft: float = 0.004,
    aux_rank_weight: float = 0.0,
    device: torch.device = torch.device("cpu"),
) -> tuple[CorrBankPlanner, torch.optim.AdamW, dict[str, Any]]:
    """Distill `CorrBankPlanner` from search targets over `evaluated_mask` only (omitted actions never ranked/zeroed).

    Rebuilds belief features fresh from the current `bnet` every generation (zero stale feature cache!).
    """
    t0 = time.perf_counter()
    bnet.eval()
    planner = copy.deepcopy(init_planner).to(device).train()
    opt = torch.optim.AdamW(planner.parameters(), lr=lr_peak, weight_decay=0.01)
    rng = torch.Generator().manual_seed(920000 + seed * 100 + gen_idx * 31)

    # Freshly compute belief representations under CURRENT bnet (explicitly prevents stale cache!)
    by_nr: dict[int, list[dict[str, Any]]] = {}
    for ex in examples:
        by_nr.setdefault(int(ex["nr"]), []).append(ex)

    cached_batches: list[tuple] = []
    belief_cache_fwds = 0
    with torch.no_grad():
        for nr, exs in sorted(by_nr.items()):
            bs = 32 if nr <= 8 else 16
            for start in range(0, len(exs), bs):
                chunk = exs[start : start + bs]
                if len(chunk) < 4:
                    continue
                m = torch.stack([e["m"] for e in chunk]).to(device)
                cost = torch.stack([e["cost"] for e in chunk]).to(device)
                bank = torch.stack([e["bank"] for e in chunk]).to(device)
                ce = torch.stack([e["ce"] for e in chunk]).to(device)
                cn = torch.stack([e["cn"] for e in chunk]).to(device)
                n0 = torch.stack([e["n0"] for e in chunk]).to(device)
                n1 = torch.stack([e["n1"] for e in chunk]).to(device)
                bud = torch.tensor([e["bud"] for e in chunk], dtype=torch.long, device=device)
                leg = cost <= bud[:, None]
                emask = torch.stack([e["eval_mask"] for e in chunk]).to(device) & leg
                q_t = torch.stack([e["q_targ"] for e in chunk]).to(device)
                v_t = torch.tensor([e["v_targ"] for e in chunk], dtype=torch.float32, device=device)
                rl, cl, cells, _ = bnet.forward_with_cells(m, bank, n0, n1, ce, cn, cost)
                belief_cache_fwds += len(chunk)
                cached_batches.append((m, cost, bank, ce, cn, n0, n1, bud, leg, emask, cells, rl.sigmoid(), cl.softmax(-1), q_t, v_t))

    total_steps = epochs * len(cached_batches)
    step_i = 0
    grad_steps = 0
    last_loss = 0.0
    for _ in range(epochs):
        for bi in torch.randperm(len(cached_batches), generator=rng).tolist():
            step_i += 1
            u = step_i / max(total_steps, 1)
            warm = max(1, min(30, total_steps // 10))
            opt.param_groups[0]["lr"] = lr_peak * min(step_i / warm, 1.0) * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * u)))
            m, cost, bank, ce, cn, n0, n1, bud, leg, emask, cells, rp, cp, q_t, v_t = cached_batches[bi]
            logits, v_pred = planner(m, bank, n0, n1, ce, cn, cells, rp, cp, cost, bud, leg)

            # Strictly mask to `emask` (legal AND evaluated by search; omitted actions never assigned 0 or ranked!)
            mq = q_t.masked_fill(~emask, -1e9)
            q_max = mq.max(dim=1, keepdim=True).values
            t_prob = F.softmax((mq - q_max) / temp_soft, dim=-1)
            log_p = F.log_softmax(logits.masked_fill(~emask, -1e9), dim=-1)
            loss_ce = -(t_prob * log_p.masked_fill(~emask, 0.0)).sum(dim=-1).mean()
            loss_v = F.smooth_l1_loss(v_pred, v_t.clamp(0.0, 1.0))
            loss = loss_ce + 0.50 * loss_v

            if aux_rank_weight > 0.0:
                # Pairwise ranking ONLY over evaluated pairs (emask_i & emask_j)
                nr_b = int(logits.shape[1])
                diff_q = q_t[:, :, None] - q_t[:, None, :]
                diff_l = logits[:, :, None] - logits[:, None, :]
                pair_ok = emask[:, :, None] & emask[:, None, :] & (diff_q.abs() > 0.002)
                if pair_ok.any():
                    w_pair = (diff_q[pair_ok].abs() * float(nr_b)).clamp(0.25, 4.0)
                    loss_rk = (w_pair * F.softplus(-diff_q[pair_ok].sign() * diff_l[pair_ok])).mean()
                    loss = loss + aux_rank_weight * loss_rk

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(planner.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            grad_steps += 1
            last_loss = float(loss.item())

    planner.eval()
    return planner, opt, {
        "grad_steps": grad_steps,
        "belief_cache_fwds": belief_cache_fwds,
        "n_states": len(examples),
        "final_loss": round(last_loss, 5),
        "distill_sec": round(time.perf_counter() - t0, 2),
    }


def refresh_belief_outcome_only(
    init_bnet: CorrBankBeliefNet,
    on_policy_planner: CorrBankPlanner | None,
    seed: int,
    gen_idx: int,
    steps: int = 360,
    on_policy_frac: float = 0.50,
    lr_peak: float = 0.00012,
    device: torch.device = torch.device("cpu"),
) -> tuple[CorrBankBeliefNet, torch.optim.AdamW, dict[str, Any]]:
    """Outcome-only simulator-supervised belief refresh (ZERO eps/z inputs or labels, ZERO DP).

    - When `on_policy_planner is not None` and `on_policy_frac > 0`: `on_policy_frac` of batches
      follow prefixes generated by `on_policy_planner` (with 15% exploration), while the remaining
      batches keep random-prefix histories to prevent off-policy forgetting.
    - When `on_policy_planner is None` (`E3b` control): 100% random-prefix histories at identical steps & LR.
    """
    t0 = time.perf_counter()
    bnet = copy.deepcopy(init_bnet).to(device).train()
    bnet.requires_grad_(True)
    opt = torch.optim.AdamW(bnet.parameters(), lr=lr_peak, weight_decay=0.01)
    rng = torch.Generator().manual_seed(930000 + seed * 100 + gen_idx * 43)

    if on_policy_planner is not None:
        on_policy_planner.eval()

    refresh_specs = (
        (8, 5, "uniform", 0, False),
        (8, 5, "uniform", 0, False),
        (8, 4, "mixed", 2, False),
        (8, 4, "mixed", 2, True),
        (10, 4, "mixed", 2, False),
    )

    on_pol_batches = 0
    rnd_batches = 0
    last_loss = 0.0
    for step in range(1, steps + 1):
        u = step / max(steps, 1)
        warm = max(1, steps // 10)
        opt.param_groups[0]["lr"] = lr_peak * min(step / warm, 1.0) * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * u)))
        nr, b_init, creg, kc, cc = refresh_specs[step % len(refresh_specs)]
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
        td = torch.randint(0, b_init + 1, (nb,), generator=rng).to(device)

        use_on_pol = (on_policy_planner is not None) and (float(torch.rand(1, generator=rng).item()) < on_policy_frac)
        if use_on_pol:
            on_pol_batches += 1
        else:
            rnd_batches += 1

        with torch.no_grad():
            bnet.eval()
            for ps in range(b_init):
                leg = cost <= bud[:, None]
                live = (td > ps) & leg.any(dim=1)
                if not live.any():
                    break
                if use_on_pol:
                    rl_p, cl_p, cells_p, _ = bnet.forward_with_cells(m, bank, n0, n1, ce, cn, cost)
                    lg_p, _ = on_policy_planner(m, bank, n0, n1, ce, cn, cells_p, rl_p.sigmoid(), cl_p.softmax(-1), cost, bud, leg)
                    pk_pi = lg_p.masked_fill(~leg, -1e9).argmax(dim=1)
                    u_r = torch.rand(nb, nr, generator=rng).to(device).masked_fill(~leg, -1.0)
                    pk_rnd = u_r.argmax(dim=1)
                    pk = torch.where(torch.rand(nb, generator=rng).to(device) < 0.15, pk_rnd, pk_pi)
                else:
                    u_r = torch.rand(nb, nr, generator=rng).to(device).masked_fill(~leg, -1.0)
                    pk = u_r.argmax(dim=1)
                fl = (torch.rand(nb, generator=rng).to(device) < teps[idx, pk]).float()
                ob = (m[idx, pk, h].float() + fl) % 2.0
                n1[idx, pk] += (live & (ob > 0.5)).long()
                n0[idx, pk] += (live & (ob <= 0.5)).long()
                bud = bud - cost[idx, pk] * live.long()
            # Outcome-only targets: one fresh observable probe flip per row + true hidden column h
            y_next = ((m[idx, :, h].float() + (torch.rand(nb, nr, generator=rng).to(device) < teps).float()) % 2.0)

        bnet.train()
        row_logits, col_logits = bnet(m, bank, n0, n1, ce, cn, cost)
        loss = F.binary_cross_entropy_with_logits(row_logits, y_next) + 0.35 * F.cross_entropy(col_logits, h)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(bnet.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        last_loss = float(loss.item())

    bnet.eval()
    bnet.requires_grad_(False)
    return bnet, opt, {
        "belief_grad_steps": steps,
        "on_policy_batches": on_pol_batches,
        "random_batches": rnd_batches,
        "final_loss": round(last_loss, 5),
        "refresh_sec": round(time.perf_counter() - t0, 2),
    }


def continue_ordinary_dp_free_gen(
    bnet: CorrBankBeliefNet,
    init_planner: CorrBankPlanner,
    seed: int,
    gen_idx: int,
    pi_steps: int = 500,
    rloo_steps: int = 60,
    n_candidates: int = 4,
    device: torch.device = torch.device("cpu"),
) -> tuple[CorrBankPlanner, torch.optim.AdamW, dict[str, Any]]:
    """E0 control: continue ordinary DP-free self-play training from saved Gen 0 (zero tree search)."""
    t0 = time.perf_counter()
    bnet.eval()
    planner = copy.deepcopy(init_planner).to(device).train()
    ref_pi = copy.deepcopy(init_planner).to(device).eval().requires_grad_(False)
    opt = torch.optim.AdamW(planner.parameters(), lr=0.0007, weight_decay=0.01)
    rng = torch.Generator().manual_seed(940000 + seed * 100 + gen_idx * 53)

    specs = (
        (8, 5, "uniform", 0, False),
        (8, 5, "uniform", 0, False),
        (8, 4, "mixed", 2, False),
        (8, 4, "mixed", 2, True),
        (10, 4, "mixed", 2, False),
    )
    belief_fwds = 0
    for step in range(1, pi_steps + 1):
        u = step / max(pi_steps, 1)
        opt.param_groups[0]["lr"] = 0.0007 * (0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * u)))
        nr, b_init, creg, kc, cc = specs[step % len(specs)]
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
        with torch.no_grad():
            for ps in range(max(0, b_init - 2)):
                leg = cost <= bud[:, None]
                live = (td > ps) & (leg.sum(dim=1) >= 2)
                if not live.any():
                    break
                rl, cl, c_p, _ = bnet.forward_with_cells(m, bank, n0, n1, ce, cn, cost)
                belief_fwds += nb
                lg_p, _ = ref_pi(m, bank, n0, n1, ce, cn, c_p, rl.sigmoid(), cl.softmax(-1), cost, bud, leg)
                pk_pi = lg_p.masked_fill(~leg, -1e9).argmax(dim=1)
                pk_rnd = torch.rand(nb, nr, generator=rng).to(device).masked_fill(~leg, -1.0).argmax(dim=1)
                pk = torch.where(torch.rand(nb, generator=rng).to(device) < 0.25, pk_rnd, pk_pi)
                nb_new = bud - cost[idx, pk] * live.long()
                com = live & ((cost <= nb_new[:, None]).sum(dim=1) >= 2)
                fl = (torch.rand(nb, generator=rng).to(device) < teps[idx, pk]).float()
                ob = (m[idx, pk, h].float() + fl) % 2.0
                n1[idx, pk] += (com & (ob > 0.5)).long()
                n0[idx, pk] += (com & (ob <= 0.5)).long()
                bud = torch.where(com, nb_new, bud)

            legal = cost <= bud[:, None]
            rl_now, cl_now, cells_now, _ = bnet.forward_with_cells(m, bank, n0, n1, ce, cn, cost)
            belief_fwds += nb
            rp_now, cp_now = rl_now.sigmoid(), cl_now.softmax(-1)
            ref_lg, _ = ref_pi(m, bank, n0, n1, ce, cn, cells_now, rp_now, cp_now, cost, bud, legal)
            top1 = ref_lg.masked_fill(~legal, -1e9).argmax(dim=1)
            u_r = torch.rand(nb, nr, generator=rng).to(device).masked_fill(~legal, -1.0)
            rcand = u_r.topk(n_candidates, dim=1).indices
            u_no1 = u_r.clone(); u_no1.scatter_(1, top1[:, None], -2.0)
            cand_h = torch.cat((top1[:, None], u_no1.topk(n_candidates - 1, dim=1).indices), dim=1)
            cands = torch.where((torch.arange(nb, device=device) % 2 == 0)[:, None], cand_h, rcand)

            r_est = torch.zeros((nb, n_candidates), dtype=torch.float32, device=device)
            for aj in range(n_candidates):
                n0k, n1k, bk = n0.clone(), n1.clone(), bud.clone()
                ak = cands[:, aj]
                fl = (torch.rand(nb, generator=rng).to(device) < teps[idx, ak]).float()
                ob = (m[idx, ak, h].float() + fl) % 2.0
                n1k[idx, ak] += (ob > 0.5).long(); n0k[idx, ak] += (ob <= 0.5).long()
                bk = bk - cost[idx, ak]
                for _ in range(b_init - 1):
                    lg = cost <= bk[:, None]
                    lv = lg.any(dim=1)
                    if not lv.any():
                        break
                    rlk, clk, ck_cells, _ = bnet.forward_with_cells(m, bank, n0k, n1k, ce, cn, cost)
                    belief_fwds += nb
                    plg, _ = ref_pi(m, bank, n0k, n1k, ce, cn, ck_cells, rlk.sigmoid(), clk.softmax(-1), cost, bk, lg)
                    pk = plg.masked_fill(~lg, -1e9).argmax(dim=1)
                    fl = (torch.rand(nb, generator=rng).to(device) < teps[idx, pk]).float()
                    ob = (m[idx, pk, h].float() + fl) % 2.0
                    n1k[idx, pk] += (lv & (ob > 0.5)).long(); n0k[idx, pk] += (lv & (ob <= 0.5)).long()
                    bk = bk - cost[idx, pk] * lv.long()
                _, cl_end = bnet(m, bank, n0k, n1k, ce, cn, cost)
                belief_fwds += nb
                cp_end = cl_end.softmax(-1)
                r_est[:, aj] = 0.5 * (cp_end.argmax(-1) == h).float() + 0.5 * cp_end[idx, h]

        logits, v_pred = planner(m, bank, n0, n1, ce, cn, cells_now, rp_now, cp_now, cost, bud, legal)
        qp = logits.gather(1, cands)
        loss_bce = F.binary_cross_entropy_with_logits(qp, r_est.clamp(0.0, 1.0))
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
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(planner.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()

    if rloo_steps > 0:
        ref_r = copy.deepcopy(planner).eval().requires_grad_(False)
        opt_rl = torch.optim.AdamW(planner.parameters(), lr=0.0002, weight_decay=0.01)
        for step in range(1, rloo_steps + 1):
            nr, b_init, creg, kc, cc = specs[step % len(specs)]
            n_b = 4 if nr <= 8 else 2
            m, cost, bank, _, teps, ce, cn = sample_corr_bank_boards(n_b, nr, nr, rng, creg, 2, kc, cc)
            h = torch.randint(nr, (n_b,), generator=rng)
            rew, logp, ent, kl = simulate_corr_episodes(
                bnet, planner, ref_r,
                m.repeat_interleave(8, 0).to(device), cost.repeat_interleave(8, 0).to(device),
                bank.repeat_interleave(8, 0).to(device), teps.repeat_interleave(8, 0).to(device),
                ce.repeat_interleave(8, 0).to(device), cn.repeat_interleave(8, 0).to(device),
                h.repeat_interleave(8, 0).to(device), b_init, rng, temperature=0.60,
            )
            adv = rloo_advantages(rew.view(n_b, 8)).flatten()
            loss = -(adv.detach() * logp).mean() - 0.003 * ent.mean() + 0.03 * kl.mean()
            opt_rl.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(planner.parameters(), 1.0, error_if_nonfinite=True)
            opt_rl.step()

    planner.eval()
    return planner, opt, {
        "grad_steps": pi_steps + rloo_steps,
        "belief_forwards": belief_fwds,
        "ordinary_sec": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# 2. EVALUATION-ONLY FUNCTIONS (Never called during training!)
# ---------------------------------------------------------------------------
@torch.no_grad()
def _eval_search_policy_on_board(
    bnet: CorrBankBeliefNet,
    m: torch.Tensor,
    cost: torch.Tensor,
    bank: torch.Tensor,
    ce: torch.Tensor,
    cn: torch.Tensor,
    budget: int,
    n_banks: int,
    lookahead_depth: int = 3,
    branch_k: int | None = None,
    root_full_width: bool = True,
    shortlist_planner: CorrBankPlanner | None = None,
    leaf_value_planner: CorrBankPlanner | None = None,
    allow_stop: bool = True,
    shared_pred_cache: dict | None = None,
) -> dict[str, float]:
    nr, nc = int(m.shape[0]), int(m.shape[1])
    m_rows = m.tolist()
    costs = [int(x) for x in cost.tolist()]
    banks = [int(x) for x in bank.tolist()]
    jp0 = init_corr_joint_p(nc, banks, ce.tolist(), cn.tolist(), n_banks)
    pred_cache: dict = shared_pred_cache if shared_pred_cache is not None else {}
    val_cache: dict = {}
    short_cache: dict = {}
    stop_prob = 0.0
    t0 = time.perf_counter()

    def walk(n0: tuple[int, ...], n1: tuple[int, ...], rem: int, jp: list[float], pw: float) -> float:
        nonlocal stop_prob
        legal = [r for r in range(nr) if costs[r] <= rem]
        if not legal:
            if (n0, n1) not in pred_cache:
                rl, cl = bnet(m.unsqueeze(0), bank.unsqueeze(0), torch.tensor([n0]), torch.tensor([n1]), ce.unsqueeze(0), cn.unsqueeze(0), cost.unsqueeze(0))
                pred_cache[(n0, n1)] = (rl.sigmoid()[0].tolist(), cl.softmax(-1)[0].tolist(), None)
            cp = pred_cache[(n0, n1)][1]
            return _col_marg_from_joint(jp, nc, n_banks)[max(range(nc), key=lambda h: cp[h])]
        res = search_corr_learned_belief_targets(
            bnet, m, cost, bank, ce, cn, n0, n1, rem,
            lookahead_depth=lookahead_depth,
            branch_k=branch_k,
            root_full_width=root_full_width,
            shortlist_planner=shortlist_planner,
            leaf_value_planner=leaf_value_planner,
            allow_stop=allow_stop,
            pred_cache=pred_cache,
            value_cache=val_cache,
            shortlist_cache=short_cache,
        )
        act = int(res["best_action"])
        if act < 0:
            stop_prob += pw
            cp = pred_cache[(n0, n1)][1]
            return _col_marg_from_joint(jp, nc, n_banks)[max(range(nc), key=lambda h: cp[h])]
        q1_t, jp1, jp0_o = exact_corr_step_posterior(jp, m_rows[act], banks[act], n_banks)
        val = 0.0
        if q1_t > 1e-12:
            val += q1_t * walk(n0, n1[:act] + (n1[act] + 1,) + n1[act + 1:], rem - costs[act], jp1, pw * q1_t)
        if 1.0 - q1_t > 1e-12:
            val += (1.0 - q1_t) * walk(n0[:act] + (n0[act] + 1,) + n0[act + 1:], n1, rem - costs[act], jp0_o, pw * (1.0 - q1_t))
        return val

    ret = walk((0,) * nr, (0,) * nr, budget, jp0, 1.0)
    return {
        "expected_return": ret,
        "early_stop_prob": stop_prob,
        "unique_states": float(len(pred_cache)),
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
    }


def _worker_diag_seed(args: tuple) -> dict[str, Any]:
    seed, suites_dev = args
    torch.set_num_threads(1)
    bnet, gen0_p, _ = _load_gen0_pair(seed)

    out: dict[str, Any] = {"seed": seed, "stop_delta": {}, "shortlist_12x12": {}}
    # 1) STOP vs No-Stop delta on 8x8 cold & cal1 (first 24 boards per seed = 120 seed-board pairs, sharing pred_cache!)
    for sname in ("8x8_bank2_cold_b5", "8x8_bank2_cal1_b4"):
        cfg = suites_dev[sname]
        m, c, bk, _, _, ce, cn = sample_corr_bank_boards(
            int(cfg["n_boards"]), int(cfg["size"]), int(cfg["size"]),
            torch.Generator().manual_seed(int(cfg["seed"])),
            cfg["cost_regime"], int(cfg["n_banks"]), int(cfg["k_cal_single"]), bool(cfg["cost_coupled"]),
        )
        n_sub = 24
        r_allow, r_nostop = [], []
        for i in range(n_sub):
            pc: dict = {}
            r_allow.append(_eval_search_policy_on_board(bnet, m[i], c[i], bk[i], ce[i], cn[i], int(cfg["budget"]), int(cfg["n_banks"]), 3, None, True, None, None, True, pc))
            r_nostop.append(_eval_search_policy_on_board(bnet, m[i], c[i], bk[i], ce[i], cn[i], int(cfg["budget"]), int(cfg["n_banks"]), 3, None, True, None, None, False, pc))
        out["stop_delta"][sname] = {
            "n_boards": n_sub,
            "allow_stop_ret": round(statistics.mean(x["expected_return"] for x in r_allow), 6),
            "no_stop_ret": round(statistics.mean(x["expected_return"] for x in r_nostop), 6),
            "delta_nostop_minus_stop_pp": round((statistics.mean(x["expected_return"] for x in r_nostop) - statistics.mean(x["expected_return"] for x in r_allow)) * 100.0, 4),
            "early_stop_prob": round(statistics.mean(x["early_stop_prob"] for x in r_allow), 5),
        }
        print(f"  [diag s={seed}] {sname} STOP delta={out['stop_delta'][sname]['delta_nostop_minus_stop_pp']:+.4f}pp (p_stop={out['stop_delta'][sname]['early_stop_prob']:.4f})", flush=True)

    # 2) Shortlist quality on 12x12_zs_bank2_cal1_b4 (first 16 boards/seed = 80 seed-board pairs):
    cfg12 = suites_dev["12x12_zs_bank2_cal1_b4"]
    m12, c12, bk12, _, _, ce12, cn12 = sample_corr_bank_boards(
        int(cfg12["n_boards"]), 12, 12, torch.Generator().manual_seed(int(cfg12["seed"])),
        cfg12["cost_regime"], 2, int(cfg12["k_cal_single"]), False,
    )
    n12 = 16
    modes = {
        "fullwidth_d2": (2, None, True, None),
        "heur_top4_all_d3": (3, 4, False, None),
        "rootwide_heur_top4_d3": (3, 4, True, None),
        "rootwide_gen0_top4_d3": (3, 4, True, gen0_p),
        "gen0_top4_all_d3": (3, 4, False, gen0_p),
    }
    for mname, (dp, bk, rw, sp) in modes.items():
        recs = [_eval_search_policy_on_board(bnet, m12[i], c12[i], bk12[i], ce12[i], cn12[i], 4, 2, dp, bk, rw, sp, None, False) for i in range(n12)]
        out["shortlist_12x12"][mname] = {
            "ret": round(statistics.mean(x["expected_return"] for x in recs), 6),
            "mean_states": round(statistics.mean(x["unique_states"] for x in recs), 1),
            "mean_ms": round(statistics.mean(x["elapsed_ms"] for x in recs), 1),
        }
    print(f"  [diag s={seed}] 12x12 shortlist done!", flush=True)
    return out


def run_diagnostics() -> dict[str, Any]:
    """Run dev64 STOP-consistency & 12x12 shortlist diagnostics across all 5 seeds."""
    OUT_EXIT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    manifest = json.loads((ROOT / "results" / "split_manifest.json").read_text(encoding="utf-8"))
    suites_dev = manifest["splits"]["phase_b5_4_corr_dev64"]["suites"]

    per_seed = []
    with ProcessPoolExecutor(max_workers=5) as ex:
        for r in ex.map(_worker_diag_seed, [(s, suites_dev) for s in SEEDS]):
            per_seed.append(r)

    summary = {"elapsed_sec": round(time.perf_counter() - t0, 2), "stop_delta_5seed_mean": {}, "shortlist_12x12_5seed_mean": {}, "per_seed": per_seed}
    for sname in ("8x8_bank2_cold_b5", "8x8_bank2_cal1_b4"):
        summary["stop_delta_5seed_mean"][sname] = {
            "allow_stop_pct": round(statistics.mean(r["stop_delta"][sname]["allow_stop_ret"] for r in per_seed) * 100.0, 4),
            "no_stop_pct": round(statistics.mean(r["stop_delta"][sname]["no_stop_ret"] for r in per_seed) * 100.0, 4),
            "delta_pp": round(statistics.mean(r["stop_delta"][sname]["delta_nostop_minus_stop_pp"] for r in per_seed), 4),
            "early_stop_prob": round(statistics.mean(r["stop_delta"][sname]["early_stop_prob"] for r in per_seed), 5),
        }
    for mname in per_seed[0]["shortlist_12x12"]:
        summary["shortlist_12x12_5seed_mean"][mname] = {
            "ret_pct": round(statistics.mean(r["shortlist_12x12"][mname]["ret"] for r in per_seed) * 100.0, 4),
            "mean_states": round(statistics.mean(r["shortlist_12x12"][mname]["mean_states"] for r in per_seed), 1),
            "mean_ms": round(statistics.mean(r["shortlist_12x12"][mname]["mean_ms"] for r in per_seed), 1),
        }
    out_p = OUT_EXIT / "exit_dev64_search_diagnostics.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("Saved Stage 1 search diagnostics:", json.dumps(summary["stop_delta_5seed_mean"], indent=2), flush=True)
    print("12x12 shortlist:", json.dumps(summary["shortlist_12x12_5seed_mean"], indent=2), flush=True)
    return summary


# ---------------------------------------------------------------------------
# 3. Stage 1 Compute-Matched Causal Ablations (dev64 ONLY, 5 seeds)
# ---------------------------------------------------------------------------
def _eq5_mean(ev: dict[str, dict]) -> float:
    return statistics.mean(float(ev[s]["mean"]) for s in SUITE_ORDER)


def _passes_rollback_gate(cand_ev: dict[str, dict], inc_ev: dict[str, dict], orig_ev: dict[str, dict]) -> tuple[bool, str]:
    c_eq = _eq5_mean(cand_ev)
    i_eq = _eq5_mean(inc_ev)
    worst_vs_orig = min((float(cand_ev[s]["mean"]) - float(orig_ev[s]["mean"])) * 100.0 for s in SUITE_ORDER[1:])
    worst_vs_inc = min((float(cand_ev[s]["mean"]) - float(inc_ev[s]["mean"])) * 100.0 for s in SUITE_ORDER)
    if c_eq > i_eq and worst_vs_orig >= -1.0 and worst_vs_inc >= -1.0:
        return True, f"PROMOTED (eq5 {i_eq*100:.2f}%->{c_eq*100:.2f}%, worst_prot_vs_gen0={worst_vs_orig:+.2f}pp)"
    return False, f"ROLLED_BACK (eq5 {i_eq*100:.2f}%->{c_eq*100:.2f}%, worst_prot_vs_gen0={worst_vs_orig:+.2f}pp, worst_vs_inc={worst_vs_inc:+.2f}pp)"


def _worker_exit_arm_seed(args: tuple) -> dict[str, Any]:
    arm, seed, suites_dev, n_gens, boards_per_spec = args
    torch.set_num_threads(1)
    device = torch.device("cpu")
    t0 = time.perf_counter()

    bnet_orig, gen0_planner, _ = _load_gen0_pair(seed, device)
    ev_gen0 = eval_planner_on_split(bnet_orig, gen0_planner, suites_dev, device)

    # Active incumbent starts at Gen 0
    inc_bnet = copy.deepcopy(bnet_orig).eval()
    inc_planner = copy.deepcopy(gen0_planner).eval()
    inc_ev = ev_gen0

    # Growing replay buffer of search states across generations (prevents forgetting while adding fresh on-policy data)
    replay_buffer: list[dict[str, Any]] = []
    gen_records: list[dict[str, Any]] = [
        {
            "gen": 0,
            "accepted": True,
            "decision": "GEN0_FROZEN_START",
            "eq5_mean": round(_eq5_mean(ev_gen0), 6),
            "eval": ev_gen0,
            "compute": {},
        }
    ]
    saved_ckpts: dict[str, dict[str, Any]] = {}
    ckpt_dir = OUT_EXIT / "checkpoints" / arm

    # For TV drift logging in belief-refresh arms
    cold_cfg = suites_dev["8x8_bank2_cold_b5"]
    bnet_1x_p = ROOT / "results" / "phase_b5_4_correlated" / "checkpoints" / f"corr_belief-seed{seed}.pt"
    pl_1x_p = ROOT / "results" / "phase_b5_4_correlated" / "checkpoints" / f"corr_planner_dp_free-seed{seed}.pt"
    bnet_1x = CorrBankBeliefNet(d=64, ff=160, depth=3).eval()
    bnet_1x.load_state_dict(torch.load(bnet_1x_p, map_location="cpu", weights_only=True)["model"])
    pl_1x = CorrBankPlanner(d_cell=64, d_plan=64, ff=128, n_blocks=2).eval()
    pl_1x.load_state_dict(torch.load(pl_1x_p, map_location="cpu", weights_only=True)["model"])

    for g in range(1, n_gens + 1):
        gen_compute: dict[str, Any] = {}
        aux_rk = 0.35 if arm == "E1_aux_rank_subablation" else 0.0

        if arm == "E0_continued_ordinary":
            cand_planner, opt_p, c_ord = continue_ordinary_dp_free_gen(
                inc_bnet, inc_planner, seed, g, pi_steps=450, rloo_steps=60, n_candidates=4, device=device,
            )
            cand_bnet = inc_bnet
            gen_compute["ordinary"] = c_ord
        else:
            # Determine search mode per pre-registered ablation arm
            if arm in ("E1_static_fullwidth_distill", "E1_aux_rank_subablation"):
                roll_pol = None          # static full-width teacher trajectory (no Policy_g feedback)
                leaf_v = None            # static max(cp) leaves
                short_p = None           # static heuristic below root on 10x10
                search_bnet = bnet_orig  # strictly frozen Belief_0
            elif arm == "E2_valueboot_exit_frozen_belief":
                roll_pol = inc_planner   # on-policy trajectory from Policy_{g-1}
                leaf_v = inc_planner     # leaf value bootstrap V_{g-1}(s_leaf)!
                short_p = inc_planner    # learned shortlist below root on 10x10
                search_bnet = bnet_orig  # strictly frozen Belief_0
            elif arm in ("E3_full_exit_refresh", "E3b_extra_random_belief_ctrl"):
                roll_pol = inc_planner
                leaf_v = inc_planner
                short_p = inc_planner
                search_bnet = inc_bnet   # uses refreshed Belief_{g-1}
            else:
                raise ValueError(f"Unknown arm: {arm}")

            new_exs, c_srch = collect_exit_search_dataset(
                search_bnet, roll_pol, leaf_v, short_p,
                seed=seed, gen_idx=g, boards_per_spec=boards_per_spec, trajs_per_board=2,
                lookahead_depth=3, allow_stop=False, device=device,
            )
            gen_compute["search"] = c_srch

            # Combine new generation states with previous buffer (70% newest weight via upweighting or growing buffer)
            # For E1/E2: keep full buffer (up to 3 gens); for E3/E3b: all belief features are REBUILT fresh inside distill!
            replay_buffer.extend(new_exs)
            cand_planner, opt_p, c_dist = distill_planner_from_search_buffer(
                search_bnet, inc_planner, replay_buffer,
                seed=seed, gen_idx=g, epochs=18, lr_peak=0.0010 * (0.85 ** (g - 1)),
                temp_soft=0.004, aux_rank_weight=aux_rk, device=device,
            )
            gen_compute["distill"] = c_dist
            cand_bnet = search_bnet

            # Optional belief refresh for E3 (50% on-policy) and E3b (100% random control)
            if arm in ("E3_full_exit_refresh", "E3b_extra_random_belief_ctrl"):
                ev_pre_refresh = eval_planner_on_split(cand_bnet, cand_planner, suites_dev, device)
                tv_ref_before = _measure_tv_drift_on_paths(cand_bnet, pl_1x, bnet_1x, cold_cfg)
                tv_onp_before = _measure_tv_drift_on_paths(cand_bnet, cand_planner, cand_bnet, cold_cfg)

                on_pol_arg = cand_planner if arm == "E3_full_exit_refresh" else None
                on_pol_frac = 0.50 if arm == "E3_full_exit_refresh" else 0.0
                refreshed_bnet, opt_b, c_ref = refresh_belief_outcome_only(
                    cand_bnet, on_pol_arg, seed, g, steps=360, on_policy_frac=on_pol_frac, lr_peak=0.00010, device=device,
                )
                # Explicit cache invalidation & before/after swap comparison (Astra §3 item 4)
                ev_post_swap_raw = eval_planner_on_split(refreshed_bnet, cand_planner, suites_dev, device)
                # Quick 6-epoch policy adaptation pass on freshly recomputed features under refreshed_bnet
                cand_planner, opt_p, c_adapt = distill_planner_from_search_buffer(
                    refreshed_bnet, cand_planner, replay_buffer,
                    seed=seed, gen_idx=g * 10 + 9, epochs=6, lr_peak=0.0004,
                    temp_soft=0.004, aux_rank_weight=aux_rk, device=device,
                )
                tv_ref_after = _measure_tv_drift_on_paths(refreshed_bnet, pl_1x, bnet_1x, cold_cfg)
                tv_onp_after = _measure_tv_drift_on_paths(refreshed_bnet, cand_planner, refreshed_bnet, cold_cfg)
                cand_bnet = refreshed_bnet
                gen_compute["belief_refresh"] = {
                    **c_ref,
                    "adapt_distill": c_adapt,
                    "pre_refresh_cold": round(float(ev_pre_refresh["8x8_bank2_cold_b5"]["mean"]), 5),
                    "post_swap_raw_cold": round(float(ev_post_swap_raw["8x8_bank2_cold_b5"]["mean"]), 5),
                    "pre_refresh_eq5": round(_eq5_mean(ev_pre_refresh), 5),
                    "post_swap_raw_eq5": round(_eq5_mean(ev_post_swap_raw), 5),
                    "tv_fixed_ref_before": [round(x, 5) for x in tv_ref_before],
                    "tv_fixed_ref_after": [round(x, 5) for x in tv_ref_after],
                    "tv_onpolicy_before": [round(x, 5) for x in tv_onp_before],
                    "tv_onpolicy_after": [round(x, 5) for x in tv_onp_after],
                }
                b_ck_p = ckpt_dir / f"{arm}_belief_gen{g}-seed{seed}.pt"
                nb_b, sha_b = _save_exit_checkpoint(b_ck_p, cand_bnet, {"arm": arm, "role": "refreshed_belief", "gen": g, "seed": seed}, opt_b)
                saved_ckpts[str(b_ck_p.relative_to(ROOT))] = {"bytes": nb_b, "sha256": sha_b}

        ev_cand = eval_planner_on_split(cand_bnet, cand_planner, suites_dev, device)
        accepted, reason = _passes_rollback_gate(ev_cand, inc_ev, ev_gen0)

        # Persist EVERY attempted generation checkpoint (accepted AND rejected!)
        p_ck_p = ckpt_dir / f"{arm}_planner_gen{g}-seed{seed}.pt"
        nb_p, sha_p = _save_exit_checkpoint(
            p_ck_p, cand_planner,
            {"arm": arm, "role": "exit_planner_gen", "gen": g, "seed": seed, "accepted": accepted, "decision": reason},
            opt_p,
        )
        saved_ckpts[str(p_ck_p.relative_to(ROOT))] = {"bytes": nb_p, "sha256": sha_p}

        if accepted:
            inc_planner = copy.deepcopy(cand_planner).eval()
            inc_bnet = copy.deepcopy(cand_bnet).eval()
            inc_ev = ev_cand

        gen_records.append({
            "gen": g,
            "accepted": accepted,
            "decision": reason,
            "eq5_mean": round(_eq5_mean(ev_cand), 6),
            "incumbent_eq5_mean": round(_eq5_mean(inc_ev), 6),
            "eval": ev_cand,
            "compute": gen_compute,
        })

    # Save final accepted incumbent pointer checkpoint
    final_p = ckpt_dir / f"{arm}_incumbent_final-seed{seed}.pt"
    nb_f, sha_f = _save_exit_checkpoint(final_p, inc_planner, {"arm": arm, "role": "exit_incumbent_final", "seed": seed})
    saved_ckpts[str(final_p.relative_to(ROOT))] = {"bytes": nb_f, "sha256": sha_f}
    if arm in ("E3_full_exit_refresh", "E3b_extra_random_belief_ctrl"):
        final_b = ckpt_dir / f"{arm}_belief_incumbent_final-seed{seed}.pt"
        nb_fb, sha_fb = _save_exit_checkpoint(final_b, inc_bnet, {"arm": arm, "role": "exit_belief_incumbent_final", "seed": seed})
        saved_ckpts[str(final_b.relative_to(ROOT))] = {"bytes": nb_fb, "sha256": sha_fb}

    return {
        "arm": arm,
        "seed": seed,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "generations": gen_records,
        "final_incumbent_eval": inc_ev,
        "saved_checkpoints": saved_ckpts,
    }


def _update_checkpoint_hashes(new_entries: dict[str, dict[str, Any]]) -> None:
    hp = ROOT / "results" / "checkpoint_hashes.json"
    hdata = json.loads(hp.read_text(encoding="utf-8"))
    for k, v in new_entries.items():
        hdata["checkpoints"][k] = v
    hdata["total_checkpoints"] = len(hdata["checkpoints"])
    hp.write_text(json.dumps(hdata, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run_train_dev(n_gens: int = 3, boards_per_spec: int = 30) -> dict[str, Any]:
    """Run all pre-registered Stage 1 ExIt arms on dev64 across all 5 seeds (11..55)."""
    OUT_EXIT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    manifest = json.loads((ROOT / "results" / "split_manifest.json").read_text(encoding="utf-8"))
    suites_dev = manifest["splits"]["phase_b5_4_corr_dev64"]["suites"]
    lb3_dev = json.loads((OUT_4X / "belief4x_lookahead_boards.json").read_text(encoding="utf-8"))["phase_b5_4_corr_dev64"]["8x8_bank2_cold_b5"]["per_seed"]["lb3_4x"]
    gen0_dev = json.loads((OUT_4X / "belief4x_planners_dev64_boards.json").read_text(encoding="utf-8"))["4x_dpfree_320x2_heur1"]

    cache_p = OUT_EXIT / "exit_dev64_cache.json"
    all_res: dict[str, dict[str, Any]] = json.loads(cache_p.read_text(encoding="utf-8")) if cache_p.exists() else {}

    primary_arms = [
        "E0_continued_ordinary",
        "E1_static_fullwidth_distill",
        "E1_aux_rank_subablation",
        "E2_valueboot_exit_frozen_belief",
        "E3_full_exit_refresh",
    ]

    def _run_arm(arm_name: str) -> None:
        if arm_name in all_res and len(all_res[arm_name]) == len(SEEDS):
            print(f"[Stage 1 dev64] {arm_name:32s} (cached)", flush=True)
            return
        ta = time.perf_counter()
        tasks = [(arm_name, s, suites_dev, n_gens, boards_per_spec) for s in SEEDS]
        new_hashes: dict[str, dict[str, Any]] = {}
        with ProcessPoolExecutor(max_workers=5) as ex:
            for r in ex.map(_worker_exit_arm_seed, tasks):
                all_res.setdefault(arm_name, {})[str(r["seed"])] = r
                new_hashes.update(r["saved_checkpoints"])
        _update_checkpoint_hashes(new_hashes)
        cache_p.write_text(json.dumps(all_res), encoding="utf-8")
        # Print concise summary
        inc_cold = statistics.mean(all_res[arm_name][str(s)]["final_incumbent_eval"]["8x8_bank2_cold_b5"]["mean"] for s in SEEDS) * 100.0
        inc_eq5 = statistics.mean(_eq5_mean(all_res[arm_name][str(s)]["final_incumbent_eval"]) for s in SEEDS) * 100.0
        rep2 = statistics.mean(all_res[arm_name][str(s)]["final_incumbent_eval"]["8x8_bank2_cold_b5"]["step2_repeat"] for s in SEEDS) * 100.0
        g_curve = [
            round(statistics.mean(all_res[arm_name][str(s)]["generations"][g]["eval"]["8x8_bank2_cold_b5"]["mean"] for s in SEEDS) * 100.0, 2)
            for g in range(n_gens + 1)
        ]
        n_acc = sum(1 for s in SEEDS for g in range(1, n_gens + 1) if all_res[arm_name][str(s)]["generations"][g]["accepted"])
        print(
            f"[Stage 1 dev64] {arm_name:32s} ({time.perf_counter()-ta:5.1f}s) | "
            f"inc_cold={inc_cold:5.2f}% (s2rep={rep2:4.1f}%) | inc_eq5={inc_eq5:5.2f}% | "
            f"raw_cold_G0..G3={g_curve} | acc={n_acc}/{len(SEEDS)*n_gens}",
            flush=True,
        )

    for arm in primary_arms:
        _run_arm(arm)

    # Mandatory Amendment 4 control: run E3b if E3 beats E1 or E2 on dev64 cold OR eq5
    def _arm_score(arm_name: str, suite: str | None = None) -> float:
        if suite is None:
            return statistics.mean(_eq5_mean(all_res[arm_name][str(s)]["final_incumbent_eval"]) for s in SEEDS)
        return statistics.mean(all_res[arm_name][str(s)]["final_incumbent_eval"][suite]["mean"] for s in SEEDS)

    e3_beats = (
        _arm_score("E3_full_exit_refresh", "8x8_bank2_cold_b5") > min(_arm_score("E1_static_fullwidth_distill", "8x8_bank2_cold_b5"), _arm_score("E2_valueboot_exit_frozen_belief", "8x8_bank2_cold_b5"))
        or _arm_score("E3_full_exit_refresh") > min(_arm_score("E1_static_fullwidth_distill"), _arm_score("E2_valueboot_exit_frozen_belief"))
    )
    run_arms = list(primary_arms)
    if e3_beats:
        print("[Stage 1 dev64] E3 beat E1/E2 -> triggering mandatory E3b_extra_random_belief_ctrl!", flush=True)
        _run_arm("E3b_extra_random_belief_ctrl")
        run_arms.append("E3b_extra_random_belief_ctrl")

    # Build dev64 summary CSV & raw per-board JSON (including paired Delta_70 contrast!)
    csv_rows = []
    boards_out: dict[str, dict] = {}
    for arm in run_arms:
        boards_out[arm] = {"incumbent_final": {}, "by_gen": {}}
        for sname in SUITE_ORDER:
            ps = [all_res[arm][str(s)]["final_incumbent_eval"][sname]["scores"] for s in SEEDS]
            g0_ps = [gen0_dev[sname]["per_seed"][str(s)] for s in SEEDS]
            nb = len(ps[0])
            mv = statistics.mean(statistics.mean(a) for a in ps)
            gv = statistics.mean(statistics.mean(a) for a in g0_ps)
            diff_ps = [[ps[si][i] - g0_ps[si][i] for i in range(nb)] for si in range(5)]
            _, clo, chi = crossed_seed_board_bootstrap_ci(diff_ps, [0.0] * nb)
            _, tlo, thi = seed_level_paired_t_ci(diff_ps, [0.0] * nb)

            row = {
                "arm": arm,
                "suite": sname,
                "n_boards": nb,
                "ret": round(mv, 5),
                "min_seed": round(min(statistics.mean(a) for a in ps), 5),
                "max_seed": round(max(statistics.mean(a) for a in ps), 5),
                "gen0_ret": round(gv, 5),
                "delta_vs_gen0_pp": round((mv - gv) * 100.0, 3),
                "ci95_crossed_vs_gen0_pp": _fmt_ci(clo, chi),
                "ci95_seed_t_vs_gen0_pp": _fmt_ci(tlo, thi),
                "step2_repeat_rate": round(statistics.mean(all_res[arm][str(s)]["final_incumbent_eval"][sname]["step2_repeat"] for s in SEEDS), 4),
                "delta70_pp": "",
                "ci95_seed_t_delta70_pp": "",
            }
            if sname == "8x8_bank2_cold_b5":
                t_ps = [lb3_dev[str(s)] for s in SEEDS]
                d70_ps = [[ps[si][i] - 0.30 * g0_ps[si][i] - 0.70 * t_ps[si][i] for i in range(nb)] for si in range(5)]
                d70_m, d70_lo, d70_hi = seed_level_paired_t_ci(d70_ps, [0.0] * nb)
                row["delta70_pp"] = round(d70_m * 100.0, 3)
                row["ci95_seed_t_delta70_pp"] = _fmt_ci(d70_lo, d70_hi)
            csv_rows.append(row)
            boards_out[arm]["incumbent_final"][sname] = {"per_seed": {str(s): [round(x, 6) for x in all_res[arm][str(s)]["final_incumbent_eval"][sname]["scores"]] for s in SEEDS}}

        for g in range(n_gens + 1):
            boards_out[arm]["by_gen"][f"gen{g}"] = {
                sname: {str(s): [round(x, 6) for x in all_res[arm][str(s)]["generations"][g]["eval"][sname]["scores"]] for s in SEEDS}
                for sname in SUITE_ORDER
            }

    p_csv = OUT_EXIT / "exit_dev64_ablations.csv"
    with p_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    (OUT_EXIT / "exit_dev64_boards.json").write_text(json.dumps(boards_out), encoding="utf-8")

    # Select winning arm strictly on dev64 (highest cold Delta_70 among arms with zero protected regression > -1.0 pp vs Gen0)
    eligible = []
    for arm in run_arms:
        if arm == "E0_continued_ordinary":
            continue
        worst_prot = min(
            (statistics.mean(all_res[arm][str(s)]["final_incumbent_eval"][sn]["mean"] for s in SEEDS)
             - statistics.mean(statistics.mean(gen0_dev[sn]["per_seed"][str(s)]) for s in SEEDS)) * 100.0
            for sn in SUITE_ORDER[1:]
        )
        cold_m = _arm_score(arm, "8x8_bank2_cold_b5")
        eq5_m = _arm_score(arm)
        eligible.append((worst_prot >= -1.0, eq5_m, cold_m, arm, worst_prot))
    eligible.sort(reverse=True)
    winner_arm = eligible[0][3]

    # Save concise compute & rollback ledger (without giant score lists)
    ledger_out = {
        "winner_selected_on_dev64": winner_arm,
        "selection_ranking": [
            {"arm": a, "prot_ok": ok, "eq5_pct": round(eq * 100, 3), "cold_pct": round(cm * 100, 3), "worst_prot_vs_gen0_pp": round(wp, 3)}
            for ok, eq, cm, a, wp in eligible
        ],
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
        "arms": {
            arm: {
                str(s): {
                    "elapsed_sec": all_res[arm][str(s)]["elapsed_sec"],
                    "generations": [
                        {k: v for k, v in g_rec.items() if k != "eval"}
                        for g_rec in all_res[arm][str(s)]["generations"]
                    ],
                }
                for s in SEEDS
            }
            for arm in run_arms
        },
    }
    (OUT_EXIT / "exit_dev64_ledger.json").write_text(json.dumps(ledger_out, indent=2) + "\n", encoding="utf-8")
    if cache_p.exists():
        cache_p.unlink()
    print(f"\nSTAGE 1 DEV64 COMPLETE ({ledger_out['total_elapsed_sec']}s). Dev-selected winner: {winner_arm}", flush=True)
    for item in ledger_out["selection_ranking"]:
        print(" ", item, flush=True)
    return ledger_out


# ---------------------------------------------------------------------------
# 4. ONE-SHOT LOCKED CONFIRMATION ON confirm128_v3 (NEVER RE-RUN!)
# ---------------------------------------------------------------------------
def _worker_confirm_v3_seed(args: tuple) -> dict[str, Any]:
    seed, winner_arm, suites_v3 = args
    torch.set_num_threads(1)
    device = torch.device("cpu")
    bnet0, gen0_p, _ = _load_gen0_pair(seed, device)
    ckpt_dir = OUT_EXIT / "checkpoints" / winner_arm
    uses_refreshed_b = winner_arm in ("E3_full_exit_refresh", "E3b_extra_random_belief_ctrl")

    def _load_p(path: Path) -> CorrBankPlanner:
        pl = CorrBankPlanner(d_cell=64, d_plan=64, ff=128, n_blocks=2).eval()
        pl.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
        return pl

    def _load_b(path: Path) -> CorrBankBeliefNet:
        bn = CorrBankBeliefNet(d=64, ff=160, depth=3).eval()
        bn.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
        return bn

    # Evaluate Gen 0, Gen 1, Gen 2, Gen 3, AND preselected final incumbent together on identical confirm128_v3 boards!
    models: dict[str, tuple[CorrBankBeliefNet, CorrBankPlanner]] = {
        "gen0_0search": (bnet0, gen0_p),
    }
    for g in (1, 2, 3):
        pl_g = _load_p(ckpt_dir / f"{winner_arm}_planner_gen{g}-seed{seed}.pt")
        bn_g = _load_b(ckpt_dir / f"{winner_arm}_belief_gen{g}-seed{seed}.pt") if uses_refreshed_b else bnet0
        models[f"exit_gen{g}_0search"] = (bn_g, pl_g)
    pl_inc = _load_p(ckpt_dir / f"{winner_arm}_incumbent_final-seed{seed}.pt")
    bn_inc = _load_b(ckpt_dir / f"{winner_arm}_belief_incumbent_final-seed{seed}.pt") if uses_refreshed_b else bnet0
    models["exit_final_0search"] = (bn_inc, pl_inc)

    out: dict[str, Any] = {"seed": seed, "neural": {}, "teacher_lb3": {}, "fitted_joint_0search": {}}
    for mkey, (bn, pl) in models.items():
        out["neural"][mkey] = eval_planner_on_split(bn, pl, suites_v3, device)

    # Original full-width LB-3Step(Belief_0) teacher T (NEVER lowered!) on cold 8x8 (plus all 8x8 suites!)
    for sname in ("8x8_bank2_cold_b5", "8x8_bank2_cal1_b4", "8x8_cost_coupled_cal1_b4"):
        cfg = suites_v3[sname]
        nb = int(cfg["n_boards"])
        m, c, bk, _, _, ce, cn = sample_corr_bank_boards(
            nb, 8, 8, torch.Generator().manual_seed(int(cfg["seed"])),
            cfg["cost_regime"], 2, int(cfg["k_cal_single"]), bool(cfg["cost_coupled"]),
        )
        t_scores = [
            evaluate_corr_learned_belief_lookahead(bnet0, m[i], c[i], bk[i], ce[i], cn[i], int(cfg["budget"]), 2, 3, branch_k=None)["expected_return"]
            for i in range(nb)
        ]
        out["teacher_lb3"][sname] = t_scores

    # Data-fitted 2-bank classical comparator Fitted Joint 0-search on the 4 two-bank suites
    fit_p = fit_corr_two_bank_moments(seed=seed)
    for sname in SUITE_ORDER[:4]:
        cfg = suites_v3[sname]
        nb = int(cfg["n_boards"])
        sz = int(cfg["size"])
        m, c, bk, _, _, ce, cn = sample_corr_bank_boards(
            nb, sz, sz, torch.Generator().manual_seed(int(cfg["seed"])),
            cfg["cost_regime"], 2, int(cfg["k_cal_single"]), bool(cfg["cost_coupled"]),
        )
        fj = [
            evaluate_fitted_two_bank_on_corr(
                m[i], c[i], bk[i], ce[i], cn[i], int(cfg["budget"]),
                fit_p["lo"], fit_p["hi"], fit_p["rho"], mode="0search",
            )["expected_return"]
            for i in range(nb)
        ]
        out["fitted_joint_0search"][sname] = fj

    return out


def _worker_confirm_v3_classical(args: tuple) -> tuple[str, dict[str, list[float]]]:
    sname, cfg = args
    torch.set_num_threads(1)
    nb = int(cfg["n_boards"])
    sz = int(cfg["size"])
    nbk = int(cfg["n_banks"])
    bud = int(cfg["budget"])
    m, c, bk, _, _, ce, cn = sample_corr_bank_boards(
        nb, sz, sz, torch.Generator().manual_seed(int(cfg["seed"])),
        cfg["cost_regime"], nbk, int(cfg["k_cal_single"]), bool(cfg["cost_coupled"]),
    )
    bg12 = [evaluate_bankgrid_on_corr(m[i], c[i], bk[i], ce[i], cn[i], bud, mode="s12", n_banks=nbk)["expected_return"] for i in range(nb)]
    res: dict[str, list[float]] = {"bankgrid_voi_eig_srch12": bg12}
    if sz <= 9:
        dp = [float(solve_exact_corr_dp(m[i], c[i], bk[i], ce[i], cn[i], bud, n_banks=nbk)[0]) for i in range(nb)]
        res["exact_joint_corr_dp"] = dp
    return sname, res


def run_confirm_v3(winner_arm: str | None = None) -> dict[str, Any]:
    """Execute the pre-registered ONE-SHOT locked confirmation evaluation on `confirm128_v3`."""
    mp = ROOT / "results" / "split_manifest.json"
    man = json.loads(mp.read_text(encoding="utf-8"))
    sp = man["splits"]["phase_b5_4_corr_confirm128_v3"]
    if sp.get("status") != "prereg_unopened_locked":
        raise RuntimeError(f"REFUSING TO RE-OPEN confirm128_v3! Current status={sp.get('status')!r}")

    if winner_arm is None:
        ledger = json.loads((OUT_EXIT / "exit_dev64_ledger.json").read_text(encoding="utf-8"))
        winner_arm = str(ledger["winner_selected_on_dev64"])

    t0 = time.perf_counter()
    suites_v3 = sp["suites"]
    print(f"OPENING LOCKED confirm128_v3 ONCE for preselected winner={winner_arm}...", flush=True)

    # Verify exact board digests before evaluating
    for sname, cfg in suites_v3.items():
        m, c, bk, _, _, ce, cn = sample_corr_bank_boards(
            int(cfg["n_boards"]), int(cfg["size"]), int(cfg["size"]),
            torch.Generator().manual_seed(int(cfg["seed"])),
            cfg["cost_regime"], int(cfg["n_banks"]), int(cfg["k_cal_single"]), bool(cfg["cost_coupled"]),
        )
        dig = _corr_boards_digest(m, c, bk, ce, cn)
        assert dig == cfg["boards_sha256"], f"Digest mismatch on {sname}: {dig} != {cfg['boards_sha256']}"

    seed_res: dict[int, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=5) as ex:
        for r in ex.map(_worker_confirm_v3_seed, [(s, winner_arm, suites_v3) for s in SEEDS]):
            seed_res[r["seed"]] = r
            cold_f = r["neural"]["exit_final_0search"]["8x8_bank2_cold_b5"]["mean"] * 100.0
            cold_g0 = r["neural"]["gen0_0search"]["8x8_bank2_cold_b5"]["mean"] * 100.0
            cold_t = statistics.mean(r["teacher_lb3"]["8x8_bank2_cold_b5"]) * 100.0
            print(f"  confirm128_v3 s={r['seed']}: Gen0={cold_g0:.2f}% -> ExIt={cold_f:.2f}% (LB3 Teacher={cold_t:.2f}%)", flush=True)

    classical_res: dict[str, dict[str, list[float]]] = {}
    with ProcessPoolExecutor(max_workers=5) as ex:
        for sname, cr in ex.map(_worker_confirm_v3_classical, [(sn, suites_v3[sn]) for sn in SUITE_ORDER]):
            classical_res[sname] = cr

    csv_rows = []
    boards_out: dict[str, Any] = {}
    for sname in SUITE_ORDER:
        cfg = suites_v3[sname]
        nb = int(cfg["n_boards"])
        g0_ps = [seed_res[s]["neural"]["gen0_0search"][sname]["scores"] for s in SEEDS]
        g1_ps = [seed_res[s]["neural"]["exit_gen1_0search"][sname]["scores"] for s in SEEDS]
        g2_ps = [seed_res[s]["neural"]["exit_gen2_0search"][sname]["scores"] for s in SEEDS]
        g3_ps = [seed_res[s]["neural"]["exit_gen3_0search"][sname]["scores"] for s in SEEDS]
        pf_ps = [seed_res[s]["neural"]["exit_final_0search"][sname]["scores"] for s in SEEDS]
        bg12 = classical_res[sname]["bankgrid_voi_eig_srch12"]

        def _mean_ps(ps_list):
            return statistics.mean(statistics.mean(a) for a in ps_list)

        def _board_avg(ps_list):
            return [round(statistics.mean(ps_list[si][i] for si in range(5)), 6) for i in range(nb)]

        diff_g0 = [[pf_ps[si][i] - g0_ps[si][i] for i in range(nb)] for si in range(5)]
        _, clo_g0, chi_g0 = crossed_seed_board_bootstrap_ci(diff_g0, [0.0] * nb)
        _, tlo_g0, thi_g0 = seed_level_paired_t_ci(diff_g0, [0.0] * nb)

        _, clo_bg, chi_bg = crossed_seed_board_bootstrap_ci(pf_ps, bg12)
        _, tlo_bg, thi_bg = seed_level_paired_t_ci(pf_ps, bg12)

        row: dict[str, Any] = {
            "suite": sname,
            "winner_arm": winner_arm,
            "n_boards": nb,
            "n_seeds": len(SEEDS),
            "boards_sha256": cfg["boards_sha256"],
            "gen0_0search_ret": round(_mean_ps(g0_ps), 5),
            "exit_gen1_0search_ret": round(_mean_ps(g1_ps), 5),
            "exit_gen2_0search_ret": round(_mean_ps(g2_ps), 5),
            "exit_gen3_0search_ret": round(_mean_ps(g3_ps), 5),
            "exit_final_0search_ret": round(_mean_ps(pf_ps), 5),
            "exit_final_min_seed": round(min(statistics.mean(a) for a in pf_ps), 5),
            "exit_final_max_seed": round(max(statistics.mean(a) for a in pf_ps), 5),
            "exit_final_step2_repeat": round(statistics.mean(seed_res[s]["neural"]["exit_final_0search"][sname]["step2_repeat"] for s in SEEDS), 4),
            "bankgrid_voi_eig_srch12_ret": round(statistics.mean(bg12), 5),
            "fitted_joint_0search_ret": "",
            "teacher_lb3_ret": "",
            "exact_joint_corr_dp_ret": "",
            "delta_exit_vs_gen0_pp": round((_mean_ps(pf_ps) - _mean_ps(g0_ps)) * 100.0, 3),
            "ci95_crossed_exit_vs_gen0_pp": _fmt_ci(clo_g0, chi_g0),
            "ci95_seed_t_exit_vs_gen0_pp": _fmt_ci(tlo_g0, thi_g0),
            "ci95_crossed_exit_vs_bg12_pp": _fmt_ci(clo_bg, chi_bg),
            "ci95_seed_t_exit_vs_bg12_pp": _fmt_ci(tlo_bg, thi_bg),
            "delta_exit_vs_fitted_joint_pp": "",
            "ci95_seed_t_exit_vs_fitted_joint_pp": "",
            "gap_closure_pct": "",
            "delta70_pp": "",
            "ci95_crossed_delta70_pp": "",
            "ci95_seed_t_delta70_pp": "",
        }

        b_entry: dict[str, Any] = {
            "n_boards": nb,
            "seed": int(cfg["seed"]),
            "boards_sha256": cfg["boards_sha256"],
            "bankgrid_voi_eig_srch12": [round(x, 6) for x in bg12],
            "gen0_0search": _board_avg(g0_ps),
            "exit_gen1_0search": _board_avg(g1_ps),
            "exit_gen2_0search": _board_avg(g2_ps),
            "exit_gen3_0search": _board_avg(g3_ps),
            "exit_final_0search": _board_avg(pf_ps),
            "per_seed": {
                "gen0_0search": {str(s): [round(x, 6) for x in seed_res[s]["neural"]["gen0_0search"][sname]["scores"]] for s in SEEDS},
                "exit_gen1_0search": {str(s): [round(x, 6) for x in seed_res[s]["neural"]["exit_gen1_0search"][sname]["scores"]] for s in SEEDS},
                "exit_gen2_0search": {str(s): [round(x, 6) for x in seed_res[s]["neural"]["exit_gen2_0search"][sname]["scores"]] for s in SEEDS},
                "exit_gen3_0search": {str(s): [round(x, 6) for x in seed_res[s]["neural"]["exit_gen3_0search"][sname]["scores"]] for s in SEEDS},
                "exit_final_0search": {str(s): [round(x, 6) for x in seed_res[s]["neural"]["exit_final_0search"][sname]["scores"]] for s in SEEDS},
            },
        }

        if sname in seed_res[SEEDS[0]]["fitted_joint_0search"]:
            fj_ps = [seed_res[s]["fitted_joint_0search"][sname] for s in SEEDS]
            row["fitted_joint_0search_ret"] = round(_mean_ps(fj_ps), 5)
            diff_fj = [[pf_ps[si][i] - fj_ps[si][i] for i in range(nb)] for si in range(5)]
            _, tlo_fj, thi_fj = seed_level_paired_t_ci(diff_fj, [0.0] * nb)
            row["delta_exit_vs_fitted_joint_pp"] = round((_mean_ps(pf_ps) - _mean_ps(fj_ps)) * 100.0, 3)
            row["ci95_seed_t_exit_vs_fitted_joint_pp"] = _fmt_ci(tlo_fj, thi_fj)
            b_entry["fitted_joint_0search"] = _board_avg(fj_ps)
            b_entry["per_seed"]["fitted_joint_0search"] = {str(s): [round(x, 6) for x in seed_res[s]["fitted_joint_0search"][sname]] for s in SEEDS}

        if sname in seed_res[SEEDS[0]]["teacher_lb3"]:
            t_ps = [seed_res[s]["teacher_lb3"][sname] for s in SEEDS]
            t_mean = _mean_ps(t_ps)
            g_mean = _mean_ps(g0_ps)
            p_mean = _mean_ps(pf_ps)
            row["teacher_lb3_ret"] = round(t_mean, 5)
            if t_mean > g_mean + 1e-6:
                row["gap_closure_pct"] = round(100.0 * (p_mean - g_mean) / (t_mean - g_mean), 2)
            d70_ps = [[pf_ps[si][i] - 0.30 * g0_ps[si][i] - 0.70 * t_ps[si][i] for i in range(nb)] for si in range(5)]
            d70_m, d70_clo, d70_chi = crossed_seed_board_bootstrap_ci(d70_ps, [0.0] * nb)
            _, d70_tlo, d70_thi = seed_level_paired_t_ci(d70_ps, [0.0] * nb)
            row["delta70_pp"] = round(d70_m * 100.0, 3)
            row["ci95_crossed_delta70_pp"] = _fmt_ci(d70_clo, d70_chi)
            row["ci95_seed_t_delta70_pp"] = _fmt_ci(d70_tlo, d70_thi)
            b_entry["teacher_lb3"] = _board_avg(t_ps)
            b_entry["per_seed"]["teacher_lb3"] = {str(s): [round(x, 6) for x in seed_res[s]["teacher_lb3"][sname]] for s in SEEDS}

        if "exact_joint_corr_dp" in classical_res[sname]:
            dp_a = classical_res[sname]["exact_joint_corr_dp"]
            row["exact_joint_corr_dp_ret"] = round(statistics.mean(dp_a), 5)
            b_entry["exact_joint_corr_dp"] = [round(x, 6) for x in dp_a]

        csv_rows.append(row)
        boards_out[sname] = b_entry

    p_csv = OUT_EXIT / "exit_confirm128_v3.csv"
    with p_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    (OUT_EXIT / "exit_confirm128_v3_boards.json").write_text(json.dumps(boards_out), encoding="utf-8")

    # Log one-shot confirmation access in split_manifest.json (permanently sealing confirm128_v3!)
    sp["status"] = "prereg_locked_confirm_v3_evaluated"
    sp["winner_arm"] = winner_arm
    sp["eval_access_log"].append({
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "winner_arm": winner_arm,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "cold_delta70_pp": csv_rows[0]["delta70_pp"],
        "cold_exit_ret": csv_rows[0]["exit_final_0search_ret"],
    })
    mp.write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    print(f"\nLOCKED confirm128_v3 COMPLETE & SEALED ({time.perf_counter()-t0:.1f}s)!", flush=True)
    for r in csv_rows:
        print(
            f"  {r['suite']:26s} | G0={r['gen0_0search_ret']*100:5.2f}% -> G1={r['exit_gen1_0search_ret']*100:5.2f}% "
            f"G2={r['exit_gen2_0search_ret']*100:5.2f}% G3={r['exit_gen3_0search_ret']*100:5.2f}% | "
            f"Final={r['exit_final_0search_ret']*100:5.2f}% (dG0={r['delta_exit_vs_gen0_pp']:+.2f}pp) | "
            f"BG12={r['bankgrid_voi_eig_srch12_ret']*100:5.2f}% | FJ0={r['fitted_joint_0search_ret']} | d70={r['delta70_pp']} {r['ci95_seed_t_delta70_pp']}",
            flush=True,
        )
    return {"rows": csv_rows}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--step", choices=["diag", "train_dev", "confirm_v3"], required=True)
    ap.add_argument("--gens", type=int, default=3)
    ap.add_argument("--boards-per-spec", type=int, default=30)
    ap.add_argument("--winner-arm", type=str, default=None)
    args = ap.parse_args(argv)
    if args.step == "diag":
        run_diagnostics()
    elif args.step == "train_dev":
        run_train_dev(n_gens=args.gens, boards_per_spec=args.boards_per_spec)
    elif args.step == "confirm_v3":
        run_confirm_v3(winner_arm=args.winner_arm)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
