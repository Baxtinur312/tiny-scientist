"""Physically Isolated Training-Only Search Engine for Stage 1 ExIt (`src/corr_exit_search.py`).

STRICT GATE-10 PURITY GUARANTEE:
- This module NEVER imports or calls any exact-Bayes, exact-DP, or simulator-truth function
  (`exact_corr_step_posterior`, `solve_exact_corr_dp`, `init_corr_joint_p`, `eps`, `z_clean`).
- Every search target (`q_actions`, `q_stop`, `v_root`, `evaluated_mask`) is computed SOLELY
  from observable board inputs `(m, cost, bank, cal_eq, cal_neq, n0, n1, rem)` using the
  learned `CorrBankBeliefNet` (and optionally `CorrBankPlanner` for value-head leaf bootstrap
  or learned deeper shortlist on >=10x10 boards).
"""

from __future__ import annotations

import math
import time
from typing import Any

import torch

from src.corr_unknown import CorrBankBeliefNet, CorrBankPlanner


@torch.no_grad()
def search_corr_learned_belief_targets(
    bnet: CorrBankBeliefNet,
    m: torch.Tensor,
    cost: torch.Tensor,
    bank: torch.Tensor,
    cal_eq: torch.Tensor,
    cal_neq: torch.Tensor,
    n0: tuple[int, ...],
    n1: tuple[int, ...],
    rem: int,
    lookahead_depth: int = 3,
    branch_k: int | None = None,
    root_full_width: bool = True,
    shortlist_planner: CorrBankPlanner | None = None,
    leaf_value_planner: CorrBankPlanner | None = None,
    allow_stop: bool = True,
    device: torch.device = torch.device("cpu"),
    pred_cache: dict[tuple[tuple[int, ...], tuple[int, ...]], tuple[list[float], list[float], torch.Tensor | None]] | None = None,
    value_cache: dict[tuple[tuple[int, ...], tuple[int, ...], int], float] | None = None,
    shortlist_cache: dict[tuple[tuple[int, ...], tuple[int, ...], int], list[int]] | None = None,
    batch_size: int = 256,
) -> dict[str, Any]:
    """Compute training-only lookahead targets `(q_actions, q_stop, v_root, evaluated_mask)` from observable history.

    - On 8x8 (`branch_k=None`): 100% exhaustive full-width lookahead over all legal probes including repeats.
    - When `branch_k is not None` and `root_full_width=True`: evaluates ALL legal actions at root and
      prunes only below the root using `shortlist_planner` (learned Policy_g) or 1-step sharpness*entropy heuristic.
    - When `leaf_value_planner is not None`: bootstraps non-terminal depth-0 leaves with `max(max(cp), V_g(s_leaf))`,
      clamped in `[max(cp), 1.0]`, enabling genuine multi-generation ExIt feedback beyond static depth-3.
    - Never assigns 0 to omitted actions: `evaluated_mask[r]` is False for any illegal or un-evaluated action.
    """
    t0 = time.perf_counter()
    nr, nc = int(m.shape[0]), int(m.shape[1])
    m_rows = m.tolist()
    costs = [int(x) for x in cost.tolist()]
    m_dev = m.unsqueeze(0).to(device)
    bk_dev = bank.unsqueeze(0).to(device)
    ce_dev = cal_eq.unsqueeze(0).to(device)
    cn_dev = cal_neq.unsqueeze(0).to(device)
    co_dev = cost.unsqueeze(0).to(device)

    cache = pred_cache if pred_cache is not None else {}
    v_cache = value_cache if value_cache is not None else {}
    s_cache = shortlist_cache if shortlist_cache is not None else {}
    belief_forwards = 0
    planner_forwards = 0

    def ensure_belief(state_keys: list[tuple[tuple[int, ...], tuple[int, ...]]], require_cells: bool = False) -> None:
        nonlocal belief_forwards
        missing = [
            k for k in state_keys
            if (k not in cache) or (require_cells and cache[k][2] is None)
        ]
        if not missing:
            return
        # Deduplicate while preserving order
        uniq = list(dict.fromkeys(missing))
        for s_idx in range(0, len(uniq), batch_size):
            chunk = uniq[s_idx : s_idx + batch_size]
            bs = len(chunk)
            n0_t = torch.tensor([k[0] for k in chunk], dtype=torch.long, device=device)
            n1_t = torch.tensor([k[1] for k in chunk], dtype=torch.long, device=device)
            if require_cells:
                rl, cl, cells, _ = bnet.forward_with_cells(
                    m_dev.expand(bs, -1, -1), bk_dev.expand(bs, -1),
                    n0_t, n1_t, ce_dev.expand(bs, -1), cn_dev.expand(bs, -1), co_dev.expand(bs, -1),
                )
                cells_cpu = cells.detach().cpu()
            else:
                rl, cl = bnet(
                    m_dev.expand(bs, -1, -1), bk_dev.expand(bs, -1),
                    n0_t, n1_t, ce_dev.expand(bs, -1), cn_dev.expand(bs, -1), co_dev.expand(bs, -1),
                )
                cells_cpu = None
            rps = rl.sigmoid().cpu().tolist()
            cps = cl.softmax(dim=-1).cpu().tolist()
            belief_forwards += bs
            for bi, k in enumerate(chunk):
                prev_cells = cache[k][2] if k in cache else None
                cache[k] = (rps[bi], cps[bi], cells_cpu[bi] if cells_cpu is not None else prev_cells)

    def ensure_leaf_values(items: list[tuple[tuple[int, ...], tuple[int, ...], int]]) -> None:
        nonlocal planner_forwards
        if leaf_value_planner is None or not items:
            return
        missing = [it for it in dict.fromkeys(items) if it not in v_cache]
        if not missing:
            return
        ensure_belief([(a, b) for a, b, _ in missing], require_cells=True)
        for s_idx in range(0, len(missing), batch_size):
            chunk = missing[s_idx : s_idx + batch_size]
            bs = len(chunk)
            n0_t = torch.tensor([k[0] for k in chunk], dtype=torch.long, device=device)
            n1_t = torch.tensor([k[1] for k in chunk], dtype=torch.long, device=device)
            bud_t = torch.tensor([k[2] for k in chunk], dtype=torch.long, device=device)
            leg_t = co_dev.expand(bs, -1) <= bud_t[:, None]
            cells_t = torch.stack([cache[(k[0], k[1])][2] for k in chunk], dim=0).to(device)
            rp_t = torch.tensor([cache[(k[0], k[1])][0] for k in chunk], dtype=torch.float32, device=device)
            cp_t = torch.tensor([cache[(k[0], k[1])][1] for k in chunk], dtype=torch.float32, device=device)
            _, vp = leaf_value_planner(
                m_dev.expand(bs, -1, -1), bk_dev.expand(bs, -1),
                n0_t, n1_t, ce_dev.expand(bs, -1), cn_dev.expand(bs, -1),
                cells_t, rp_t, cp_t, co_dev.expand(bs, -1), bud_t, leg_t,
            )
            vp_list = vp.detach().cpu().tolist()
            planner_forwards += bs
            for k, v_raw in zip(chunk, vp_list):
                cp_k = cache[(k[0], k[1])][1]
                stop_v = max(cp_k)
                # Value head cannot legally underestimate immediate STOP return or exceed 1.0
                v_cache[k] = min(1.0, max(stop_v, float(v_raw)))

    def ensure_shortlist(items: list[tuple[tuple[int, ...], tuple[int, ...], int]], k_cap: int) -> None:
        nonlocal planner_forwards
        if not items:
            return
        missing = [it for it in dict.fromkeys(items) if it not in s_cache]
        if not missing:
            return
        ensure_belief([(a, b) for a, b, _ in missing], require_cells=(shortlist_planner is not None))
        if shortlist_planner is not None:
            for s_idx in range(0, len(missing), batch_size):
                chunk = missing[s_idx : s_idx + batch_size]
                bs = len(chunk)
                n0_t = torch.tensor([k[0] for k in chunk], dtype=torch.long, device=device)
                n1_t = torch.tensor([k[1] for k in chunk], dtype=torch.long, device=device)
                bud_t = torch.tensor([k[2] for k in chunk], dtype=torch.long, device=device)
                leg_t = co_dev.expand(bs, -1) <= bud_t[:, None]
                cells_t = torch.stack([cache[(k[0], k[1])][2] for k in chunk], dim=0).to(device)
                rp_t = torch.tensor([cache[(k[0], k[1])][0] for k in chunk], dtype=torch.float32, device=device)
                cp_t = torch.tensor([cache[(k[0], k[1])][1] for k in chunk], dtype=torch.float32, device=device)
                lg, _ = shortlist_planner(
                    m_dev.expand(bs, -1, -1), bk_dev.expand(bs, -1),
                    n0_t, n1_t, ce_dev.expand(bs, -1), cn_dev.expand(bs, -1),
                    cells_t, rp_t, cp_t, co_dev.expand(bs, -1), bud_t, leg_t,
                )
                lg_cpu = lg.masked_fill(~leg_t, -1e9).detach().cpu().tolist()
                planner_forwards += bs
                for k, row_scores in zip(chunk, lg_cpu):
                    legal = [r for r in range(nr) if costs[r] <= k[2]]
                    if len(legal) <= k_cap:
                        s_cache[k] = legal
                    else:
                        legal_sorted = sorted(legal, key=lambda r: (-row_scores[r], r))
                        s_cache[k] = legal_sorted[:k_cap]
        else:
            for k in missing:
                sn0, sn1, srem = k
                legal = [r for r in range(nr) if costs[r] <= srem]
                if len(legal) <= k_cap:
                    s_cache[k] = legal
                    continue
                rp, cp, _ = cache[(sn0, sn1)]
                scored = []
                for r in legal:
                    mu_r = sum(cp[h] for h in range(nc) if m_rows[r][h] == 1)
                    sharp = min(1.2, max(0.1, abs(2.0 * rp[r] - 1.0) / max(abs(2.0 * mu_r - 1.0), 0.15)))
                    mc = min(1.0 - 1e-5, max(1e-5, mu_r))
                    h_mu = -(mc * math.log2(mc) + (1.0 - mc) * math.log2(1.0 - mc))
                    scored.append(((h_mu * sharp) / float(costs[r]), -r, r))
                scored.sort(reverse=True)
                s_cache[k] = [x[2] for x in scored[:k_cap]]

    d_eff = min(int(lookahead_depth), int(rem))
    # Level-by-level BFS frontier collection for fast batched belief + value + shortlist passes
    frontier: set[tuple[tuple[int, ...], tuple[int, ...], int]] = {(n0, n1, rem)}
    all_belief_states: set[tuple[tuple[int, ...], tuple[int, ...]]] = {(n0, n1)}
    nonterminal_leaves: set[tuple[tuple[int, ...], tuple[int, ...], int]] = set()

    for depth_idx in range(d_eff):
        use_prune = (branch_k is not None) and (not (depth_idx == 0 and root_full_width))
        if use_prune:
            ensure_shortlist(list(frontier), int(branch_k))
        nxt: set[tuple[tuple[int, ...], tuple[int, ...], int]] = set()
        for sn0, sn1, srem in frontier:
            legal = [r for r in range(nr) if costs[r] <= srem]
            if not legal:
                continue
            cand = s_cache[(sn0, sn1, srem)] if use_prune else legal
            for r in cand:
                cr = costs[r]
                nrem = srem - cr
                s1 = (sn0, sn1[:r] + (sn1[r] + 1,) + sn1[r + 1:], nrem)
                s0 = (sn0[:r] + (sn0[r] + 1,) + sn0[r + 1:], sn1, nrem)
                all_belief_states.add((s1[0], s1[1]))
                all_belief_states.add((s0[0], s0[1]))
                nxt.add(s1)
                nxt.add(s0)
        frontier = nxt
        if not frontier:
            break

    ensure_belief(list(all_belief_states))
    if leaf_value_planner is not None and frontier:
        for sn0, sn1, srem in frontier:
            if any(costs[r] <= srem for r in range(nr)):
                nonterminal_leaves.add((sn0, sn1, srem))
        ensure_leaf_values(list(nonterminal_leaves))

    memo: dict[tuple[tuple[int, ...], tuple[int, ...], int, int, bool], float] = {}

    def solve_val(sn0: tuple[int, ...], sn1: tuple[int, ...], srem: int, d_left: int, is_root: bool) -> float:
        mk = (sn0, sn1, srem, d_left, is_root)
        hit = memo.get(mk)
        if hit is not None:
            return hit
        rp, cp, _ = cache[(sn0, sn1)]
        stop_v = max(cp)
        legal = [r for r in range(nr) if costs[r] <= srem]
        if not legal:
            memo[mk] = stop_v
            return stop_v
        if d_left <= 0:
            val = v_cache.get((sn0, sn1, srem), stop_v) if leaf_value_planner is not None else stop_v
            memo[mk] = val
            return val
        use_prune = (branch_k is not None) and (not (is_root and root_full_width))
        cand = s_cache[(sn0, sn1, srem)] if use_prune else legal
        best = stop_v if allow_stop else -1.0
        for r in cand:
            cr = costs[r]
            q1 = min(max(rp[r], 1e-6), 1.0 - 1e-6)
            n1_1 = sn1[:r] + (sn1[r] + 1,) + sn1[r + 1:]
            n0_0 = sn0[:r] + (sn0[r] + 1,) + sn0[r + 1:]
            ev = q1 * solve_val(sn0, n1_1, srem - cr, d_left - 1, False) + (1.0 - q1) * solve_val(n0_0, sn1, srem - cr, d_left - 1, False)
            if ev > best:
                best = ev
        memo[mk] = best
        return best

    # Root action scoring
    rp_r, cp_r, _ = cache[(n0, n1)]
    q_stop = max(cp_r)
    legal_root = [r for r in range(nr) if costs[r] <= rem]
    use_root_prune = (branch_k is not None) and (not root_full_width)
    if use_root_prune:
        ensure_shortlist([(n0, n1, rem)], int(branch_k))
    cand_root = s_cache[(n0, n1, rem)] if use_root_prune else legal_root

    q_actions = [-1.0] * nr
    eig_scores = [0.0] * nr
    evaluated_mask = [False] * nr
    h_cur = -sum(x * math.log2(x) for x in cp_r if x > 1e-12)

    best_a = -1 if allow_stop else (cand_root[0] if cand_root else -1)
    best_v = q_stop if allow_stop else -1.0
    best_key = (round(best_v, 9), -1e9, -1)

    for r in cand_root:
        cr = costs[r]
        q1 = min(max(rp_r[r], 1e-6), 1.0 - 1e-6)
        q0 = 1.0 - q1
        n1_1 = n1[:r] + (n1[r] + 1,) + n1[r + 1:]
        n0_0 = n0[:r] + (n0[r] + 1,) + n0[r + 1:]
        if d_eff >= 1:
            v1 = solve_val(n0, n1_1, rem - cr, d_eff - 1, False)
            v0 = solve_val(n0_0, n1, rem - cr, d_eff - 1, False)
        else:
            v1 = max(cache[(n0, n1_1)][1])
            v0 = max(cache[(n0_0, n1)][1])
        ev = q1 * v1 + q0 * v0
        _, cp1, _ = cache[(n0, n1_1)]
        _, cp0, _ = cache[(n0_0, n1)]
        h1 = -sum(x * math.log2(x) for x in cp1 if x > 1e-12)
        h0 = -sum(x * math.log2(x) for x in cp0 if x > 1e-12)
        eig = (h_cur - (q1 * h1 + q0 * h0)) / float(cr)
        q_actions[r] = ev
        eig_scores[r] = eig
        evaluated_mask[r] = True
        ck = (round(ev, 9), round(eig, 9), -r)
        if ck > best_key:
            best_key = ck
            best_v = ev
            best_a = r

    return {
        "q_actions": q_actions,
        "eig_scores": eig_scores,
        "evaluated_mask": evaluated_mask,
        "q_stop": q_stop,
        "v_root": best_v,
        "best_action": best_a,
        "unique_states": len(all_belief_states),
        "belief_forwards": belief_forwards,
        "planner_forwards": planner_forwards,
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
    }
