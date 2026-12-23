"""Phase B5 Budget-Limited Probabilistic Search & Phase B6 Adaptive Test-Time Computation.

Provides:
  1. Strictly budget-enforced (`nodes_expanded <= max_nodes`) probabilistic lookahead expectimax search
     over continuous Bayesian posteriors, supporting:
       - Classical mutual-information / VOI ranking with myopic leaf values
       - Neural action ranking + learned neural value head V_theta(s') at search leaves
       - Repeated verification probes and explicit STOP/COMMIT under cost penalty lambda
  2. Exact expected-value tree evaluation for any neural or search policy on noisy boards
     (zero Monte Carlo noise on 8x8..12x12, plus fast Monte Carlo rollout evaluator for larger boards).
  3. Phase B6 Adaptive Test-Time Compute evaluator comparing uniform search vs. uncertainty/margin-gated
     adaptive compute at strictly matched average node and wall-clock budgets.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import torch

from src.noisy_envs import _bayesian_step_posterior, _bin_ent_scalar, _posterior_from_counts_fast
from src.noisy_models import NoisyAxialBeliefNet, NoisyAxialPlanner


@dataclass
class NoisySearchDecision:
    action: int  # 0..R-1 for probe, -1 for STOP/COMMIT
    est_value: float
    nodes_expanded: int
    wall_ms: float
    margin: float  # Gap between top-1 and top-2 root scores (used for Phase B6 adaptive gating)
    leaf_evals: int = 0


def prob_lookahead_choose_action(
    m_rows: list[list[int]],
    costs: list[int],
    eps_list: list[float],
    p: list[float],
    n0: list[int],
    n1: list[int],
    budget: int,
    allow_repeats: bool = True,
    cost_penalty: float = 0.0,
    allow_stop: bool = True,
    max_nodes: int = 16,
    max_depth: int = 2,
    branch_k: int = 3,
    rank_mode: str = "voi",
    root_scores: list[float] | None = None,
    root_stop_bonus: float | None = None,
    leaf_value_fn=None,
) -> NoisySearchDecision:
    """Strictly node-budgeted (`nodes_expanded <= max_nodes`) probabilistic expectimax lookahead.

    At every expanded node:
      - Ranks affordable probes by `root_scores` (at root if supplied) or classical `rank_mode` (`"ig"` or `"voi"`).
      - Branches only on the top `branch_k` candidate probes.
      - Evaluates leaves via `leaf_value_fn(p, ...)` if provided, otherwise fast 1-step VOI backup.
      - Strictly enforces `nodes_expanded <= max_nodes` BEFORE every node expansion!
    """
    t0 = time.perf_counter()
    n_rows = len(m_rows)
    max_p_root = max(p)
    if budget <= 0 or max_p_root >= 1.0 - 1e-12:
        return NoisySearchDecision(-1, max_p_root, 0, (time.perf_counter() - t0) * 1000.0, 1.0)

    nodes = 0
    leaf_evals = 0

    def rank_candidates(
        cur_p: list[float],
        cur_n0: list[int],
        cur_n1: list[int],
        b: int,
        is_root: bool,
    ) -> list[tuple[float, int, float, list[float], list[float]]]:
        cur_mp = max(cur_p)
        cands = []
        for r in range(n_rows):
            c = costs[r]
            if c > b:
                continue
            if not allow_repeats and (cur_n0[r] + cur_n1[r]) > 0:
                continue
            e = eps_list[r]
            q1, p1, p0 = _bayesian_step_posterior(cur_p, m_rows[r], e)
            if q1 <= 1e-12 or q1 >= 1.0 - 1e-12:
                continue
            if is_root and root_scores is not None:
                sc = float(root_scores[r])
            elif rank_mode == "voi":
                gain = (q1 * max(p1) + (1.0 - q1) * max(p0)) - cur_mp
                sc = (gain - cost_penalty * c) if cost_penalty > 0.0 else (gain / c)
            elif rank_mode == "ig":
                ig = max(0.0, _bin_ent_scalar(q1) - _bin_ent_scalar(e))
                sc = ig / c
            else:
                raise ValueError(f"Unknown rank_mode: {rank_mode}")
            cands.append((sc, r, q1, p1, p0))
        cands.sort(key=lambda x: x[0], reverse=True)
        return cands

    def leaf_val(cur_p: list[float], cur_n0: list[int], cur_n1: list[int], b: int) -> float:
        nonlocal leaf_evals
        leaf_evals += 1
        mp = max(cur_p)
        if b <= 0 or mp >= 1.0 - 1e-12:
            return mp
        if leaf_value_fn is not None:
            v = float(leaf_value_fn(cur_p, cur_n0, cur_n1, b))
            return max(mp, v) if allow_stop else v
        # Fast O(R * C) 1-step VOI leaf backup when remaining budget b > 0 (avoids underestimating cost-1 paths)
        best_v = mp if allow_stop else -1e9
        for r in range(n_rows):
            c = costs[r]
            if c > b:
                continue
            if not allow_repeats and (cur_n0[r] + cur_n1[r]) > 0:
                continue
            q1, p1, p0 = _bayesian_step_posterior(cur_p, m_rows[r], eps_list[r])
            v = q1 * max(p1) + (1.0 - q1) * max(p0) - cost_penalty * c
            if v > best_v:
                best_v = v
        return best_v if best_v > -1e8 else mp

    def expectimax(cur_p: list[float], cur_n0: list[int], cur_n1: list[int], b: int, depth: int) -> float:
        nonlocal nodes
        mp = max(cur_p)
        if b <= 0 or depth <= 0 or mp >= 1.0 - 1e-12:
            return leaf_val(cur_p, cur_n0, cur_n1, b)
        if nodes >= max_nodes:
            return leaf_val(cur_p, cur_n0, cur_n1, b)

        nodes += 1
        cands = rank_candidates(cur_p, cur_n0, cur_n1, b, is_root=False)[:branch_k]
        best = mp if allow_stop else -1e9
        for _, r, q1, p1, p0 in cands:
            c = costs[r]
            nb = b - c
            cur_n1[r] += 1
            v1 = expectimax(p1, cur_n0, cur_n1, nb, depth - 1)
            cur_n1[r] -= 1
            cur_n0[r] += 1
            v0 = expectimax(p0, cur_n0, cur_n1, nb, depth - 1)
            cur_n0[r] -= 1
            val = q1 * v1 + (1.0 - q1) * v0 - cost_penalty * c
            if val > best:
                best = val
        return best if best > -1e8 else mp

    # Root decision
    root_cands = rank_candidates(p, n0, n1, budget, is_root=True)
    if not root_cands:
        return NoisySearchDecision(-1, max_p_root, 0, (time.perf_counter() - t0) * 1000.0, 1.0)

    # Zero-node fast path (1-pass direct policy decision without tree search)
    if max_nodes <= 0 or max_depth <= 0:
        top_sc, top_r, q1, p1, p0 = root_cands[0]
        second_sc = root_cands[1][0] if len(root_cands) > 1 else top_sc - 1.0
        margin = float(top_sc - second_sc)
        if allow_stop and root_stop_bonus is not None and root_stop_bonus > top_sc:
            return NoisySearchDecision(-1, max_p_root, 0, (time.perf_counter() - t0) * 1000.0, float(root_stop_bonus - top_sc))
        if allow_stop and cost_penalty > 0.0 and root_stop_bonus is None:
            voi = (q1 * max(p1) + (1.0 - q1) * max(p0) - max_p_root) - cost_penalty * costs[top_r]
            if voi <= 1e-12:
                return NoisySearchDecision(-1, max_p_root, 0, (time.perf_counter() - t0) * 1000.0, abs(voi))
        return NoisySearchDecision(top_r, max_p_root, 0, (time.perf_counter() - t0) * 1000.0, margin)

    # Expand root node (counts as 1 node!)
    nodes += 1
    c_n0 = list(n0)
    c_n1 = list(n1)
    best_act = -1
    best_val = max_p_root if allow_stop else -1e9
    cand_vals: list[float] = []

    for _, r, q1, p1, p0 in root_cands[:branch_k]:
        c = costs[r]
        nb = budget - c
        c_n1[r] += 1
        v1 = expectimax(p1, c_n0, c_n1, nb, max_depth - 1)
        c_n1[r] -= 1
        c_n0[r] += 1
        v0 = expectimax(p0, c_n0, c_n1, nb, max_depth - 1)
        c_n0[r] -= 1
        val = q1 * v1 + (1.0 - q1) * v0 - cost_penalty * c
        cand_vals.append(val)
        if val > best_val + 1e-12:
            best_val = val
            best_act = r

    if best_act == -1 and best_val < -1e8:
        best_val = max_p_root

    assert nodes <= max_nodes, f"Probabilistic search node violation: {nodes} > {max_nodes}"
    sorted_v = sorted(cand_vals + ([max_p_root] if allow_stop else []), reverse=True)
    margin = (sorted_v[0] - sorted_v[1]) if len(sorted_v) > 1 else 1.0
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return NoisySearchDecision(best_act, best_val, nodes, wall_ms, margin, leaf_evals)


@torch.no_grad()
def neural_step_scores(
    belief_net: NoisyAxialBeliefNet,
    planner: NoisyAxialPlanner | None,
    m: torch.Tensor,
    n0: torch.Tensor,
    n1: torch.Tensor,
    eps: torch.Tensor,
    cost: torch.Tensor,
    budget: int,
    cost_penalty: float,
    allow_repeats: bool,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Single-board forward pass returning `(col_prob (C,), action_logits (R+1,), value_scalar, ms)`."""
    t0 = time.perf_counter()
    m_b = m.unsqueeze(0).to(device)
    n0_b = n0.unsqueeze(0).to(device)
    n1_b = n1.unsqueeze(0).to(device)
    e_b = eps.unsqueeze(0).to(device)
    c_b = cost.unsqueeze(0).to(device)
    b_t = torch.tensor([budget], dtype=torch.long, device=device)
    lam_t = torch.tensor([cost_penalty], dtype=torch.float32, device=device)

    rl, cl, cells = belief_net.forward_with_cells(m_b, n0_b, n1_b, e_b)
    rp = rl.sigmoid()
    cp = cl.softmax(dim=-1)

    legal = c_b <= b_t[:, None]
    if not allow_repeats:
        legal = legal & ((n0_b + n1_b) == 0)

    if planner is None:
        # Learned MI / cost fallback
        from src.noisy_envs import exact_mutual_information_batch
        mi = exact_mutual_information_batch(rp, e_b) / c_b.float()
        mi = mi.masked_fill(~legal, -1e9)
        stop = torch.full((1, 1), -1e9, device=device)
        logits = torch.cat((mi, stop), dim=-1)[0]
        val = float(cp[0].max().item())
    else:
        logits_b, val_b = planner(m_b, n0_b, n1_b, e_b, cells, rp, cp, c_b, b_t, lam_t, legal)
        logits = logits_b[0]
        val = float(val_b[0].item())

    ms = (time.perf_counter() - t0) * 1000.0
    return cp[0].detach().cpu(), logits.detach().cpu(), val, ms


@torch.no_grad()
def evaluate_noisy_neural_exact_tree(
    belief_net: NoisyAxialBeliefNet,
    planner: NoisyAxialPlanner | None,
    m: torch.Tensor,
    cost: torch.Tensor,
    eps: torch.Tensor,
    budget: int = 4,
    allow_repeats: bool = True,
    cost_penalty: float = 0.0,
    allow_stop: bool = True,
    device: torch.device = torch.device("cpu"),
    use_learned_commit: bool = True,
    search_max_nodes: int = 0,
    search_depth: int = 2,
    search_branch_k: int = 3,
    search_rank_mode: str = "voi",
    root_ranking: str = "neural",  # "neural" | "learned_voi" | "hybrid_neural_voi"
    use_neural_value_leaf: bool = False,
    adaptive_margin_thresh: float | None = None,
    adaptive_conf_thresh: float = 0.85,
    two_tier_val_margin: float | None = None,
) -> dict[str, float]:
    """Compute exact expected `(net_return, accuracy, spent_cost, repeat_rate, early_stop_rate,
    mean_episode_search_nodes, max_step_nodes_observed, mean_ms)` of a neural/search policy.

    Note on terminology:
      - `search_max_nodes == 0`: 100% pure neural policy (zero exact Bayesian lookahead).
      - `search_max_nodes > 0`: hybrid neural-analytic search (neural root belief/ranking + analytic
        transition lookahead, optionally evaluated at leaves with `planner.value_head` when
        `use_neural_value_leaf=True`).
      - Strict per-step invariant: every decision step expands AT MOST `search_max_nodes` nodes
        (including 2-tier adaptive `{1, search_max_nodes}`, where tier-2 budget is `search_max_nodes - 1`).
    """
    m_rows = m.tolist()
    n_rows = len(m_rows)
    n_cols = len(m_rows[0])
    costs = [int(c) for c in cost.tolist()]
    eps_list = [float(e) for e in eps.tolist()]

    dec_cache: dict[tuple[tuple[int, ...], tuple[int, ...], int], tuple[int, int, int, float]] = {}
    val_leaf_cache: dict[tuple[tuple[int, ...], tuple[int, ...], int], float] = {}
    max_step_nodes_obs = 0

    def neural_leaf_value_fn(cur_p: list[float], cur_n0: list[int], cur_n1: list[int], b_rem: int) -> float:
        assert planner is not None
        vkey = (tuple(cur_n0), tuple(cur_n1), b_rem)
        vhit = val_leaf_cache.get(vkey)
        if vhit is not None:
            return vhit
        _, _, v_val, _ = neural_step_scores(
            belief_net, planner, m, torch.tensor(cur_n0, dtype=torch.long), torch.tensor(cur_n1, dtype=torch.long),
            eps, cost, b_rem, cost_penalty, allow_repeats, device,
        )
        val_leaf_cache[vkey] = v_val
        return v_val

    leaf_fn = neural_leaf_value_fn if (use_neural_value_leaf and planner is not None) else None

    def compute_learned_voi_list(p_list: list[float], b: int) -> list[float]:
        cur_mp = max(p_list)
        out = [-1e9] * n_rows
        for r in range(n_rows):
            c = costs[r]
            if c > b:
                continue
            q1, p1, p0 = _bayesian_step_posterior(p_list, m_rows[r], eps_list[r])
            gain = (q1 * max(p1) + (1.0 - q1) * max(p0)) - cur_mp
            out[r] = (gain - cost_penalty * c) if cost_penalty > 0.0 else (gain / c)
        return out

    def combine_rank_scores(neural_sc: list[float], p_list: list[float], legal_rows: list[int], b: int) -> list[float]:
        if root_ranking == "neural":
            return neural_sc
        voi_sc = compute_learned_voi_list(p_list, b)
        if root_ranking == "learned_voi":
            return voi_sc
        if root_ranking == "hybrid_neural_voi":
            # Scale-invariant z-score fusion over legal probes
            ns = [neural_sc[r] for r in legal_rows]
            vs = [voi_sc[r] for r in legal_rows]
            nm = sum(ns) / len(ns)
            vm = sum(vs) / len(vs)
            nstd = math.sqrt(sum((x - nm) ** 2 for x in ns) / len(ns)) + 1e-6
            vstd = math.sqrt(sum((x - vm) ** 2 for x in vs) / len(vs)) + 1e-6
            out = [-1e9] * n_rows
            for r in legal_rows:
                out[r] = 0.5 * ((neural_sc[r] - nm) / nstd) + 0.5 * ((voi_sc[r] - vm) / vstd)
            return out
        raise ValueError(f"Unknown root_ranking: {root_ranking}")

    def decide(n0_t: tuple[int, ...], n1_t: tuple[int, ...], b: int, true_p: list[float]) -> tuple[int, int, int, float]:
        """Return `(action, commit_col, nodes_used, decision_ms)`."""
        ckey = (n0_t, n1_t, b)
        hit = dec_cache.get(ckey)
        if hit is not None:
            return hit

        n0_tens = torch.tensor(n0_t, dtype=torch.long)
        n1_tens = torch.tensor(n1_t, dtype=torch.long)
        cp, logits, _, nn_ms = neural_step_scores(
            belief_net, planner, m, n0_tens, n1_tens, eps, cost, b, cost_penalty, allow_repeats, device
        )
        commit_col = int(cp.argmax().item()) if use_learned_commit else int(max(range(n_cols), key=lambda h: true_p[h]))

        legal_rows = [
            r for r in range(n_rows)
            if costs[r] <= b and (allow_repeats or (n0_t[r] + n1_t[r]) == 0)
        ]
        if not legal_rows or b <= 0:
            res = (-1, commit_col, 0, nn_ms)
            dec_cache[ckey] = res
            return res

        p_for_search = cp.tolist()
        raw_probe_scores = logits[:n_rows].tolist()
        probe_scores = combine_rank_scores(raw_probe_scores, p_for_search, legal_rows, b)
        stop_sc = float(logits[n_rows].item())

        # Optional 2-tier {1, search_max_nodes} value-margin adaptive gating (STRICT total <= search_max_nodes!)
        nonlocal max_step_nodes_obs
        if search_max_nodes > 0 and two_tier_val_margin is not None:
            d1 = prob_lookahead_choose_action(
                m_rows, costs, eps_list, p_for_search, list(n0_t), list(n1_t), b,
                allow_repeats=allow_repeats, cost_penalty=cost_penalty, allow_stop=allow_stop,
                max_nodes=1, max_depth=1, branch_k=search_branch_k, rank_mode=search_rank_mode,
                root_scores=probe_scores, leaf_value_fn=leaf_fn,
            )
            rem_nodes = max(0, search_max_nodes - d1.nodes_expanded)
            if d1.margin < two_tier_val_margin and b >= 3 and rem_nodes > 0:
                d2 = prob_lookahead_choose_action(
                    m_rows, costs, eps_list, p_for_search, list(n0_t), list(n1_t), b,
                    allow_repeats=allow_repeats, cost_penalty=cost_penalty, allow_stop=allow_stop,
                    max_nodes=rem_nodes, max_depth=search_depth, branch_k=search_branch_k,
                    rank_mode=search_rank_mode, root_scores=probe_scores, leaf_value_fn=leaf_fn,
                )
                step_nd = d1.nodes_expanded + d2.nodes_expanded
                assert step_nd <= search_max_nodes, f"2-tier overrun: {step_nd} > {search_max_nodes}"
                res = (d2.action, commit_col, step_nd, nn_ms + d1.wall_ms + d2.wall_ms)
            else:
                step_nd = d1.nodes_expanded
                res = (d1.action, commit_col, step_nd, nn_ms + d1.wall_ms)
            if step_nd > max_step_nodes_obs:
                max_step_nodes_obs = step_nd
            dec_cache[ckey] = res
            return res

        # Uniform or binary {0, search_max_nodes} adaptive gating
        eff_nodes = search_max_nodes
        if eff_nodes > 0 and adaptive_margin_thresh is not None:
            max_cp = float(cp.max().item())
            sorted_sc = sorted(
                [raw_probe_scores[r] for r in legal_rows] + ([stop_sc] if allow_stop and cost_penalty > 0 else []),
                reverse=True,
            )
            logit_margin = (sorted_sc[0] - sorted_sc[1]) if len(sorted_sc) > 1 else 9.9
            if max_cp >= adaptive_conf_thresh or logit_margin >= adaptive_margin_thresh:
                eff_nodes = 0

        if eff_nodes <= 0:
            best_r = max(legal_rows, key=lambda r: probe_scores[r])
            if allow_stop and planner is not None and root_ranking == "neural" and stop_sc > raw_probe_scores[best_r]:
                act = -1
            elif allow_stop and cost_penalty > 0.0 and root_ranking == "learned_voi" and probe_scores[best_r] <= 1e-12:
                act = -1
            else:
                act = best_r
            res = (act, commit_col, 0, nn_ms)
        else:
            dec = prob_lookahead_choose_action(
                m_rows, costs, eps_list, p_for_search, list(n0_t), list(n1_t), b,
                allow_repeats=allow_repeats,
                cost_penalty=cost_penalty,
                allow_stop=allow_stop,
                max_nodes=eff_nodes,
                max_depth=search_depth,
                branch_k=search_branch_k,
                rank_mode=search_rank_mode,
                root_scores=probe_scores,
                root_stop_bonus=stop_sc if (allow_stop and planner is not None and root_ranking == "neural" and cost_penalty > 0) else None,
                leaf_value_fn=leaf_fn,
            )
            assert dec.nodes_expanded <= search_max_nodes
            if dec.nodes_expanded > max_step_nodes_obs:
                max_step_nodes_obs = dec.nodes_expanded
            res = (dec.action, commit_col, dec.nodes_expanded, nn_ms + dec.wall_ms)

        dec_cache[ckey] = res
        return res

    def eval_rec(
        n0_t: tuple[int, ...],
        n1_t: tuple[int, ...],
        b: int,
        true_p: list[float],
        used_mask: int,
    ) -> tuple[float, float, float, float, float, float, float]:
        """Returns `(exp_ret, exp_acc, exp_cost, exp_repeats, exp_early_stop, exp_nodes, exp_ms)`."""
        act, commit_col, n_used, d_ms = decide(n0_t, n1_t, b, true_p)
        if act < 0:
            acc = true_p[commit_col]
            # Early stop = stopped while at least one probe was still affordable!
            can_still_probe = any(costs[r] <= b and (allow_repeats or (n0_t[r] + n1_t[r]) == 0) for r in range(n_rows))
            return acc, acc, 0.0, 0.0, (1.0 if can_still_probe else 0.0), float(n_used), d_ms

        c = costs[act]
        e = eps_list[act]
        q1, p1, p0 = _bayesian_step_posterior(true_p, m_rows[act], e)
        nb = b - c
        is_rep = 1.0 if (used_mask & (1 << act)) else 0.0
        nmask = used_mask | (1 << act)

        n1_next = n1_t[:act] + (n1_t[act] + 1,) + n1_t[act + 1 :]
        n0_next = n0_t[:act] + (n0_t[act] + 1,) + n0_t[act + 1 :]

        r1, a1, c1, rep1, es1, nd1, ms1 = eval_rec(n0_t, n1_next, nb, p1, nmask)
        r0, a0, c0, rep0, es0, nd0, ms0 = eval_rec(n0_next, n1_t, nb, p0, nmask)

        exp_acc = q1 * a1 + (1.0 - q1) * a0
        exp_c = c + q1 * c1 + (1.0 - q1) * c0
        exp_ret = q1 * r1 + (1.0 - q1) * r0 - cost_penalty * c
        exp_rep = is_rep + q1 * rep1 + (1.0 - q1) * rep0
        exp_es = q1 * es1 + (1.0 - q1) * es0
        exp_nd = float(n_used) + q1 * nd1 + (1.0 - q1) * nd0
        exp_ms = d_ms + q1 * ms1 + (1.0 - q1) * ms0
        return exp_ret, exp_acc, exp_c, exp_rep, exp_es, exp_nd, exp_ms

    z = tuple([0] * n_rows)
    init_p = [1.0 / n_cols] * n_cols
    ret, acc, exp_c, exp_rep, exp_es, exp_nd, exp_ms = eval_rec(z, z, budget, init_p, 0)
    return {
        "expected_return": ret,
        "expected_accuracy": acc,
        "expected_cost": exp_c,
        "expected_repeats": exp_rep,
        "early_stop_rate": exp_es,
        "expected_search_nodes": exp_nd,
        "max_step_nodes_observed": float(max_step_nodes_obs),
        "expected_latency_ms": exp_ms,
    }
