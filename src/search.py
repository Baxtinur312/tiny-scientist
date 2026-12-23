"""Phase B2 (Objective Alignment & Exact Endgame) and Phase B3 (Safe Admissible Branch-and-Bound).

Provides:
  1. Exact combinatorial upper bound `combinatorial_ub(n, k)` — provably admissible singleton
     ceiling for n surviving hypotheses under at most k remaining binary probes:
       UB(n, k) = n if n <= 1 else (0 if k <= 0 else (n if n <= 2^k else 2^k - 1)).
     Notice this single closed-form bound simultaneously:
       - proves safe lossless pruning in Branch-and-Bound (`ub0 + ub1 <= best_val`), and
       - resolves information-gain vs. singleton-identification misalignment at EVERY depth
         (e.g., at n=4, k=1: 1+3 -> UB=1 beats 2+2 -> UB=0; at n=32, k=4: 8+24 -> UB=15 beats 16+16 -> UB=14).
  2. Fast bitmask exact solvers (`solve_exact_dp` and `solve_bnb`) returning executable policy trees,
     exact identification rates, node expansion counts, prune counts, and wall-clock latency.
  3. Phase B2 hybrid evaluators (Entropy Greedy / UB-Peeling Greedy / Neural + Exact b<=1 or b<=2 endgame).
  4. Phase B3 anytime node-budgeted / time-budgeted Branch-and-Bound & unsafe top-k pruning diagnostics.

Strict separation: Exact DP / B&B are evaluation, inference-time search, and diagnostic tools —
never used as supervised training labels for neural weights.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable

import torch
from torch import nn

from src.models import BeliefNetwork
from src.train_planner import score_actions


def combinatorial_ub(n: int, k: int) -> int:
    """Provably admissible tight upper bound on unique singleton identifications.

    Given `n` surviving secrets and at most `k` remaining binary queries:
      - If n <= 1: returns n (0 empty or 1 already uniquely identified).
      - If k <= 0: returns 0 (cannot distinguish n >= 2 secrets with 0 queries).
      - If n <= 2^k: returns n.
      - If n > 2^k: returns 2^k - 1 (at least one of the 2^k leaves must hold >= 2 secrets).
    """
    if n <= 1:
        return n
    if k <= 0:
        return 0
    if k >= 30:
        return n
    cap = 1 << k
    return n if n <= cap else (cap - 1)


def _bin_ent(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * math.log(p) + (1.0 - p) * math.log(1.0 - p))


def extract_board_bitmasks(m: torch.Tensor, cost: torch.Tensor) -> tuple[list[int], list[int], int]:
    """Convert a (R, C) binary tensor and (R,) cost tensor into fast Python integer row masks."""
    n_rows, n_cols = int(m.size(0)), int(m.size(1))
    m_list = m.tolist()
    row_masks = []
    for row in m_list:
        mask = 0
        for c, val in enumerate(row):
            if val:
                mask |= 1 << c
        row_masks.append(mask)
    costs = [int(c) for c in cost.tolist()]
    assert all(c >= 1 for c in costs), "All probe costs must be positive integers"
    return row_masks, costs, n_cols


def precompute_max_probes(costs: list[int], max_budget: int) -> list[int]:
    """Return table `k_max[b]` = maximum number of probes in `costs` whose sum is <= b."""
    sc = sorted(costs)
    table = [0] * (max_budget + 1)
    for b in range(max_budget + 1):
        rem = b
        cnt = 0
        for c in sc:
            if c <= rem:
                rem -= c
                cnt += 1
            else:
                break
        table[b] = cnt
    return table


def _max_probes_among_costs(avail_costs: list[int], budget: int) -> int:
    """Maximum cardinality subset of `avail_costs` with sum <= budget."""
    if budget <= 0 or not avail_costs:
        return 0
    # Fast path for the common {1, 2} cost regime (avoids sorting overhead)
    n1 = 0
    n2 = 0
    other = False
    for c in avail_costs:
        if c == 1:
            n1 += 1
        elif c == 2:
            n2 += 1
        else:
            other = True
            break
    if not other:
        take1 = n1 if n1 < budget else budget
        rem = budget - take1
        take2 = n2 if n2 < (rem >> 1) else (rem >> 1)
        return take1 + take2

    rem = budget
    cnt = 0
    for c in sorted(avail_costs):
        if c <= rem:
            rem -= c
            cnt += 1
        else:
            break
    return cnt


@dataclass
class SearchResult:
    identifiable: int
    n_cols: int
    best_first_row: int
    policy: dict[tuple[int, int], int]
    nodes_expanded: int
    pruned_branches: int
    wall_ms: float
    exact: bool
    budget_feasible: bool = True
    root_scores: dict[int, int] | None = None
    planner_wall_ms: float = 0.0
    whole_call_wall_ms: float = 0.0

    @property
    def accuracy(self) -> float:
        return self.identifiable / max(self.n_cols, 1)


def execute_policy_tree(
    row_masks: list[int],
    costs: list[int],
    n_cols: int,
    budget: int,
    policy: dict[tuple[int, int], int],
    fallback_mode: str = "ub_peeling",
) -> float:
    """Execute a learned/searched policy tree over ALL `n_cols` secrets and return exact ID fraction."""
    full_mask = (1 << n_cols) - 1
    k_table = precompute_max_probes(costs, budget)
    n_rows = len(row_masks)
    hits = 0

    for secret in range(n_cols):
        s = full_mask
        b = budget
        while s.bit_count() > 1 and b > 0:
            r = policy.get((s, b), -1)
            if r < 0 or costs[r] > b:
                # Fallback if anytime search stopped before expanding this node
                r = choose_heuristic_probe(s, b, row_masks, costs, k_table, fallback_mode)
                if r < 0:
                    break
            rm = row_masks[r]
            s = (s & rm) if ((rm >> secret) & 1) else (s & ~rm)
            b -= costs[r]
        if s.bit_count() == 1:
            hits += 1
    return hits / max(n_cols, 1)


def choose_heuristic_probe(
    s: int,
    b: int,
    row_masks: list[int],
    costs: list[int],
    k_table: list[int],
    mode: str = "ub_peeling",
) -> int:
    """Fast O(R) deterministic bitmask probe selector for `exact_eig_cost`, `ub_peeling`, or `exact_b1`."""
    n = s.bit_count()
    if n <= 1 or b <= 0:
        return -1

    best_r = -1
    best_key: tuple[float, ...] | None = None
    for r, rm in enumerate(row_masks):
        c = costs[r]
        if c > b:
            continue
        s1 = s & rm
        if s1 == 0 or s1 == s:
            continue
        n1 = s1.bit_count()
        n0 = n - n1
        rem_b = b - c

        if mode == "exact_eig_cost":
            key = (_bin_ent(n1 / n) / c,)
        elif mode == "exact_b1":
            imm = (1 if n1 == 1 else 0) + (1 if n0 == 1 else 0)
            key = (float(imm), _bin_ent(n1 / n) / c)
        elif mode == "ub_peeling":
            k_after = k_table[rem_b]
            ub_sum = combinatorial_ub(n0, k_after) + combinatorial_ub(n1, k_after)
            key = (float(ub_sum), _bin_ent(n1 / n) / c)
        else:
            raise ValueError(f"Unknown heuristic mode: {mode}")

        if best_key is None or key > best_key:
            best_key = key
            best_r = r
    return best_r


def solve_exact_dp(
    m: torch.Tensor,
    cost: torch.Tensor,
    budget: int = 4,
    record_root_scores: bool = False,
) -> SearchResult:
    """Fast unordered memoized exact DP baseline (skips constant probes, stops on perfect ID).

    Matches the exact optimum of `src.envs.exact_dp_optimum` while returning an executable policy,
    node count, and wall-clock latency.
    """
    t0 = time.perf_counter()
    row_masks, costs, n_cols = extract_board_bitmasks(m, cost)
    n_rows = len(row_masks)
    full_mask = (1 << n_cols) - 1

    memo: dict[tuple[int, int], int] = {}
    policy: dict[tuple[int, int], int] = {}
    nodes = 0

    def solve(s: int, b: int) -> int:
        nonlocal nodes
        n = s.bit_count()
        if n <= 1:
            return n
        if b <= 0:
            return 0
        key = (s, b)
        hit = memo.get(key)
        if hit is not None:
            return hit

        nodes += 1
        best_val = 0
        best_r = -1
        for r in range(n_rows):
            c = costs[r]
            if c > b:
                continue
            rm = row_masks[r]
            s1 = s & rm
            if s1 == 0 or s1 == s:
                continue
            nb = b - c
            val = solve(s1, nb) + solve(s & ~rm, nb)
            if val > best_val:
                best_val = val
                best_r = r
                if best_val == n:
                    break
        memo[key] = best_val
        if best_r >= 0:
            policy[key] = best_r
        return best_val

    root_scores: dict[int, int] | None = None
    if n_cols <= 1:
        opt_val = n_cols
        if record_root_scores:
            root_scores = {}
    elif record_root_scores:
        root_scores = {}
        best_val = 0
        best_r = -1
        nodes += 1
        for r in range(n_rows):
            c = costs[r]
            if c > budget:
                continue
            rm = row_masks[r]
            s1 = full_mask & rm
            if s1 == 0 or s1 == full_mask:
                continue
            nb = budget - c
            val = solve(s1, nb) + solve(full_mask & ~rm, nb)
            root_scores[r] = val
            if val > best_val:
                best_val = val
                best_r = r
        memo[(full_mask, budget)] = best_val
        if best_r >= 0:
            policy[(full_mask, budget)] = best_r
        opt_val = best_val
    else:
        opt_val = solve(full_mask, budget)

    wall_ms = (time.perf_counter() - t0) * 1000.0
    return SearchResult(
        identifiable=opt_val,
        n_cols=n_cols,
        best_first_row=policy.get((full_mask, budget), -1),
        policy=policy,
        nodes_expanded=nodes,
        pruned_branches=0,
        wall_ms=wall_ms,
        exact=True,
        root_scores=root_scores,
        planner_wall_ms=wall_ms,
        whole_call_wall_ms=wall_ms,
    )


def _solve_exact_k1(s: int, b: int, row_masks: list[int], costs: list[int], n: int, parent_ub: int) -> tuple[int, int]:
    """Exact O(R) leaf solver when at most 1 affordable non-constant probe can be taken."""
    best_val = 0
    best_r = -1
    for r, rm in enumerate(row_masks):
        if costs[r] > b:
            continue
        s1 = s & rm
        if s1 == 0 or s1 == s:
            continue
        n1 = s1.bit_count()
        n0 = n - n1
        val = (1 if n1 == 1 else 0) + (1 if n0 == 1 else 0)
        if val > best_val:
            best_val = val
            best_r = r
            if best_val >= parent_ub:
                break
    return best_val, best_r


def plan_bnb(
    m: torch.Tensor,
    cost: torch.Tensor,
    budget: int = 4,
    ordering: str = "ub_peeling",
    root_priority: list[float] | None = None,
    max_nodes: int | None = None,
    time_limit_ms: float | None = None,
    include_external_ms: float = 0.0,
) -> SearchResult:
    """Timed Admissible Branch-and-Bound planner (returns policy WITHOUT post-search evaluation scoring).

    Properties:
      - Separates timed planning (`plan_bnb`) from offline policy-tree scoring (`execute_policy_tree`).
      - Derives `budget_feasible` strictly from the actual end-of-call elapsed wall-clock time
        including `include_external_ms` (`wall_ms <= time_limit_ms`).
      - When `max_nodes is None` and `time_limit_ms is None`, guaranteed 100% LOSSLESS (matches exact DP).
      - Strict computational budget invariant: `nodes_expanded <= max_nodes` enforced BEFORE both
        interior and `k_eff == 1` leaf expansions.
    """
    t0 = time.perf_counter()
    ext_infeasible = time_limit_ms is not None and include_external_ms > time_limit_ms
    # Reserve a 0.06ms unwind cushion so stack exit + result return finishes strictly before `time_limit_ms`
    soft_deadline = (
        t0 + max(0.0, (time_limit_ms - include_external_ms) - 0.06) / 1000.0
        if time_limit_ms is not None
        else None
    )
    row_masks, costs, n_cols = extract_board_bitmasks(m, cost)
    n_rows = len(row_masks)
    full_mask = (1 << n_cols) - 1
    k_table = precompute_max_probes(costs, budget)

    memo: dict[tuple[int, int], int] = {}
    policy: dict[tuple[int, int], int] = {}
    nodes = 0
    pruned = 0
    truncated = False

    def rollout_lower_bound(s: int, b: int) -> int:
        """Fast O(b * R) anytime lower bound using `ub_peeling` when node budget is exhausted."""
        n = s.bit_count()
        if n <= 1:
            return n
        if b <= 0:
            return 0
        r = choose_heuristic_probe(s, b, row_masks, costs, k_table, "ub_peeling")
        if r < 0:
            return 0
        policy.setdefault((s, b), r)
        rm = row_masks[r]
        nb = b - costs[r]
        return rollout_lower_bound(s & rm, nb) + rollout_lower_bound(s & ~rm, nb)

    def solve(s: int, b: int, is_root: bool) -> int:
        nonlocal nodes, pruned, truncated
        n = s.bit_count()
        if n <= 1:
            return n
        if b <= 0:
            return 0
        key = (s, b)
        hit = memo.get(key)
        if hit is not None:
            return hit

        # Enforce strict wall-clock deadline (instant unwind, zero extra rollout overhead!)
        if soft_deadline is not None and (ext_infeasible or time.perf_counter() >= soft_deadline):
            truncated = True
            return 0
        # Enforce strict node budget BEFORE any expansion (including k_eff == 1 leaves!)
        if max_nodes is not None and nodes >= max_nodes:
            truncated = True
            return rollout_lower_bound(s, b)

        # Gather non-constant affordable candidates + tighten k_eff for this state
        avail_costs: list[int] = []
        n1_avail = 0
        n2_avail = 0
        only_12 = True
        cands: list[tuple[int, int, int, int, int]] = []  # (r, c, s1, n1, n0)
        for r in range(n_rows):
            c = costs[r]
            if c > b:
                continue
            rm = row_masks[r]
            s1 = s & rm
            if s1 == 0 or s1 == s:
                continue
            avail_costs.append(c)
            if c == 1:
                n1_avail += 1
            elif c == 2:
                n2_avail += 1
            else:
                only_12 = False
            n1 = s1.bit_count()
            cands.append((r, c, s1, n1, n - n1))

        if not cands:
            memo[key] = 0
            return 0

        if only_12:
            take1 = n1_avail if n1_avail < b else b
            rem_b0 = b - take1
            take2 = n2_avail if n2_avail < (rem_b0 >> 1) else (rem_b0 >> 1)
            k_eff = take1 + take2
        else:
            k_eff = _max_probes_among_costs(avail_costs, b)
        parent_ub = combinatorial_ub(n, k_eff)
        if parent_ub <= 0:
            memo[key] = 0
            return 0

        # Exact O(R) leaf solver when at most 1 probe remains affordable (counts toward max_nodes!)
        if k_eff == 1:
            nodes += 1
            best_val, best_r = _solve_exact_k1(s, b, row_masks, costs, n, parent_ub)
            memo[key] = best_val
            if best_r >= 0:
                policy[key] = best_r
            return best_val

        nodes += 1

        # Compute child upper bounds using exact remaining non-constant probe costs (provably admissible)
        scored: list[tuple[tuple[float, ...], int, int, int, int, int, int, int]] = []
        for r, c, s1, n1, n0 in cands:
            nb = b - c
            if nb <= 0:
                k_after = 0
            elif only_12:
                r1 = n1_avail - (1 if c == 1 else 0)
                r2 = n2_avail - (1 if c == 2 else 0)
                t1 = r1 if r1 < nb else nb
                rem_after = nb - t1
                t2 = r2 if r2 < (rem_after >> 1) else (rem_after >> 1)
                k_after = t1 + t2
            else:
                k_after = k_table[nb]
                if k_after > len(cands) - 1:
                    k_after = len(cands) - 1
            ub1 = combinatorial_ub(n1, k_after)
            ub0 = combinatorial_ub(n0, k_after)
            ub_sum = ub0 + ub1

            if is_root and root_priority is not None:
                # Neural priority orders root moves; ub_sum still drives safe mathematical pruning!
                pri = (root_priority[r], float(ub_sum))
            elif ordering == "natural":
                pri = (-float(r),)
            elif ordering == "entropy":
                pri = (_bin_ent(n1 / n) / c,)
            elif ordering == "ub_peeling":
                pri = (float(ub_sum), _bin_ent(n1 / n) / c)
            else:
                raise ValueError(f"Unknown ordering: {ordering}")
            scored.append((pri, r, c, s1, n1, n0, ub1, ub0))

        if ordering != "natural" or (is_root and root_priority is not None):
            scored.sort(key=lambda x: x[0], reverse=True)

        # Record top-ordered fallback immediately so instant deadline unwind always has a legal action
        if scored:
            policy.setdefault(key, scored[0][1])

        best_val = 0
        best_r = -1
        for _, r, c, s1, n1, n0, ub1, ub0 in scored:
            if soft_deadline is not None and time.perf_counter() >= soft_deadline:
                truncated = True
                break
            if is_root and max_nodes is not None and nodes >= max_nodes and best_r >= 0:
                truncated = True
                break

            # Safe admissible pre-recursion pruning
            if ub0 + ub1 <= best_val:
                pruned += 1
                continue

            nb = b - c
            s0 = s & ~row_masks[r]

            # Solve smaller branch first for faster tighter pruning of the larger branch
            if n1 <= n0:
                v_small = solve(s1, nb, False)
                if soft_deadline is not None and truncated:
                    break
                if v_small + ub0 <= best_val:
                    pruned += 1
                    continue
                v_large = solve(s0, nb, False)
            else:
                v_small = solve(s0, nb, False)
                if soft_deadline is not None and truncated:
                    break
                if v_small + ub1 <= best_val:
                    pruned += 1
                    continue
                v_large = solve(s1, nb, False)

            if soft_deadline is not None and truncated:
                break
            val = v_small + v_large
            if val > best_val:
                best_val = val
                best_r = r
                if best_val >= parent_ub:
                    # Provably achieved the combinatorial ceiling for this state
                    break

        if not truncated:
            memo[key] = best_val
        if best_r >= 0:
            policy[key] = best_r
        return best_val

    opt_val = solve(full_mask, budget, True)
    assert max_nodes is None or nodes <= max_nodes, f"Node budget violation: {nodes} > {max_nodes}"
    best_first = policy.get((full_mask, budget), -1)
    wall_ms = (time.perf_counter() - t0) * 1000.0 + include_external_ms
    feasible = (time_limit_ms is None) or (not ext_infeasible and wall_ms <= time_limit_ms)
    return SearchResult(
        identifiable=opt_val,
        n_cols=n_cols,
        best_first_row=best_first,
        policy=policy,
        nodes_expanded=nodes,
        pruned_branches=pruned,
        wall_ms=wall_ms,
        exact=not truncated,
        budget_feasible=feasible,
        planner_wall_ms=wall_ms,
        whole_call_wall_ms=wall_ms,
    )


def solve_bnb(
    m: torch.Tensor,
    cost: torch.Tensor,
    budget: int = 4,
    ordering: str = "ub_peeling",
    root_priority: list[float] | None = None,
    max_nodes: int | None = None,
    time_limit_ms: float | None = None,
    include_external_ms: float = 0.0,
) -> SearchResult:
    """Plan via `plan_bnb` and score truncated policies separately via `execute_policy_tree`.

    Exposes BOTH `planner_wall_ms` (timed planning only) and `whole_call_wall_ms` (full function
    duration including policy-tree evaluation). `wall_ms` and `budget_feasible` reflect the honest
    whole-call elapsed time including `include_external_ms`.
    """
    t_outer = time.perf_counter()
    planned = plan_bnb(
        m,
        cost,
        budget=budget,
        ordering=ordering,
        root_priority=root_priority,
        max_nodes=max_nodes,
        time_limit_ms=time_limit_ms,
        include_external_ms=include_external_ms,
    )
    if planned.exact:
        ident = planned.identifiable
    else:
        row_masks, costs, n_cols = extract_board_bitmasks(m, cost)
        exec_acc = execute_policy_tree(row_masks, costs, n_cols, budget, planned.policy, "ub_peeling")
        ident = round(exec_acc * n_cols)

    whole_ms = (time.perf_counter() - t_outer) * 1000.0 + include_external_ms
    whole_feasible = (time_limit_ms is None) or (whole_ms <= time_limit_ms)
    return SearchResult(
        identifiable=ident,
        n_cols=planned.n_cols,
        best_first_row=planned.best_first_row,
        policy=planned.policy,
        nodes_expanded=planned.nodes_expanded,
        pruned_branches=planned.pruned_branches,
        wall_ms=whole_ms,
        exact=planned.exact,
        budget_feasible=whole_feasible,
        planner_wall_ms=planned.planner_wall_ms,
        whole_call_wall_ms=whole_ms,
    )


@torch.no_grad()
def compute_neural_root_scores(
    belief_net: BeliefNetwork,
    planner: nn.Module,
    m: torch.Tensor,
    cost: torch.Tensor,
    budget: int,
    device: torch.device,
) -> tuple[list[float], float]:
    """Compute single-board neural opening probe scores and exact wall-clock inference ms."""
    t0 = time.perf_counter()
    m_b = m.unsqueeze(0).to(device)
    c_b = cost.unsqueeze(0).to(device)
    obs = torch.full((1, m.size(0)), -1, dtype=torch.long, device=device)
    bud = torch.tensor([budget], dtype=torch.long, device=device)
    legal = c_b <= bud[:, None]
    scores = score_actions(belief_net, planner, m_b, obs, c_b, bud, legal, "actor")
    out = scores[0].detach().cpu().tolist()
    ms = (time.perf_counter() - t0) * 1000.0
    return out, ms


@torch.no_grad()
def evaluate_b2_hybrid_board(
    m: torch.Tensor,
    cost: torch.Tensor,
    budget: int,
    base_mode: str,
    endgame_budget: int = 0,
    belief_net: BeliefNetwork | None = None,
    planner: nn.Module | None = None,
    device: torch.device = torch.device("cpu"),
    neural_cache: dict[tuple[int, ...], int] | None = None,
) -> tuple[float, float]:
    """Evaluate a Phase B2 policy (pure base policy or base + exact endgame <= `endgame_budget`).

    `base_mode`:
      - `"exact_eig_cost"`  : exact posterior entropy / cost
      - `"ub_peeling"`      : O(R) combinatorial UB-peeling greedy (zero search!)
      - `"neural_actor"`    : trained neural planner on top of frozen belief network

    `endgame_budget`:
      - `0`: pure base policy all the way to budget 0
      - `1`: exact last-decision singleton maximization whenever remaining budget <= 1 (or k_eff == 1)
      - `2`: exact endgame solver whenever remaining budget <= 2

    Returns `(exact_identification_rate_across_all_secrets, mean_episode_latency_ms)`.
    """
    t0 = time.perf_counter()
    row_masks, costs, n_cols = extract_board_bitmasks(m, cost)
    n_rows = len(row_masks)
    full_mask = (1 << n_cols) - 1
    k_table = precompute_max_probes(costs, budget)

    # Local exact endgame solver cache shared across secrets on the same board
    eg_memo: dict[tuple[int, int], tuple[int, int]] = {}

    def exact_endgame_pick(s: int, b: int) -> int:
        key = (s, b)
        hit = eg_memo.get(key)
        if hit is not None:
            return hit[1]
        n = s.bit_count()
        if n <= 1 or b <= 0:
            eg_memo[key] = (n if n <= 1 else 0, -1)
            return -1
        best_val = 0
        best_r = -1
        for r in range(n_rows):
            c = costs[r]
            if c > b:
                continue
            rm = row_masks[r]
            s1 = s & rm
            if s1 == 0 or s1 == s:
                continue
            nb = b - c
            if nb == 0:
                n1 = s1.bit_count()
                n0 = n - n1
                val = (1 if n1 == 1 else 0) + (1 if n0 == 1 else 0)
            else:
                exact_endgame_pick(s1, nb)
                exact_endgame_pick(s & ~rm, nb)
                val = eg_memo[(s1, nb)][0] + eg_memo[(s & ~rm, nb)][0]
            if val > best_val:
                best_val = val
                best_r = r
                if best_val == n:
                    break
        eg_memo[key] = (best_val, best_r)
        return best_r

    # Cache base neural/heuristic decisions per observed history so identical prefixes aren't recomputed
    if neural_cache is None:
        neural_cache = {}
    m_b = m.unsqueeze(0).to(device) if base_mode == "neural_actor" else None
    c_b = cost.unsqueeze(0).to(device) if base_mode == "neural_actor" else None

    hits = 0
    for secret in range(n_cols):
        s = full_mask
        b = budget
        obs_list = [-1] * n_rows
        while s.bit_count() > 1 and b > 0:
            # Check exact endgame handoff (either b <= endgame_budget OR at most 1 probe affordable when endgame_budget >= 1)
            use_endgame = False
            if endgame_budget >= 1 and b <= endgame_budget:
                use_endgame = True
            elif endgame_budget >= 1:
                # Also trigger exact last decision if no affordable probe leaves room for a 2nd probe
                min_c = min((costs[r] for r in range(n_rows) if costs[r] <= b and 0 < (s & row_masks[r]) < s), default=999)
                if min_c <= b and (b - min_c) < min_c:
                    use_endgame = True

            if use_endgame:
                r = exact_endgame_pick(s, b)
            elif base_mode == "exact_eig_cost":
                r = choose_heuristic_probe(s, b, row_masks, costs, k_table, "exact_eig_cost")
            elif base_mode == "ub_peeling":
                r = choose_heuristic_probe(s, b, row_masks, costs, k_table, "ub_peeling")
            elif base_mode == "neural_actor":
                ckey = (*obs_list, b)
                r = neural_cache.get(ckey, -2)
                if r == -2:
                    assert belief_net is not None and planner is not None and m_b is not None and c_b is not None
                    obs_t = torch.tensor([obs_list], dtype=torch.long, device=device)
                    bud_t = torch.tensor([b], dtype=torch.long, device=device)
                    legal_t = (obs_t < 0) & (c_b <= bud_t[:, None])
                    if not legal_t.any():
                        r = -1
                    else:
                        sc = score_actions(belief_net, planner, m_b, obs_t, c_b, bud_t, legal_t, "actor")
                        sc = sc.masked_fill(~legal_t, -1e9)
                        r = int(sc.argmax(dim=1).item())
                    neural_cache[ckey] = r
            else:
                raise ValueError(f"Unknown base_mode: {base_mode}")

            if r < 0 or costs[r] > b:
                break
            rm = row_masks[r]
            bit = (rm >> secret) & 1
            obs_list[r] = bit
            s = (s & rm) if bit else (s & ~rm)
            b -= costs[r]

        if s.bit_count() == 1:
            hits += 1

    total_ms = (time.perf_counter() - t0) * 1000.0
    return hits / max(n_cols, 1), total_ms / max(n_cols, 1)


def unsafe_topk_opening_loss(
    root_scores_dp: dict[int, int],
    neural_scores: list[float],
    n_cols: int,
    top_k: int = 2,
) -> tuple[bool, float]:
    """Measure whether keeping only the `top_k` neural openings drops ALL exact-optimal openings.

    Returns `(dropped_all_optimal, unavoidable_accuracy_loss)`.
    """
    assert root_scores_dp, "root_scores_dp must be non-empty"
    opt_val = max(root_scores_dp.values())
    legal_rows = list(root_scores_dp.keys())
    ranked = sorted(legal_rows, key=lambda r: neural_scores[r], reverse=True)
    kept = ranked[: min(top_k, len(ranked))]
    best_kept = max(root_scores_dp[r] for r in kept)
    dropped_all = best_kept < opt_val
    loss = (opt_val - best_kept) / max(n_cols, 1)
    return dropped_all, loss
