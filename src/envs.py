"""Environments, exact Bayesian/DP evaluators, and Boolean-family OOD board generators.

Strict separation: exact Bayesian conditioning and exact DP planning are used ONLY
for evaluation diagnostics and theoretical baselines—never as training labels or model inputs.
"""

from __future__ import annotations

import functools
import random
from typing import Callable

import torch

K = 8


def device_for(request: str) -> torch.device:
    if request != "auto":
        return torch.device(request)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def make_examples(board: torch.Tensor, acts: torch.Tensor, secret: torch.Tensor):
    """Build observed history tensor `obs` (-1 for unobserved, 0/1 for observed)."""
    y = board.gather(2, secret[:, None, None].expand(-1, board.size(1), 1)).squeeze(2)
    obs = torch.full_like(y, -1).scatter(1, acts, y.gather(1, acts))
    return board, acts, obs, y.float(), secret


def sample_pairs(rng: torch.Generator, batch: int, t: int, twins: bool, k: int = K):
    """Sample paired pretraining histories (natural conditional draws or weighted counterfactual twins).

    In `twins=True`, whenever both outcomes (0 and 1) on the final probe are compatible with
    the prior t-1 observations, the two branches are weighted by their true conditional branch
    probabilities so the population objective remains unbiased.
    """
    n = batch // 2
    m = torch.randint(2, (n, k, k), generator=rng)
    a = torch.rand(n, k, generator=rng).argsort(1)[:, :t]
    h = torch.randint(k, (n,), generator=rng)
    bits = m.gather(1, a[:, :, None].expand(-1, -1, k))

    eligible = torch.ones(n, k, dtype=torch.bool)
    if t >= 2:
        previous = bits[:, :-1]
        replies = previous.gather(2, h[:, None, None].expand(-1, t - 1, 1))
        eligible = (previous == replies).all(1)

    allowed = eligible[:, None, :].expand(-1, 2, -1)
    if twins and t > 0:
        branch = allowed & (bits[:, -1, None, :] == torch.arange(2)[None, :, None])
        feasible = branch.any(-1).all(-1)
        allowed = torch.where(feasible[:, None, None], branch, allowed)

    mass = allowed.float().sum(-1)
    weights = mass / mass.sum(1, keepdim=True)
    u = torch.rand(n, 2, k, generator=rng)
    hidden = u.masked_fill(~allowed, -1).argmax(-1).flatten()
    return (
        *make_examples(m.repeat_interleave(2, 0), a.repeat_interleave(2, 0), hidden),
        weights.flatten(),
    )


def sample_natural_eval(n: int, t: int, k: int = K, seed: int = 70401):
    """Deterministic development/evaluation set of natural random boards."""
    rng = torch.Generator().manual_seed(seed)
    board = torch.randint(2, (n, k, k), generator=rng)
    secret = torch.randint(k, (n,), generator=rng)
    acts = torch.rand(n, k, generator=rng).argsort(1)[:, :t]
    return make_examples(board, acts, secret)[:3]


def sample_mixed_cost_boards(n: int, rng: torch.Generator, k: int = K):
    """Sample n random binary boards with 4 cost-1 probes and 4 cost-2 probes."""
    table = torch.randint(2, (n, k, k), generator=rng)
    cost = 1 + (torch.rand(n, k, generator=rng).argsort(1) < (k // 2)).long()
    return table, cost


def exact_posterior(m: torch.Tensor, obs: torch.Tensor):
    """Exact Bayesian conditioning over uniform prior on candidate columns (evaluation only)."""
    keep = ((obs[:, :, None] < 0) | (m == obs[:, :, None])).all(1)
    count = keep.sum(-1, keepdim=True)
    probs = (m * keep[:, None, :]).sum(-1) / count.clamp_min(1)
    return probs, count.squeeze(1) > 0


def exact_dp_optimum(m: torch.Tensor, cost: torch.Tensor, budget: int = 4) -> float:
    """Exact dynamic programming upper bound for unique singleton identification (evaluation only)."""
    k = m.size(1)
    masks = [sum(int(x) << j for j, x in enumerate(row)) for row in m.tolist()]
    costs = [int(c) for c in cost.tolist()]

    @functools.lru_cache(None)
    def solve(s: int, used: int, b: int) -> int:
        if s.bit_count() <= 1:
            return s.bit_count()
        best_val = 0
        for r, mask in enumerate(masks):
            if (used & (1 << r)) or costs[r] > b:
                continue
            nxt_used = used | (1 << r)
            val = solve(s & mask, nxt_used, b - costs[r]) + solve(s & ~mask, nxt_used, b - costs[r])
            if val > best_val:
                best_val = val
        return best_val

    return solve((1 << k) - 1, 0, budget) / k


def probe_b_counterexample_board() -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """5-row x 8-col counterexample where every first probe is 50/50 but Probe B caps at 4/8."""
    rows_str = [
        "00110110",  # A: optimal 8/8
        "01110100",  # B: trap! max 4/8
        "00001111",  # C: optimal 8/8
        "01011100",  # D: optimal 8/8
        "00011011",  # E: optimal 8/8
    ]
    m = torch.tensor([[int(ch) for ch in row] for row in rows_str], dtype=torch.long)
    cost = torch.ones(5, dtype=torch.long)

    @functools.lru_cache(None)
    def best(ids: tuple[int, ...], avail: tuple[int, ...], left: int) -> int:
        if len(ids) < 2 or left == 0:
            return int(len(ids) == 1)
        return max(start_with(ids, avail, left, i) for i in avail)

    def start_with(ids: tuple[int, ...], avail: tuple[int, ...], left: int, i: int) -> int:
        rest = tuple(j for j in avail if j != i)
        return sum(best(tuple(h for h in ids if rows_str[i][h] == v), rest, left - 1) for v in "01")

    scores = [start_with(tuple(range(8)), tuple(range(5)), 3, i) for i in range(5)]
    return m, cost, scores


# ---------- 6-Switch Boolean Logic Families for Zero-Shot OOD Transfer (RQ1) ----------

def _truth_mask_6(fn: Callable[[int], int]) -> int:
    mask = 0
    for x in range(64):
        if fn(x):
            mask |= 1 << x
    return mask


def generate_boolean_families() -> tuple[list[int], list[int]]:
    """Generate semantically deduplicated 6-switch Boolean truth tables (64-bit masks).

    - Familiar family: bounded AND / OR / NOT compositions (up to 3 inputs).
    - Held-out OOD family: nontrivial XOR / parity and 3- or 5-input majority rules,
      with all semantic duplicates removed from the familiar family.
    """
    familiar_set: set[int] = set()
    # Single literals & negated literals
    for a in range(6):
        for neg_a in (0, 1):
            familiar_set.add(_truth_mask_6(lambda x, a=a, na=neg_a: ((x >> a) & 1) ^ na))

    # 2-variable AND / OR with optional negations
    for a in range(6):
        for b in range(a + 1, 6):
            for na in (0, 1):
                for nb in (0, 1):
                    familiar_set.add(
                        _truth_mask_6(
                            lambda x, a=a, b=b, na=na, nb=nb: (((x >> a) & 1) ^ na) & (((x >> b) & 1) ^ nb)
                        )
                    )
                    familiar_set.add(
                        _truth_mask_6(
                            lambda x, a=a, b=b, na=na, nb=nb: (((x >> a) & 1) ^ na) | (((x >> b) & 1) ^ nb)
                        )
                    )

    # 3-variable monotone/mixed AND-OR clauses (a & b) | c, (a | b) & c
    for a in range(6):
        for b in range(a + 1, 6):
            for c in range(6):
                if c == a or c == b:
                    continue
                familiar_set.add(
                    _truth_mask_6(lambda x, a=a, b=b, c=c: (((x >> a) & 1) & ((x >> b) & 1)) | ((x >> c) & 1))
                )
                familiar_set.add(
                    _truth_mask_6(lambda x, a=a, b=b, c=c: (((x >> a) & 1) | ((x >> b) & 1)) & ((x >> c) & 1))
                )

    ood_set: set[int] = set()
    # 2-, 3-, and 4-variable XOR / parity (plus negated parity)
    for a in range(6):
        for b in range(a + 1, 6):
            for inv in (0, 1):
                ood_set.add(_truth_mask_6(lambda x, a=a, b=b, inv=inv: ((x >> a) & 1) ^ ((x >> b) & 1) ^ inv))
    for a in range(6):
        for b in range(a + 1, 6):
            for c in range(b + 1, 6):
                for inv in (0, 1):
                    ood_set.add(
                        _truth_mask_6(
                            lambda x, a=a, b=b, c=c, inv=inv: ((x >> a) & 1) ^ ((x >> b) & 1) ^ ((x >> c) & 1) ^ inv
                        )
                    )
                # 3-input majority & inverted majority
                ood_set.add(
                    _truth_mask_6(
                        lambda x, a=a, b=b, c=c: int((((x >> a) & 1) + ((x >> b) & 1) + ((x >> c) & 1)) >= 2)
                    )
                )
                ood_set.add(
                    _truth_mask_6(
                        lambda x, a=a, b=b, c=c: int((((x >> a) & 1) + ((x >> b) & 1) + ((x >> c) & 1)) <= 1)
                    )
                )
    # 5-input majority
    for skip in range(6):
        bits = [i for i in range(6) if i != skip]
        ood_set.add(_truth_mask_6(lambda x, bs=bits: int(sum((x >> i) & 1 for i in bs) >= 3)))

    # Strict semantic deduplication across splits and drop constant functions
    const_masks = {0, (1 << 64) - 1}
    familiar_set -= const_masks
    ood_set -= const_masks
    ood_set -= familiar_set
    return sorted(familiar_set), sorted(ood_set)


def sample_boolean_boards(
    rule_masks: list[int],
    n: int,
    seed: int,
    k: int = K,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample n mixed-cost 8x8 boards from a pool of 6-switch Boolean truth tables."""
    py_rng = random.Random(seed)
    t_rng = torch.Generator().manual_seed(seed + 17)
    tables = torch.zeros((n, k, k), dtype=torch.long)
    for idx in range(n):
        chosen_rules = py_rng.sample(rule_masks, k)
        chosen_inputs = py_rng.sample(range(64), k)
        for r, inp in enumerate(chosen_inputs):
            for c, mask in enumerate(chosen_rules):
                tables[idx, r, c] = (mask >> inp) & 1
    costs = 1 + (torch.rand(n, k, generator=t_rng).argsort(1) < (k // 2)).long()
    return tables, costs
