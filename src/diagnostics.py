"""Sealed structural generalization diagnostics (STRICTLY EVALUATION-ONLY — NEVER TRAINED ON).

Exhaustively enumerates all structurally distinct 5x8 balanced-probe puzzles satisfying:
  - 5 distinct rows, each with exactly four 1s and four 0s (every first probe is 50/50)
  - 8 distinct candidate columns
  - Unit probe costs (1) and budget 3
  - At least one first probe allows 8/8 unique identification AND at least one rules it out (< 8/8)
  - Deduplicated up to exact row and column permutations
  - Excluding the original Probe-B board (yielding 52 distinct held-out puzzle types)
"""

from __future__ import annotations

import functools
import itertools

import torch
from torch import nn

from src.envs import probe_b_counterexample_board
from src.models import BeliefNetwork
from src.train_planner import score_actions, simulate_episodes


def _canonical_5x8(cols: tuple[int, ...]) -> tuple[int, ...]:
    """Exact canonical form of a 5x8 binary matrix under all 5! row and 8! column permutations."""
    best: tuple[int, ...] | None = None
    # Column order canonicalizes trivially by sorting column bit-integers after permuting rows!
    for perm in itertools.permutations(range(5)):
        mapped = []
        for col in cols:
            v = 0
            for new_r, old_r in enumerate(perm):
                if (col >> old_r) & 1:
                    v |= 1 << new_r
            mapped.append(v)
        mapped.sort()
        cand = tuple(mapped)
        if best is None or cand < best:
            best = cand
    assert best is not None
    return best


def _first_probe_dp_scores(rows_masks: tuple[int, ...], budget: int = 3) -> list[int]:
    """Return max identifiable secrets (out of 8) when starting with each of the 5 probes."""
    n_rows = len(rows_masks)

    @functools.lru_cache(None)
    def solve(s: int, used: int, left: int) -> int:
        cnt = s.bit_count()
        if cnt <= 1 or left == 0:
            return int(cnt == 1)
        best_val = 0
        for r in range(n_rows):
            if used & (1 << r):
                continue
            rm = rows_masks[r]
            v = solve(s & rm, used | (1 << r), left - 1) + solve(s & ~rm, used | (1 << r), left - 1)
            if v > best_val:
                best_val = v
        return best_val

    out = []
    full = (1 << 8) - 1
    for r in range(n_rows):
        rm = rows_masks[r]
        out.append(solve(full & rm, 1 << r, budget - 1) + solve(full & ~rm, 1 << r, budget - 1))
    return out


def enumerate_52_balanced_puzzles() -> list[tuple[torch.Tensor, list[int]]]:
    """Exhaustively enumerate all 52 structurally distinct 5x8 balanced-probe trap puzzles.

    Excludes the original Probe-B board. Returns list of `(m_5x8, first_probe_dp_scores)`.
    """
    orig_m, _, _ = probe_b_counterexample_board()
    orig_cols = tuple(
        sum(int(orig_m[r, c].item()) << r for r in range(5))
        for c in range(8)
    )
    orig_canon = _canonical_5x8(orig_cols)

    # Fix row 0 = (0,0,0,0, 1,1,1,1) without loss of generality (column permutation).
    # Columns 0..3 have bit0=0 and distinct 4-bit patterns in 0..15;
    # Columns 4..7 have bit0=1 and distinct 4-bit patterns in 0..15.
    # For rows 1..4 to each have sum 4, sum(left 4 patterns) + sum(right 4 patterns) == (4,4,4,4).
    by_sum: dict[tuple[int, int, int, int], list[tuple[int, int, int, int]]] = {}
    for quad in itertools.combinations(range(16), 4):
        s = tuple(sum((x >> b) & 1 for x in quad) for b in range(4))
        by_sum.setdefault(s, []).append(quad)

    seen: set[tuple[int, ...]] = {orig_canon}
    puzzles: list[tuple[torch.Tensor, list[int]]] = []

    for s_left, left_quads in by_sum.items():
        s_right = tuple(4 - v for v in s_left)
        if s_right not in by_sum:
            continue
        right_quads = by_sum[s_right]
        for lq in left_quads:
            for rq in right_quads:
                # Build 8 column 5-bit integers: bit 0 is 0 for lq, 1 for rq; bits 1..4 are shifted
                cols = tuple((x << 1) for x in lq) + tuple(((x << 1) | 1) for x in rq)
                # Build 5 row 8-bit masks and verify all 5 rows are distinct
                row_masks = tuple(
                    sum(((cols[c] >> r) & 1) << c for c in range(8))
                    for r in range(5)
                )
                if len(set(row_masks)) < 5:
                    continue
                canon = _canonical_5x8(cols)
                if canon in seen:
                    continue
                scores = _first_probe_dp_scores(row_masks, budget=3)
                if max(scores) == 8 and min(scores) < 8:
                    seen.add(canon)
                    m = torch.tensor(
                        [[(cols[c] >> r) & 1 for c in range(8)] for r in range(5)],
                        dtype=torch.long,
                    )
                    puzzles.append((m, scores))

    return puzzles


@torch.no_grad()
def evaluate_52_balanced_puzzles(
    belief_net: BeliefNetwork | None,
    planner: nn.Module | None,
    mode: str,
    device: torch.device,
    puzzles: list[tuple[torch.Tensor, list[int]]],
    perms_per_puzzle: int = 32,
    seed: int = 99001,
) -> dict[str, float]:
    """Evaluate a policy on all 52 balanced puzzles across `perms_per_puzzle` random orderings."""
    if planner is not None:
        planner.eval()
    rng = torch.Generator().manual_seed(seed)
    c_unit = torch.ones((1, 5), dtype=torch.long, device=device)

    opt_first = 0
    perfect_puzzles = 0
    total_secrets = 0.0
    total_evals = 0

    for m_base, dp_scores in puzzles:
        opt_rows = {r for r, sc in enumerate(dp_scores) if sc == 8}
        for _ in range(perms_per_puzzle):
            r_perm = torch.randperm(5, generator=rng)
            c_perm = torch.randperm(8, generator=rng)
            m = m_base[r_perm][:, c_perm].unsqueeze(0).to(device)
            obs = torch.full((1, 5), -1, dtype=torch.long, device=device)
            budget = torch.tensor([3], dtype=torch.long, device=device)
            legal = torch.ones((1, 5), dtype=torch.bool, device=device)

            scores = score_actions(belief_net, planner, m, obs, c_unit, budget, legal, mode)
            pick = int(scores.argmax(dim=1).item())
            orig_row = int(r_perm[pick].item())
            if orig_row in opt_rows:
                opt_first += 1

            h = torch.arange(8, device=device)
            r = simulate_episodes(
                belief_net,
                planner,
                m.expand(8, -1, -1),
                c_unit.expand(8, -1),
                h,
                mode,
                budget_init=3,
            )[0]
            solved = float(r.mean().item())
            total_secrets += solved
            if solved == 1.0:
                perfect_puzzles += 1
            total_evals += 1

    if planner is not None:
        planner.train()

    return {
        "puzzles": len(puzzles),
        "perms_per_puzzle": perms_per_puzzle,
        "optimal_first_probe": round(opt_first / total_evals, 5),
        "perfect_puzzle_rate": round(perfect_puzzles / total_evals, 5),
        "individual_secret_id": round(total_secrets / total_evals, 5),
    }
