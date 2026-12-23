"""Unit tests for the sealed 52-puzzle diagnostic, matched parameter counts, and branching-depth sampler."""

from __future__ import annotations

import torch

from src.ablate_b1 import build_planner
from src.diagnostics import enumerate_52_balanced_puzzles
from src.models import BeliefNetwork
from src.train_planner import sample_continuation_batch


def test_52_balanced_puzzles_exact_count_and_properties() -> None:
    puzzles = enumerate_52_balanced_puzzles()
    assert len(puzzles) == 52
    for m, scores in puzzles:
        assert m.shape == (5, 8)
        assert (m.sum(dim=1) == 4).all(), "Every row must be 50/50 balanced"
        cols = [tuple(m[:, c].tolist()) for c in range(8)]
        assert len(set(cols)) == 8, "All 8 columns must be distinct"
        rows = [tuple(m[r, :].tolist()) for r in range(5)]
        assert len(set(rows)) == 5, "All 5 rows must be distinct"
        assert max(scores) == 8 and min(scores) < 8


def test_matched_parameter_counts_and_branching_depth_bounds() -> None:
    p_pair = sum(p.numel() for p in build_planner("pair_d02_37k", 64).parameters())
    p_axial = sum(p.numel() for p in build_planner("axial_d02_37k", 64).parameters())
    assert abs(p_pair - p_axial) / max(p_pair, p_axial) < 0.10, (
        f"Matched arms diverged in param count: pair={p_pair}, axial={p_axial}"
    )

    belief = BeliefNetwork("axial", "small").eval().requires_grad_(False)
    rng = torch.Generator().manual_seed(101)
    _, _, obs, _, _, _, _ = sample_continuation_batch(
        belief, None, "learned_eig_cost", n_boards=128, rng=rng, device=torch.device("cpu"), all_depths=True
    )
    depths = (obs >= 0).sum(dim=1)
    assert int((depths == 3).sum().item()) == 0, "Depth 3 cannot leave >=2 legal moves under budget 4"
    assert int((depths == 0).sum().item()) > 0
    assert int((depths == 1).sum().item()) > 0
    assert int((depths == 2).sum().item()) > 0
