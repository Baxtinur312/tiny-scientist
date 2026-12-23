"""Unit tests for the sealed 52-puzzle diagnostic, matched parameter counts, and branching-depth sampler."""

from __future__ import annotations

from pathlib import Path
import tempfile

import torch

from src.ablate_b1 import build_planner, filter_5x8_holdout, save_planner_checkpoint
from src.diagnostics import (
    build_sealed_5x8_holdout_set,
    enumerate_52_balanced_puzzles,
    summarize_52_puzzle_equivalence,
)
from src.envs import probe_b_counterexample_board
from src.models import BeliefNetwork
from src.train_planner import sample_continuation_batch, score_actions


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


def test_canonical_holdout_guard_bitflip_classes_and_checkpoint_roundtrip() -> None:
    puzzles = enumerate_52_balanced_puzzles()
    eq = summarize_52_puzzle_equivalence(puzzles)
    assert eq["n_bitflip_classes"] == 6
    assert eq["class_sizes_sorted"] == [2, 3, 5, 9, 16, 17]
    assert eq["n_matching_probe_b_under_bitflips"] == 17
    assert eq["opt_openings"] == 206 and eq["total_openings"] == 260

    holdout = build_sealed_5x8_holdout_set()
    assert len(holdout) == 53
    orig_m, _, _ = probe_b_counterexample_board()

    # Permute all 53 sealed boards randomly and verify the holdout guard rejects 100% of them
    rng = torch.Generator().manual_seed(31415)
    permuted = []
    for base_m in [orig_m] + [m for m, _ in puzzles]:
        rp = torch.randperm(5, generator=rng)
        cp = torch.randperm(8, generator=rng)
        permuted.append(base_m[rp][:, cp])
    batch = torch.stack(permuted)
    cleaned, n_rep = filter_5x8_holdout(batch, holdout, torch.Generator().manual_seed(77))
    assert n_rep >= 53
    _, residual = filter_5x8_holdout(cleaned, holdout, torch.Generator().manual_seed(78))
    assert residual == 0

    # Verify save/reload checkpoint produces identical action scores
    belief = BeliefNetwork("axial", "small").eval()
    planner = build_planner("pair_t0_37k", belief.d).eval()
    m = torch.randint(2, (2, 8, 8), generator=rng)
    obs = torch.full((2, 8), -1, dtype=torch.long)
    cost = torch.ones((2, 8), dtype=torch.long)
    budget = torch.tensor([4, 4], dtype=torch.long)
    legal = torch.ones((2, 8), dtype=torch.bool)
    with torch.no_grad():
        before = score_actions(belief, planner, m, obs, cost, budget, legal, "actor")
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "ckpt.pt"
        save_planner_checkpoint(p, planner.state_dict(), "pair_t0_37k", 11, "final", 36813, 32768, "test.pt", 0.88, 0)
        reloaded = build_planner("pair_t0_37k", belief.d).eval()
        blob = torch.load(p, map_location="cpu", weights_only=False)
        reloaded.load_state_dict(blob["model"])
        with torch.no_grad():
            after = score_actions(belief, reloaded, m, obs, cost, budget, legal, "actor")
        assert torch.allclose(before, after, atol=1e-7)
