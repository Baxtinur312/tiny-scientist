"""Unit tests for Phase B0 & B1 simulation, RLOO advantages, and continuation sampling."""

from __future__ import annotations

import torch

from src.envs import sample_mixed_cost_boards
from src.models import AxialPlanner, BeliefNetwork, MarginalPolicyHead, PairwisePolicyHead
from src.train_planner import (
    evaluate_probe_b_avoidance,
    rloo_advantages,
    sample_continuation_batch,
    simulate_episodes,
)


def test_rloo_advantages_exact_values() -> None:
    reward = torch.tensor([[1.0, 0.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0]])
    adv = rloo_advantages(reward)
    torch.testing.assert_close(adv[0], torch.tensor([2 / 3, -2 / 3, 2 / 3, -2 / 3]))
    torch.testing.assert_close(adv[1], torch.zeros(4))


def test_simulate_episodes_legal_and_differentiable() -> None:
    torch.manual_seed(7)
    belief = BeliefNetwork("axial", "small").eval().requires_grad_(False)
    m, cost = sample_mixed_cost_boards(8, torch.Generator().manual_seed(11))
    h = torch.arange(8)

    for planner in (MarginalPolicyHead(), PairwisePolicyHead(64), AxialPlanner(64)):
        r, logp, ent = simulate_episodes(belief, planner, m, cost, h, mode="sample")
        assert logp.requires_grad
        assert r.shape == logp.shape == ent.shape == (8,)
        assert torch.isfinite(logp).all() and torch.isfinite(ent).all()
        assert set(r.tolist()) <= {0.0, 1.0}


def test_all_depth_continuation_sampler_valid_distinct_pairs() -> None:
    torch.manual_seed(19)
    belief = BeliefNetwork("axial", "small").eval().requires_grad_(False)
    rng = torch.Generator().manual_seed(23)
    m, cost, obs, budget, legal, top2, r_pair = sample_continuation_batch(
        belief,
        cont_planner=None,
        cont_mode="learned_eig_cost",
        n_boards=16,
        rng=rng,
        device=torch.device("cpu"),
        all_depths=True,
    )
    assert m.shape == (16, 8, 8)
    assert top2.shape == (16, 2)
    assert r_pair.shape == (16, 2)
    # Paired sampled actions must be distinct and legal
    assert (top2[:, 0] != top2[:, 1]).all()
    idx = torch.arange(16)
    assert legal[idx, top2[:, 0]].all() and legal[idx, top2[:, 1]].all()
    assert ((obs >= 0).sum(dim=1) > 0).any(), "all_depths=True must visit depth t > 0 states"
    assert set(r_pair.flatten().tolist()) <= {0.0, 1.0}


def test_probe_b_diagnostic_runs_cleanly() -> None:
    torch.manual_seed(3)
    belief = BeliefNetwork("axial", "small").eval().requires_grad_(False)
    planner = AxialPlanner(64).eval()
    avoid, solve = evaluate_probe_b_avoidance(belief, planner, torch.device("cpu"), n_perms=10)
    assert 0.0 <= avoid <= 1.0 and 0.0 <= solve <= 1.0
