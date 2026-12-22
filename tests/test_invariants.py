"""Strict mathematical & architectural invariant tests for TinyScientist."""

from __future__ import annotations

import torch

from src.envs import (
    exact_dp_optimum,
    exact_posterior,
    generate_boolean_families,
    probe_b_counterexample_board,
    sample_mixed_cost_boards,
    sample_natural_eval,
    sample_pairs,
)
from src.models import AxialPlanner, BeliefNetwork, MarginalPolicyHead, PairwisePolicyHead
from src.train_belief import belief_loss_fn


def test_pair_sampling_masking_and_gradients() -> None:
    torch.manual_seed(51)
    rng = torch.Generator().manual_seed(782)
    for t in range(4):
        for forced in (False, True):
            data = sample_pairs(rng, 128, t, forced)
            m, a, obs, truth, h, w = data
            assert (truth[obs >= 0] == obs[obs >= 0]).all()
            assert ((obs >= 0).sum(-1) == t).all()
            assert torch.equal(m[::2], m[1::2]) and torch.equal(a[::2], a[1::2])
            assert torch.allclose(w.reshape(-1, 2).sum(1), torch.ones(64))
            assert (truth == m[torch.arange(len(m)), :, h]).all()
            if forced and t > 0:
                old = obs.scatter(1, a[:, -1:], -1)
                assert torch.equal(old[::2], old[1::2])
                q = exact_posterior(m, old)[0].gather(1, a[:, -1:]).flatten()[::2]
                possible = (q > 0) & (q < 1)
                assert torch.allclose(q[possible], w[1::2][possible])
                last = obs.gather(1, a[:, -1:]).flatten().reshape(-1, 2)
                assert (last[possible] == torch.tensor([0, 1])).all()
                assert (w[::2][~possible] == 0.5).all()

            for arch in ("flat", "axial"):
                net = BeliefNetwork(arch, "small")
                small = tuple(i[:8] for i in data)
                loss = belief_loss_fn(net, small, 0.25)
                loss.backward()
                assert torch.isfinite(loss)
                assert all(torch.isfinite(p.grad).all() for p in net.parameters())
                # Verify observed labels do not affect the unseen-row loss
                y_flip = small[3].clone()
                y_flip[small[2] >= 0] = 1 - y_flip[small[2] >= 0]
                assert torch.allclose(belief_loss_fn(net, (*small[:3], y_flip, *small[4:]), 0.25), loss)


def test_exact_permutation_equivariance_all_architectures() -> None:
    torch.manual_seed(17)
    belief = BeliefNetwork("axial", "small").eval()
    axial_plan = AxialPlanner(d_cell=64).eval()
    pair_plan = PairwisePolicyHead(d_cell=64).eval()
    marg_plan = MarginalPolicyHead(prior_scale=0.0).eval()

    for k in (8, 10, 12):
        m, a, o = sample_natural_eval(8, 2, k)
        r = torch.randperm(k)
        c = torch.randperm(k)
        m_p = m[:, r][:, :, c]
        o_p = o[:, r]
        a_p = r.argsort()[a]

        rl, cl, cells = belief.forward_with_cells(m, o)
        rl_p, cl_p, cells_p = belief.forward_with_cells(m_p, o_p)
        torch.testing.assert_close(rl_p, rl[:, r], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(cl_p, cl[:, c], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(cells_p, cells[:, r][:, :, c], atol=1e-5, rtol=1e-5)

        # Verify all planning heads preserve exact row & column permutation equivariance
        costs = 1 + (torch.arange(k) % 2)[None].expand(len(m), -1).long()
        costs_p = costs[:, r]
        budget = torch.full((len(m),), 3, dtype=torch.long)
        legal = (o < 0) & (costs <= budget[:, None])
        legal_p = legal[:, r]

        for planner in (axial_plan, pair_plan, marg_plan):
            s1 = planner(m, o, cells, rl.sigmoid(), cl.softmax(-1), costs, budget, legal)
            s2 = planner(m_p, o_p, cells_p, rl_p.sigmoid(), cl_p.softmax(-1), costs_p, budget, legal_p)
            torch.testing.assert_close(s2, s1[:, r], atol=1e-4, rtol=1e-4)


def test_dp_edge_cases_probe_b_and_boolean_ood_split() -> None:
    # Perfect binary identifier matrix -> 100% optimal
    m_perfect = torch.tensor([[(j >> (r % 3)) & 1 for j in range(8)] for r in range(8)])
    assert exact_dp_optimum(m_perfect, torch.ones(8, dtype=torch.long), budget=3) == 1.0
    assert exact_dp_optimum(torch.zeros_like(m_perfect), torch.ones(8, dtype=torch.long), budget=3) == 0.0

    # 5-row Probe-B counterexample: all 5 rows are 50/50, but Probe B caps at 4/8!
    m_b, _, scores = probe_b_counterexample_board()
    assert (m_b.sum(dim=1) == 4).all()
    assert scores == [8, 4, 8, 8, 8]

    # Boolean 6-switch families: zero semantic overlap between familiar AND/OR/NOT and OOD XOR/Majority
    fam, ood = generate_boolean_families()
    assert len(fam) >= 100
    assert len(ood) >= 80
    assert len(set(fam) & set(ood)) == 0

    # Mixed-cost boards have exactly 4 cost-1 and 4 cost-2 probes per board
    mc_m, mc_c = sample_mixed_cost_boards(32, torch.Generator().manual_seed(9))
    assert mc_m.shape == (32, 8, 8)
    assert ((mc_c == 1).sum(dim=1) == 4).all()
    assert ((mc_c == 2).sum(dim=1) == 4).all()


if __name__ == "__main__":
    torch.set_num_threads(2)
    test_pair_sampling_masking_and_gradients()
    test_exact_permutation_equivariance_all_architectures()
    test_dp_edge_cases_probe_b_and_boolean_ood_split()
    print("ALL INVARIANTS PASSED")
