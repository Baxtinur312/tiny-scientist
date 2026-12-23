"""Unit tests for Phase B4/B5/B6 noisy Bayesian posteriors, exact probabilistic DP, equivariance, and strict search budgets."""

from __future__ import annotations

import torch

from src.envs import exact_posterior
from src.noisy_envs import (
    _bayesian_step_posterior,
    evaluate_exact_noisy_heuristic,
    exact_mutual_information_batch,
    exact_noisy_posterior_batch,
    expected_calibration_error,
    sample_noisy_boards,
    solve_exact_noisy_dp,
    voi_scores_batch,
)
from src.noisy_models import NoisyAxialBeliefNet, NoisyAxialPlanner
from src.noisy_search import prob_lookahead_choose_action


def test_noisy_bayesian_posterior_limits_and_repeat_cancellation() -> None:
    """Verify eps=0 matches deterministic Bayes, eps=0.5 gives zero MI, and (n1=1,n0=1) cancels to uniform."""
    rng = torch.Generator().manual_seed(4242)
    m, _, _ = sample_noisy_boards(6, 8, 8, rng, "fixed_10", "mixed")
    n0 = torch.zeros((6, 8), dtype=torch.long)
    n1 = torch.zeros((6, 8), dtype=torch.long)
    obs = torch.full((6, 8), -1, dtype=torch.long)
    for i in range(6):
        h = i % 8
        for r in (0, 3):
            bit = int(m[i, r, h].item())
            obs[i, r] = bit
            if bit == 1:
                n1[i, r] = 1
            else:
                n0[i, r] = 1

    # 1. Exact deterministic limit at eps == 0
    _, rp0 = exact_noisy_posterior_batch(m, n0, n1, torch.zeros((6, 8)))
    ref_rp, _ = exact_posterior(m, obs)
    assert float((rp0 - ref_rp).abs().max().item()) < 1e-5

    # 2. Symmetric cancellation: observing one 1 and one 0 on the same row cancels back to uniform prior!
    n0_sym = torch.zeros((2, 8), dtype=torch.long)
    n1_sym = torch.zeros((2, 8), dtype=torch.long)
    n0_sym[:, 2] = 1
    n1_sym[:, 2] = 1
    cp_sym, _ = exact_noisy_posterior_batch(m[:2], n0_sym, n1_sym, torch.full((2, 8), 0.15))
    assert float((cp_sym - 0.125).abs().max().item()) < 1e-5

    # 3. Pure noise (eps ~ 0.499) yields ~0 mutual information
    _, rp_noise = exact_noisy_posterior_batch(m[:2], torch.zeros((2, 8), dtype=torch.long), torch.zeros((2, 8), dtype=torch.long), torch.full((2, 8), 0.499))
    mi_noise = exact_mutual_information_batch(rp_noise, torch.full((2, 8), 0.499))
    assert float(mi_noise.max().item()) < 1e-4

    # 4. ECE sanity check
    perfect_p = torch.eye(4)
    perfect_y = torch.arange(4)
    assert expected_calibration_error(perfect_p, perfect_y) < 1e-6


def test_exact_noisy_dp_dominates_heuristics_and_respects_stop_penalty() -> None:
    """Exact probabilistic DP must >= IG greedy and VOI greedy, and stop immediately under huge lambda."""
    rng = torch.Generator().manual_seed(7788)
    ms, cs, es = sample_noisy_boards(10, 6, 6, rng, "heterogeneous", "mixed")
    for i in range(10):
        for lam in (0.0, 0.05):
            dp = solve_exact_noisy_dp(ms[i], cs[i], es[i], budget=3, allow_repeats=True, cost_penalty=lam, allow_stop=True)
            ig_r, _, _, _ = evaluate_exact_noisy_heuristic(ms[i], cs[i], es[i], 3, "ig_greedy", True, lam, True)
            voi_r, _, _, _ = evaluate_exact_noisy_heuristic(ms[i], cs[i], es[i], 3, "myopic_voi", True, lam, True)
            assert dp.expected_return >= ig_r - 1e-7
            assert dp.expected_return >= voi_r - 1e-7

    # High cost penalty (lambda=1.0 > max possible accuracy gain) must force immediate STOP (-1)
    dp_stop = solve_exact_noisy_dp(ms[0], cs[0], es[0], budget=3, allow_repeats=True, cost_penalty=1.0, allow_stop=True)
    assert dp_stop.first_action == -1 and abs(dp_stop.expected_return - 1.0 / 6.0) < 1e-6


def test_noisy_models_variable_size_and_exact_permutation_equivariance() -> None:
    """NoisyAxialBeliefNet and NoisyAxialPlanner must be permutation-equivariant and STOP/value-invariant."""
    torch.manual_seed(13)
    bnet = NoisyAxialBeliefNet(d=64, ff=160, depth=2).eval()
    pln = NoisyAxialPlanner(d_cell=64, d_plan=64, ff=128, n_blocks=2).eval()

    for nr, nc in [(6, 6), (10, 12)]:
        m = torch.randint(2, (2, nr, nc))
        n0 = torch.randint(0, 3, (2, nr))
        n1 = torch.randint(0, 3, (2, nr))
        eps = torch.rand(2, nr) * 0.25
        cost = torch.randint(1, 3, (2, nr))
        bud = torch.tensor([4, 3], dtype=torch.long)
        lam = torch.tensor([0.0, 0.04], dtype=torch.float32)
        leg = cost <= bud[:, None]

        rp_perm = torch.randperm(nr)
        cp_perm = torch.randperm(nc)

        with torch.no_grad():
            rl1, cl1, cells1 = bnet.forward_with_cells(m, n0, n1, eps)
            logits1, val1 = pln(m, n0, n1, eps, cells1, rl1.sigmoid(), cl1.softmax(-1), cost, bud, lam, leg)

            m_p = m[:, rp_perm][:, :, cp_perm]
            n0_p, n1_p, eps_p, cost_p, leg_p = n0[:, rp_perm], n1[:, rp_perm], eps[:, rp_perm], cost[:, rp_perm], leg[:, rp_perm]
            rl2, cl2, cells2 = bnet.forward_with_cells(m_p, n0_p, n1_p, eps_p)
            logits2, val2 = pln(m_p, n0_p, n1_p, eps_p, cells2, rl2.sigmoid(), cl2.softmax(-1), cost_p, bud, lam, leg_p)

            assert float((rl1[:, rp_perm] - rl2).abs().max().item()) < 1e-5
            assert float((cl1[:, cp_perm] - cl2).abs().max().item()) < 1e-5
            assert float((logits1[:, :nr][:, rp_perm] - logits2[:, :nr]).abs().max().item()) < 1e-5
            assert float((logits1[:, nr] - logits2[:, nr]).abs().max().item()) < 1e-5  # STOP logit invariant
            assert float((val1 - val2).abs().max().item()) < 1e-5                      # Value invariant


def test_probabilistic_lookahead_strict_node_budget_invariant() -> None:
    """Probabilistic search must NEVER exceed max_nodes across arbitrary sizes and budgets."""
    rng = torch.Generator().manual_seed(314159)
    ms, cs, es = sample_noisy_boards(12, 12, 12, rng, "heterogeneous", "mixed")
    for i in range(12):
        m_rows = ms[i].tolist()
        costs = cs[i].tolist()
        eps_l = es[i].tolist()
        p = [1.0 / 12.0] * 12
        z = [0] * 12
        for cap in (0, 1, 4, 8, 12):
            dec = prob_lookahead_choose_action(
                m_rows, costs, eps_l, p, z, z, budget=4, allow_repeats=True,
                cost_penalty=0.0, allow_stop=True, max_nodes=cap, max_depth=3, branch_k=3,
            )
            assert dec.nodes_expanded <= cap, f"Exceeded max_nodes: {dec.nodes_expanded} > {cap}"
            assert -1 <= dec.action < 12


def test_mixed_regimes_batch_size_2_coverage_and_voi_batch_exactness() -> None:
    """Verify mixed_regimes never starves heterogeneous noise at n=2 and voi_scores_batch matches scalar exact math."""
    rng = torch.Generator().manual_seed(2026)
    saw_hetero = False
    for _ in range(60):
        _, c, e = sample_noisy_boards(2, 8, 8, rng, "mixed_regimes", "mixed")
        for b in range(2):
            if float(e[b, c[b] == 1].min().item()) >= 0.149 and float(e[b, c[b] == 2].max().item()) <= 0.051:
                saw_hetero = True
    assert saw_hetero, "batch_size=2 must sample heterogeneous noise regime!"

    # Verify vectorized voi_scores_batch matches scalar _bayesian_step_posterior VOI to <1e-6
    m, c, e = sample_noisy_boards(4, 8, 8, rng, "heterogeneous", "mixed")
    cp = torch.softmax(torch.randn(4, 8, generator=rng), dim=-1)
    lam = torch.tensor([0.0, 0.0, 0.04, 0.04])
    vec = voi_scores_batch(m, cp, e, c, lam)
    for b in range(4):
        p_l = cp[b].tolist()
        cur_mp = max(p_l)
        for r in range(8):
            q1, p1, p0 = _bayesian_step_posterior(p_l, m[b, r].tolist(), float(e[b, r].item()))
            gain = max(0.0, q1 * max(p1) + (1.0 - q1) * max(p0) - cur_mp)
            lv = float(lam[b].item())
            cv = float(c[b, r].item())
            expected = (gain - lv * cv) if lv > 0.0 else (gain / cv)
            assert abs(float(vec[b, r].item()) - expected) < 1e-6


def test_two_tier_strict_node_cap_and_neural_value_leaf_integration() -> None:
    """Verify 2-tier adaptive search obeys strict 1+(N-1)<=N per-step cap and value_head leaf runs cleanly."""
    from src.noisy_search import evaluate_noisy_neural_exact_tree

    torch.manual_seed(101)
    bnet = NoisyAxialBeliefNet(d=32, ff=64, depth=2).eval()
    pln = NoisyAxialPlanner(d_cell=32, d_plan=32, ff=64, n_blocks=1).eval()
    rng = torch.Generator().manual_seed(555)
    ms, cs, es = sample_noisy_boards(4, 6, 6, rng, "heterogeneous", "mixed")
    for i in range(4):
        ev_2t = evaluate_noisy_neural_exact_tree(
            bnet, pln, ms[i], cs[i], es[i], budget=4, allow_repeats=True, cost_penalty=0.0,
            allow_stop=True, search_max_nodes=8, search_depth=3, search_branch_k=3,
            two_tier_val_margin=0.99,  # Forces tier-2 escalation on every b>=3 step!
        )
        assert ev_2t["max_step_nodes_observed"] <= 8.0, f"2-tier overrun: {ev_2t['max_step_nodes_observed']} > 8"

        ev_vl = evaluate_noisy_neural_exact_tree(
            bnet, pln, ms[i], cs[i], es[i], budget=3, allow_repeats=True, cost_penalty=0.12,
            allow_stop=True, search_max_nodes=6, search_depth=2, search_branch_k=2,
            use_neural_value_leaf=True,
        )
        assert ev_vl["max_step_nodes_observed"] <= 6.0
        assert 0.0 <= ev_vl["early_stop_rate"] <= 1.0
