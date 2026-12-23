"""Unit tests for Phase B2 (Objective Alignment & Exact Endgame) and Phase B3 (Safe Branch-and-Bound)."""

from __future__ import annotations

import torch

from src.envs import exact_dp_optimum, sample_mixed_cost_boards
from src.models import PairwisePolicyHead
from src.search import (
    choose_heuristic_probe,
    combinatorial_ub,
    evaluate_b2_hybrid_board,
    execute_policy_tree,
    extract_board_bitmasks,
    precompute_max_probes,
    solve_bnb,
    solve_exact_dp,
    unsafe_topk_opening_loss,
)


def test_objective_misalignment_2plus2_vs_1plus3_counterexample() -> None:
    """Explicit 4-secret budget-1 proof: 2+2 gives 1.00 bit (0% ID) while 1+3 gives 0.81 bits (25% ID)."""
    m = torch.tensor(
        [
            [0, 0, 1, 1],  # Probe 0: 2+2 split -> 1.00 bit EIG, 0/4 singleton ID
            [1, 0, 0, 0],  # Probe 1: 1+3 split -> 0.81 bit EIG, 1/4 singleton ID
        ],
        dtype=torch.long,
    )
    c = torch.tensor([1, 1], dtype=torch.long)

    acc_eig, _ = evaluate_b2_hybrid_board(m, c, budget=1, base_mode="exact_eig_cost", endgame_budget=0)
    acc_ub, _ = evaluate_b2_hybrid_board(m, c, budget=1, base_mode="ub_peeling", endgame_budget=0)
    acc_eig_b1, _ = evaluate_b2_hybrid_board(m, c, budget=1, base_mode="exact_eig_cost", endgame_budget=1)

    assert acc_eig == 0.0, f"Entropy greedy should pick 2+2 and score 0%, got {acc_eig}"
    assert acc_ub == 0.25, f"UB-peeling should pick 1+3 and score 25%, got {acc_ub}"
    assert acc_eig_b1 == 0.25, f"Exact b=1 endgame should pick 1+3 and score 25%, got {acc_eig_b1}"


def test_combinatorial_ub_provably_admissible_across_random_states() -> None:
    """Verify combinatorial_ub(n, k_max) >= exact_dp optimum on 100% of 120 random states."""
    rng = torch.Generator().manual_seed(202612)
    for k_size, budget in [(8, 3), (8, 4), (12, 4), (16, 3)]:
        ms, cs = sample_mixed_cost_boards(30, rng, k=k_size)
        for i in range(30):
            _, costs, n_cols = extract_board_bitmasks(ms[i], cs[i])
            k_max = precompute_max_probes(costs, budget)[budget]
            ub = combinatorial_ub(n_cols, k_max)
            exact = solve_exact_dp(ms[i], cs[i], budget).identifiable
            assert ub >= exact, f"Inadmissible UB={ub} < exact={exact} on {k_size}x{k_size} b={budget}"

    # Verify exact peeling threshold at n=32, k=4: 8+24 -> UB=15 beats 16+16 -> UB=14
    assert combinatorial_ub(32, 4) == 15
    assert combinatorial_ub(8, 3) + combinatorial_ub(24, 3) == 15
    assert combinatorial_ub(16, 3) + combinatorial_ub(16, 3) == 14


def test_lossless_bnb_matches_exact_dp_across_all_orderings_and_reduces_nodes() -> None:
    """Every lossless B&B ordering must match exact DP identically and execute its exact policy."""
    rng = torch.Generator().manual_seed(88421)
    ms, cs = sample_mixed_cost_boards(32, rng, k=8)

    dp_total_nodes = 0
    bnb_ub_total_nodes = 0
    for i in range(32):
        ref = exact_dp_optimum(ms[i], cs[i], budget=4)
        r_dp = solve_exact_dp(ms[i], cs[i], budget=4)
        assert abs(r_dp.accuracy - ref) < 1e-9
        dp_total_nodes += r_dp.nodes_expanded

        for ordering in ("natural", "entropy", "ub_peeling"):
            rb = solve_bnb(ms[i], cs[i], budget=4, ordering=ordering)
            assert rb.exact and rb.identifiable == r_dp.identifiable
            rm, co, nc = extract_board_bitmasks(ms[i], cs[i])
            exec_acc = execute_policy_tree(rm, co, nc, 4, rb.policy)
            assert abs(exec_acc - ref) < 1e-9
            if ordering == "ub_peeling":
                bnb_ub_total_nodes += rb.nodes_expanded

        # Arbitrary reversed root priority must STILL remain 100% lossless!
        rev_pri = [float(i - r) for r in range(8)]
        r_pri = solve_bnb(ms[i], cs[i], budget=4, ordering="ub_peeling", root_priority=rev_pri)
        assert r_pri.exact and r_pri.identifiable == r_dp.identifiable

    assert bnb_ub_total_nodes < dp_total_nodes, (
        f"Expected B&B to expand fewer nodes than unordered DP ({bnb_ub_total_nodes} vs {dp_total_nodes})"
    )


def test_exact_endgame_b2_matches_dp_at_budget_2_and_anytime_bnb_valid() -> None:
    rng = torch.Generator().manual_seed(44112)
    ms, cs = sample_mixed_cost_boards(24, rng, k=8)
    for i in range(24):
        ref2 = exact_dp_optimum(ms[i], cs[i], budget=2)
        eg2, _ = evaluate_b2_hybrid_board(ms[i], cs[i], budget=2, base_mode="exact_eig_cost", endgame_budget=2)
        assert abs(eg2 - ref2) < 1e-9

    # Anytime node-limited B&B on 16x16 must return valid legal accuracy <= exact DP
    m16, c16 = sample_mixed_cost_boards(8, rng, k=16)
    for i in range(8):
        rdp = solve_exact_dp(m16[i], c16[i], budget=4, record_root_scores=True)
        r_any = solve_bnb(m16[i], c16[i], budget=4, ordering="ub_peeling", max_nodes=12)
        assert 0.0 <= r_any.accuracy <= rdp.accuracy + 1e-9
        # Unsafe top-k diagnostic sanity check
        assert rdp.root_scores is not None
        worst_first = [-float(rdp.root_scores.get(r, 0)) for r in range(16)]
        dropped, loss = unsafe_topk_opening_loss(rdp.root_scores, worst_first, 16, top_k=2)
        assert isinstance(dropped, bool) and loss >= 0.0


def test_factorized_pairwise_head_exact_equivalence() -> None:
    """Factorized chunked PairwisePolicyHead must match naive O(B*R^2*C) dense expansion to FP32 precision."""
    torch.manual_seed(17)
    head = PairwisePolicyHead(d_cell=64, d_pair=48, d_proj=24).eval()
    b, r, c = 2, 12, 12
    m = torch.randint(2, (b, r, c))
    obs = torch.full((b, r), -1)
    cells = torch.randn(b, r, c, 64)
    rp = torch.rand(b, r)
    cp = torch.softmax(torch.randn(b, c), dim=-1)
    costs = torch.randint(1, 3, (b, r))
    budget = torch.tensor([4, 3])
    legal = torch.ones(b, r, dtype=torch.bool)
    legal[0, 3] = False

    with torch.no_grad():
        fast = head(m, obs, cells, rp, cp, costs, budget, legal, row_chunk=3)
        z = head.cell_proj(cells)
        dp = head.d_proj
        pair_in = torch.cat(
            (
                z[:, :, None, :, :].expand(b, r, r, c, dp),
                z[:, None, :, :, :].expand(b, r, r, c, dp),
                m[:, :, None, :, None].float().expand(b, r, r, c, 1),
                m[:, None, :, :, None].float().expand(b, r, r, c, 1),
                (costs.float() / 2.0)[:, :, None, None, None].expand(b, r, r, c, 1),
                (costs.float() / 2.0)[:, None, :, None, None].expand(b, r, r, c, 1),
                (budget.float() / 4.0)[:, None, None, None, None].expand(b, r, r, c, 1),
                cp[:, None, None, :, None].expand(b, r, r, c, 1),
            ),
            dim=-1,
        )
        pf = head.pair_mlp(pair_in).mean(dim=3) * legal[:, None, :, None].float()
        att = head.attn_over_j(pf.reshape(b * r, r, -1)).reshape(b, r, r, -1)
        j_mask = legal[:, None, :, None].float()
        ref = head.out((att * j_mask).sum(dim=2) / j_mask.sum(dim=2).clamp_min(1.0)).squeeze(-1)
        assert float((fast - ref).abs().max().item()) < 1e-5


def test_strict_node_budget_invariant_and_heterogeneous_cost_ub_counterexample() -> None:
    """Verify strict nodes_expanded <= max_nodes on 32x32 b=5 (0/32 overruns) and 16-cand heterogeneous counterexample."""
    rng = torch.Generator().manual_seed(998877)
    m32, c32 = sample_mixed_cost_boards(32, rng, k=32)
    for i in range(32):
        for ordering in ("entropy", "ub_peeling"):
            rb = solve_bnb(m32[i], c32[i], budget=5, ordering=ordering, max_nodes=8)
            assert rb.nodes_expanded <= 8, f"Node overrun: {rb.nodes_expanded} > 8 on board {i}"

    # Verify external latency > time_limit_ms flags budget_feasible=False and performs 0 search expansions
    rb_inf = solve_bnb(m32[0], c32[0], budget=4, ordering="ub_peeling", time_limit_ms=0.5, include_external_ms=7.7)
    assert not rb_inf.budget_feasible and rb_inf.nodes_expanded == 0

    # Heterogeneous-cost counterexample (n=16 <= 2^4, b=4):
    #   Probe 0 (cost 2): 8+8 split -> EIG/cost = 0.50 bit/unit, UB(8,2)+UB(8,2) = 3+3 = 6
    #   Probe 1 (cost 1): 1+15 split -> EIG/cost = 0.337 bit/unit, UB(1,3)+UB(15,3) = 1+7 = 8
    # Proves UB-peeling does NOT reduce to entropy/cost merely because n <= 2^k under mixed costs!
    row0 = [0] * 8 + [1] * 8
    row1 = [1] + [0] * 15
    # Add 3 dummy cost-1 rows so k_table[3] == 3
    extra = [[0, 1] * 8 for _ in range(3)]
    m_het = torch.tensor([row0, row1] + extra, dtype=torch.long)
    c_het = torch.tensor([2, 1, 1, 1, 1], dtype=torch.long)
    # Only compare probes 0 and 1 by restricting board to those 2 rows + cost-1 budget table
    rm, costs, nc = extract_board_bitmasks(m_het[:2], c_het[:2])
    k_tab = [0, 1, 2, 3, 4]  # represents 4 unit-cost probes elsewhere on the board
    full = (1 << nc) - 1
    assert choose_heuristic_probe(full, 4, rm, costs, k_tab, "exact_eig_cost") == 0
    assert choose_heuristic_probe(full, 4, rm, costs, k_tab, "ub_peeling") == 1
