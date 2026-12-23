"""Unit tests for Phase B5.3 (Unknown Sensor Reliability) and Phase B6.2 (VoC Head)."""

from __future__ import annotations

import torch

from src.train_voc import VoCHead, extract_voc_features
from src.unknown_noise import (
    EPS_HI,
    EPS_LO,
    UnknownNoiseBeliefNet,
    UnknownNoisePlanner,
    evaluate_classical_unknown_policy,
    exact_unknown_posterior_batch,
    exact_unknown_step_posterior,
    sample_unknown_noise_boards,
    solve_exact_unknown_dp,
    unknown_prob_search_choose_action,
)


def test_unknown_reliability_contradiction_breaks_known_noise_cancellation():
    """Observing (1, 0) on row 0 under hidden bimodal eps in {0.02, 0.45} drops sensor trust 50% -> ~7.34%."""
    rng = torch.Generator().manual_seed(77)
    m, _, _, _, ce, cn = sample_unknown_noise_boards(8, 6, 6, rng, cost_regime="mixed", k_cal=0)
    n0 = torch.zeros((8, 6), dtype=torch.long)
    n1 = torch.zeros((8, 6), dtype=torch.long)
    _, _, trust_00 = exact_unknown_posterior_batch(m, n0, n1, ce, cn)
    assert torch.allclose(trust_00, torch.full_like(trust_00, 0.5), atol=1e-6)

    # Inject (n0=1, n1=1) self-contradiction on row 0 (under known eps this would cancel completely!)
    n0[:, 0] = 1
    n1[:, 0] = 1
    _, _, trust_11 = exact_unknown_posterior_batch(m, n0, n1, ce, cn)
    # Exact Bayes factor: (0.02*0.98) / (0.02*0.98 + 0.45*0.55) = 0.0196 / 0.2671 = 0.07338
    expected_trust = (EPS_LO * (1.0 - EPS_LO)) / (EPS_LO * (1.0 - EPS_LO) + EPS_HI * (1.0 - EPS_HI))
    assert torch.allclose(trust_11[:, 0], torch.full((8,), expected_trust), atol=1e-5)
    assert float(trust_11[:, 0].max().item()) < 0.10


def test_exact_unknown_step_matches_batch_marginal_posterior():
    """Sequential exact_unknown_step_posterior updates must match batch exact_unknown_posterior_batch."""
    rng = torch.Generator().manual_seed(123)
    m, _, _, _, ce, cn = sample_unknown_noise_boards(1, 6, 6, rng, cost_regime="mixed", k_cal=2)
    m0 = m[0]
    m_rows = m0.tolist()
    ce0, cn0 = ce[0], cn[0]
    from src.unknown_noise import _row_p_clean_scalar
    p_cleans = [_row_p_clean_scalar(int(ce0[r].item()), int(cn0[r].item())) for r in range(6)]

    # Apply sequence of probes including a repeated contradiction (row 0 -> 1, then row 0 -> 0, row 2 -> 1)
    p = [1.0 / 6.0] * 6
    n0 = [0] * 6
    n1 = [0] * 6
    for r, obs in [(0, 1), (0, 0), (2, 1), (2, 1)]:
        _, p1, p0 = exact_unknown_step_posterior(p, m_rows[r], n0[r], n1[r], p_cleans[r])
        p = p1 if obs == 1 else p0
        if obs == 1:
            n1[r] += 1
        else:
            n0[r] += 1

    cp_batch, _, _ = exact_unknown_posterior_batch(
        m, torch.tensor([n0], dtype=torch.long), torch.tensor([n1], dtype=torch.long), ce, cn
    )
    assert torch.allclose(torch.tensor(p, dtype=torch.float32), cp_batch[0], atol=1e-5)


def test_exact_unknown_dp_beats_or_matches_classical_and_search_obeys_node_cap():
    """Exact Unknown-eps DP must upper-bound all classical policies, and search must strictly obey max_nodes."""
    rng = torch.Generator().manual_seed(321)
    ms, cs, _, _, ces, cns = sample_unknown_noise_boards(4, 6, 6, rng, cost_regime="mixed", k_cal=2)
    for i in range(4):
        dp = solve_exact_unknown_dp(ms[i], cs[i], ces[i], cns[i], budget=4)
        n0_ret, _, _ = evaluate_classical_unknown_policy(ms[i], cs[i], ces[i], cns[i], 4, True, 0)
        m0_ret, _, _ = evaluate_classical_unknown_policy(ms[i], cs[i], ces[i], cns[i], 4, False, 0)
        m12_ret, _, _ = evaluate_classical_unknown_policy(ms[i], cs[i], ces[i], cns[i], 4, False, 12)
        assert dp.expected_return + 1e-6 >= n0_ret
        assert dp.expected_return + 1e-6 >= m0_ret
        assert dp.expected_return + 1e-6 >= m12_ret
        for cap in (1, 4, 12):
            _, nd, _ = unknown_prob_search_choose_action(
                ms[i].tolist(), cs[i].tolist(), [0.5] * 6, [1.0 / 6.0] * 6,
                [0] * 6, [0] * 6, 4, max_nodes=cap, max_depth=3, branch_k=3,
            )
            assert nd <= cap


def test_blind_unknown_models_and_voc_head_shapes():
    """Variable-size blind-epsilon belief/planner models and VoC head produce finite outputs on 6x6 and 12x12."""
    bnet = UnknownNoiseBeliefNet(d=32, ff=64, depth=2)
    pln = UnknownNoisePlanner(d_cell=32, d_plan=32, ff=64, n_blocks=1)
    rng = torch.Generator().manual_seed(9)
    for sz in (6, 12):
        m, c, _, _, ce, cn = sample_unknown_noise_boards(2, sz, sz, rng, "mixed", k_cal=2)
        n0 = torch.zeros((2, sz), dtype=torch.long)
        n1 = torch.zeros((2, sz), dtype=torch.long)
        rl, cl, cells, remb = bnet.forward_with_cells(m, n0, n1, ce, cn)
        assert rl.shape == (2, sz) and cl.shape == (2, sz) and remb.shape == (2, sz, 32)
        bud = torch.full((2,), 4, dtype=torch.long)
        leg = c <= bud[:, None]
        logits, vp = pln(m, n0, n1, ce, cn, cells, rl.sigmoid(), cl.softmax(-1), c, bud, leg)
        assert logits.shape == (2, sz) and vp.shape == (2,)
        assert torch.isfinite(logits).all() and torch.isfinite(vp).all()

    f12 = extract_voc_features(
        torch.full((8,), 0.125), torch.randn(9), 0.55,
        torch.ones(8, dtype=torch.long), torch.full((8,), 0.1), 4, list(range(8)),
    )
    f14 = extract_voc_features(
        torch.full((8,), 0.125), torch.randn(9), 0.55,
        torch.ones(8, dtype=torch.long), torch.full((8,), 0.1), 4, list(range(8)),
        d1_val_margin=0.02, d1_agrees_n0=1.0,
    )
    assert len(f12) == 12 and len(f14) == 14
    d12, l12 = VoCHead(12)(torch.tensor([f12]))
    d14, l14 = VoCHead(14)(torch.tensor([f14]))
    assert torch.isfinite(d12).all() and torch.isfinite(l12).all()
    assert torch.isfinite(d14).all() and torch.isfinite(l14).all()
