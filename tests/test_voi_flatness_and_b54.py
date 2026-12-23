"""Unit & mathematical tests for the Cold-Start VOI Flatness Theorem and Phase B5.4 Correlated-Bank Reliability."""

from __future__ import annotations

import itertools
import math

import torch

from src.corr_unknown import (
    EPS_HI,
    EPS_LO,
    CorrBankBeliefNet,
    CorrBankPlanner,
    evaluate_zero_obs_cross_row_intervention,
    exact_corr_posterior_batch,
    exact_corr_step_posterior,
    init_corr_joint_p,
    sample_corr_bank_boards,
    solve_exact_corr_dp,
    train_corr_belief,
    train_dp_free_corr_planner,
)
from src.unknown_noise import (
    EPS_MEAN,
    exact_unknown_step_posterior,
    unknown_prob_search_choose_action,
)


def test_cold_start_voi_flatness_theorem_and_eig_tie_break() -> None:
    """Verify the Cold-Start VOI Flatness Identity: under a uniform prior (p_h=1/C), equal expected flip rate
    eps_bar in [0, 1/2), non-constant binary rows, and 0-1 MAP scoring, 1-step VOI equals (1 - 2*eps_bar)/C
    for every non-constant row, and `rank_mode='voi_eig_tie'` breaks the exact tie in favor of balanced splits."""
    c = 8
    p0 = [1.0 / c] * c
    expected_voi = (1.0 - 2.0 * EPS_MEAN) / c

    # Construct rows with every non-constant split balance m1 in {1..7}
    rows = [[1] * m1 + [0] * (c - m1) for m1 in range(1, c)]
    for m_row in rows:
        q1, p_y1, p_y0 = exact_unknown_step_posterior(p0, m_row, 0, 0, 0.5)
        voi = q1 * max(p_y1) + (1.0 - q1) * max(p_y0) - max(p0)
        assert abs(voi - expected_voi) < 1e-12, f"VOI flatness violated for split {sum(m_row)}: {voi} vs {expected_voi}"

    # Row 0 is maximally unbalanced (1+7); Row 1 is maximally balanced (4+4), identical cost=1
    m_rows = [[1, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 0, 0, 0, 0]]
    act_voi, _, _ = unknown_prob_search_choose_action(
        m_rows, [1, 1], [0.5, 0.5], p0, [0, 0], [0, 0], budget=4, max_nodes=0, rank_mode="voi"
    )
    act_tie, _, _ = unknown_prob_search_choose_action(
        m_rows, [1, 1], [0.5, 0.5], p0, [0, 0], [0, 0], budget=4, max_nodes=0, rank_mode="voi_eig_tie"
    )
    assert act_voi == 0, "Plain VOI broke exact root tie arbitrarily by row index 0"
    assert act_tie == 1, "VOI+EIG_tie must break exact root tie to balanced 4+4 split (row 1)!"


def test_exact_corr_dp_matches_bruteforce_2bank_and_3bank_and_no_cancel() -> None:
    """Verify solve_exact_corr_dp against independent brute-force joint-state enumeration on 2-bank & 3-bank boards,
    including (1,0) self-contradiction non-cancellation across latent clean-bank states z."""
    def bruteforce_corr_dp(m_rows, costs, banks, cal_eq, cal_neq, budget, n_banks):
        nc = len(m_rows[0])
        p_same_lo = (1.0 - EPS_LO) ** 2 + EPS_LO ** 2
        p_same_hi = (1.0 - EPS_HI) ** 2 + EPS_HI ** 2
        worlds = list(itertools.product(range(n_banks), range(nc)))
        w0 = []
        for z, h in worlds:
            p = 1.0 / len(worlds)
            for r, br in enumerate(banks):
                ps = p_same_lo if br == z else p_same_hi
                p *= (ps ** cal_eq[r]) * ((1.0 - ps) ** cal_neq[r])
            w0.append(p)
        s0 = sum(w0)
        w0 = [v / s0 for v in w0]

        def rec(w, b):
            best = max(sum(w[idx] for idx, (_, h) in enumerate(worlds) if h == hh) for hh in range(nc))
            if b <= 0:
                return best
            for r, cr in enumerate(costs):
                if cr > b:
                    continue
                w1, w0_n = [], []
                for (z, h), prob in zip(worlds, w):
                    eps = EPS_LO if banks[r] == z else EPS_HI
                    l1 = (1.0 - eps) if m_rows[r][h] == 1 else eps
                    w1.append(prob * l1)
                    w0_n.append(prob * (1.0 - l1))
                v = rec(w1, b - cr) + rec(w0_n, b - cr)
                if v > best:
                    best = v
            return best

        return rec(w0, budget)

    rng = torch.Generator().manual_seed(4242)
    # 2-bank tiny boards (4 rows, 3 cols, budget 3 -> allows repeats & (1,0) contradictions!)
    for n_banks, nr, nc, bud in [(2, 4, 3, 3), (3, 3, 3, 2)]:
        m, c, bk, _, _, ce, cn = sample_corr_bank_boards(12, nr, nc, rng, "mixed" if n_banks == 2 else "uniform", n_banks, k_cal_single=2)
        for i in range(12):
            v_ref = bruteforce_corr_dp(m[i].tolist(), c[i].tolist(), bk[i].tolist(), ce[i].tolist(), cn[i].tolist(), bud, n_banks)
            v_dp, _, _ = solve_exact_corr_dp(m[i], c[i], bk[i], ce[i], cn[i], bud, n_banks)
            assert abs(v_ref - v_dp) < 1e-10, f"Corr DP mismatch ({n_banks}-bank): {v_ref} vs {v_dp}"

    # Verify batch posterior matches sequential step posterior & (1,0) does NOT cancel!
    m, c, bk, _, _, ce, cn = sample_corr_bank_boards(4, 4, 4, rng, "uniform", 2, k_cal_single=0)
    n0 = torch.zeros((4, 4), dtype=torch.long); n1 = torch.zeros((4, 4), dtype=torch.long)
    n0[:, 0] = 1; n1[:, 0] = 1  # (1,0) contradiction on row 0!
    cp_b, _, tr_b = exact_corr_posterior_batch(m, bk, n0, n1, ce, cn, n_banks=2)
    # Row 0's trust must drop sharply below 0.10 AND every OTHER row in row 0's bank must drop identically!
    for i in range(4):
        b0 = int(bk[i, 0].item())
        for r in range(4):
            if int(bk[i, r].item()) == b0:
                assert float(tr_b[i, r].item()) < 0.10, f"Same-bank row {r} trust did not drop on (1,0): {tr_b[i]}"
            else:
                assert float(tr_b[i, r].item()) > 0.90, f"Opposite-bank row {r} trust did not rise on (1,0): {tr_b[i]}"
        # Compare against step-by-step update
        jp = init_corr_joint_p(4, bk[i].tolist(), ce[i].tolist(), cn[i].tolist(), 2)
        _, jp, _ = exact_corr_step_posterior(jp, m[i, 0].tolist(), b0, 2)
        _, _, jp = exact_corr_step_posterior(jp, m[i, 0].tolist(), b0, 2)
        cp_seq = [jp[h] + jp[4 + h] for h in range(4)]
        assert max(abs(float(cp_b[i, h].item()) - cp_seq[h]) for h in range(4)) < 1e-6


def test_corr_models_exact_row_col_and_bank_swap_symmetry() -> None:
    """CorrBankBeliefNet & CorrBankPlanner must be row-equivariant, col-equivariant, and BIT-EXACT bank-swap invariant."""
    torch.manual_seed(7)
    bnet = CorrBankBeliefNet(d=64, ff=160, depth=3).eval()
    pln = CorrBankPlanner(d_cell=64, d_plan=64, ff=128, n_blocks=2).eval()

    # Test BOTH 2-bank (8x8) AND unseen 3-bank (9x9) cyclic label permutation!
    for nr, nbk in [(8, 2), (9, 3)]:
        rng = torch.Generator().manual_seed(99 + nr)
        m, c, bk, _, _, ce, cn = sample_corr_bank_boards(2, nr, nr, rng, "uniform", nbk, k_cal_single=2)
        n0 = torch.randint(0, 2, (2, nr), generator=rng)
        n1 = torch.randint(0, 2, (2, nr), generator=rng)
        bud = torch.full((2,), 4, dtype=torch.long)
        leg = c <= bud[:, None]

        with torch.no_grad():
            rl, cl, cells, _ = bnet.forward_with_cells(m, bk, n0, n1, ce, cn, c)
            lg, vl = pln(m, bk, n0, n1, ce, cn, cells, rl.sigmoid(), cl.softmax(-1), c, bud, leg)

            # 1. Bank-label permutation (0->1->0 on 2-bank; 0->1->2->0 on 3-bank): MUST be BIT-EXACT (0.0)!
            bk_swap = (bk + 1) % nbk
            rl_s, cl_s, cells_s, _ = bnet.forward_with_cells(m, bk_swap, n0, n1, ce, cn, c)
            lg_s, vl_s = pln(m, bk_swap, n0, n1, ce, cn, cells_s, rl_s.sigmoid(), cl_s.softmax(-1), c, bud, leg)
            assert torch.equal(rl, rl_s) and torch.equal(cl, cl_s), "BeliefNet broke bit-exact bank-swap invariance!"
            assert torch.equal(lg, lg_s) and torch.equal(vl, vl_s), "Planner broke bit-exact bank-swap invariance!"

            # 2. Row & column permutation equivariance
            pr = torch.randperm(nr, generator=rng)
            pc = torch.randperm(nr, generator=rng)
            m_p = m[:, pr][:, :, pc]
            bk_p = bk[:, pr]; n0_p = n0[:, pr]; n1_p = n1[:, pr]
            ce_p = ce[:, pr]; cn_p = cn[:, pr]; c_p = c[:, pr]; leg_p = leg[:, pr]
            rl_p, cl_p, cells_p, _ = bnet.forward_with_cells(m_p, bk_p, n0_p, n1_p, ce_p, cn_p, c_p)
            lg_p, vl_p = pln(m_p, bk_p, n0_p, n1_p, ce_p, cn_p, cells_p, rl_p.sigmoid(), cl_p.softmax(-1), c_p, bud, leg_p)
            assert (rl[:, pr] - rl_p).abs().max().item() < 1e-5
            assert (cl[:, pc] - cl_p).abs().max().item() < 1e-5
            assert (lg[:, pr] - lg_p).abs().max().item() < 1e-5
            assert (vl - vl_p).abs().max().item() < 1e-5


def test_zero_obs_cross_row_intervention_and_runtime_dp_purity() -> None:
    """Verify zero-observation budget-valid cross-row intervention + runtime DP-free purity of Phase B5.4 training."""
    import tempfile
    from pathlib import Path
    import src.corr_unknown as cu

    torch.manual_seed(0)
    bnet = CorrBankBeliefNet(d=64, ff=160, depth=3).eval()
    probe = torch.nn.Linear(64, 1).eval()
    pln = CorrBankPlanner(d_cell=64, d_plan=64, ff=128, n_blocks=2).eval()
    res = evaluate_zero_obs_cross_row_intervention(bnet, probe, pln, n_boards=64, seed=8390001)
    assert res["budget_valid"] is True and res["budget_spent"] == 3 and res["budget_remaining"] == 2
    assert res["delta_one_row_max_abs"] == 0.0
    assert res["delta_exact_mean"] > 0.40

    # Runtime monkeypatch purity trap: exact DP & exact joint posterior MUST raise if called during training!
    def _forbidden(*_a, **_kw):
        raise RuntimeError("DP/Exact-Bayes leakage inside Phase B5.4 training!")

    orig_dp = cu.solve_exact_corr_dp
    orig_post = cu.exact_corr_posterior_batch
    orig_step = cu.exact_corr_step_posterior
    cu.solve_exact_corr_dp = _forbidden  # type: ignore[assignment]
    cu.exact_corr_step_posterior = _forbidden  # type: ignore[assignment]
    try:
        with tempfile.TemporaryDirectory() as tmp:
            # Train 2 steps of planner with exact DP & step posterior poisoned!
            cu.exact_corr_posterior_batch = _forbidden  # type: ignore[assignment]
            train_dp_free_corr_planner(bnet, seed=1, device=torch.device("cpu"), out_dir=Path(tmp), pi_steps=2, rloo_steps=2)
    finally:
        cu.solve_exact_corr_dp = orig_dp
        cu.exact_corr_posterior_batch = orig_post
        cu.exact_corr_step_posterior = orig_step


def test_b54_verifier_rejects_winner_reversal_mutation() -> None:
    """Negative mutation trap: mutating corr_confirm128 Wide baseline + crossed CI MUST fail verify_all and Gate 3."""
    import csv
    import shutil
    import tempfile
    from pathlib import Path
    import src.audit_gate as audit_gate
    from src.verify_paired_results import verify_all

    orig_root = audit_gate.ROOT
    with tempfile.TemporaryDirectory() as tmp:
        dst = Path(tmp)
        for sub in ("src", "results", "docs"):
            shutil.copytree(orig_root / sub, dst / sub, ignore=shutil.ignore_patterns("*.pt", "*.pth", "__pycache__"))
        shutil.copy2(orig_root / "README.md", dst / "README.md")
        csv_p = dst / "results" / "phase_b5_4_correlated" / "corr_confirm128.csv"
        with csv_p.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        row0 = next(r for r in rows if r["suite"] == "8x8_bank2_cold_b5")
        row0["indep_marg_wide_voi_eig_srch12_ret"] = "0.52609"
        row0["ci95_crossed_neural0_vs_wide_pp"] = "[-2.39, -0.16]"
        with csv_p.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        caught_v = False
        try:
            verify_all(dst)
        except ValueError:
            caught_v = True
        assert caught_v, "verify_all failed to catch B5.4 winner-reversal mutation!"
        audit_gate.ROOT = dst
        try:
            caught_g = False
            try:
                audit_gate.gate_3_equal_board_parity()
            except AssertionError:
                caught_g = True
            assert caught_g, "Gate 3 failed to catch B5.4 winner-reversal mutation!"
        finally:
            audit_gate.ROOT = orig_root
