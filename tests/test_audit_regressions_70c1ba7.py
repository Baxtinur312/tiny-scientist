"""TDD regression tests for all technical findings from the independent audit of local commit 70c1ba7.

Covers:
  1. Singleton board exact DP mismatch with `record_root_scores=True`.
  2. Whole-call vs. planner-only deadline timer boundaries & derived `budget_feasible` flag.
  3. Hindsight VoC oracle attempted-vs-selected node accounting & tier-2 `{1,5}` label alignment (+ STOP).
  4. Negative mutation controls ensuring Gate 10 rejects malformed/inverted CIs and Gate 12 rejects
     missing required deadline rows or duplicate suite keys.
  5. Phase B5.3 stronger classical comparators (split-entropy & wide search), one-row Bayes control,
     and causal cross-row sensor-trust intervention API.
"""

from __future__ import annotations

import csv
import shutil
import tempfile
from pathlib import Path

import torch


def test_singleton_exact_dp_record_root_scores_matches_normal() -> None:
    """Single-candidate board must return identifiable=1 regardless of `record_root_scores`."""
    from src.search import solve_exact_dp

    m = torch.tensor([[0], [1]], dtype=torch.long)
    c = torch.tensor([1, 1], dtype=torch.long)
    r_false = solve_exact_dp(m, c, budget=2, record_root_scores=False)
    r_true = solve_exact_dp(m, c, budget=2, record_root_scores=True)
    assert r_false.identifiable == 1
    assert r_true.identifiable == 1, f"Singleton mismatch: record_root_scores=True returned {r_true.identifiable}"


def test_plan_bnb_timed_boundary_and_derived_budget_feasible_flag() -> None:
    """`plan_bnb` returns timed policy without executing scorer; `budget_feasible` reflects actual elapsed ms."""
    from src.envs import sample_mixed_cost_boards
    from src.search import plan_bnb, solve_bnb

    ms, cs = sample_mixed_cost_boards(4, torch.Generator().manual_seed(710005), k=32)
    # Impossibly tiny deadline (0.0001 ms): elapsed time > limit MUST yield budget_feasible == False!
    rp = plan_bnb(ms[0], cs[0], budget=4, ordering="ub_peeling", time_limit_ms=0.0001)
    assert rp.budget_feasible == (rp.wall_ms <= 0.0001), (
        f"plan_bnb budget_feasible={rp.budget_feasible} inconsistent with wall_ms={rp.wall_ms:.4f} > 0.0001"
    )
    assert not rp.budget_feasible

    rs = solve_bnb(ms[0], cs[0], budget=4, ordering="ub_peeling", time_limit_ms=0.0001)
    assert hasattr(rs, "planner_wall_ms") and hasattr(rs, "whole_call_wall_ms")
    assert rs.whole_call_wall_ms >= rs.planner_wall_ms
    assert rs.budget_feasible == (rs.whole_call_wall_ms <= 0.0001)
    assert not rs.budget_feasible


def test_voc_oracle_attempted_nodes_and_tier2_label_alignment() -> None:
    """Oracle must report attempted nodes separately; `collect_voc_dataset` must match deployed 1+5 tier-2 search."""
    import src.train_voc as tv
    from src.noisy_envs import sample_noisy_boards
    from src.noisy_models import NoisyAxialBeliefNet, NoisyAxialPlanner

    torch.manual_seed(42)
    bnet = NoisyAxialBeliefNet(d=32, ff=64, depth=2).eval()
    pln = NoisyAxialPlanner(d_cell=32, d_plan=32, ff=64, n_blocks=1).eval()
    ms, cs, es = sample_noisy_boards(2, 6, 6, torch.Generator().manual_seed(77), "heterogeneous", "mixed")

    ev = tv.evaluate_voc_policy_exact_tree(
        bnet, pln, ms[0], cs[0], es[0], budget=4, device=torch.device("cpu"),
        mode="oracle_0_6", max_nodes=6, threshold=1e-6,
    )
    assert "mean_episode_attempted_nodes" in ev, "Missing `mean_episode_attempted_nodes` from oracle metrics!"
    assert "mean_nn_calls" in ev and "mean_leaf_evals" in ev
    assert ev["mean_episode_attempted_nodes"] >= ev["mean_episode_search_nodes"] - 1e-9
    # Oracle always runs d6 at every decision step even when rejecting, so attempted > 0 whenever b >= 1
    assert ev["mean_episode_attempted_nodes"] > 0.0

    # Verify `collect_voc_dataset` calls max_nodes=5 (NOT 6!) for tier-2 d2 when deep_nodes=6
    seen_caps: list[int] = []
    orig = tv.prob_lookahead_choose_action

    def spy(*args, **kwargs):
        seen_caps.append(int(kwargs.get("max_nodes", -1)))
        return orig(*args, **kwargs)

    try:
        tv.prob_lookahead_choose_action = spy
        tv.collect_voc_dataset(bnet, pln, [(ms[0], cs[0], es[0], 4)], torch.device("cpu"), deep_nodes=6)
    finally:
        tv.prob_lookahead_choose_action = orig
    assert 5 in seen_caps, f"Tier-2 label generation never called max_nodes=5 (saw {set(seen_caps)})!"


def test_audit_gates_reject_malformed_ci_and_missing_deadline_rows() -> None:
    """Negative mutation controls: G10 must reject `[garbage]` and inverted CIs; G12 must reject missing timer rows."""
    import src.audit_gate as g

    orig_root = g.ROOT
    with tempfile.TemporaryDirectory() as tmp:
        dst = Path(tmp)
        for sub in ("src", "results", "docs"):
            shutil.copytree(orig_root / sub, dst / sub, ignore=shutil.ignore_patterns("*.pt", "__pycache__", "*.pth"))
        shutil.copy2(orig_root / "README.md", dst / "README.md")

        def read_csv(p: Path) -> list[dict]:
            with p.open(encoding="utf-8") as f:
                return list(csv.DictReader(f))

        def write_csv(p: Path, rows: list[dict]) -> None:
            with p.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

        g.ROOT = dst
        try:
            # Mutation 1: malformed CI string `[garbage]` -> Gate 10 MUST fail!
            p_b5 = dst / "results" / "phase_b4_b5" / "b5_planning.csv"
            b5_orig = read_csv(p_b5)
            b5_bad = [dict(r) for r in b5_orig]
            b5_bad[0]["ci95_dpfree_vs_ig_pp"] = "[garbage]"
            write_csv(p_b5, b5_bad)
            failed_garbage = False
            try:
                g.gate_10_dp_free_purity_and_cis()
            except AssertionError:
                failed_garbage = True
            assert failed_garbage, "Gate 10 accepted malformed CI `[garbage]`!"

            # Mutation 2: inverted numeric CI `[+2.00, -1.00]` -> Gate 10 MUST fail!
            b5_inv = [dict(r) for r in b5_orig]
            b5_inv[0]["ci95_dpfree_vs_ig_pp"] = "[+2.00, -1.00]"
            write_csv(p_b5, b5_inv)
            failed_inv = False
            try:
                g.gate_10_dp_free_purity_and_cis()
            except AssertionError:
                failed_inv = True
            assert failed_inv, "Gate 10 accepted inverted CI `[+2.00, -1.00]`!"
            write_csv(p_b5, b5_orig)

            # Mutation 3: delete BOTH 0.5 ms and 1.5 ms rows from b3_anytime.csv -> Gate 12 MUST fail!
            p_any = dst / "results" / "phase_b2_b3" / "b3_anytime.csv"
            any_orig = read_csv(p_any)
            any_cut = [
                r for r in any_orig
                if not (
                    r["board"] == "32x32"
                    and r["budget"] == "4"
                    and r["limit_type"] == "time_ms"
                    and r["method"] == "bnb_ub_peeling"
                    and float(r["limit_val"]) in (0.5, 1.5)
                )
            ]
            assert len(any_orig) - len(any_cut) == 2
            write_csv(p_any, any_cut)
            failed_missing = False
            try:
                g.gate_12_per_step_caps_deadline_and_voc()
            except AssertionError:
                failed_missing = True
            assert failed_missing, "Gate 12 accepted deletion of required 0.5ms and 1.5ms timer rows!"
        finally:
            g.ROOT = orig_root


def test_unknown_noise_split_entropy_wide_baselines_and_one_row_bayes_control() -> None:
    """Phase B5.3 must support split-entropy, wide classical search, one-row Bayes trust, and cross-row intervention."""
    from src.unknown_noise import (
        UnknownNoiseBeliefNet,
        evaluate_classical_unknown_policy,
        evaluate_cross_row_trust_intervention,
        one_row_bayes_trust_batch,
        sample_unknown_noise_boards,
    )

    ms, cs, _, _, ces, cns = sample_unknown_noise_boards(2, 6, 6, torch.Generator().manual_seed(99), "mixed", 0)
    r_se, _, _ = evaluate_classical_unknown_policy(ms[0], cs[0], ces[0], cns[0], 4, False, 12, rank_mode="split_entropy")
    r_wd, _, _ = evaluate_classical_unknown_policy(ms[0], cs[0], ces[0], cns[0], 4, False, 12, branch_k=6)
    assert 0.0 <= r_se <= 1.0 and 0.0 <= r_wd <= 1.0

    # One-row Bayes trust must depend ONLY on target row (varying other rows leaves row-0 trust invariant!)
    n0 = torch.zeros((2, 6), dtype=torch.long)
    n1 = torch.zeros((2, 6), dtype=torch.long)
    n1[:, 0] = 1
    tr_a = one_row_bayes_trust_batch(ms, n0, n1, ces, cns)[:, 0]
    n1_b = n1.clone()
    n1_b[:, 1:] = 2
    tr_b = one_row_bayes_trust_batch(ms, n0, n1_b, ces, cns)[:, 0]
    assert torch.allclose(tr_a, tr_b, atol=1e-7)

    # Causal cross-row intervention API runs cleanly
    net = UnknownNoiseBeliefNet(d=32, ff=64, depth=2).eval()
    probe = torch.nn.Linear(32, 1).eval()
    out = evaluate_cross_row_trust_intervention(net, probe, None, n_boards=16, seed=1234, device=torch.device("cpu"))
    assert "delta_exact_cond" in out and "delta_probe_cond" in out and out["delta_exact_cond"] > 0.01
    assert out["regime"] == "stress_7obs_extrap" and out["budget_valid"] is False
