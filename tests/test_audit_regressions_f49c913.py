"""Regression & negative-mutation unit tests for the f49c913 independent audit findings."""

from __future__ import annotations

import csv
import json
import shutil
import tempfile
from pathlib import Path

import torch

import src.audit_gate as audit_gate
from src.unknown_noise import (
    UnknownNoiseBeliefNet,
    UnknownNoisePlanner,
    evaluate_budget_valid_cross_row_intervention,
    evaluate_simple_fixed_4cheap,
    sample_unknown_noise_boards,
    solve_exact_unknown_dp,
)
from src.verify_paired_results import (
    crossed_seed_board_bootstrap_ci,
    verify_all,
    verify_manifest_disjointness,
)


def test_audit_and_verifier_reject_winner_reversal_wide_mutation() -> None:
    """Astra f49c913 red-team attack: mutating Wide 41.638% -> 42.638% AND shifting its CI by -1pp MUST fail!"""
    orig_root = audit_gate.ROOT
    with tempfile.TemporaryDirectory() as tmp:
        dst = Path(tmp)
        for sub in ("src", "results", "docs"):
            shutil.copytree(orig_root / sub, dst / sub, ignore=shutil.ignore_patterns("*.pt", "*.pth", "__pycache__"))
        shutil.copy2(orig_root / "README.md", dst / "README.md")

        def mutate_confirm(updates: dict[str, str]) -> None:
            src_csv = orig_root / "results" / "phase_b5_3_unknown" / "confirm_128.csv"
            dst_csv = dst / "results" / "phase_b5_3_unknown" / "confirm_128.csv"
            with src_csv.open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            row8 = next(r for r in rows if r["suite"] == "8x8_cold_b4")
            row8.update(updates)
            with dst_csv.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

        # Attack 1: flip ONLY Wide mean
        mutate_confirm({"exact_marg_wide_srch12_ret": "0.42638"})
        caught_mean = False
        try:
            verify_all(dst)
        except ValueError:
            caught_mean = True
        assert caught_mean, "verify_all failed to catch mutated exact_marg_wide_srch12_ret!"

        # Attack 2: flip ONLY CI string
        mutate_confirm({"ci95_hyb_marg_vs_wide12_pp": "[-0.55, +0.15]"})
        caught_ci = False
        try:
            verify_all(dst)
        except ValueError:
            caught_ci = True
        assert caught_ci, "verify_all failed to catch shifted CI string!"

        # Attack 3: Astra's joint winner-reversal attack (BOTH mean AND CI shifted consistently!)
        mutate_confirm({"exact_marg_wide_srch12_ret": "0.42638", "ci95_hyb_marg_vs_wide12_pp": "[-0.55, +0.15]"})
        audit_gate.ROOT = dst
        try:
            caught_g3 = False
            try:
                audit_gate.gate_3_equal_board_parity()
            except AssertionError:
                caught_g3 = True
            assert caught_g3, "Gate 3 failed to catch Astra's joint Wide winner-reversal mutation!"
        finally:
            audit_gate.ROOT = orig_root


def test_budget_valid_cross_row_intervention_invariants() -> None:
    """Budget-valid cross-row intervention must spend strictly 3 <= 4 units, leave 1, and report action changes."""
    torch.manual_seed(0)
    bnet = UnknownNoiseBeliefNet(d=64, ff=160, depth=3).eval()
    probe = torch.nn.Linear(64, 1).eval()
    pln = UnknownNoisePlanner(d_cell=64, d_plan=64, ff=128, n_blocks=2).eval()
    res = evaluate_budget_valid_cross_row_intervention(bnet, probe, pln, n_boards=128, seed=6390003)
    assert res["regime"] == "budget_valid_3of4"
    assert res["budget_valid"] is True
    assert res["budget_spent"] == 3 and res["budget_remaining"] == 1
    assert res["delta_one_row_max_abs"] == 0.0
    assert res["n_informative_shift"] > 20
    assert res["delta_exact_cond"] > 0.10
    assert 0.0 <= res["any_action_change_rate_cond"] <= 1.0
    assert -1.0 <= res["delta_row0_reprobe_rate_cond"] <= 1.0


def test_manifest_disjointness_and_crossed_bootstrap_ci() -> None:
    """Versioned split manifest must stay disjoint from reviewed Astra seeds; crossed CI must widen under seed variance."""
    manifest = json.loads((audit_gate.ROOT / "results" / "split_manifest.json").read_text(encoding="utf-8"))
    stats = {"manifest_checks": 0}
    verify_manifest_disjointness(manifest, stats)
    assert stats["manifest_checks"] == 1

    # Inject a forbidden overlap with Astra's reviewed seed 5309023 and verify rejection
    bad = json.loads(json.dumps(manifest))
    bad["splits"]["phase_b5_3_prereg_8x8_cold_rep256"]["suites"]["8x8_cold_b4_rep256"]["seed"] = 5309023
    caught = False
    try:
        verify_manifest_disjointness(bad, {"manifest_checks": 0})
    except ValueError:
        caught = True
    assert caught, "Manifest checker failed to block reuse of Astra's reviewed seed 5309023!"

    # Crossed seed x board bootstrap widens when seeds have opposite offsets vs zero seed variance
    base = [0.40] * 32
    hom = [[0.42] * 32 for _ in range(4)]
    het = [[0.45] * 32, [0.45] * 32, [0.39] * 32, [0.39] * 32]
    p_hom, lo_hom, hi_hom = crossed_seed_board_bootstrap_ci(hom, base, n_boot=500, seed=777)
    p_het, lo_het, hi_het = crossed_seed_board_bootstrap_ci(het, base, n_boot=500, seed=777)
    assert abs(p_hom - 0.02) < 1e-9 and abs(p_het - 0.02) < 1e-9
    assert (hi_het - lo_het) > (hi_hom - lo_hom) + 0.01


def test_simple_fixed_4cheap_baseline_exact() -> None:
    """Astra's simple fixed 4-cheap-row baseline must stay valid and <= Exact Unknown-epsilon DP on every board."""
    ms, cs, _, _, ces, cns = sample_unknown_noise_boards(8, 8, 8, torch.Generator().manual_seed(7100001), "mixed", 0)
    for i in range(8):
        ret, ms_t = evaluate_simple_fixed_4cheap(ms[i], cs[i], ces[i], cns[i], budget=4)
        dp = solve_exact_unknown_dp(ms[i], cs[i], ces[i], cns[i], budget=4)
        assert 0.0 <= ret <= dp.expected_return + 1e-6
        assert ms_t >= 0.0
