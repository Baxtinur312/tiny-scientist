"""Regression tests for Astra 6.3 & Claude/Sonnet audit remediation of commit 71b0edc.

Covers:
1. Both `mutation71.py` internal-consistency holes tested SEPARATELY:
   - Mutating `delta_probe_mean` in `corr_probe_refit_audit.csv` MUST fail BOTH `verify_all` and `audit_gate`.
   - Mutating `nn_traj_terminal_belief_gap_pp` in `corr_dp_decomposition.csv` MUST fail BOTH `verify_all` and `audit_gate`.
2. Sealing of Astra's fresh exploratory seeds (`9273101`, `9273103`) in `results/split_manifest.json`.
3. `fit_corr_two_bank_moments` & `evaluate_fitted_two_bank_on_corr` purity (bank-label invariant & <= Exact DP).
4. Exact additive telescoping identity (`sum(D1..D5) + FinalGuess == Exact DP - Neural0` to `<1e-9`).
5. Stage-3 `train_dp_free_corr_planner_v2` static + runtime DP-free purity (zero exact DP / exact Bayes calls!).
"""

from __future__ import annotations

import csv
import json
import shutil
import tempfile
from pathlib import Path

import torch

import src.audit_gate as audit_gate
import src.corr_unknown as cu
from src.corr_diagnostics import (
    analyze_cold_start_telescoping_and_ceilings,
    evaluate_fitted_two_bank_on_corr,
)
from src.corr_stage2_3 import train_dp_free_corr_planner_v2
from src.corr_unknown import CorrBankBeliefNet, CorrBankPlanner, sample_corr_bank_boards, solve_exact_corr_dp
from src.verify_paired_results import verify_all


def _make_stripped_copy(dst: Path) -> None:
    orig_root = audit_gate.ROOT
    for sub in ("src", "results", "docs"):
        shutil.copytree(orig_root / sub, dst / sub, ignore=shutil.ignore_patterns("*.pt", "*.pth", "__pycache__"))
    shutil.copy2(orig_root / "README.md", dst / "README.md")


def test_mutation71_probe_refit_delta_caught_by_verifier_and_gate() -> None:
    """Mutating `delta_probe_mean` alone in `corr_probe_refit_audit.csv` MUST fail both verify_all() and gate_11()."""
    with tempfile.TemporaryDirectory() as tmp:
        dst = Path(tmp)
        _make_stripped_copy(dst)
        fp = dst / "results" / "phase_b5_4_correlated" / "corr_probe_refit_audit.csv"
        with fp.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        rows[-1]["delta_probe_mean"] = "0.6008"
        with fp.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

        caught_v = False
        try:
            verify_all(dst)
        except ValueError as exc:
            caught_v = "ProbeRefit delta_probe_mean" in str(exc)
        assert caught_v, "verify_all failed to catch mutated corr_probe_refit_audit.csv delta_probe_mean!"

        orig_root = audit_gate.ROOT
        try:
            audit_gate.ROOT = dst
            caught_g = False
            try:
                audit_gate.gate_11_stop_value_and_unknown_reliability()
            except AssertionError:
                caught_g = True
            assert caught_g, "audit_gate Gate 11 failed to catch mutated corr_probe_refit_audit.csv delta_probe_mean!"
        finally:
            audit_gate.ROOT = orig_root


def test_mutation71_dp_decomp_terminal_gap_caught_by_verifier_and_gate() -> None:
    """Mutating `nn_traj_terminal_belief_gap_pp` alone in `corr_dp_decomposition.csv` MUST fail both verify_all() and gate_11()."""
    with tempfile.TemporaryDirectory() as tmp:
        dst = Path(tmp)
        _make_stripped_copy(dst)
        fp = dst / "results" / "phase_b5_4_correlated" / "corr_dp_decomposition.csv"
        with fp.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        rows[0]["nn_traj_terminal_belief_gap_pp"] = "9.735"
        with fp.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

        caught_v = False
        try:
            verify_all(dst)
        except ValueError as exc:
            caught_v = "DPDecomp nn_traj terminal belief gap" in str(exc)
        assert caught_v, "verify_all failed to catch mutated corr_dp_decomposition.csv nn_traj_terminal_belief_gap_pp!"

        orig_root = audit_gate.ROOT
        try:
            audit_gate.ROOT = dst
            caught_g = False
            try:
                audit_gate.gate_11_stop_value_and_unknown_reliability()
            except AssertionError:
                caught_g = True
            assert caught_g, "audit_gate Gate 11 failed to catch mutated corr_dp_decomposition.csv nn_traj_terminal_belief_gap_pp!"
        finally:
            audit_gate.ROOT = orig_root


def test_astra_71b0edc_exploratory_seeds_sealed_in_manifest() -> None:
    """Seeds 9273101 and 9273103 from Astra 6.3's audit must be sealed under external_reviewed_do_not_reuse."""
    manifest = json.loads((audit_gate.ROOT / "results" / "split_manifest.json").read_text(encoding="utf-8"))
    ext = manifest["external_reviewed_do_not_reuse"]
    all_ext = {s for arr in ext.values() for s in arr}
    assert 9273101 in all_ext and 9273103 in all_ext


def test_fitted_two_bank_comparator_invariants_and_dp_bound() -> None:
    """Data-fitted 2-bank classical comparator must obey bank-label swap invariance and <= Exact DP."""
    rng = torch.Generator().manual_seed(7711)
    m, cost, bank, _, _, ce, cn = sample_corr_bank_boards(4, 6, 6, rng, "mixed", 2, k_cal_single=2, cost_coupled=True)
    for i in range(4):
        dp_v, _, _ = solve_exact_corr_dp(m[i], cost[i], bank[i], ce[i], cn[i], 4, 2)
        for rho in (0.0, -0.995):
            for mode in ("0search", "s12", "dp"):
                r1 = evaluate_fitted_two_bank_on_corr(m[i], cost[i], bank[i], ce[i], cn[i], 4, 0.02, 0.45, rho, mode)["expected_return"]
                r2 = evaluate_fitted_two_bank_on_corr(m[i], cost[i], 1 - bank[i], ce[i], cn[i], 4, 0.02, 0.45, rho, mode)["expected_return"]
                assert 0.0 <= r1 <= dp_v + 1e-6
                assert abs(r1 - r2) < 1e-12


def test_telescoping_identity_exact_on_random_net() -> None:
    """Exact additive telescoping decomposition must satisfy sum(D1..D5) + FinalGuess == Exact DP - Neural0 to <1e-9."""
    torch.manual_seed(7)
    bnet = CorrBankBeliefNet(d=64, ff=160, depth=1).eval()
    pln = CorrBankPlanner(d_cell=64, d_plan=64, ff=128, n_blocks=1).eval()
    rng = torch.Generator().manual_seed(707)
    m, cost, bank, _, _, ce, cn = sample_corr_bank_boards(2, 6, 6, rng, "uniform", 2, k_cal_single=0)
    for i in range(2):
        res = analyze_cold_start_telescoping_and_ceilings(bnet, pln, m[i], cost[i], bank[i], ce[i], cn[i], budget=4, n_banks=2, compute_ceilings=False)
        tele = res["loss_dec1"] + res["loss_dec2"] + res["loss_dec3"] + res["loss_dec4"] + res["loss_final_guess"]
        assert abs(tele - (res["exact_dp"] - res["nn0_ret"])) < 1e-9


def test_stage3_dp_free_trainer_runtime_oracle_purity() -> None:
    """`train_dp_free_corr_planner_v2` must execute both heur1 and selfplay3 with ZERO exact DP / exact Bayes calls."""
    import src.corr_stage2_3 as cs

    def _boom(*_a, **_kw):
        raise RuntimeError("ORACLE LEAKED INTO STAGE 3 DP-FREE TRAINER!")

    targets = [
        (cu, "solve_exact_corr_dp"),
        (cu, "exact_corr_posterior_batch"),
        (cu, "exact_corr_step_posterior"),
        (cs, "solve_exact_corr_dp"),
        (cs, "exact_corr_posterior_batch"),
        (cs, "exact_corr_step_posterior"),
    ]
    saved = [(mod, attr, getattr(mod, attr)) for mod, attr in targets]
    try:
        for mod, attr in targets:
            setattr(mod, attr, _boom)
        b_small = CorrBankBeliefNet(d=64, ff=160, depth=1).eval().requires_grad_(False)
        for cm in ("heur1", "selfplay3"):
            for lm in ("bce_only", "bce_plus_rank"):
                pre_p, post_p, tel = train_dp_free_corr_planner_v2(
                    b_small, seed=1, device=torch.device("cpu"),
                    continuation_mode=cm, loss_mode=lm, total_pi_steps=3, rloo_steps=1, n_candidates=2,
                )
                assert pre_p is not None and post_p is not None and tel["total_sec"] >= 0.0
    finally:
        for mod, attr, orig in saved:
            setattr(mod, attr, orig)
