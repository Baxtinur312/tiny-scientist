"""Stage 0 & Stage 1 (`ExIt`) Oracle-Purity, Search-Parity, Masking, and Lock-Seal Regression Tests."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import torch

import src.corr_exit as ce_mod
import src.corr_exit_search as ces_mod
import src.corr_unknown as cu_mod
from src.corr_diagnostics import evaluate_corr_learned_belief_lookahead
from src.corr_exit import distill_planner_from_search_buffer, run_confirm_v3
from src.corr_exit_search import search_corr_learned_belief_targets

ROOT = Path(__file__).resolve().parent.parent


def test_corr_exit_search_static_ast_zero_oracle_imports() -> None:
    """`src/corr_exit_search.py` must NEVER import or call any exact-Bayes or exact-DP oracle symbol."""
    src_text = (ROOT / "src" / "corr_exit_search.py").read_text(encoding="utf-8")
    tree = ast.parse(src_text)
    forbidden = {
        "exact_corr_step_posterior",
        "exact_corr_posterior_batch",
        "solve_exact_corr_dp",
        "init_corr_joint_p",
        "evaluate_corr_neural_exact_tree",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                assert alias.name not in forbidden, f"Forbidden import {alias.name} in corr_exit_search.py"
        elif isinstance(node, ast.Call):
            name = node.func.id if isinstance(node.func, ast.Name) else (node.func.attr if isinstance(node.func, ast.Attribute) else "")
            assert name not in forbidden, f"Forbidden call {name} in corr_exit_search.py"


def test_corr_exit_search_runtime_oracle_trap_and_parity() -> None:
    """Training-only search must never hit exact Bayes/DP at runtime and must match LB lookahead exactly."""
    torch.set_num_threads(1)
    bnet = cu_mod.CorrBankBeliefNet(d=64, ff=160, depth=1).eval().requires_grad_(False)
    m, c, bk, _, _, ce, cn = cu_mod.sample_corr_bank_boards(1, 6, 6, torch.Generator().manual_seed(123), "uniform", 2, 0, False)

    # 1. Runtime oracle trap
    orig_step = cu_mod.exact_corr_step_posterior
    orig_dp = cu_mod.solve_exact_corr_dp
    def _boom(*_a, **_k):
        raise RuntimeError("ORACLE LEAK IN SEARCH")
    cu_mod.exact_corr_step_posterior = _boom
    cu_mod.solve_exact_corr_dp = _boom
    try:
        res = search_corr_learned_belief_targets(
            bnet, m[0], c[0], bk[0], ce[0], cn[0], (0,) * 6, (0,) * 6, 2,
            lookahead_depth=2, branch_k=None, allow_stop=True,
        )
        assert sum(res["evaluated_mask"]) == 6
        assert 0.0 <= res["q_stop"] <= 1.0
    finally:
        cu_mod.exact_corr_step_posterior = orig_step
        cu_mod.solve_exact_corr_dp = orig_dp

    # 2. Exact parity with evaluate_corr_learned_belief_lookahead on budget=2
    ref = evaluate_corr_learned_belief_lookahead(bnet, m[0], c[0], bk[0], ce[0], cn[0], 2, 2, 2, branch_k=None)["expected_return"]
    m_rows = m[0].tolist(); costs = c[0].tolist(); banks = bk[0].tolist()
    jp0 = cu_mod.init_corr_joint_p(6, banks, ce[0].tolist(), cn[0].tolist(), 2)
    pc = {}
    def walk(n0, n1, rem, jp):
        leg = [r for r in range(6) if costs[r] <= rem]
        if not leg:
            _, cl = bnet(m[0:1], bk[0:1], torch.tensor([n0]), torch.tensor([n1]), ce[0:1], cn[0:1], c[0:1])
            return cu_mod._col_marg_from_joint(jp, 6, 2)[int(cl.argmax(-1).item())]
        r_out = search_corr_learned_belief_targets(bnet, m[0], c[0], bk[0], ce[0], cn[0], n0, n1, rem, lookahead_depth=2, branch_k=None, allow_stop=True, pred_cache=pc)
        a = r_out["best_action"]
        if a < 0:
            cp = pc[(n0, n1)][1]
            return cu_mod._col_marg_from_joint(jp, 6, 2)[max(range(6), key=lambda h: cp[h])]
        q1, jp1, jp0_o = cu_mod.exact_corr_step_posterior(jp, m_rows[a], banks[a], 2)
        return q1 * walk(n0, n1[:a] + (n1[a] + 1,) + n1[a + 1:], rem - costs[a], jp1) + (1.0 - q1) * walk(n0[:a] + (n0[a] + 1,) + n0[a + 1:], n1, rem - costs[a], jp0_o)
    got = walk((0,) * 6, (0,) * 6, 2, jp0)
    assert abs(ref - got) < 1e-8


def test_omitted_actions_masked_in_distillation() -> None:
    """Omitted actions (`evaluated_mask=False`) must never contribute zero targets or ranking losses."""
    torch.set_num_threads(1)
    bnet = cu_mod.CorrBankBeliefNet(d=64, ff=160, depth=1).eval().requires_grad_(False)
    pl = cu_mod.CorrBankPlanner(d_cell=64, d_plan=64, ff=128, n_blocks=1).eval()
    m, c, bk, _, _, ce, cn = cu_mod.sample_corr_bank_boards(8, 8, 8, torch.Generator().manual_seed(55), "uniform", 2, 0, False)

    # Construct two datasets identical on evaluated_mask=[T,T,T,T,F,F,F,F], differing wildly on masked-out slots 4..7!
    def _make_buf(un_eval_val: float):
        buf = []
        for i in range(8):
            q = [0.60, 0.55, 0.50, 0.45, un_eval_val, un_eval_val, un_eval_val, un_eval_val]
            em = [True, True, True, True, False, False, False, False]
            buf.append({
                "nr": 8, "m": m[i], "cost": c[i], "bank": bk[i], "ce": ce[i], "cn": cn[i],
                "n0": torch.zeros(8, dtype=torch.long), "n1": torch.zeros(8, dtype=torch.long),
                "bud": 5, "q_targ": torch.tensor(q, dtype=torch.float32),
                "eval_mask": torch.tensor(em, dtype=torch.bool), "v_targ": 0.60, "q_stop": 0.125,
            })
        return buf

    p1, _, _ = distill_planner_from_search_buffer(bnet, pl, _make_buf(-1.0), seed=11, gen_idx=1, epochs=2, aux_rank_weight=0.35)
    p2, _, _ = distill_planner_from_search_buffer(bnet, pl, _make_buf(+999.0), seed=11, gen_idx=1, epochs=2, aux_rank_weight=0.35)
    for k in p1.state_dict():
        assert torch.allclose(p1.state_dict()[k], p2.state_dict()[k], atol=1e-7), f"Omitted action leaked into weight {k}!"


def test_confirm128_v3_one_shot_seal_and_seed11_determinism_audit() -> None:
    """Sealed confirm128_v3 must refuse re-execution, and Stage 0 Seed-11 determinism audit must record bit-identity."""
    raised = False
    try:
        run_confirm_v3()
    except RuntimeError as exc:
        raised = "REFUSING TO RE-OPEN confirm128_v3" in str(exc)
    assert raised, "confirm128_v3 failed to enforce one-shot seal!"

    det = json.loads((ROOT / "results" / "phase_b5_4_belief4x" / "seed11_determinism_audit.json").read_text(encoding="utf-8"))
    assert det["run_a_vs_run_b_same_backend_t1"]["bit_identical"] is True
    assert det["run_t4_vs_shipped_1x"]["bit_identical"] is True
    assert det["dev64_cal1_lb1step"]["max_score_diff"] == 0.0
