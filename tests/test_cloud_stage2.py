"""Fast local unit & smoke tests for `src/cloud_stage2_belief_and_selfplay.py` (~3-6s total)."""

from __future__ import annotations

import argparse
import ast
import json
import tempfile
import zipfile
from pathlib import Path

import torch

import src.cloud_stage2_belief_and_selfplay as s2
import src.corr_unknown as cu
from src.corr_unknown import (
    CorrBankBeliefNet,
    _build_bankgrid_table,
    evaluate_bankgrid_on_corr,
    sample_corr_bank_boards,
)

ROOT = Path(__file__).resolve().parents[1]


def test_bank_latent_net_equivariance_and_bit_exact_k4_swap() -> None:
    torch.manual_seed(1234)
    bnet = CorrBankBeliefNet(d=64, ff=160, depth=2).eval()
    pnet = s2.BankLatentValuePolicyNet(d_cell=64, d_plan=64, ff=128, n_blocks=2).eval()

    rng = torch.Generator().manual_seed(99)
    m, cost, bank, _, _, ce, cn = sample_corr_bank_boards(2, 16, 16, rng, "mixed", n_banks=4, k_cal_single=2)
    n0 = torch.randint(0, 3, (2, 16), generator=rng)
    n1 = torch.randint(0, 3, (2, 16), generator=rng)
    bud = torch.tensor([8, 6], dtype=torch.long)
    leg = cost <= bud.unsqueeze(1)

    with torch.no_grad():
        rl1, cl1, c1, _ = bnet.forward_with_cells(m, bank, n0, n1, ce, cn, cost)
        lg1, v1 = pnet(m, bank, n0, n1, ce, cn, c1, rl1.sigmoid(), cl1.softmax(-1), cost, bud, leg)

        # 1. BIT-EXACT invariance under arbitrary K=4 bank-label permutation: [0,1,2,3] -> [2,0,3,1]
        bperm = torch.tensor([2, 0, 3, 1], dtype=torch.long)
        bank_swapped = bperm[bank]
        rl_b, cl_b, c_b, _ = bnet.forward_with_cells(m, bank_swapped, n0, n1, ce, cn, cost)
        lg_b, v_b = pnet(m, bank_swapped, n0, n1, ce, cn, c_b, rl_b.sigmoid(), cl_b.softmax(-1), cost, bud, leg)
        assert torch.equal(lg1, lg_b), f"Bank-label swap not bit-exact on logits: max diff={(lg1-lg_b).abs().max().item()}"
        assert torch.equal(v1, v_b), f"Bank-label swap not bit-exact on value: max diff={(v1-v_b).abs().max().item()}"

        # 2. Row & column permutation equivariance (< 1e-5)
        rp = torch.randperm(16, generator=rng)
        cp = torch.randperm(16, generator=rng)
        m_p = m[:, rp][:, :, cp]
        bk_p = bank[:, rp]
        n0_p, n1_p = n0[:, rp], n1[:, rp]
        ce_p, cn_p, co_p, leg_p = ce[:, rp], cn[:, rp], cost[:, rp], leg[:, rp]
        rl_p, cl_p, c_p, _ = bnet.forward_with_cells(m_p, bk_p, n0_p, n1_p, ce_p, cn_p, co_p)
        lg_p, v_p = pnet(m_p, bk_p, n0_p, n1_p, ce_p, cn_p, c_p, rl_p.sigmoid(), cl_p.softmax(-1), co_p, bud, leg_p)
        assert float((lg1[:, rp] - lg_p).abs().max().item()) < 1e-5
        assert float((v1 - v_p).abs().max().item()) < 1e-5

        # 3. Variable-size execution with identical weights (8x8 K=2, 12x12 K=3, 32x32 K=4)
        for sz, nbk in ((8, 2), (12, 3), (32, 4)):
            ms, cos, bks, _, _, ces, cns = sample_corr_bank_boards(1, sz, sz, rng, "uniform", n_banks=nbk)
            z0 = torch.zeros((1, sz), dtype=torch.long)
            bd = torch.tensor([6], dtype=torch.long)
            rl_s, cl_s, c_s, _ = bnet.forward_with_cells(ms, bks, z0, z0, ces, cns, cos)
            lg_s, v_s = pnet(ms, bks, z0, z0, ces, cns, c_s, rl_s.sigmoid(), cl_s.softmax(-1), cos, bd, cos <= bd[:, None])
            assert lg_s.shape == (1, sz) and v_s.shape == (1,)
            assert bool(torch.isfinite(lg_s).all()) and 0.0 <= float(v_s.item()) <= 1.0


def test_vectorized_bankgrid_matches_scalar_reference() -> None:
    rng = torch.Generator().manual_seed(777)
    for sz, nbk, kc in ((8, 2, 2), (12, 3, 0), (16, 4, 2)):
        m, _, bank, _, _, ce, cn = sample_corr_bank_boards(3, sz, sz, rng, "uniform", n_banks=nbk, k_cal_single=kc)
        n0 = torch.randint(0, 3, (3, sz), generator=rng)
        n1 = torch.randint(0, 3, (3, sz), generator=rng)
        vec_p, _ = s2.vectorized_bankgrid_posterior_batch(m, bank, n0, n1, ce, cn, nbk)
        for i in range(3):
            b_list = bank[i].tolist()
            max_b = int((n0[i] + n1[i]).sum().item())
            tbl = _build_bankgrid_table(b_list, ce[i].tolist(), cn[i].tolist(), nbk, max_b)
            b_rows = [[r for r in range(sz) if b_list[r] == b] for b in range(nbk)]
            unnorm = [1.0] * sz
            m_l = m[i].tolist()
            n0_l, n1_l = n0[i].tolist(), n1[i].tolist()
            for h in range(sz):
                prod = 1.0
                for b in range(nbk):
                    w = v = 0
                    for r in b_rows[b]:
                        if m_l[r][h] == 1:
                            v += n1_l[r]; w += n0_l[r]
                        else:
                            v += n0_l[r]; w += n1_l[r]
                    prod *= tbl[b][w][v]
                unnorm[h] = prod
            tot = sum(unnorm)
            ref_p = torch.tensor([x / tot for x in unnorm], dtype=torch.float64)
            err = float((vec_p[i] - ref_p).abs().max().item())
            assert err < 1e-12, f"Vectorized BankGrid mismatch on {sz}x{sz} K={nbk}: err={err}"


def test_rb_crn_unbiased_against_exact_tree_cold_and_calibrated() -> None:
    # Compare RB-CRN (M=64) vs exact tree evaluation of BankGrid 0-search on BOTH cold & calibrated 8x8 boards
    for name, kc, bud, creg in (("cold", 0, 3, "uniform"), ("cal", 2, 3, "mixed")):
        suite = s2.Stage2Suite(f"test_{name}", 8, 2, bud, creg, kc, False, 869901 + kc, 8, 64)
        bdl = s2.build_suite_crn_bundle(suite)
        rb_res = s2.evaluate_policy_rb_crn(bdl, "bankgrid_0search", torch.device("cpu"))
        exact_vals = [
            evaluate_bankgrid_on_corr(
                bdl["m"][i], bdl["cost"][i], bdl["bank"][i], bdl["cal_eq"][i], bdl["cal_neq"][i],
                budget=bud, mode="0search", n_banks=2,
            )["expected_return"]
            for i in range(8)
        ]
        exact_mean = sum(exact_vals) / len(exact_vals)
        diff = abs(rb_res["mean_return"] - exact_mean)
        assert diff < 0.035, f"RB-CRN biased on {name}: rb={rb_res['mean_return']:.4f} vs exact={exact_mean:.4f}"


def test_gate10_ast_and_runtime_oracle_purity() -> None:
    # 1. Static AST audit across ALL training + internal gating functions
    forbidden_calls = {
        "exact_corr_posterior_batch",
        "exact_corr_step_posterior",
        "solve_exact_corr_dp",
        "init_corr_joint_p",
        "evaluate_policy_rb_crn",
    }
    pure_fns = {
        "train_multiscale_corr_belief",
        "learned_belief_1step_choose_batch",
        "compute_learned_lookahead_targets_batch",
        "sample_on_policy_training_states",
        "_train_v0_warmup",
        "evaluate_neural_sim_accuracy_oracle_free",
        "train_selflearning_or_fixed_arm",
        "train_ordinary_rl_control",
    }
    src_path = ROOT / "src" / "cloud_stage2_belief_and_selfplay.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in pure_fns:
            found.add(node.name)
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call):
                    nm = sub.func.id if isinstance(sub.func, ast.Name) else (sub.func.attr if isinstance(sub.func, ast.Attribute) else "")
                    assert nm not in forbidden_calls, f"Oracle leak in {node.name}(): calls {nm}"
    assert found == pure_fns, f"Missing expected pure functions: {pure_fns - found}"

    # 2. Runtime monkeypatch trap: verify training & internal gating run cleanly with exact oracles poisoned!
    def _boom(*_a, **_kw):
        raise RuntimeError("FORBIDDEN ORACLE CALLED DURING TRAINING OR INTERNAL GATING!")

    patches = [
        (s2, "exact_corr_posterior_batch"),
        (cu, "exact_corr_posterior_batch"),
        (cu, "exact_corr_step_posterior"),
        (cu, "solve_exact_corr_dp"),
    ]
    saved = [(mod, attr, getattr(mod, attr)) for mod, attr in patches]
    try:
        for mod, attr in patches:
            setattr(mod, attr, _boom)
        with tempfile.TemporaryDirectory() as td:
            dev = torch.device("cpu")
            bnet, _, _ = s2.train_multiscale_corr_belief(4101, steps=2, device=dev, out_dir=Path(td))
            v0 = s2._train_v0_warmup(bnet, 4101, steps=2, device=dev)
            val_bdls = {st.name: s2.build_suite_crn_bundle(st) for st in s2.SMOKE_SUITES}
            # Depth-1 self-learning + oracle-free gate
            s2.train_selflearning_or_fixed_arm(bnet, v0, "self_learning", 4101, n_rounds=1, steps_per_round=1, lookahead_depth=1, update_teacher=True, val_bundles=val_bdls, device=dev)
            # Depth-2 fixed-teacher + oracle-free gate
            s2.train_selflearning_or_fixed_arm(bnet, v0, "fixed_teacher", 4101, n_rounds=1, steps_per_round=1, lookahead_depth=2, update_teacher=False, val_bundles=val_bdls, device=dev, depth2_k=2)
            # Ordinary RL control
            s2.train_ordinary_rl_control(bnet, v0, 4101, total_steps=1, device=dev)
    finally:
        for mod, attr, orig in saved:
            setattr(mod, attr, orig)


def test_seed_non_overlap_with_spent_blocks() -> None:
    manifest = json.loads((ROOT / "results" / "split_manifest.json").read_text(encoding="utf-8"))
    spent_board_seeds: set[int] = set()

    def collect_seeds(obj) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if "seed" in k.lower():
                    if isinstance(v, int):
                        spent_board_seeds.add(v)
                    elif isinstance(v, list):
                        for x in v:
                            if isinstance(x, int):
                                spent_board_seeds.add(x)
                collect_seeds(v)
        elif isinstance(obj, list):
            for it in obj:
                collect_seeds(it)

    collect_seeds(manifest)
    # Also include Opus's proposed/spent blocks 8500001..8530003
    spent_model_seeds = set(range(1, 200)) | set(range(2001, 2020)) | set(range(3001, 3330))

    new_board_seeds = [st.seed for st in (s2.DEV64_SUITES + s2.CONFIRM128_SUITES + s2.VAL_GATE_SUITES)]
    assert len(new_board_seeds) == len(set(new_board_seeds)), "Duplicate board seeds inside Stage 2!"
    assert not (set(new_board_seeds) & spent_board_seeds), "Stage 2 board seeds collide with split_manifest!"
    assert all(not (8500000 <= sd <= 8599999) for sd in new_board_seeds), "Collides with Opus 85xxxxx block!"
    assert not (set(s2.DEFAULT_SEEDS) & spent_model_seeds), "Stage 2 model seeds collide with spent seeds!"


def test_end_to_end_smoke_cli_and_gpu_device_safety() -> None:
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        out_p = td_p / "out"
        zp = td_p / "TinyScientist_Cloud_Stage2_Results.zip"
        ns = argparse.Namespace(
            device="cpu",
            out=str(out_p),
            zip_out=str(zp),
            seeds=[4101],
            belief_steps=4,
            v0_steps=4,
            rounds=2,
            steps_per_round=3,
            lookahead_depth=0,
            force_retrain=True,
            smoke=True,
        )
        summary = s2.run_stage2_pipeline(ns)
        assert summary["smoke"] is True
        assert zp.exists() and zp.stat().st_size > 1000
        with zipfile.ZipFile(zp, "r") as zf:
            names = set(zf.namelist())
        for req in (
            "part2_belief_adequacy.csv",
            "part2_exact_vs_learned_gap.csv",
            "part2_e2e_latency.csv",
            "part3_step0_lookahead.csv",
            "part4_round_history.csv",
            "part4_dev64_comparison.csv",
            "part4_confirm128_comparison.csv",
            "stage2_summary.json",
            "checkpoints/corr_belief_multiscale-seed4101.pt",
            "checkpoints/stage2_self_learning-seed4101.pt",
            "checkpoints/stage2_fixed_teacher-seed4101.pt",
            "checkpoints/stage2_ordinary_rl-seed4101.pt",
        ):
            assert req in names, f"Missing expected artifact {req} in exported zip!"

        # Bonus accelerator device-safety check (runs on MPS on Mac or CUDA on GPU, zero heavy compute!)
        accel = torch.device("cuda") if torch.cuda.is_available() else (torch.device("mps") if torch.backends.mps.is_available() else None)
        if accel is not None:
            bnet, _, _ = s2.train_multiscale_corr_belief(4101, steps=2, device=accel, out_dir=td_p / "accel")
            v0 = s2._train_v0_warmup(bnet, 4101, steps=2, device=accel)
            s2.train_ordinary_rl_control(bnet, v0, 4101, total_steps=1, device=accel)
            bdl = s2.build_suite_crn_bundle(s2.SMOKE_SUITES[2])
            r_eval = s2.evaluate_policy_rb_crn(bdl, "neural_lookahead", accel, bnet=bnet, pnet=v0, lookahead_depth=2, depth2_k=2)
            assert 0.0 <= r_eval["mean_return"] <= 1.0


def run_all() -> None:
    tests = [
        test_bank_latent_net_equivariance_and_bit_exact_k4_swap,
        test_vectorized_bankgrid_matches_scalar_reference,
        test_rb_crn_unbiased_against_exact_tree_cold_and_calibrated,
        test_gate10_ast_and_runtime_oracle_purity,
        test_seed_non_overlap_with_spent_blocks,
        test_end_to_end_smoke_cli_and_gpu_device_safety,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}", flush=True)
    print(f"All {len(tests)}/{len(tests)} Stage 2 cloud tests passed!", flush=True)


if __name__ == "__main__":
    run_all()
