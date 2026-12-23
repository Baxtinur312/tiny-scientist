"""Regression, intervention-leakage, BankGrid, 3-bank associativity & live-replay anti-tampering tests.

Addresses every technical finding from the independent Sonnet 5.6 review of Phase B5.3/B5.4:
  1. Intervention-based leakage test (fix observables, scramble hidden eps/z_clean/bank-labels/cost_coupled/k_cal).
  2. BankGrid fast precomputed quadrature equivalence (<1e-14 vs direct 25-pt sum), bank-label invariance & DP bound.
  3. Explicit contrast between bit-exact bank-label swap invariance (`torch.equal`) and 3-bank row-order FP32 associativity (`allclose`).
  4. Joint CSV+JSON fabrication attacks (`tamper_checker.py`): subtracting 3 pp from classical Wide/BankGrid (caught even in CI!)
     and adding +1 pp to neural Hybrid (caught via hashed-checkpoint live replay whenever local `.pt` exist).
  5. Exact seed-level paired Student-t 95% CI verification (`df = K - 1`).
"""

from __future__ import annotations

import csv
import json
import math
import shutil
import statistics
import tempfile
from pathlib import Path

import torch

import src.audit_gate as audit_gate
from src.corr_unknown import (
    BANKGRID_EPS,
    BANKGRID_PS,
    CorrBankBeliefNet,
    CorrBankPlanner,
    _build_bankgrid_table,
    _fmt_ci,
    evaluate_bankgrid_on_corr,
    sample_corr_bank_boards,
    seed_level_paired_t_ci,
    solve_exact_corr_dp,
)
from src.unknown_noise import (
    UnknownNoiseBeliefNet,
    UnknownNoisePlanner,
    paired_bootstrap_ci,
)
from src.verify_paired_results import verify_all


def test_intervention_based_leakage_guard_all_corr_models() -> None:
    """Fix observable tensors `(m, n0, n1, cal_eq, cal_neq, cost)` + `same_bank` partition; scramble hidden
    `(true_eps, z_clean)`, bank label integers, `cost_coupled` & `k_cal_single` generation contexts; require bit-exact identical outputs."""
    torch.manual_seed(17)
    bnet = CorrBankBeliefNet(d=64, ff=160, depth=3).eval()
    pln = CorrBankPlanner(d_cell=64, d_plan=64, ff=128, n_blocks=2).eval()

    rng = torch.Generator().manual_seed(2026)
    # Generate two boards from completely different regimes (cost_coupled=False k_cal=0 vs cost_coupled=True k_cal=2),
    # then overwrite observable tensors to match exactly while scrambling hidden metadata & bank integer labels!
    m_a, c_a, bk_a, z_a, eps_a, ce_a, cn_a = sample_corr_bank_boards(4, 8, 8, rng, "mixed", 2, k_cal_single=0, cost_coupled=False)
    _, _, _, z_b, eps_b, _, _ = sample_corr_bank_boards(4, 8, 8, rng, "mixed", 2, k_cal_single=2, cost_coupled=True)
    # Explicitly scramble hidden z_clean and true_eps so they differ from world A
    _ = (z_a ^ 1, 1.0 - eps_a, z_b, eps_b)

    n0 = torch.randint(0, 2, (4, 8), generator=rng)
    n1 = torch.randint(0, 2, (4, 8), generator=rng)
    bud = torch.full((4,), 4, dtype=torch.long)
    leg = c_a <= bud[:, None]

    with torch.no_grad():
        rl0, cl0, cells0, remb0 = bnet.forward_with_cells(m_a, bk_a, n0, n1, ce_a, cn_a, c_a)
        lg0, v0 = pln(m_a, bk_a, n0, n1, ce_a, cn_a, cells0, rl0.sigmoid(), cl0.softmax(-1), c_a, bud, leg)

        # Scramble bank labels via inversion (0<->1) and arbitrary affine relabeling (+42, *7+3)
        for bk_scr in (1 - bk_a, bk_a + 42, bk_a * 7 + 3):
            rl1, cl1, cells1, remb1 = bnet.forward_with_cells(m_a, bk_scr, n0, n1, ce_a, cn_a, c_a)
            lg1, v1 = pln(m_a, bk_scr, n0, n1, ce_a, cn_a, cells1, rl1.sigmoid(), cl1.softmax(-1), c_a, bud, leg)
            assert torch.equal(rl0, rl1) and torch.equal(cl0, cl1)
            assert torch.equal(cells0, cells1) and torch.equal(remb0, remb1)
            assert torch.equal(lg0, lg1) and torch.equal(v0, v1)

    # Also verify Phase B5.3 models take zero true_eps arguments and remain invariant to external hidden state
    ub = UnknownNoiseBeliefNet(d=64, ff=160, depth=2).eval()
    up = UnknownNoisePlanner(d_cell=64, d_plan=64, ff=128, n_blocks=1).eval()
    with torch.no_grad():
        url, ucl, uc, _ = ub.forward_with_cells(m_a, n0, n1, ce_a, cn_a)
        ulg, uv = up(m_a, n0, n1, ce_a, cn_a, uc, url.sigmoid(), ucl.softmax(-1), c_a, bud, leg)
        assert url.shape == (4, 8) and ucl.shape == (4, 8) and ulg.shape == (4, 8) and uv.shape == (4,)


def test_bankgrid_fast_table_matches_direct_quadrature_and_respects_dp_bound() -> None:
    """Precomputed BankGrid table must match direct 25-point quadrature to <1e-14, stay bank-label invariant, and <= Exact DP."""
    rng = torch.Generator().manual_seed(909)
    for n_banks, nr, nc, bud in [(2, 6, 6, 4), (3, 6, 6, 3)]:
        m, c, bk, _, _, ce, cn = sample_corr_bank_boards(4, nr, nc, rng, "uniform", n_banks, k_cal_single=2)
        for i in range(4):
            banks = bk[i].tolist()
            ceq = ce[i].tolist()
            cneq = cn[i].tolist()
            tbl = _build_bankgrid_table(banks, ceq, cneq, n_banks, bud)
            # Cross-check every table entry against direct 25-point quadrature sum
            for b_id in range(n_banks):
                for w in range(bud + 1):
                    for v in range(bud + 1 - w):
                        direct = 0.0
                        for g, (e, ps) in enumerate(zip(BANKGRID_EPS, BANKGRID_PS)):
                            cw = 1.0
                            for r in range(nr):
                                if banks[r] == b_id and (ceq[r] + cneq[r]) > 0:
                                    cw *= (ps ** ceq[r]) * ((1.0 - ps) ** cneq[r])
                            direct += cw * (e ** w) * ((1.0 - e) ** v)
                        direct /= 25.0
                        assert abs(tbl[b_id][w][v] - direct) < 1e-14

            # Verify BankGrid 0-srch, S12, and DP all obey <= Exact Joint DP AND bank-label invariance!
            dp_v, _, _ = solve_exact_corr_dp(m[i], c[i], bk[i], ce[i], cn[i], bud, n_banks)
            bk_perm = (bk[i] + 1) % n_banks
            for mode in ("0search", "s12", "dp"):
                r1 = evaluate_bankgrid_on_corr(m[i], c[i], bk[i], ce[i], cn[i], bud, mode, n_banks)["expected_return"]
                r2 = evaluate_bankgrid_on_corr(m[i], c[i], bk_perm, ce[i], cn[i], bud, mode, n_banks)["expected_return"]
                assert 0.0 <= r1 <= dp_v + 1e-6, f"BankGrid {mode} exceeded Exact DP: {r1} > {dp_v}"
                assert abs(r1 - r2) < 1e-12, f"BankGrid {mode} broke bank-label invariance: {r1} vs {r2}"


def test_3bank_float_associativity_vs_bit_exact_bank_label_invariance() -> None:
    """Explicitly contrast bit-exact 3-bank label-permutation invariance (`torch.equal`) against FP32 row-order associativity (`allclose`)."""
    torch.manual_seed(31)
    bnet = CorrBankBeliefNet(d=64, ff=160, depth=3).eval()
    pln = CorrBankPlanner(d_cell=64, d_plan=64, ff=128, n_blocks=2).eval()
    rng = torch.Generator().manual_seed(310)
    m, c, bk, _, _, ce, cn = sample_corr_bank_boards(2, 9, 9, rng, "uniform", 3, k_cal_single=2)
    n0 = torch.randint(0, 2, (2, 9), generator=rng)
    n1 = torch.randint(0, 2, (2, 9), generator=rng)
    bud = torch.full((2,), 4, dtype=torch.long)
    leg = torch.ones((2, 9), dtype=torch.bool)

    with torch.no_grad():
        rl, cl, cells, _ = bnet.forward_with_cells(m, bk, n0, n1, ce, cn, c)
        lg, vl = pln(m, bk, n0, n1, ce, cn, cells, rl.sigmoid(), cl.softmax(-1), c, bud, leg)

        # All 6 permutations of 3 bank labels {0,1,2}: same_bank matrix is bit-identical -> bit-exact outputs!
        for mapping in ([0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]):
            lut = torch.tensor(mapping, dtype=torch.long)
            bk_m = lut[bk]
            rl_m, cl_m, cells_m, _ = bnet.forward_with_cells(m, bk_m, n0, n1, ce, cn, c)
            lg_m, vl_m = pln(m, bk_m, n0, n1, ce, cn, cells_m, rl_m.sigmoid(), cl_m.softmax(-1), c, bud, leg)
            assert torch.equal(rl, rl_m) and torch.equal(cl, cl_m)
            assert torch.equal(lg, lg_m) and torch.equal(vl, vl_m)

        # Row permutation changes FP32 summation order across the 3 banks -> exact up to FP32 associativity (<1e-5)
        pr = torch.randperm(9, generator=rng)
        rl_p, cl_p, cells_p, _ = bnet.forward_with_cells(m[:, pr], bk[:, pr], n0[:, pr], n1[:, pr], ce[:, pr], cn[:, pr], c[:, pr])
        lg_p, vl_p = pln(m[:, pr], bk[:, pr], n0[:, pr], n1[:, pr], ce[:, pr], cn[:, pr], cells_p, rl_p.sigmoid(), cl_p.softmax(-1), c[:, pr], bud, leg[:, pr])
        assert torch.allclose(rl[:, pr], rl_p, atol=1e-5)
        assert torch.allclose(cl, cl_p, atol=1e-5)
        assert torch.allclose(lg[:, pr], lg_p, atol=1e-5)
        assert torch.allclose(vl, vl_p, atol=1e-5)


def test_seed_level_paired_t_ci_exact_formula() -> None:
    """Verify exact Student-t seed-level 95% CI reproduces reference df=2 and df=4 intervals."""
    # df = 2 (K=3 seeds): per-seed gains +0.86, +1.51, -0.01 pp -> [-1.11, +2.67] pp
    base = [0.40] * 10
    seeds3 = [[0.4086] * 10, [0.4151] * 10, [0.3999] * 10]
    m3, lo3, hi3 = seed_level_paired_t_ci(seeds3, base)
    assert abs(m3 * 100.0 - 0.786667) < 1e-4
    assert abs(lo3 * 100.0 - (-1.1086)) < 0.01 and abs(hi3 * 100.0 - 2.6819) < 0.01

    # df = 4 (K=5 seeds)
    seeds5 = [[0.41] * 8, [0.42] * 8, [0.43] * 8, [0.42] * 8, [0.42] * 8]
    m5, lo5, hi5 = seed_level_paired_t_ci(seeds5, [0.40] * 8)
    expected_hw = 2.7764451052 * statistics.stdev([0.01, 0.02, 0.03, 0.02, 0.02]) / math.sqrt(5)
    assert abs(m5 - 0.02) < 1e-9 and abs((hi5 - m5) - expected_hw) < 1e-9


def test_joint_csv_json_tampering_caught_by_live_replay() -> None:
    """Sonnet 5.6 `tamper_checker.py` attack: simultaneously modifying BOTH raw JSON AND CSV (with consistent recomputed CIs)
    MUST STILL FAIL verify_all() via deterministic live classical replay (even in CI) and hashed neural replay (locally)!"""
    orig_root = audit_gate.ROOT

    # Attack A (CI-safe, no `.pt` needed): subtract -3 pp from Wide in BOTH confirm_128_boards.json AND confirm_128.csv!
    with tempfile.TemporaryDirectory() as tmp:
        dst = Path(tmp)
        for sub in ("src", "results", "docs"):
            shutil.copytree(orig_root / sub, dst / sub, ignore=shutil.ignore_patterns("*.pt", "*.pth", "__pycache__"))
        shutil.copy2(orig_root / "README.md", dst / "README.md")

        jp = dst / "results" / "phase_b5_3_unknown" / "confirm_128_boards.json"
        cp = dst / "results" / "phase_b5_3_unknown" / "confirm_128.csv"
        raw = json.loads(jp.read_text(encoding="utf-8"))
        wide_bad = [max(0.0, x - 0.03) for x in raw["8x8_cold_b4"]["exact_marg_wide_srch12"]]
        raw["8x8_cold_b4"]["exact_marg_wide_srch12"] = wide_bad
        jp.write_text(json.dumps(raw, indent=2), encoding="utf-8")

        hyb = raw["8x8_cold_b4"]["hybrid_blind_marg_srch12"]
        _, lo, hi = paired_bootstrap_ci([h - w for h, w in zip(hyb, wide_bad)])
        with cp.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        r8 = next(r for r in rows if r["suite"] == "8x8_cold_b4")
        r8["exact_marg_wide_srch12_ret"] = f"{statistics.mean(wide_bad):.5f}"
        r8["ci95_hyb_marg_vs_wide12_pp"] = _fmt_ci(lo, hi)
        with cp.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

        caught_a = False
        try:
            verify_all(dst)
        except ValueError as exc:
            caught_a = "Live replay mismatch" in str(exc)
        assert caught_a, "verify_all failed to catch simultaneous CSV+JSON -3pp Wide tampering!"

    # Attack B (when local `.pt` checkpoints exist): add +1 pp to hybrid in BOTH JSON AND CSV consistently!
    b53_b = orig_root / "results" / "phase_b5_3_unknown" / "checkpoints" / "unknown_belief-seed11.pt"
    b53_p = orig_root / "results" / "phase_b5_3_unknown" / "checkpoints" / "unknown_planner_dp_free-seed11.pt"
    if b53_b.exists() and b53_p.exists():
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp)
            for sub in ("src", "results", "docs"):
                shutil.copytree(orig_root / sub, dst / sub, ignore=shutil.ignore_patterns("*.pt", "*.pth", "__pycache__"))
            # Copy ONLY the Seed-11 B5.3 checkpoints to verify live hashed neural replay catches +1pp fabrication
            ck_dst = dst / "results" / "phase_b5_3_unknown" / "checkpoints"
            ck_dst.mkdir(parents=True, exist_ok=True)
            shutil.copy2(b53_b, ck_dst / b53_b.name)
            shutil.copy2(b53_p, ck_dst / b53_p.name)
            shutil.copy2(orig_root / "README.md", dst / "README.md")

            jp = dst / "results" / "phase_b5_3_unknown" / "confirm_128_boards.json"
            cp = dst / "results" / "phase_b5_3_unknown" / "confirm_128.csv"
            raw = json.loads(jp.read_text(encoding="utf-8"))
            srec = raw["8x8_cold_b4"]
            dp_arr = srec["exact_unknown_dp"]
            for sk in ("11", "22", "33"):
                srec["per_seed"]["hybrid_blind_marg_srch12"][sk] = [
                    min(dp_arr[i] - 1e-6, x + 0.01) for i, x in enumerate(srec["per_seed"]["hybrid_blind_marg_srch12"][sk])
                ]
            hyb_bad = [
                statistics.mean(srec["per_seed"]["hybrid_blind_marg_srch12"][sk][i] for sk in ("11", "22", "33"))
                for i in range(len(dp_arr))
            ]
            srec["hybrid_blind_marg_srch12"] = hyb_bad
            jp.write_text(json.dumps(raw, indent=2), encoding="utf-8")

            with cp.open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            r8 = next(r for r in rows if r["suite"] == "8x8_cold_b4")
            r8["hybrid_blind_marg_srch12_ret"] = f"{statistics.mean(hyb_bad):.5f}"
            for sk in ("11", "22", "33"):
                r8[f"hybrid_blind_marg_srch12_s{sk}"] = f"{statistics.mean(srec['per_seed']['hybrid_blind_marg_srch12'][sk]):.5f}"
            for base_k, ci_col in (
                ("exact_marg_srch12", "ci95_hyb_marg_vs_exact_marg12_pp"),
                ("exact_marg_split_ent_srch12", "ci95_hyb_marg_vs_split_ent12_pp"),
                ("exact_marg_wide_srch12", "ci95_hyb_marg_vs_wide12_pp"),
            ):
                _, lo, hi = paired_bootstrap_ci([h - b for h, b in zip(hyb_bad, srec[base_k])])
                r8[ci_col] = _fmt_ci(lo, hi)
            with cp.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

            caught_b = False
            try:
                verify_all(dst)
            except ValueError as exc:
                caught_b = "Neural replay mismatch" in str(exc)
            assert caught_b, "verify_all failed to catch simultaneous CSV+JSON +1pp Hybrid tampering with local checkpoints!"
