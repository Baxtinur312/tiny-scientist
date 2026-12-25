"""Automated 12-Gate Adversarial Pre-Release Audit Protocol (`python3 -m src.audit_gate`).

Designed to run BEFORE any external audit (Astra / Opus / Gemini verification) or GitHub release.
Actively attempts to break every mathematical claim, sampler, evaluation denominator, computational
budget, architecture invariant, RNG stream, unknown-reliability invariant, VoC traceability, and README link.

Exit code:
  0 -> ALL 12 adversarial gates PASSED
  1 -> One or more gates FAILED (blocks release until repaired)
"""

from __future__ import annotations

import ast
import csv
import json
import math
import re
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

_CI_RE = re.compile(r"^\[([+-]?\d+(?:\.\d+)?),\s*([+-]?\d+(?:\.\d+)?)\]$")


def _validate_ci(val: str, ctx: str) -> tuple[float, float]:
    """Strictly parse `[lo, hi]` numeric interval, rejecting malformed strings, NaNs, or inverted bounds."""
    m = _CI_RE.match(val.strip())
    assert m is not None, f"Malformed CI string {val!r} in {ctx}"
    lo, hi = float(m.group(1)), float(m.group(2))
    assert math.isfinite(lo) and math.isfinite(hi), f"Non-finite CI bounds {val!r} in {ctx}"
    assert -100.0 <= lo <= hi <= 100.0, f"Invalid/inverted CI bounds [{lo}, {hi}] in {ctx}"
    return lo, hi


def _check_unique_keys(rows: list[dict], key_cols: tuple[str, ...], ctx: str) -> set[tuple[str, ...]]:
    seen: set[tuple[str, ...]] = set()
    for r in rows:
        k = tuple(r[c] for c in key_cols)
        assert k not in seen, f"Duplicate key {k} in {ctx}"
        seen.add(k)
    return seen

from src.ablate_b1 import build_planner, filter_5x8_holdout, save_planner_checkpoint
from src.diagnostics import build_sealed_5x8_holdout_set, enumerate_52_balanced_puzzles, summarize_52_puzzle_equivalence
from src.envs import exact_dp_optimum, exact_posterior, probe_b_counterexample_board, sample_mixed_cost_boards
from src.models import AxialPlanner, BeliefNetwork, PairwisePolicyHead
from src.noisy_envs import (
    evaluate_exact_noisy_heuristic,
    exact_mutual_information_batch,
    exact_noisy_posterior_batch,
    sample_noisy_boards,
    solve_exact_noisy_dp,
)
from src.noisy_models import NoisyAxialBeliefNet, NoisyAxialPlanner
from src.noisy_search import prob_lookahead_choose_action
from src.search import (
    choose_heuristic_probe,
    combinatorial_ub,
    evaluate_b2_hybrid_board,
    extract_board_bitmasks,
    precompute_max_probes,
    solve_bnb,
    solve_exact_dp,
)
from src.splits import DisjointBooleanSuite
from src.train_planner import sample_continuation_batch, score_actions

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class GateResult:
    gate_id: str
    title: str
    passed: bool
    elapsed_sec: float
    details: str


def _run_gate(gate_id: str, title: str, fn) -> GateResult:
    t0 = time.perf_counter()
    try:
        details = fn()
        return GateResult(gate_id, title, True, round(time.perf_counter() - t0, 3), details)
    except Exception as exc:
        return GateResult(gate_id, title, False, round(time.perf_counter() - t0, 3), f"FAILED: {exc}")


# ---------------------------------------------------------------------------
# Gate 1: Adversarial Sampler & Regime Coverage Fuzzing (catches n=1,2 % bugs)
# ---------------------------------------------------------------------------
def gate_1_sampler_coverage() -> str:
    for batch_sz in (1, 2, 3, 4):
        rng = torch.Generator().manual_seed(1000 + batch_sz)
        saw_clean = False
        saw_homo = False
        saw_hetero = False
        saw_unif = False
        for _ in range(90):
            _, cost, eps = sample_noisy_boards(batch_sz, 8, 8, rng, noise_regime="mixed_regimes", cost_regime="mixed")
            for b in range(batch_sz):
                e = eps[b]
                c = cost[b]
                if float(e.max().item()) <= 0.031:
                    saw_clean = True
                elif float((e.max() - e.min()).item()) < 1e-6:
                    saw_homo = True
                elif float(e[c == 1].min().item()) >= 0.149 and float(e[c == 2].max().item()) <= 0.051:
                    saw_hetero = True
                else:
                    saw_unif = True
        assert saw_clean and saw_homo and saw_hetero and saw_unif, (
            f"Regime starvation at batch_sz={batch_sz}: "
            f"clean={saw_clean}, homo={saw_homo}, hetero={saw_hetero}, unif={saw_unif}"
        )

    # Verify deterministic branching-depth sampler covers 0, 1, 2 and never produces impossible depth 3
    belief = BeliefNetwork("axial", "small").eval().requires_grad_(False)
    _, _, obs, _, _, _, _ = sample_continuation_batch(
        belief, None, "learned_eig_cost", n_boards=128, rng=torch.Generator().manual_seed(7),
        device=torch.device("cpu"), all_depths=True,
    )
    depths = (obs >= 0).sum(dim=1)
    assert int((depths == 3).sum().item()) == 0
    assert all(int((depths == d).sum().item()) > 0 for d in (0, 1, 2))
    return "All 4 mixed_regimes modes observed at batch sizes n={1,2,3,4}; deterministic depths={0,1,2} verified."


# ---------------------------------------------------------------------------
# Gate 2: Holdout Disjointness & Leakage Guard
# ---------------------------------------------------------------------------
def gate_2_holdout_disjointness() -> str:
    puzzles = enumerate_52_balanced_puzzles()
    assert len(puzzles) == 52
    eq = summarize_52_puzzle_equivalence(puzzles)
    assert eq["n_bitflip_classes"] == 6 and eq["class_sizes_sorted"] == [2, 3, 5, 9, 16, 17]

    holdout = build_sealed_5x8_holdout_set()
    assert len(holdout) == 53
    orig_m, _, _ = probe_b_counterexample_board()
    rng = torch.Generator().manual_seed(505)
    permed = torch.stack([b[torch.randperm(5, generator=rng)][:, torch.randperm(8, generator=rng)] for b in [orig_m] + [m for m, _ in puzzles]])
    cleaned, n_rep = filter_5x8_holdout(permed, holdout, torch.Generator().manual_seed(506))
    assert n_rep >= 53
    _, residual = filter_5x8_holdout(cleaned, holdout, torch.Generator().manual_seed(507))
    assert residual == 0, f"Residual holdout leakage: {residual}"

    suite = DisjointBooleanSuite(seed=999, dev_per_stratum=8, retention_per_stratum=4, sealed_familiar_per_stratum=8, sealed_ood_total=16)
    man = suite.build_manifest()
    assert man["isomorphic_cross_split_collisions"] == 0

    clean_man = ROOT / "results" / "phase_b1_clean_multiregime" / "manifest.json"
    assert clean_man.exists(), "Missing clean multiregime manifest.json"
    cm = json.loads(clean_man.read_text(encoding="utf-8"))
    assert cm["holdout_5x8_count"] == 53 and cm["total_holdout_replacements_during_training"] == 2
    return "53/53 sealed 5x8 puzzles caught (0 residual), 0 Boolean cross-split collisions, clean manifest verified."


# ---------------------------------------------------------------------------
# Gate 3: Equal-Board Evaluation Denominator Parity & Paired Raw-Row Verification
# ---------------------------------------------------------------------------
def gate_3_equal_board_parity() -> str:
    p_b5 = ROOT / "results" / "phase_b4_b5" / "b5_planning.csv"
    assert p_b5.exists(), f"Missing {p_b5}"
    with p_b5.open(encoding="utf-8") as f:
        b5_rows = list(csv.DictReader(f))
    b5_keys = {k[0] for k in _check_unique_keys(b5_rows, ("suite",), "b5_planning.csv")}
    req_b5 = {"8x8_fixed10", "8x8_hetero", "8x8_hetero_stop", "8x8_hetero_stop12", "12x12_hetero", "16x16_zeroshot_hetero"}
    assert req_b5.issubset(b5_keys), f"Missing B5 suites: {req_b5 - b5_keys}"
    for r in b5_rows:
        nb = int(r["n_boards"])
        dp_nb = int(r["exact_dp_n_boards"])
        assert nb >= 64 and dp_nb == nb, f"Unmatched DP denominator on {r['suite']}: exact_dp_n_boards={dp_nb} != n_boards={nb}"

    p_b6 = ROOT / "results" / "phase_b4_b5" / "b6_adaptive_compute.csv"
    assert p_b6.exists(), f"Missing {p_b6}"
    with p_b6.open(encoding="utf-8") as f:
        b6_rows = list(csv.DictReader(f))
    _check_unique_keys(b6_rows, ("suite", "policy"), "b6_adaptive_compute.csv")
    modes = {r["mode"] for r in b6_rows}
    for req in ("uniform", "adaptive_binary", "adaptive_two_tier"):
        assert req in modes, f"Missing B6 mode '{req}' from committed b6_adaptive_compute.csv!"

    # Full manifest-driven independent numerical, CI, per-seed, DP-bound & digest verification!
    from src.verify_paired_results import verify_all
    try:
        v_stats = verify_all(ROOT)
    except ValueError as exc:
        raise AssertionError(f"Independent numerical/CI verifier failed: {exc}") from exc

    return (
        f"100% equal-board DP parity across all {len(b5_rows)} B5 suites + full numerical/replay verification "
        f"({v_stats['digests']} digests, {v_stats['means']} means, {v_stats['intervals']} board CIs, "
        f"{v_stats['crossed_intervals']} crossed CIs, {v_stats['seed_t_intervals']} seed-t CIs, "
        f"{v_stats['classical_replays']} classical replays, {v_stats['neural_ckpt_replays']} neural ckpt replays)."
    )


# ---------------------------------------------------------------------------
# Gate 4: Strongest Classical Baselines Present (No Strawman Omissions)
# ---------------------------------------------------------------------------
def gate_4_strongest_baselines() -> str:
    p_b5 = ROOT / "results" / "phase_b4_b5" / "b5_planning.csv"
    with p_b5.open(encoding="utf-8") as f:
        b5_cols = set(csv.DictReader(f).fieldnames or [])
    for col in (
        "exact_ig_ret",
        "exact_voi_ret",
        "exact_ig_search_n12_ret",
        "exact_voi_search_n12_ret",
        "learned_voi_search_n12_ret",
        "dp_free_ret",
        "distilled_ret",
        "dp_free_search_n12_ret",
        "hybrid_neural_voi_search_n12_ret",
        "exact_dp_ret",
    ):
        assert col in b5_cols, f"Missing required baseline/comparison column '{col}' in b5_planning.csv"

    p_b3 = ROOT / "results" / "phase_b2_b3" / "b3_search.csv"
    with p_b3.open(encoding="utf-8") as f:
        b3_methods = {r["method"] for r in csv.DictReader(f)}
    for m in ("exact_dp_unordered", "bnb_entropy", "bnb_ub_peeling", "bnb_neural_pair_root"):
        assert m in b3_methods, f"Missing Phase B3 method '{m}' in b3_search.csv"

    # Phase B5.3 must include stronger classical baselines (split-entropy + wide search) and one-row Bayes control!
    for p_u in (ROOT / "results" / "phase_b5_3_unknown" / "unknown_planning.csv", ROOT / "results" / "phase_b5_3_unknown" / "confirm_128.csv"):
        with p_u.open(encoding="utf-8") as f:
            u_cols = set(csv.DictReader(f).fieldnames or [])
        for col in ("exact_marg_srch12_ret", "exact_marg_split_ent_srch12_ret", "exact_marg_wide_srch12_ret", "exact_scalar_trust_srch12_ret"):
            assert col in u_cols, f"Missing stronger classical comparator '{col}' in {p_u.name}"
    with (ROOT / "results" / "phase_b5_3_unknown" / "unknown_belief_metrics.csv").open(encoding="utf-8") as f:
        ub_cols = set(csv.DictReader(f).fieldnames or [])
    assert "one_row_bayes_auc" in ub_cols, "Missing one_row_bayes_auc control in unknown_belief_metrics.csv"

    # Phase B5.4 must include bank-grouped unknown-rate quadrature (`bankgrid`: 0-search, S12, DP) + LearnedBelief-1Step!
    for p_c in (ROOT / "results" / "phase_b5_4_correlated" / "corr_dev64.csv", ROOT / "results" / "phase_b5_4_correlated" / "corr_confirm128.csv"):
        with p_c.open(encoding="utf-8") as f:
            c_cols = set(csv.DictReader(f).fieldnames or [])
        for col in ("indep_marg_wide_voi_eig_srch12_ret", "bankgrid_0search_ret", "bankgrid_voi_eig_srch12_ret", "bankgrid_dp_ret", "learned_belief_1step_ret", "oracle_prior_corr_voi_eig_srch12_ret", "exact_joint_corr_dp_ret"):
            assert col in c_cols, f"Missing required Phase B5.4 comparator '{col}' in {p_c.name}"
    return "All strongest classical baselines (VOI+Search12, BnB-UB, B5.3 split-entropy/wide/one-row Bayes, B5.4 BankGrid 0-srch/S12/DP) present."


# ---------------------------------------------------------------------------
# Gate 5: Strict Node & Zero-Slack Wall-Clock Budget Enforcement
# ---------------------------------------------------------------------------
def gate_5_strict_budgets() -> str:
    # Fuzz deterministic B&B on 32x32 b=5 (where old code failed 57/64 times!)
    rng = torch.Generator().manual_seed(3205)
    m32, c32 = sample_mixed_cost_boards(32, rng, k=32)
    for i in range(32):
        for cap in (0, 1, 4, 8):
            rb = solve_bnb(m32[i], c32[i], budget=5, ordering="ub_peeling", max_nodes=cap)
            assert rb.nodes_expanded <= cap, f"Deterministic B&B node overrun: {rb.nodes_expanded} > {cap}"
    rb_inf = solve_bnb(m32[0], c32[0], budget=4, ordering="ub_peeling", time_limit_ms=0.5, include_external_ms=7.7)
    assert not rb_inf.budget_feasible and rb_inf.nodes_expanded == 0

    # Fuzz noisy probabilistic lookahead on 12x12 heterogeneous boards
    m12, c12, e12 = sample_noisy_boards(16, 12, 12, rng, "heterogeneous", "mixed")
    for i in range(16):
        for cap in (0, 1, 4, 8, 12):
            dec = prob_lookahead_choose_action(
                m12[i].tolist(), c12[i].tolist(), e12[i].tolist(), [1.0 / 12.0] * 12,
                [0] * 12, [0] * 12, budget=4, allow_repeats=True, cost_penalty=0.0, allow_stop=True,
                max_nodes=cap, max_depth=3, branch_k=3, rank_mode="voi",
            )
            assert dec.nodes_expanded <= cap, f"Noisy lookahead node overrun: {dec.nodes_expanded} > {cap}"

    # Verify committed b3_anytime.csv obeys strict 0% slack & 0 node overruns
    p_any = ROOT / "results" / "phase_b2_b3" / "b3_anytime.csv"
    with p_any.open(encoding="utf-8") as f:
        any_rows = list(csv.DictReader(f))
    assert "strict_feasible_rate" in (any_rows[0].keys()), "b3_anytime.csv missing strict_feasible_rate (0% slack)!"
    for r in any_rows:
        if r["limit_type"] == "max_nodes":
            assert int(r["max_nodes_observed"]) <= int(float(r["limit_val"])), f"CSV node overrun in {r}"
            assert float(r["strict_feasible_rate"]) == 1.0
        elif r["limit_type"] == "time_ms":
            if float(r["median_ms"]) > float(r["limit_val"]) and int(r["max_nodes_observed"]) == 0:
                assert float(r["strict_feasible_rate"]) == 0.0, f"Infeasible run marked feasible in {r}"
    return "0 node overruns across deterministic 32x32 b=5, noisy 12x12, and committed b3_anytime.csv (0% wall-clock slack)."


# ---------------------------------------------------------------------------
# Gate 6: Adversarial Mathematical Counterexample Fuzzer
# ---------------------------------------------------------------------------
def gate_6_adversarial_counterexamples() -> str:
    # 1. Explicit 2+2 vs 1+3 misalignment counterexample
    m_ce = torch.tensor([[0, 0, 1, 1], [1, 0, 0, 0]], dtype=torch.long)
    c_ce = torch.tensor([1, 1], dtype=torch.long)
    assert evaluate_b2_hybrid_board(m_ce, c_ce, 1, "exact_eig_cost", 0)[0] == 0.0
    assert evaluate_b2_hybrid_board(m_ce, c_ce, 1, "ub_peeling", 0)[0] == 0.25

    # 2. Explicit 16-candidate heterogeneous-cost UB-Peeling vs. Entropy counterexample
    rm, costs, nc = extract_board_bitmasks(
        torch.tensor([[0] * 8 + [1] * 8, [1] + [0] * 15], dtype=torch.long),
        torch.tensor([2, 1], dtype=torch.long),
    )
    assert choose_heuristic_probe((1 << 16) - 1, 4, rm, costs, [0, 1, 2, 3, 4], "exact_eig_cost") == 0
    assert choose_heuristic_probe((1 << 16) - 1, 4, rm, costs, [0, 1, 2, 3, 4], "ub_peeling") == 1

    # 3. Fuzz 90 random boards checking UB admissibility & lossless BnB under adversarial reversed priority
    rng = torch.Generator().manual_seed(66601)
    for k_sz, bud in [(8, 4), (12, 4), (16, 3)]:
        ms, cs = sample_mixed_cost_boards(30, rng, k=k_sz)
        for i in range(30):
            _, co, ncol = extract_board_bitmasks(ms[i], cs[i])
            k_max = precompute_max_probes(co, bud)[bud]
            ub = combinatorial_ub(ncol, k_max)
            dp = solve_exact_dp(ms[i], cs[i], bud)
            assert ub >= dp.identifiable, f"Inadmissible UB={ub} < DP={dp.identifiable}"
            adv_pri = [float(i - r) for r in range(k_sz)]
            rb = solve_bnb(ms[i], cs[i], bud, ordering="ub_peeling", root_priority=adv_pri)
            assert rb.exact and rb.identifiable == dp.identifiable

    # 4. Noisy exact DP >= max(IG, VOI) + symmetric repeat cancellation
    mn, cn, en = sample_noisy_boards(12, 6, 6, rng, "heterogeneous", "mixed")
    for i in range(12):
        dpn = solve_exact_noisy_dp(mn[i], cn[i], en[i], 3, True, 0.04, True)
        igr, _, _, _ = evaluate_exact_noisy_heuristic(mn[i], cn[i], en[i], 3, "ig_greedy", True, 0.04, True)
        voir, _, _, _ = evaluate_exact_noisy_heuristic(mn[i], cn[i], en[i], 3, "myopic_voi", True, 0.04, True)
        assert dpn.expected_return >= max(igr, voir) - 1e-7
    return "0 admissibility/losslessness counterexamples in 90 random boards; all 4 explicit edge-case counterexamples verified."


# ---------------------------------------------------------------------------
# Gate 7: Architecture Equivariance & Factorized Pairwise Equivalence
# ---------------------------------------------------------------------------
def gate_7_architecture_invariants() -> str:
    torch.manual_seed(71)
    bnet = NoisyAxialBeliefNet(d=64, ff=160, depth=2).eval()
    pln = NoisyAxialPlanner(d_cell=64, d_plan=64, ff=128, n_blocks=2).eval()
    nr, nc = 10, 12
    m = torch.randint(2, (2, nr, nc))
    n0, n1 = torch.randint(0, 3, (2, nr)), torch.randint(0, 3, (2, nr))
    eps, cost = torch.rand(2, nr) * 0.25, torch.randint(1, 3, (2, nr))
    bud, lam = torch.tensor([4, 3]), torch.tensor([0.0, 0.04])
    leg = cost <= bud[:, None]
    rp, cp = torch.randperm(nr), torch.randperm(nc)
    with torch.no_grad():
        rl1, cl1, c1 = bnet.forward_with_cells(m, n0, n1, eps)
        l1, v1 = pln(m, n0, n1, eps, c1, rl1.sigmoid(), cl1.softmax(-1), cost, bud, lam, leg)
        rl2, cl2, c2 = bnet.forward_with_cells(m[:, rp][:, :, cp], n0[:, rp], n1[:, rp], eps[:, rp])
        l2, v2 = pln(m[:, rp][:, :, cp], n0[:, rp], n1[:, rp], eps[:, rp], c2, rl2.sigmoid(), cl2.softmax(-1), cost[:, rp], bud, lam, leg[:, rp])
        assert float((l1[:, :nr][:, rp] - l2[:, :nr]).abs().max().item()) < 1e-5
        assert float((l1[:, nr] - l2[:, nr]).abs().max().item()) < 1e-5
        assert float((v1 - v2).abs().max().item()) < 1e-5

    # Factorized PairwisePolicyHead equivalence check
    ph = PairwisePolicyHead(d_cell=64, d_pair=48, d_proj=24).eval()
    m8 = torch.randint(2, (2, 10, 10))
    obs8 = torch.full((2, 10), -1)
    cells8 = torch.randn(2, 10, 10, 64)
    rp8, cp8 = torch.rand(2, 10), torch.softmax(torch.randn(2, 10), -1)
    co8, bg8, lg8 = torch.randint(1, 3, (2, 10)), torch.tensor([4, 3]), torch.ones(2, 10, dtype=torch.bool)
    with torch.no_grad():
        out_a = ph(m8, obs8, cells8, rp8, cp8, co8, bg8, lg8, row_chunk=3)
        out_b = ph(m8, obs8, cells8, rp8, cp8, co8, bg8, lg8, row_chunk=10)
        assert float((out_a - out_b).abs().max().item()) < 1e-6
    return "Exact row/col equivariance + STOP/value invariance (<1e-5) and Pairwise chunk equivalence (<1e-6) verified."


# ---------------------------------------------------------------------------
# Gate 8: RNG Stream Decoupling & Checkpoint Reload Determinism
# ---------------------------------------------------------------------------
def gate_8_rng_and_checkpoints() -> str:
    import src.train_rsi as tr
    suite = DisjointBooleanSuite(seed=555, dev_per_stratum=4, retention_per_stratum=2, sealed_familiar_per_stratum=4, sealed_ood_total=8)
    belief = BeliefNetwork("axial", "small").eval().requires_grad_(False)
    orig_teach = tr.teach_solver_episode
    try:
        tr.teach_solver_episode = lambda ctrl, *a, **kw: (0.5, 0.5 + 0.01 * sum(ctrl.to_vec()), 0.01 * sum(ctrl.to_vec()), 16, None)
        p_c = tr.ControllerParams.from_vec([0.4, -0.2, 0.1, 0.3, -0.1, 0.2, 0.0, 0.0, 0.0, 0.0])
        c1, b1, _ = tr.meta_train_controller(tr.ControllerParams.neutral(), p_c, belief, [[({}, {})] for _ in range(4)], suite, torch.device("cpu"), 6, 77)
        c2, b2, _ = tr.meta_train_controller(tr.ControllerParams.neutral(), None, belief, [[({}, {})] for _ in range(4)], suite, torch.device("cpu"), 6, 77, bank_schedule_override=b1)
        assert b1 == b2 and c1.to_vec() == c2.to_vec()
    finally:
        tr.teach_solver_episode = orig_teach

    # Always verify save/reload round-trip determinism in a temp directory (works in clean CI checkouts too!)
    bn = NoisyAxialBeliefNet().eval()
    pl = NoisyAxialPlanner().eval()
    m = torch.randint(2, (2, 8, 8))
    n0 = torch.zeros((2, 8), dtype=torch.long)
    n1 = torch.zeros((2, 8), dtype=torch.long)
    eps = torch.full((2, 8), 0.10)
    cost = torch.ones((2, 8), dtype=torch.long)
    bud = torch.tensor([4, 4])
    lam = torch.tensor([0.0, 0.04])
    leg = torch.ones((2, 8), dtype=torch.bool)
    with torch.no_grad():
        rl, cl, cells = bn.forward_with_cells(m, n0, n1, eps)
        l_before, v_before = pl(m, n0, n1, eps, cells, rl.sigmoid(), cl.softmax(-1), cost, bud, lam, leg)
    with tempfile.TemporaryDirectory() as td:
        p_ck = Path(td) / "noisy_pl.pt"
        torch.save({"model": pl.state_dict()}, p_ck)
        pl2 = NoisyAxialPlanner().eval()
        pl2.load_state_dict(torch.load(p_ck, map_location="cpu", weights_only=False)["model"])
        with torch.no_grad():
            l_after, v_after = pl2(m, n0, n1, eps, cells, rl.sigmoid(), cl.softmax(-1), cost, bud, lam, leg)
        assert torch.allclose(l_before, l_after, atol=1e-7) and torch.allclose(v_before, v_after, atol=1e-7)

    # Verify persisted local checkpoints against `results/checkpoint_hashes.json` when present (*.pt are gitignored in CI)
    from src.verify_paired_results import _file_sha256

    hash_p = ROOT / "results" / "checkpoint_hashes.json"
    assert hash_p.exists(), f"Missing {hash_p}"
    ck_man = json.loads(hash_p.read_text(encoding="utf-8")).get("checkpoints", {})
    assert len(ck_man) >= 20, f"Suspiciously few checkpoints in checkpoint_hashes.json: {len(ck_man)}"
    hashes_verified = 0
    for rel_ck, meta in ck_man.items():
        fp = ROOT / rel_ck
        if fp.exists():
            assert _file_sha256(fp) == meta["sha256"], f"SHA-256 mismatch on {rel_ck}"
            hashes_verified += 1
    ck_dir = ROOT / "results" / "phase_b4_b5" / "checkpoints"
    local_ckpts_loaded = 0
    if ck_dir.exists():
        for s in (11, 22, 33):
            bp = ck_dir / f"noisy_belief-seed{s}.pt"
            pp = ck_dir / f"noisy_planner_dp_free-seed{s}.pt"
            if bp.exists() and pp.exists():
                b_tmp = NoisyAxialBeliefNet().eval()
                b_tmp.load_state_dict(torch.load(bp, map_location="cpu", weights_only=False)["model"])
                p_tmp = NoisyAxialPlanner().eval()
                p_tmp.load_state_dict(torch.load(pp, map_location="cpu", weights_only=False)["model"])
                local_ckpts_loaded += 2
    mode_tag = f"{hashes_verified}/{len(ck_man)} hashed .pt verified locally ({local_ckpts_loaded} B4/B5 reloaded)" if hashes_verified > 0 else f"0/{len(ck_man)} .pt present (CI mode: *.pt gitignored)"
    return f"Decoupled RSI RNG bit-identical; temp round-trip bit-exact; {mode_tag}."


# ---------------------------------------------------------------------------
# Gate 9: README-to-Artifact Traceability & Banned Overclaim Guard
# ---------------------------------------------------------------------------
def gate_9_readme_traceability() -> str:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    # Every referenced docs/figures/*.png and results/... file must exist and be non-empty
    refs = set(re.findall(r"(?:docs/figures/[A-Za-z0-9_.\-/]+\.png|results/[A-Za-z0-9_.\-/]+\.(?:csv|json))", readme))
    assert len(refs) >= 6, f"Suspiciously few artifact links found in README: {refs}"
    for rel in sorted(refs):
        p = ROOT / rel
        assert p.exists() and p.stat().st_size > 0, f"README references missing/empty artifact: {rel}"

    # Banned retracted overclaims (including imprecise "prior-free" description of trained amortized networks)
    banned = [
        "explains roughly half of the gap",
        "ONLY architecture to beat learned greedy on the sealed 52",
        "reduces seamlessly to exact entropy per cost whenever $n \\le 2^k$",
        "where trust requires cross-row consensus",
        "beats `Exact Marginal +Srch12` on both cold-start suites",
        "100.0%` strict `0%`-slack wall-clock feasibility",
        "Theoretical Pareto ceiling confirmed",
        "prior-free",
        "Prior-Free",
        "Prior-free",
        "proper posterior",
        ">93% pure planner",
        "pure planner error",
    ]
    for phrase in banned:
        assert phrase not in readme, f"Retracted/overstated phrase still present in README.md: {phrase!r}"

    # Live README-to-CSV consistency guard: headline Phase B5.3 & B5.4 published percentages must match live CSVs!
    with (ROOT / "results" / "phase_b5_4_correlated" / "corr_confirm128.csv").open(encoding="utf-8") as f:
        b54_rows = list(csv.DictReader(f))
    for r in b54_rows:
        for col in ("bankgrid_voi_eig_srch12_ret", "bankgrid_dp_ret", "dp_free_corr_0search_ret", "exact_joint_corr_dp_ret"):
            pct_str = f"{float(r[col]) * 100.0:.2f}%"
            assert pct_str in readme, f"README.md missing or mismatched live B5.4 CSV number {pct_str} ({r['suite']}:{col})"
    with (ROOT / "results" / "phase_b5_4_correlated" / "corr_confirm128_v2.csv").open(encoding="utf-8") as f:
        v2_rows = list(csv.DictReader(f))
    for r in v2_rows:
        for col in ("dp_free_corr_0search_ret", "s3_winner_0search_ret", "exact_joint_corr_dp_ret"):
            pct_str = f"{float(r[col]) * 100.0:.2f}%"
            assert pct_str in readme, f"README.md missing or mismatched live confirm128_v2 CSV number {pct_str} ({r['suite']}:{col})"
    with (ROOT / "results" / "phase_b5_3_unknown" / "rep_8x8_cold_256.csv").open(encoding="utf-8") as f:
        rep_map = {(r["cohort"], r["method"]): r for r in csv.DictReader(f)}
    for k in (("classical", "exact_marg_wide_srch12"), ("all_8seeds", "hybrid_blind_marg_srch12"), ("classical", "exact_unknown_dp")):
        pct_str = f"{float(rep_map[k]['expected_return']) * 100.0:.2f}%"
        assert pct_str in readme, f"README.md missing or mismatched live B5.3 rep256 number {pct_str} ({k})"
    return f"All {len(refs)} README artifact links exist & non-empty; live B5.3/B5.4 README-to-CSV numbers match; 0 retracted overclaims."


# ---------------------------------------------------------------------------
# Gate 10: Static + Runtime DP-Free Purity & Strictly Parsed Bootstrap CIs
# ---------------------------------------------------------------------------
def gate_10_dp_free_purity_and_cis() -> str:
    # 1. Static AST check across B1, B5.2, B5.3 DP-free training functions
    forbidden_calls = {
        "exact_dp_optimum",
        "solve_exact_dp",
        "solve_exact_noisy_dp",
        "solve_exact_unknown_dp",
        "solve_exact_corr_dp",
        "exact_posterior",
        "exact_noisy_posterior_batch",
        "exact_unknown_posterior_batch",
        "exact_unknown_step_posterior",
        "exact_corr_posterior_batch",
        "exact_corr_step_posterior",
    }
    dp_free_fns = [
        (ROOT / "src" / "train_noisy.py", {"train_noisy_belief", "sample_noisy_counterfactual_batch", "train_dp_free_noisy_planner", "simulate_noisy_episodes"}),
        (ROOT / "src" / "train_planner.py", {"sample_continuation_batch", "run_policy_iteration_stage", "run_rloo_stage"}),
        (ROOT / "src" / "unknown_noise.py", {"train_unknown_belief", "train_dp_free_unknown_planner", "simulate_unknown_episodes"}),
        (ROOT / "src" / "corr_unknown.py", {"train_corr_belief", "train_dp_free_corr_planner", "simulate_corr_episodes"}),
        (ROOT / "src" / "corr_stage2_3.py", {"train_dp_free_corr_planner_v2"}),
        (ROOT / "src" / "corr_exit_search.py", {"search_corr_learned_belief_targets"}),
        (ROOT / "src" / "corr_exit.py", {"collect_exit_search_dataset", "distill_planner_from_search_buffer", "refresh_belief_outcome_only", "continue_ordinary_dp_free_gen"}),
        (ROOT / "src" / "rsi_v2.py", {"build_stratum_dataset", "teach_student_episode", "meta_train_child_controller", "meta_train_dedicated_parent"}),
    ]
    for fpath, target_fns in dp_free_fns:
        tree = ast.parse(fpath.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in target_fns:
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Call):
                        name = sub.func.id if isinstance(sub.func, ast.Name) else (sub.func.attr if isinstance(sub.func, ast.Attribute) else "")
                        assert name not in forbidden_calls, (
                            f"DP/Exact-Bayes leakage detected: {fpath.name}:{node.name}() calls {name}!"
                        )

    # 2. Runtime monkeypatch purity trap (catches indirect helpers and renamed imports!)
    import src.corr_exit as ce_mod
    import src.corr_exit_search as ces_mod
    import src.corr_stage2_3 as cs_mod
    import src.corr_unknown as cu_mod
    import src.noisy_envs as ne_mod
    import src.rsi_v2 as rsi2_mod
    import src.train_noisy as tn_mod
    import src.unknown_noise as un_mod

    def _boom(*_a, **_kw):
        raise RuntimeError("FORBIDDEN ORACLE CALLED INSIDE DP-FREE TRAINING PATH!")

    patches = [
        (ne_mod, "solve_exact_noisy_dp"),
        (ne_mod, "exact_noisy_posterior_batch"),
        (tn_mod, "solve_exact_noisy_dp"),
        (tn_mod, "exact_noisy_posterior_batch"),
        (un_mod, "solve_exact_unknown_dp"),
        (un_mod, "exact_unknown_posterior_batch"),
        (un_mod, "exact_unknown_step_posterior"),
        (cu_mod, "solve_exact_corr_dp"),
        (cu_mod, "exact_corr_posterior_batch"),
        (cu_mod, "exact_corr_step_posterior"),
        (cs_mod, "solve_exact_corr_dp"),
        (cs_mod, "exact_corr_posterior_batch"),
        (cs_mod, "exact_corr_step_posterior"),
        (ce_mod, "solve_exact_corr_dp"),
        (ce_mod, "exact_corr_step_posterior"),
    ]
    saved = [(mod, attr, getattr(mod, attr)) for mod, attr in patches]
    try:
        for mod, attr in patches:
            setattr(mod, attr, _boom)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            b_small = NoisyAxialBeliefNet(d=64, ff=160, depth=1).eval().requires_grad_(False)
            tn_mod.train_dp_free_noisy_planner(b_small, seed=1, device=torch.device("cpu"), out_dir=td_p, pi_steps=1, rloo_steps=1)
            ub_small = un_mod.UnknownNoiseBeliefNet(d=64, ff=160, depth=1).eval().requires_grad_(False)
            un_mod.train_dp_free_unknown_planner(ub_small, seed=1, device=torch.device("cpu"), out_dir=td_p, pi_steps=1, rloo_steps=1)
            cb_small = cu_mod.CorrBankBeliefNet(d=64, ff=160, depth=1).eval().requires_grad_(False)
            cu_mod.train_dp_free_corr_planner(cb_small, seed=1, device=torch.device("cpu"), out_dir=td_p, pi_steps=1, rloo_steps=1)
            cs_mod.train_dp_free_corr_planner_v2(cb_small, seed=1, device=torch.device("cpu"), continuation_mode="selfplay3", loss_mode="bce_plus_rank", total_pi_steps=3, rloo_steps=1, n_candidates=2)
            # Stage 1 ExIt search + refresh + Track R0 RSI V2 runtime oracle traps!
            m_t, c_t, bk_t, _, _, ce_t, cn_t = cu_mod.sample_corr_bank_boards(1, 8, 8, torch.Generator().manual_seed(7), "uniform", 2, 0, False)
            ces_mod.search_corr_learned_belief_targets(cb_small, m_t[0], c_t[0], bk_t[0], ce_t[0], cn_t[0], (0,) * 8, (0,) * 8, 2, lookahead_depth=2)
            ce_mod.refresh_belief_outcome_only(cb_small, None, seed=1, gen_idx=1, steps=1, on_policy_frac=0.0)
            rsi2_mod.build_stratum_dataset(cb_small, 0, 2, torch.Generator().manual_seed(9), torch.device("cpu"))
    finally:
        for mod, attr, orig in saved:
            setattr(mod, attr, orig)

    # 3. Strictly parse & range-check ALL paired bootstrap 95% CIs across B5.2, B5.3, Confirm-128, B5.4, and B6.2!
    ci_checks = [
        (ROOT / "results" / "phase_b4_b5" / "b5_planning.csv", ("ci95_dpfree_vs_ig_pp", "ci95_dpfree_srch_vs_voi_srch_pp", "ci95_hybrid_vs_voi_srch_pp", "ci95_vleaf_vs_voi_leaf_pp")),
        (ROOT / "results" / "phase_b5_3_unknown" / "unknown_planning.csv", ("ci95_blind0_vs_naive0_pp", "ci95_blind0_vs_naive12_pp", "ci95_hyb_probed_vs_naive12_pp", "ci95_hyb_marg_vs_exact_marg12_pp", "ci95_hyb_marg_vs_split_ent12_pp", "ci95_hyb_marg_vs_wide12_pp")),
        (ROOT / "results" / "phase_b5_3_unknown" / "confirm_128.csv", ("ci95_hyb_marg_vs_exact_marg12_pp", "ci95_hyb_marg_vs_split_ent12_pp", "ci95_hyb_marg_vs_wide12_pp")),
        (ROOT / "results" / "phase_b5_4_correlated" / "corr_dev64.csv", ("ci95_neural0_vs_indep_pp", "ci95_neural0_vs_wide_pp", "ci95_crossed_neural0_vs_wide_pp", "ci95_neural0_vs_bankgrid0_pp", "ci95_neural0_vs_bankgrid12_pp", "ci95_crossed_neural0_vs_bankgrid12_pp", "ci95_seed_t_neural0_vs_bankgrid12_pp", "ci95_neural0_vs_bankgrid_dp_pp", "ci95_lb1_vs_bankgrid12_pp", "ci95_crossed_lb1_vs_bankgrid12_pp", "ci95_neural0_vs_oracle_srch_pp")),
        (ROOT / "results" / "phase_b5_4_correlated" / "corr_confirm128.csv", ("ci95_neural0_vs_indep_pp", "ci95_neural0_vs_wide_pp", "ci95_crossed_neural0_vs_wide_pp", "ci95_neural0_vs_bankgrid0_pp", "ci95_neural0_vs_bankgrid12_pp", "ci95_crossed_neural0_vs_bankgrid12_pp", "ci95_seed_t_neural0_vs_bankgrid12_pp", "ci95_neural0_vs_bankgrid_dp_pp", "ci95_lb1_vs_bankgrid12_pp", "ci95_crossed_lb1_vs_bankgrid12_pp", "ci95_neural0_vs_oracle_srch_pp")),
        (ROOT / "results" / "phase_b5_4_correlated" / "corr_confirm128_v2.csv", ("ci95_crossed_s3_vs_nn0_pp", "ci95_seed_t_s3_vs_nn0_pp", "ci95_crossed_s3_vs_bankgrid12_pp", "ci95_seed_t_s3_vs_bankgrid12_pp")),
        (ROOT / "results" / "phase_b5_4_belief4x" / "belief4x_lookahead_comparison.csv", ("ci95_crossed_lb3_4x_vs_1x_pp", "ci95_seed_t_lb3_4x_vs_1x_pp")),
        (ROOT / "results" / "phase_b5_4_belief4x" / "belief4x_planners_dev64.csv", ("ci95_crossed_vs_nn0_1x_pp", "ci95_seed_t_vs_nn0_1x_pp")),
        (ROOT / "results" / "phase_b5_4_exit" / "exit_dev64_ablations.csv", ("ci95_crossed_vs_gen0_pp", "ci95_seed_t_vs_gen0_pp")),
        (ROOT / "results" / "phase_b5_4_exit" / "exit_confirm128_v3.csv", ("ci95_crossed_exit_vs_gen0_pp", "ci95_seed_t_exit_vs_gen0_pp", "ci95_crossed_exit_vs_bg12_pp", "ci95_seed_t_exit_vs_bg12_pp")),
        (ROOT / "results" / "phase_b6_2_voc" / "voc_pareto.csv", ("ci95_vs_uniform_n1_pp", "ci95_vs_uniform_n2_pp", "ci95_vs_uniform_n3_pp")),
    ]
    n_cis = 0
    for csv_p, cols in ci_checks:
        assert csv_p.exists(), f"Missing CI file: {csv_p}"
        with csv_p.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert rows, f"Empty CSV: {csv_p}"
        for r in rows:
            for col in cols:
                assert col in r, f"Missing CI column '{col}' in {csv_p.name}"
                _validate_ci(r[col], f"{csv_p.name}:{r.get('suite')}:{col}")
                n_cis += 1
    return f"Static AST + runtime monkeypatch purity traps passed; {n_cis} numeric 95% CIs strictly validated."


# ---------------------------------------------------------------------------
# Gate 11: Active STOP/COMMIT, Value-Head Audit & Unknown-Reliability Invariants
# ---------------------------------------------------------------------------
def gate_11_stop_value_and_unknown_reliability() -> str:
    from src.unknown_noise import exact_unknown_posterior_batch, sample_unknown_noise_boards

    # 1. Active STOP/COMMIT at lam=0.12 + zero spurious bleed at lam=0.0
    p_b5 = ROOT / "results" / "phase_b4_b5" / "b5_planning.csv"
    with p_b5.open(encoding="utf-8") as f:
        b5_by = {r["suite"]: r for r in csv.DictReader(f)}
    assert "8x8_hetero_stop12" in b5_by, "Missing active early-stop suite 8x8_hetero_stop12 (lam=0.12)!"
    st12 = b5_by["8x8_hetero_stop12"]
    assert float(st12["exact_dp_cost"]) < 3.6, f"Exact DP did not stop early at lam=0.12: cost={st12['exact_dp_cost']}"
    assert float(st12["exact_dp_early_stop_rate"]) > 0.25, f"Low Exact DP early stop at lam=0.12: {st12['exact_dp_early_stop_rate']}"
    assert float(st12["dp_free_early_stop_rate"]) > 0.15, f"DP-Free failed to stop at lam=0.12: {st12['dp_free_early_stop_rate']}"
    assert float(b5_by["8x8_hetero"]["dp_free_early_stop_rate"]) < 0.05, (
        f"Spurious lam=0 early stop bleed on 8x8_hetero: {b5_by['8x8_hetero']['dp_free_early_stop_rate']}"
    )

    # 2. Value-head accuracy audit CSV present & finite
    p_vh = ROOT / "results" / "phase_b4_b5" / "value_head_metrics.csv"
    assert p_vh.exists(), f"Missing {p_vh}"
    with p_vh.open(encoding="utf-8") as f:
        vh_rows = list(csv.DictReader(f))
    assert len(vh_rows) >= 8 and all(math.isfinite(float(r["mae"])) for r in vh_rows)

    # 3. Live Phase B5.3 unknown-reliability self-contradiction invariant: (n0=1,n1=1) drops trust 0.50 -> <0.10
    rng = torch.Generator().manual_seed(5301)
    m, _, _, _, ce, cn = sample_unknown_noise_boards(4, 6, 6, rng, "mixed", k_cal=0)
    n0 = torch.zeros((4, 6), dtype=torch.long); n1 = torch.zeros((4, 6), dtype=torch.long)
    n0[:, 0] = 1; n1[:, 0] = 1
    _, _, tr11 = exact_unknown_posterior_batch(m, n0, n1, ce, cn)
    assert float(tr11[:, 0].max().item()) < 0.10, f"Contradiction failed to drop trust: {tr11[:, 0]}"

    # 4. Verify committed Phase B5.3 CSVs (N=64, locked N=128 confirmation, & causal cross-row audit!)
    for p_up, min_nb in (
        (ROOT / "results" / "phase_b5_3_unknown" / "unknown_planning.csv", 64),
        (ROOT / "results" / "phase_b5_3_unknown" / "confirm_128.csv", 128),
    ):
        assert p_up.exists(), f"Missing {p_up}"
        with p_up.open(encoding="utf-8") as f:
            up_rows = list(csv.DictReader(f))
        assert len(up_rows) == 4
        for r in up_rows:
            assert int(r["n_boards"]) >= min_nb and int(r["exact_dp_n_boards"]) == int(r["n_boards"]), f"DP parity failure in {p_up.name}:{r['suite']}"

    p_cr = ROOT / "results" / "phase_b5_3_unknown" / "cross_row_trust_audit.csv"
    assert p_cr.exists(), f"Missing {p_cr}"
    with p_cr.open(encoding="utf-8") as f:
        cr_rows = list(csv.DictReader(f))
    _check_unique_keys(cr_rows, ("regime", "seed"), "cross_row_trust_audit.csv")
    regimes_seen = {r["regime"] for r in cr_rows}
    assert {"stress_7obs_extrap", "budget_valid_3of4"}.issubset(regimes_seen), f"Missing dual cross-row regimes: {regimes_seen}"
    bv_rows = [r for r in cr_rows if r["regime"] == "budget_valid_3of4"]
    st_rows = [r for r in cr_rows if r["regime"] == "stress_7obs_extrap"]
    assert len(bv_rows) >= 8 and len(st_rows) >= 8, f"Expected >=8 seeds per cross-row regime, got bv={len(bv_rows)}, st={len(st_rows)}"
    for r in cr_rows:
        assert float(r["delta_one_row_max_abs"]) < 1e-6, f"One-row Bayes leaked cross-row info: {r}"
        assert float(r["delta_exact_cond"]) > 0.10, f"Weak exact trust shift: {r}"
        assert "delta_row0_reprobe_rate_cond" in r and "any_action_change_rate_cond" in r
    for r in bv_rows:
        assert r["budget_valid"] == "True" and int(r["budget_spent"]) == 3 and int(r["budget_remaining"]) == 1
        assert int(r["n_boards"]) == 2048 and int(r["n_informative_shift"]) > 500
    for r in st_rows:
        assert r["budget_valid"] == "False" and int(r["budget_spent"]) == 7

    # 5. Verify Phase B5.3 VOI-flatness audit & Phase B5.4 zero-observation causal cross-row audit!
    p_vf = ROOT / "results" / "phase_b5_3_unknown" / "voi_flatness_audit.csv"
    assert p_vf.exists(), f"Missing {p_vf}"
    p_b54_cr = ROOT / "results" / "phase_b5_4_correlated" / "corr_zero_obs_cross_row.csv"
    assert p_b54_cr.exists(), f"Missing {p_b54_cr}"
    with p_b54_cr.open(encoding="utf-8") as f:
        b54_cr = list(csv.DictReader(f))
    assert len(b54_cr) == 5, f"Expected 5 seeds in corr_zero_obs_cross_row.csv, got {len(b54_cr)}"
    _check_unique_keys(b54_cr, ("seed",), "corr_zero_obs_cross_row.csv")
    for r in b54_cr:
        assert r["budget_valid"] == "True" and int(r["budget_spent"]) == 3 and int(r["budget_remaining"]) == 2
        assert float(r["delta_one_row_max_abs"]) < 1e-6
        assert float(r["delta_probe_mean"]) > 0.05 and float(r["delta_pick_target_bank"]) > 0.50
        assert abs((float(r["exact_trust_corrob"]) - float(r["exact_trust_contra"])) - float(r["delta_exact_mean"])) <= 0.00055
        assert abs((float(r["probe_trust_corrob"]) - float(r["probe_trust_contra"])) - float(r["delta_probe_mean"])) <= 0.00055
        assert abs((float(r["pick_target_bank_corrob"]) - float(r["pick_target_bank_contra"])) - float(r["delta_pick_target_bank"])) <= 0.00055

    p_dec = ROOT / "results" / "phase_b5_4_correlated" / "corr_dp_decomposition.csv"
    p_ref = ROOT / "results" / "phase_b5_4_correlated" / "corr_probe_refit_audit.csv"
    assert p_dec.exists() and p_ref.exists(), "Missing corr_dp_decomposition.csv or corr_probe_refit_audit.csv"
    with p_dec.open(encoding="utf-8") as f:
        dec_rows = list(csv.DictReader(f))
    _check_unique_keys(dec_rows, ("seed",), "corr_dp_decomposition.csv")
    assert {r["seed"] for r in dec_rows} == {"11", "22", "33", "44", "55"}
    for dr in dec_rows:
        assert abs((float(dr["exact_dp_ret"]) - float(dr["dp_act_nn_commit_ret"])) * 100.0 - float(dr["dp_traj_terminal_belief_gap_pp"])) <= 0.0051
        assert abs((float(dr["nn_act_exact_commit_ret"]) - float(dr["nn0_ret"])) * 100.0 - float(dr["nn_traj_terminal_belief_gap_pp"])) <= 0.0051
        assert abs((float(dr["exact_dp_ret"]) - float(dr["nn_act_exact_commit_ret"])) * 100.0 - float(dr["pure_planner_action_gap_pp"])) <= 0.0051
    with p_ref.open(encoding="utf-8") as f:
        ref_rows = list(csv.DictReader(f))
    _check_unique_keys(ref_rows, ("seed", "probe_type", "probe_seed"), "corr_probe_refit_audit.csv")
    assert len(ref_rows) == 6
    for rr in ref_rows:
        assert abs((float(rr["probe_trust_corrob"]) - float(rr["probe_trust_contra"])) - float(rr["delta_probe_mean"])) <= 0.00055

    for req_name in (
        "corr_telescoping_and_drift.csv",
        "corr_target_ceilings.csv",
        "corr_fitted_and_lb_baselines.csv",
        "corr_stage2_dev64_ablations.csv",
        "corr_stage3_dev64_2x2.csv",
        "corr_confirm128_v2.csv",
        "corr_counterfactual_boards.json",
    ):
        p_req = ROOT / "results" / "phase_b5_4_correlated" / req_name
        assert p_req.exists() and p_req.stat().st_size > 0, f"Missing Stage 1-3 audit artifact: {p_req}"
    with (ROOT / "results" / "phase_b5_4_correlated" / "corr_telescoping_and_drift.csv").open(encoding="utf-8") as f:
        for tr in csv.DictReader(f):
            s_parts = sum(float(tr[f"loss_dec{k}_pp"]) for k in range(1, 6)) + float(tr["loss_final_guess_pp"])
            assert abs(s_parts - float(tr["total_gap_pp"])) <= 0.0055, f"Telescoping mismatch in Gate 11: {tr}"

    # 6. Verify Stage 0 determinism audit, Stage 1 ExIt artifacts & Track R0 Bounded RSI V2 controls!
    p_det = ROOT / "results" / "phase_b5_4_belief4x" / "seed11_determinism_audit.json"
    assert p_det.exists(), "Missing Stage 0 seed11_determinism_audit.json"
    det = json.loads(p_det.read_text(encoding="utf-8"))
    assert det["run_a_vs_run_b_same_backend_t1"]["bit_identical"] is True
    assert det["run_t4_vs_shipped_1x"]["bit_identical"] is True

    for req_ex in (
        "exit_dev64_search_diagnostics.json",
        "exit_dev64_ablations.csv",
        "exit_dev64_ledger.json",
        "exit_confirm128_v3.csv",
        "exit_confirm128_v3_boards.json",
    ):
        p_ex = ROOT / "results" / "phase_b5_4_exit" / req_ex
        assert p_ex.exists() and p_ex.stat().st_size > 0, f"Missing Stage 1 ExIt artifact: {p_ex}"

    from src.rsi_v2 import RoundRobinBankSampler, run_toy_rsi_controls
    toys = run_toy_rsi_controls()
    assert toys["null_ordinary_improvement"]["delta_rsi_pp"] == 0.0
    assert toys["positive_recursive_improvement"]["delta_rsi_pp"] == 6.25
    rr = RoundRobinBankSampler(4, 2)
    assert len({rr.next_pair(i) for i in range(8)}) == 8

    return (
        f"Active STOP verified (lam=0.12 DP cost {st12['exact_dp_cost']}, lam=0 ES {float(b5_by['8x8_hetero']['dp_free_early_stop_rate'])*100:.1f}%); "
        f"B5.3/B5.4 audits, Stage 0 determinism, Stage 1 ExIt & Track R0 RSI V2 controls OK."
    )


# ---------------------------------------------------------------------------
# Gate 12: Strict Per-Step Caps, Required Deadline Rows & Honest VoC Accounting
# ---------------------------------------------------------------------------
def gate_12_per_step_caps_deadline_and_voc() -> str:
    # 1. Verify b3_anytime.csv EXPLICITLY contains required 0.5ms and 1.5ms rows + both planner & whole-call timers!
    with (ROOT / "results" / "phase_b2_b3" / "b3_anytime.csv").open(encoding="utf-8") as f:
        any_rows = list(csv.DictReader(f))
    _check_unique_keys(any_rows, ("board", "budget", "limit_type", "limit_val", "method"), "b3_anytime.csv")
    seen_tlims: set[float] = set()
    for r in any_rows:
        assert "whole_call_strict_feasible_rate" in r and "whole_call_p95_ms" in r, "Missing whole-call timer columns in b3_anytime.csv"
        assert 0.0 <= float(r["strict_feasible_rate"]) <= 1.0
        assert 0.0 <= float(r["whole_call_strict_feasible_rate"]) <= 1.0
        if r["board"] == "32x32" and r["budget"] == "4" and r["limit_type"] == "time_ms" and r["method"] == "bnb_ub_peeling":
            lv = float(r["limit_val"])
            if lv in (0.5, 1.5):
                seen_tlims.add(lv)
                assert float(r["strict_feasible_rate"]) >= 0.90, f"Low planner-only strict deadline feasibility: {r}"
    assert seen_tlims == {0.5, 1.5}, f"Missing required 32x32 b=4 bnb_ub_peeling deadline rows: saw {seen_tlims}, expected {{0.5, 1.5}}"

    # 2. Verify belief_metrics.csv has real train_sec > 0 and temperature-scaled ECE
    with (ROOT / "results" / "phase_b4_b5" / "belief_metrics.csv").open(encoding="utf-8") as f:
        b_rows = list(csv.DictReader(f))
    assert len(b_rows) == 12
    for r in b_rows:
        assert float(r["train_sec"]) > 0.0, f"Stale 0.0 train_sec in belief_metrics.csv: {r}"
        assert "ece_temp_scaled" in r and "temp_star" in r

    # 3. Verify strict per-step node caps across B5.2, B6.1 (including 2-tier!), B5.3 (N=64 & N=128), and B6.2 VoC
    with (ROOT / "results" / "phase_b4_b5" / "b5_planning.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            assert int(r["dp_free_search_n12_max_step_nodes"]) <= int(r["per_step_node_cap"])

    with (ROOT / "results" / "phase_b4_b5" / "b6_adaptive_compute.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            assert int(r["max_step_nodes_observed"]) <= int(r["per_step_node_cap"]), f"B6.1 cap violation: {r}"

    for p_u in (ROOT / "results" / "phase_b5_3_unknown" / "unknown_planning.csv", ROOT / "results" / "phase_b5_3_unknown" / "confirm_128.csv"):
        with p_u.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                cap = int(r["per_step_node_cap"])
                assert int(r["hybrid_blind_probed_srch12_max_step_nodes"]) <= cap
                assert int(r["hybrid_blind_marg_srch12_max_step_nodes"]) <= cap

    p_voc = ROOT / "results" / "phase_b6_2_voc" / "voc_pareto.csv"
    p_vp = ROOT / "results" / "phase_b6_2_voc" / "voc_predictor_metrics.csv"
    assert p_voc.exists() and p_vp.exists(), "Missing Phase B6.2 VoC CSVs!"
    with p_voc.open(encoding="utf-8") as f:
        voc_rows = list(csv.DictReader(f))
    modes = {r["mode"] for r in voc_rows}
    for req in ("uniform", "heuristic_0_6", "voc_0_6", "voc_1_6", "oracle_0_6"):
        assert req in modes, f"Missing B6.2 mode '{req}' in voc_pareto.csv!"
    oracle_seen = 0
    for r in voc_rows:
        assert int(r["max_step_nodes_observed"]) <= int(r["per_step_node_cap"]), f"B6.2 VoC cap violation: {r}"
        sel_nd = float(r["mean_episode_search_nodes"])
        att_nd = float(r["mean_episode_attempted_nodes"])
        assert att_nd + 1e-6 >= sel_nd, f"Attempted nodes < selected nodes in {r}"
        assert float(r["mean_nn_calls"]) > 0.0
        if r["mode"] == "oracle_0_6":
            oracle_seen += 1
            assert att_nd > sel_nd + 5.0, f"Hindsight oracle must disclose rejected search work: sel={sel_nd}, att={att_nd}"
    assert oracle_seen == 2, f"Expected 2 oracle rows (8x8 & 12x12), saw {oracle_seen}"
    return "0 per-step node violations; required 0.5/1.5ms planner+whole-call timer rows present; honest oracle attempted-node accounting verified."


def run_all_gates(write_report: bool = True) -> list[GateResult]:
    gates = [
        ("G1", "Sampler & Regime Coverage Fuzzing", gate_1_sampler_coverage),
        ("G2", "Holdout Disjointness & Leakage Guard", gate_2_holdout_disjointness),
        ("G3", "Equal-Board Evaluation Denominator Parity", gate_3_equal_board_parity),
        ("G4", "Strongest Classical Baselines Present", gate_4_strongest_baselines),
        ("G5", "Strict Node & Zero-Slack Wall-Clock Budgets", gate_5_strict_budgets),
        ("G6", "Adversarial Mathematical Counterexample Fuzzer", gate_6_adversarial_counterexamples),
        ("G7", "Architecture Equivariance & Memory Scaling", gate_7_architecture_invariants),
        ("G8", "RNG Decoupling & Checkpoint Determinism", gate_8_rng_and_checkpoints),
        ("G9", "README-to-Artifact Traceability & Overclaim Guard", gate_9_readme_traceability),
        ("G10", "Static DP-Free Purity & Paired Bootstrap CIs", gate_10_dp_free_purity_and_cis),
        ("G11", "Active STOP, Value-Head & Unknown-Eps Invariants", gate_11_stop_value_and_unknown_reliability),
        ("G12", "Per-Step Caps, Strict Deadlines & B6.2 VoC Audit", gate_12_per_step_caps_deadline_and_voc),
    ]
    results = [_run_gate(gid, title, fn) for gid, title, fn in gates]
    if write_report:
        out_p = ROOT / "results" / "audit_report.json"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            json.dumps(
                {
                    "all_passed": all(r.passed for r in results),
                    "passed_count": sum(1 for r in results if r.passed),
                    "total_gates": len(results),
                    "gates": [asdict(r) for r in results],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return results


def main() -> int:
    results = run_all_gates(write_report=True)
    print("\n================ TINY-SCIENTIST PRE-RELEASE ADVERSARIAL AUDIT ================")
    for r in results:
        tag = "PASS" if r.passed else "FAIL"
        print(f"[{tag}] {r.gate_id:3s} | {r.title:48s} ({r.elapsed_sec:4.2f}s) -> {r.details}")
    n_pass = sum(1 for r in results if r.passed)
    print(f"==============================================================================")
    print(f"AUDIT VERDICT: {n_pass}/{len(results)} GATES PASSED")
    return 0 if n_pass == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
