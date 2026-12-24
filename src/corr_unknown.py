"""Phase B5.4: Correlated Multi-Sensor Bank Reliability (Zero-Input-Epsilon Amortized Belief & Planning, Exact Bank-Swap Symmetry).

Hidden latent hardware fault structure:
  - Sensor rows are partitioned into K >= 2 symmetric banks (bank_r in {0, ..., K-1}).
  - Exactly one latent bank z ~ Uniform({0..K-1}) is clean (eps = 0.02); all other banks are noisy (eps = 0.45).
  - The neural agent receives ZERO epsilon values, ZERO epsilon labels, ZERO bank-cleanliness labels,
    and ZERO raw bank_id integers — ONLY the symmetric binary relation `same_bank[r, r'] = (bank[r] == bank[r'])`,
    making both `CorrBankBeliefNet` and `CorrBankPlanner` equivariant to row/col permutations (`allclose < 1e-5`
    due to FP32 summation order) AND bit-exact invariant to arbitrary bank-label permutations (`torch.equal`,
    including zero-shot transfer from K=2 to unseen K=3 banks!).
  - Terminology note: Because neural models are trained on rollouts drawn from the {0.02, 0.45} 1-clean-bank
    data-generating distribution, they learn that prior *implicitly* in their weights; they are therefore described
    as "zero-input-eps / amortized (implicit-prior)" rather than "prior-free".

Compares on 100% equal boards with 100% Exact Joint Correlated DP parity:
  1. `naive_fixed_eps_voi_eig_srch12`     : Fixed marginal eps_bar + VOI+EIG_tie search (n=12)
  2. `indep_marg_voi_eig_srch12`          : Independent-row classical (bimodal prior + VOI+EIG_tie, k=3, n=12)
  3. `indep_marg_wide_voi_eig_srch12`     : Wide independent-row classical (k=R, n=12)
  4. `bankgrid_0search`                   : Bank-grouped classical (flat Uniform(0,0.5) per bank, 0 rate knowledge, 0 search)
  5. `bankgrid_voi_eig_srch12`            : Bank-grouped classical + VOI+EIG_tie search (k=3, n=12)
  6. `bankgrid_dp`                        : Bank-grouped classical + full exact DP under flat Uniform(0,0.5) per-bank belief
  7. `dp_free_corr_0search`               : Pure neural amortized policy (0 search, 0 DP, 0 exact Bayes, 0 eps inputs)
  8. `learned_belief_1step`               : 1-step VOI+EIG over frozen CorrBankBeliefNet (0 DP, 0 exact Bayes, 0 eps inputs)
  9. `oracle_prior_corr_voi_eig_srch12`   : Oracle-prior correlated Bayes + VOI+EIG_tie search (k=3, n=12)
 10. `exact_joint_corr_dp`                : Exact Joint Correlated DP ceiling over (n0, n1, b) states (100% of boards)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from src.envs import device_for
from src.models import TransformerBlock
from src.train_planner import rloo_advantages
from src.noisy_envs import _bayesian_step_posterior, expected_calibration_error
from src.unknown_noise import (
    EPS_HI,
    EPS_LO,
    EPS_MEAN,
    _row_p_clean_scalar,
    exact_unknown_step_posterior,
    one_row_bayes_trust_batch,
    paired_bootstrap_ci,
    roc_auc_binary,
    unknown_prob_search_choose_action,
    write_csv,
)
from src.verify_paired_results import crossed_seed_board_bootstrap_ci

ROOT = Path(__file__).resolve().parent.parent


def _pct95(xs: list[float]) -> float:
    s = sorted(xs)
    return s[min(len(s) - 1, int(0.95 * len(s)))]


def _fmt_ci(lo: float, hi: float) -> str:
    return f"[{lo * 100:+.2f}, {hi * 100:+.2f}]"


# Exact two-sided 95% Student-t critical values by degrees of freedom df = K - 1
_T_CRIT_95 = {
    1: 12.7062047364,
    2: 4.3026527299,
    3: 3.1824463053,
    4: 2.7764451052,
    5: 2.5705818366,
    6: 2.4469118488,
    7: 2.3646242510,
    8: 2.3060041350,
    9: 2.2621571627,
    10: 2.2281388520,
}


def seed_level_paired_t_ci(per_seed_scores: list[list[float]], baseline_scores: list[float]) -> tuple[float, float, float]:
    """Exact seed-level paired Student-t 95% CI over K seed means (df = K - 1, in fraction units)."""
    k = len(per_seed_scores)
    assert k >= 2, "Need >= 2 seeds for seed-level t interval"
    b_mean = statistics.mean(baseline_scores)
    diffs = [statistics.mean(arr) - b_mean for arr in per_seed_scores]
    mean_d = statistics.mean(diffs)
    sd_d = statistics.stdev(diffs)
    t_crit = _T_CRIT_95.get(k - 1, 1.96)
    hw = t_crit * sd_d / math.sqrt(k)
    return mean_d, mean_d - hw, mean_d + hw


BANKGRID_EPS = tuple((i + 0.5) * 0.02 for i in range(25))
BANKGRID_PS = tuple((1.0 - e) ** 2 + e ** 2 for e in BANKGRID_EPS)


def _build_bankgrid_table(
    banks: list[int], cal_eq: list[int], cal_neq: list[int], n_banks: int, max_b: int
) -> list[list[list[float]]]:
    """Precompute exact 25-point midpoint quadrature factors for flat Uniform(0, 0.5) per bank (0 rate knowledge!).

    Matches direct 25-point quadrature (Sonnet 5.6 `bank_reference.py`) to machine epsilon (<1e-16)
    while giving 25x faster inner-node lookups for realistic classical CPU timing parity.
    """
    cal_w = [[1.0] * 25 for _ in range(n_banks)]
    for r, (eq, neq) in enumerate(zip(cal_eq, cal_neq)):
        if eq + neq == 0:
            continue
        b = banks[r]
        for g in range(25):
            ps = BANKGRID_PS[g]
            cal_w[b][g] *= (ps ** eq) * ((1.0 - ps) ** neq)
    table = [[[0.0] * (max_b + 1) for _ in range(max_b + 1)] for _ in range(n_banks)]
    for b in range(n_banks):
        cw = cal_w[b]
        for w in range(max_b + 1):
            for v in range(max_b + 1 - w):
                s = 0.0
                for g in range(25):
                    e = BANKGRID_EPS[g]
                    s += cw[g] * (e ** w) * ((1.0 - e) ** v)
                table[b][w][v] = s / 25.0
    return table


def evaluate_bankgrid_on_corr(
    m: torch.Tensor,
    cost: torch.Tensor,
    bank: torch.Tensor,
    cal_eq: torch.Tensor,
    cal_neq: torch.Tensor,
    budget: int,
    mode: str = "s12",
    n_banks: int = 2,
    max_nodes: int = 12,
    branch_k: int = 3,
) -> dict[str, float]:
    """Evaluate bank-grouped unknown-rate Bayesian quadrature (`bankgrid`) under TRUE correlated physics.

    Knows `same_bank` grouping; places an independent flat Uniform(0, 0.5) prior on each bank's flip rate
    (ZERO knowledge of `{0.02, 0.45}` and ZERO cross-bank mutual-exclusivity assumption).
    Modes:
      - `0search`: 1-step VOI+EIG_tie greedy under bankgrid posterior
      - `s12`: strictly node-budgeted (`<= max_nodes`) depth-3 VOI+EIG_tie search under bankgrid posterior
      - `dp`: full exact DP over `(n0, n1, b)` under bankgrid posterior, evaluated on true correlated physics
    """
    m_rows = m.tolist()
    n_rows, n_cols = len(m_rows), len(m_rows[0])
    costs = [int(c) for c in cost.tolist()]
    banks = [int(b) for b in bank.tolist()]
    ceq = [int(x) for x in cal_eq.tolist()]
    cneq = [int(x) for x in cal_neq.tolist()]
    jp0 = init_corr_joint_p(n_cols, banks, ceq, cneq, n_banks)

    t_setup0 = time.perf_counter()
    tbl = _build_bankgrid_table(banks, ceq, cneq, n_banks, budget)
    b_rows = [[r for r in range(n_rows) if banks[r] == b] for b in range(n_banks)]
    setup_ms = (time.perf_counter() - t_setup0) * 1000.0

    post_cache: dict[tuple[tuple[int, ...], tuple[int, ...]], tuple[list[float], float]] = {}

    def get_bg(n0_t: tuple[int, ...], n1_t: tuple[int, ...]) -> tuple[list[float], float]:
        ck = (n0_t, n1_t)
        hit = post_cache.get(ck)
        if hit is not None:
            return hit
        unnorm = [1.0] * n_cols
        for h in range(n_cols):
            prod_b = 1.0
            for b in range(n_banks):
                w = 0
                v = 0
                for r in b_rows[b]:
                    if m_rows[r][h] == 1:
                        v += n1_t[r]
                        w += n0_t[r]
                    else:
                        v += n0_t[r]
                        w += n1_t[r]
                prod_b *= tbl[b][w][v]
            unnorm[h] = prod_b
        tot = sum(unnorm)
        p = [x / tot for x in unnorm] if tot > 1e-300 else [1.0 / n_cols] * n_cols
        hit = (p, tot)
        post_cache[ck] = hit
        return hit

    z = tuple([0] * n_rows)

    if mode == "dp":
        t0 = time.perf_counter()
        dp_memo: dict[tuple[tuple[int, ...], tuple[int, ...], int], float] = {}
        pol: dict[tuple[tuple[int, ...], tuple[int, ...], int], int] = {}

        def solve_bg(n0_t: tuple[int, ...], n1_t: tuple[int, ...], b: int) -> float:
            ck = (n0_t, n1_t, b)
            hit = dp_memo.get(ck)
            if hit is not None:
                return hit
            p, _ = get_bg(n0_t, n1_t)
            best = max(p)
            best_a = -1
            if b > 0:
                for r in range(n_rows):
                    cr = costs[r]
                    if cr > b:
                        continue
                    n1_n = n1_t[:r] + (n1_t[r] + 1,) + n1_t[r + 1 :]
                    n0_n = n0_t[:r] + (n0_t[r] + 1,) + n0_t[r + 1 :]
                    _, m1 = get_bg(n0_t, n1_n)
                    _, m0 = get_bg(n0_n, n1_t)
                    q1 = m1 / max(m1 + m0, 1e-300)
                    v = q1 * solve_bg(n0_t, n1_n, b - cr) + (1.0 - q1) * solve_bg(n0_n, n1_t, b - cr)
                    if v > best + 1e-12:
                        best = v
                        best_a = r
            dp_memo[ck] = best
            pol[ck] = best_a
            return best

        solve_bg(z, z, budget)
        wall_ms = setup_ms + (time.perf_counter() - t0) * 1000.0

        def eval_true_dp(n0_t: tuple[int, ...], n1_t: tuple[int, ...], b: int, jp: list[float]) -> float:
            act = pol[(n0_t, n1_t, b)]
            if act < 0:
                p_bg, _ = get_bg(n0_t, n1_t)
                pred = max(range(n_cols), key=lambda h: p_bg[h])
                return _col_marg_from_joint(jp, n_cols, n_banks)[pred]
            q1t, jp1, jp0_n = exact_corr_step_posterior(jp, m_rows[act], banks[act], n_banks)
            nb = b - costs[act]
            return q1t * eval_true_dp(n0_t, n1_t[:act] + (n1_t[act] + 1,) + n1_t[act + 1 :], nb, jp1) + (
                1.0 - q1t
            ) * eval_true_dp(n0_t[:act] + (n0_t[act] + 1,) + n0_t[act + 1 :], n1_t, nb, jp0_n)

        return {
            "expected_return": eval_true_dp(z, z, budget, jp0),
            "mean_episode_nodes": float(len(dp_memo)),
            "max_step_nodes_observed": float(len(dp_memo)),
            "expected_latency_ms": wall_ms,
        }

    eff_max_nodes = 0 if mode == "0search" else max_nodes
    eff_k = branch_k

    def step_bg(n0_t: tuple[int, ...], n1_t: tuple[int, ...], r: int) -> tuple[float, list[float], list[float]]:
        p1, m1 = get_bg(n0_t, n1_t[:r] + (n1_t[r] + 1,) + n1_t[r + 1 :])
        p0, m0 = get_bg(n0_t[:r] + (n0_t[r] + 1,) + n0_t[r + 1 :], n1_t)
        return m1 / max(m1 + m0, 1e-300), p1, p0

    def search_bg(n0_t: tuple[int, ...], n1_t: tuple[int, ...], b_cur: int) -> tuple[int, int, float]:
        t0 = time.perf_counter()
        leg = [r for r in range(n_rows) if costs[r] <= b_cur]
        if not leg or b_cur <= 0:
            return -1, 0, 0.0

        def rank_cands(cn0: tuple[int, ...], cn1: tuple[int, ...], lrows: list[int]):
            cur_p, _ = get_bg(cn0, cn1)
            mp = max(cur_p)
            hc = -sum(x * math.log(x) for x in cur_p if x > 1e-12)
            sc = []
            for r in lrows:
                q1, p1, p0 = step_bg(cn0, cn1, r)
                voi = (q1 * max(p1) + (1.0 - q1) * max(p0) - mp) / costs[r]
                h1 = -sum(x * math.log(x) for x in p1 if x > 1e-12)
                h0 = -sum(x * math.log(x) for x in p0 if x > 1e-12)
                eig = (hc - (q1 * h1 + (1.0 - q1) * h0)) / (math.log(2.0) * costs[r])
                sc.append(((round(voi, 9), eig), r, q1))
            sc.sort(key=lambda x: x[0], reverse=True)
            return sc

        def leaf_v(cn0: tuple[int, ...], cn1: tuple[int, ...], bc: int) -> float:
            best = max(get_bg(cn0, cn1)[0])
            if bc <= 0:
                return best
            for r in range(n_rows):
                if costs[r] > bc:
                    continue
                q1, p1, p0 = step_bg(cn0, cn1, r)
                v = q1 * max(p1) + (1.0 - q1) * max(p0)
                if v > best:
                    best = v
            return best

        used = 0

        def dfs(cn0: tuple[int, ...], cn1: tuple[int, ...], bc: int, depth: int) -> float:
            nonlocal used
            if bc <= 0 or depth <= 0 or used >= eff_max_nodes:
                return leaf_v(cn0, cn1, bc)
            lr = [r for r in range(n_rows) if costs[r] <= bc]
            if not lr:
                return max(get_bg(cn0, cn1)[0])
            used += 1
            best = max(get_bg(cn0, cn1)[0])
            for _, r, q1 in rank_cands(cn0, cn1, lr)[:eff_k]:
                nb = bc - costs[r]
                v = (
                    q1 * dfs(cn0, cn1[:r] + (cn1[r] + 1,) + cn1[r + 1 :], nb, depth - 1)
                    + (1.0 - q1) * dfs(cn0[:r] + (cn0[r] + 1,) + cn0[r + 1 :], cn1, nb, depth - 1)
                )
                if v > best:
                    best = v
            return best

        rc = rank_cands(n0_t, n1_t, leg)
        if eff_max_nodes <= 0:
            return rc[0][1], 0, (time.perf_counter() - t0) * 1000.0
        used += 1
        ba, bv = rc[0][1], max(get_bg(n0_t, n1_t)[0])
        for _, r, q1 in rc[:eff_k]:
            nb = b_cur - costs[r]
            v = (
                q1 * dfs(n0_t, n1_t[:r] + (n1_t[r] + 1,) + n1_t[r + 1 :], nb, 2)
                + (1.0 - q1) * dfs(n0_t[:r] + (n0_t[r] + 1,) + n0_t[r + 1 :], n1_t, nb, 2)
            )
            if v > bv + 1e-12:
                bv, ba = v, r
        assert used <= eff_max_nodes
        return ba, used, (time.perf_counter() - t0) * 1000.0

    dec_cache: dict[tuple[tuple[int, ...], tuple[int, ...], int], tuple[int, int, float]] = {}
    max_step_nd = 0

    def rec(n0_t: tuple[int, ...], n1_t: tuple[int, ...], b: int, true_jp: list[float]):
        nonlocal max_step_nd
        ck = (n0_t, n1_t, b)
        hit = dec_cache.get(ck)
        if hit is None:
            hit = search_bg(n0_t, n1_t, b)
            if hit[1] > max_step_nd:
                max_step_nd = hit[1]
            dec_cache[ck] = hit
        act, nd, ms = hit
        if act < 0:
            p_bg, _ = get_bg(n0_t, n1_t)
            pred = max(range(n_cols), key=lambda h: p_bg[h])
            return _col_marg_from_joint(true_jp, n_cols, n_banks)[pred], float(nd), ms
        q1t, jp1, jp0_n = exact_corr_step_posterior(true_jp, m_rows[act], banks[act], n_banks)
        nb = b - costs[act]
        r1, nd1, ms1 = rec(n0_t, n1_t[:act] + (n1_t[act] + 1,) + n1_t[act + 1 :], nb, jp1)
        r0, nd0, ms0 = rec(n0_t[:act] + (n0_t[act] + 1,) + n0_t[act + 1 :], n1_t, nb, jp0_n)
        return q1t * r1 + (1.0 - q1t) * r0, float(nd) + q1t * nd1 + (1.0 - q1t) * nd0, ms + q1t * ms1 + (1.0 - q1t) * ms0

    ret, ep_nd, exp_ms = rec(z, z, budget, jp0)
    return {
        "expected_return": ret,
        "mean_episode_nodes": ep_nd,
        "max_step_nodes_observed": float(max_step_nd),
        "expected_latency_ms": setup_ms + exp_ms,
    }


def _corr_boards_digest(
    m: torch.Tensor, cost: torch.Tensor, bank: torch.Tensor, cal_eq: torch.Tensor, cal_neq: torch.Tensor
) -> str:
    payload = json.dumps(
        [m.tolist(), cost.tolist(), bank.tolist(), cal_eq.tolist(), cal_neq.tolist()],
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def sample_corr_bank_boards(
    n: int,
    n_rows: int,
    n_cols: int,
    rng: torch.Generator,
    cost_regime: str = "mixed",
    n_banks: int = 2,
    k_cal_single: int = 0,
    cost_coupled: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample correlated-bank unknown-reliability boards `(m, cost, bank, z_clean, true_eps, cal_eq, cal_neq)`.

    When `k_cal_single > 0`, calibrates ONLY ONE uniformly chosen row with `k_cal_single` unlabeled pairs,
    preserving exact bank-label swap symmetry.
    """
    assert n_rows % n_banks == 0, f"n_rows={n_rows} must be divisible by n_banks={n_banks}"
    m = torch.randint(0, 2, (n, n_rows, n_cols), generator=rng, dtype=torch.long)
    for i in range(n):
        for r in range(n_rows):
            s = int(m[i, r].sum().item())
            if s == 0:
                m[i, r, int(torch.randint(n_cols, (1,), generator=rng).item())] = 1
            elif s == n_cols:
                m[i, r, int(torch.randint(n_cols, (1,), generator=rng).item())] = 0

    cost = torch.ones((n, n_rows), dtype=torch.long)
    if cost_regime == "mixed":
        half = n_rows // 2
        for i in range(n):
            perm = torch.randperm(n_rows, generator=rng)
            cost[i, perm[half:]] = 2

    if cost_coupled:
        assert n_banks == 2 and cost_regime == "mixed"
        bank = (cost == 2).long()
    else:
        bank = torch.zeros((n, n_rows), dtype=torch.long)
        per_b = n_rows // n_banks
        for i in range(n):
            perm = torch.randperm(n_rows, generator=rng)
            for b_id in range(n_banks):
                bank[i, perm[b_id * per_b : (b_id + 1) * per_b]] = b_id

    z_clean = torch.randint(0, n_banks, (n,), generator=rng, dtype=torch.long)
    is_clean = bank == z_clean[:, None]
    true_eps = torch.where(
        is_clean,
        torch.full((n, n_rows), EPS_LO, dtype=torch.float32),
        torch.full((n, n_rows), EPS_HI, dtype=torch.float32),
    )

    cal_eq = torch.zeros((n, n_rows), dtype=torch.long)
    cal_neq = torch.zeros((n, n_rows), dtype=torch.long)
    if k_cal_single > 0:
        for i in range(n):
            r_cal = int(torch.randint(n_rows, (1,), generator=rng).item())
            eps_r = float(true_eps[i, r_cal].item())
            p_same = (1.0 - eps_r) ** 2 + eps_r ** 2
            eq_cnt = int((torch.rand(k_cal_single, generator=rng) < p_same).sum().item())
            cal_eq[i, r_cal] = eq_cnt
            cal_neq[i, r_cal] = k_cal_single - eq_cnt
    return m, cost, bank, z_clean, true_eps, cal_eq, cal_neq


# ---------------------------------------------------------------------------
# Exact Joint Correlated Bayesian Oracle & Exact Joint Correlated DP (EVAL ONLY!)
# ---------------------------------------------------------------------------
def exact_corr_posterior_batch(
    m: torch.Tensor,
    bank: torch.Tensor,
    n0: torch.Tensor,
    n1: torch.Tensor,
    cal_eq: torch.Tensor,
    cal_neq: torch.Tensor,
    n_banks: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact joint Bayesian posterior `(col_post [B,C], row_pred [B,R], row_trust [B,R])` over K*C worlds."""
    b, r, c = m.shape
    mf = m.float()
    n0f = n0.float(); n1f = n1.float()
    cef = cal_eq.float(); cnf = cal_neq.float()

    p_same_lo = (1.0 - EPS_LO) ** 2 + EPS_LO ** 2
    p_same_hi = (1.0 - EPS_HI) ** 2 + EPS_HI ** 2
    log_ps_lo = math.log(p_same_lo); log_pd_lo = math.log(1.0 - p_same_lo)
    log_ps_hi = math.log(p_same_hi); log_pd_hi = math.log(1.0 - p_same_hi)
    log_c_lo = math.log(1.0 - EPS_LO); log_e_lo = math.log(EPS_LO)
    log_c_hi = math.log(1.0 - EPS_HI); log_e_hi = math.log(EPS_HI)

    # Compute log P(data | z, h) for each z in 0..K-1 and h in 0..C-1 -> shape (B, K, C)
    log_w = torch.zeros((b, n_banks, c), dtype=torch.float64)
    for z in range(n_banks):
        is_c = (bank == z).double()  # (B, R)
        # Calibration log-likelihood (depends only on z)
        ll_cal = (
            is_c * (cef.double() * log_ps_lo + cnf.double() * log_pd_lo)
            + (1.0 - is_c) * (cef.double() * log_ps_hi + cnf.double() * log_pd_hi)
        ).sum(dim=1, keepdim=True)  # (B, 1)
        # Observation log-likelihood given (z, h): shape (B, R, C)
        log_1me = is_c.unsqueeze(-1) * log_c_lo + (1.0 - is_c).unsqueeze(-1) * log_c_hi
        log_e = is_c.unsqueeze(-1) * log_e_lo + (1.0 - is_c).unsqueeze(-1) * log_e_hi
        m_d = mf.double()
        n1_d = n1f.double().unsqueeze(-1)
        n0_d = n0f.double().unsqueeze(-1)
        ll_obs = (
            m_d * (n1_d * log_1me + n0_d * log_e)
            + (1.0 - m_d) * (n0_d * log_1me + n1_d * log_e)
        ).sum(dim=1)  # (B, C)
        log_w[:, z, :] = ll_cal + ll_obs

    log_w_flat = log_w.reshape(b, n_banks * c)
    joint_p = (log_w_flat - log_w_flat.logsumexp(dim=-1, keepdim=True)).exp().reshape(b, n_banks, c)
    col_post = joint_p.sum(dim=1)  # (B, C)
    z_post = joint_p.sum(dim=2)    # (B, K)

    # Row trust P(eps_r == EPS_LO | data) = P(z == bank_r | data)
    row_trust = z_post.gather(1, bank)  # (B, R)

    # Next-observation predictive prob P(Y_r = 1 | data) = sum_{z, h} joint_p[z,h] * P(Y_r=1 | z, h)
    row_pred = torch.zeros((b, r), dtype=torch.float64)
    for z in range(n_banks):
        is_c = (bank == z).double()  # (B, R)
        eps_z = is_c * EPS_LO + (1.0 - is_c) * EPS_HI  # (B, R)
        # sum_h joint_p[:, z, h] * (m[:, r, h]*(1-eps_z) + (1-m[:, r, h])*eps_z)
        m_d = mf.double()
        p_y1_zh = m_d * (1.0 - eps_z).unsqueeze(-1) + (1.0 - m_d) * eps_z.unsqueeze(-1)
        row_pred = row_pred + (joint_p[:, z, :].unsqueeze(1) * p_y1_zh).sum(dim=-1)

    return col_post.float(), row_pred.float().clamp(1e-6, 1.0 - 1e-6), row_trust.float()


def init_corr_joint_p(n_cols: int, banks: list[int], cal_eq: list[int], cal_neq: list[int], n_banks: int) -> list[float]:
    p_same_lo = (1.0 - EPS_LO) ** 2 + EPS_LO ** 2
    p_same_hi = (1.0 - EPS_HI) ** 2 + EPS_HI ** 2
    log_w = [0.0] * n_banks
    for r, b_r in enumerate(banks):
        eq, neq = cal_eq[r], cal_neq[r]
        if eq + neq == 0:
            continue
        for z in range(n_banks):
            ps = p_same_lo if b_r == z else p_same_hi
            log_w[z] += eq * math.log(ps) + neq * math.log(1.0 - ps)
    mx = max(log_w)
    ws = [math.exp(v - mx) for v in log_w]
    s = sum(ws)
    jp: list[float] = []
    for z in range(n_banks):
        p_zh = ws[z] / (s * n_cols)
        jp.extend([p_zh] * n_cols)
    return jp


def exact_corr_step_posterior(
    joint_p: list[float], m_row: list[int], bank_r: int, n_banks: int
) -> tuple[float, list[float], list[float]]:
    """Exact single-observation Bayesian update over K*C joint `(z, h)` worlds."""
    nc = len(m_row)
    p1 = [0.0] * (n_banks * nc)
    p0 = [0.0] * (n_banks * nc)
    q1 = 0.0
    for z in range(n_banks):
        eps_z = EPS_LO if bank_r == z else EPS_HI
        one_m = 1.0 - eps_z
        off = z * nc
        for h in range(nc):
            w = joint_p[off + h]
            l1 = one_m if m_row[h] == 1 else eps_z
            v1 = w * l1
            p1[off + h] = v1
            p0[off + h] = w - v1
            q1 += v1
    q1c = max(q1, 1e-15)
    q0c = max(1.0 - q1, 1e-15)
    return q1, [v / q1c for v in p1], [v / q0c for v in p0]


def _col_marg_from_joint(joint_p: list[float], nc: int, n_banks: int) -> list[float]:
    return [sum(joint_p[z * nc + h] for z in range(n_banks)) for h in range(nc)]


def solve_exact_corr_dp(
    m: torch.Tensor,
    cost: torch.Tensor,
    bank: torch.Tensor,
    cal_eq: torch.Tensor,
    cal_neq: torch.Tensor,
    budget: int,
    n_banks: int = 2,
) -> tuple[float, int, float]:
    """100% Exact Joint Correlated DP over exact `(n0, n1, budget)` sufficient states (EVAL ONLY!)."""
    t0 = time.perf_counter()
    m_rows = m.tolist()
    n_rows, n_cols = len(m_rows), len(m_rows[0])
    costs = [int(c) for c in cost.tolist()]
    banks = [int(b) for b in bank.tolist()]
    jp0 = init_corr_joint_p(n_cols, banks, [int(x) for x in cal_eq.tolist()], [int(x) for x in cal_neq.tolist()], n_banks)

    memo: dict[tuple[tuple[int, ...], tuple[int, ...], int], float] = {}

    def rec(n0_t: tuple[int, ...], n1_t: tuple[int, ...], b: int, jp: list[float]) -> float:
        ck = (n0_t, n1_t, b)
        hit = memo.get(ck)
        if hit is not None:
            return hit
        best = max(_col_marg_from_joint(jp, n_cols, n_banks))
        if b > 0:
            for r in range(n_rows):
                c_r = costs[r]
                if c_r > b:
                    continue
                q1, p1, p0 = exact_corr_step_posterior(jp, m_rows[r], banks[r], n_banks)
                nb = b - c_r
                v = (
                    q1 * rec(n0_t, n1_t[:r] + (n1_t[r] + 1,) + n1_t[r + 1 :], nb, p1)
                    + (1.0 - q1) * rec(n0_t[:r] + (n0_t[r] + 1,) + n0_t[r + 1 :], n1_t, nb, p0)
                )
                if v > best:
                    best = v
        memo[ck] = best
        return best

    z = tuple([0] * n_rows)
    val = rec(z, z, budget, jp0)
    return val, len(memo), (time.perf_counter() - t0) * 1000.0


def evaluate_classical_on_corr(
    m: torch.Tensor,
    cost: torch.Tensor,
    bank: torch.Tensor,
    cal_eq: torch.Tensor,
    cal_neq: torch.Tensor,
    budget: int,
    mode: str,
    n_banks: int = 2,
    max_nodes: int = 12,
    branch_k: int = 3,
) -> dict[str, float]:
    """Evaluate classical baseline (`naive`, `indep`, `indep_wide`, or `oracle_prior`) under TRUE correlated physics."""
    m_rows = m.tolist()
    n_rows, n_cols = len(m_rows), len(m_rows[0])
    costs = [int(c) for c in cost.tolist()]
    banks = [int(b) for b in bank.tolist()]
    p_cleans = [_row_p_clean_scalar(int(cal_eq[r].item()), int(cal_neq[r].item())) for r in range(n_rows)]
    jp0 = init_corr_joint_p(n_cols, banks, [int(x) for x in cal_eq.tolist()], [int(x) for x in cal_neq.tolist()], n_banks)
    eff_k = n_rows if mode == "indep_wide" else branch_k

    def oracle_corr_search(jp: list[float], b_cur: int) -> tuple[int, int, float]:
        t0 = time.perf_counter()
        leg = [r for r in range(n_rows) if costs[r] <= b_cur]
        if not leg or b_cur <= 0:
            return -1, 0, 0.0

        def rank_cands(cur_jp: list[float], lrows: list[int]):
            cm = _col_marg_from_joint(cur_jp, n_cols, n_banks)
            mp = max(cm)
            hc = -sum(x * math.log(x) for x in cm if x > 1e-12)
            sc = []
            for r in lrows:
                q1, p1, p0 = exact_corr_step_posterior(cur_jp, m_rows[r], banks[r], n_banks)
                c1 = _col_marg_from_joint(p1, n_cols, n_banks)
                c0 = _col_marg_from_joint(p0, n_cols, n_banks)
                voi = (q1 * max(c1) + (1.0 - q1) * max(c0) - mp) / costs[r]
                h1 = -sum(x * math.log(x) for x in c1 if x > 1e-12)
                h0 = -sum(x * math.log(x) for x in c0 if x > 1e-12)
                eig = (hc - (q1 * h1 + (1.0 - q1) * h0)) / (math.log(2.0) * costs[r])
                sc.append(((round(voi, 9), eig), r, q1, p1, p0))
            sc.sort(key=lambda x: x[0], reverse=True)
            return sc

        def leaf_v(cur_jp: list[float], bc: int) -> float:
            best = max(_col_marg_from_joint(cur_jp, n_cols, n_banks))
            if bc <= 0:
                return best
            for r in range(n_rows):
                if costs[r] > bc:
                    continue
                q1, p1, p0 = exact_corr_step_posterior(cur_jp, m_rows[r], banks[r], n_banks)
                v = q1 * max(_col_marg_from_joint(p1, n_cols, n_banks)) + (1.0 - q1) * max(_col_marg_from_joint(p0, n_cols, n_banks))
                if v > best:
                    best = v
            return best

        used = 0

        def dfs(cur_jp: list[float], bc: int, depth: int) -> float:
            nonlocal used
            if bc <= 0 or depth <= 0 or used >= max_nodes:
                return leaf_v(cur_jp, bc)
            lr = [r for r in range(n_rows) if costs[r] <= bc]
            if not lr:
                return max(_col_marg_from_joint(cur_jp, n_cols, n_banks))
            used += 1
            best = max(_col_marg_from_joint(cur_jp, n_cols, n_banks))
            for _, r, q1, p1, p0 in rank_cands(cur_jp, lr)[:eff_k]:
                v = q1 * dfs(p1, bc - costs[r], depth - 1) + (1.0 - q1) * dfs(p0, bc - costs[r], depth - 1)
                if v > best:
                    best = v
            return best

        rc = rank_cands(jp, leg)
        if max_nodes <= 0:
            return rc[0][1], 0, (time.perf_counter() - t0) * 1000.0
        used += 1
        ba, bv = rc[0][1], max(_col_marg_from_joint(jp, n_cols, n_banks))
        for _, r, q1, p1, p0 in rc[:eff_k]:
            v = q1 * dfs(p1, b_cur - costs[r], 2) + (1.0 - q1) * dfs(p0, b_cur - costs[r], 2)
            if v > bv + 1e-12:
                bv, ba = v, r
        assert used <= max_nodes
        return ba, used, (time.perf_counter() - t0) * 1000.0

    dec_cache: dict[tuple[tuple[int, ...], tuple[int, ...], int], tuple[int, int, float]] = {}
    max_step_nd = 0

    def rec(n0_t: tuple[int, ...], n1_t: tuple[int, ...], b: int, true_jp: list[float], agent_p: list[float]):
        nonlocal max_step_nd
        ck = (n0_t, n1_t, b)
        hit = dec_cache.get(ck)
        if hit is None:
            if mode == "oracle_prior":
                act, nd, ms = oracle_corr_search(true_jp, b)
            else:
                act, nd, ms = unknown_prob_search_choose_action(
                    m_rows, costs, p_cleans, agent_p, list(n0_t), list(n1_t), b,
                    max_nodes=max_nodes, max_depth=3, branch_k=eff_k, root_scores=None,
                    use_naive_fixed_eps=(mode == "naive"), rank_mode="voi_eig_tie",
                )
            assert nd <= max_nodes
            if nd > max_step_nd:
                max_step_nd = nd
            hit = (act, nd, ms)
            dec_cache[ck] = hit
        act, nd, ms = hit
        if act < 0:
            if mode == "oracle_prior":
                cm = _col_marg_from_joint(true_jp, n_cols, n_banks)
                return max(cm), float(nd), ms
            pred = max(range(n_cols), key=lambda h: agent_p[h])
            cm = _col_marg_from_joint(true_jp, n_cols, n_banks)
            return cm[pred], float(nd), ms
        c0, c1 = n0_t[act], n1_t[act]
        q1t, jp1, jp0 = exact_corr_step_posterior(true_jp, m_rows[act], banks[act], n_banks)
        if mode == "naive":
            _, ap1, ap0 = _bayesian_step_posterior(agent_p, m_rows[act], EPS_MEAN)
        elif mode in ("indep", "indep_wide"):
            _, ap1, ap0 = exact_unknown_step_posterior(agent_p, m_rows[act], c0, c1, p_cleans[act])
        else:
            ap1, ap0 = agent_p, agent_p
        nb = b - costs[act]
        r1, nd1, ms1 = rec(n0_t, n1_t[:act] + (c1 + 1,) + n1_t[act + 1 :], nb, jp1, ap1)
        r0, nd0, ms0 = rec(n0_t[:act] + (c0 + 1,) + n0_t[act + 1 :], n1_t, nb, jp0, ap0)
        return q1t * r1 + (1.0 - q1t) * r0, float(nd) + q1t * nd1 + (1.0 - q1t) * nd0, ms + q1t * ms1 + (1.0 - q1t) * ms0

    z = tuple([0] * n_rows)
    ret, ep_nd, exp_ms = rec(z, z, budget, jp0, [1.0 / n_cols] * n_cols)
    return {
        "expected_return": ret,
        "mean_episode_nodes": ep_nd,
        "max_step_nodes_observed": float(max_step_nd),
        "expected_latency_ms": exp_ms,
    }


# ---------------------------------------------------------------------------
# Symmetric Bank-Relation 2D Axial Belief & Planner (0 eps, 0 bank-ID symmetry break!)
# ---------------------------------------------------------------------------
class SymmetricBankMixin(nn.Module):
    """Symmetric relational bank context: uses ONLY `same_bank[r, r'] = (bank[r] == bank[r'])`!

    Guarantees:
      - Exact row-permutation equivariance
      - Exact column-permutation equivariance
      - Bit-exact (0.0) invariance to arbitrary bank-label permutations (e.g., 0 <-> 1, or 3-bank cycles!)
    """

    def __init__(self, d: int):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Linear(d, d))
        self.norm = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor, bank: torch.Tensor) -> torch.Tensor:
        # x: (B, R, C, D), bank: (B, R)
        b, r, c, d = x.shape
        same = (bank[:, :, None] == bank[:, None, :]).float()  # (B, R, R)
        eye = torch.eye(r, device=x.device, dtype=torch.float32).unsqueeze(0)
        same_other = same * (1.0 - eye)
        diff = 1.0 - same
        w_same = same_other / same_other.sum(dim=-1, keepdim=True).clamp_min(1.0)
        w_diff = diff / diff.sum(dim=-1, keepdim=True).clamp_min(1.0)
        # Pool along row axis for each column simultaneously
        x_flat = x.reshape(b, r, c * d)
        m_same = torch.bmm(w_same, x_flat).reshape(b, r, c, d)
        m_diff = torch.bmm(w_diff, x_flat).reshape(b, r, c, d)
        return self.norm(x + self.proj(torch.cat((x, m_same, m_diff), dim=-1)))


class CorrBankBeliefNet(nn.Module):
    """Zero-input-eps amortized (implicit-prior), bank-swap-invariant 2D Axial Belief Transformer for correlated banks."""

    def __init__(self, d: int = 64, ff: int = 160, depth: int = 3):
        super().__init__()
        self.d = d
        # 9 raw observable cell features (ZERO epsilon, ZERO raw bank_id!)
        self.cell_in = nn.Sequential(nn.Linear(9, d), nn.GELU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList([TransformerBlock(d, ff, axial=True) for _ in range(depth)])
        self.bank_mix = nn.ModuleList([SymmetricBankMixin(d) for _ in range(depth)])
        self.norm = nn.LayerNorm(d)
        self.row_head = nn.Linear(d, 1)
        self.col_head = nn.Linear(d, 1)

    def forward_with_cells(
        self,
        m: torch.Tensor,
        bank: torch.Tensor,
        n0: torch.Tensor,
        n1: torch.Tensor,
        cal_eq: torch.Tensor,
        cal_neq: torch.Tensor,
        cost: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, r, c = m.shape
        mf = m.float().unsqueeze(-1)
        n0f = (n0.float() / 4.0)[:, :, None, None].expand(b, r, c, 1)
        n1f = (n1.float() / 4.0)[:, :, None, None].expand(b, r, c, 1)
        diff = ((n1 - n0).float() / 4.0)[:, :, None, None].expand(b, r, c, 1)
        tot = ((n0 + n1).float() / 4.0)[:, :, None, None].expand(b, r, c, 1)
        contra = (((n0 > 0) & (n1 > 0)).float())[:, :, None, None].expand(b, r, c, 1)
        ceq = (cal_eq.float() / 4.0)[:, :, None, None].expand(b, r, c, 1)
        cneq = (cal_neq.float() / 4.0)[:, :, None, None].expand(b, r, c, 1)
        cst = (cost.float() / 2.0)[:, :, None, None].expand(b, r, c, 1)

        x = self.cell_in(torch.cat((mf, n0f, n1f, diff, tot, contra, ceq, cneq, cst), dim=-1))
        for blk, bmix in zip(self.blocks, self.bank_mix):
            x = blk(x)
            x = bmix(x, bank)
        x = self.norm(x)
        row_emb = x.mean(dim=2)
        col_emb = x.mean(dim=1)
        return self.row_head(row_emb).squeeze(-1), self.col_head(col_emb).squeeze(-1), x, row_emb

    def forward(
        self,
        m: torch.Tensor,
        bank: torch.Tensor,
        n0: torch.Tensor,
        n1: torch.Tensor,
        cal_eq: torch.Tensor,
        cal_neq: torch.Tensor,
        cost: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rl, cl, _, _ = self.forward_with_cells(m, bank, n0, n1, cal_eq, cal_neq, cost)
        return rl, cl


class CorrBankPlanner(nn.Module):
    """Zero-input-eps amortized (implicit-prior), DP-free, bank-swap-invariant variable-size planner for correlated banks."""

    def __init__(self, d_cell: int = 64, d_plan: int = 64, ff: int = 128, n_blocks: int = 2):
        super().__init__()
        self.cell_proj = nn.Linear(d_cell + 6, d_plan)
        self.blocks = nn.ModuleList([TransformerBlock(d_plan, ff, axial=True) for _ in range(n_blocks)])
        self.bank_mix = nn.ModuleList([SymmetricBankMixin(d_plan) for _ in range(n_blocks)])
        self.norm = nn.LayerNorm(d_plan)
        self.row_head = nn.Sequential(nn.Linear(d_plan + 10, d_plan), nn.GELU(), nn.Linear(d_plan, 1))
        self.val_head = nn.Sequential(nn.Linear(d_plan + 4, d_plan), nn.GELU(), nn.Linear(d_plan, 1))

    def forward(
        self,
        m: torch.Tensor,
        bank: torch.Tensor,
        n0: torch.Tensor,
        n1: torch.Tensor,
        cal_eq: torch.Tensor,
        cal_neq: torch.Tensor,
        cells: torch.Tensor,
        row_prob: torch.Tensor,
        col_prob: torch.Tensor,
        cost: torch.Tensor,
        budget: torch.Tensor,
        legal: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, r, c = m.shape
        mf = m.float()
        cp = col_prob.clamp_min(1e-7)
        rp = row_prob.clamp(1e-5, 1.0 - 1e-5)

        mu_r = (mf * cp.unsqueeze(1)).sum(dim=-1)
        sharp_r = ((2.0 * rp - 1.0).abs() / (2.0 * mu_r - 1.0).abs().clamp_min(0.15)).clamp(0.0, 1.2)
        h_rp = -(rp * rp.log() + (1.0 - rp) * (1.0 - rp).log()) / math.log(2.0)
        h_cost = h_rp / cost.float()

        post_ent = -(cp * cp.log()).sum(dim=-1) / math.log(max(c, 2))
        max_cp = cp.max(dim=-1).values
        bud_norm = budget.float() / 6.0
        cost_norm = cost.float() / 2.0

        cell_aug = torch.cat(
            (
                cells,
                mf.unsqueeze(-1),
                cp.unsqueeze(1).expand(b, r, c).unsqueeze(-1),
                rp.unsqueeze(-1).expand(b, r, c).unsqueeze(-1),
                sharp_r.unsqueeze(-1).expand(b, r, c).unsqueeze(-1),
                cost_norm.unsqueeze(-1).expand(b, r, c).unsqueeze(-1),
                bud_norm[:, None, None, None].expand(b, r, c, 1),
            ),
            dim=-1,
        )
        x = self.cell_proj(cell_aug)
        for blk, bmix in zip(self.blocks, self.bank_mix):
            x = blk(x)
            x = bmix(x, bank)
        x = self.norm(x)

        row_emb = x.mean(dim=2)
        obs_tot = (n0 + n1).float() / 4.0
        contra = ((n0 > 0) & (n1 > 0)).float()
        row_feats = torch.stack(
            (
                h_rp,
                h_cost,
                sharp_r,
                cost_norm,
                obs_tot,
                contra,
                cal_eq.float() / 4.0,
                cal_neq.float() / 4.0,
                legal.float(),
                bud_norm[:, None].expand(b, r),
            ),
            dim=-1,
        )
        logits = self.row_head(torch.cat((row_emb, row_feats), dim=-1)).squeeze(-1)
        g_ctx = torch.stack((max_cp, post_ent, bud_norm, (1.0 / float(c)) * torch.ones_like(max_cp)), dim=-1)
        val = self.val_head(torch.cat((x.mean(dim=(1, 2)), g_ctx), dim=-1)).squeeze(-1)
        return logits, val


# ---------------------------------------------------------------------------
# Training (100% DP-Free, Exact-Bayes-Free, Zero-Input-Epsilon / Implicit-Prior!)
# ---------------------------------------------------------------------------
def sample_corr_belief_batch(
    batch: int,
    n_rows: int,
    n_cols: int,
    t_steps: int,
    k_cal_single: int,
    rng: torch.Generator,
    cost_regime: str = "mixed",
    n_banks: int = 2,
    cost_coupled: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    m, cost, bank, z_clean, true_eps, cal_eq, cal_neq = sample_corr_bank_boards(
        batch, n_rows, n_cols, rng, cost_regime=cost_regime, n_banks=n_banks,
        k_cal_single=k_cal_single, cost_coupled=cost_coupled,
    )
    h = torch.randint(n_cols, (batch,), generator=rng)
    idx = torch.arange(batch)
    n0 = torch.zeros((batch, n_rows), dtype=torch.long)
    n1 = torch.zeros((batch, n_rows), dtype=torch.long)
    for _ in range(t_steps):
        if torch.rand(1, generator=rng).item() < 0.35 and (n0 + n1).sum() > 0:
            # Mix repeats on already observed rows to elicit self-contradictions
            obs_any = (n0 + n1) > 0
            u = torch.rand(batch, n_rows, generator=rng) + obs_any.float() * 0.8
            r_pick = u.argmax(dim=1)
        else:
            r_pick = torch.randint(n_rows, (batch,), generator=rng)
        tb = m[idx, r_pick, h].float()
        fl = (torch.rand(batch, generator=rng) < true_eps[idx, r_pick]).float()
        ob = (tb + fl) % 2.0
        n1[idx, r_pick] += (ob > 0.5).long()
        n0[idx, r_pick] += (ob <= 0.5).long()
    true_bits = m[idx, :, h].float()
    fl_next = (torch.rand(batch, n_rows, generator=rng) < true_eps).float()
    y_next = (true_bits + fl_next) % 2.0
    is_clean = bank == z_clean[:, None]
    return m, cost, bank, n0, n1, cal_eq, cal_neq, y_next, h, is_clean


def fit_corr_frozen_probe(net: CorrBankBeliefNet, seed: int, device: torch.device) -> nn.Linear:
    """Post-hoc 65-param linear probe on FROZEN row embeddings predicting P(clean_r) — eval diagnostic only."""
    net.eval()
    rng = torch.Generator().manual_seed(770000 + seed)
    xs, ys = [], []
    with torch.no_grad():
        for nr, ts, kc, creg in [(8, 3, 0, "uniform"), (8, 3, 0, "mixed"), (8, 2, 2, "mixed"), (6, 3, 0, "uniform")]:
            m, cost, bank, n0, n1, ce, cn, _, _, is_c = sample_corr_belief_batch(128, nr, nr, ts, kc, rng, creg, 2)
            _, _, _, remb = net.forward_with_cells(
                m.to(device), bank.to(device), n0.to(device), n1.to(device), ce.to(device), cn.to(device), cost.to(device)
            )
            xs.append(remb.reshape(-1, net.d).cpu())
            ys.append(is_c.float().reshape(-1).cpu())
    X = torch.cat(xs, dim=0).to(device)
    Y = torch.cat(ys, dim=0).to(device)
    probe = nn.Linear(net.d, 1).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=0.05, weight_decay=1e-3)
    for _ in range(180):
        loss = F.binary_cross_entropy_with_logits(probe(X).squeeze(-1), Y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    probe.eval().requires_grad_(False)
    return probe


@torch.no_grad()
def evaluate_corr_belief_suite(
    net: CorrBankBeliefNet,
    probe: nn.Linear,
    ctrl_net: CorrBankBeliefNet,
    ctrl_probe: nn.Linear,
    n_boards: int,
    n_rows: int,
    n_cols: int,
    t_steps: int,
    k_cal_single: int,
    n_banks: int,
    seed: int,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate zero-input-eps belief quality + ZERO-OBSERVATION cross-row trust AUC vs One-Row Bayes (0.500!)."""
    net.eval()
    rng = torch.Generator().manual_seed(seed)
    m, cost, bank, n0, n1, ce, cn, _, h, is_c = sample_corr_belief_batch(
        n_boards, n_rows, n_cols, t_steps, k_cal_single, rng, "mixed", n_banks=n_banks
    )
    rl, cl, _, remb = net.forward_with_cells(
        m.to(device), bank.to(device), n0.to(device), n1.to(device), ce.to(device), cn.to(device), cost.to(device)
    )
    _, _, _, ctrl_remb = ctrl_net.forward_with_cells(
        m.to(device), bank.to(device), n0.to(device), n1.to(device), ce.to(device), cn.to(device), cost.to(device)
    )
    pred_rp = rl.sigmoid().cpu().clamp(1e-6, 1.0 - 1e-6)
    pred_cp = cl.softmax(dim=-1).cpu().clamp_min(1e-7)
    probe_tr = probe(remb).squeeze(-1).sigmoid().cpu()
    ctrl_tr = ctrl_probe(ctrl_remb).squeeze(-1).sigmoid().cpu()

    exact_cp, exact_rp, exact_tr = exact_corr_posterior_batch(m, bank, n0, n1, ce, cn, n_banks=n_banks)
    exact_rp = exact_rp.clamp(1e-6, 1.0 - 1e-6)
    p_eff_prior = (1.0 / n_banks) * EPS_LO + (1.0 - 1.0 / n_banks) * EPS_HI
    mu_blind = m.float().mean(dim=-1)
    blind_rp = (mu_blind * (1.0 - p_eff_prior) + (1.0 - mu_blind) * p_eff_prior).clamp(1e-6, 1.0 - 1e-6)

    def bern_kl(ph: torch.Tensor, pt: torch.Tensor) -> float:
        return float(-(pt * ph.log() + (1.0 - pt) * (1.0 - ph).log()).mean().item())

    nll_l = bern_kl(pred_rp, exact_rp)
    nll_e = bern_kl(exact_rp, exact_rp)
    nll_b = bern_kl(blind_rp, exact_rp)
    gap = (nll_b - nll_l) / max(nll_b - nll_e, 1e-8)
    kl_post = float((exact_cp * (exact_cp.clamp_min(1e-7).log() - pred_cp.log())).sum(dim=-1).mean().item())
    ece_l = expected_calibration_error(pred_cp, h)

    # Zero-observation rows ONLY (0 obs, 0 cal on row r -> One-Row Bayes is identically 0.500!)
    unobs = ((n0 + n1) == 0) & ((ce + cn) == 0)
    one_row = one_row_bayes_trust_batch(m, n0, n1, ce, cn)
    lbl_u = is_c[unobs].long().tolist()
    auc_unobs_probe = roc_auc_binary(probe_tr[unobs].tolist(), lbl_u)
    auc_unobs_one_row = roc_auc_binary(one_row[unobs].tolist(), lbl_u)
    auc_unobs_exact = roc_auc_binary(exact_tr[unobs].tolist(), lbl_u)
    auc_unobs_ctrl = roc_auc_binary(ctrl_tr[unobs].tolist(), lbl_u)
    return {
        "nll_learned": round(nll_l, 5),
        "nll_exact": round(nll_e, 5),
        "gap_closed": round(gap, 5),
        "posterior_kl": round(kl_post, 5),
        "ece_learned": round(ece_l, 5),
        "unobs_probe_auc": round(auc_unobs_probe, 4),
        "unobs_one_row_auc": round(auc_unobs_one_row, 4),
        "unobs_exact_auc": round(auc_unobs_exact, 4),
        "unobs_ctrl_auc": round(auc_unobs_ctrl, 4),
    }


@torch.no_grad()
def evaluate_zero_obs_cross_row_intervention(
    net: CorrBankBeliefNet,
    probe: nn.Linear,
    planner: CorrBankPlanner | None,
    n_boards: int = 1024,
    seed: int = 8390001,
    device: torch.device = torch.device("cpu"),
) -> dict[str, float | int | bool | str]:
    """Strictly budget-valid (cost=3 <= 5, rem=2) ZERO-OBSERVATION causal cross-row intervention!

    Target row `r_target` in Bank A has ZERO observations and ZERO calibration in BOTH Context A and Context B.
    Another row `r_same` in Bank A gets (1, 1) clean agreement in Context A vs (1, 0) contradiction in Context B;
    a third row `r_diff` in Bank B gets (1) identically in both contexts (total spent = 3 <= 5, rem = 2).
    One-Row Bayes outputs IDENTICALLY 0.500 on `r_target` in both contexts (max |delta| == 0.0000).
    """
    net.eval()
    rng = torch.Generator().manual_seed(seed)
    m, cost, bank, _, _, _, _ = sample_corr_bank_boards(n_boards, 8, 8, rng, cost_regime="uniform", n_banks=2, k_cal_single=0)
    z = torch.zeros((n_boards, 8), dtype=torch.long)
    n0a = torch.zeros((n_boards, 8), dtype=torch.long); n1a = torch.zeros((n_boards, 8), dtype=torch.long)
    n0b = torch.zeros((n_boards, 8), dtype=torch.long); n1b = torch.zeros((n_boards, 8), dtype=torch.long)
    r_targets = torch.zeros(n_boards, dtype=torch.long)
    target_banks = torch.zeros(n_boards, dtype=torch.long)

    for i in range(n_boards):
        b0_rows = (bank[i] == 0).nonzero(as_tuple=False).flatten().tolist()
        b1_rows = (bank[i] == 1).nonzero(as_tuple=False).flatten().tolist()
        # Randomly choose which bank is target (50/50) for full symmetry
        if i % 2 == 0:
            rt, rs, rd = b0_rows[0], b0_rows[1], b1_rows[0]
            tb = 0
        else:
            rt, rs, rd = b1_rows[0], b1_rows[1], b0_rows[0]
            tb = 1
        r_targets[i] = rt
        target_banks[i] = tb
        # Context A: rs agrees with itself twice (n1=2, n0=0); rd observed once (n1=1) -> cost 3
        n1a[i, rs] = 2; n1a[i, rd] = 1
        # Context B: rs contradicts itself (n1=1, n0=1); rd observed once (n1=1) -> cost 3
        n1b[i, rs] = 1; n0b[i, rs] = 1; n1b[i, rd] = 1

    assert bool((((n0a + n1a) * cost).sum(dim=-1) == 3).all())
    assert bool((((n0b + n1b) * cost).sum(dim=-1) == 3).all())
    idx = torch.arange(n_boards)
    assert bool(((n0a[idx, r_targets] == 0) & (n1a[idx, r_targets] == 0)).all())
    assert bool(((n0b[idx, r_targets] == 0) & (n1b[idx, r_targets] == 0)).all())

    or_a = one_row_bayes_trust_batch(m, n0a, n1a, z, z)[idx, r_targets]
    or_b = one_row_bayes_trust_batch(m, n0b, n1b, z, z)[idx, r_targets]
    delta_one_row = float((or_a - or_b).abs().max().item())
    assert delta_one_row < 1e-7

    _, _, ex_a = exact_corr_posterior_batch(m, bank, n0a, n1a, z, z, n_banks=2)
    _, _, ex_b = exact_corr_posterior_batch(m, bank, n0b, n1b, z, z, n_banks=2)
    ex_ta = ex_a[idx, r_targets]; ex_tb = ex_b[idx, r_targets]
    d_ex = ex_ta - ex_tb

    rla, cla, ca, ea = net.forward_with_cells(m.to(device), bank.to(device), n0a.to(device), n1a.to(device), z.to(device), z.to(device), cost.to(device))
    rlb, clb, cb, eb = net.forward_with_cells(m.to(device), bank.to(device), n0b.to(device), n1b.to(device), z.to(device), z.to(device), cost.to(device))
    pr_a = probe(ea[idx, r_targets, :]).squeeze(-1).sigmoid().cpu()
    pr_b = probe(eb[idx, r_targets, :]).squeeze(-1).sigmoid().cpu()
    d_pr = pr_a - pr_b
    sign_conc = float((d_pr > 0.0).float().mean().item())

    # Action-level causal bank shift: how often does planner query target_bank in A (clean) vs B (broken)?
    p_pick_tbank_a, p_pick_tbank_b, bank_shift, act_chg = 0.0, 0.0, 0.0, 0.0
    if planner is not None:
        planner.eval()
        bud = torch.full((n_boards,), 2, dtype=torch.long, device=device)
        leg = cost.to(device) <= bud[:, None]
        la, _ = planner(m.to(device), bank.to(device), n0a.to(device), n1a.to(device), z.to(device), z.to(device), ca, rla.sigmoid(), cla.softmax(-1), cost.to(device), bud, leg)
        lb, _ = planner(m.to(device), bank.to(device), n0b.to(device), n1b.to(device), z.to(device), z.to(device), cb, rlb.sigmoid(), clb.softmax(-1), cost.to(device), bud, leg)
        act_a = la.masked_fill(~leg, -torch.inf).argmax(dim=-1).cpu()
        act_b = lb.masked_fill(~leg, -torch.inf).argmax(dim=-1).cpu()
        in_ta = (bank[idx, act_a] == target_banks).float()
        in_tb = (bank[idx, act_b] == target_banks).float()
        p_pick_tbank_a = float(in_ta.mean().item())
        p_pick_tbank_b = float(in_tb.mean().item())
        bank_shift = float((in_ta - in_tb).mean().item())
        act_chg = float((act_a != act_b).float().mean().item())

    return {
        "regime": "zero_obs_budget_valid_3of5",
        "budget_valid": True,
        "budget_spent": 3,
        "budget_remaining": 2,
        "n_boards": n_boards,
        "delta_one_row_max_abs": round(delta_one_row, 7),
        "exact_trust_corrob": round(float(ex_ta.mean().item()), 4),
        "exact_trust_contra": round(float(ex_tb.mean().item()), 4),
        "delta_exact_mean": round(float(d_ex.mean().item()), 4),
        "probe_trust_corrob": round(float(pr_a.mean().item()), 4),
        "probe_trust_contra": round(float(pr_b.mean().item()), 4),
        "delta_probe_mean": round(float(d_pr.mean().item()), 4),
        "probe_sign_concordance": round(sign_conc, 4),
        "pick_target_bank_corrob": round(p_pick_tbank_a, 4),
        "pick_target_bank_contra": round(p_pick_tbank_b, 4),
        "delta_pick_target_bank": round(bank_shift, 4),
        "any_action_change_rate": round(act_chg, 4),
    }


def train_corr_belief(
    seed: int,
    steps: int,
    device: torch.device,
    out_dir: Path,
) -> tuple[CorrBankBeliefNet, nn.Linear, list[dict]]:
    """Train zero-input-eps `CorrBankBeliefNet` on simulated binary outcomes ONLY (implicit prior learned from samples)."""
    torch.manual_seed(seed + 800)
    rng = torch.Generator().manual_seed(830000 + seed)
    net = CorrBankBeliefNet(d=64, ff=160, depth=3).to(device)
    ctrl_net = CorrBankBeliefNet(d=64, ff=160, depth=3).to(device).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0012, weight_decay=0.01)
    warm = max(1, round(steps * 0.06))
    specs = [
        (6, "uniform", 0, False),
        (8, "uniform", 0, False),
        (8, "mixed", 0, False),
        (8, "mixed", 2, False),
        (8, "mixed", 2, True),
        (10, "mixed", 2, False),
    ]

    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        u = max(0.0, (step - warm) / max(steps - warm, 1))
        opt.param_groups[0]["lr"] = 0.0012 * min(step / warm, 1.0) * (0.55 + 0.45 * math.cos(math.pi * u))
        nr, creg, kc, cc = specs[step % len(specs)]
        t_obs = int(torch.randint(0, 6, (1,), generator=rng).item())
        batch = 24 if nr <= 8 else 16
        m, cost, bank, n0, n1, ce, cn, y_next, h, _ = sample_corr_belief_batch(
            batch, nr, nr, t_obs, kc, rng, cost_regime=creg, n_banks=2, cost_coupled=cc
        )
        rl, cl = net(m.to(device), bank.to(device), n0.to(device), n1.to(device), ce.to(device), cn.to(device), cost.to(device))
        # ZERO epsilon or bank-cleanliness labels — ONLY binary next-observation + hidden column CE!
        loss = F.binary_cross_entropy_with_logits(rl, y_next.to(device)) + 0.50 * F.cross_entropy(cl, h.to(device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    elapsed = time.perf_counter() - t0
    net.eval().requires_grad_(False)

    probe = fit_corr_frozen_probe(net, seed, device)
    ctrl_probe = fit_corr_frozen_probe(ctrl_net, seed + 999, device)

    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "seed": seed,
            "steps": steps,
            "train_sec": round(elapsed, 2),
            "params": sum(p.numel() for p in net.parameters()),
            "model": {k: v.detach().cpu() for k, v in net.state_dict().items()},
            "probe": {k: v.detach().cpu() for k, v in probe.state_dict().items()},
        },
        ckpt_dir / f"corr_belief-seed{seed}.pt",
    )

    eval_suites = [
        ("8x8_bank2_cold_t3", 8, 8, 3, 0, 2, 88501),
        ("8x8_bank2_cal1_t2", 8, 8, 2, 2, 2, 88502),
        ("12x12_zs_bank2_cal1_t3", 12, 12, 3, 2, 2, 88503),
        ("9x9_zs_bank3_cal1_t3", 9, 9, 3, 2, 3, 88504),
    ]
    rows = []
    for sname, nr, nc, ts, kc, nbk, eseed in eval_suites:
        ev = evaluate_corr_belief_suite(net, probe, ctrl_net, ctrl_probe, 256, nr, nc, ts, kc, nbk, eseed, device)
        rows.append({"seed": seed, "suite": sname, "train_sec": round(elapsed, 2), **ev})
    print(
        f"CorrBelief s={seed} ({elapsed:.1f}s) | 8x8-cold gap {rows[0]['gap_closed']*100:5.1f}% (unobs AUC {rows[0]['unobs_probe_auc']:.3f} vs 1-row {rows[0]['unobs_one_row_auc']:.3f}) | "
        f"8x8-cal1 gap {rows[1]['gap_closed']*100:5.1f}% (unobs AUC {rows[1]['unobs_probe_auc']:.3f}) | "
        f"12x12 ZS gap {rows[2]['gap_closed']*100:5.1f}% | 9x9 3-bank ZS gap {rows[3]['gap_closed']*100:5.1f}%",
        flush=True,
    )
    return net, probe, rows


def simulate_corr_episodes(
    belief_net: CorrBankBeliefNet,
    planner: CorrBankPlanner,
    ref_planner: CorrBankPlanner | None,
    m: torch.Tensor,
    cost: torch.Tensor,
    bank: torch.Tensor,
    true_eps: torch.Tensor,
    cal_eq: torch.Tensor,
    cal_neq: torch.Tensor,
    h: torch.Tensor,
    budget_init: int,
    rng: torch.Generator,
    temperature: float = 0.65,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable batched simulator with shaped posterior-blended reward + KL anchor (0 DP, 0 eps!)."""
    device = m.device
    b, r = m.shape[0], m.shape[1]
    n0 = torch.zeros((b, r), dtype=torch.long, device=device)
    n1 = torch.zeros((b, r), dtype=torch.long, device=device)
    budget = m.new_full((b,), budget_init)
    logp_sum = torch.zeros(b, dtype=torch.float32, device=device)
    ent_sum = torch.zeros(b, dtype=torch.float32, device=device)
    kl_sum = torch.zeros(b, dtype=torch.float32, device=device)
    idx = torch.arange(b, device=device)

    for _ in range(budget_init):
        legal = cost <= budget[:, None]
        live = legal.any(dim=1)
        if not live.any():
            break
        with torch.no_grad():
            rl, cl, cells, _ = belief_net.forward_with_cells(m, bank, n0, n1, cal_eq, cal_neq, cost)
            rp, cp = rl.sigmoid(), cl.softmax(dim=-1)
        logits, _ = planner(m, bank, n0, n1, cal_eq, cal_neq, cells, rp, cp, cost, budget, legal)
        masked = logits.masked_fill(~legal, -1e9)
        lp_raw = masked.log_softmax(dim=-1)
        lp = (masked / temperature).log_softmax(dim=-1)
        pick = torch.multinomial(lp.exp(), 1, generator=rng).squeeze(1)

        logp_sum = logp_sum + lp[idx, pick] * live.float()
        ent_sum = ent_sum - (lp.exp() * lp.clamp_min(-1e6)).sum(dim=-1) * live.float()

        if ref_planner is not None:
            with torch.no_grad():
                ref_logits, _ = ref_planner(m, bank, n0, n1, cal_eq, cal_neq, cells, rp, cp, cost, budget, legal)
                ref_lp = ref_logits.masked_fill(~legal, -1e9).log_softmax(dim=-1)
            kl_step = (lp_raw.exp() * (lp_raw.clamp_min(-1e6) - ref_lp.clamp_min(-1e6))).sum(dim=-1)
            kl_sum = kl_sum + kl_step * live.float()

        tb = m[idx, pick, h].float()
        fl = (torch.rand(b, generator=rng).to(device) < true_eps[idx, pick]).float()
        ob = (tb + fl) % 2.0
        n1 = n1.clone(); n0 = n0.clone()
        n1[idx, pick] = n1[idx, pick] + (live & (ob > 0.5)).long()
        n0[idx, pick] = n0[idx, pick] + (live & (ob <= 0.5)).long()
        budget = budget - cost[idx, pick] * live.long()

    with torch.no_grad():
        _, cl_fin = belief_net(m, bank, n0, n1, cal_eq, cal_neq, cost)
        cp_fin = cl_fin.softmax(dim=-1)
        # Shaped posterior-blended reward (improper probability score; belief net is frozen during planner training)
        rew = 0.5 * (cp_fin.argmax(dim=-1) == h).float() + 0.5 * cp_fin[idx, h]
    return rew, logp_sum, ent_sum, kl_sum


@torch.no_grad()
def _amortized_corr_rollout_score(
    m: torch.Tensor,
    rp: torch.Tensor,
    cp: torch.Tensor,
    cost: torch.Tensor,
    legal: torch.Tensor,
) -> torch.Tensor:
    """Zero-input-eps continuation heuristic using ONLY learned `(rp, cp)` sharpness and split balance."""
    mf = m.float()
    rp_c = rp.clamp(1e-5, 1.0 - 1e-5)
    mu_r = (mf * cp.unsqueeze(1)).sum(dim=-1)
    # Predicted row sharpness |2*rp - 1| / |2*mu - 1| naturally rises for clean-bank rows via learned belief!
    sharp = ((2.0 * rp_c - 1.0).abs() / (2.0 * mu_r - 1.0).abs().clamp_min(0.15)).clamp(0.1, 1.2)
    h_mu = -(mu_r.clamp(1e-5, 1 - 1e-5) * mu_r.clamp(1e-5, 1 - 1e-5).log() + (1 - mu_r).clamp(1e-5, 1 - 1e-5) * (1 - mu_r).clamp(1e-5, 1 - 1e-5).log()) / math.log(2.0)
    sc = (h_mu * sharp) / cost.float()
    return sc.masked_fill(~legal, -1e9)


def train_dp_free_corr_planner(
    belief_net: CorrBankBeliefNet,
    seed: int,
    device: torch.device,
    out_dir: Path,
    pi_steps: int = 320,
    rloo_steps: int = 180,
) -> tuple[CorrBankPlanner, float]:
    """Train 100% DP-free, exact-Bayes-free, zero-input-eps `CorrBankPlanner` (learns implicit prior from samples)."""
    import copy

    torch.manual_seed(seed + 900)
    rng = torch.Generator().manual_seed(840000 + seed)
    planner = CorrBankPlanner(d_cell=belief_net.d, d_plan=64, ff=128, n_blocks=2).to(device)
    opt = torch.optim.AdamW(planner.parameters(), lr=0.0012, weight_decay=0.01)
    warm = max(1, round(pi_steps * 0.08))
    specs = [
        (8, 5, "uniform", 0, False),
        (8, 5, "uniform", 0, False),
        (8, 4, "mixed", 2, False),
        (8, 4, "mixed", 2, True),
        (10, 4, "mixed", 2, False),
    ]

    t0 = time.perf_counter()
    # Stage 1: Paired Monte Carlo counterfactual rollouts with shaped posterior-blended reward
    for step in range(1, pi_steps + 1):
        u = max(0.0, (step - warm) / max(pi_steps - warm, 1))
        opt.param_groups[0]["lr"] = 0.0012 * min(step / warm, 1.0) * (0.55 + 0.45 * math.cos(math.pi * u))
        nr, b_init, creg, kc, cc = specs[step % len(specs)]
        nb = 16 if nr <= 8 else 10
        m, cost, bank, _, teps, ce, cn = sample_corr_bank_boards(nb, nr, nr, rng, creg, 2, kc, cc)
        h = torch.randint(nr, (nb,), generator=rng)
        m, cost, bank, teps, ce, cn, h = (
            m.to(device), cost.to(device), bank.to(device), teps.to(device), ce.to(device), cn.to(device), h.to(device)
        )
        n0 = torch.zeros((nb, nr), dtype=torch.long, device=device)
        n1 = torch.zeros((nb, nr), dtype=torch.long, device=device)
        bud = m.new_full((nb,), b_init)
        idx = torch.arange(nb, device=device)

        td = torch.randint(0, max(1, b_init - 1), (nb,), generator=rng).to(device)
        with torch.no_grad():
            for ps in range(max(0, b_init - 2)):
                leg = cost <= bud[:, None]
                live = (td > ps) & (leg.sum(dim=1) >= 2)
                if not live.any():
                    break
                rl, cl, _, _ = belief_net.forward_with_cells(m, bank, n0, n1, ce, cn, cost)
                pk = _amortized_corr_rollout_score(m, rl.sigmoid(), cl.softmax(-1), cost, leg).argmax(dim=1)
                nb_new = bud - cost[idx, pk] * live.long()
                com = live & ((cost <= nb_new[:, None]).sum(dim=1) >= 2)
                fl = (torch.rand(nb, generator=rng).to(device) < teps[idx, pk]).float()
                ob = (m[idx, pk, h].float() + fl) % 2.0
                n1[idx, pk] += (com & (ob > 0.5)).long()
                n0[idx, pk] += (com & (ob <= 0.5)).long()
                bud = torch.where(com, nb_new, bud)

            legal = cost <= bud[:, None]
            rl_now, cl_now, cells_now, _ = belief_net.forward_with_cells(m, bank, n0, n1, ce, cn, cost)
            rp_now, cp_now = rl_now.sigmoid(), cl_now.softmax(dim=-1)
            heur_sc = _amortized_corr_rollout_score(m, rp_now, cp_now, cost, legal)
            top1 = heur_sc.argmax(dim=1)
            u_r = torch.rand(nb, nr, generator=rng).to(device).masked_fill(~legal, -1.0)
            rpair = u_r.topk(2, dim=1).indices
            alt = torch.where(rpair[:, 0] != top1, rpair[:, 0], rpair[:, 1])
            pair_h = torch.stack((top1, alt), dim=1)
            top2 = torch.where((torch.arange(nb, device=device) % 2 == 0)[:, None], pair_h, rpair)

            k_mc = 4
            r_est = torch.zeros((nb, 2), dtype=torch.float32, device=device)
            for aj in range(2):
                mk = m.repeat_interleave(k_mc, 0)
                ck = cost.repeat_interleave(k_mc, 0)
                bkk = bank.repeat_interleave(k_mc, 0)
                ek = teps.repeat_interleave(k_mc, 0)
                cek = ce.repeat_interleave(k_mc, 0)
                cnk = cn.repeat_interleave(k_mc, 0)
                hk = h.repeat_interleave(k_mc, 0)
                n0k = n0.repeat_interleave(k_mc, 0).clone()
                n1k = n1.repeat_interleave(k_mc, 0).clone()
                bk = bud.repeat_interleave(k_mc, 0).clone()
                ak = top2[:, aj].repeat_interleave(k_mc, 0)
                ik = torch.arange(nb * k_mc, device=device)

                fl = (torch.rand(nb * k_mc, generator=rng).to(device) < ek[ik, ak]).float()
                ob = (mk[ik, ak, hk].float() + fl) % 2.0
                n1k[ik, ak] += (ob > 0.5).long()
                n0k[ik, ak] += (ob <= 0.5).long()
                bk = bk - ck[ik, ak]

                for _ in range(b_init - 1):
                    lg = ck <= bk[:, None]
                    lv = lg.any(dim=1)
                    if not lv.any():
                        break
                    rlk, clk, _, _ = belief_net.forward_with_cells(mk, bkk, n0k, n1k, cek, cnk, ck)
                    pk = _amortized_corr_rollout_score(mk, rlk.sigmoid(), clk.softmax(-1), ck, lg).argmax(dim=1)
                    fl = (torch.rand(nb * k_mc, generator=rng).to(device) < ek[ik, pk]).float()
                    ob = (mk[ik, pk, hk].float() + fl) % 2.0
                    n1k[ik, pk] += (lv & (ob > 0.5)).long()
                    n0k[ik, pk] += (lv & (ob <= 0.5)).long()
                    bk = bk - ck[ik, pk] * lv.long()

                _, cl_end = belief_net(mk, bkk, n0k, n1k, cek, cnk, ck)
                cp_end = cl_end.softmax(dim=-1)
                # Shaped posterior-blended reward on true secret hk (improper probability score; belief net is frozen)
                rb = 0.5 * (cp_end.argmax(dim=-1) == hk).float() + 0.5 * cp_end[ik, hk]
                r_est[:, aj] = rb.view(nb, k_mc).mean(dim=1)

        logits, v_pred = planner(m, bank, n0, n1, ce, cn, cells_now, rp_now, cp_now, cost, bud, legal)
        qp = logits.gather(1, top2)
        diff = r_est[:, 0] - r_est[:, 1]
        loss_bce = F.binary_cross_entropy_with_logits(qp, r_est.clamp(0.0, 1.0))
        hd = diff.abs() > 0.005
        if hd.any():
            wd = (diff[hd].abs() * float(nr)).clamp(0.25, 4.0)
            loss_rk = (wd * F.softplus(-diff[hd].sign() * (qp[hd, 0] - qp[hd, 1]))).mean()
        else:
            loss_rk = logits.new_tensor(0.0)
        loss = loss_bce + 0.75 * loss_rk + 0.50 * F.smooth_l1_loss(v_pred, r_est.max(dim=1).values)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(planner.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()

    # Stage 2: Stabilized G=8 RLOO with Rao-Blackwellized posterior reward + KL anchor to Stage-1 PI
    ref_planner = copy.deepcopy(planner).eval().requires_grad_(False)
    opt_rl = torch.optim.AdamW(planner.parameters(), lr=0.00025, weight_decay=0.01)
    warm_rl = max(1, round(rloo_steps * 0.06))
    for step in range(1, rloo_steps + 1):
        u = max(0.0, (step - warm_rl) / max(rloo_steps - warm_rl, 1))
        opt_rl.param_groups[0]["lr"] = 0.00025 * min(step / warm_rl, 1.0) * (0.55 + 0.45 * math.cos(math.pi * u))
        nr, b_init, creg, kc, cc = specs[step % len(specs)]
        n_b = 4 if nr <= 8 else 2
        m, cost, bank, _, teps, ce, cn = sample_corr_bank_boards(n_b, nr, nr, rng, creg, 2, kc, cc)
        h = torch.randint(nr, (n_b,), generator=rng)
        rew, logp, ent, kl = simulate_corr_episodes(
            belief_net, planner, ref_planner,
            m.repeat_interleave(8, 0).to(device), cost.repeat_interleave(8, 0).to(device),
            bank.repeat_interleave(8, 0).to(device), teps.repeat_interleave(8, 0).to(device),
            ce.repeat_interleave(8, 0).to(device), cn.repeat_interleave(8, 0).to(device),
            h.repeat_interleave(8, 0).to(device), b_init, rng, temperature=0.60,
        )
        adv = rloo_advantages(rew.view(n_b, 8)).flatten()
        loss = -(adv.detach() * logp).mean() - 0.003 * ent.mean() + 0.03 * kl.mean()
        opt_rl.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(planner.parameters(), 1.0, error_if_nonfinite=True)
        opt_rl.step()

    elapsed = time.perf_counter() - t0
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "seed": seed,
            "train_sec": round(elapsed, 2),
            "params": sum(p.numel() for p in planner.parameters()),
            "model": {k: v.detach().cpu() for k, v in planner.state_dict().items()},
        },
        ckpt_dir / f"corr_planner_dp_free-seed{seed}.pt",
    )
    planner.eval()
    return planner, elapsed


@torch.no_grad()
def evaluate_corr_neural_exact_tree(
    belief_net: CorrBankBeliefNet,
    planner: CorrBankPlanner,
    m: torch.Tensor,
    cost: torch.Tensor,
    bank: torch.Tensor,
    cal_eq: torch.Tensor,
    cal_neq: torch.Tensor,
    budget: int,
    n_banks: int,
    device: torch.device,
) -> dict[str, float]:
    """Exact expected accuracy & matched latency of amortized zero-input-eps 0-search neural policy under correlated physics."""
    m_rows = m.tolist()
    n_rows, n_cols = len(m_rows), len(m_rows[0])
    costs = [int(c) for c in cost.tolist()]
    banks = [int(b) for b in bank.tolist()]
    jp0 = init_corr_joint_p(n_cols, banks, [int(x) for x in cal_eq.tolist()], [int(x) for x in cal_neq.tolist()], n_banks)

    m_b = m.unsqueeze(0).to(device); c_b = cost.unsqueeze(0).to(device)
    bk_b = bank.unsqueeze(0).to(device); ce_b = cal_eq.unsqueeze(0).to(device); cn_b = cal_neq.unsqueeze(0).to(device)
    dec_cache: dict[tuple[tuple[int, ...], tuple[int, ...], int], tuple[int, int, float]] = {}

    def decide(n0_t: tuple[int, ...], n1_t: tuple[int, ...], b: int) -> tuple[int, int, float]:
        ck = (n0_t, n1_t, b)
        hit = dec_cache.get(ck)
        if hit is not None:
            return hit
        t0 = time.perf_counter()
        n0_b = torch.tensor([list(n0_t)], dtype=torch.long, device=device)
        n1_b = torch.tensor([list(n1_t)], dtype=torch.long, device=device)
        rl, cl, cells, _ = belief_net.forward_with_cells(m_b, bk_b, n0_b, n1_b, ce_b, cn_b, c_b)
        rp, cp = rl.sigmoid(), cl.softmax(dim=-1)
        commit_col = int(cp[0].argmax().item())
        legal_rows = [r for r in range(n_rows) if costs[r] <= b]
        if not legal_rows or b <= 0:
            res = (-1, commit_col, (time.perf_counter() - t0) * 1000.0)
            dec_cache[ck] = res
            return res
        b_t = torch.tensor([b], dtype=torch.long, device=device)
        legal = c_b <= b_t[:, None]
        logits, _ = planner(m_b, bk_b, n0_b, n1_b, ce_b, cn_b, cells, rp, cp, c_b, b_t, legal)
        sc = logits[0].detach().cpu().tolist()
        act = max(legal_rows, key=lambda r: sc[r])
        res = (act, commit_col, (time.perf_counter() - t0) * 1000.0)
        dec_cache[ck] = res
        return res

    def rec(n0_t: tuple[int, ...], n1_t: tuple[int, ...], b: int, true_jp: list[float]) -> tuple[float, float]:
        act, commit_col, ms = decide(n0_t, n1_t, b)
        if act < 0:
            cm = _col_marg_from_joint(true_jp, n_cols, n_banks)
            return cm[commit_col], ms
        c0, c1 = n0_t[act], n1_t[act]
        q1, jp1, jp0 = exact_corr_step_posterior(true_jp, m_rows[act], banks[act], n_banks)
        nb = b - costs[act]
        r1, ms1 = rec(n0_t, n1_t[:act] + (c1 + 1,) + n1_t[act + 1 :], nb, jp1)
        r0, ms0 = rec(n0_t[:act] + (c0 + 1,) + n0_t[act + 1 :], n1_t, nb, jp0)
        return q1 * r1 + (1.0 - q1) * r0, ms + q1 * ms1 + (1.0 - q1) * ms0

    z = tuple([0] * n_rows)
    ret, exp_ms = rec(z, z, budget, jp0)
    return {"expected_return": ret, "expected_latency_ms": exp_ms}


@torch.no_grad()
def evaluate_corr_learned_belief_1step(
    belief_net: CorrBankBeliefNet,
    m: torch.Tensor,
    cost: torch.Tensor,
    bank: torch.Tensor,
    cal_eq: torch.Tensor,
    cal_neq: torch.Tensor,
    budget: int,
    n_banks: int,
    device: torch.device,
) -> dict[str, float]:
    """1-step VOI+EIG_tie planning directly over frozen `CorrBankBeliefNet` (0 exact Bayes, 0 DP, 0 eps inputs)."""
    m_rows = m.tolist()
    n_rows, n_cols = len(m_rows), len(m_rows[0])
    costs = [int(c) for c in cost.tolist()]
    banks = [int(b) for b in bank.tolist()]
    jp0 = init_corr_joint_p(n_cols, banks, [int(x) for x in cal_eq.tolist()], [int(x) for x in cal_neq.tolist()], n_banks)

    m_1 = m.unsqueeze(0).to(device)
    c_1 = cost.unsqueeze(0).to(device)
    bk_1 = bank.unsqueeze(0).to(device)
    ce_1 = cal_eq.unsqueeze(0).to(device)
    cn_1 = cal_neq.unsqueeze(0).to(device)
    dec_cache: dict[tuple[tuple[int, ...], tuple[int, ...], int], tuple[int, int, float]] = {}

    def decide(n0_t: tuple[int, ...], n1_t: tuple[int, ...], b: int) -> tuple[int, int, float]:
        ck = (n0_t, n1_t, b)
        hit = dec_cache.get(ck)
        if hit is not None:
            return hit
        t0 = time.perf_counter()
        n0_1 = torch.tensor([list(n0_t)], dtype=torch.long, device=device)
        n1_1 = torch.tensor([list(n1_t)], dtype=torch.long, device=device)
        rl0, cl0 = belief_net(m_1, bk_1, n0_1, n1_1, ce_1, cn_1, c_1)
        rp0 = rl0.sigmoid()[0].tolist()
        cp0 = cl0.softmax(dim=-1)[0].tolist()
        commit_col = max(range(n_cols), key=lambda h: cp0[h])
        leg = [r for r in range(n_rows) if costs[r] <= b]
        if not leg or b <= 0:
            res = (-1, commit_col, (time.perf_counter() - t0) * 1000.0)
            dec_cache[ck] = res
            return res

        k = len(leg)
        n0_b = n0_1.repeat(2 * k, 1)
        n1_b = n1_1.repeat(2 * k, 1)
        for j, r in enumerate(leg):
            n1_b[2 * j, r] += 1
            n0_b[2 * j + 1, r] += 1
        _, cl_next = belief_net(
            m_1.expand(2 * k, -1, -1),
            bk_1.expand(2 * k, -1),
            n0_b,
            n1_b,
            ce_1.expand(2 * k, -1),
            cn_1.expand(2 * k, -1),
            c_1.expand(2 * k, -1),
        )
        cp_next = cl_next.softmax(dim=-1).tolist()

        mp0 = max(cp0)
        h0_c = -sum(x * math.log(x) for x in cp0 if x > 1e-12)
        best_sc = (-1e9, -1e9)
        best_r = leg[0]
        for j, r in enumerate(leg):
            q1 = rp0[r]
            p1 = cp_next[2 * j]
            p0 = cp_next[2 * j + 1]
            voi = (q1 * max(p1) + (1.0 - q1) * max(p0) - mp0) / costs[r]
            h1 = -sum(x * math.log(x) for x in p1 if x > 1e-12)
            h0 = -sum(x * math.log(x) for x in p0 if x > 1e-12)
            eig = (h0_c - (q1 * h1 + (1.0 - q1) * h0)) / (math.log(2.0) * costs[r])
            # Round neural VOI at 1e-3 so tiny neural noise on flat-VOI roots cleanly falls back to EIG
            sc = (round(voi, 3), eig)
            if sc > best_sc:
                best_sc = sc
                best_r = r
        res = (best_r, commit_col, (time.perf_counter() - t0) * 1000.0)
        dec_cache[ck] = res
        return res

    def rec(n0_t: tuple[int, ...], n1_t: tuple[int, ...], b: int, true_jp: list[float]) -> tuple[float, float]:
        act, commit_col, ms = decide(n0_t, n1_t, b)
        if act < 0:
            cm = _col_marg_from_joint(true_jp, n_cols, n_banks)
            return cm[commit_col], ms
        c0, c1 = n0_t[act], n1_t[act]
        q1, jp1, jp0 = exact_corr_step_posterior(true_jp, m_rows[act], banks[act], n_banks)
        nb = b - costs[act]
        r1, ms1 = rec(n0_t, n1_t[:act] + (c1 + 1,) + n1_t[act + 1 :], nb, jp1)
        r0, ms0 = rec(n0_t[:act] + (c0 + 1,) + n0_t[act + 1 :], n1_t, nb, jp0)
        return q1 * r1 + (1.0 - q1) * r0, ms + q1 * ms1 + (1.0 - q1) * ms0

    z = tuple([0] * n_rows)
    ret, exp_ms = rec(z, z, budget, jp0)
    return {"expected_return": ret, "expected_latency_ms": exp_ms}


@torch.no_grad()
def evaluate_corr_dp_decomposition(
    models: list[tuple[int, CorrBankBeliefNet, nn.Linear, CorrBankPlanner]],
    n_boards: int = 128,
    seed: int = 8100001,
    device: torch.device = torch.device("cpu"),
) -> list[dict]:
    """Decompose the 8x8_bank2_cold_b5 Exact DP gap into terminal belief error vs. planner action error + repeat rates."""
    ms, cs, bks, _, _, ces, cns = sample_corr_bank_boards(
        n_boards, 8, 8, torch.Generator().manual_seed(seed), cost_regime="uniform", n_banks=2, k_cal_single=0, cost_coupled=False
    )
    digest = _corr_boards_digest(ms, cs, bks, ces, cns)

    dp_pols: list[dict] = []
    dp_vals: list[float] = []
    dp_rep_any: list[float] = []
    dp_rep_step2: list[float] = []
    z = (0,) * 8
    for i in range(n_boards):
        m_rows = ms[i].tolist()
        banks = bks[i].tolist()
        jp0 = init_corr_joint_p(8, banks, ces[i].tolist(), cns[i].tolist(), 2)
        memo: dict[tuple[tuple[int, ...], tuple[int, ...], int], float] = {}
        pol: dict[tuple[tuple[int, ...], tuple[int, ...], int], int] = {}

        def rec(n0_t, n1_t, b, jp):
            ck = (n0_t, n1_t, b)
            hit = memo.get(ck)
            if hit is not None:
                return hit
            best = max(_col_marg_from_joint(jp, 8, 2))
            best_a = -1
            if b > 0:
                for r in range(8):
                    q1, p1, p0 = exact_corr_step_posterior(jp, m_rows[r], banks[r], 2)
                    v = (
                        q1 * rec(n0_t, n1_t[:r] + (n1_t[r] + 1,) + n1_t[r + 1 :], b - 1, p1)
                        + (1.0 - q1) * rec(n0_t[:r] + (n0_t[r] + 1,) + n0_t[r + 1 :], n1_t, b - 1, p0)
                    )
                    if v > best:
                        best = v
                        best_a = r
            memo[ck] = best
            pol[ck] = best_a
            return best

        dp_vals.append(rec(z, z, 5, jp0))
        dp_pols.append(pol)

        def rep_dp(n0_t, n1_t, b, jp, hr, s2):
            a = pol[(n0_t, n1_t, b)]
            if a < 0:
                return (1.0 if hr else 0.0), s2
            q1, p1, p0 = exact_corr_step_posterior(jp, m_rows[a], banks[a], 2)
            is_r = (n0_t[a] + n1_t[a]) >= 1
            ns2 = (1.0 if is_r else 0.0) if b == 4 else s2
            r1, t1 = rep_dp(n0_t, n1_t[:a] + (n1_t[a] + 1,) + n1_t[a + 1 :], b - 1, p1, hr or is_r, ns2)
            r0, t0 = rep_dp(n0_t[:a] + (n0_t[a] + 1,) + n0_t[a + 1 :], n1_t, b - 1, p0, hr or is_r, ns2)
            return q1 * r1 + (1.0 - q1) * r0, q1 * t1 + (1.0 - q1) * t0

        ra, rs2 = rep_dp(z, z, 5, jp0, False, 0.0)
        dp_rep_any.append(ra)
        dp_rep_step2.append(rs2)

    dp_mean = statistics.mean(dp_vals)
    dp_ra_m = statistics.mean(dp_rep_any)
    dp_s2_m = statistics.mean(dp_rep_step2)

    rows: list[dict] = []
    for sid, bnet, _, pln in models:
        r_nn0, r_nn_ex, r_dp_nn, rep_any, rep_s2 = [], [], [], [], []
        for i in range(n_boards):
            m_rows = ms[i].tolist()
            banks = bks[i].tolist()
            jp0 = init_corr_joint_p(8, banks, ces[i].tolist(), cns[i].tolist(), 2)
            m_b = ms[i : i + 1].to(device)
            c_b = cs[i : i + 1].to(device)
            bk_b = bks[i : i + 1].to(device)
            ce_b = ces[i : i + 1].to(device)
            cn_b = cns[i : i + 1].to(device)
            dec_c: dict = {}

            def decide_nn(n0_t, n1_t, b):
                ck = (n0_t, n1_t, b)
                if ck not in dec_c:
                    n0_b = torch.tensor([list(n0_t)], dtype=torch.long, device=device)
                    n1_b = torch.tensor([list(n1_t)], dtype=torch.long, device=device)
                    rl, cl, cells, _ = bnet.forward_with_cells(m_b, bk_b, n0_b, n1_b, ce_b, cn_b, c_b)
                    rp, cp = rl.sigmoid(), cl.softmax(dim=-1)
                    commit = int(cp[0].argmax().item())
                    if b <= 0:
                        dec_c[ck] = (-1, commit)
                    else:
                        bt = torch.tensor([b], dtype=torch.long, device=device)
                        lg, _ = pln(m_b, bk_b, n0_b, n1_b, ce_b, cn_b, cells, rp, cp, c_b, bt, c_b <= bt[:, None])
                        dec_c[ck] = (int(lg[0].argmax().item()), commit)
                return dec_c[ck]

            def eval_nn(n0_t, n1_t, b, jp, hr, s2):
                a, cc = decide_nn(n0_t, n1_t, b)
                if a < 0:
                    cm = _col_marg_from_joint(jp, 8, 2)
                    return cm[cc], max(cm), (1.0 if hr else 0.0), s2
                q1, p1, p0 = exact_corr_step_posterior(jp, m_rows[a], banks[a], 2)
                is_r = (n0_t[a] + n1_t[a]) >= 1
                ns2 = (1.0 if is_r else 0.0) if b == 4 else s2
                a1, e1, r1, s1 = eval_nn(n0_t, n1_t[:a] + (n1_t[a] + 1,) + n1_t[a + 1 :], b - 1, p1, hr or is_r, ns2)
                a0, e0, r0, s0 = eval_nn(n0_t[:a] + (n0_t[a] + 1,) + n0_t[a + 1 :], n1_t, b - 1, p0, hr or is_r, ns2)
                return q1 * a1 + (1.0 - q1) * a0, q1 * e1 + (1.0 - q1) * e0, q1 * r1 + (1.0 - q1) * r0, q1 * s1 + (1.0 - q1) * s0

            rn, rex, pra, ps2 = eval_nn(z, z, 5, jp0, False, 0.0)
            r_nn0.append(rn)
            r_nn_ex.append(rex)
            rep_any.append(pra)
            rep_s2.append(ps2)

            pol = dp_pols[i]

            def eval_dp_nn(n0_t, n1_t, b, jp):
                a = pol[(n0_t, n1_t, b)]
                if a < 0:
                    n0_b = torch.tensor([list(n0_t)], dtype=torch.long, device=device)
                    n1_b = torch.tensor([list(n1_t)], dtype=torch.long, device=device)
                    _, cl = bnet(m_b, bk_b, n0_b, n1_b, ce_b, cn_b, c_b)
                    cm = _col_marg_from_joint(jp, 8, 2)
                    return cm[int(cl[0].argmax().item())]
                q1, p1, p0 = exact_corr_step_posterior(jp, m_rows[a], banks[a], 2)
                return (
                    q1 * eval_dp_nn(n0_t, n1_t[:a] + (n1_t[a] + 1,) + n1_t[a + 1 :], b - 1, p1)
                    + (1.0 - q1) * eval_dp_nn(n0_t[:a] + (n0_t[a] + 1,) + n0_t[a + 1 :], n1_t, b - 1, p0)
                )

            r_dp_nn.append(eval_dp_nn(z, z, 5, jp0))

        m_nn0 = statistics.mean(r_nn0)
        m_nn_ex = statistics.mean(r_nn_ex)
        m_dp_nn = statistics.mean(r_dp_nn)
        row = {
            "seed": sid,
            "suite": "8x8_bank2_cold_b5",
            "boards_sha256": digest,
            "n_boards": n_boards,
            "exact_dp_ret": round(dp_mean, 5),
            "exact_dp_repeat_any": round(dp_ra_m, 4),
            "exact_dp_step2_repeat": round(dp_s2_m, 4),
            "dp_act_nn_commit_ret": round(m_dp_nn, 5),
            "dp_traj_terminal_belief_gap_pp": round((dp_mean - m_dp_nn) * 100.0, 3),
            "nn_act_exact_commit_ret": round(m_nn_ex, 5),
            "nn_traj_terminal_belief_gap_pp": round((m_nn_ex - m_nn0) * 100.0, 3),
            "pure_planner_action_gap_pp": round((dp_mean - m_nn_ex) * 100.0, 3),
            "nn0_ret": round(m_nn0, 5),
            "nn0_repeat_any": round(statistics.mean(rep_any), 4),
            "nn0_step2_repeat": round(statistics.mean(rep_s2), 4),
        }
        rows.append(row)
        print(
            f"DPDecomp s={sid} | NN0 {m_nn0*100:5.2f}% | NN_act+ExCommit {m_nn_ex*100:5.2f}% "
            f"| DP_act+NNCommit {m_dp_nn*100:5.2f}% (bel_err {(dp_mean-m_dp_nn)*100:+.2f}pp) "
            f"| PurePlanGap {(dp_mean-m_nn_ex)*100:+.2f}pp | rep_any {row['nn0_repeat_any']*100:4.1f}% "
            f"| step2_rep {row['nn0_step2_repeat']*100:4.1f}% (vs DP {dp_s2_m*100:4.1f}%)",
            flush=True,
        )
    return rows


def evaluate_seed11_probe_refit_audit(
    bnet: CorrBankBeliefNet,
    pln: CorrBankPlanner,
    device: torch.device = torch.device("cpu"),
) -> list[dict]:
    """Audit Seed 11 readout hypothesis: 5 linear probe refits + 1 nonlinear 2-layer MLP probe on frozen embeddings."""
    rows: list[dict] = []
    for ps in (11, 101, 202, 303, 404):
        pr = fit_corr_frozen_probe(bnet, ps, device)
        cr = evaluate_zero_obs_cross_row_intervention(bnet, pr, pln, n_boards=1024, seed=8390001, device=device)
        rows.append(
            {
                "seed": 11,
                "probe_type": "linear_65p",
                "probe_seed": ps,
                "probe_trust_corrob": cr["probe_trust_corrob"],
                "probe_trust_contra": cr["probe_trust_contra"],
                "delta_probe_mean": cr["delta_probe_mean"],
                "probe_sign_concordance": cr["probe_sign_concordance"],
                "delta_pick_target_bank": cr["delta_pick_target_bank"],
            }
        )

    # Nonlinear 2-layer MLP probe on IDENTICAL frozen Seed-11 embeddings (tests linear readout vs distributed encoding)
    bnet.eval()
    rng = torch.Generator().manual_seed(770011)
    xs, ys = [], []
    with torch.no_grad():
        for nr, ts, kc, creg in [(8, 3, 0, "uniform"), (8, 3, 0, "mixed"), (8, 2, 2, "mixed"), (6, 3, 0, "uniform")]:
            m, cost, bank, n0, n1, ce, cn, _, _, is_c = sample_corr_belief_batch(128, nr, nr, ts, kc, rng, creg, 2)
            _, _, _, remb = bnet.forward_with_cells(
                m.to(device), bank.to(device), n0.to(device), n1.to(device), ce.to(device), cn.to(device), cost.to(device)
            )
            xs.append(remb.reshape(-1, bnet.d).cpu())
            ys.append(is_c.float().reshape(-1).cpu())
    X = torch.cat(xs, dim=0).to(device)
    Y = torch.cat(ys, dim=0).to(device)
    torch.manual_seed(11)
    mlp = nn.Sequential(nn.Linear(bnet.d, 32), nn.GELU(), nn.Linear(32, 1)).to(device)
    opt = torch.optim.AdamW(mlp.parameters(), lr=0.02, weight_decay=1e-3)
    for _ in range(250):
        loss = F.binary_cross_entropy_with_logits(mlp(X).squeeze(-1), Y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    mlp.eval().requires_grad_(False)
    cr_mlp = evaluate_zero_obs_cross_row_intervention(bnet, mlp, pln, n_boards=1024, seed=8390001, device=device)  # type: ignore[arg-type]
    rows.append(
        {
            "seed": 11,
            "probe_type": "mlp_64_32_1",
            "probe_seed": 11,
            "probe_trust_corrob": cr_mlp["probe_trust_corrob"],
            "probe_trust_contra": cr_mlp["probe_trust_contra"],
            "delta_probe_mean": cr_mlp["delta_probe_mean"],
            "probe_sign_concordance": cr_mlp["probe_sign_concordance"],
            "delta_pick_target_bank": cr_mlp["delta_pick_target_bank"],
        }
    )
    return rows


def _eval_corr_suites(
    models: list[tuple[int, CorrBankBeliefNet, nn.Linear, CorrBankPlanner]],
    suites: list[tuple[str, int, int, int, str, int, int, bool, int]],
    n_boards: int,
    device: torch.device,
) -> tuple[list[dict], dict]:
    rows: list[dict] = []
    raw: dict[str, dict] = {}
    for sname, nr, nc, bud, creg, nbk, kc, cc, bseed in suites:
        ms, cs, bks, _, _, ces, cns = sample_corr_bank_boards(
            n_boards, nr, nc, torch.Generator().manual_seed(bseed),
            cost_regime=creg, n_banks=nbk, k_cal_single=kc, cost_coupled=cc,
        )
        digest = _corr_boards_digest(ms, cs, bks, ces, cns)

        naive_r, indep_r, wide_r, bg0_r, bg12_r, bgdp_r, oracle_r, dp_r = [], [], [], [], [], [], [], []
        indep_ms, wide_ms, bg0_ms, bg12_ms, bgdp_ms, oracle_ms, dp_ms, dp_st = [], [], [], [], [], [], [], []
        for i in range(n_boards):
            e_nv = evaluate_classical_on_corr(ms[i], cs[i], bks[i], ces[i], cns[i], bud, "naive", nbk, 12, 3)
            e_in = evaluate_classical_on_corr(ms[i], cs[i], bks[i], ces[i], cns[i], bud, "indep", nbk, 12, 3)
            e_wd = evaluate_classical_on_corr(ms[i], cs[i], bks[i], ces[i], cns[i], bud, "indep_wide", nbk, 12, nr)
            e_bg0 = evaluate_bankgrid_on_corr(ms[i], cs[i], bks[i], ces[i], cns[i], bud, "0search", nbk, 0, 3)
            e_bg12 = evaluate_bankgrid_on_corr(ms[i], cs[i], bks[i], ces[i], cns[i], bud, "s12", nbk, 12, 3)
            e_bgdp = evaluate_bankgrid_on_corr(ms[i], cs[i], bks[i], ces[i], cns[i], bud, "dp", nbk, 12, 3)
            e_or = evaluate_classical_on_corr(ms[i], cs[i], bks[i], ces[i], cns[i], bud, "oracle_prior", nbk, 12, 3)
            v_dp, st_dp, ms_dp = solve_exact_corr_dp(ms[i], cs[i], bks[i], ces[i], cns[i], bud, nbk)
            naive_r.append(e_nv["expected_return"])
            indep_r.append(e_in["expected_return"]); indep_ms.append(e_in["expected_latency_ms"])
            wide_r.append(e_wd["expected_return"]); wide_ms.append(e_wd["expected_latency_ms"])
            bg0_r.append(e_bg0["expected_return"]); bg0_ms.append(e_bg0["expected_latency_ms"])
            bg12_r.append(e_bg12["expected_return"]); bg12_ms.append(e_bg12["expected_latency_ms"])
            bgdp_r.append(e_bgdp["expected_return"]); bgdp_ms.append(e_bgdp["expected_latency_ms"])
            oracle_r.append(e_or["expected_return"]); oracle_ms.append(e_or["expected_latency_ms"])
            dp_r.append(v_dp); dp_st.append(st_dp); dp_ms.append(ms_dp)

        ps_scores: dict[str, list[float]] = {}
        ps_lb1: dict[str, list[float]] = {}
        all_n_ms: list[float] = []
        all_lb1_ms: list[float] = []
        for sid, bnet, _, pln in models:
            sr, sm = [], []
            lr, lm = [], []
            for i in range(n_boards):
                ev = evaluate_corr_neural_exact_tree(bnet, pln, ms[i], cs[i], bks[i], ces[i], cns[i], bud, nbk, device)
                sr.append(ev["expected_return"]); sm.append(ev["expected_latency_ms"])
                el = evaluate_corr_learned_belief_1step(bnet, ms[i], cs[i], bks[i], ces[i], cns[i], bud, nbk, device)
                lr.append(el["expected_return"]); lm.append(el["expected_latency_ms"])
            ps_scores[str(sid)] = sr
            ps_lb1[str(sid)] = lr
            all_n_ms.extend(sm)
            all_lb1_ms.extend(lm)

        seed_ids = [m[0] for m in models]
        ps_list = [ps_scores[str(s)] for s in seed_ids]
        lb1_list = [ps_lb1[str(s)] for s in seed_ids]
        n_board_means = [statistics.mean(ps_list[k][i] for k in range(len(models))) for i in range(n_boards)]
        lb1_board_means = [statistics.mean(lb1_list[k][i] for k in range(len(models))) for i in range(n_boards)]
        wide_mean = statistics.mean(wide_r)
        indep_mean = statistics.mean(indep_r)
        bg0_mean = statistics.mean(bg0_r)
        bg12_mean = statistics.mean(bg12_r)
        bgdp_mean = statistics.mean(bgdp_r)
        n_wins_indep = sum(1 for arr in ps_list if statistics.mean(arr) > max(indep_mean, wide_mean))
        n_wins_bg12 = sum(1 for arr in ps_list if statistics.mean(arr) > bg12_mean)
        lb1_wins_bg12 = sum(1 for arr in lb1_list if statistics.mean(arr) > bg12_mean)

        _, lo_bi, hi_bi = paired_bootstrap_ci([n_board_means[i] - indep_r[i] for i in range(n_boards)])
        _, lo_bw, hi_bw = paired_bootstrap_ci([n_board_means[i] - wide_r[i] for i in range(n_boards)])
        _, lo_cw, hi_cw = crossed_seed_board_bootstrap_ci(ps_list, wide_r)
        _, lo_bg0, hi_bg0 = paired_bootstrap_ci([n_board_means[i] - bg0_r[i] for i in range(n_boards)])
        _, lo_bg12, hi_bg12 = paired_bootstrap_ci([n_board_means[i] - bg12_r[i] for i in range(n_boards)])
        _, lo_cbg12, hi_cbg12 = crossed_seed_board_bootstrap_ci(ps_list, bg12_r)
        _, lo_tbg12, hi_tbg12 = seed_level_paired_t_ci(ps_list, bg12_r)
        _, lo_bgdp, hi_bgdp = paired_bootstrap_ci([n_board_means[i] - bgdp_r[i] for i in range(n_boards)])
        _, lo_lb_bg12, hi_lb_bg12 = paired_bootstrap_ci([lb1_board_means[i] - bg12_r[i] for i in range(n_boards)])
        _, lo_clb_bg12, hi_clb_bg12 = crossed_seed_board_bootstrap_ci(lb1_list, bg12_r)
        _, lo_bo, hi_bo = paired_bootstrap_ci([n_board_means[i] - oracle_r[i] for i in range(n_boards)])

        row = {
            "suite": sname,
            "boards_sha256": digest,
            "size": f"{nr}x{nc}",
            "n_banks": nbk,
            "budget": bud,
            "cost_regime": creg,
            "k_cal_single": kc,
            "n_boards": n_boards,
            "exact_dp_n_boards": n_boards,
            "n_seeds": len(models),
            "naive_fixed_eps_voi_eig_srch12_ret": round(statistics.mean(naive_r), 5),
            "indep_marg_voi_eig_srch12_ret": round(indep_mean, 5),
            "indep_marg_voi_eig_srch12_med_ms": round(statistics.median(indep_ms), 3),
            "indep_marg_wide_voi_eig_srch12_ret": round(wide_mean, 5),
            "indep_marg_wide_voi_eig_srch12_med_ms": round(statistics.median(wide_ms), 3),
            "bankgrid_0search_ret": round(bg0_mean, 5),
            "bankgrid_0search_med_ms": round(statistics.median(bg0_ms), 3),
            "bankgrid_voi_eig_srch12_ret": round(bg12_mean, 5),
            "bankgrid_voi_eig_srch12_med_ms": round(statistics.median(bg12_ms), 3),
            "bankgrid_dp_ret": round(bgdp_mean, 5),
            "bankgrid_dp_med_ms": round(statistics.median(bgdp_ms), 3),
            "dp_free_corr_0search_ret": round(statistics.mean(n_board_means), 5),
            "dp_free_corr_0search_min_seed": round(min(statistics.mean(a) for a in ps_list), 5),
            "dp_free_corr_0search_max_seed": round(max(statistics.mean(a) for a in ps_list), 5),
            "dp_free_corr_0search_med_ms": round(statistics.median(all_n_ms), 3),
            "dp_free_corr_0search_mean_ms": round(statistics.mean(all_n_ms), 3),
            "dp_free_corr_0search_p95_ms": round(_pct95(all_n_ms), 3),
            "learned_belief_1step_ret": round(statistics.mean(lb1_board_means), 5),
            "learned_belief_1step_min_seed": round(min(statistics.mean(a) for a in lb1_list), 5),
            "learned_belief_1step_max_seed": round(max(statistics.mean(a) for a in lb1_list), 5),
            "learned_belief_1step_med_ms": round(statistics.median(all_lb1_ms), 3),
            "seeds_beating_best_indep": f"{n_wins_indep}/{len(models)}",
            "seeds_beating_bankgrid_srch12": f"{n_wins_bg12}/{len(models)}",
            "lb1_seeds_beating_bankgrid_srch12": f"{lb1_wins_bg12}/{len(models)}",
            "oracle_prior_corr_voi_eig_srch12_ret": round(statistics.mean(oracle_r), 5),
            "oracle_prior_corr_voi_eig_srch12_med_ms": round(statistics.median(oracle_ms), 3),
            "exact_joint_corr_dp_ret": round(statistics.mean(dp_r), 5),
            "exact_joint_corr_dp_med_ms": round(statistics.median(dp_ms), 3),
            "exact_joint_corr_dp_mean_ms": round(statistics.mean(dp_ms), 3),
            "exact_joint_corr_dp_p95_ms": round(_pct95(dp_ms), 3),
            "exact_joint_corr_dp_states": round(statistics.mean(dp_st), 1),
            "ci95_neural0_vs_indep_pp": _fmt_ci(lo_bi, hi_bi),
            "ci95_neural0_vs_wide_pp": _fmt_ci(lo_bw, hi_bw),
            "ci95_crossed_neural0_vs_wide_pp": _fmt_ci(lo_cw, hi_cw),
            "ci95_neural0_vs_bankgrid0_pp": _fmt_ci(lo_bg0, hi_bg0),
            "ci95_neural0_vs_bankgrid12_pp": _fmt_ci(lo_bg12, hi_bg12),
            "ci95_crossed_neural0_vs_bankgrid12_pp": _fmt_ci(lo_cbg12, hi_cbg12),
            "ci95_seed_t_neural0_vs_bankgrid12_pp": _fmt_ci(lo_tbg12, hi_tbg12),
            "ci95_neural0_vs_bankgrid_dp_pp": _fmt_ci(lo_bgdp, hi_bgdp),
            "ci95_lb1_vs_bankgrid12_pp": _fmt_ci(lo_lb_bg12, hi_lb_bg12),
            "ci95_crossed_lb1_vs_bankgrid12_pp": _fmt_ci(lo_clb_bg12, hi_clb_bg12),
            "ci95_neural0_vs_oracle_srch_pp": _fmt_ci(lo_bo, hi_bo),
        }
        rows.append(row)
        raw[sname] = {
            "boards_sha256": digest,
            "seed": bseed,
            "n_boards": n_boards,
            "naive_fixed_eps_voi_eig_srch12": [float(x) for x in naive_r],
            "indep_marg_voi_eig_srch12": [float(x) for x in indep_r],
            "indep_marg_wide_voi_eig_srch12": [float(x) for x in wide_r],
            "bankgrid_0search": [float(x) for x in bg0_r],
            "bankgrid_voi_eig_srch12": [float(x) for x in bg12_r],
            "bankgrid_dp": [float(x) for x in bgdp_r],
            "dp_free_corr_0search": [float(x) for x in n_board_means],
            "learned_belief_1step": [float(x) for x in lb1_board_means],
            "oracle_prior_corr_voi_eig_srch12": [float(x) for x in oracle_r],
            "exact_joint_corr_dp": [float(x) for x in dp_r],
            "per_seed": {
                "dp_free_corr_0search": ps_scores,
                "learned_belief_1step": ps_lb1,
            },
        }
        print(
            f"{sname:25s} (N={n_boards:3d}) | BG0 {bg0_mean*100:5.2f}% ({row['bankgrid_0search_med_ms']:.2f}ms) | "
            f"BG+S12 {bg12_mean*100:5.2f}% ({row['bankgrid_voi_eig_srch12_med_ms']:.2f}ms) | "
            f"BG+DP {bgdp_mean*100:5.2f}% ({row['bankgrid_dp_med_ms']:.2f}ms) | "
            f"NN0 {row['dp_free_corr_0search_ret']*100:5.2f}% ({row['seeds_beating_bankgrid_srch12']} vsBG12, "
            f"tCI {row['ci95_seed_t_neural0_vs_bankgrid12_pp']}, {row['dp_free_corr_0search_med_ms']:.2f}ms) | "
            f"LB1 {row['learned_belief_1step_ret']*100:5.2f}% ({row['lb1_seeds_beating_bankgrid_srch12']} vsBG12, {row['learned_belief_1step_med_ms']:.1f}ms) | "
            f"DP {row['exact_joint_corr_dp_ret']*100:5.2f}%",
            flush=True,
        )
    return rows, raw


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33, 44, 55])
    p.add_argument("--belief-steps", type=int, default=1800)
    p.add_argument("--pi-steps", type=int, default=320)
    p.add_argument("--rloo-steps", type=int, default=180)
    p.add_argument("--n-dev", type=int, default=64)
    p.add_argument("--n-confirm", type=int, default=128)
    p.add_argument("--threads-train", type=int, default=4)
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--out", default="results/phase_b5_4_correlated")
    opt = p.parse_args(argv)

    out_dir = ROOT / opt.out
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    device = device_for("cpu")

    torch.set_num_threads(opt.threads_train)
    models: list[tuple[int, CorrBankBeliefNet, nn.Linear, CorrBankPlanner]] = []
    belief_rows: list[dict] = []

    print(f"=== PHASE B5.4: CORRELATED-BANK UNKNOWN RELIABILITY ({len(opt.seeds)} SEEDS, 0 EPS / 0 CORR PRIOR) ===", flush=True)
    for seed in opt.seeds:
        ck_b_p = ckpt_dir / f"corr_belief-seed{seed}.pt"
        ck_p_p = ckpt_dir / f"corr_planner_dp_free-seed{seed}.pt"
        if opt.eval_only and ck_b_p.exists() and ck_p_p.exists():
            ck_b = torch.load(ck_b_p, map_location=device, weights_only=False)
            bnet = CorrBankBeliefNet(d=64, ff=160, depth=3).to(device)
            bnet.load_state_dict(ck_b["model"]); bnet.eval().requires_grad_(False)
            probe = nn.Linear(64, 1).to(device)
            probe.load_state_dict(ck_b["probe"]); probe.eval().requires_grad_(False)
            ck_p = torch.load(ck_p_p, map_location=device, weights_only=False)
            pln = CorrBankPlanner(d_cell=64, d_plan=64, ff=128, n_blocks=2).to(device)
            pln.load_state_dict(ck_p["model"]); pln.eval().requires_grad_(False)
            torch.manual_seed(seed + 800)
            ctrl_net = CorrBankBeliefNet(d=64, ff=160, depth=3).to(device).eval().requires_grad_(False)
            ctrl_probe = fit_corr_frozen_probe(ctrl_net, seed + 999, device)
            for sname, nr, nc, ts, kc, nbk, eseed in [
                ("8x8_bank2_cold_t3", 8, 8, 3, 0, 2, 88501),
                ("8x8_bank2_cal1_t2", 8, 8, 2, 2, 2, 88502),
                ("12x12_zs_bank2_cal1_t3", 12, 12, 3, 2, 2, 88503),
                ("9x9_zs_bank3_cal1_t3", 9, 9, 3, 2, 3, 88504),
            ]:
                ev = evaluate_corr_belief_suite(bnet, probe, ctrl_net, ctrl_probe, 256, nr, nc, ts, kc, nbk, eseed, device)
                belief_rows.append({"seed": seed, "suite": sname, "train_sec": round(float(ck_b.get("train_sec", 0.0)), 2), **ev})
            print(f"Reloaded CorrBank seed={seed}", flush=True)
        else:
            bnet, probe, brows = train_corr_belief(seed, opt.belief_steps, device, out_dir)
            belief_rows.extend(brows)
            pln, t_p = train_dp_free_corr_planner(bnet, seed, device, out_dir, opt.pi_steps, opt.rloo_steps)
            print(f"CorrPlanner s={seed} trained: {t_p:.1f}s (0 DP, 0 exact Bayes, 0 eps, 0 corr prior)", flush=True)
        models.append((seed, bnet, probe, pln))
    write_csv(out_dir / "corr_belief_metrics.csv", belief_rows)

    torch.set_num_threads(1)
    print("\n=== PHASE B5.4B: ZERO-OBSERVATION BUDGET-VALID CROSS-ROW TRUST INTERVENTION (N=1024, COST 3/5) ===", flush=True)
    cr_rows = []
    for seed, bnet, probe, pln in models:
        cr = evaluate_zero_obs_cross_row_intervention(bnet, probe, pln, n_boards=1024, seed=8390001, device=device)
        cr_rows.append({"seed": seed, **cr})
        print(
            f"ZeroObsCrossRow s={seed} | 1-row {cr['delta_one_row_max_abs']:.4f} | "
            f"Exact {cr['exact_trust_corrob']:.3f}->{cr['exact_trust_contra']:.3f} (d={cr['delta_exact_mean']:+.3f}) | "
            f"Probe {cr['probe_trust_corrob']:.3f}->{cr['probe_trust_contra']:.3f} (d={cr['delta_probe_mean']:+.3f}, conc {cr['probe_sign_concordance']*100:4.1f}%) | "
            f"PickTargetBank {cr['pick_target_bank_corrob']*100:4.1f}%->{cr['pick_target_bank_contra']*100:4.1f}% (d={cr['delta_pick_target_bank']:+.3f})",
            flush=True,
        )
    write_csv(out_dir / "corr_zero_obs_cross_row.csv", cr_rows)

    dev_suites = [
        ("8x8_bank2_cold_b5", 8, 8, 5, "uniform", 2, 0, False, 8000001),
        ("8x8_bank2_cal1_b4", 8, 8, 4, "mixed", 2, 2, False, 8000002),
        ("8x8_cost_coupled_cal1_b4", 8, 8, 4, "mixed", 2, 2, True, 8000003),
        ("12x12_zs_bank2_cal1_b4", 12, 12, 4, "mixed", 2, 2, False, 8000004),
        ("9x9_zs_bank3_cal1_b4", 9, 9, 4, "uniform", 3, 2, False, 8000005),
    ]
    print(f"\n=== PHASE B5.4 DEV SUITES (N={opt.n_dev}, 100% EXACT JOINT DP PARITY) ===", flush=True)
    dev_rows, dev_raw = _eval_corr_suites(models, dev_suites, opt.n_dev, device)
    write_csv(out_dir / "corr_dev64.csv", dev_rows)
    (out_dir / "corr_dev64_boards.json").write_text(json.dumps(dev_raw, indent=2), encoding="utf-8")

    confirm_suites = [
        ("8x8_bank2_cold_b5", 8, 8, 5, "uniform", 2, 0, False, 8100001),
        ("8x8_bank2_cal1_b4", 8, 8, 4, "mixed", 2, 2, False, 8100002),
        ("8x8_cost_coupled_cal1_b4", 8, 8, 4, "mixed", 2, 2, True, 8100003),
        ("12x12_zs_bank2_cal1_b4", 12, 12, 4, "mixed", 2, 2, False, 8100004),
        ("9x9_zs_bank3_cal1_b4", 9, 9, 4, "uniform", 3, 2, False, 8100005),
    ]
    print(f"\n=== PHASE B5.4 LOCKED CONFIRMATION SUITES (N={opt.n_confirm}, 100% EXACT JOINT DP PARITY) ===", flush=True)
    conf_rows, conf_raw = _eval_corr_suites(models, confirm_suites, opt.n_confirm, device)
    write_csv(out_dir / "corr_confirm128.csv", conf_rows)
    (out_dir / "corr_confirm128_boards.json").write_text(json.dumps(conf_raw, indent=2), encoding="utf-8")

    print("\n=== PHASE B5.4C: EXACT DP GAP DECOMPOSITION & REPEAT RATES (8x8_bank2_cold_b5, N=128) ===", flush=True)
    decomp_rows = evaluate_corr_dp_decomposition(models, n_boards=opt.n_confirm, seed=8100001, device=device)
    write_csv(out_dir / "corr_dp_decomposition.csv", decomp_rows)

    print("\n=== PHASE B5.4D: SEED-11 PROBE REFIT & NONLINEAR MLP READOUT AUDIT (N=1024) ===", flush=True)
    s11_entry = next((m for m in models if m[0] == 11), models[0])
    refit_rows = evaluate_seed11_probe_refit_audit(s11_entry[1], s11_entry[3], device=device)
    write_csv(out_dir / "corr_probe_refit_audit.csv", refit_rows)
    for rr in refit_rows:
        print(
            f"  Seed {rr['seed']} {rr['probe_type']:11s} pseed={rr['probe_seed']:3d} | "
            f"{rr['probe_trust_corrob']:.3f}->{rr['probe_trust_contra']:.3f} (d={rr['delta_probe_mean']:+.3f}, "
            f"conc {rr['probe_sign_concordance']*100:5.1f}%) | PickTargetBank d={rr['delta_pick_target_bank']:+.3f}",
            flush=True,
        )

    print(f"\nSaved all Phase B5.4 correlated-bank results to {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
