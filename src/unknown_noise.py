"""Phase B5.3 — Unknown Sensor Reliability (Hidden Bimodal Noise epsilon_r in {0.02, 0.45}).

Each sensor row `r` has a HIDDEN flip probability `epsilon_r in {0.02, 0.45}` drawn i.i.d. with
50/50 prior and NEVER revealed to the agent. Each sensor carries only raw observable counts:
  - `(n0_r, n1_r)`         : current-episode noisy binary observations (0s and 1s)
  - `(cal_eq_r, cal_neq_r)`: optional prior UNLABELED self-consistency repeat counts (0 in cold-start)

Key mathematical property (breaks known-noise cancellation):
  - Under KNOWN epsilon, observing `(1, 0)` on row `r` cancels exactly (`n1 - n0 == 0`).
  - Under UNKNOWN bimodal epsilon in {0.02, 0.45}, observing `(1, 0)` gives a 12.6x Bayes factor
    against cleanliness, dropping exact sensor trust P(eps_r = 0.02) from 50.0% -> 7.34%!

Trains and evaluates across 3 seeds:
  1. `UnknownNoiseBeliefNet` (~196K params): trained ONLY on simulated binary `(y_next, h)` outcomes
     with ZERO epsilon inputs and ZERO epsilon labels during training.
  2. Emergent Sensor-Trust Linear Probe: fits a 65-param linear probe on frozen row embeddings vs.
     an untrained random-init control to test whether sensor reliability emerges internally.
  3. `UnknownNoisePlanner` (~131K params): 100% DP-free, exact-Bayes-free, epsilon-blind planner
     trained via variable-size Rao-Blackwellized counterfactual rollouts + G=8 RLOO.
  4. Equal-Board Benchmark (`N=64` on all 4 suites, 100% Exact Unknown-eps DP parity):
     `6x6_cold_b5`, `8x8_cold_b4`, `8x8_cal2_b4`, and zero-shot `12x12_zeroshot_cal2_b4`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from src.envs import device_for
from src.models import TransformerBlock
from src.noisy_envs import _bayesian_step_posterior, expected_calibration_error
from src.train_planner import rloo_advantages
from src.train_rsi import paired_bootstrap_ci

EPS_LO = 0.02
EPS_HI = 0.45
EPS_MEAN = 0.5 * (EPS_LO + EPS_HI)
P_EQ_LO = (1.0 - EPS_LO) ** 2 + EPS_LO ** 2  # 0.9608
P_EQ_HI = (1.0 - EPS_HI) ** 2 + EPS_HI ** 2  # 0.5050


def sample_unknown_noise_boards(
    n: int,
    n_rows: int,
    n_cols: int,
    rng: torch.Generator,
    cost_regime: str = "mixed",
    k_cal: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample `(m, cost, true_eps, true_clean, cal_eq, cal_neq)` with hidden bimodal sensor reliability."""
    m = torch.randint(0, 2, (n, n_rows, n_cols), generator=rng, dtype=torch.long)
    if cost_regime == "uniform":
        cost = torch.ones((n, n_rows), dtype=torch.long)
    elif cost_regime == "mixed":
        n_cheap = max(1, n_rows // 2)
        base_c = torch.cat((torch.ones(n_cheap, dtype=torch.long), torch.full((n_rows - n_cheap,), 2, dtype=torch.long)))
        perms = torch.rand(n, n_rows, generator=rng).argsort(dim=1)
        cost = base_c[perms]
    else:
        raise ValueError(f"Unknown cost_regime: {cost_regime}")

    true_clean = torch.rand(n, n_rows, generator=rng) < 0.5
    true_eps = torch.where(true_clean, torch.full((n, n_rows), EPS_LO), torch.full((n, n_rows), EPS_HI))

    cal_eq = torch.zeros((n, n_rows), dtype=torch.long)
    cal_neq = torch.zeros((n, n_rows), dtype=torch.long)
    if k_cal > 0:
        p_eq = torch.where(true_clean, torch.full((n, n_rows), P_EQ_LO), torch.full((n, n_rows), P_EQ_HI))
        for _ in range(k_cal):
            ag = torch.rand(n, n_rows, generator=rng) < p_eq
            cal_eq += ag.long()
            cal_neq += (~ag).long()
    return m, cost, true_eps, true_clean, cal_eq, cal_neq


def cal_prior_p_clean(cal_eq: torch.Tensor, cal_neq: torch.Tensor) -> torch.Tensor:
    """Exact prior probability P(eps_r = EPS_LO | cal_eq, cal_neq) from unlabeled self-consistency counts."""
    ce = cal_eq.float()
    cn = cal_neq.float()
    log_lo = math.log(0.5) + ce * math.log(P_EQ_LO) + cn * math.log(1.0 - P_EQ_LO)
    log_hi = math.log(0.5) + ce * math.log(P_EQ_HI) + cn * math.log(1.0 - P_EQ_HI)
    return torch.sigmoid(log_lo - log_hi)


@torch.no_grad()
def exact_unknown_posterior_batch(
    m: torch.Tensor,
    n0: torch.Tensor,
    n1: torch.Tensor,
    cal_eq: torch.Tensor,
    cal_neq: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact marginalized posterior `(col_prob (B,C), next_row_prob (B,R), sensor_trust (B,R))`.

    Uses exact conditional independence of row reliabilities given hidden secret `h`:
      L_r(h) = p_c * EPS_LO^mis * (1-EPS_LO)^mat + (1-p_c) * EPS_HI^mis * (1-EPS_HI)^mat.
    """
    mf = m.float()  # (B, R, C)
    c0 = n0.float().unsqueeze(-1)  # (B, R, 1)
    c1 = n1.float().unsqueeze(-1)  # (B, R, 1)
    p_c = cal_prior_p_clean(cal_eq, cal_neq).unsqueeze(-1)  # (B, R, 1)

    mat = mf * c1 + (1.0 - mf) * c0
    mis = mf * c0 + (1.0 - mf) * c1

    log_lo = p_c.clamp_min(1e-12).log() + mis * math.log(EPS_LO) + mat * math.log(1.0 - EPS_LO)
    log_hi = (1.0 - p_c).clamp_min(1e-12).log() + mis * math.log(EPS_HI) + mat * math.log(1.0 - EPS_HI)
    log_l = torch.logaddexp(log_lo, log_hi)  # (B, R, C)

    col_log_lik = log_l.sum(dim=1)  # (B, C)
    col_prob = col_log_lik.softmax(dim=-1)  # (B, C)

    w_lo = torch.sigmoid(log_lo - log_hi)  # P(clean_r | h, hist)  (B, R, C)
    e_hat_rh = w_lo * EPS_LO + (1.0 - w_lo) * EPS_HI  # (B, R, C)
    p_y1_rh = mf * (1.0 - e_hat_rh) + (1.0 - mf) * e_hat_rh  # (B, R, C)

    next_row_prob = (p_y1_rh * col_prob.unsqueeze(1)).sum(dim=-1)  # (B, R)
    sensor_trust = (w_lo * col_prob.unsqueeze(1)).sum(dim=-1)  # (B, R)
    return col_prob, next_row_prob, sensor_trust


@torch.no_grad()
def one_row_bayes_trust_batch(
    m: torch.Tensor,
    n0: torch.Tensor,
    n1: torch.Tensor,
    cal_eq: torch.Tensor,
    cal_neq: torch.Tensor,
) -> torch.Tensor:
    """Closed-form single-row Bayesian trust P(eps_r=EPS_LO | row_r bits, n0_r, n1_r, cal_r) using ZERO other rows."""
    q = m.double().mean(dim=-1)  # (B, R) prior P(M_{r,h} = 1) using ONLY row r
    c0 = n0.double()
    c1 = n1.double()
    pc = cal_prior_p_clean(cal_eq, cal_neq).double()
    l_lo = pc * (q * (EPS_LO ** c0) * ((1.0 - EPS_LO) ** c1) + (1.0 - q) * (EPS_LO ** c1) * ((1.0 - EPS_LO) ** c0))
    l_hi = (1.0 - pc) * (q * (EPS_HI ** c0) * ((1.0 - EPS_HI) ** c1) + (1.0 - q) * (EPS_HI ** c1) * ((1.0 - EPS_HI) ** c0))
    return (l_lo / (l_lo + l_hi).clamp_min(1e-30)).float()


def _row_p_clean_scalar(ce: int, cn: int) -> float:
    ll = math.log(0.5) + ce * math.log(P_EQ_LO) + cn * math.log(1.0 - P_EQ_LO)
    lh = math.log(0.5) + ce * math.log(P_EQ_HI) + cn * math.log(1.0 - P_EQ_HI)
    return 1.0 / (1.0 + math.exp(lh - ll))


def exact_unknown_step_posterior(
    p: list[float],
    row: list[int],
    c0: int,
    c1: int,
    p_clean: float,
) -> tuple[float, list[float], list[float]]:
    """Exact O(C) Bayesian transition `(q1, p_given_y1, p_given_y0)` under hidden bimodal reliability."""
    n_cols = len(p)
    w1 = [0.0] * n_cols
    w0 = [0.0] * n_cols
    q1 = 0.0
    q0 = 0.0
    one_m_pc = 1.0 - p_clean
    # Precompute the two possible conditional flip rates for bit==1 vs bit==0
    l1_lo = p_clean * (EPS_LO ** c0) * ((1.0 - EPS_LO) ** c1)
    l1_hi = one_m_pc * (EPS_HI ** c0) * ((1.0 - EPS_HI) ** c1)
    e_b1 = (l1_lo * EPS_LO + l1_hi * EPS_HI) / max(l1_lo + l1_hi, 1e-30)
    py1_b1 = 1.0 - e_b1

    l0_lo = p_clean * (EPS_LO ** c1) * ((1.0 - EPS_LO) ** c0)
    l0_hi = one_m_pc * (EPS_HI ** c1) * ((1.0 - EPS_HI) ** c0)
    e_b0 = (l0_lo * EPS_LO + l0_hi * EPS_HI) / max(l0_lo + l0_hi, 1e-30)
    py1_b0 = e_b0

    for h in range(n_cols):
        ph = p[h]
        if ph <= 0.0:
            continue
        p_y1 = py1_b1 if row[h] == 1 else py1_b0
        a1 = ph * p_y1
        a0 = ph * (1.0 - p_y1)
        w1[h] = a1
        w0[h] = a0
        q1 += a1
        q0 += a0

    p1 = [x / q1 for x in w1] if q1 > 1e-15 else list(p)
    p0 = [x / q0 for x in w0] if q0 > 1e-15 else list(p)
    return q1, p1, p0


@dataclass
class UnknownDPResult:
    expected_return: float
    expected_repeats: float
    first_action: int
    states_visited: int
    wall_ms: float


def solve_exact_unknown_dp(
    m: torch.Tensor,
    cost: torch.Tensor,
    cal_eq: torch.Tensor,
    cal_neq: torch.Tensor,
    budget: int = 4,
) -> UnknownDPResult:
    """Exact Unknown-Reliability DP Oracle over full `(n0_r, n1_r)` counts (evaluation ONLY!)."""
    t0 = time.perf_counter()
    m_rows = m.tolist()
    n_rows, n_cols = len(m_rows), len(m_rows[0])
    costs = [int(c) for c in cost.tolist()]
    p_cleans = [_row_p_clean_scalar(int(cal_eq[r].item()), int(cal_neq[r].item())) for r in range(n_rows)]

    memo: dict[tuple[tuple[tuple[int, int], ...], int], tuple[float, float, int]] = {}

    def solve(st: tuple[tuple[int, int], ...], b: int, p: list[float]) -> tuple[float, float, int]:
        key = (st, b)
        hit = memo.get(key)
        if hit is not None:
            return hit

        best_ret = max(p)
        best_rep = 0.0
        best_act = -1
        if b > 0 and best_ret < 1.0 - 1e-12:
            for r in range(n_rows):
                c = costs[r]
                if c > b:
                    continue
                c0, c1 = st[r]
                q1, p1, p0 = exact_unknown_step_posterior(p, m_rows[r], c0, c1, p_cleans[r])
                if q1 <= 1e-12 or q1 >= 1.0 - 1e-12:
                    continue
                nb = b - c
                st1 = st[:r] + ((c0, c1 + 1),) + st[r + 1 :]
                st0 = st[:r] + ((c0 + 1, c1),) + st[r + 1 :]
                r1, rep1, _ = solve(st1, nb, p1)
                r0, rep0, _ = solve(st0, nb, p0)
                val = q1 * r1 + (1.0 - q1) * r0
                rep = (1.0 if (c0 + c1) > 0 else 0.0) + q1 * rep1 + (1.0 - q1) * rep0
                if val > best_ret + 1e-12:
                    best_ret = val
                    best_rep = rep
                    best_act = r
        res = (best_ret, best_rep, best_act)
        memo[key] = res
        return res

    st0 = tuple((0, 0) for _ in range(n_rows))
    ret, rep, act = solve(st0, budget, [1.0 / n_cols] * n_cols)
    return UnknownDPResult(ret, rep, act, len(memo), (time.perf_counter() - t0) * 1000.0)


def unknown_prob_search_choose_action(
    m_rows: list[list[int]],
    costs: list[int],
    p_cleans: list[float],
    p: list[float],
    n0: list[int],
    n1: list[int],
    budget: int,
    max_nodes: int = 12,
    max_depth: int = 3,
    branch_k: int | None = 3,
    root_scores: list[float] | None = None,
    use_naive_fixed_eps: bool = False,
    rank_mode: str = "voi",  # "voi" | "split_entropy"
    use_scalar_marginal_trust: bool = False,
) -> tuple[int, int, float]:
    """Strictly node-budgeted (`nodes <= max_nodes`) expectimax search under unknown reliability."""
    t0 = time.perf_counter()
    n_rows = len(m_rows)
    eff_k = n_rows if branch_k is None else branch_k
    if budget <= 0 or max(p) >= 1.0 - 1e-12:
        return -1, 0, (time.perf_counter() - t0) * 1000.0

    def step_fn(cur_p: list[float], r: int, c0: int, c1: int) -> tuple[float, list[float], list[float]]:
        if use_naive_fixed_eps:
            return _bayesian_step_posterior(cur_p, m_rows[r], EPS_MEAN)
        if use_scalar_marginal_trust:
            # Collapse conditional P(eps_r | h, hist) into a single marginal trust scalar P(eps_r | hist)
            row = m_rows[r]
            pc = p_cleans[r]
            w_lo_tot = 0.0
            w_hi_tot = 0.0
            for h_idx, ph in enumerate(cur_p):
                if ph <= 0.0:
                    continue
                mat, mis = (c1, c0) if row[h_idx] == 1 else (c0, c1)
                ll = pc * (EPS_LO ** mis) * ((1.0 - EPS_LO) ** mat)
                lh = (1.0 - pc) * (EPS_HI ** mis) * ((1.0 - EPS_HI) ** mat)
                tot = max(ll + lh, 1e-30)
                w_lo_tot += ph * (ll / tot)
                w_hi_tot += ph * (lh / tot)
            e_scalar = (w_lo_tot * EPS_LO + w_hi_tot * EPS_HI) / max(w_lo_tot + w_hi_tot, 1e-30)
            return _bayesian_step_posterior(cur_p, row, e_scalar)
        return exact_unknown_step_posterior(cur_p, m_rows[r], c0, c1, p_cleans[r])

    def rank_cands(cur_p: list[float], cn0: list[int], cn1: list[int], b: int, is_root: bool):
        mp = max(cur_p)
        hc = -sum(x * math.log(x) for x in cur_p if x > 1e-12) if rank_mode == "voi_eig_tie" else 0.0
        out = []
        for r in range(n_rows):
            c = costs[r]
            if c > b:
                continue
            q1, p1, p0 = step_fn(cur_p, r, cn0[r], cn1[r])
            if q1 <= 1e-12 or q1 >= 1.0 - 1e-12:
                continue
            if is_root and root_scores is not None:
                sc: float | tuple[float, float] = float(root_scores[r])
            elif is_root and rank_mode == "split_entropy":
                prob = sum(v * bit for v, bit in zip(cur_p, m_rows[r]))
                if 1e-12 < prob < 1.0 - 1e-12:
                    sc = -(prob * math.log(prob) + (1.0 - prob) * math.log(1.0 - prob)) / c
                else:
                    sc = 0.0
            elif rank_mode == "voi_eig_tie":
                voi = ((q1 * max(p1) + (1.0 - q1) * max(p0)) - mp) / c
                h1 = -sum(x * math.log(x) for x in p1 if x > 1e-12)
                h0 = -sum(x * math.log(x) for x in p0 if x > 1e-12)
                eig = (hc - (q1 * h1 + (1.0 - q1) * h0)) / (math.log(2.0) * c)
                sc = (round(voi, 9), eig)
            else:
                sc = ((q1 * max(p1) + (1.0 - q1) * max(p0)) - mp) / c
            out.append((sc, r, q1, p1, p0))
        out.sort(key=lambda x: x[0], reverse=True)
        return out

    def leaf_val(cur_p: list[float], cn0: list[int], cn1: list[int], b: int) -> float:
        mp = max(cur_p)
        if b <= 0 or mp >= 1.0 - 1e-12:
            return mp
        best = mp
        for r in range(n_rows):
            if costs[r] > b:
                continue
            q1, p1, p0 = step_fn(cur_p, r, cn0[r], cn1[r])
            v = q1 * max(p1) + (1.0 - q1) * max(p0)
            if v > best:
                best = v
        return best

    nodes = 0

    def expectimax(cur_p: list[float], cn0: list[int], cn1: list[int], b: int, depth: int) -> float:
        nonlocal nodes
        mp = max(cur_p)
        if b <= 0 or depth <= 0 or mp >= 1.0 - 1e-12 or nodes >= max_nodes:
            return leaf_val(cur_p, cn0, cn1, b)
        nodes += 1
        cands = rank_cands(cur_p, cn0, cn1, b, False)[:eff_k]
        best = mp
        for _, r, q1, p1, p0 in cands:
            nb = b - costs[r]
            cn1[r] += 1
            v1 = expectimax(p1, cn0, cn1, nb, depth - 1)
            cn1[r] -= 1
            cn0[r] += 1
            v0 = expectimax(p0, cn0, cn1, nb, depth - 1)
            cn0[r] -= 1
            val = q1 * v1 + (1.0 - q1) * v0
            if val > best:
                best = val
        return best

    rcands = rank_cands(p, n0, n1, budget, True)
    if not rcands:
        return -1, 0, (time.perf_counter() - t0) * 1000.0
    if max_nodes <= 0 or max_depth <= 0:
        return rcands[0][1], 0, (time.perf_counter() - t0) * 1000.0

    nodes += 1
    cn0, cn1 = list(n0), list(n1)
    best_act = -1
    best_val = max(p)
    for _, r, q1, p1, p0 in rcands[:eff_k]:
        nb = budget - costs[r]
        cn1[r] += 1
        v1 = expectimax(p1, cn0, cn1, nb, max_depth - 1)
        cn1[r] -= 1
        cn0[r] += 1
        v0 = expectimax(p0, cn0, cn1, nb, max_depth - 1)
        cn0[r] -= 1
        val = q1 * v1 + (1.0 - q1) * v0
        if val > best_val + 1e-12:
            best_val = val
            best_act = r
    assert nodes <= max_nodes, f"Unknown-eps search node overrun: {nodes} > {max_nodes}"
    return best_act, nodes, (time.perf_counter() - t0) * 1000.0


def evaluate_classical_unknown_policy(
    m: torch.Tensor,
    cost: torch.Tensor,
    cal_eq: torch.Tensor,
    cal_neq: torch.Tensor,
    budget: int,
    use_naive_fixed_eps: bool,
    max_nodes: int = 0,
    rank_mode: str = "voi",
    branch_k: int | None = 3,
    use_scalar_marginal_trust: bool = False,
) -> tuple[float, float, float]:
    """Exact expected `(accuracy, repeat_rate, mean_ms)` of classical unknown-reliability search policies."""
    m_rows = m.tolist()
    n_rows, n_cols = len(m_rows), len(m_rows[0])
    costs = [int(c) for c in cost.tolist()]
    p_cleans = [_row_p_clean_scalar(int(cal_eq[r].item()), int(cal_neq[r].item())) for r in range(n_rows)]
    dec_cache: dict[tuple[tuple[int, ...], tuple[int, ...], int], tuple[int, float]] = {}

    def rec(n0_t: tuple[int, ...], n1_t: tuple[int, ...], b: int, true_p: list[float], agent_p: list[float]):
        ck = (n0_t, n1_t, b)
        hit = dec_cache.get(ck)
        if hit is None:
            act, _, ms = unknown_prob_search_choose_action(
                m_rows, costs, p_cleans, agent_p, list(n0_t), list(n1_t), b,
                max_nodes=max_nodes, max_depth=3, branch_k=branch_k, root_scores=None,
                use_naive_fixed_eps=use_naive_fixed_eps, rank_mode=rank_mode,
                use_scalar_marginal_trust=use_scalar_marginal_trust,
            )
            hit = (act, ms)
            dec_cache[ck] = hit
        act, ms = hit
        if act < 0:
            pred = max(range(n_cols), key=lambda h: agent_p[h])
            return true_p[pred], 0.0, ms
        c0, c1 = n0_t[act], n1_t[act]
        q1t, p1t, p0t = exact_unknown_step_posterior(true_p, m_rows[act], c0, c1, p_cleans[act])
        if use_naive_fixed_eps:
            _, p1a, p0a = _bayesian_step_posterior(agent_p, m_rows[act], EPS_MEAN)
        else:
            p1a, p0a = p1t, p0t
        nb = b - costs[act]
        n1_nxt = n1_t[:act] + (c1 + 1,) + n1_t[act + 1 :]
        n0_nxt = n0_t[:act] + (c0 + 1,) + n0_t[act + 1 :]
        r1, rep1, ms1 = rec(n0_t, n1_nxt, nb, p1t, p1a)
        r0, rep0, ms0 = rec(n0_nxt, n1_t, nb, p0t, p0a)
        is_rep = 1.0 if (c0 + c1) > 0 else 0.0
        return q1t * r1 + (1.0 - q1t) * r0, is_rep + q1t * rep1 + (1.0 - q1t) * rep0, ms + q1t * ms1 + (1.0 - q1t) * ms0

    z = tuple([0] * n_rows)
    p0 = [1.0 / n_cols] * n_cols
    return rec(z, z, budget, p0, p0)


def evaluate_classical_unknown_policy_full(
    m: torch.Tensor,
    cost: torch.Tensor,
    cal_eq: torch.Tensor,
    cal_neq: torch.Tensor,
    budget: int,
    use_naive_fixed_eps: bool,
    max_nodes: int,
    rank_mode: str = "voi",
    branch_k: int = 3,
    use_scalar_marginal_trust: bool = False,
) -> dict[str, float]:
    """Exact expected return, repeats, episode nodes, max step nodes, and expected latency for classical policies."""
    m_rows = m.tolist()
    n_rows, n_cols = len(m_rows), len(m_rows[0])
    costs = [int(c) for c in cost.tolist()]
    p_cleans = [_row_p_clean_scalar(int(cal_eq[r].item()), int(cal_neq[r].item())) for r in range(n_rows)]
    dec_cache: dict[tuple[tuple[int, ...], tuple[int, ...], int], tuple[int, int, float]] = {}
    max_step_nd = 0

    def rec(n0_t: tuple[int, ...], n1_t: tuple[int, ...], b: int, true_p: list[float], agent_p: list[float]):
        nonlocal max_step_nd
        ck = (n0_t, n1_t, b)
        hit = dec_cache.get(ck)
        if hit is None:
            act, nd, ms = unknown_prob_search_choose_action(
                m_rows, costs, p_cleans, agent_p, list(n0_t), list(n1_t), b,
                max_nodes=max_nodes, max_depth=3, branch_k=branch_k, root_scores=None,
                use_naive_fixed_eps=use_naive_fixed_eps, rank_mode=rank_mode,
                use_scalar_marginal_trust=use_scalar_marginal_trust,
            )
            assert nd <= max_nodes
            if nd > max_step_nd:
                max_step_nd = nd
            hit = (act, nd, ms)
            dec_cache[ck] = hit
        act, nd, ms = hit
        if act < 0:
            pred = max(range(n_cols), key=lambda h: agent_p[h])
            return true_p[pred], 0.0, float(nd), ms
        c0, c1 = n0_t[act], n1_t[act]
        q1t, p1t, p0t = exact_unknown_step_posterior(true_p, m_rows[act], c0, c1, p_cleans[act])
        if use_naive_fixed_eps:
            _, p1a, p0a = _bayesian_step_posterior(agent_p, m_rows[act], EPS_MEAN)
        else:
            p1a, p0a = p1t, p0t
        nb = b - costs[act]
        n1_nxt = n1_t[:act] + (c1 + 1,) + n1_t[act + 1 :]
        n0_nxt = n0_t[:act] + (c0 + 1,) + n0_t[act + 1 :]
        r1, rep1, nd1, ms1 = rec(n0_t, n1_nxt, nb, p1t, p1a)
        r0, rep0, nd0, ms0 = rec(n0_nxt, n1_t, nb, p0t, p0a)
        is_rep = 1.0 if (c0 + c1) > 0 else 0.0
        return (
            q1t * r1 + (1.0 - q1t) * r0,
            is_rep + q1t * rep1 + (1.0 - q1t) * rep0,
            float(nd) + q1t * nd1 + (1.0 - q1t) * nd0,
            ms + q1t * ms1 + (1.0 - q1t) * ms0,
        )

    z = tuple([0] * n_rows)
    p0 = [1.0 / n_cols] * n_cols
    ret, rep, ep_nd, exp_ms = rec(z, z, budget, p0, p0)
    return {
        "expected_return": ret,
        "expected_repeats": rep,
        "mean_episode_nodes": ep_nd,
        "max_step_nodes_observed": float(max_step_nd),
        "expected_latency_ms": exp_ms,
    }


def evaluate_simple_fixed_4cheap(
    m: torch.Tensor,
    cost: torch.Tensor,
    cal_eq: torch.Tensor,
    cal_neq: torch.Tensor,
    budget: int = 4,
) -> tuple[float, float]:
    """Fixed non-adaptive control: query up to `budget` distinct cheap rows once each, commit via exact Bayes."""
    t0 = time.perf_counter()
    m_rows = m.tolist()
    n_rows, n_cols = len(m_rows), len(m_rows[0])
    costs = [int(c) for c in cost.tolist()]
    p_cleans = [_row_p_clean_scalar(int(cal_eq[r].item()), int(cal_neq[r].item())) for r in range(n_rows)]
    plan: list[int] = []
    rem = budget
    for r in range(n_rows):
        if costs[r] == 1 and rem >= 1:
            plan.append(r)
            rem -= 1
    if rem > 0:
        for r in range(n_rows):
            if r not in plan and costs[r] <= rem:
                plan.append(r)
                rem -= costs[r]

    def rec(step: int, true_p: list[float]) -> float:
        if step >= len(plan):
            return max(true_p)
        act = plan[step]
        q1, p1, p0 = exact_unknown_step_posterior(true_p, m_rows[act], 0, 0, p_cleans[act])
        return q1 * rec(step + 1, p1) + (1.0 - q1) * rec(step + 1, p0)

    ret = rec(0, [1.0 / n_cols] * n_cols)
    return ret, (time.perf_counter() - t0) * 1000.0


class UnknownNoiseBeliefNet(nn.Module):
    """Variable-size Axial Belief Transformer with ZERO epsilon input (blind to sensor reliability!).

    Takes ONLY raw observable counts `(m, n0, n1, cal_eq, cal_neq)` and is trained purely on
    simulated noisy binary outcomes `(y_next, h)` — never given epsilon values or labels.
    """

    def __init__(self, d: int = 64, ff: int = 160, depth: int = 3):
        super().__init__()
        self.d = d
        # 8 raw observable cell features: [m_bit, n0/4, n1/4, (n1-n0)/4, (n0+n1)/4, has_contra, cal_eq/4, cal_neq/4]
        self.cell_in = nn.Sequential(nn.Linear(8, d), nn.GELU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList([TransformerBlock(d, ff, axial=True) for _ in range(depth)])
        self.norm = nn.LayerNorm(d)
        self.row_head = nn.Linear(d, 1)
        self.col_head = nn.Linear(d, 1)

    def forward_with_cells(
        self,
        m: torch.Tensor,
        n0: torch.Tensor,
        n1: torch.Tensor,
        cal_eq: torch.Tensor,
        cal_neq: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, r, c = m.shape
        mf = m.float()
        f0 = (n0.float() / 4.0).clamp_max(2.5).unsqueeze(-1).expand(b, r, c)
        f1 = (n1.float() / 4.0).clamp_max(2.5).unsqueeze(-1).expand(b, r, c)
        fd = ((n1 - n0).float() / 4.0).clamp(-2.5, 2.5).unsqueeze(-1).expand(b, r, c)
        ft = ((n0 + n1).float() / 4.0).clamp_max(3.0).unsqueeze(-1).expand(b, r, c)
        fcon = ((n0 > 0) & (n1 > 0)).float().unsqueeze(-1).expand(b, r, c)
        fce = (cal_eq.float() / 4.0).clamp_max(2.5).unsqueeze(-1).expand(b, r, c)
        fcn = (cal_neq.float() / 4.0).clamp_max(2.5).unsqueeze(-1).expand(b, r, c)

        feats = torch.stack((mf, f0, f1, fd, ft, fcon, fce, fcn), dim=-1)
        x = self.cell_in(feats)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        row_emb = x.mean(dim=2)  # (B, R, d)
        row_logits = self.row_head(row_emb).squeeze(-1)  # (B, R)
        col_logits = self.col_head(x.mean(dim=1)).squeeze(-1)  # (B, C)
        return row_logits, col_logits, x, row_emb

    def forward(
        self,
        m: torch.Tensor,
        n0: torch.Tensor,
        n1: torch.Tensor,
        cal_eq: torch.Tensor,
        cal_neq: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rl, cl, _, _ = self.forward_with_cells(m, n0, n1, cal_eq, cal_neq)
        return rl, cl


class UnknownNoisePlanner(nn.Module):
    """Variable-size DP-free, epsilon-blind action-ranking + value network for unknown sensor reliability."""

    def __init__(self, d_cell: int = 64, d_plan: int = 64, ff: int = 128, n_blocks: int = 2):
        super().__init__()
        self.cell_proj = nn.Linear(d_cell + 6, d_plan)
        self.blocks = nn.ModuleList([TransformerBlock(d_plan, ff, axial=True) for _ in range(n_blocks)])
        self.norm = nn.LayerNorm(d_plan)
        self.row_head = nn.Sequential(nn.Linear(d_plan + 10, d_plan), nn.GELU(), nn.Linear(d_plan, 1))
        self.val_head = nn.Sequential(nn.Linear(d_plan + 4, d_plan), nn.GELU(), nn.Linear(d_plan, 1))

    def forward(
        self,
        m: torch.Tensor,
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

        # Purely blind learned-belief features (ZERO epsilon input, ZERO exact Bayes!)
        # Clean consensus bit mean under learned posterior: mu_r = sum_h cp_h * M_{r,h}
        mu_r = (mf * cp.unsqueeze(1)).sum(dim=-1)  # (B, R)
        # Implied reliability sharpness from the blind network's OWN predictions (no eps formula!)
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
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)

        row_emb = x.mean(dim=2)
        global_emb = row_emb.mean(dim=1)
        f_tot = ((n0 + n1).float() / 4.0).clamp_max(2.5)
        f_con = ((n0 > 0) & (n1 > 0)).float()
        f_ceq = (cal_eq.float() / 4.0).clamp_max(2.5)
        f_cneq = (cal_neq.float() / 4.0).clamp_max(2.5)
        row_feats = torch.stack(
            (
                rp,
                h_rp,
                h_cost,
                sharp_r,
                cost_norm,
                f_tot,
                f_con,
                f_ceq,
                f_cneq,
                legal.float(),
            ),
            dim=-1,
        )
        logits = self.row_head(torch.cat((row_emb, row_feats), dim=-1)).squeeze(-1)
        v_in = torch.cat(
            (global_emb, torch.stack((max_cp, post_ent, bud_norm, torch.full_like(bud_norm, math.log(c) / 4.0)), dim=-1)),
            dim=-1,
        )
        v_pred = self.val_head(v_in).squeeze(-1).sigmoid()
        return logits, v_pred


def sample_unknown_belief_batch(
    batch: int,
    n_rows: int,
    n_cols: int,
    t_steps: int,
    k_cal: int,
    rng: torch.Generator,
    cost_regime: str = "mixed",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample `(m, n0, n1, cal_eq, cal_neq, y_next, h, true_clean)` from forward simulator (ZERO exact Bayes)."""
    m, _, true_eps, true_clean, cal_eq, cal_neq = sample_unknown_noise_boards(
        batch, n_rows, n_cols, rng, cost_regime=cost_regime, k_cal=k_cal
    )
    h = torch.randint(n_cols, (batch,), generator=rng)
    idx = torch.arange(batch)
    clean_y = m[idx, :, h].float()
    n0 = torch.zeros((batch, n_rows), dtype=torch.long)
    n1 = torch.zeros((batch, n_rows), dtype=torch.long)

    if t_steps > 0:
        # Mix fresh rows and deliberate repeated probes so network sees both agreements and (1,0) contradictions!
        acts = torch.randint(n_rows, (batch, t_steps), generator=rng)
        if t_steps >= 2:
            force_rep = torch.rand(batch, generator=rng) < 0.45
            acts[force_rep, 1] = acts[force_rep, 0]
        for s in range(t_steps):
            a = acts[:, s]
            tb = clean_y[idx, a]
            fl = (torch.rand(batch, generator=rng) < true_eps[idx, a]).float()
            ob = (tb + fl) % 2.0
            n1[idx, a] += (ob > 0.5).long()
            n0[idx, a] += (ob <= 0.5).long()

    fl_next = (torch.rand(batch, n_rows, generator=rng) < true_eps).float()
    y_next = (clean_y + fl_next) % 2.0
    return m, n0, n1, cal_eq, cal_neq, y_next, h, true_clean


def roc_auc_binary(scores: list[float], labels: list[int]) -> float:
    """Exact rank-based ROC-AUC without external sklearn dependency."""
    pairs = sorted(zip(scores, labels), key=lambda x: x[0])
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            if pairs[k][1] == 1:
                rank_sum += avg_rank
        i = j + 1
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def fit_frozen_trust_probe(
    net: UnknownNoiseBeliefNet,
    seed: int,
    device: torch.device,
) -> nn.Linear:
    """Fit a 65-param post-hoc linear probe on FROZEN row embeddings predicting P(clean_r)."""
    net.eval()
    rng = torch.Generator().manual_seed(660000 + seed)
    xs, ys = [], []
    with torch.no_grad():
        for nr, ts, kc in [(6, 3, 0), (8, 3, 0), (8, 2, 2), (8, 3, 3)]:
            m, n0, n1, ce, cn, _, _, tclean = sample_unknown_belief_batch(128, nr, nr, ts, kc, rng)
            _, _, _, remb = net.forward_with_cells(m.to(device), n0.to(device), n1.to(device), ce.to(device), cn.to(device))
            xs.append(remb.reshape(-1, net.d).cpu())
            ys.append(tclean.float().reshape(-1).cpu())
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
def evaluate_unknown_belief_suite(
    net: UnknownNoiseBeliefNet,
    probe: nn.Linear,
    ctrl_net: UnknownNoiseBeliefNet,
    ctrl_probe: nn.Linear,
    n_boards: int,
    n_rows: int,
    n_cols: int,
    t_steps: int,
    k_cal: int,
    seed: int,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate blind-epsilon belief quality + emergent sensor-trust linear probe vs. untrained control."""
    net.eval()
    rng = torch.Generator().manual_seed(seed)
    m, n0, n1, ce, cn, _, h, tclean = sample_unknown_belief_batch(n_boards, n_rows, n_cols, t_steps, k_cal, rng)
    rl, cl, _, remb = net.forward_with_cells(m.to(device), n0.to(device), n1.to(device), ce.to(device), cn.to(device))
    _, _, _, ctrl_remb = ctrl_net.forward_with_cells(m.to(device), n0.to(device), n1.to(device), ce.to(device), cn.to(device))

    pred_rp = rl.sigmoid().cpu().clamp(1e-6, 1.0 - 1e-6)
    pred_cp = cl.softmax(dim=-1).cpu().clamp_min(1e-7)
    probe_trust = probe(remb).squeeze(-1).sigmoid().cpu()
    ctrl_trust = ctrl_probe(ctrl_remb).squeeze(-1).sigmoid().cpu()

    exact_cp, exact_rp, exact_trust = exact_unknown_posterior_batch(m, n0, n1, ce, cn)
    exact_rp = exact_rp.clamp(1e-6, 1.0 - 1e-6)
    mu_blind = m.float().mean(dim=-1)
    blind_rp = (mu_blind * (1.0 - EPS_MEAN) + (1.0 - mu_blind) * EPS_MEAN).clamp(1e-6, 1.0 - 1e-6)

    def bern_kl(ph: torch.Tensor, pt: torch.Tensor) -> float:
        return float(-(pt * ph.log() + (1.0 - pt) * (1.0 - ph).log()).mean().item())

    nll_l = bern_kl(pred_rp, exact_rp)
    nll_e = bern_kl(exact_rp, exact_rp)
    nll_b = bern_kl(blind_rp, exact_rp)
    gap = (nll_b - nll_l) / max(nll_b - nll_e, 1e-8)

    kl_post = float((exact_cp * (exact_cp.clamp_min(1e-7).log() - pred_cp.log())).sum(dim=-1).mean().item())
    map_agree = float((pred_cp.argmax(dim=-1) == exact_cp.argmax(dim=-1)).float().mean().item())
    ece_l = expected_calibration_error(pred_cp, h)
    ece_e = expected_calibration_error(exact_cp, h)

    # Probe AUC on observed or calibrated rows (including one-row Bayes control that sees ZERO other rows!)
    one_row_trust = one_row_bayes_trust_batch(m, n0, n1, ce, cn)
    has_ev = ((n0 + n1) > 0) | ((ce + cn) > 0)
    ev_lbl = tclean[has_ev].long().tolist()
    auc_probe = roc_auc_binary(probe_trust[has_ev].tolist(), ev_lbl)
    auc_one_row = roc_auc_binary(one_row_trust[has_ev].tolist(), ev_lbl)
    auc_exact = roc_auc_binary(exact_trust[has_ev].tolist(), ev_lbl)
    auc_ctrl = roc_auc_binary(ctrl_trust[has_ev].tolist(), ev_lbl)
    # Pearson r between frozen probe trust and exact Bayesian sensor trust on evidenced rows
    pt_v = probe_trust[has_ev]
    et_v = exact_trust[has_ev]
    pt_c = pt_v - pt_v.mean()
    et_c = et_v - et_v.mean()
    trust_r = float((pt_c * et_c).sum().item() / (math.sqrt((pt_c ** 2).sum().item() * (et_c ** 2).sum().item()) + 1e-12))

    # Self-contradiction probe test: compare row 0 with (n0=0, n1=0) vs (n0=1, n1=1) on clean boards (cal=0)
    z0 = torch.zeros_like(n0)
    z_ce = torch.zeros_like(ce)
    n0_c = z0.clone(); n1_c = z0.clone()
    n0_c[:, 0] = 1; n1_c[:, 0] = 1
    _, _, _, emb_00 = net.forward_with_cells(m.to(device), z0.to(device), z0.to(device), z_ce.to(device), z_ce.to(device))
    _, _, _, emb_11 = net.forward_with_cells(m.to(device), n0_c.to(device), n1_c.to(device), z_ce.to(device), z_ce.to(device))
    trust_00 = float(probe(emb_00[:, 0, :]).sigmoid().mean().item())
    trust_11 = float(probe(emb_11[:, 0, :]).sigmoid().mean().item())

    return {
        "nll_learned": round(nll_l, 5),
        "nll_exact": round(nll_e, 5),
        "gap_closed": round(gap, 5),
        "posterior_kl": round(kl_post, 5),
        "map_agree": round(map_agree, 5),
        "ece_learned": round(ece_l, 5),
        "ece_exact": round(ece_e, 5),
        "probe_trust_auc": round(auc_probe, 4),
        "one_row_bayes_auc": round(auc_one_row, 4),
        "exact_trust_auc": round(auc_exact, 4),
        "control_trust_auc": round(auc_ctrl, 4),
        "probe_vs_exact_trust_r": round(trust_r, 4),
        "probe_trust_00": round(trust_00, 4),
        "probe_trust_contra11": round(trust_11, 4),
    }


@torch.no_grad()
def _score_cross_row_intervention_pair(
    net: UnknownNoiseBeliefNet,
    probe: nn.Linear,
    planner: UnknownNoisePlanner | None,
    m: torch.Tensor,
    c: torch.Tensor,
    n0a: torch.Tensor,
    n1a: torch.Tensor,
    n0b: torch.Tensor,
    n1b: torch.Tensor,
    budget_remaining: int,
    budget_spent: int,
    budget_valid: bool,
    regime: str,
    device: torch.device,
) -> dict[str, float | str | bool | int]:
    """Shared scorer for causal cross-row trust interventions (readout + action changes)."""
    net.eval()
    n_boards = int(m.size(0))
    z = torch.zeros_like(n0a)

    # One-row Bayes control must be strictly invariant (delta == 0.0)
    or_a = one_row_bayes_trust_batch(m, n0a, n1a, z, z)[:, 0]
    or_b = one_row_bayes_trust_batch(m, n0b, n1b, z, z)[:, 0]
    delta_one_row = float((or_a - or_b).abs().max().item())
    assert delta_one_row < 1e-7

    _, _, ex_a = exact_unknown_posterior_batch(m, n0a, n1a, z, z)
    _, _, ex_b = exact_unknown_posterior_batch(m, n0b, n1b, z, z)
    d_ex = ex_a[:, 0] - ex_b[:, 0]

    rla, cla, cells_a, remb_a = net.forward_with_cells(m.to(device), n0a.to(device), n1a.to(device), z.to(device), z.to(device))
    rlb, clb, cells_b, remb_b = net.forward_with_cells(m.to(device), n0b.to(device), n1b.to(device), z.to(device), z.to(device))
    pr_a = probe(remb_a[:, 0, :]).squeeze(-1).sigmoid().cpu()
    pr_b = probe(remb_b[:, 0, :]).squeeze(-1).sigmoid().cpu()
    d_pr = pr_a - pr_b

    sig = d_ex > 0.05
    d_ex_s = d_ex[sig] if sig.any() else d_ex
    d_pr_s = d_pr[sig] if sig.any() else d_pr
    ex_c = d_ex_s - d_ex_s.mean()
    pr_c = d_pr_s - d_pr_s.mean()
    corr_r = float((ex_c * pr_c).sum().item() / (math.sqrt((ex_c ** 2).sum().item() * (pr_c ** 2).sum().item()) + 1e-12))
    sign_conc = float((d_pr_s > 0.0).float().mean().item())

    delta_logit_r0 = 0.0
    r0_reprobe_a = 0.0
    r0_reprobe_b = 0.0
    delta_r0_reprobe = 0.0
    any_act_change = 0.0
    if planner is not None:
        planner.eval()
        bud = torch.full((n_boards,), budget_remaining, dtype=torch.long, device=device)
        leg = c.to(device) <= bud[:, None]
        la, _ = planner(m.to(device), n0a.to(device), n1a.to(device), z.to(device), z.to(device), cells_a, rla.sigmoid(), cla.softmax(-1), c.to(device), bud, leg)
        lb, _ = planner(m.to(device), n0b.to(device), n1b.to(device), z.to(device), z.to(device), cells_b, rlb.sigmoid(), clb.softmax(-1), c.to(device), bud, leg)
        la0 = (la[:, 0] - la.mean(dim=-1)).cpu()
        lb0 = (lb[:, 0] - lb.mean(dim=-1)).cpu()
        delta_logit_r0 = float((la0 - lb0)[sig].mean().item()) if sig.any() else float((la0 - lb0).mean().item())

        act_a = la.masked_fill(~leg, -torch.inf).argmax(dim=-1).cpu()
        act_b = lb.masked_fill(~leg, -torch.inf).argmax(dim=-1).cpu()
        sa = (act_a == 0).float()
        sb = (act_b == 0).float()
        sel_mask = sig if sig.any() else torch.ones(n_boards, dtype=torch.bool)
        r0_reprobe_a = float(sa[sel_mask].mean().item())
        r0_reprobe_b = float(sb[sel_mask].mean().item())
        delta_r0_reprobe = float((sa - sb)[sel_mask].mean().item())
        any_act_change = float((act_a != act_b)[sel_mask].float().mean().item())

    return {
        "regime": regime,
        "budget_valid": budget_valid,
        "budget_spent": budget_spent,
        "budget_remaining": budget_remaining,
        "n_boards": n_boards,
        "n_informative_shift": int(sig.sum().item()),
        "delta_one_row_max_abs": round(delta_one_row, 7),
        "exact_trust_corrob": round(float(ex_a[sig, 0].mean().item()), 4),
        "exact_trust_contra": round(float(ex_b[sig, 0].mean().item()), 4),
        "delta_exact_all": round(float(d_ex.mean().item()), 4),
        "delta_exact_cond": round(float(d_ex_s.mean().item()), 4),
        "probe_trust_corrob": round(float(pr_a[sig].mean().item()), 4),
        "probe_trust_contra": round(float(pr_b[sig].mean().item()), 4),
        "delta_probe_all": round(float(d_pr.mean().item()), 4),
        "delta_probe_cond": round(float(d_pr_s.mean().item()), 4),
        "probe_sign_concordance": round(sign_conc, 4),
        "probe_vs_exact_delta_r": round(corr_r, 4),
        "delta_planner_logit_r0": round(delta_logit_r0, 4),
        "row0_reprobe_rate_corrob": round(r0_reprobe_a, 4),
        "row0_reprobe_rate_contra": round(r0_reprobe_b, 4),
        "delta_row0_reprobe_rate_cond": round(delta_r0_reprobe, 4),
        "any_action_change_rate_cond": round(any_act_change, 4),
    }


@torch.no_grad()
def evaluate_cross_row_trust_intervention(
    net: UnknownNoiseBeliefNet,
    probe: nn.Linear,
    planner: UnknownNoisePlanner | None,
    n_boards: int = 512,
    seed: int = 2988002,
    device: torch.device = torch.device("cpu"),
) -> dict[str, float | str | bool | int]:
    """Stress/extrapolation causal cross-row intervention (7 obs, budget_remaining=4; explicitly non-budget-valid).

    Hold target row 0 (bits + n1=1, n0=0) FIXED; vary ONLY rows 1..3 (2 obs each = 6 obs).
    """
    rng = torch.Generator().manual_seed(seed)
    ms_list, cs_list, n0a_l, n1a_l, n0b_l, n1b_l = [], [], [], [], [], []
    while len(ms_list) < n_boards:
        mb, cb, _, _, _, _ = sample_unknown_noise_boards(64, 8, 8, rng, "mixed", k_cal=0)
        for i in range(64):
            if len(ms_list) >= n_boards:
                break
            row0 = mb[i, 0]
            ones = (row0 == 1).nonzero(as_tuple=False).flatten()
            zeros = (row0 == 0).nonzero(as_tuple=False).flatten()
            if ones.numel() == 0 or zeros.numel() == 0:
                continue
            h_ag = int(ones[0].item())
            h_dis = int(zeros[0].item())
            n0a = torch.zeros(8, dtype=torch.long); n1a = torch.zeros(8, dtype=torch.long)
            n0b = torch.zeros(8, dtype=torch.long); n1b = torch.zeros(8, dtype=torch.long)
            n1a[0] = 1; n1b[0] = 1
            for r in range(1, 4):
                if int(mb[i, r, h_ag].item()) == 1:
                    n1a[r] = 2
                else:
                    n0a[r] = 2
                if int(mb[i, r, h_dis].item()) == 1:
                    n1b[r] = 2
                else:
                    n0b[r] = 2
            ms_list.append(mb[i]); cs_list.append(cb[i])
            n0a_l.append(n0a); n1a_l.append(n1a); n0b_l.append(n0b); n1b_l.append(n1b)

    return _score_cross_row_intervention_pair(
        net, probe, planner,
        torch.stack(ms_list), torch.stack(cs_list),
        torch.stack(n0a_l), torch.stack(n1a_l), torch.stack(n0b_l), torch.stack(n1b_l),
        budget_remaining=4, budget_spent=7, budget_valid=False, regime="stress_7obs_extrap", device=device,
    )


@torch.no_grad()
def evaluate_budget_valid_cross_row_intervention(
    net: UnknownNoiseBeliefNet,
    probe: nn.Linear,
    planner: UnknownNoisePlanner | None,
    n_boards: int = 2048,
    seed: int = 6390003,
    device: torch.device = torch.device("cpu"),
) -> dict[str, float | str | bool | int]:
    """Strictly budget-valid causal cross-row intervention (budget=4, spent=3 cheap probes, remaining=1).

    Selects 8x8 mixed-cost boards where row 0 is cheap (cost==1) and non-constant; holds row 0 FIXED at Y_0=1
    and queries 2 other cheap rows once each agreeing with a secret h_ag (M[0,h_ag]=1) vs h_dis (M[0,h_dis]=0).
    """
    rng = torch.Generator().manual_seed(seed)
    ms_list, cs_list = [], []
    while len(ms_list) < n_boards:
        mb, cb, _, _, _, _ = sample_unknown_noise_boards(512, 8, 8, rng, "mixed", k_cal=0)
        valid = (cb[:, 0] == 1) & (mb[:, 0].sum(1) > 0) & (mb[:, 0].sum(1) < 8)
        idx = valid.nonzero(as_tuple=False).flatten()
        for ii in idx.tolist():
            if len(ms_list) >= n_boards:
                break
            ms_list.append(mb[ii])
            cs_list.append(cb[ii])

    m = torch.stack(ms_list)
    c = torch.stack(cs_list)
    ctx = torch.zeros((n_boards, 8), dtype=torch.long)
    cheap = (c == 1).nonzero(as_tuple=False)[:, 1].view(n_boards, 4)
    ctx.scatter_(1, cheap[:, :3], 1)
    assert bool(((ctx * c).sum(dim=-1) == 3).all()), "History cost must strictly equal 3 <= 4!"

    def make_pair(bit: int) -> tuple[torch.Tensor, torch.Tensor]:
        h = (m[:, 0] == bit).long().argmax(dim=1)
        ones = m[torch.arange(n_boards), :, h] * ctx
        ones[:, 0] = 1
        return ctx - ones, ones

    n0a, n1a = make_pair(1)
    n0b, n1b = make_pair(0)
    return _score_cross_row_intervention_pair(
        net, probe, planner, m, c, n0a, n1a, n0b, n1b,
        budget_remaining=1, budget_spent=3, budget_valid=True, regime="budget_valid_3of4", device=device,
    )


def train_unknown_belief(
    seed: int,
    steps: int,
    device: torch.device,
    out_dir: Path,
) -> tuple[UnknownNoiseBeliefNet, nn.Linear, list[dict]]:
    """Train 100% epsilon-blind `UnknownNoiseBeliefNet` on simulated binary outcomes ONLY."""
    torch.manual_seed(seed + 500)
    rng = torch.Generator().manual_seed(530000 + seed)
    net = UnknownNoiseBeliefNet(d=64, ff=160, depth=3).to(device)
    ctrl_net = UnknownNoiseBeliefNet(d=64, ff=160, depth=3).to(device)
    ctrl_net.eval().requires_grad_(False)

    opt = torch.optim.AdamW(net.parameters(), lr=0.0012, weight_decay=0.01)
    warm = max(1, round(steps * 0.06))
    sizes = [6, 8, 8, 10]
    k_cal_pool = [0, 0, 2, 3]

    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        u = max(0.0, (step - warm) / max(steps - warm, 1))
        opt.param_groups[0]["lr"] = 0.0012 * min(step / warm, 1.0) * (0.55 + 0.45 * math.cos(math.pi * u))
        nr = sizes[step % len(sizes)]
        kc = k_cal_pool[int(torch.randint(0, len(k_cal_pool), (1,), generator=rng).item())]
        t_obs = int(torch.randint(0, 6, (1,), generator=rng).item())
        batch = 24 if nr <= 8 else 16
        m, n0, n1, ce, cn, y_next, h, _ = sample_unknown_belief_batch(batch, nr, nr, t_obs, kc, rng)
        rl, cl = net(m.to(device), n0.to(device), n1.to(device), ce.to(device), cn.to(device))
        # ZERO epsilon supervision — ONLY forward binary observation prediction + hidden column CE!
        loss = F.binary_cross_entropy_with_logits(rl, y_next.to(device)) + 0.50 * F.cross_entropy(cl, h.to(device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    elapsed = time.perf_counter() - t0
    net.eval().requires_grad_(False)

    probe = fit_frozen_trust_probe(net, seed, device)
    ctrl_probe = fit_frozen_trust_probe(ctrl_net, seed + 999, device)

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
        ckpt_dir / f"unknown_belief-seed{seed}.pt",
    )

    suites = [
        ("6x6_cold_t3", 6, 6, 3, 0, 88001),
        ("8x8_cold_t3", 8, 8, 3, 0, 88002),
        ("8x8_cal2_t2", 8, 8, 2, 2, 88003),
        ("12x12_zeroshot_cal2_t3", 12, 12, 3, 2, 88004),
    ]
    rows = []
    for sname, nr, nc, ts, kc, eseed in suites:
        ev = evaluate_unknown_belief_suite(net, probe, ctrl_net, ctrl_probe, 256, nr, nc, ts, kc, eseed, device)
        rows.append({"seed": seed, "suite": sname, "train_sec": round(elapsed, 2), **ev})
    print(
        f"UnkBelief s={seed} ({elapsed:.1f}s) | 8x8-cold gap {rows[1]['gap_closed']*100:5.1f}% "
        f"(probe AUC {rows[1]['probe_trust_auc']:.3f} vs ctrl {rows[1]['control_trust_auc']:.3f}, "
        f"contra {rows[1]['probe_trust_00']:.2f}->{rows[1]['probe_trust_contra11']:.2f}) | "
        f"8x8-cal2 gap {rows[2]['gap_closed']*100:5.1f}% (AUC {rows[2]['probe_trust_auc']:.3f}, r={rows[2]['probe_vs_exact_trust_r']:.3f}) | "
        f"12x12 ZS gap {rows[3]['gap_closed']*100:5.1f}%",
        flush=True,
    )
    return net, probe, rows


def simulate_unknown_episodes(
    belief_net: UnknownNoiseBeliefNet,
    planner: UnknownNoisePlanner,
    m: torch.Tensor,
    cost: torch.Tensor,
    true_eps: torch.Tensor,
    cal_eq: torch.Tensor,
    cal_neq: torch.Tensor,
    h: torch.Tensor,
    budget_init: int,
    mode: str,
    rng: torch.Generator,
    temperature: float = 0.6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable batched simulator for DP-free RLOO training (ZERO epsilon input to agent!)."""
    device = m.device
    b, r = m.shape[0], m.shape[1]
    n0 = torch.zeros((b, r), dtype=torch.long, device=device)
    n1 = torch.zeros((b, r), dtype=torch.long, device=device)
    budget = m.new_full((b,), budget_init)
    logp_sum = torch.zeros(b, dtype=torch.float32, device=device)
    ent_sum = torch.zeros(b, dtype=torch.float32, device=device)
    idx = torch.arange(b, device=device)

    for _ in range(budget_init):
        legal = cost <= budget[:, None]
        live = legal.any(dim=1)
        if not live.any():
            break
        with torch.no_grad():
            rl, cl, cells, _ = belief_net.forward_with_cells(m, n0, n1, cal_eq, cal_neq)
            rp, cp = rl.sigmoid(), cl.softmax(dim=-1)
        logits, _ = planner(m, n0, n1, cal_eq, cal_neq, cells, rp, cp, cost, budget, legal)
        masked = logits.masked_fill(~legal, -1e9)
        if mode == "sample" and temperature != 1.0:
            masked = masked / temperature
        lp = masked.log_softmax(dim=-1)
        if mode == "sample":
            pick = torch.multinomial(lp.exp(), 1, generator=rng).squeeze(1)
        else:
            pick = masked.argmax(dim=-1)

        logp_sum = logp_sum + lp[idx, pick] * live.float()
        ent_sum = ent_sum - (lp.exp() * lp.clamp_min(-1e6)).sum(dim=-1) * live.float()

        tb = m[idx, pick, h].float()
        fl = (torch.rand(b, generator=rng, device="cpu").to(device) < true_eps[idx, pick]).float()
        ob = (tb + fl) % 2.0
        n1 = n1.clone(); n0 = n0.clone()
        n1[idx, pick] = n1[idx, pick] + (live & (ob > 0.5)).long()
        n0[idx, pick] = n0[idx, pick] + (live & (ob <= 0.5)).long()
        budget = budget - cost[idx, pick] * live.long()

    with torch.no_grad():
        _, cl_fin = belief_net(m, n0, n1, cal_eq, cal_neq)
        acc = (cl_fin.argmax(dim=-1) == h).float()
    return acc, logp_sum, ent_sum


@torch.no_grad()
def _blind_continuation_score(
    m: torch.Tensor,
    n0: torch.Tensor,
    n1: torch.Tensor,
    cal_eq: torch.Tensor,
    cal_neq: torch.Tensor,
    rp: torch.Tensor,
    cp: torch.Tensor,
    cost: torch.Tensor,
    legal: torch.Tensor,
) -> torch.Tensor:
    """Fast 100% epsilon-blind, exact-Bayes-free continuation heuristic using ONLY learned `(rp, cp)` & counts."""
    rp_c = rp.clamp(1e-5, 1.0 - 1e-5)
    h_rp = -(rp_c * rp_c.log() + (1.0 - rp_c) * (1.0 - rp_c).log()) / math.log(2.0)
    # Prefer clean calibration records & non-contradicted probes with balanced predicted outcomes
    cal_bonus = (cal_eq.float() - 1.5 * cal_neq.float()) / (cal_eq + cal_neq + 1.0).float()
    contra_pen = ((n0 > 0) & (n1 > 0)).float()
    sc = (h_rp * (1.0 + 0.5 * cal_bonus) * (1.0 - 0.6 * contra_pen)) / cost.float()
    return sc.masked_fill(~legal, -1e9)


def train_dp_free_unknown_planner(
    belief_net: UnknownNoiseBeliefNet,
    seed: int,
    device: torch.device,
    out_dir: Path,
    pi_steps: int = 300,
    rloo_steps: int = 180,
) -> tuple[UnknownNoisePlanner, float]:
    """Train 100% DP-free, exact-Bayes-free, epsilon-blind `UnknownNoisePlanner`."""
    torch.manual_seed(seed + 600)
    rng = torch.Generator().manual_seed(640000 + seed)
    planner = UnknownNoisePlanner(d_cell=belief_net.d, d_plan=64, ff=128, n_blocks=2).to(device)
    opt = torch.optim.AdamW(planner.parameters(), lr=0.0012, weight_decay=0.01)
    warm = max(1, round(pi_steps * 0.08))
    specs = [(6, 5, "uniform", 0), (8, 4, "mixed", 0), (8, 4, "mixed", 2), (8, 4, "mixed", 3), (10, 4, "mixed", 2)]

    t0 = time.perf_counter()
    # Stage 1: Paired Monte Carlo counterfactual rollouts (ZERO DP, ZERO exact Bayes, ZERO epsilon input!)
    for step in range(1, pi_steps + 1):
        u = max(0.0, (step - warm) / max(pi_steps - warm, 1))
        opt.param_groups[0]["lr"] = 0.0012 * min(step / warm, 1.0) * (0.55 + 0.45 * math.cos(math.pi * u))
        nr, b_init, creg, kc = specs[int(torch.randint(0, len(specs), (1,), generator=rng).item())]
        nb = 16 if nr <= 8 else 10
        m, cost, teps, _, ce, cn = sample_unknown_noise_boards(nb, nr, nr, rng, cost_regime=creg, k_cal=kc)
        h = torch.randint(nr, (nb,), generator=rng)
        m, cost, teps, ce, cn, h = (
            m.to(device), cost.to(device), teps.to(device), ce.to(device), cn.to(device), h.to(device)
        )

        n0 = torch.zeros((nb, nr), dtype=torch.long, device=device)
        n1 = torch.zeros((nb, nr), dtype=torch.long, device=device)
        bud = m.new_full((nb,), b_init)
        idx = torch.arange(nb, device=device)

        # Prefix rollout of random depth 0..(b_init - 2)
        td = torch.randint(0, max(1, b_init - 1), (nb,), generator=rng).to(device)
        with torch.no_grad():
            for ps in range(max(0, b_init - 2)):
                leg = cost <= bud[:, None]
                live = (td > ps) & (leg.sum(dim=1) >= 2)
                if not live.any():
                    break
                rl, cl, _, _ = belief_net.forward_with_cells(m, n0, n1, ce, cn)
                pk = _blind_continuation_score(m, n0, n1, ce, cn, rl.sigmoid(), cl.softmax(-1), cost, leg).argmax(dim=1)
                nb_new = bud - cost[idx, pk] * live.long()
                com = live & ((cost <= nb_new[:, None]).sum(dim=1) >= 2)
                fl = (torch.rand(nb, generator=rng).to(device) < teps[idx, pk]).float()
                ob = (m[idx, pk, h].float() + fl) % 2.0
                n1[idx, pk] += (com & (ob > 0.5)).long()
                n0[idx, pk] += (com & (ob <= 0.5)).long()
                bud = torch.where(com, nb_new, bud)

            legal = cost <= bud[:, None]
            rl_now, cl_now, cells_now, _ = belief_net.forward_with_cells(m, n0, n1, ce, cn)
            rp_now, cp_now = rl_now.sigmoid(), cl_now.softmax(dim=-1)
            heur_sc = _blind_continuation_score(m, n0, n1, ce, cn, rp_now, cp_now, cost, legal)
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
                    rlk, clk, _, _ = belief_net.forward_with_cells(mk, n0k, n1k, cek, cnk)
                    pk = _blind_continuation_score(mk, n0k, n1k, cek, cnk, rlk.sigmoid(), clk.softmax(-1), ck, lg).argmax(dim=1)
                    fl = (torch.rand(nb * k_mc, generator=rng).to(device) < ek[ik, pk]).float()
                    ob = (mk[ik, pk, hk].float() + fl) % 2.0
                    n1k[ik, pk] += (lv & (ob > 0.5)).long()
                    n0k[ik, pk] += (lv & (ob <= 0.5)).long()
                    bk = bk - ck[ik, pk] * lv.long()

                _, cl_end = belief_net(mk, n0k, n1k, cek, cnk)
                cp_end = cl_end.softmax(dim=-1)
                rb = 0.5 * (cp_end.argmax(dim=-1) == hk).float() + 0.5 * cp_end.max(dim=-1).values
                r_est[:, aj] = rb.view(nb, k_mc).mean(dim=1)

        logits, v_pred = planner(m, n0, n1, ce, cn, cells_now, rp_now, cp_now, cost, bud, legal)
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

    # Stage 2: End-to-end G=8 RLOO fine-tuning
    opt_rl = torch.optim.AdamW(planner.parameters(), lr=0.0002, weight_decay=0.01)
    warm_rl = max(1, round(rloo_steps * 0.06))
    for step in range(1, rloo_steps + 1):
        u = max(0.0, (step - warm_rl) / max(rloo_steps - warm_rl, 1))
        opt_rl.param_groups[0]["lr"] = 0.0002 * min(step / warm_rl, 1.0) * (0.55 + 0.45 * math.cos(math.pi * u))
        nr, b_init, creg, kc = specs[int(torch.randint(0, len(specs), (1,), generator=rng).item())]
        n_b = 4 if nr <= 8 else 2
        m, cost, teps, _, ce, cn = sample_unknown_noise_boards(n_b, nr, nr, rng, cost_regime=creg, k_cal=kc)
        h = torch.randint(nr, (n_b,), generator=rng)
        acc, logp, ent = simulate_unknown_episodes(
            belief_net, planner,
            m.repeat_interleave(8, 0).to(device), cost.repeat_interleave(8, 0).to(device),
            teps.repeat_interleave(8, 0).to(device), ce.repeat_interleave(8, 0).to(device),
            cn.repeat_interleave(8, 0).to(device), h.repeat_interleave(8, 0).to(device),
            b_init, "sample", rng, temperature=0.55,
        )
        adv = rloo_advantages(acc.view(n_b, 8)).flatten()
        loss = -(adv.detach() * logp).mean() - 0.004 * ent.mean()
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
        ckpt_dir / f"unknown_planner_dp_free-seed{seed}.pt",
    )
    planner.eval()
    return planner, elapsed


@torch.no_grad()
def evaluate_unknown_neural_exact_tree(
    belief_net: UnknownNoiseBeliefNet,
    planner: UnknownNoisePlanner,
    m: torch.Tensor,
    cost: torch.Tensor,
    cal_eq: torch.Tensor,
    cal_neq: torch.Tensor,
    budget: int,
    device: torch.device,
    search_max_nodes: int = 0,
    probe: nn.Linear | None = None,
) -> dict[str, float]:
    """Exact expected accuracy/repeats/latency of blind neural policy (0-search pure neural OR hybrid search)."""
    m_rows = m.tolist()
    n_rows, n_cols = len(m_rows), len(m_rows[0])
    costs = [int(c) for c in cost.tolist()]
    true_p_cleans = [_row_p_clean_scalar(int(cal_eq[r].item()), int(cal_neq[r].item())) for r in range(n_rows)]
    m_b = m.unsqueeze(0).to(device)
    c_b = cost.unsqueeze(0).to(device)
    ce_b = cal_eq.unsqueeze(0).to(device)
    cn_b = cal_neq.unsqueeze(0).to(device)

    dec_cache: dict[tuple[tuple[int, ...], tuple[int, ...], int], tuple[int, int, int, float]] = {}
    max_step_nd = 0

    def decide(n0_t: tuple[int, ...], n1_t: tuple[int, ...], b: int) -> tuple[int, int, int, float]:
        nonlocal max_step_nd
        ck = (n0_t, n1_t, b)
        hit = dec_cache.get(ck)
        if hit is not None:
            return hit
        t0 = time.perf_counter()
        n0_b = torch.tensor([list(n0_t)], dtype=torch.long, device=device)
        n1_b = torch.tensor([list(n1_t)], dtype=torch.long, device=device)
        rl, cl, cells, remb = belief_net.forward_with_cells(m_b, n0_b, n1_b, ce_b, cn_b)
        rp, cp = rl.sigmoid(), cl.softmax(dim=-1)
        b_t = torch.tensor([b], dtype=torch.long, device=device)
        legal = c_b <= b_t[:, None]
        logits, _ = planner(m_b, n0_b, n1_b, ce_b, cn_b, cells, rp, cp, c_b, b_t, legal)
        nn_ms = (time.perf_counter() - t0) * 1000.0

        commit_col = int(cp[0].argmax().item())
        legal_rows = [r for r in range(n_rows) if costs[r] <= b]
        if not legal_rows or b <= 0:
            res = (-1, commit_col, 0, nn_ms)
            dec_cache[ck] = res
            return res

        raw_sc = logits[0].detach().cpu().tolist()
        if search_max_nodes <= 0:
            act = max(legal_rows, key=lambda r: raw_sc[r])
            res = (act, commit_col, 0, nn_ms)
        else:
            # Hybrid neural-probed search: uses learned belief + neural root scores + probed sensor trust
            # (or exact cal prior if probe is None)
            if probe is not None:
                # Re-center probed trust using cal_eq/cal_neq only via frozen probe at root (zero exact Bayes!)
                est_pc = probe(remb[0]).squeeze(-1).sigmoid().detach().cpu().tolist()
                # Note: at current state (n0, n1), `remb` already reflects current-episode counts,
                # so pass counts=(0,0) when using post-obs est_pc, OR pass true_p_cleans with (n0, n1)!
                act, nd, sms = unknown_prob_search_choose_action(
                    m_rows, costs, est_pc, cp[0].detach().cpu().tolist(), [0] * n_rows, [0] * n_rows, b,
                    max_nodes=search_max_nodes, max_depth=3, branch_k=3, root_scores=raw_sc,
                    use_naive_fixed_eps=False,
                )
            else:
                act, nd, sms = unknown_prob_search_choose_action(
                    m_rows, costs, true_p_cleans, cp[0].detach().cpu().tolist(), list(n0_t), list(n1_t), b,
                    max_nodes=search_max_nodes, max_depth=3, branch_k=3, root_scores=raw_sc,
                    use_naive_fixed_eps=False,
                )
            assert nd <= search_max_nodes
            if nd > max_step_nd:
                max_step_nd = nd
            res = (act, commit_col, nd, nn_ms + sms)
        dec_cache[ck] = res
        return res

    def eval_rec(n0_t: tuple[int, ...], n1_t: tuple[int, ...], b: int, true_p: list[float]):
        act, commit_col, nd, ms = decide(n0_t, n1_t, b)
        if act < 0:
            return true_p[commit_col], 0.0, float(nd), ms
        c0, c1 = n0_t[act], n1_t[act]
        q1, p1, p0 = exact_unknown_step_posterior(true_p, m_rows[act], c0, c1, true_p_cleans[act])
        nb = b - costs[act]
        n1_nxt = n1_t[:act] + (c1 + 1,) + n1_t[act + 1 :]
        n0_nxt = n0_t[:act] + (c0 + 1,) + n0_t[act + 1 :]
        r1, rep1, nd1, ms1 = eval_rec(n0_t, n1_nxt, nb, p1)
        r0, rep0, nd0, ms0 = eval_rec(n0_nxt, n1_t, nb, p0)
        is_rep = 1.0 if (c0 + c1) > 0 else 0.0
        return (
            q1 * r1 + (1.0 - q1) * r0,
            is_rep + q1 * rep1 + (1.0 - q1) * rep0,
            float(nd) + q1 * nd1 + (1.0 - q1) * nd0,
            ms + q1 * ms1 + (1.0 - q1) * ms0,
        )

    z = tuple([0] * n_rows)
    ret, rep, ep_nd, ms = eval_rec(z, z, budget, [1.0 / n_cols] * n_cols)
    return {
        "expected_return": ret,
        "expected_repeats": rep,
        "mean_episode_nodes": ep_nd,
        "max_step_nodes_observed": float(max_step_nd),
        "expected_latency_ms": ms,
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _boards_digest(ms: torch.Tensor, cs: torch.Tensor, ces: torch.Tensor, cns: torch.Tensor) -> str:
    payload = json.dumps([ms.tolist(), cs.tolist(), ces.tolist(), cns.tolist()], separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _run_planning_suites(
    models: list[tuple[int, UnknownNoiseBeliefNet, nn.Linear, UnknownNoisePlanner]],
    suites: list[tuple[str, int, int, int, str, int, int]],
    n_eval: int,
    device: torch.device,
    run_exact_dp: bool = True,
) -> tuple[list[dict], dict]:
    """Evaluate all classical (including split-entropy & wide) and neural arms on matched boards."""
    plan_rows: list[dict] = []
    raw_boards: dict[str, dict] = {}
    for sname, nr, nc, bud, creg, kc, bseed in suites:
        ms, cs, _, _, ces, cns = sample_unknown_noise_boards(
            n_eval, nr, nc, torch.Generator().manual_seed(bseed), cost_regime=creg, k_cal=kc
        )
        digest = _boards_digest(ms, cs, ces, cns)
        naive0_r, naive12_r, marg0_r, marg12_r, marg12_ms = [], [], [], [], []
        split12_r, split12_ms, wide12_r, wide12_ms, scalar12_r = [], [], [], [], []
        dp_r, dp_rep, dp_ms, dp_st = [], [], [], []
        for i in range(n_eval):
            r_n0, _, _ = evaluate_classical_unknown_policy(ms[i], cs[i], ces[i], cns[i], bud, True, 0)
            r_n12, _, _ = evaluate_classical_unknown_policy(ms[i], cs[i], ces[i], cns[i], bud, True, 12)
            r_m0, _, _ = evaluate_classical_unknown_policy(ms[i], cs[i], ces[i], cns[i], bud, False, 0)
            r_m12, _, ms_m12 = evaluate_classical_unknown_policy(ms[i], cs[i], ces[i], cns[i], bud, False, 12, rank_mode="voi", branch_k=3)
            r_s12, _, ms_s12 = evaluate_classical_unknown_policy(ms[i], cs[i], ces[i], cns[i], bud, False, 12, rank_mode="split_entropy", branch_k=3)
            r_w12, _, ms_w12 = evaluate_classical_unknown_policy(ms[i], cs[i], ces[i], cns[i], bud, False, 12, rank_mode="voi", branch_k=nr)
            r_sc12, _, _ = evaluate_classical_unknown_policy(ms[i], cs[i], ces[i], cns[i], bud, False, 12, rank_mode="voi", branch_k=3, use_scalar_marginal_trust=True)
            naive0_r.append(r_n0); naive12_r.append(r_n12)
            marg0_r.append(r_m0); marg12_r.append(r_m12); marg12_ms.append(ms_m12)
            split12_r.append(r_s12); split12_ms.append(ms_s12)
            wide12_r.append(r_w12); wide12_ms.append(ms_w12)
            scalar12_r.append(r_sc12)
            if run_exact_dp:
                dp = solve_exact_unknown_dp(ms[i], cs[i], ces[i], cns[i], bud)
                dp_r.append(dp.expected_return); dp_rep.append(dp.expected_repeats)
                dp_ms.append(dp.wall_ms); dp_st.append(dp.states_visited)

        # Explicitly distinguish: pure neural blind (0 search), supervised trust readout search, and analytical marginal hybrid
        arm_specs = [
            ("dp_free_blind_0search", 0, False),
            ("hybrid_blind_probed_srch12", 12, True),
            ("hybrid_blind_marg_srch12", 12, False),
        ]
        arm_board: dict[str, list[float]] = {}
        arm_per_seed: dict[str, dict[str, float]] = {}
        arm_per_seed_arrays: dict[str, dict[str, list[float]]] = {}
        arm_stat: dict[str, dict[str, float]] = {}
        for aname, s_nd, use_probe in arm_specs:
            per_seed_r = []
            s_r, s_rep, s_ms = [], [], []
            seed_map: dict[str, float] = {}
            seed_arr_map: dict[str, list[float]] = {}
            max_st = 0
            for seed_id, bnet, prb, pln in models:
                rs, reps, mss = [], [], []
                for i in range(n_eval):
                    ev = evaluate_unknown_neural_exact_tree(
                        bnet, pln, ms[i], cs[i], ces[i], cns[i], bud, device,
                        search_max_nodes=s_nd, probe=(prb if use_probe else None),
                    )
                    max_st = max(max_st, int(ev["max_step_nodes_observed"]))
                    rs.append(ev["expected_return"]); reps.append(ev["expected_repeats"]); mss.append(ev["expected_latency_ms"])
                per_seed_r.append(rs)
                seed_arr_map[str(seed_id)] = [float(x) for x in rs]
                m_sr = statistics.mean(rs)
                seed_map[f"s{seed_id}"] = round(m_sr, 5)
                s_r.append(m_sr); s_rep.append(statistics.mean(reps)); s_ms.append(statistics.mean(mss))
            arm_board[aname] = [statistics.mean(per_seed_r[s][i] for s in range(len(models))) for i in range(n_eval)]
            arm_per_seed[aname] = seed_map
            arm_per_seed_arrays[aname] = seed_arr_map
            arm_stat[aname] = {
                "ret": statistics.mean(s_r), "rep": statistics.mean(s_rep), "ms": statistics.mean(s_ms), "max_step_nd": max_st
            }

        _, lo_b0_n0, hi_b0_n0 = paired_bootstrap_ci([arm_board["dp_free_blind_0search"][i] - naive0_r[i] for i in range(n_eval)])
        _, lo_b0_n12, hi_b0_n12 = paired_bootstrap_ci([arm_board["dp_free_blind_0search"][i] - naive12_r[i] for i in range(n_eval)])
        _, lo_hp_n12, hi_hp_n12 = paired_bootstrap_ci([arm_board["hybrid_blind_probed_srch12"][i] - naive12_r[i] for i in range(n_eval)])
        _, lo_hm_m12, hi_hm_m12 = paired_bootstrap_ci([arm_board["hybrid_blind_marg_srch12"][i] - marg12_r[i] for i in range(n_eval)])
        _, lo_hm_s12, hi_hm_s12 = paired_bootstrap_ci([arm_board["hybrid_blind_marg_srch12"][i] - split12_r[i] for i in range(n_eval)])
        _, lo_hm_w12, hi_hm_w12 = paired_bootstrap_ci([arm_board["hybrid_blind_marg_srch12"][i] - wide12_r[i] for i in range(n_eval)])

        hm_seeds = arm_per_seed["hybrid_blind_marg_srch12"]
        row = {
            "suite": sname,
            "boards_sha256": digest,
            "size": f"{nr}x{nc}",
            "budget": bud,
            "cost_regime": creg,
            "k_cal": kc,
            "n_boards": n_eval,
            "exact_dp_n_boards": len(dp_r) if run_exact_dp else 0,
            "per_step_node_cap": 12,
            "naive_fixed_eps_voi_ret": round(statistics.mean(naive0_r), 5),
            "naive_fixed_eps_srch12_ret": round(statistics.mean(naive12_r), 5),
            "exact_marg_voi_ret": round(statistics.mean(marg0_r), 5),
            "exact_marg_srch12_ret": round(statistics.mean(marg12_r), 5),
            "exact_marg_srch12_ms": round(statistics.mean(marg12_ms), 3),
            "exact_marg_split_ent_srch12_ret": round(statistics.mean(split12_r), 5),
            "exact_marg_split_ent_srch12_ms": round(statistics.mean(split12_ms), 3),
            "exact_marg_wide_srch12_ret": round(statistics.mean(wide12_r), 5),
            "exact_marg_wide_srch12_ms": round(statistics.mean(wide12_ms), 3),
            "exact_scalar_trust_srch12_ret": round(statistics.mean(scalar12_r), 5),
            "dp_free_blind_0search_ret": round(arm_stat["dp_free_blind_0search"]["ret"], 5),
            "dp_free_blind_0search_rep": round(arm_stat["dp_free_blind_0search"]["rep"], 3),
            "dp_free_blind_0search_ms": round(arm_stat["dp_free_blind_0search"]["ms"], 3),
            "hybrid_blind_probed_srch12_ret": round(arm_stat["hybrid_blind_probed_srch12"]["ret"], 5),
            "hybrid_blind_probed_srch12_max_step_nodes": arm_stat["hybrid_blind_probed_srch12"]["max_step_nd"],
            "hybrid_blind_probed_srch12_ms": round(arm_stat["hybrid_blind_probed_srch12"]["ms"], 3),
            "hybrid_blind_marg_srch12_ret": round(arm_stat["hybrid_blind_marg_srch12"]["ret"], 5),
            "hybrid_blind_marg_srch12_s11": hm_seeds.get("s11", 0.0),
            "hybrid_blind_marg_srch12_s22": hm_seeds.get("s22", 0.0),
            "hybrid_blind_marg_srch12_s33": hm_seeds.get("s33", 0.0),
            "hybrid_blind_marg_srch12_max_step_nodes": arm_stat["hybrid_blind_marg_srch12"]["max_step_nd"],
            "hybrid_blind_marg_srch12_ms": round(arm_stat["hybrid_blind_marg_srch12"]["ms"], 3),
            "exact_unknown_dp_ret": round(statistics.mean(dp_r), 5) if run_exact_dp else -1.0,
            "exact_unknown_dp_rep": round(statistics.mean(dp_rep), 3) if run_exact_dp else -1.0,
            "exact_unknown_dp_med_ms": round(statistics.median(dp_ms), 3) if run_exact_dp else -1.0,
            "exact_unknown_dp_states": round(statistics.mean(dp_st), 1) if run_exact_dp else -1.0,
            "ci95_blind0_vs_naive0_pp": f"[{lo_b0_n0*100:+.2f}, {hi_b0_n0*100:+.2f}]",
            "ci95_blind0_vs_naive12_pp": f"[{lo_b0_n12*100:+.2f}, {hi_b0_n12*100:+.2f}]",
            "ci95_hyb_probed_vs_naive12_pp": f"[{lo_hp_n12*100:+.2f}, {hi_hp_n12*100:+.2f}]",
            "ci95_hyb_marg_vs_exact_marg12_pp": f"[{lo_hm_m12*100:+.2f}, {hi_hm_m12*100:+.2f}]",
            "ci95_hyb_marg_vs_split_ent12_pp": f"[{lo_hm_s12*100:+.2f}, {hi_hm_s12*100:+.2f}]",
            "ci95_hyb_marg_vs_wide12_pp": f"[{lo_hm_w12*100:+.2f}, {hi_hm_w12*100:+.2f}]",
        }
        plan_rows.append(row)
        raw_boards[sname] = {
            "boards_sha256": digest,
            "seed": bseed,
            "n_boards": n_eval,
            "naive_fixed_eps_voi": [float(x) for x in naive0_r],
            "naive_fixed_eps_srch12": [float(x) for x in naive12_r],
            "exact_marg_voi": [float(x) for x in marg0_r],
            "exact_marg_srch12": [float(x) for x in marg12_r],
            "exact_marg_split_ent_srch12": [float(x) for x in split12_r],
            "exact_marg_wide_srch12": [float(x) for x in wide12_r],
            "exact_scalar_trust_srch12": [float(x) for x in scalar12_r],
            "dp_free_blind_0search": [float(x) for x in arm_board["dp_free_blind_0search"]],
            "hybrid_blind_probed_srch12": [float(x) for x in arm_board["hybrid_blind_probed_srch12"]],
            "hybrid_blind_marg_srch12": [float(x) for x in arm_board["hybrid_blind_marg_srch12"]],
            "exact_unknown_dp": [float(x) for x in dp_r] if run_exact_dp else [],
            "per_seed": arm_per_seed_arrays,
        }
        print(
            f"{sname:22s} (N={n_eval:3d}) | MargS12 {row['exact_marg_srch12_ret']*100:5.2f}% | "
            f"SplitEnt {row['exact_marg_split_ent_srch12_ret']*100:5.2f}% | Wide {row['exact_marg_wide_srch12_ret']*100:5.2f}% | "
            f"Blind0 {row['dp_free_blind_0search_ret']*100:5.2f}% | HybMrg {row['hybrid_blind_marg_srch12_ret']*100:5.2f}% "
            f"(vsM {row['ci95_hyb_marg_vs_exact_marg12_pp']} vsS {row['ci95_hyb_marg_vs_split_ent12_pp']} vsW {row['ci95_hyb_marg_vs_wide12_pp']})",
            flush=True,
        )
    return plan_rows, raw_boards


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    p.add_argument("--belief-steps", type=int, default=1800)
    p.add_argument("--pi-steps", type=int, default=300)
    p.add_argument("--rloo-steps", type=int, default=180)
    p.add_argument("--n-eval", type=int, default=64)
    p.add_argument("--n-confirm", type=int, default=128)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--eval-only", action="store_true", help="Reload existing checkpoints without retraining")
    p.add_argument("--out", default="results/phase_b5_3_unknown")
    opt = p.parse_args(argv)

    torch.set_num_threads(opt.threads)
    device = device_for("cpu")
    out_dir = Path(opt.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"

    belief_rows: list[dict] = []
    cross_rows: list[dict] = []
    models: list[tuple[int, UnknownNoiseBeliefNet, nn.Linear, UnknownNoisePlanner]] = []
    belief_eval_suites = [
        ("6x6_cold_t3", 6, 6, 3, 0, 88001),
        ("8x8_cold_t3", 8, 8, 3, 0, 88002),
        ("8x8_cal2_t2", 8, 8, 2, 2, 88003),
        ("12x12_zeroshot_cal2_t3", 12, 12, 3, 2, 88004),
    ]

    if opt.eval_only:
        print("=== PHASE B5.3: RELOADING SAVED CHECKPOINTS (EVAL-ONLY, ZERO RETRAINING) ===", flush=True)
        for seed in opt.seeds:
            ck_b = torch.load(ckpt_dir / f"unknown_belief-seed{seed}.pt", map_location=device, weights_only=False)
            bnet = UnknownNoiseBeliefNet(d=64, ff=160, depth=3).to(device)
            bnet.load_state_dict(ck_b["model"])
            bnet.eval().requires_grad_(False)
            probe = nn.Linear(64, 1).to(device)
            probe.load_state_dict(ck_b["probe"])
            probe.eval().requires_grad_(False)
            saved_sec = float(ck_b.get("train_sec", 0.0))

            torch.manual_seed(seed + 500)
            ctrl_net = UnknownNoiseBeliefNet(d=64, ff=160, depth=3).to(device).eval().requires_grad_(False)
            ctrl_probe = fit_frozen_trust_probe(ctrl_net, seed + 999, device)
            for sname, nr, nc, ts, kc, eseed in belief_eval_suites:
                ev = evaluate_unknown_belief_suite(bnet, probe, ctrl_net, ctrl_probe, 256, nr, nc, ts, kc, eseed, device)
                belief_rows.append({"seed": seed, "suite": sname, "train_sec": round(saved_sec, 2), **ev})

            ck_p = torch.load(ckpt_dir / f"unknown_planner_dp_free-seed{seed}.pt", map_location=device, weights_only=False)
            pln = UnknownNoisePlanner(d_cell=64, d_plan=64, ff=128, n_blocks=2).to(device)
            pln.load_state_dict(ck_p["model"])
            pln.eval().requires_grad_(False)
            models.append((seed, bnet, probe, pln))
            print(f"Reloaded seed={seed} (belief {saved_sec:.1f}s) | 8x8-cold probe AUC {belief_rows[-3]['probe_trust_auc']:.3f} vs 1-row {belief_rows[-3]['one_row_bayes_auc']:.3f} vs exact {belief_rows[-3]['exact_trust_auc']:.3f}", flush=True)
    else:
        print("=== PHASE B5.3: TRAINING BLIND-EPSILON BELIEF & DP-FREE PLANNERS (3 SEEDS) ===", flush=True)
        for seed in opt.seeds:
            bnet, probe, brows = train_unknown_belief(seed, opt.belief_steps, device, out_dir)
            belief_rows.extend(brows)
            pln, t_pln = train_dp_free_unknown_planner(bnet, seed, device, out_dir, opt.pi_steps, opt.rloo_steps)
            print(f"UnkPlanner s={seed} trained: {t_pln:.1f}s (0 DP, 0 exact Bayes, 0 epsilon inputs)", flush=True)
            models.append((seed, bnet, probe, pln))
    write_csv(out_dir / "unknown_belief_metrics.csv", belief_rows)

    torch.set_num_threads(1)
    print("\n=== PHASE B5.3B: DUAL CAUSAL CROSS-ROW SENSOR-TRUST INTERVENTION (STRESS 7-OBS + BUDGET-VALID 3-OF-4) ===", flush=True)
    for seed, bnet, probe, pln in models:
        for cr in (
            evaluate_cross_row_trust_intervention(bnet, probe, pln, n_boards=512, seed=2988002, device=device),
            evaluate_budget_valid_cross_row_intervention(bnet, probe, pln, n_boards=2048, seed=6390003, device=device),
        ):
            row_c = {"seed": seed, **cr}
            cross_rows.append(row_c)
            print(
                f"CrossRow[{cr['regime']:18s}] s={seed} | sel {cr['n_informative_shift']:4d}/{cr['n_boards']} | "
                f"1-row {cr['delta_one_row_max_abs']:.4f} | Exact d={cr['delta_exact_cond']:+.3f} | "
                f"Probe d={cr['delta_probe_cond']:+.3f} (conc {cr['probe_sign_concordance']*100:4.1f}%) | "
                f"r0_reprobe d={cr['delta_row0_reprobe_rate_cond']:+.3f} | act_chg {cr['any_action_change_rate_cond']*100:4.1f}%",
                flush=True,
            )
    write_csv(out_dir / "cross_row_trust_audit.csv", cross_rows)

    print("\n=== PHASE B5.3: ORIGINAL N=64 SUITES (WITH SPLIT-ENTROPY, WIDE, SCALAR-TRUST & 100% DP PARITY) ===", flush=True)
    orig_suites = [
        ("6x6_cold_b5", 6, 6, 5, "uniform", 0, 950001),
        ("8x8_cold_b4", 8, 8, 4, "mixed", 0, 950002),
        ("8x8_cal2_b4", 8, 8, 4, "mixed", 2, 950003),
        ("12x12_zeroshot_cal2_b4", 12, 12, 4, "mixed", 2, 950004),
    ]
    plan_rows, raw_orig = _run_planning_suites(models, orig_suites, opt.n_eval, device, run_exact_dp=True)
    write_csv(out_dir / "unknown_planning.csv", plan_rows)
    (out_dir / "unknown_board_scores.json").write_text(json.dumps(raw_orig, indent=2), encoding="utf-8")

    print(f"\n=== PHASE B5.3: LOCKED UNTOUCHED CONFIRMATION SPLIT (N={opt.n_confirm} BOARDS, SEEDS 2950001..2950004) ===", flush=True)
    confirm_suites = [
        ("6x6_cold_b5", 6, 6, 5, "uniform", 0, 2950001),
        ("8x8_cold_b4", 8, 8, 4, "mixed", 0, 2950002),
        ("8x8_cal2_b4", 8, 8, 4, "mixed", 2, 2950003),
        ("12x12_zeroshot_cal2_b4", 12, 12, 4, "mixed", 2, 2950004),
    ]
    conf_rows, raw_conf = _run_planning_suites(models, confirm_suites, opt.n_confirm, device, run_exact_dp=True)
    write_csv(out_dir / "confirm_128.csv", conf_rows)
    (out_dir / "confirm_128_boards.json").write_text(json.dumps(raw_conf, indent=2), encoding="utf-8")

    (out_dir / "summary.json").write_text(
        json.dumps(
            {"seeds": opt.seeds, "belief": belief_rows, "cross_row_trust": cross_rows, "planning": plan_rows, "confirm_128": conf_rows},
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved all Phase B5.3 unknown-reliability & locked N={opt.n_confirm} confirmation results to {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
