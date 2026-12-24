"""Phase B5.4 Stage-1 diagnostics, data-fitted 2-bank classical comparators, learned-belief lookahead,
exact additive per-decision telescoping decomposition, on-policy belief TV drift, and counterfactual persistence.

Strictly zero leakage:
- `fit_corr_two_bank_moments(seed)` uses ONLY the exact 1,800-step (40,800-example) belief training stream
  `(m, bank, y_next, h)` with zero `z_clean` or `true_eps` access. Explicitly assumes K=2 symmetric rate levels.
- `evaluate_corr_learned_belief_lookahead()` uses ONLY frozen `CorrBankBeliefNet` predictions `(rp, cp)` for
  planning and final commitment (zero exact Bayes or DP oracle); exact joint probabilities are used ONLY for
  evaluating true expected return.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from src.corr_unknown import (
    EPS_HI,
    EPS_LO,
    CorrBankBeliefNet,
    CorrBankPlanner,
    _amortized_corr_rollout_score,
    _col_marg_from_joint,
    _corr_boards_digest,
    _fmt_ci,
    exact_corr_posterior_batch,
    exact_corr_step_posterior,
    init_corr_joint_p,
    sample_corr_bank_boards,
    sample_corr_belief_batch,
    seed_level_paired_t_ci,
)
from src.unknown_noise import paired_bootstrap_ci
from src.verify_paired_results import crossed_seed_board_bootstrap_ci

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "phase_b5_4_correlated"


# ---------------------------------------------------------------------------
# 1. Data-Fitted 2-Bank Classical Moment Estimator (Astra 6.3 Counterexample)
# ---------------------------------------------------------------------------
def fit_corr_two_bank_moments(seed: int) -> dict[str, float | int]:
    """Fit 2-bank symmetric two-level prior `(lo, hi, rho)` strictly from the 40,800 observable `(y_next, h)` belief examples."""
    rng = torch.Generator().manual_seed(830000 + seed)
    specs = [
        (6, "uniform", 0, False),
        (8, "uniform", 0, False),
        (8, "mixed", 0, False),
        (8, "mixed", 2, False),
        (8, "mixed", 2, True),
        (10, "mixed", 2, False),
    ]
    sz = 0
    total = 0.0
    within = 0.0
    between = 0.0
    for step in range(1, 1801):
        nr, reg, cal, coupled = specs[step % len(specs)]
        t_obs = int(torch.randint(0, 6, (1,), generator=rng).item())
        n_b = 24 if nr <= 8 else 16
        m, _, bank, _, _, _, _, y_next, h, _ = sample_corr_belief_batch(
            n_b, nr, nr, t_obs, cal, rng, reg, 2, coupled
        )
        err = y_next.ne(m[torch.arange(n_b), :, h]).double()
        count0 = (err * (bank == 0)).sum(1)
        count1 = err.sum(1) - count0
        k = nr // 2
        total += float(err.mean(1).sum().item())
        within += float(((count0 * (count0 - 1) + count1 * (count1 - 1)) / (2.0 * k * (k - 1))).sum().item())
        between += float((count0 * count1 / (k * k)).sum().item())
        sz += n_b
    mu = total / sz
    d2 = max(0.0, within / sz - mu * mu)
    rho = min(1.0, max(-1.0, (between / sz - mu * mu) / max(d2, 1e-12)))
    return {
        "seed": seed,
        "n_examples": sz,
        "lo": max(0.0, mu - math.sqrt(d2)),
        "hi": min(0.5, mu + math.sqrt(d2)),
        "rho": rho,
    }


def evaluate_fitted_two_bank_on_corr(
    m: torch.Tensor,
    cost: torch.Tensor,
    bank: torch.Tensor,
    cal_eq: torch.Tensor,
    cal_neq: torch.Tensor,
    budget: int,
    fit_lo: float,
    fit_hi: float,
    rho: float,
    mode: str = "0search",
    max_nodes: int = 12,
    branch_k: int = 3,
) -> dict[str, float | int]:
    """Evaluate 2-bank data-fitted classical model (`rho=0` independent or `rho=fit_rho` joint) at `0search`, `s12`, or `dp`.

    Agent decisions use ONLY the fitted `(lo, hi, rho)` marginal likelihood and observable history.
    Exact latent joint distribution supplies evaluation transition weights only.
    """
    assert mode in ("0search", "s12", "dp")
    t_setup0 = time.perf_counter()
    n_rows, n_cols = int(m.shape[0]), int(m.shape[1])
    m_rows = [[int(m[r, h].item()) for h in range(n_cols)] for r in range(n_rows)]
    costs = [int(cost[r].item()) for r in range(n_rows)]
    banks = [int(bank[r].item()) for r in range(n_rows)]
    ceq = [int(cal_eq[r].item()) for r in range(n_rows)]
    cneq = [int(cal_neq[r].item()) for r in range(n_rows)]
    groups = [[r for r in range(n_rows) if banks[r] == b] for b in (0, 1)]
    rates = (float(fit_lo), float(fit_hi))

    factors = []
    for rs in groups:
        table: dict[tuple[int, int], tuple[float, float]] = {}
        for w in range(budget + 1):
            for v in range(budget + 1 - w):
                fs = []
                for e in rates:
                    same = e * e + (1.0 - e) * (1.0 - e)
                    cal_w = 1.0
                    for r in rs:
                        if ceq[r]:
                            cal_w *= same ** ceq[r]
                        if cneq[r]:
                            cal_w *= (1.0 - same) ** cneq[r]
                    fs.append(cal_w * (e ** w) * ((1.0 - e) ** v))
                table[(w, v)] = (fs[0], fs[1])
        factors.append(table)
    setup_ms = (time.perf_counter() - t_setup0) * 1000.0

    post_cache: dict[tuple[tuple[int, ...], tuple[int, ...]], tuple[list[float], float]] = {}

    def get_post(n0_t: tuple[int, ...], n1_t: tuple[int, ...]) -> tuple[list[float], float]:
        ck = (n0_t, n1_t)
        if ck in post_cache:
            return post_cache[ck]
        unnorm = [0.0] * n_cols
        for h in range(n_cols):
            w0 = v0 = 0
            for r in groups[0]:
                if m_rows[r][h]:
                    v0 += n1_t[r]
                    w0 += n0_t[r]
                else:
                    v0 += n0_t[r]
                    w0 += n1_t[r]
            a, b = factors[0][(w0, v0)]
            w1 = v1 = 0
            for r in groups[1]:
                if m_rows[r][h]:
                    v1 += n1_t[r]
                    w1 += n0_t[r]
                else:
                    v1 += n0_t[r]
                    w1 += n1_t[r]
            d, f = factors[1][(w1, v1)]
            unnorm[h] = ((a * d + b * f) * (1.0 + rho) + (a * f + b * d) * (1.0 - rho)) * 0.25
        tot = sum(unnorm)
        if tot <= 1e-300:
            p = [1.0 / n_cols] * n_cols
            res = (p, 1e-300)
        else:
            p = [u / tot for u in unnorm]
            res = (p, tot)
        post_cache[ck] = res
        return res

    def step_p(n0_t: tuple[int, ...], n1_t: tuple[int, ...], r: int, z_cur: float) -> tuple[float, list[float], list[float], tuple[int, ...], tuple[int, ...]]:
        n1_1 = n1_t[:r] + (n1_t[r] + 1,) + n1_t[r + 1:]
        n0_0 = n0_t[:r] + (n0_t[r] + 1,) + n0_t[r + 1:]
        p1, z1 = get_post(n0_t, n1_1)
        p0, z0 = get_post(n0_0, n1_t)
        q1 = z1 / max(z1 + z0, 1e-300)
        return q1, p1, p0, n1_1, n0_0

    dp_memo: dict[tuple[tuple[int, ...], tuple[int, ...], int], tuple[float, int]] = {}

    def solve_dp(n0_t: tuple[int, ...], n1_t: tuple[int, ...], rem: int) -> tuple[float, int]:
        key = (n0_t, n1_t, rem)
        if key in dp_memo:
            return dp_memo[key]
        p_cur, z_cur = get_post(n0_t, n1_t)
        best_v = max(p_cur)
        best_a = -1
        for r in range(n_rows):
            cr = costs[r]
            if cr > rem:
                continue
            q1, _, _, n1_1, n0_0 = step_p(n0_t, n1_t, r, z_cur)
            v1, _ = solve_dp(n0_t, n1_1, rem - cr)
            v0, _ = solve_dp(n0_0, n1_t, rem - cr)
            ev = q1 * v1 + (1.0 - q1) * v0
            if ev > best_v + 1e-12:
                best_v = ev
                best_a = r
        dp_memo[key] = (best_v, best_a)
        return best_v, best_a

    def rank_voi_eig(n0_t: tuple[int, ...], n1_t: tuple[int, ...], legal: list[int]) -> list[tuple[float, float, int]]:
        p_cur, z_cur = get_post(n0_t, n1_t)
        cur_max = max(p_cur)
        h_cur = -sum(x * math.log2(x) for x in p_cur if x > 1e-12)
        scored: list[tuple[float, float, int]] = []
        for r in legal:
            q1, p1, p0, _, _ = step_p(n0_t, n1_t, r, z_cur)
            q0 = 1.0 - q1
            voi = (q1 * max(p1) + q0 * max(p0) - cur_max) / float(costs[r])
            h1 = -sum(x * math.log2(x) for x in p1 if x > 1e-12)
            h0 = -sum(x * math.log2(x) for x in p0 if x > 1e-12)
            eig = (h_cur - (q1 * h1 + q0 * h0)) / float(costs[r])
            scored.append((round(voi, 9), round(eig, 9), r))
        scored.sort(key=lambda x: (-x[0], -x[1], x[2]))
        return scored

    def choose_action(n0_t: tuple[int, ...], n1_t: tuple[int, ...], rem: int) -> tuple[int, int, float]:
        t0 = time.perf_counter()
        legal = [r for r in range(n_rows) if costs[r] <= rem]
        if not legal:
            return -1, 0, (time.perf_counter() - t0) * 1000.0
        if mode == "dp":
            _, ba = solve_dp(n0_t, n1_t, rem)
            return ba, 0, (time.perf_counter() - t0) * 1000.0
        scored = rank_voi_eig(n0_t, n1_t, legal)
        if mode == "0search" or max_nodes <= 0:
            return scored[0][2], 0, (time.perf_counter() - t0) * 1000.0

        nodes = 0
        local_memo: dict[tuple[tuple[int, ...], tuple[int, ...], int, int], float] = {}

        def search(sn0: tuple[int, ...], sn1: tuple[int, ...], srem: int, depth: int) -> float:
            nonlocal nodes
            mk = (sn0, sn1, srem, depth)
            if mk in local_memo:
                return local_memo[mk]
            p_c, z_c = get_post(sn0, sn1)
            best = max(p_c)
            if depth <= 0 or nodes >= max_nodes:
                local_memo[mk] = best
                return best
            lg = [r for r in range(n_rows) if costs[r] <= srem]
            if not lg:
                local_memo[mk] = best
                return best
            nodes += 1
            cand = [x[2] for x in rank_voi_eig(sn0, sn1, lg)[:branch_k]]
            for r in cand:
                q1, _, _, n1_1, n0_0 = step_p(sn0, sn1, r, z_c)
                v1 = search(sn0, n1_1, srem - costs[r], depth - 1)
                v0 = search(n0_0, sn1, srem - costs[r], depth - 1)
                ev = q1 * v1 + (1.0 - q1) * v0
                if ev > best:
                    best = ev
            local_memo[mk] = best
            return best

        top_c = [x[2] for x in scored[:branch_k]]
        _, z_root = get_post(n0_t, n1_t)
        best_r, best_ev = top_c[0], -1.0
        for r in top_c:
            q1, _, _, n1_1, n0_0 = step_p(n0_t, n1_t, r, z_root)
            ev = q1 * search(n0_t, n1_1, rem - costs[r], 2) + (1.0 - q1) * search(n0_0, n1_t, rem - costs[r], 2)
            if ev > best_ev + 1e-12:
                best_ev = ev
                best_r = r
        return best_r, nodes, (time.perf_counter() - t0) * 1000.0

    # Evaluate exact true-world expected return along the fitted agent's policy tree
    jp0 = init_corr_joint_p(n_cols, banks, ceq, cneq, 2)
    zero_t = (0,) * n_rows
    total_exp_ms = setup_ms
    max_step_nodes = 0

    def eval_tree(n0_t: tuple[int, ...], n1_t: tuple[int, ...], rem: int, jp: list[float], prob_w: float) -> float:
        nonlocal total_exp_ms, max_step_nodes
        act, nd, ms = choose_action(n0_t, n1_t, rem)
        total_exp_ms += prob_w * ms
        if nd > max_step_nodes:
            max_step_nodes = nd
        if act < 0:
            p_ag, _ = get_post(n0_t, n1_t)
            guess = max(range(n_cols), key=lambda h: p_ag[h])
            true_cm = _col_marg_from_joint(jp, n_cols, 2)
            return true_cm[guess]
        q1_true, jp1, jp0_o = exact_corr_step_posterior(jp, m_rows[act], banks[act], 2)
        q0_true = 1.0 - q1_true
        val = 0.0
        if q1_true > 1e-12:
            val += q1_true * eval_tree(n0_t, n1_t[:act] + (n1_t[act] + 1,) + n1_t[act + 1:], rem - costs[act], jp1, prob_w * q1_true)
        if q0_true > 1e-12:
            val += q0_true * eval_tree(n0_t[:act] + (n0_t[act] + 1,) + n0_t[act + 1:], n1_t, rem - costs[act], jp0_o, prob_w * q0_true)
        return val

    ev_ret = eval_tree(zero_t, zero_t, budget, jp0, 1.0)
    return {
        "expected_return": ev_ret,
        "exp_ms": total_exp_ms,
        "max_step_nodes_observed": max_step_nodes,
    }


# ---------------------------------------------------------------------------
# 2. No-Training Multi-Step Lookahead on Frozen CorrBankBeliefNet (0 Exact Oracle)
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_corr_learned_belief_lookahead(
    bnet: CorrBankBeliefNet,
    m: torch.Tensor,
    cost: torch.Tensor,
    bank: torch.Tensor,
    cal_eq: torch.Tensor,
    cal_neq: torch.Tensor,
    budget: int,
    n_banks: int,
    lookahead_depth: int,  # e.g., 3 for LB-3Step, or budget for LB-DP
    device: torch.device = torch.device("cpu"),
    batch_size: int = 512,
    branch_k: int | None = None,
    shared_cache: dict | None = None,
) -> dict[str, float]:
    """Evaluate lookahead (depth-`lookahead_depth` or full DP when `lookahead_depth >= budget` and `branch_k is None`)
    using ONLY frozen `CorrBankBeliefNet` `(rp, cp)` predictions (zero exact Bayes, zero oracle!).

    Reuses `shared_cache` across `LB-3Step` and `LB-DP` on the same board so no state is evaluated twice.
    """
    t0 = time.perf_counter()
    nr, nc = int(m.shape[0]), int(m.shape[1])
    m_rows = [[int(m[r, h].item()) for h in range(nc)] for r in range(nr)]
    costs = [int(cost[r].item()) for r in range(nr)]
    banks = [int(bank[r].item()) for r in range(nr)]
    ceq = [int(cal_eq[r].item()) for r in range(nr)]
    cneq = [int(cal_neq[r].item()) for r in range(nr)]

    m_dev = m.unsqueeze(0).to(device)
    bk_dev = bank.unsqueeze(0).to(device)
    ce_dev = cal_eq.unsqueeze(0).to(device)
    cn_dev = cal_neq.unsqueeze(0).to(device)
    co_dev = cost.unsqueeze(0).to(device)

    pred_cache: dict[tuple[tuple[int, ...], tuple[int, ...]], tuple[list[float], list[float]]] = (
        shared_cache if shared_cache is not None else {}
    )

    def ensure_states(state_keys: list[tuple[tuple[int, ...], tuple[int, ...]]]) -> None:
        missing = [k for k in state_keys if k not in pred_cache]
        if not missing:
            return
        for s_idx in range(0, len(missing), batch_size):
            chunk = missing[s_idx: s_idx + batch_size]
            bs = len(chunk)
            n0_t = torch.tensor([k[0] for k in chunk], dtype=torch.long, device=device)
            n1_t = torch.tensor([k[1] for k in chunk], dtype=torch.long, device=device)
            rl, cl = bnet(
                m_dev.expand(bs, -1, -1), bk_dev.expand(bs, -1),
                n0_t, n1_t, ce_dev.expand(bs, -1), cn_dev.expand(bs, -1), co_dev.expand(bs, -1),
            )
            rps = rl.sigmoid().cpu().tolist()
            cps = cl.softmax(dim=-1).cpu().tolist()
            for k, rp_i, cp_i in zip(chunk, rps, cps):
                pred_cache[k] = (rp_i, cp_i)

    def _top_k_learned_rows(sn0: tuple[int, ...], sn1: tuple[int, ...], legal: list[int], k_cap: int) -> list[int]:
        if len(legal) <= k_cap:
            return legal
        ensure_states([(sn0, sn1)])
        rp, cp = pred_cache[(sn0, sn1)]
        # Score by 1-step learned sharpness*entropy / cost (zero extra forward passes!)
        scored = []
        for r in legal:
            mu_r = sum(cp[h] for h in range(nc) if m_rows[r][h] == 1)
            sharp = min(1.2, max(0.1, abs(2.0 * rp[r] - 1.0) / max(abs(2.0 * mu_r - 1.0), 0.15)))
            mc = min(1.0 - 1e-5, max(1e-5, mu_r))
            h_mu = -(mc * math.log2(mc) + (1.0 - mc) * math.log2(1.0 - mc))
            scored.append(((h_mu * sharp) / float(costs[r]), -r, r))
        scored.sort(reverse=True)
        return [x[2] for x in scored[:k_cap]]

    def collect_frontier(root_n0: tuple[int, ...], root_n1: tuple[int, ...], rem0: int, max_d: int) -> None:
        frontier = {(root_n0, root_n1, rem0)}
        to_eval = {(root_n0, root_n1)}
        for _ in range(max_d):
            if branch_k is not None:
                ensure_states([(sn0, sn1) for sn0, sn1, _ in frontier])
            nxt = set()
            for sn0, sn1, srem in frontier:
                lg = [r for r in range(nr) if costs[r] <= srem]
                if not lg:
                    continue
                cand = _top_k_learned_rows(sn0, sn1, lg, branch_k) if branch_k is not None else lg
                for r in cand:
                    cr = costs[r]
                    s1 = (sn0, sn1[:r] + (sn1[r] + 1,) + sn1[r + 1:], srem - cr)
                    s0 = (sn0[:r] + (sn0[r] + 1,) + sn0[r + 1:], sn1, srem - cr)
                    if (s1[0], s1[1]) not in to_eval:
                        to_eval.add((s1[0], s1[1]))
                        nxt.add(s1)
                    if (s0[0], s0[1]) not in to_eval:
                        to_eval.add((s0[0], s0[1]))
                        nxt.add(s0)
            frontier = nxt
            if not frontier:
                break
        ensure_states(list(to_eval))

    full_dp = (lookahead_depth >= budget) and (branch_k is None)
    zero_t = (0,) * nr
    if full_dp:
        collect_frontier(zero_t, zero_t, budget, budget)

    memo: dict[tuple[tuple[int, ...], tuple[int, ...], int, int], tuple[float, int]] = {}

    def lb_value(sn0: tuple[int, ...], sn1: tuple[int, ...], srem: int, d_left: int) -> tuple[float, int]:
        key = (sn0, sn1, srem, d_left if not full_dp else -1)
        if key in memo:
            return memo[key]
        rp, cp = pred_cache[(sn0, sn1)]
        best_v = max(cp)
        best_a = -1
        if d_left <= 0:
            memo[key] = (best_v, best_a)
            return best_v, best_a
        legal = [r for r in range(nr) if costs[r] <= srem]
        if not legal:
            memo[key] = (best_v, best_a)
            return best_v, best_a
        cand = _top_k_learned_rows(sn0, sn1, legal, branch_k) if branch_k is not None else legal
        h_cur = -sum(x * math.log2(x) for x in cp if x > 1e-12)
        best_key = (round(best_v, 9), -1e9, -1)
        for r in cand:
            cr = costs[r]
            q1 = min(max(rp[r], 1e-6), 1.0 - 1e-6)
            q0 = 1.0 - q1
            n1_1 = sn1[:r] + (sn1[r] + 1,) + sn1[r + 1:]
            n0_0 = sn0[:r] + (sn0[r] + 1,) + sn0[r + 1:]
            v1, _ = lb_value(sn0, n1_1, srem - cr, d_left - 1)
            v0, _ = lb_value(n0_0, sn1, srem - cr, d_left - 1)
            ev = q1 * v1 + q0 * v0
            _, cp1 = pred_cache[(sn0, n1_1)]
            _, cp0 = pred_cache[(n0_0, sn1)]
            h1 = -sum(x * math.log2(x) for x in cp1 if x > 1e-12)
            h0 = -sum(x * math.log2(x) for x in cp0 if x > 1e-12)
            eig = (h_cur - (q1 * h1 + q0 * h0)) / float(cr)
            ck = (round(ev, 9), round(eig, 9), -r)
            if ck > best_key:
                best_key = ck
                best_v = ev
                best_a = r
        memo[key] = (best_v, best_a)
        return best_v, best_a

    jp0 = init_corr_joint_p(nc, banks, ceq, cneq, n_banks)

    def eval_true(n0_t: tuple[int, ...], n1_t: tuple[int, ...], rem: int, jp: list[float]) -> float:
        legal = [r for r in range(nr) if costs[r] <= rem]
        if not legal:
            ensure_states([(n0_t, n1_t)])
            _, cp = pred_cache[(n0_t, n1_t)]
            guess = max(range(nc), key=lambda h: cp[h])
            return _col_marg_from_joint(jp, nc, n_banks)[guess]
        d_eff = min(lookahead_depth, rem)
        if not full_dp:
            collect_frontier(n0_t, n1_t, rem, d_eff)
        _, act = lb_value(n0_t, n1_t, rem, d_eff)
        if act < 0:
            _, cp = pred_cache[(n0_t, n1_t)]
            guess = max(range(nc), key=lambda h: cp[h])
            return _col_marg_from_joint(jp, nc, n_banks)[guess]
        q1_t, jp1, jp0_o = exact_corr_step_posterior(jp, m_rows[act], banks[act], n_banks)
        q0_t = 1.0 - q1_t
        val = 0.0
        if q1_t > 1e-12:
            val += q1_t * eval_true(n0_t, n1_t[:act] + (n1_t[act] + 1,) + n1_t[act + 1:], rem - costs[act], jp1)
        if q0_t > 1e-12:
            val += q0_t * eval_true(n0_t[:act] + (n0_t[act] + 1,) + n0_t[act + 1:], n1_t, rem - costs[act], jp0_o)
        return val

    ret = eval_true(zero_t, zero_t, budget, jp0)
    return {"expected_return": ret, "elapsed_ms": (time.perf_counter() - t0) * 1000.0, "unique_states": float(len(pred_cache))}


# ---------------------------------------------------------------------------
# 3. Exact Additive Per-Decision Telescoping + On-Policy TV Drift + Ceilings
# ---------------------------------------------------------------------------
@torch.no_grad()
def analyze_cold_start_telescoping_and_ceilings(
    bnet: CorrBankBeliefNet,
    planner: CorrBankPlanner,
    m: torch.Tensor,
    cost: torch.Tensor,
    bank: torch.Tensor,
    cal_eq: torch.Tensor,
    cal_neq: torch.Tensor,
    budget: int = 5,
    n_banks: int = 2,
    device: torch.device = torch.device("cpu"),
    compute_ceilings: bool = True,
) -> dict[str, float]:
    """Exact additive telescoping value-loss decomposition (Decisions 1..5 + Final Guess == Exact DP - Neural0),
    on-policy intermediate belief TV drift (t = 0..5), and training-target ceilings on one cold-start board."""
    nr, nc = int(m.shape[0]), int(m.shape[1])
    m_rows = [[int(m[r, h].item()) for h in range(nc)] for r in range(nr)]
    costs = [int(cost[r].item()) for r in range(nr)]
    banks = [int(bank[r].item()) for r in range(nr)]
    ceq = [int(cal_eq[r].item()) for r in range(nr)]
    cneq = [int(cal_neq[r].item()) for r in range(nr)]
    p0 = init_corr_joint_p(nc, banks, ceq, cneq, n_banks)

    # 1. Full Exact DP table V*(n0, n1, rem) & exact Q*(n0, n1, rem, r)
    dp_v: dict[tuple[tuple[int, ...], tuple[int, ...], int], float] = {}
    dp_q: dict[tuple[tuple[int, ...], tuple[int, ...], int], list[float]] = {}

    def solve_exact(n0: tuple[int, ...], n1: tuple[int, ...], rem: int, jp: list[float]) -> float:
        key = (n0, n1, rem)
        if key in dp_v:
            return dp_v[key]
        cur = max(_col_marg_from_joint(jp, nc, n_banks))
        if rem <= 0:
            dp_v[key] = cur
            return cur
        qs = [-1.0] * nr
        best = cur
        for r in range(nr):
            cr = costs[r]
            if cr > rem:
                continue
            q1, jp1, jp0_o = exact_corr_step_posterior(jp, m_rows[r], banks[r], n_banks)
            q0 = 1.0 - q1
            ev = 0.0
            if q1 > 1e-12:
                ev += q1 * solve_exact(n0, n1[:r] + (n1[r] + 1,) + n1[r + 1:], rem - cr, jp1)
            if q0 > 1e-12:
                ev += q0 * solve_exact(n0[:r] + (n0[r] + 1,) + n0[r + 1:], n1, rem - cr, jp0_o)
            qs[r] = ev
            if ev > best:
                best = ev
        dp_v[key] = best
        dp_q[key] = qs
        return best

    zero_t = (0,) * nr
    exact_dp_val = solve_exact(zero_t, zero_t, budget, p0)

    # 2. Walk Neural0's exact probability tree -> exact telescoping losses + on-policy TV drift
    m_d = m.unsqueeze(0).to(device)
    bk_d = bank.unsqueeze(0).to(device)
    ce_d = cal_eq.unsqueeze(0).to(device)
    cn_d = cal_neq.unsqueeze(0).to(device)
    co_d = cost.unsqueeze(0).to(device)

    dec_loss = [0.0] * budget
    tv_by_t = [0.0] * (budget + 1)
    step2_rep = 0.0
    final_guess_loss = 0.0

    def walk_nn(n0: tuple[int, ...], n1: tuple[int, ...], rem: int, jp: list[float], step: int, first_r: int, prob_w: float) -> float:
        nonlocal step2_rep, final_guess_loss
        n0_d = torch.tensor([n0], dtype=torch.long, device=device)
        n1_d = torch.tensor([n1], dtype=torch.long, device=device)
        rl, cl, cells, _ = bnet.forward_with_cells(m_d, bk_d, n0_d, n1_d, ce_d, cn_d, co_d)
        rp = rl.sigmoid()
        cp = cl.softmax(dim=-1)
        cp_list = cp[0].cpu().tolist()
        true_cm = _col_marg_from_joint(jp, nc, n_banks)
        tv = 0.5 * sum(abs(a - b) for a, b in zip(cp_list, true_cm))
        tv_by_t[step] += prob_w * tv

        if rem <= 0 or all(costs[r] > rem for r in range(nr)):
            guess = max(range(nc), key=lambda h: cp_list[h])
            final_guess_loss += prob_w * (max(true_cm) - true_cm[guess])
            return true_cm[guess]

        bud_d = torch.tensor([rem], dtype=torch.long, device=device)
        leg_d = co_d <= bud_d[:, None]
        lg, _ = planner(m_d, bk_d, n0_d, n1_d, ce_d, cn_d, cells, rp, cp, co_d, bud_d, leg_d)
        act = int(lg.masked_fill(~leg_d, -torch.inf).argmax(dim=-1).item())
        v_star = dp_v[(n0, n1, rem)]
        q_act = dp_q[(n0, n1, rem)][act]
        dec_loss[step] += prob_w * (v_star - q_act)
        if step == 1 and act == first_r:
            step2_rep += prob_w

        q1, jp1, jp0_o = exact_corr_step_posterior(jp, m_rows[act], banks[act], n_banks)
        q0 = 1.0 - q1
        val = 0.0
        if q1 > 1e-12:
            val += q1 * walk_nn(n0, n1[:act] + (n1[act] + 1,) + n1[act + 1:], rem - costs[act], jp1, step + 1, act if step == 0 else first_r, prob_w * q1)
        if q0 > 1e-12:
            val += q0 * walk_nn(n0[:act] + (n0[act] + 1,) + n0[act + 1:], n1, rem - costs[act], jp0_o, step + 1, act if step == 0 else first_r, prob_w * q0)
        return val

    nn0_val = walk_nn(zero_t, zero_t, budget, p0, 0, -1, 1.0)
    # Exact mathematical telescoping identity check!
    tele_sum = sum(dec_loss) + final_guess_loss
    assert abs(tele_sum - (exact_dp_val - nn0_val)) < 1e-9, f"Telescoping mismatch: {tele_sum} vs {exact_dp_val - nn0_val}"

    out: dict[str, float] = {
        "exact_dp": exact_dp_val,
        "nn0_ret": nn0_val,
        "step2_repeat": step2_rep,
        "loss_final_guess": final_guess_loss,
    }
    for t_i in range(budget):
        out[f"loss_dec{t_i + 1}"] = dec_loss[t_i]
    for t_i in range(budget + 1):
        out[f"tv_t{t_i}"] = tv_by_t[t_i]

    if compute_ceilings:
        # 3. Exact 1-step VOI+EIG on exact belief
        def eval_exact_1step(rem: int, jp: list[float]) -> float:
            cur = max(_col_marg_from_joint(jp, nc, n_banks))
            legal = [r for r in range(nr) if costs[r] <= rem]
            if not legal:
                return cur
            cm = _col_marg_from_joint(jp, nc, n_banks)
            h0 = -sum(x * math.log2(x) for x in cm if x > 1e-12)
            best_r, best_k = -1, (-1e9, -1e9, 0)
            for r in legal:
                q1, jp1, jp0_o = exact_corr_step_posterior(jp, m_rows[r], banks[r], n_banks)
                q0 = 1.0 - q1
                cm1 = _col_marg_from_joint(jp1, nc, n_banks)
                cm0 = _col_marg_from_joint(jp0_o, nc, n_banks)
                voi = (q1 * max(cm1) + q0 * max(cm0) - cur) / float(costs[r])
                h1 = -sum(x * math.log2(x) for x in cm1 if x > 1e-12)
                h0o = -sum(x * math.log2(x) for x in cm0 if x > 1e-12)
                eig = (h0 - (q1 * h1 + q0 * h0o)) / float(costs[r])
                k = (round(voi, 9), round(eig, 9), -r)
                if k > best_k:
                    best_k, best_r = k, r
            q1, jp1, jp0_o = exact_corr_step_posterior(jp, m_rows[best_r], banks[best_r], n_banks)
            q0 = 1.0 - q1
            return (q1 * eval_exact_1step(rem - costs[best_r], jp1) if q1 > 1e-12 else 0.0) + (q0 * eval_exact_1step(rem - costs[best_r], jp0_o) if q0 > 1e-12 else 0.0)

        out["exact_1step_voi_eig"] = eval_exact_1step(budget, p0)

        # 4. Exact DP banning Step-2 repeat
        ban_memo: dict[tuple[tuple[int, ...], tuple[int, ...], int, int], float] = {}

        def solve_ban(n0: tuple[int, ...], n1: tuple[int, ...], rem: int, jp: list[float], step: int, first_r: int) -> float:
            bk = (n0, n1, rem, first_r if step == 1 else -1)
            if bk in ban_memo:
                return ban_memo[bk]
            best = max(_col_marg_from_joint(jp, nc, n_banks))
            for r in range(nr):
                if costs[r] > rem or (step == 1 and r == first_r):
                    continue
                q1, jp1, jp0_o = exact_corr_step_posterior(jp, m_rows[r], banks[r], n_banks)
                q0 = 1.0 - q1
                ev = (q1 * solve_ban(n0, n1[:r] + (n1[r] + 1,) + n1[r + 1:], rem - costs[r], jp1, step + 1, r if step == 0 else first_r) if q1 > 1e-12 else 0.0) + (
                    q0 * solve_ban(n0[:r] + (n0[r] + 1,) + n0[r + 1:], n1, rem - costs[r], jp0_o, step + 1, r if step == 0 else first_r) if q0 > 1e-12 else 0.0
                )
                if ev > best:
                    best = ev
            ban_memo[bk] = best
            return best

        out["exact_dp_ban_step2_rep"] = solve_ban(zero_t, zero_t, budget, p0, 0, -1)

        # 5. Continuation heuristic alone + 1-round PI ceiling + 3-round PI ceiling (all using frozen bnet's heuristic/shaped reward!)
        # Cache heuristic action & shaped terminal reward over reachable states via batched bnet evaluation
        heur_pred: dict[tuple[tuple[int, ...], tuple[int, ...]], tuple[int, float, float]] = {}
        # Wait: evaluating exact 1-round / 3-round PI ceiling on exact states only needs states reachable by DP/PI.
        # Enumerate all reachable (n0, n1) states up to budget (20,349 for 8x8 b=5) ONLY if caller requested ceilings!
        # To keep ceiling check ultra-fast, compute exact heuristic policy & 1/3-round PI over exact true transitions with EXACT terminal shaped reward,
        # AND compute heuristic-alone on learned belief along its own 16-leaf tree!
        def eval_heur_alone(n0: tuple[int, ...], n1: tuple[int, ...], rem: int, jp: list[float]) -> float:
            n0_d = torch.tensor([n0], dtype=torch.long, device=device)
            n1_d = torch.tensor([n1], dtype=torch.long, device=device)
            rl, cl, _, _ = bnet.forward_with_cells(m_d, bk_d, n0_d, n1_d, ce_d, cn_d, co_d)
            cp = cl.softmax(dim=-1)
            legal = co_d <= rem
            if not legal.any():
                guess = int(cp[0].argmax().item())
                return _col_marg_from_joint(jp, nc, n_banks)[guess]
            act = int(_amortized_corr_rollout_score(m_d, rl.sigmoid(), cp, co_d, legal).argmax(dim=1).item())
            q1, jp1, jp0_o = exact_corr_step_posterior(jp, m_rows[act], banks[act], n_banks)
            q0 = 1.0 - q1
            return (q1 * eval_heur_alone(n0, n1[:act] + (n1[act] + 1,) + n1[act + 1:], rem - costs[act], jp1) if q1 > 1e-12 else 0.0) + (
                q0 * eval_heur_alone(n0[:act] + (n0[act] + 1,) + n0[act + 1:], n1, rem - costs[act], jp0_o) if q0 > 1e-12 else 0.0
            )

        out["heur_continuation_alone"] = eval_heur_alone(zero_t, zero_t, budget, p0)

        # 6. Exact shaped-reward optimum & exact 1-round vs 3-round PI ceiling (using exact posterior for fast O(20k) tabular sweep)
        # Note: Shaped reward E[0.5*1[argmax==h] + 0.5*p[h] | s_T] = 0.5*max(p) + 0.5*sum(p^2).
        sh_opt_memo: dict[tuple[tuple[int, ...], tuple[int, ...], int], tuple[float, int]] = {}

        def solve_shaped_opt(n0: tuple[int, ...], n1: tuple[int, ...], rem: int, jp: list[float]) -> tuple[float, int]:
            key = (n0, n1, rem)
            if key in sh_opt_memo:
                return sh_opt_memo[key]
            cm = _col_marg_from_joint(jp, nc, n_banks)
            best_v = 0.5 * max(cm) + 0.5 * sum(x * x for x in cm)
            best_a = -1
            if rem > 0:
                for r in range(nr):
                    if costs[r] > rem:
                        continue
                    q1, jp1, jp0_o = exact_corr_step_posterior(jp, m_rows[r], banks[r], n_banks)
                    q0 = 1.0 - q1
                    ev = (q1 * solve_shaped_opt(n0, n1[:r] + (n1[r] + 1,) + n1[r + 1:], rem - costs[r], jp1)[0] if q1 > 1e-12 else 0.0) + (
                        q0 * solve_shaped_opt(n0[:r] + (n0[r] + 1,) + n0[r + 1:], n1, rem - costs[r], jp0_o)[0] if q0 > 1e-12 else 0.0
                    )
                    if ev > best_v + 1e-12:
                        best_v = ev
                        best_a = r
            sh_opt_memo[key] = (best_v, best_a)
            return best_v, best_a

        solve_shaped_opt(zero_t, zero_t, budget, p0)

        def eval_policy_from_memo(act_map: dict, n0: tuple[int, ...], n1: tuple[int, ...], rem: int, jp: list[float]) -> float:
            act = act_map[(n0, n1, rem)][1]
            if act < 0 or rem <= 0:
                return max(_col_marg_from_joint(jp, nc, n_banks))
            q1, jp1, jp0_o = exact_corr_step_posterior(jp, m_rows[act], banks[act], n_banks)
            q0 = 1.0 - q1
            return (q1 * eval_policy_from_memo(act_map, n0, n1[:act] + (n1[act] + 1,) + n1[act + 1:], rem - costs[act], jp1) if q1 > 1e-12 else 0.0) + (
                q0 * eval_policy_from_memo(act_map, n0[:act] + (n0[act] + 1,) + n0[act + 1:], n1, rem - costs[act], jp0_o) if q0 > 1e-12 else 0.0
            )

        out["shaped_reward_dp_opt"] = eval_policy_from_memo(sh_opt_memo, zero_t, zero_t, budget, p0)

        # Tabular exact-posterior policy iteration starting from `_amortized_corr_rollout_score` on exact (rp, cp) -> 1-round & 3-round PI ceilings!
        # Compute base policy pi_0(s) = argmax _amortized_corr_rollout_score on exact (rp, cp)
        exact_jp_cache: dict[tuple[tuple[int, ...], tuple[int, ...], int], list[float]] = {}
        states_by_rem: list[list[tuple[tuple[int, ...], tuple[int, ...], int]]] = [[] for _ in range(budget + 1)]

        def collect_exact(n0: tuple[int, ...], n1: tuple[int, ...], rem: int, jp: list[float]) -> None:
            k = (n0, n1, rem)
            if k in exact_jp_cache:
                return
            exact_jp_cache[k] = jp
            states_by_rem[rem].append(k)
            if rem <= 0:
                return
            for r in range(nr):
                if costs[r] > rem:
                    continue
                q1, jp1, jp0_o = exact_corr_step_posterior(jp, m_rows[r], banks[r], n_banks)
                if q1 > 1e-12:
                    collect_exact(n0, n1[:r] + (n1[r] + 1,) + n1[r + 1:], rem - costs[r], jp1)
                if 1.0 - q1 > 1e-12:
                    collect_exact(n0[:r] + (n0[r] + 1,) + n0[r + 1:], n1, rem - costs[r], jp0_o)

        collect_exact(zero_t, zero_t, budget, p0)

        # Base policy pi_0 = exact-belief sharpness heuristic
        pi: dict[tuple[tuple[int, ...], tuple[int, ...], int], int] = {}
        for rem in range(1, budget + 1):
            for k in states_by_rem[rem]:
                jp = exact_jp_cache[k]
                cm = _col_marg_from_joint(jp, nc, n_banks)
                best_r, best_sc = -1, -1e9
                for r in range(nr):
                    if costs[r] > rem:
                        continue
                    q1, _, _ = exact_corr_step_posterior(jp, m_rows[r], banks[r], n_banks)
                    mu_r = sum(cm[h] for h in range(nc) if m_rows[r][h] == 1)
                    sharp = min(1.2, max(0.1, abs(2.0 * q1 - 1.0) / max(abs(2.0 * mu_r - 1.0), 0.15)))
                    mu_c = min(1.0 - 1e-5, max(1e-5, mu_r))
                    h_mu = -(mu_c * math.log2(mu_c) + (1.0 - mu_c) * math.log2(1.0 - mu_c))
                    sc = (h_mu * sharp) / float(costs[r])
                    if sc > best_sc:
                        best_sc, best_r = sc, r
                pi[k] = best_r

        def eval_pi_value(policy: dict, shaped: bool = True) -> dict[tuple[tuple[int, ...], tuple[int, ...], int], float]:
            v_tab: dict[tuple[tuple[int, ...], tuple[int, ...], int], float] = {}
            for rem in range(0, budget + 1):
                for k in states_by_rem[rem]:
                    n0, n1, _ = k
                    jp = exact_jp_cache[k]
                    if rem == 0 or policy.get(k, -1) < 0:
                        cm = _col_marg_from_joint(jp, nc, n_banks)
                        v_tab[k] = (0.5 * max(cm) + 0.5 * sum(x * x for x in cm)) if shaped else max(cm)
                    else:
                        r = policy[k]
                        q1, _, _ = exact_corr_step_posterior(jp, m_rows[r], banks[r], n_banks)
                        q0 = 1.0 - q1
                        v1 = v_tab[(n0, n1[:r] + (n1[r] + 1,) + n1[r + 1:], rem - costs[r])] if q1 > 1e-12 else 0.0
                        v0 = v_tab[(n0[:r] + (n0[r] + 1,) + n0[r + 1:], n1, rem - costs[r])] if q0 > 1e-12 else 0.0
                        v_tab[k] = q1 * v1 + q0 * v0
            return v_tab

        for pi_round in (1, 2, 3):
            v_sh = eval_pi_value(pi, shaped=True)
            new_pi: dict[tuple[tuple[int, ...], tuple[int, ...], int], int] = {}
            for rem in range(1, budget + 1):
                for k in states_by_rem[rem]:
                    n0, n1, _ = k
                    jp = exact_jp_cache[k]
                    best_r, best_ev = -1, -1e9
                    for r in range(nr):
                        if costs[r] > rem:
                            continue
                        q1, _, _ = exact_corr_step_posterior(jp, m_rows[r], banks[r], n_banks)
                        q0 = 1.0 - q1
                        v1 = v_sh[(n0, n1[:r] + (n1[r] + 1,) + n1[r + 1:], rem - costs[r])] if q1 > 1e-12 else 0.0
                        v0 = v_sh[(n0[:r] + (n0[r] + 1,) + n0[r + 1:], n1, rem - costs[r])] if q0 > 1e-12 else 0.0
                        ev = q1 * v1 + q0 * v0
                        if ev > best_ev + 1e-12:
                            best_ev, best_r = ev, r
                    new_pi[k] = best_r
            pi = new_pi
            if pi_round in (1, 3):
                v_acc = eval_pi_value(pi, shaped=False)
                out[f"pi_round{pi_round}_ceiling"] = v_acc[(zero_t, zero_t, budget)]

    return out


# ---------------------------------------------------------------------------
# Parallel Workers & Full Stage-1 Artifact Runner
# ---------------------------------------------------------------------------
def _worker_fitted_suite(args: tuple) -> tuple[str, str, int, dict[str, list[float]]]:
    split_k, sname, cfg, seed, fit = args
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(int(cfg["seed"]))
    m, cost, bank, _, _, ce, cn = sample_corr_bank_boards(
        int(cfg["n_boards"]), int(cfg["size"]), int(cfg["size"]), rng,
        cost_regime=cfg["cost_regime"], n_banks=int(cfg["n_banks"]),
        k_cal_single=int(cfg["k_cal_single"]), cost_coupled=bool(cfg["cost_coupled"]),
    )
    nb = int(cfg["n_boards"])
    bud = int(cfg["budget"])
    res: dict[str, list[float]] = {
        "fitted_indep_0search": [],
        "fitted_joint_0search": [],
        "fitted_indep_srch12": [],
        "fitted_joint_srch12": [],
        "fitted_joint_dp": [],
        "fitted_joint_0search_ms": [],
        "fitted_joint_srch12_ms": [],
        "fitted_joint_dp_ms": [],
    }
    for i in range(nb):
        r_i0 = evaluate_fitted_two_bank_on_corr(m[i], cost[i], bank[i], ce[i], cn[i], bud, fit["lo"], fit["hi"], 0.0, "0search", 0, 3)
        r_j0 = evaluate_fitted_two_bank_on_corr(m[i], cost[i], bank[i], ce[i], cn[i], bud, fit["lo"], fit["hi"], fit["rho"], "0search", 0, 3)
        r_i12 = evaluate_fitted_two_bank_on_corr(m[i], cost[i], bank[i], ce[i], cn[i], bud, fit["lo"], fit["hi"], 0.0, "s12", 12, 3)
        r_j12 = evaluate_fitted_two_bank_on_corr(m[i], cost[i], bank[i], ce[i], cn[i], bud, fit["lo"], fit["hi"], fit["rho"], "s12", 12, 3)
        r_jdp = evaluate_fitted_two_bank_on_corr(m[i], cost[i], bank[i], ce[i], cn[i], bud, fit["lo"], fit["hi"], fit["rho"], "dp", 12, 3)
        res["fitted_indep_0search"].append(r_i0["expected_return"])
        res["fitted_joint_0search"].append(r_j0["expected_return"])
        res["fitted_indep_srch12"].append(r_i12["expected_return"])
        res["fitted_joint_srch12"].append(r_j12["expected_return"])
        res["fitted_joint_dp"].append(r_jdp["expected_return"])
        res["fitted_joint_0search_ms"].append(r_j0["exp_ms"])
        res["fitted_joint_srch12_ms"].append(r_j12["exp_ms"])
        res["fitted_joint_dp_ms"].append(r_jdp["exp_ms"])
    return split_k, sname, seed, res


def _worker_lb_lookahead(args: tuple) -> tuple[str, str, int, dict[str, list[float]]]:
    split_k, sname, cfg, seed, run_dp, bk = args
    torch.set_num_threads(1)
    ck_p = OUT_DIR / "checkpoints" / f"corr_belief-seed{seed}.pt"
    bnet = CorrBankBeliefNet(d=64, ff=160, depth=3).eval()
    bnet.load_state_dict(torch.load(ck_p, map_location="cpu", weights_only=True)["model"])
    rng = torch.Generator().manual_seed(int(cfg["seed"]))
    m, cost, bank, _, _, ce, cn = sample_corr_bank_boards(
        int(cfg["n_boards"]), int(cfg["size"]), int(cfg["size"]), rng,
        cost_regime=cfg["cost_regime"], n_banks=int(cfg["n_banks"]),
        k_cal_single=int(cfg["k_cal_single"]), cost_coupled=bool(cfg["cost_coupled"]),
    )
    nb = int(cfg["n_boards"])
    bud = int(cfg["budget"])
    nbk = int(cfg["n_banks"])
    r3_list, r3_ms, rdp_list, rdp_ms = [], [], [], []
    for i in range(nb):
        shared: dict = {}
        if run_dp:
            rdp = evaluate_corr_learned_belief_lookahead(
                bnet, m[i], cost[i], bank[i], ce[i], cn[i], bud, nbk, bud, branch_k=None, shared_cache=shared
            )
            rdp_list.append(rdp["expected_return"])
            rdp_ms.append(rdp["elapsed_ms"])
        r3 = evaluate_corr_learned_belief_lookahead(
            bnet, m[i], cost[i], bank[i], ce[i], cn[i], bud, nbk, 3, branch_k=bk, shared_cache=shared
        )
        r3_list.append(r3["expected_return"])
        r3_ms.append(r3["elapsed_ms"])
    out = {"lb_3step": r3_list, "lb_3step_ms": r3_ms}
    if run_dp:
        out["lb_dp"] = rdp_list
        out["lb_dp_ms"] = rdp_ms
    return split_k, sname, seed, out


def _worker_telescoping(args: tuple) -> tuple[str, int, list[dict[str, float]]]:
    split_k, cfg, seed, compute_ceilings = args
    torch.set_num_threads(1)
    bnet = CorrBankBeliefNet(d=64, ff=160, depth=3).eval()
    bnet.load_state_dict(torch.load(OUT_DIR / "checkpoints" / f"corr_belief-seed{seed}.pt", map_location="cpu", weights_only=True)["model"])
    pln = CorrBankPlanner(d_cell=64, d_plan=64, ff=128, n_blocks=2).eval()
    pln.load_state_dict(torch.load(OUT_DIR / "checkpoints" / f"corr_planner_dp_free-seed{seed}.pt", map_location="cpu", weights_only=True)["model"])
    rng = torch.Generator().manual_seed(int(cfg["seed"]))
    m, cost, bank, _, _, ce, cn = sample_corr_bank_boards(
        int(cfg["n_boards"]), int(cfg["size"]), int(cfg["size"]), rng,
        cost_regime=cfg["cost_regime"], n_banks=int(cfg["n_banks"]),
        k_cal_single=int(cfg["k_cal_single"]), cost_coupled=bool(cfg["cost_coupled"]),
    )
    rows = []
    for i in range(int(cfg["n_boards"])):
        rows.append(
            analyze_cold_start_telescoping_and_ceilings(
                bnet, pln, m[i], cost[i], bank[i], ce[i], cn[i],
                budget=int(cfg["budget"]), n_banks=int(cfg["n_banks"]),
                compute_ceilings=compute_ceilings,
            )
        )
    return split_k, seed, rows


def persist_counterfactual_boards() -> None:
    """Persist per-board counterfactual scores for `corr_zero_obs_cross_row.csv` & `corr_probe_refit_audit.csv`."""
    from src.corr_unknown import fit_corr_frozen_probe

    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(8390001)
    n_boards = 1024
    m, cost, bank, _, _, _, _ = sample_corr_bank_boards(n_boards, 8, 8, rng, cost_regime="uniform", n_banks=2, k_cal_single=0)
    z = torch.zeros((n_boards, 8), dtype=torch.long)
    n0a = torch.zeros((n_boards, 8), dtype=torch.long)
    n1a = torch.zeros((n_boards, 8), dtype=torch.long)
    n0b = torch.zeros((n_boards, 8), dtype=torch.long)
    n1b = torch.zeros((n_boards, 8), dtype=torch.long)
    r_targets = torch.zeros(n_boards, dtype=torch.long)
    target_banks = torch.zeros(n_boards, dtype=torch.long)
    for i in range(n_boards):
        b0 = (bank[i] == 0).nonzero(as_tuple=False).flatten().tolist()
        b1 = (bank[i] == 1).nonzero(as_tuple=False).flatten().tolist()
        if i % 2 == 0:
            rt, rs, rd, tb = b0[0], b0[1], b1[0], 0
        else:
            rt, rs, rd, tb = b1[0], b1[1], b0[0], 1
        r_targets[i], target_banks[i] = rt, tb
        n1a[i, rs] = 2
        n1a[i, rd] = 1
        n1b[i, rs] = 1
        n0b[i, rs] = 1
        n1b[i, rd] = 1
    idx = torch.arange(n_boards)
    _, _, ex_a = exact_corr_posterior_batch(m, bank, n0a, n1a, z, z, n_banks=2)
    _, _, ex_b = exact_corr_posterior_batch(m, bank, n0b, n1b, z, z, n_banks=2)

    out: dict[str, object] = {
        "regime": "zero_obs_budget_valid_3of5",
        "seed": 8390001,
        "n_boards": n_boards,
        "exact_trust_corrob": [round(float(x), 5) for x in ex_a[idx, r_targets].tolist()],
        "exact_trust_contra": [round(float(x), 5) for x in ex_b[idx, r_targets].tolist()],
        "per_seed": {},
    }
    bud = torch.full((n_boards,), 2, dtype=torch.long)
    leg = cost <= bud[:, None]
    with torch.no_grad():
        for s in (11, 22, 33, 44, 55):
            ck = torch.load(OUT_DIR / "checkpoints" / f"corr_belief-seed{s}.pt", map_location="cpu", weights_only=True)
            bnet = CorrBankBeliefNet(d=64, ff=160, depth=3).eval()
            bnet.load_state_dict(ck["model"])
            probe = torch.nn.Linear(64, 1).eval()
            probe.load_state_dict(ck["probe"])
            pln = CorrBankPlanner(d_cell=64, d_plan=64, ff=128, n_blocks=2).eval()
            pln.load_state_dict(torch.load(OUT_DIR / "checkpoints" / f"corr_planner_dp_free-seed{s}.pt", map_location="cpu", weights_only=True)["model"])

            rla, cla, ca, ea = bnet.forward_with_cells(m, bank, n0a, n1a, z, z, cost)
            rlb, clb, cb, eb = bnet.forward_with_cells(m, bank, n0b, n1b, z, z, cost)
            pa = probe(ea[idx, r_targets, :]).squeeze(-1).sigmoid()
            pb = probe(eb[idx, r_targets, :]).squeeze(-1).sigmoid()
            la, _ = pln(m, bank, n0a, n1a, z, z, ca, rla.sigmoid(), cla.softmax(-1), cost, bud, leg)
            lb, _ = pln(m, bank, n0b, n1b, z, z, cb, rlb.sigmoid(), clb.softmax(-1), cost, bud, leg)
            aa = la.masked_fill(~leg, -torch.inf).argmax(dim=-1)
            ab = lb.masked_fill(~leg, -torch.inf).argmax(dim=-1)
            out["per_seed"][str(s)] = {
                "probe_trust_corrob": [round(float(x), 5) for x in pa.tolist()],
                "probe_trust_contra": [round(float(x), 5) for x in pb.tolist()],
                "pick_target_bank_corrob": [int(x) for x in (bank[idx, aa] == target_banks).tolist()],
                "pick_target_bank_contra": [int(x) for x in (bank[idx, ab] == target_banks).tolist()],
            }

    (OUT_DIR / "corr_counterfactual_boards.json").write_text(json.dumps(out), encoding="utf-8")
    print(f"Saved {OUT_DIR / 'corr_counterfactual_boards.json'} (1,024 boards x 5 seeds)", flush=True)


def run_stage1_diagnostics() -> None:
    t0 = time.perf_counter()
    manifest = json.loads((ROOT / "results" / "split_manifest.json").read_text(encoding="utf-8"))
    seeds = [11, 22, 33, 44, 55]

    # A. Persist per-board counterfactuals
    persist_counterfactual_boards()

    # B. Fit 2-bank moments for all 5 seeds
    print("Fitting 2-bank classical moments on exact 40,800 belief-training examples/seed...", flush=True)
    with ProcessPoolExecutor(max_workers=5) as ex:
        fits = {f["seed"]: f for f in ex.map(fit_corr_two_bank_moments, seeds)}
    for s in seeds:
        f = fits[s]
        print(f"  seed {s}: n={f['n_examples']} lo={f['lo']:.5f} hi={f['hi']:.5f} rho={f['rho']:.5f}", flush=True)

    # C. Evaluate Fitted Indep / Joint (0search, s12, dp) on dev64 & confirm128 (all 4 two-bank suites x 5 seeds)
    fitted_tasks = []
    for split_k in ("phase_b5_4_corr_dev64", "phase_b5_4_corr_confirm128"):
        for sname, cfg in manifest["splits"][split_k]["suites"].items():
            if int(cfg["n_banks"]) == 2:
                for s in seeds:
                    fitted_tasks.append((split_k, sname, cfg, s, fits[s]))

    print(f"Running {len(fitted_tasks)} Fitted 2-bank evaluations across 5 workers...", flush=True)
    fitted_raw: dict[str, dict[str, dict[str, dict[str, list[float]]]]] = {}
    with ProcessPoolExecutor(max_workers=5) as ex:
        for split_k, sname, seed, res in ex.map(_worker_fitted_suite, fitted_tasks):
            fitted_raw.setdefault(split_k, {}).setdefault(sname, {})[str(seed)] = res
    print(f"  Fitted 2-bank evaluations done ({time.perf_counter()-t0:.1f}s)", flush=True)

    # D. Evaluate LearnedBelief-3Step (all 5 suites dev64 & confirm128) + full-width LearnedBelief-DP (all 8x8 suites)
    lb_tasks = []
    for split_k in ("phase_b5_4_corr_dev64", "phase_b5_4_corr_confirm128"):
        for sname, cfg in manifest["splits"][split_k]["suites"].items():
            nr_s = int(cfg["size"])
            # Full-width LB-DP on all 8x8 b=4 suites (dev64 & confirm128) + dev64 cold b=5; LB-3Step full-width on 8x8, branch_k=4 on 9x9/12x12
            run_dp = (nr_s == 8 and int(cfg["budget"]) <= 4) or (split_k == "phase_b5_4_corr_dev64" and nr_s == 8)
            bk = None if nr_s == 8 else 4
            for s in seeds:
                lb_tasks.append((split_k, sname, cfg, s, run_dp, bk))

    print(f"Running {len(lb_tasks)} LearnedBelief lookahead evaluations across 5 workers...", flush=True)
    lb_raw: dict[str, dict[str, dict[str, dict[str, list[float]]]]] = {}
    from concurrent.futures import as_completed
    with ProcessPoolExecutor(max_workers=5) as ex:
        futs = [ex.submit(_worker_lb_lookahead, t) for t in lb_tasks]
        done_n = 0
        for fut in as_completed(futs):
            split_k, sname, seed, res = fut.result()
            lb_raw.setdefault(split_k, {}).setdefault(sname, {})[str(seed)] = res
            done_n += 1
            if done_n % 5 == 0 or done_n == len(futs):
                print(f"  LB progress: {done_n}/{len(futs)} last={split_k.split('_')[-1]}:{sname}:s{seed} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Save combined baseline CSV & JSON
    rows_csv = []
    boards_json: dict[str, object] = {"fits_per_seed": {str(s): fits[s] for s in seeds}, "splits": {}}
    for split_k in ("phase_b5_4_corr_dev64", "phase_b5_4_corr_confirm128"):
        orig_raw = json.loads((ROOT / manifest["splits"][split_k]["raw_json"]).read_text(encoding="utf-8"))
        boards_json["splits"][split_k] = {}
        for sname, cfg in manifest["splits"][split_k]["suites"].items():
            nb = int(cfg["n_boards"])
            nn_ps = [orig_raw[sname]["per_seed"]["dp_free_corr_0search"][str(s)] for s in seeds]
            nn_mean_arr = orig_raw[sname]["dp_free_corr_0search"]
            dp_arr = orig_raw[sname]["exact_joint_corr_dp"]
            suite_rec: dict[str, object] = {"boards_sha256": orig_raw[sname]["boards_sha256"], "per_seed": {}}

            row = {
                "split": split_k,
                "suite": sname,
                "boards_sha256": orig_raw[sname]["boards_sha256"],
                "n_boards": nb,
                "n_banks": int(cfg["n_banks"]),
                "nn0_ret": round(statistics.mean(nn_mean_arr), 5),
                "exact_dp_ret": round(statistics.mean(dp_arr), 5),
            }
            if int(cfg["n_banks"]) == 2:
                for mk in ("fitted_indep_0search", "fitted_joint_0search", "fitted_indep_srch12", "fitted_joint_srch12", "fitted_joint_dp"):
                    ps = [fitted_raw[split_k][sname][str(s)][mk] for s in seeds]
                    mean_arr = [statistics.mean(ps[si][i] for si in range(5)) for i in range(nb)]
                    suite_rec[mk] = [round(x, 6) for x in mean_arr]
                    suite_rec["per_seed"][mk] = {str(s): [round(x, 6) for x in fitted_raw[split_k][sname][str(s)][mk]] for s in seeds}
                    row[f"{mk}_ret"] = round(statistics.mean(mean_arr), 5)
                row["fitted_joint_0search_med_ms"] = round(statistics.median(fitted_raw[split_k][sname]["11"]["fitted_joint_0search_ms"]), 3)
                row["fitted_joint_srch12_med_ms"] = round(statistics.median(fitted_raw[split_k][sname]["11"]["fitted_joint_srch12_ms"]), 3)
                row["fitted_joint_dp_med_ms"] = round(statistics.median(fitted_raw[split_k][sname]["11"]["fitted_joint_dp_ms"]), 3)
                # Paired CIs: Neural0 minus Fitted Joint 0-search (matched seed-by-seed!)
                fj0_ps = [fitted_raw[split_k][sname][str(s)]["fitted_joint_0search"] for s in seeds]
                diff_ps = [[nn_ps[si][i] - fj0_ps[si][i] for i in range(nb)] for si in range(5)]
                _, clo, chi = crossed_seed_board_bootstrap_ci(
                    [[nn_ps[si][i] - fj0_ps[si][i] for i in range(nb)] for si in range(5)],
                    [0.0] * nb,
                )
                _, tlo, thi = seed_level_paired_t_ci(diff_ps, [0.0] * nb)
                row["ci95_crossed_nn0_vs_fitted_joint0_pp"] = _fmt_ci(clo, chi)
                row["ci95_seed_t_nn0_vs_fitted_joint0_pp"] = _fmt_ci(tlo, thi)
                row["nn0_seeds_beating_fitted_joint0"] = f"{sum(1 for si in range(5) if statistics.mean(nn_ps[si]) > statistics.mean(fj0_ps[si]))}/5"
            else:
                for mk in ("fitted_indep_0search", "fitted_joint_0search", "fitted_indep_srch12", "fitted_joint_srch12", "fitted_joint_dp"):
                    row[f"{mk}_ret"] = "NA"
                row["fitted_joint_0search_med_ms"] = "NA"
                row["fitted_joint_srch12_med_ms"] = "NA"
                row["fitted_joint_dp_med_ms"] = "NA"
                row["ci95_crossed_nn0_vs_fitted_joint0_pp"] = "NA"
                row["ci95_seed_t_nn0_vs_fitted_joint0_pp"] = "NA"
                row["nn0_seeds_beating_fitted_joint0"] = "NA"

            # LB-3Step & LB-DP
            lb3_ps = [lb_raw[split_k][sname][str(s)]["lb_3step"] for s in seeds]
            lb3_mean = [statistics.mean(lb3_ps[si][i] for si in range(5)) for i in range(nb)]
            suite_rec["lb_3step"] = [round(x, 6) for x in lb3_mean]
            suite_rec["per_seed"]["lb_3step"] = {str(s): [round(x, 6) for x in lb_raw[split_k][sname][str(s)]["lb_3step"]] for s in seeds}
            row["lb_3step_ret"] = round(statistics.mean(lb3_mean), 5)
            row["lb_3step_med_ms"] = round(statistics.median(lb_raw[split_k][sname]["11"]["lb_3step_ms"]), 1)

            if "lb_dp" in lb_raw[split_k][sname]["11"]:
                lbdp_ps = [lb_raw[split_k][sname][str(s)]["lb_dp"] for s in seeds]
                lbdp_mean = [statistics.mean(lbdp_ps[si][i] for si in range(5)) for i in range(nb)]
                suite_rec["lb_dp"] = [round(x, 6) for x in lbdp_mean]
                suite_rec["per_seed"]["lb_dp"] = {str(s): [round(x, 6) for x in lb_raw[split_k][sname][str(s)]["lb_dp"]] for s in seeds}
                row["lb_dp_ret"] = round(statistics.mean(lbdp_mean), 5)
                row["lb_dp_med_ms"] = round(statistics.median(lb_raw[split_k][sname]["11"]["lb_dp_ms"]), 1)
            else:
                row["lb_dp_ret"] = "NA"
                row["lb_dp_med_ms"] = "NA"

            rows_csv.append(row)
            boards_json["splits"][split_k][sname] = suite_rec

    p_csv = OUT_DIR / "corr_fitted_and_lb_baselines.csv"
    with p_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_csv[0].keys()))
        w.writeheader()
        w.writerows(rows_csv)
    (OUT_DIR / "corr_fitted_and_lb_boards.json").write_text(json.dumps(boards_json), encoding="utf-8")
    print(f"Saved {p_csv} ({len(rows_csv)} rows)", flush=True)

    # E. Exact additive per-decision telescoping + on-policy TV drift + ceilings on dev64 & confirm128 cold-start (all 5 seeds)
    tele_tasks = []
    for split_k in ("phase_b5_4_corr_dev64", "phase_b5_4_corr_confirm128"):
        cfg = manifest["splits"][split_k]["suites"]["8x8_bank2_cold_b5"]
        for s in seeds:
            # Compute deterministic exact-posterior ceilings once (seed 11) + heuristic_alone/telescoping/TV for every seed!
            tele_tasks.append((split_k, cfg, s, s == 11))

    print(f"Running {len(tele_tasks)} cold-start telescoping + on-policy TV drift analyses across 5 workers...", flush=True)
    tele_raw: dict[str, dict[str, list[dict[str, float]]]] = {}
    with ProcessPoolExecutor(max_workers=5) as ex:
        for split_k, seed, rows in ex.map(_worker_telescoping, tele_tasks):
            tele_raw.setdefault(split_k, {})[str(seed)] = rows

    tele_csv_rows = []
    ceiling_rows = []
    for split_k in ("phase_b5_4_corr_dev64", "phase_b5_4_corr_confirm128"):
        cfg = manifest["splits"][split_k]["suites"]["8x8_bank2_cold_b5"]
        nb = int(cfg["n_boards"])
        s11 = tele_raw[split_k]["11"]
        ceiling_rows.append({
            "split": split_k,
            "n_boards": nb,
            "boards_sha256": cfg["boards_sha256"],
            "heur_continuation_alone_s11_ret": round(statistics.mean(r["heur_continuation_alone"] for r in s11), 5),
            "exact_1step_voi_eig_ret": round(statistics.mean(r["exact_1step_voi_eig"] for r in s11), 5),
            "pi_round1_ceiling_ret": round(statistics.mean(r["pi_round1_ceiling"] for r in s11), 5),
            "pi_round3_ceiling_ret": round(statistics.mean(r["pi_round3_ceiling"] for r in s11), 5),
            "shaped_reward_dp_opt_ret": round(statistics.mean(r["shaped_reward_dp_opt"] for r in s11), 5),
            "exact_dp_ban_step2_rep_ret": round(statistics.mean(r["exact_dp_ban_step2_rep"] for r in s11), 5),
            "exact_dp_ret": round(statistics.mean(r["exact_dp"] for r in s11), 5),
        })
        for s in seeds:
            rs = tele_raw[split_k][str(s)]
            dp_m = statistics.mean(r["exact_dp"] for r in rs)
            nn_m = statistics.mean(r["nn0_ret"] for r in rs)
            d1 = statistics.mean(r["loss_dec1"] for r in rs) * 100.0
            d2 = statistics.mean(r["loss_dec2"] for r in rs) * 100.0
            d3 = statistics.mean(r["loss_dec3"] for r in rs) * 100.0
            d4 = statistics.mean(r["loss_dec4"] for r in rs) * 100.0
            d5 = statistics.mean(r["loss_dec5"] for r in rs) * 100.0
            fg = statistics.mean(r["loss_final_guess"] for r in rs) * 100.0
            tele_csv_rows.append({
                "split": split_k,
                "seed": s,
                "n_boards": nb,
                "boards_sha256": cfg["boards_sha256"],
                "exact_dp_ret": round(dp_m, 5),
                "nn0_ret": round(nn_m, 5),
                "total_gap_pp": round((dp_m - nn_m) * 100.0, 4),
                "loss_dec1_pp": round(d1, 4),
                "loss_dec2_pp": round(d2, 4),
                "loss_dec3_pp": round(d3, 4),
                "loss_dec4_pp": round(d4, 4),
                "loss_dec5_pp": round(d5, 4),
                "loss_final_guess_pp": round(fg, 4),
                "step2_repeat_rate": round(statistics.mean(r["step2_repeat"] for r in rs), 5),
                "tv_t0": round(statistics.mean(r["tv_t0"] for r in rs), 5),
                "tv_t1": round(statistics.mean(r["tv_t1"] for r in rs), 5),
                "tv_t2": round(statistics.mean(r["tv_t2"] for r in rs), 5),
                "tv_t3": round(statistics.mean(r["tv_t3"] for r in rs), 5),
                "tv_t4": round(statistics.mean(r["tv_t4"] for r in rs), 5),
                "tv_t5": round(statistics.mean(r["tv_t5"] for r in rs), 5),
            })

    p_tele = OUT_DIR / "corr_telescoping_and_drift.csv"
    with p_tele.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(tele_csv_rows[0].keys()))
        w.writeheader()
        w.writerows(tele_csv_rows)

    p_ceil = OUT_DIR / "corr_target_ceilings.csv"
    with p_ceil.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ceiling_rows[0].keys()))
        w.writeheader()
        w.writerows(ceiling_rows)

    print(f"Saved {p_tele} and {p_ceil} in {time.perf_counter()-t0:.1f}s!", flush=True)
    for cr in ceiling_rows:
        print("CEILING:", cr, flush=True)
    for split_k in ("phase_b5_4_corr_dev64", "phase_b5_4_corr_confirm128"):
        sub = [r for r in tele_csv_rows if r["split"] == split_k]
        print(
            f"TELESCOPING ({split_k}, 5-seed mean): gap={statistics.mean(r['total_gap_pp'] for r in sub):.2f}pp = "
            f"D1:{statistics.mean(r['loss_dec1_pp'] for r in sub):.2f} + "
            f"D2:{statistics.mean(r['loss_dec2_pp'] for r in sub):.2f} + "
            f"D3:{statistics.mean(r['loss_dec3_pp'] for r in sub):.2f} + "
            f"D4:{statistics.mean(r['loss_dec4_pp'] for r in sub):.2f} + "
            f"D5:{statistics.mean(r['loss_dec5_pp'] for r in sub):.2f} + "
            f"FG:{statistics.mean(r['loss_final_guess_pp'] for r in sub):.2f} | "
            f"TV(t0..t5)={[round(statistics.mean(r[f'tv_t{t}'] for r in sub), 3) for t in range(6)]}",
            flush=True,
        )


if __name__ == "__main__":
    run_stage1_diagnostics()
