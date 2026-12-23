"""Phase B5 Probabilistic Noisy Experimentation Environments & Exact Bayesian/DP Oracles.

Supports:
  - Variable board dimensions (R x C) and mixed probe costs (cost in {1, 2})
  - Independent per-probe sensor flip noise eps_r in [0.0, 0.30] (homogeneous or unequal reliability)
  - Repeated probes for noisy verification (`allow_repeats=True` or `False`)
  - Explicit `STOP / COMMIT` action under Bayes-risk objective:
      R = 1[h_hat == h] - lambda * sum_t c_t,   h_hat = argmax_c P(c | history)
  - Exact Bayesian posterior inference, exact Mutual Information I(H; Y_r | hist) = H(q_r) - H(eps_r),
    exact 1-step Value of Information (VOI), and Exact Probabilistic DP Oracle (evaluation ONLY!).

Strict separation: Exact noisy posteriors and exact probabilistic DP are used ONLY for evaluation,
classical baselines, and theoretical ceilings — NEVER as neural training labels!
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import torch


def _bin_ent_scalar(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * math.log(p) + (1.0 - p) * math.log(1.0 - p))


def sample_noisy_boards(
    n: int,
    n_rows: int,
    n_cols: int,
    rng: torch.Generator,
    noise_regime: str = "fixed_10",
    cost_regime: str = "mixed",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample `n` binary boards `(m, cost, eps)` with configurable sensor reliability & costs.

    noise_regime:
      - `"fixed_10"`      : homogeneous eps_r = 0.10 across all probes
      - `"fixed_20"`      : homogeneous eps_r = 0.20 across all probes
      - `"uniform_0_30"`  : per-probe eps_r ~ Uniform(0.0, 0.30)
      - `"heterogeneous"` : cheap probes (cost=1) are noisy (eps in [0.15, 0.28]),
                            expensive probes (cost=2) are reliable (eps in [0.01, 0.05])
      - `"mixed_regimes"` : samples across clean (0.0), moderate (0.05..0.15), noisy (0.15..0.30),
                            and heterogeneous reliability for variable-regime pretraining
    """
    m = torch.randint(2, (n, n_rows, n_cols), generator=rng)
    if cost_regime == "unit":
        cost = torch.ones((n, n_rows), dtype=torch.long)
    elif cost_regime == "mixed":
        n_cheap = max(1, n_rows // 2)
        cost = 1 + (torch.rand(n, n_rows, generator=rng).argsort(1) < (n_rows - n_cheap)).long()
    else:
        raise ValueError(f"Unknown cost_regime: {cost_regime}")

    if noise_regime == "fixed_10":
        eps = torch.full((n, n_rows), 0.10, dtype=torch.float32)
    elif noise_regime == "fixed_20":
        eps = torch.full((n, n_rows), 0.20, dtype=torch.float32)
    elif noise_regime == "uniform_0_30":
        eps = torch.rand(n, n_rows, generator=rng) * 0.30
    elif noise_regime == "heterogeneous":
        noisy = 0.15 + torch.rand(n, n_rows, generator=rng) * 0.13   # [0.15, 0.28]
        clean = 0.01 + torch.rand(n, n_rows, generator=rng) * 0.04   # [0.01, 0.05]
        eps = torch.where(cost == 1, noisy, clean)
    elif noise_regime == "mixed_regimes":
        eps = torch.empty((n, n_rows), dtype=torch.float32)
        modes = torch.randint(0, 4, (n,), generator=rng).tolist()
        for i, mode in enumerate(modes):
            if mode == 0:
                # Deterministic or very low noise [0.0, 0.03]
                eps[i] = torch.rand(n_rows, generator=rng) * 0.03
            elif mode == 1:
                # Homogeneous board noise in [0.05, 0.25]
                lvl = 0.05 + float(torch.rand(1, generator=rng).item()) * 0.20
                eps[i].fill_(lvl)
            elif mode == 2:
                # Per-probe uniform [0.0, 0.30]
                eps[i] = torch.rand(n_rows, generator=rng) * 0.30
            else:
                # Heterogeneous reliability: cheap noisy vs. expensive clean
                noisy_r = 0.15 + torch.rand(n_rows, generator=rng) * 0.13
                clean_r = 0.01 + torch.rand(n_rows, generator=rng) * 0.04
                eps[i] = torch.where(cost[i] == 1, noisy_r, clean_r)
    else:
        raise ValueError(f"Unknown noise_regime: {noise_regime}")

    return m, cost, eps


def exact_noisy_posterior_batch(
    m: torch.Tensor,
    n0: torch.Tensor,
    n1: torch.Tensor,
    eps: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact Bayesian posterior `col_prob (B, C)` and next-obs `row_prob (B, R)`.

    Handles arbitrary per-row noise rates eps in [0.0, 0.49] including exact eps == 0.0.
    """
    m_f = m.float()  # (B, R, C)
    e = eps.float().clamp(0.0, 0.499)[:, :, None]  # (B, R, 1)

    p_y1 = m_f * (1.0 - e) + (1.0 - m_f) * e       # P(Y_r = 1 | h=c)
    p_y0 = 1.0 - p_y1                               # P(Y_r = 0 | h=c)

    # Exact zero-probability masking for deterministic probes (eps == 0)
    impossible = ((n1[:, :, None] > 0) & (p_y1 <= 0.0)) | ((n0[:, :, None] > 0) & (p_y0 <= 0.0))
    log_p1 = p_y1.clamp_min(1e-12).log()
    log_p0 = p_y0.clamp_min(1e-12).log()
    log_lik = (n1[:, :, None].float() * log_p1 + n0[:, :, None].float() * log_p0).sum(dim=1)
    log_lik = log_lik.masked_fill(impossible.any(dim=1), -1e30)

    col_prob = log_lik.softmax(dim=-1)  # (B, C)
    mu = torch.bmm(m_f, col_prob.unsqueeze(-1)).squeeze(-1)  # (B, R) = P(M_{r,h} = 1 | hist)
    e_r = eps.float().clamp(0.0, 0.499)
    row_prob = mu * (1.0 - e_r) + (1.0 - mu) * e_r  # P(Y_r = 1 | hist)
    return col_prob, row_prob


def exact_mutual_information_batch(
    row_prob: torch.Tensor,
    eps: torch.Tensor,
) -> torch.Tensor:
    """Exact conditional mutual information I(H; Y_r | history) = H(P(Y_r=1)) - H(eps_r)."""
    q = row_prob.clamp(1e-7, 1.0 - 1e-7)
    hq = -(q * q.log() + (1.0 - q) * (1.0 - q).log())
    e = eps.float().clamp(1e-7, 1.0 - 1e-7)
    he = torch.where(
        eps <= 1e-7,
        torch.zeros_like(e),
        -(e * e.log() + (1.0 - e) * (1.0 - e).log()),
    )
    return (hq - he).clamp_min(0.0)


def voi_scores_batch(
    m: torch.Tensor,
    col_prob: torch.Tensor,
    eps: torch.Tensor,
    cost: torch.Tensor,
    cost_penalty: torch.Tensor | float = 0.0,
) -> torch.Tensor:
    """Exact 1-step Value of Information (VOI) from any posterior `col_prob (B, C)` (learned OR exact).

    Uses the exact unnormalized identity:
      E[max_h P(h | Y_r)] = max_h [P(h) P(Y_r=1 | h)] + max_h [P(h) P(Y_r=0 | h)]
    avoiding division by zero when q1 = 0 or 1.
    Returns net gain `gain - lam * cost` when `lam > 0`, else cost-normalized `gain / cost`.
    """
    m_f = m.float()  # (B, R, C)
    e = eps.float().clamp(0.0, 0.499)[:, :, None]  # (B, R, 1)
    p_y1 = m_f * (1.0 - e) + (1.0 - m_f) * e
    p_y0 = 1.0 - p_y1
    cp = col_prob[:, None, :]  # (B, 1, C)
    exp_next_map = (cp * p_y1).max(dim=-1).values + (cp * p_y0).max(dim=-1).values  # (B, R)
    cur_map = col_prob.max(dim=-1).values[:, None]  # (B, 1)
    gain = (exp_next_map - cur_map).clamp_min(0.0)

    if isinstance(cost_penalty, torch.Tensor):
        lam = cost_penalty[:, None].float()
        return torch.where(lam > 0.0, gain - lam * cost.float(), gain / cost.float())
    if cost_penalty > 0.0:
        return gain - float(cost_penalty) * cost.float()
    return gain / cost.float()


def _posterior_from_counts_fast(
    m_rows: list[list[int]],
    n0: list[int],
    n1: list[int],
    eps_list: list[float],
    n_cols: int,
) -> list[float]:
    """Fast scalar-Python exact Bayesian posterior over `n_cols` columns."""
    log_lik = [0.0] * n_cols
    valid = [True] * n_cols
    for r, row in enumerate(m_rows):
        c0 = n0[r]
        c1 = n1[r]
        if c0 == 0 and c1 == 0:
            continue
        e = eps_list[r]
        if e <= 0.0:
            for h in range(n_cols):
                if not valid[h]:
                    continue
                if (c1 > 0 and row[h] == 0) or (c0 > 0 and row[h] == 1):
                    valid[h] = False
        else:
            log_match = math.log(1.0 - e)
            log_flip = math.log(e)
            # Note: (c1 - c0) * log((1-e)/e) differs only by a constant across h!
            w_match = c1 * log_match + c0 * log_flip
            w_flip = c1 * log_flip + c0 * log_match
            for h in range(n_cols):
                if valid[h]:
                    log_lik[h] += w_match if row[h] == 1 else w_flip

    max_ll = max((log_lik[h] for h in range(n_cols) if valid[h]), default=0.0)
    weights = [math.exp(log_lik[h] - max_ll) if valid[h] else 0.0 for h in range(n_cols)]
    tot = sum(weights)
    if tot <= 0.0:
        return [1.0 / n_cols] * n_cols
    inv = 1.0 / tot
    return [w * inv for w in weights]


def _bayesian_step_posterior(
    p: list[float],
    row: list[int],
    e: float,
) -> tuple[float, list[float], list[float]]:
    """Given prior `p`, compute `(q1 = P(Y=1), p_given_y1, p_given_y0)` in O(C)."""
    n_cols = len(p)
    one_m_e = 1.0 - e
    w1 = [0.0] * n_cols
    w0 = [0.0] * n_cols
    q1 = 0.0
    q0 = 0.0
    for h in range(n_cols):
        ph = p[h]
        if ph <= 0.0:
            continue
        if row[h] == 1:
            a1 = ph * one_m_e
            a0 = ph * e
        else:
            a1 = ph * e
            a0 = ph * one_m_e
        w1[h] = a1
        w0[h] = a0
        q1 += a1
        q0 += a0

    p1 = [x / q1 for x in w1] if q1 > 1e-15 else list(p)
    p0 = [x / q0 for x in w0] if q0 > 1e-15 else list(p)
    return q1, p1, p0


@dataclass
class NoisyDPResult:
    expected_return: float
    expected_accuracy: float
    expected_cost: float
    first_action: int  # 0..R-1 for probe, -1 for STOP
    states_visited: int
    wall_ms: float
    policy_table: dict[tuple[tuple[int, ...], int], tuple[float, int]] | None = None
    expected_early_stop: float = 0.0


def solve_exact_noisy_dp(
    m: torch.Tensor,
    cost: torch.Tensor,
    eps: torch.Tensor,
    budget: int = 4,
    allow_repeats: bool = True,
    cost_penalty: float = 0.0,
    allow_stop: bool = True,
    return_policy_table: bool = False,
) -> NoisyDPResult:
    """Exact Probabilistic Dynamic Programming Oracle (evaluation ONLY — never used for training!).

    Exploits two 100% lossless symmetries of conditionally independent binary flip noise:
      - When `allow_repeats=True`: for symmetric noise eps_r > 0, observing (1 then 0) cancels in
        likelihood ratio, so the exact sufficient statistic is the signed balance `diff[r] = n1[r] - n0[r]`!
        For eps_r == 0, `diff[r]` is capped to {-1, 0, +1} since repeating a deterministic probe adds 0 bits.
      - When `allow_repeats=False`: each row is in {-1 (unobserved), 0, 1}.
    """
    t0 = time.perf_counter()
    m_rows = m.tolist()
    n_rows = len(m_rows)
    n_cols = len(m_rows[0])
    costs = [int(c) for c in cost.tolist()]
    eps_list = [float(e) for e in eps.tolist()]

    # Precompute log-odds multiplier per row for fast posterior calculation from `state`
    memo: dict[tuple[tuple[int, ...], int], tuple[float, float, float, float, int]] = {}
    states_visited = 0

    def posterior_from_state(st: tuple[int, ...]) -> list[float]:
        if allow_repeats:
            n1 = [v if v > 0 else 0 for v in st]
            n0 = [-v if v < 0 else 0 for v in st]
        else:
            n1 = [1 if v == 1 else 0 for v in st]
            n0 = [1 if v == 0 else 0 for v in st]
        return _posterior_from_counts_fast(m_rows, n0, n1, eps_list, n_cols)

    def solve(st: tuple[int, ...], b: int, p: list[float]) -> tuple[float, float, float, float, int]:
        """Return `(expected_net_return, expected_acc, expected_cost, expected_early_stop, best_action)`."""
        nonlocal states_visited
        key = (st, b)
        hit = memo.get(key)
        if hit is not None:
            return hit

        states_visited += 1
        max_p = max(p)
        can_probe = any(costs[r] <= b and (allow_repeats or st[r] == -1) for r in range(n_rows))

        # Baseline option: STOP immediately (return = max_p, acc = max_p, cost = 0)
        best_ret = max_p if (allow_stop or b <= 0) else -1e9
        best_acc = max_p
        best_cost = 0.0
        best_es = 1.0 if can_probe else 0.0
        best_act = -1

        if b > 0 and max_p < 1.0 - 1e-12:
            for r in range(n_rows):
                c = costs[r]
                if c > b:
                    continue
                if not allow_repeats and st[r] != -1:
                    continue
                e = eps_list[r]
                # Skip deterministic probes that are already constant on support of p
                q1, p1, p0 = _bayesian_step_posterior(p, m_rows[r], e)
                if q1 <= 1e-12 or q1 >= 1.0 - 1e-12:
                    continue

                nb = b - c
                if allow_repeats:
                    st1 = st[:r] + (st[r] + 1,) + st[r + 1 :]
                    st0 = st[:r] + (st[r] - 1,) + st[r + 1 :]
                else:
                    st1 = st[:r] + (1,) + st[r + 1 :]
                    st0 = st[:r] + (0,) + st[r + 1 :]

                r1, a1, c1_exp, es1, _ = solve(st1, nb, p1)
                r0, a0, c0_exp, es0, _ = solve(st0, nb, p0)

                exp_acc = q1 * a1 + (1.0 - q1) * a0
                exp_c = c + q1 * c1_exp + (1.0 - q1) * c0_exp
                exp_es = q1 * es1 + (1.0 - q1) * es0
                exp_ret = q1 * r1 + (1.0 - q1) * r0 - cost_penalty * c

                if exp_ret > best_ret + 1e-12:
                    best_ret = exp_ret
                    best_acc = exp_acc
                    best_cost = exp_c
                    best_es = exp_es
                    best_act = r

        if best_act == -1 and best_ret < -1e8:
            best_ret = max_p
            best_acc = max_p
            best_cost = 0.0
            best_es = 1.0 if can_probe else 0.0

        res = (best_ret, best_acc, best_cost, best_es, best_act)
        memo[key] = res
        return res

    init_st = tuple([0] * n_rows) if allow_repeats else tuple([-1] * n_rows)
    init_p = [1.0 / n_cols] * n_cols
    ret, acc, exp_c, exp_es, act = solve(init_st, budget, init_p)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    ptab = {k: (v[0], v[4]) for k, v in memo.items()} if return_policy_table else None
    return NoisyDPResult(
        expected_return=ret,
        expected_accuracy=acc,
        expected_cost=exp_c,
        first_action=act,
        states_visited=states_visited,
        wall_ms=wall_ms,
        policy_table=ptab,
        expected_early_stop=exp_es,
    )


def evaluate_exact_noisy_heuristic(
    m: torch.Tensor,
    cost: torch.Tensor,
    eps: torch.Tensor,
    budget: int = 4,
    mode: str = "ig_greedy",
    allow_repeats: bool = True,
    cost_penalty: float = 0.0,
    allow_stop: bool = True,
) -> tuple[float, float, float, float]:
    """Compute EXACT expected `(net_return, accuracy, spent_cost, repeat_rate)` of a deterministic heuristic policy.

    Evaluates the full exact probability tree of the deterministic policy (zero Monte Carlo variance!).
    Supported modes:
      - `"ig_greedy"`  : maximizes exact Mutual Information per cost: (H(q_r) - H(eps_r)) / c_r
      - `"myopic_voi"` : maximizes exact 1-step Value of Information: E[max_h P(h|Y_r)] - max_h P(h) - lambda*c_r
    """
    m_rows = m.tolist()
    n_rows = len(m_rows)
    n_cols = len(m_rows[0])
    costs = [int(c) for c in cost.tolist()]
    eps_list = [float(e) for e in eps.tolist()]

    def choose_action(st: tuple[int, ...], b: int, p: list[float]) -> int:
        max_p = max(p)
        if b <= 0 or max_p >= 1.0 - 1e-12:
            return -1

        best_act = -1
        best_score = 0.0 if (allow_stop and cost_penalty > 0.0) else -1e9

        for r in range(n_rows):
            c = costs[r]
            if c > b:
                continue
            if not allow_repeats and st[r] != -1:
                continue
            e = eps_list[r]
            q1, p1, p0 = _bayesian_step_posterior(p, m_rows[r], e)
            if q1 <= 1e-12 or q1 >= 1.0 - 1e-12:
                continue

            if mode == "ig_greedy":
                ig = max(0.0, _bin_ent_scalar(q1) - _bin_ent_scalar(e))
                # Under cost_penalty > 0 with allow_stop, only stop if even 1-step VOI <= 0 AND IG is tiny,
                # or use net VOI gating for fair stopping comparison
                if allow_stop and cost_penalty > 0.0:
                    voi_net = (q1 * max(p1) + (1.0 - q1) * max(p0) - max_p) - cost_penalty * c
                    if voi_net <= 1e-12:
                        continue
                sc = ig / c
            elif mode == "myopic_voi":
                gain = (q1 * max(p1) + (1.0 - q1) * max(p0)) - max_p
                if cost_penalty > 0.0:
                    sc = gain - cost_penalty * c
                    if allow_stop and sc <= 1e-12:
                        continue
                else:
                    sc = gain / c
            else:
                raise ValueError(f"Unknown noisy heuristic mode: {mode}")

            if sc > best_score + 1e-12:
                best_score = sc
                best_act = r
        return best_act

    def eval_tree(st: tuple[int, ...], b: int, p: list[float], used_mask: int) -> tuple[float, float, float, float]:
        """Returns `(exp_ret, exp_acc, exp_cost, exp_repeats)`."""
        act = choose_action(st, b, p)
        if act < 0:
            mp = max(p)
            return mp, mp, 0.0, 0.0
        c = costs[act]
        e = eps_list[act]
        q1, p1, p0 = _bayesian_step_posterior(p, m_rows[act], e)
        nb = b - c
        is_rep = 1.0 if (used_mask & (1 << act)) else 0.0
        nmask = used_mask | (1 << act)
        if allow_repeats:
            st1 = st[:act] + (st[act] + 1,) + st[act + 1 :]
            st0 = st[:act] + (st[act] - 1,) + st[act + 1 :]
        else:
            st1 = st[:act] + (1,) + st[act + 1 :]
            st0 = st[:act] + (0,) + st[act + 1 :]

        r1, a1, c1, rep1 = eval_tree(st1, nb, p1, nmask)
        r0, a0, c0, rep0 = eval_tree(st0, nb, p0, nmask)
        exp_acc = q1 * a1 + (1.0 - q1) * a0
        exp_c = c + q1 * c1 + (1.0 - q1) * c0
        exp_ret = q1 * r1 + (1.0 - q1) * r0 - cost_penalty * c
        exp_rep = is_rep + q1 * rep1 + (1.0 - q1) * rep0
        return exp_ret, exp_acc, exp_c, exp_rep

    init_st = tuple([0] * n_rows) if allow_repeats else tuple([-1] * n_rows)
    init_p = [1.0 / n_cols] * n_cols
    return eval_tree(init_st, budget, init_p, 0)


def expected_calibration_error(probs: torch.Tensor, targets: torch.Tensor, n_bins: int = 10) -> float:
    """Compute multiclass top-1 Expected Calibration Error (ECE) on predicted posteriors `(N, C)`."""
    conf, pred = probs.max(dim=-1)
    correct = (pred == targets).float()
    ece = 0.0
    n = len(targets)
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        mask = (conf >= lo) & (conf <= hi if b == n_bins - 1 else conf < hi)
        cnt = int(mask.sum().item())
        if cnt > 0:
            ece += (cnt / n) * abs(float(correct[mask].mean().item()) - float(conf[mask].mean().item()))
    return ece
