"""Phase B6.2 — Trained Value-of-Computation (VoC) Head for Adaptive Test-Time Search.

Tests whether a compact MLP VoC head (~2K params, <0.02ms overhead) trained to predict realized
marginal search gain Delta_R(s) = Q(s, a_deep) - Q(s, a_shallow) on disjoint training boards can
beat uniform shallow search and heuristic margin gating strictly out-of-sample at matched compute.

Evaluates BOTH:
  - Binary `{0, 6}` VoC gating (skip search vs. 6-node search, per-step cap <= 6)
  - Two-tier `{1, 6}` VoC gating (1-node shallow check -> optional 5-node upgrade, strict cap 1+5 <= 6)
against:
  - Uniform compute curve (`n in {0, 1, 2, 3, 6}`)
  - Heuristic logit-margin gating `{0, 6}`
  - Hindsight Oracle `{0, 6}` (theoretical upper bound when expanding only on true Delta_R(s) > 0)

Every comparison uses identical held-out boards (`N=64` on `8x8_hetero` and `12x12_hetero`),
3 paired seeds, strict per-step node assertions, and board-clustered paired 95% bootstrap CIs.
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
from src.noisy_envs import _bayesian_step_posterior, sample_noisy_boards
from src.noisy_models import NoisyAxialBeliefNet, NoisyAxialPlanner
from src.noisy_search import neural_step_scores, prob_lookahead_choose_action
from src.train_rsi import paired_bootstrap_ci
from src.unknown_noise import roc_auc_binary


class VoCHead(nn.Module):
    """Compact MLP predicting marginal search gain `delta_hat` and P(search helps) from root features."""

    def __init__(self, in_dim: int = 12, hidden: int = 48):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
        )
        self.reg_head = nn.Linear(hidden // 2, 1)
        self.cls_head = nn.Linear(hidden // 2, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(x)
        return self.reg_head(h).squeeze(-1), self.cls_head(h).squeeze(-1)


def extract_voc_features(
    cp: torch.Tensor,
    logits: torch.Tensor,
    v_pred: float,
    cost: torch.Tensor,
    eps: torch.Tensor,
    budget: int,
    legal_rows: list[int],
    d1_val_margin: float | None = None,
    d1_agrees_n0: float | None = None,
) -> list[float]:
    """Extract 12 cheap root features (or 14 for 2-tier `{1,6}`) with zero extra Transformer passes."""
    n_cols = int(cp.numel())
    n_rows = int(cost.numel())
    cp_c = cp.clamp_min(1e-7)
    max_cp = float(cp_c.max().item())
    post_ent = float(-(cp_c * cp_c.log()).sum().item()) / math.log(max(n_cols, 2))
    leg_logits = sorted([float(logits[r].item()) for r in legal_rows], reverse=True)
    m12 = (leg_logits[0] - leg_logits[1]) if len(leg_logits) > 1 else 5.0
    m13 = (leg_logits[0] - leg_logits[2]) if len(leg_logits) > 2 else m12
    l_mean = sum(leg_logits) / max(len(leg_logits), 1)
    l_std = math.sqrt(sum((x - l_mean) ** 2 for x in leg_logits) / max(len(leg_logits), 1))
    mean_e = float(eps.mean().item())
    std_e = float(eps.std(unbiased=False).item())
    frac_cheap = sum(1 for r in legal_rows if int(cost[r].item()) == 1) / max(len(legal_rows), 1)
    feats = [
        max_cp,
        post_ent,
        min(m12, 5.0) / 5.0,
        min(m13, 5.0) / 5.0,
        min(l_std, 5.0) / 5.0,
        float(v_pred),
        float(v_pred) - max_cp,
        budget / 6.0,
        mean_e,
        std_e,
        frac_cheap,
        math.log(max(n_rows, 2)) / 4.0,
    ]
    if d1_val_margin is not None and d1_agrees_n0 is not None:
        feats.extend([min(float(d1_val_margin), 0.5) / 0.5, float(d1_agrees_n0)])
    return feats


@torch.no_grad()
def _exact_continuation_value(
    belief_net: NoisyAxialBeliefNet,
    planner: NoisyAxialPlanner,
    m: torch.Tensor,
    m_rows: list[list[int]],
    cost: torch.Tensor,
    costs: list[int],
    eps: torch.Tensor,
    eps_list: list[float],
    n0_t: tuple[int, ...],
    n1_t: tuple[int, ...],
    b: int,
    true_p: list[float],
    device: torch.device,
    base_cache: dict,
) -> float:
    """Exact expected terminal accuracy from state `(n0_t, n1_t, b)` under the 0-search base policy."""
    ck = (n0_t, n1_t, b)
    hit = base_cache.get(ck)
    if hit is None:
        cp, logits, _, _ = neural_step_scores(
            belief_net, planner, m, torch.tensor(n0_t, dtype=torch.long),
            torch.tensor(n1_t, dtype=torch.long), eps, cost, b, 0.0, True, device,
        )
        legal = [r for r in range(len(costs)) if costs[r] <= b]
        act = max(legal, key=lambda r: float(logits[r].item())) if legal and b > 0 else -1
        commit_col = int(cp.argmax().item())
        hit = (act, commit_col)
        base_cache[ck] = hit
    act, commit_col = hit
    if act < 0:
        return true_p[commit_col]
    q1, p1, p0 = _bayesian_step_posterior(true_p, m_rows[act], eps_list[act])
    nb = b - costs[act]
    v1 = _exact_continuation_value(
        belief_net, planner, m, m_rows, cost, costs, eps, eps_list,
        n0_t, n1_t[:act] + (n1_t[act] + 1,) + n1_t[act + 1 :], nb, p1, device, base_cache,
    )
    v0 = _exact_continuation_value(
        belief_net, planner, m, m_rows, cost, costs, eps, eps_list,
        n0_t[:act] + (n0_t[act] + 1,) + n0_t[act + 1 :], n1_t, nb, p0, device, base_cache,
    )
    return q1 * v1 + (1.0 - q1) * v0


@torch.no_grad()
def collect_voc_dataset(
    belief_net: NoisyAxialBeliefNet,
    planner: NoisyAxialPlanner,
    boards: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]],
    device: torch.device,
    deep_nodes: int = 6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Collect exact realized `(X_06, delta_06, X_16, delta_16)` across root + mid-episode states."""
    x06_list, d06_list, x16_list, d16_list = [], [], [], []
    for m, cost, eps, budget in boards:
        m_rows = m.tolist()
        n_rows, n_cols = len(m_rows), len(m_rows[0])
        costs = [int(c) for c in cost.tolist()]
        eps_list = [float(e) for e in eps.tolist()]
        base_cache: dict = {}

        # Walk top branches up to depth 2 along the base policy so VoC sees both root (b=4) and mid-episode (b=2,3) states
        queue = [(tuple([0] * n_rows), tuple([0] * n_rows), budget, [1.0 / n_cols] * n_cols, 0)]
        seen = {(queue[0][0], queue[0][1], budget)}
        while queue:
            n0_t, n1_t, b, true_p, depth = queue.pop(0)
            legal = [r for r in range(n_rows) if costs[r] <= b]
            if not legal or b <= 1:
                continue
            cp, logits, v_pred, _ = neural_step_scores(
                belief_net, planner, m, torch.tensor(n0_t, dtype=torch.long),
                torch.tensor(n1_t, dtype=torch.long), eps, cost, b, 0.0, True, device,
            )
            p_list = cp.tolist()
            sc_list = logits[:n_rows].tolist()
            commit_col = int(cp.argmax().item())
            a0 = max(legal, key=lambda r: sc_list[r])
            d1 = prob_lookahead_choose_action(
                m_rows, costs, eps_list, p_list, list(n0_t), list(n1_t), b,
                allow_repeats=True, cost_penalty=0.0, allow_stop=True,
                max_nodes=1, max_depth=1, branch_k=3, rank_mode="voi", root_scores=sc_list,
            )
            # Binary {0, deep_nodes} target uses fresh `deep_nodes` pass
            d6 = prob_lookahead_choose_action(
                m_rows, costs, eps_list, p_list, list(n0_t), list(n1_t), b,
                allow_repeats=True, cost_penalty=0.0, allow_stop=True,
                max_nodes=deep_nodes, max_depth=3, branch_k=3, rank_mode="voi", root_scores=sc_list,
            )
            # Two-tier {1, deep_nodes} target matches EXACT deployed tier-2 budget: `deep_nodes - d1.nodes_expanded`!
            rem_nodes = max(0, deep_nodes - d1.nodes_expanded)
            if rem_nodes > 0 and b >= 2:
                d2_dep = prob_lookahead_choose_action(
                    m_rows, costs, eps_list, p_list, list(n0_t), list(n1_t), b,
                    allow_repeats=True, cost_penalty=0.0, allow_stop=True,
                    max_nodes=rem_nodes, max_depth=3, branch_k=3, rank_mode="voi", root_scores=sc_list,
                )
                a2_dep = d2_dep.action
            else:
                a2_dep = d1.action
            a1 = d1.action
            a6 = d6.action

            def q_of(act_r: int) -> float:
                if act_r < 0:
                    return true_p[commit_col]
                q1, p1, p0 = _bayesian_step_posterior(true_p, m_rows[act_r], eps_list[act_r])
                nb = b - costs[act_r]
                v1 = _exact_continuation_value(
                    belief_net, planner, m, m_rows, cost, costs, eps, eps_list,
                    n0_t, n1_t[:act_r] + (n1_t[act_r] + 1,) + n1_t[act_r + 1 :], nb, p1, device, base_cache,
                )
                v0 = _exact_continuation_value(
                    belief_net, planner, m, m_rows, cost, costs, eps, eps_list,
                    n0_t[:act_r] + (n0_t[act_r] + 1,) + n0_t[act_r + 1 :], n1_t, nb, p0, device, base_cache,
                )
                return q1 * v1 + (1.0 - q1) * v0

            q_cache_loc: dict[int, float] = {}
            def q_cached(act_r: int) -> float:
                if act_r not in q_cache_loc:
                    q_cache_loc[act_r] = q_of(act_r)
                return q_cache_loc[act_r]

            q0 = q_cached(a0)
            q1v = q_cached(a1)
            q6v = q_cached(a6)
            q2v = q_cached(a2_dep)

            x06_list.append(extract_voc_features(cp, logits, v_pred, cost, eps, b, legal))
            d06_list.append(q6v - q0)
            x16_list.append(extract_voc_features(cp, logits, v_pred, cost, eps, b, legal, d1.margin, 1.0 if a1 == a0 else 0.0))
            d16_list.append(q2v - q1v)

            if depth < 1:
                q1_b, p1_b, p0_b = _bayesian_step_posterior(true_p, m_rows[a0], eps_list[a0])
                nb = b - costs[a0]
                if nb >= 2:
                    s1 = (n0_t, n1_t[:a0] + (n1_t[a0] + 1,) + n1_t[a0 + 1 :], nb)
                    s0 = (n0_t[:a0] + (n0_t[a0] + 1,) + n0_t[a0 + 1 :], n1_t, nb)
                    if s1 not in seen:
                        seen.add(s1); queue.append((*s1, p1_b, depth + 1))
                    if s0 not in seen:
                        seen.add(s0); queue.append((*s0, p0_b, depth + 1))

    return (
        torch.tensor(x06_list, dtype=torch.float32),
        torch.tensor(d06_list, dtype=torch.float32),
        torch.tensor(x16_list, dtype=torch.float32),
        torch.tensor(d16_list, dtype=torch.float32),
    )


def train_voc_head(
    x_tr: torch.Tensor,
    d_tr: torch.Tensor,
    seed: int,
    epochs: int = 120,
) -> tuple[VoCHead, torch.Tensor, torch.Tensor]:
    """Train normalized `VoCHead` jointly on Huber regression of `delta` + BCE of `delta > 0.005`."""
    torch.manual_seed(seed + 800)
    mu = x_tr.mean(dim=0)
    sd = x_tr.std(dim=0).clamp_min(1e-4)
    xn = (x_tr - mu) / sd
    y_pos = (d_tr > 0.005).float()
    pos_w = ((1.0 - y_pos.mean()).clamp_min(0.1) / y_pos.mean().clamp_min(0.05)).clamp(1.0, 10.0)

    head = VoCHead(in_dim=x_tr.size(1), hidden=48)
    opt = torch.optim.AdamW(head.parameters(), lr=0.004, weight_decay=1e-2)
    rng = torch.Generator().manual_seed(810000 + seed)
    n = x_tr.size(0)
    for _ in range(epochs):
        perm = torch.randperm(n, generator=rng)
        for i0 in range(0, n, 64):
            idx = perm[i0 : i0 + 64]
            pred_d, pred_l = head(xn[idx])
            loss = (
                20.0 * F.smooth_l1_loss(pred_d, d_tr[idx], beta=0.02)
                + 0.35 * F.binary_cross_entropy_with_logits(pred_l, y_pos[idx], pos_weight=pos_w)
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    head.eval()
    return head, mu, sd


@torch.no_grad()
def evaluate_voc_policy_exact_tree(
    belief_net: NoisyAxialBeliefNet,
    planner: NoisyAxialPlanner,
    m: torch.Tensor,
    cost: torch.Tensor,
    eps: torch.Tensor,
    budget: int,
    device: torch.device,
    mode: str,  # "uniform" | "heuristic_0_6" | "voc_0_6" | "voc_1_6" | "oracle_0_6"
    max_nodes: int,
    threshold: float = 0.0,
    voc_head: VoCHead | None = None,
    voc_mu: torch.Tensor | None = None,
    voc_sd: torch.Tensor | None = None,
) -> dict[str, float]:
    """Exact expected return, episode nodes, max-per-step nodes, and latency for a VoC or baseline policy."""
    m_rows = m.tolist()
    n_rows, n_cols = len(m_rows), len(m_rows[0])
    costs = [int(c) for c in cost.tolist()]
    eps_list = [float(e) for e in eps.tolist()]

    # Cache tuples: (act, commit_col, selected_nodes, attempted_nodes, nn_calls, leaf_evals, wall_ms)
    dec_cache: dict[tuple[tuple[int, ...], tuple[int, ...], int], tuple[int, int, int, int, int, int, float]] = {}
    base_cache: dict = {}
    max_step_nd = 0

    def decide(n0_t: tuple[int, ...], n1_t: tuple[int, ...], b: int, true_p: list[float]):
        nonlocal max_step_nd
        ck = (n0_t, n1_t, b)
        hit = dec_cache.get(ck)
        if hit is not None:
            return hit

        cp, logits, v_pred, nn_ms = neural_step_scores(
            belief_net, planner, m, torch.tensor(n0_t, dtype=torch.long),
            torch.tensor(n1_t, dtype=torch.long), eps, cost, b, 0.0, True, device,
        )
        commit_col = int(cp.argmax().item())
        legal = [r for r in range(n_rows) if costs[r] <= b]
        if not legal or b <= 0:
            res = (-1, commit_col, 0, 0, 1, 0, nn_ms)
            dec_cache[ck] = res
            return res

        p_list = cp.tolist()
        sc_list = logits[:n_rows].tolist()
        a0 = max(legal, key=lambda r: sc_list[r])

        if mode == "uniform":
            if max_nodes <= 0:
                res = (a0, commit_col, 0, 0, 1, 0, nn_ms)
            else:
                dec = prob_lookahead_choose_action(
                    m_rows, costs, eps_list, p_list, list(n0_t), list(n1_t), b,
                    allow_repeats=True, cost_penalty=0.0, allow_stop=True,
                    max_nodes=max_nodes, max_depth=3, branch_k=3, rank_mode="voi", root_scores=sc_list,
                )
                assert dec.nodes_expanded <= max_nodes
                max_step_nd = max(max_step_nd, dec.nodes_expanded)
                res = (dec.action, commit_col, dec.nodes_expanded, dec.nodes_expanded, 1, dec.leaf_evals, nn_ms + dec.wall_ms)

        elif mode == "heuristic_0_6":
            sorted_sc = sorted([sc_list[r] for r in legal], reverse=True)
            margin = (sorted_sc[0] - sorted_sc[1]) if len(sorted_sc) > 1 else 9.9
            if margin < threshold:
                dec = prob_lookahead_choose_action(
                    m_rows, costs, eps_list, p_list, list(n0_t), list(n1_t), b,
                    allow_repeats=True, cost_penalty=0.0, allow_stop=True,
                    max_nodes=max_nodes, max_depth=3, branch_k=3, rank_mode="voi", root_scores=sc_list,
                )
                assert dec.nodes_expanded <= max_nodes
                max_step_nd = max(max_step_nd, dec.nodes_expanded)
                res = (dec.action, commit_col, dec.nodes_expanded, dec.nodes_expanded, 1, dec.leaf_evals, nn_ms + dec.wall_ms)
            else:
                res = (a0, commit_col, 0, 0, 1, 0, nn_ms)

        elif mode == "voc_0_6":
            assert voc_head is not None and voc_mu is not None and voc_sd is not None
            t_v0 = time.perf_counter()
            x = torch.tensor(extract_voc_features(cp, logits, v_pred, cost, eps, b, legal), dtype=torch.float32)
            pred_d, _ = voc_head((x - voc_mu) / voc_sd)
            voc_ms = (time.perf_counter() - t_v0) * 1000.0
            if float(pred_d.item()) >= threshold:
                dec = prob_lookahead_choose_action(
                    m_rows, costs, eps_list, p_list, list(n0_t), list(n1_t), b,
                    allow_repeats=True, cost_penalty=0.0, allow_stop=True,
                    max_nodes=max_nodes, max_depth=3, branch_k=3, rank_mode="voi", root_scores=sc_list,
                )
                assert dec.nodes_expanded <= max_nodes
                max_step_nd = max(max_step_nd, dec.nodes_expanded)
                res = (dec.action, commit_col, dec.nodes_expanded, dec.nodes_expanded, 1, dec.leaf_evals, nn_ms + voc_ms + dec.wall_ms)
            else:
                res = (a0, commit_col, 0, 0, 1, 0, nn_ms + voc_ms)

        elif mode == "voc_1_6":
            assert voc_head is not None and voc_mu is not None and voc_sd is not None
            d1 = prob_lookahead_choose_action(
                m_rows, costs, eps_list, p_list, list(n0_t), list(n1_t), b,
                allow_repeats=True, cost_penalty=0.0, allow_stop=True,
                max_nodes=1, max_depth=1, branch_k=3, rank_mode="voi", root_scores=sc_list,
            )
            t_v0 = time.perf_counter()
            x = torch.tensor(
                extract_voc_features(cp, logits, v_pred, cost, eps, b, legal, d1.margin, 1.0 if d1.action == a0 else 0.0),
                dtype=torch.float32,
            )
            pred_d, _ = voc_head((x - voc_mu) / voc_sd)
            voc_ms = (time.perf_counter() - t_v0) * 1000.0
            rem = max(0, max_nodes - d1.nodes_expanded)
            if float(pred_d.item()) >= threshold and rem > 0 and b >= 2:
                d2 = prob_lookahead_choose_action(
                    m_rows, costs, eps_list, p_list, list(n0_t), list(n1_t), b,
                    allow_repeats=True, cost_penalty=0.0, allow_stop=True,
                    max_nodes=rem, max_depth=3, branch_k=3, rank_mode="voi", root_scores=sc_list,
                )
                step_nd = d1.nodes_expanded + d2.nodes_expanded
                assert step_nd <= max_nodes, f"VoC 2-tier overrun: {step_nd} > {max_nodes}"
                max_step_nd = max(max_step_nd, step_nd)
                res = (
                    d2.action, commit_col, step_nd, step_nd, 1,
                    d1.leaf_evals + d2.leaf_evals, nn_ms + voc_ms + d1.wall_ms + d2.wall_ms,
                )
            else:
                max_step_nd = max(max_step_nd, d1.nodes_expanded)
                res = (d1.action, commit_col, d1.nodes_expanded, d1.nodes_expanded, 1, d1.leaf_evals, nn_ms + voc_ms + d1.wall_ms)

        elif mode == "oracle_0_6":
            # Hypothetical free-selection diagnostic ONLY (NOT a practical speed/compute policy!):
            # runs d6 before deciding whether to accept it; reports BOTH hypothetical selected nodes
            # (0 on rejection) AND all attempted search nodes (`d6.nodes_expanded` always billed!).
            d6 = prob_lookahead_choose_action(
                m_rows, costs, eps_list, p_list, list(n0_t), list(n1_t), b,
                allow_repeats=True, cost_penalty=0.0, allow_stop=True,
                max_nodes=max_nodes, max_depth=3, branch_k=3, rank_mode="voi", root_scores=sc_list,
            )
            a6 = d6.action
            if a6 != a0:
                def q_of(ar: int) -> float:
                    if ar < 0:
                        return true_p[commit_col]
                    q1, p1, p0 = _bayesian_step_posterior(true_p, m_rows[ar], eps_list[ar])
                    nb = b - costs[ar]
                    v1 = _exact_continuation_value(
                        belief_net, planner, m, m_rows, cost, costs, eps, eps_list,
                        n0_t, n1_t[:ar] + (n1_t[ar] + 1,) + n1_t[ar + 1 :], nb, p1, device, base_cache,
                    )
                    v0 = _exact_continuation_value(
                        belief_net, planner, m, m_rows, cost, costs, eps, eps_list,
                        n0_t[:ar] + (n0_t[ar] + 1,) + n0_t[ar + 1 :], n1_t, nb, p0, device, base_cache,
                    )
                    return q1 * v1 + (1.0 - q1) * v0
                true_gain = q_of(a6) - q_of(a0)
            else:
                true_gain = 0.0
            max_step_nd = max(max_step_nd, d6.nodes_expanded)
            if true_gain > threshold:
                res = (a6, commit_col, d6.nodes_expanded, d6.nodes_expanded, 1, d6.leaf_evals, nn_ms + d6.wall_ms)
            else:
                res = (a0, commit_col, 0, d6.nodes_expanded, 1, d6.leaf_evals, nn_ms + d6.wall_ms)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        dec_cache[ck] = res
        return res

    def eval_rec(n0_t: tuple[int, ...], n1_t: tuple[int, ...], b: int, true_p: list[float]):
        act, commit_col, sel_nd, att_nd, nn_c, lf_c, ms = decide(n0_t, n1_t, b, true_p)
        if act < 0:
            return true_p[commit_col], float(sel_nd), float(att_nd), float(nn_c), float(lf_c), ms
        q1, p1, p0 = _bayesian_step_posterior(true_p, m_rows[act], eps_list[act])
        nb = b - costs[act]
        r1, sn1, an1, nc1, lf1, ms1 = eval_rec(n0_t, n1_t[:act] + (n1_t[act] + 1,) + n1_t[act + 1 :], nb, p1)
        r0, sn0, an0, nc0, lf0, ms0 = eval_rec(n0_t[:act] + (n0_t[act] + 1,) + n0_t[act + 1 :], n1_t, nb, p0)
        return (
            q1 * r1 + (1.0 - q1) * r0,
            float(sel_nd) + q1 * sn1 + (1.0 - q1) * sn0,
            float(att_nd) + q1 * an1 + (1.0 - q1) * an0,
            float(nn_c) + q1 * nc1 + (1.0 - q1) * nc0,
            float(lf_c) + q1 * lf1 + (1.0 - q1) * lf0,
            ms + q1 * ms1 + (1.0 - q1) * ms0,
        )

    z = tuple([0] * n_rows)
    ret, sel_nd, att_nd, nn_c, lf_c, ms = eval_rec(z, z, budget, [1.0 / n_cols] * n_cols)
    return {
        "expected_return": ret,
        "mean_episode_search_nodes": sel_nd,
        "mean_episode_attempted_nodes": att_nd,
        "mean_nn_calls": nn_c,
        "mean_leaf_evals": lf_c,
        "max_step_nodes_observed": float(max_step_nd),
        "mean_latency_ms": ms,
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    p.add_argument("--ckpt-dir", default="results/phase_b4_b5/checkpoints")
    p.add_argument("--n-train-per-size", type=int, default=64)
    p.add_argument("--n-eval", type=int, default=64)
    p.add_argument("--out", default="results/phase_b6_2_voc")
    opt = p.parse_args(argv)

    torch.set_num_threads(1)
    device = device_for("cpu")
    ckpt_dir = Path(opt.ckpt_dir)
    out_dir = Path(opt.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Disjoint training boards (seeds 960001/960002 — strictly disjoint from eval seeds 910002/910004!)
    tr_m8, tr_c8, tr_e8 = sample_noisy_boards(opt.n_train_per_size, 8, 8, torch.Generator().manual_seed(960001), "heterogeneous", "mixed")
    tr_m12, tr_c12, tr_e12 = sample_noisy_boards(opt.n_train_per_size, 12, 12, torch.Generator().manual_seed(960002), "heterogeneous", "mixed")
    tr_boards = (
        [(tr_m8[i], tr_c8[i], tr_e8[i], 4) for i in range(opt.n_train_per_size)]
        + [(tr_m12[i], tr_c12[i], tr_e12[i], 4) for i in range(opt.n_train_per_size)]
    )

    # Exact held-out evaluation suites matching Phase B5.2 (seeds 910002 & 910004)
    eval_suites = {
        "8x8_hetero": sample_noisy_boards(opt.n_eval, 8, 8, torch.Generator().manual_seed(910002), "heterogeneous", "mixed"),
        "12x12_hetero": sample_noisy_boards(opt.n_eval, 12, 12, torch.Generator().manual_seed(910004), "heterogeneous", "mixed"),
    }

    print("=== PHASE B6.2: TRAINING VALUE-OF-COMPUTATION (VoC) HEADS ACROSS 3 SEEDS ===", flush=True)
    seed_models = []
    pred_rows: list[dict] = []
    for seed in opt.seeds:
        bnet = NoisyAxialBeliefNet(d=64, ff=160, depth=3).to(device)
        bnet.load_state_dict(torch.load(ckpt_dir / f"noisy_belief-seed{seed}.pt", map_location=device, weights_only=False)["model"])
        bnet.eval().requires_grad_(False)
        pln = NoisyAxialPlanner(d_cell=64, d_plan=64, ff=128, n_blocks=2).to(device)
        pln.load_state_dict(torch.load(ckpt_dir / f"noisy_planner_dp_free-seed{seed}.pt", map_location=device, weights_only=False)["model"])
        pln.eval().requires_grad_(False)

        t0 = time.perf_counter()
        x06, d06, x16, d16 = collect_voc_dataset(bnet, pln, tr_boards, device, deep_nodes=6)
        h06, mu06, sd06 = train_voc_head(x06, d06, seed)
        h16, mu16, sd16 = train_voc_head(x16, d16, seed + 50)
        el = time.perf_counter() - t0
        seed_models.append((seed, bnet, pln, h06, mu06, sd06, h16, mu16, sd16))

        # Out-of-sample VoC prediction accuracy on held-out suites
        for sname, (ms, cs, es) in eval_suites.items():
            ev_b = [(ms[i], cs[i], es[i], 4) for i in range(opt.n_eval)]
            ex06, ed06, ex16, ed16 = collect_voc_dataset(bnet, pln, ev_b, device, deep_nodes=6)
            for tag, head, mu, sd, ex, ed in [
                ("voc_0_to_6", h06, mu06, sd06, ex06, ed06),
                ("voc_1_to_6", h16, mu16, sd16, ex16, ed16),
            ]:
                with torch.no_grad():
                    pd, pl = head((ex - mu) / sd)
                mae = float((pd - ed).abs().mean().item())
                p_c = pd - pd.mean(); e_c = ed - ed.mean()
                r_corr = float((p_c * e_c).sum().item() / (math.sqrt((p_c ** 2).sum().item() * (e_c ** 2).sum().item()) + 1e-12))
                y_pos = (ed > 0.005).long().tolist()
                auc = roc_auc_binary(pd.tolist(), y_pos)
                pred_rows.append({
                    "seed": seed,
                    "suite": sname,
                    "head": tag,
                    "n_states": int(ed.numel()),
                    "frac_positive_gain": round(sum(y_pos) / max(len(y_pos), 1), 4),
                    "mean_true_gain": round(float(ed.mean().item()), 5),
                    "mae": round(mae, 5),
                    "pearson_r": round(r_corr, 4),
                    "roc_auc_pos_gain": round(auc, 4),
                    "train_sec": round(el, 2),
                })
        print(f"VoC s={seed} trained ({el:.1f}s, {int(d06.numel())} states) | 8x8 0->6 AUC {pred_rows[-4]['roc_auc_pos_gain']:.3f} r={pred_rows[-4]['pearson_r']:+.3f} | 12x12 0->6 AUC {pred_rows[-2]['roc_auc_pos_gain']:.3f} r={pred_rows[-2]['pearson_r']:+.3f}", flush=True)
    write_csv(out_dir / "voc_predictor_metrics.csv", pred_rows)

    print("\n=== PHASE B6.2: STRICT OUT-OF-SAMPLE VoC PARETO BENCHMARK (N=64, 3 SEEDS) ===", flush=True)
    pareto_rows: list[dict] = []
    raw_paired: dict[str, dict] = {}
    for sname, (ms, cs, es) in eval_suites.items():
        n_eval = opt.n_eval
        boards_digest = hashlib.sha256(
            json.dumps([ms.tolist(), cs.tolist(), [[round(float(x), 6) for x in r] for r in es.tolist()]]).encode("utf-8")
        ).hexdigest()[:16]
        configs = [
            ("uniform_n0", "uniform", 0, 0.0),
            ("uniform_n1", "uniform", 1, 0.0),
            ("uniform_n2", "uniform", 2, 0.0),
            ("uniform_n3", "uniform", 3, 0.0),
            ("uniform_n6", "uniform", 6, 0.0),
            ("heur_m0.25_0_6", "heuristic_0_6", 6, 0.25),
            ("heur_m0.55_0_6", "heuristic_0_6", 6, 0.55),
            ("heur_m0.95_0_6", "heuristic_0_6", 6, 0.95),
            ("voc06_t0.004", "voc_0_6", 6, 0.004),
            ("voc06_t0.008", "voc_0_6", 6, 0.008),
            ("voc06_t0.014", "voc_0_6", 6, 0.014),
            ("voc06_t0.022", "voc_0_6", 6, 0.022),
            ("voc16_t0.001", "voc_1_6", 6, 0.001),
            ("voc16_t0.003", "voc_1_6", 6, 0.003),
            ("voc16_t0.006", "voc_1_6", 6, 0.006),
            ("oracle_0_6_pos", "oracle_0_6", 6, 1e-6),
        ]
        board_scores: dict[str, list[float]] = {}
        tmp_rows: list[dict] = []
        for cname, mode, max_nd, thresh in configs:
            per_seed_r = []
            s_r, s_nd, s_att, s_nn, s_lf, s_ms = [], [], [], [], [], []
            max_st = 0
            for _, bnet, pln, h06, mu06, sd06, h16, mu16, sd16 in seed_models:
                vh = h06 if mode == "voc_0_6" else (h16 if mode == "voc_1_6" else None)
                vm = mu06 if mode == "voc_0_6" else (mu16 if mode == "voc_1_6" else None)
                vs = sd06 if mode == "voc_0_6" else (sd16 if mode == "voc_1_6" else None)
                rs, nds, atts, nns, lfs, mss = [], [], [], [], [], []
                for i in range(n_eval):
                    ev = evaluate_voc_policy_exact_tree(
                        bnet, pln, ms[i], cs[i], es[i], 4, device,
                        mode=mode, max_nodes=max_nd, threshold=thresh,
                        voc_head=vh, voc_mu=vm, voc_sd=vs,
                    )
                    st_obs = int(ev["max_step_nodes_observed"])
                    assert st_obs <= max_nd, f"VoC {cname} exceeded per-step cap: {st_obs} > {max_nd}"
                    max_st = max(max_st, st_obs)
                    rs.append(ev["expected_return"])
                    nds.append(ev["mean_episode_search_nodes"])
                    atts.append(ev["mean_episode_attempted_nodes"])
                    nns.append(ev["mean_nn_calls"])
                    lfs.append(ev["mean_leaf_evals"])
                    mss.append(ev["mean_latency_ms"])
                per_seed_r.append(rs)
                s_r.append(statistics.mean(rs)); s_nd.append(statistics.mean(nds))
                s_att.append(statistics.mean(atts)); s_nn.append(statistics.mean(nns))
                s_lf.append(statistics.mean(lfs)); s_ms.append(statistics.mean(mss))
            board_scores[cname] = [statistics.mean(per_seed_r[s][i] for s in range(len(seed_models))) for i in range(n_eval)]
            tmp_rows.append({
                "suite": sname,
                "boards_sha256": boards_digest,
                "n_boards": n_eval,
                "policy": cname,
                "mode": mode,
                "per_step_node_cap": max_nd,
                "max_step_nodes_observed": max_st,
                "threshold": thresh,
                "expected_return": round(statistics.mean(s_r), 5),
                "mean_episode_search_nodes": round(statistics.mean(s_nd), 2),
                "mean_episode_attempted_nodes": round(statistics.mean(s_att), 2),
                "mean_nn_calls": round(statistics.mean(s_nn), 2),
                "mean_leaf_evals": round(statistics.mean(s_lf), 2),
                "mean_latency_ms": round(statistics.mean(s_ms), 3),
            })

        raw_paired[sname] = {"boards_sha256": boards_digest, "board_scores": {k: [round(x, 6) for x in v] for k, v in board_scores.items()}}
        # Add paired 95% CIs vs uniform_n1, uniform_n2, and uniform_n3
        u1 = board_scores["uniform_n1"]
        u2 = board_scores["uniform_n2"]
        u3 = board_scores["uniform_n3"]
        for row in tmp_rows:
            bs = board_scores[row["policy"]]
            _, lo1, hi1 = paired_bootstrap_ci([bs[i] - u1[i] for i in range(n_eval)])
            _, lo2, hi2 = paired_bootstrap_ci([bs[i] - u2[i] for i in range(n_eval)])
            _, lo3, hi3 = paired_bootstrap_ci([bs[i] - u3[i] for i in range(n_eval)])
            row["ci95_vs_uniform_n1_pp"] = f"[{lo1*100:+.2f}, {hi1*100:+.2f}]"
            row["ci95_vs_uniform_n2_pp"] = f"[{lo2*100:+.2f}, {hi2*100:+.2f}]"
            row["ci95_vs_uniform_n3_pp"] = f"[{lo3*100:+.2f}, {hi3*100:+.2f}]"
            pareto_rows.append(row)
            print(
                f"B6.2 {sname:12s} | {row['policy']:15s} | ret {row['expected_return']*100:5.2f}% | "
                f"sel/att {row['mean_episode_search_nodes']:5.2f}/{row['mean_episode_attempted_nodes']:5.2f} "
                f"(cap {row['max_step_nodes_observed']}/{row['per_step_node_cap']}) | "
                f"vs_u2 {row['ci95_vs_uniform_n2_pp']}",
                flush=True,
            )
    write_csv(out_dir / "voc_pareto.csv", pareto_rows)
    (out_dir / "voc_board_scores.json").write_text(json.dumps(raw_paired, indent=2), encoding="utf-8")
    (out_dir / "summary.json").write_text(
        json.dumps({"seeds": opt.seeds, "predictor": pred_rows, "pareto": pareto_rows}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved all Phase B6.2 VoC results to {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
