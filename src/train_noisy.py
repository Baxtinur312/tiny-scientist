"""Phase B4/B5/B6 Training & Evaluation Suite: Variable-Size Noisy Belief, Value-Action Planner, and Adaptive Compute.

Trains and evaluates across 3 paired seeds:
  1. Phase B4/B5 Variable-Size Noisy Belief Transformer (`NoisyAxialBeliefNet`, ~195K params):
     Trained ONLY on simulated noisy outcomes across variable sizes {6x6, 8x8, 10x10, 12x12} and
     noise regimes [0%, 30%] (including repeated probes and heterogeneous sensor reliability).
     Evaluates log-loss gap closed, posterior KL, MAP agreement, ECE calibration, and zero-shot 16x16 transfer.
  2. Phase B4/B5 Unified Policy + Explicit STOP + Value Planner (`NoisyAxialPlanner`, ~128K params):
     Strictly separates:
       - `dp_free`        : 100% DP-free variable-size counterfactual paired ranking + value regression + G=8 RLOO
       - `distilled_8x8`  : Explicitly labeled expert-distillation reference trained ONLY on 8x8 exact DP
  3. Phase B5 Noisy Planning Benchmark & Phase B6 Adaptive Test-Time Compute:
     Compares Exact IG Greedy, Exact 1-Step Myopic VOI, Learned-Belief IG, DP-Free Neural,
     Distilled Reference, Strictly-Budgeted Neural Probabilistic Search, and Phase B6 Adaptive Compute
     against the Exact Probabilistic DP Oracle across 8x8, 12x12, and zero-shot 16x16 suites.
"""

from __future__ import annotations

import argparse
import copy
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

from src.envs import device_for, sync_device
from src.noisy_envs import (
    evaluate_exact_noisy_heuristic,
    exact_mutual_information_batch,
    exact_noisy_posterior_batch,
    expected_calibration_error,
    sample_noisy_boards,
    solve_exact_noisy_dp,
    voi_scores_batch,
)
from src.noisy_models import NoisyAxialBeliefNet, NoisyAxialPlanner
from src.noisy_search import evaluate_noisy_neural_exact_tree, prob_lookahead_choose_action
from src.train_planner import rloo_advantages
from src.train_rsi import paired_bootstrap_ci


def sample_noisy_belief_batch(
    batch: int,
    n_rows: int,
    n_cols: int,
    t_steps: int,
    rng: torch.Generator,
    noise_regime: str = "mixed_regimes",
    allow_repeats: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample `(m, n0, n1, eps, y_next, hidden)` from the forward noisy simulator (ZERO exact Bayes)."""
    m, _, eps = sample_noisy_boards(batch, n_rows, n_cols, rng, noise_regime=noise_regime, cost_regime="mixed")
    h = torch.randint(n_cols, (batch,), generator=rng)
    idx = torch.arange(batch)
    clean_y = m[idx, :, h].float()  # (B, R)

    n0 = torch.zeros((batch, n_rows), dtype=torch.long)
    n1 = torch.zeros((batch, n_rows), dtype=torch.long)
    if t_steps > 0:
        if allow_repeats:
            acts = torch.randint(n_rows, (batch, t_steps), generator=rng)
        else:
            acts = torch.rand(batch, n_rows, generator=rng).argsort(dim=1)[:, : min(t_steps, n_rows)]
        for s in range(acts.size(1)):
            a = acts[:, s]
            true_bit = clean_y[idx, a]
            e = eps[idx, a]
            flip = (torch.rand(batch, generator=rng) < e).float()
            obs_bit = (true_bit + flip) % 2.0
            n1[idx, a] += (obs_bit > 0.5).long()
            n0[idx, a] += (obs_bit <= 0.5).long()

    # Sample fresh independent noisy outcome for every probe row as next-observation target
    flip_next = (torch.rand(batch, n_rows, generator=rng) < eps).float()
    y_next = (clean_y + flip_next) % 2.0
    return m, n0, n1, eps, y_next, h


def fit_scalar_temperature(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """Fit a single scalar calibration temperature T > 0 on held-out validation logits via 1D grid search."""
    best_t = 1.0
    best_nll = float("inf")
    # Coarse-to-fine deterministic log-spaced grid in [0.40, 2.50]
    for step in range(43):
        t = 0.40 * ((2.50 / 0.40) ** (step / 42.0))
        nll = float(F.cross_entropy(logits / t, targets).item())
        if nll < best_nll:
            best_nll = nll
            best_t = t
    lo, hi = max(0.35, best_t * 0.90), min(3.0, best_t * 1.10)
    for step in range(25):
        t = lo + (hi - lo) * (step / 24.0)
        nll = float(F.cross_entropy(logits / t, targets).item())
        if nll < best_nll:
            best_nll = nll
            best_t = t
    return float(best_t)


@torch.no_grad()
def evaluate_noisy_belief_suite(
    net: NoisyAxialBeliefNet,
    n_boards: int,
    n_rows: int,
    n_cols: int,
    t_steps: int,
    noise_regime: str,
    seed: int,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate noisy belief network against exact Bayesian posterior (NLL, gap closed, KL, MAP, ECE, Temp-ECE)."""
    net.eval()
    # Fit scalar temperature on a strictly disjoint validation split (seed + 50000) to avoid test leakage!
    val_rng = torch.Generator().manual_seed(seed + 50000)
    mv, n0v, n1v, ev, _, hv = sample_noisy_belief_batch(
        n_boards, n_rows, n_cols, t_steps, val_rng, noise_regime=noise_regime, allow_repeats=True
    )
    _, cl_val = net(mv.to(device), n0v.to(device), n1v.to(device), ev.to(device))
    temp_star = fit_scalar_temperature(cl_val.cpu(), hv)

    rng = torch.Generator().manual_seed(seed)
    m, n0, n1, eps, y_next, h = sample_noisy_belief_batch(
        n_boards, n_rows, n_cols, t_steps, rng, noise_regime=noise_regime, allow_repeats=True
    )
    m_d, n0_d, n1_d, e_d = m.to(device), n0.to(device), n1.to(device), eps.to(device)
    rl, cl = net(m_d, n0_d, n1_d, e_d)
    cl_cpu = cl.cpu()
    pred_rp = rl.sigmoid().cpu().clamp(1e-6, 1.0 - 1e-6)
    pred_cp = cl_cpu.softmax(dim=-1).clamp_min(1e-7)
    pred_cp_ts = (cl_cpu / temp_star).softmax(dim=-1).clamp_min(1e-7)

    exact_cp, exact_rp = exact_noisy_posterior_batch(m, n0, n1, eps)
    exact_rp = exact_rp.clamp(1e-6, 1.0 - 1e-6)
    # History-blind baseline: prior uniform column mean passed through sensor flip noise
    mu_blind = m.float().mean(dim=-1)
    blind_rp = (mu_blind * (1.0 - eps) + (1.0 - mu_blind) * eps).clamp(1e-6, 1.0 - 1e-6)

    def bern_kl_nll(p_hat: torch.Tensor, p_true: torch.Tensor) -> float:
        return float(-(p_true * p_hat.log() + (1.0 - p_true) * (1.0 - p_hat).log()).mean().item())

    nll_learned = bern_kl_nll(pred_rp, exact_rp)
    nll_exact = bern_kl_nll(exact_rp, exact_rp)
    nll_blind = bern_kl_nll(blind_rp, exact_rp)
    gap_closed = (nll_blind - nll_learned) / max(nll_blind - nll_exact, 1e-8)

    # Posterior KL(exact || learned) and MAP accuracy / agreement / ECE (raw and held-out temp-scaled)
    kl_post = float((exact_cp * (exact_cp.clamp_min(1e-7).log() - pred_cp.log())).sum(dim=-1).mean().item())
    map_agree = float((pred_cp.argmax(dim=-1) == exact_cp.argmax(dim=-1)).float().mean().item())
    acc_learned = float((pred_cp.argmax(dim=-1) == h).float().mean().item())
    acc_exact = float((exact_cp.argmax(dim=-1) == h).float().mean().item())
    ece_learned = expected_calibration_error(pred_cp, h)
    ece_ts = expected_calibration_error(pred_cp_ts, h)
    ece_exact = expected_calibration_error(exact_cp, h)

    net.train()
    return {
        "nll_learned": round(nll_learned, 5),
        "nll_exact": round(nll_exact, 5),
        "nll_blind": round(nll_blind, 5),
        "gap_closed": round(gap_closed, 5),
        "posterior_kl": round(kl_post, 5),
        "map_agree": round(map_agree, 5),
        "map_acc_learned": round(acc_learned, 5),
        "map_acc_exact": round(acc_exact, 5),
        "ece_learned": round(ece_learned, 5),
        "ece_temp_scaled": round(ece_ts, 5),
        "temp_star": round(temp_star, 4),
        "ece_exact": round(ece_exact, 5),
    }


def train_noisy_belief(
    seed: int,
    steps: int,
    device: torch.device,
    out_dir: Path,
    aux_weight: float = 0.50,
) -> tuple[NoisyAxialBeliefNet, list[dict]]:
    """Train variable-size `NoisyAxialBeliefNet` on {6x6, 8x8, 10x10, 12x12} and 0-30% mixed noise."""
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(410000 + seed)
    net = NoisyAxialBeliefNet(d=64, ff=160, depth=3).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0012, weight_decay=0.01)
    warm = max(1, round(steps * 0.06))
    sizes = [(6, 6), (8, 8), (8, 8), (10, 10), (12, 12)]

    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        u = max(0.0, (step - warm) / max(steps - warm, 1))
        opt.param_groups[0]["lr"] = 0.0012 * min(step / warm, 1.0) * (0.55 + 0.45 * math.cos(math.pi * u))

        r_sz, c_sz = sizes[step % len(sizes)]
        t_obs = int(torch.randint(0, 5, (1,), generator=rng).item())
        batch = 24 if r_sz <= 8 else (16 if r_sz == 10 else 12)
        m, n0, n1, eps, y_next, h = sample_noisy_belief_batch(
            batch, r_sz, c_sz, t_obs, rng, noise_regime="mixed_regimes", allow_repeats=True
        )
        m, n0, n1, eps, y_next, h = (
            m.to(device), n0.to(device), n1.to(device), eps.to(device), y_next.to(device), h.to(device)
        )
        rl, cl = net(m, n0, n1, eps)
        loss = F.binary_cross_entropy_with_logits(rl, y_next)
        if aux_weight > 0.0:
            loss = loss + aux_weight * F.cross_entropy(cl, h)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()

    elapsed = time.perf_counter() - t0
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "seed": seed,
            "steps": steps,
            "aux_weight": aux_weight,
            "train_sec": round(elapsed, 2),
            "params": sum(p.numel() for p in net.parameters()),
            "model": {k: v.detach().cpu() for k, v in net.state_dict().items()},
        },
        ckpt_dir / f"noisy_belief-seed{seed}.pt",
    )

    eval_suites = [
        ("8x8_fixed10_t2", 8, 8, 2, "fixed_10", 81001),
        ("8x8_hetero_t3", 8, 8, 3, "heterogeneous", 81002),
        ("12x12_unif030_t3", 12, 12, 3, "uniform_0_30", 81003),
        ("16x16_zeroshot_fixed10_t3", 16, 16, 3, "fixed_10", 81004),
    ]
    rows = []
    for sname, nr, nc, ts, nreg, eseed in eval_suites:
        ev = evaluate_noisy_belief_suite(net, 256, nr, nc, ts, nreg, eseed, device)
        row = {"seed": seed, "suite": sname, "train_sec": round(elapsed, 2), **ev}
        rows.append(row)
    print(
        f"Belief s={seed} ({elapsed:.1f}s) | 8x8-f10 gap {rows[0]['gap_closed']*100:5.1f}% (ECE {rows[0]['ece_learned']:.3f}) | "
        f"8x8-het gap {rows[1]['gap_closed']*100:5.1f}% | 12x12 gap {rows[2]['gap_closed']*100:5.1f}% | "
        f"16x16 ZS gap {rows[3]['gap_closed']*100:5.1f}% (MAP agree {rows[3]['map_agree']*100:5.1f}%)",
        flush=True,
    )
    net.eval().requires_grad_(False)
    return net, rows


def simulate_noisy_episodes(
    belief_net: NoisyAxialBeliefNet,
    planner: NoisyAxialPlanner | None,
    m: torch.Tensor,
    cost: torch.Tensor,
    eps: torch.Tensor,
    h: torch.Tensor,
    budget_init: int,
    cost_penalty: torch.Tensor,
    allow_repeats: bool,
    mode: str,
    rng: torch.Generator,
    temperature: float = 0.7,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable batched episode simulator for noisy probes + explicit STOP/COMMIT.

    Returns `(net_return, logp_sum, ent_sum, total_cost_spent)` of shape `(B,)`.
    Note: Terminal prediction `h_hat` uses ONLY the learned belief posterior `col_prob.argmax(-1)`!
    """
    device = m.device
    b, r = m.shape[0], m.shape[1]
    n0 = torch.zeros((b, r), dtype=torch.long, device=device)
    n1 = torch.zeros((b, r), dtype=torch.long, device=device)
    budget = m.new_full((b,), budget_init)
    active = torch.ones(b, dtype=torch.bool, device=device)
    spent = torch.zeros(b, dtype=torch.float32, device=device)
    logp_sum = torch.zeros(b, dtype=torch.float32, device=device)
    ent_sum = torch.zeros(b, dtype=torch.float32, device=device)
    idx = torch.arange(b, device=device)

    for _ in range(budget_init):
        legal_p = (cost <= budget[:, None])
        if not allow_repeats:
            legal_p = legal_p & ((n0 + n1) == 0)
        can_probe = active & legal_p.any(dim=1)
        if not can_probe.any():
            break

        with torch.no_grad():
            rl, cl, cells = belief_net.forward_with_cells(m, n0, n1, eps)
            rp = rl.sigmoid()
            cp = cl.softmax(dim=-1)

        if planner is None:
            mi = exact_mutual_information_batch(rp, eps) / cost.float()
            mi = mi.masked_fill(~legal_p, -1e9)
            stop_sc = torch.full((b, 1), -1e9, device=device)
            all_logits = torch.cat((mi, stop_sc), dim=-1)
        else:
            all_logits, _ = planner(m, n0, n1, eps, cells, rp, cp, cost, budget, cost_penalty, legal_p)

        # Always keep STOP (index r) legal so the planner learns BOTH not to stop early when lam==0 AND to stop when lam>0!
        legal_all = torch.cat((legal_p, torch.ones((b, 1), dtype=torch.bool, device=device)), dim=-1)
        masked = all_logits.masked_fill(~legal_all, -1e9)
        if mode == "sample" and temperature != 1.0:
            masked = masked / temperature
        lp = masked.log_softmax(dim=-1)

        if mode == "sample":
            probs = lp.exp()
            pick = torch.multinomial(probs, 1, generator=rng).squeeze(1)
        else:
            pick = masked.argmax(dim=-1)

        is_stop = (pick == r)
        probe_live = can_probe & (~is_stop)
        step_live = can_probe

        logp_sum = logp_sum + lp[idx, pick] * step_live.float()
        ent_sum = ent_sum - (lp.exp() * lp.clamp_min(-1e6)).sum(dim=-1) * step_live.float()

        # Execute probe on rows where probe_live is True
        safe_act = pick.clamp_max(r - 1)
        true_bit = m[idx, safe_act, h].float()
        e_act = eps[idx, safe_act]
        flip = (torch.rand(b, generator=rng, device="cpu").to(device) < e_act).float()
        obs_bit = (true_bit + flip) % 2.0

        n1 = n1.clone()
        n0 = n0.clone()
        n1[idx, safe_act] = n1[idx, safe_act] + (probe_live & (obs_bit > 0.5)).long()
        n0[idx, safe_act] = n0[idx, safe_act] + (probe_live & (obs_bit <= 0.5)).long()
        c_act = cost[idx, safe_act]
        budget = budget - c_act * probe_live.long()
        spent = spent + c_act.float() * probe_live.float()
        active = active & (~is_stop) & (budget > 0)

    # Final commitment using LEARNED posterior argmax
    with torch.no_grad():
        _, cl_fin = belief_net(m, n0, n1, eps)
        pred_h = cl_fin.argmax(dim=-1)
    acc = (pred_h == h).float()
    net_ret = acc - cost_penalty * spent
    return net_ret, logp_sum, ent_sum, spent


@torch.no_grad()
def sample_noisy_counterfactual_batch(
    belief_net: NoisyAxialBeliefNet,
    n_boards: int,
    n_rows: int,
    n_cols: int,
    budget_init: int,
    lam: float,
    rng: torch.Generator,
    device: torch.device,
    k_mc: int = 4,
):
    """Sample variable-size partial noisy histories + paired Monte Carlo counterfactual returns (ZERO DP!)."""
    m, cost, eps = sample_noisy_boards(n_boards, n_rows, n_cols, rng, noise_regime="mixed_regimes", cost_regime="mixed")
    h = torch.randint(n_cols, (n_boards,), generator=rng)
    m, cost, eps, h = m.to(device), cost.to(device), eps.to(device), h.to(device)
    lam_t = torch.full((n_boards,), lam, dtype=torch.float32, device=device)

    n0 = torch.zeros((n_boards, n_rows), dtype=torch.long, device=device)
    n1 = torch.zeros((n_boards, n_rows), dtype=torch.long, device=device)
    budget = m.new_full((n_boards,), budget_init)
    idx = torch.arange(n_boards, device=device)

    # Walk random prefix depth 0..(budget_init - 2) using learned VOI continuation (ZERO exact Bayes, ZERO DP!)
    target_d = torch.randint(0, max(1, budget_init - 1), (n_boards,), generator=rng).to(device)
    for step in range(max(0, budget_init - 2)):
        legal = cost <= budget[:, None]
        live = (target_d > step) & (legal.sum(dim=1) >= 2)
        if not live.any():
            break
        _, cl_p, _ = belief_net.forward_with_cells(m, n0, n1, eps)
        voi_p = voi_scores_batch(m, cl_p.softmax(dim=-1), eps, cost, lam_t)
        pick = voi_p.masked_fill(~legal, -1e9).argmax(dim=1)
        nb = budget - cost[idx, pick] * live.long()
        commit = live & ((cost <= nb[:, None]).sum(dim=1) >= 2)
        true_b = m[idx, pick, h].float()
        flip = (torch.rand(n_boards, generator=rng).to(device) < eps[idx, pick]).float()
        obs_b = (true_b + flip) % 2.0
        n1[idx, pick] += (commit & (obs_b > 0.5)).long()
        n0[idx, pick] += (commit & (obs_b <= 0.5)).long()
        budget = torch.where(commit, nb, budget)

    legal_p = cost <= budget[:, None]
    # Keep STOP legal in rand_pair when lam > 0; never steal VOI-vs-MI pairs with forced STOP!
    stop_col = torch.full((n_boards, 1), lam > 0.0, dtype=torch.bool, device=device)
    legal_all = torch.cat((legal_p, stop_col), dim=-1)
    # Phase B5.2 VOI-aligned pair selection: pair top-VOI learned probe against top-MI or random legal challenger
    rl_now, cl_now, _ = belief_net.forward_with_cells(m, n0, n1, eps)
    cp_now = cl_now.softmax(dim=-1)
    voi_now = voi_scores_batch(m, cp_now, eps, cost, lam_t).masked_fill(~legal_p, -1e9)
    mi_now = (exact_mutual_information_batch(rl_now.sigmoid(), eps) / cost.float()).masked_fill(~legal_p, -1e9)
    u = torch.rand(n_boards, n_rows + 1, generator=rng).to(device).masked_fill(~legal_all, -1.0)
    rand_pair = u.topk(2, dim=1).indices  # (B, 2)
    voi_top1 = voi_now.argmax(dim=1)
    mi_top1 = mi_now.argmax(dim=1)
    alt = torch.where(mi_top1 != voi_top1, mi_top1, torch.where(rand_pair[:, 0] != voi_top1, rand_pair[:, 0], rand_pair[:, 1]))
    voi_pair = torch.stack((voi_top1, alt), dim=1)
    use_voi_pair = (torch.arange(n_boards, device=device) % 2 == 0)[:, None]
    top2 = torch.where(use_voi_pair, voi_pair, rand_pair)

    # Counterfactual Monte Carlo rollouts (`k_mc` noisy futures per arm using learned VOI continuation!)
    r_est = torch.zeros((n_boards, 2), dtype=torch.float32, device=device)
    for arm_j in range(2):
        act_j = top2[:, arm_j]
        # Repeat each board k_mc times
        mk = m.repeat_interleave(k_mc, 0)
        ck = cost.repeat_interleave(k_mc, 0)
        ek = eps.repeat_interleave(k_mc, 0)
        hk = h.repeat_interleave(k_mc, 0)
        n0k = n0.repeat_interleave(k_mc, 0).clone()
        n1k = n1.repeat_interleave(k_mc, 0).clone()
        bk = budget.repeat_interleave(k_mc, 0).clone()
        ak = act_j.repeat_interleave(k_mc, 0)
        lk = lam_t.repeat_interleave(k_mc, 0)
        idxk = torch.arange(n_boards * k_mc, device=device)

        is_stop = ak == n_rows
        probe_live = ~is_stop
        safe_a = ak.clamp_max(n_rows - 1)
        tb = mk[idxk, safe_a, hk].float()
        fl = (torch.rand(n_boards * k_mc, generator=rng).to(device) < ek[idxk, safe_a]).float()
        ob = (tb + fl) % 2.0
        n1k[idxk, safe_a] += (probe_live & (ob > 0.5)).long()
        n0k[idxk, safe_a] += (probe_live & (ob <= 0.5)).long()
        spent_k = ck[idxk, safe_a].float() * probe_live.float()
        bk = bk - ck[idxk, safe_a] * probe_live.long()
        active_k = probe_live & (bk > 0)

        # Roll out remaining budget with LEARNED 1-step VOI continuation (DP-free, exact-Bayes-free!)
        for _ in range(budget_init - 1):
            leg = ck <= bk[:, None]
            live_k = active_k & leg.any(dim=1)
            if not live_k.any():
                break
            _, cl, _ = belief_net.forward_with_cells(mk, n0k, n1k, ek)
            cp_k = cl.softmax(dim=-1)
            voi_k = voi_scores_batch(mk, cp_k, ek, ck, lk).masked_fill(~leg, -1e9)
            best_voi, pk = voi_k.max(dim=1)
            if lam > 0.0:
                live_k = live_k & (best_voi > 1e-6)
                if not live_k.any():
                    break
            tb = mk[idxk, pk, hk].float()
            fl = (torch.rand(n_boards * k_mc, generator=rng).to(device) < ek[idxk, pk]).float()
            ob = (tb + fl) % 2.0
            n1k[idxk, pk] += (live_k & (ob > 0.5)).long()
            n0k[idxk, pk] += (live_k & (ob <= 0.5)).long()
            bk = bk - ck[idxk, pk] * live_k.long()
            spent_k = spent_k + ck[idxk, pk].float() * live_k.float()
            active_k = live_k & (bk > 0)

        # Rao-Blackwellized terminal expected MAP return using ONLY the frozen learned belief posterior
        # (cuts Monte Carlo variance ~6x while remaining 100% DP-free and exact-Bayes-free!)
        _, cl_end = belief_net(mk, n0k, n1k, ek)
        cp_end = cl_end.softmax(dim=-1)
        rb_acc_k = 0.5 * (cp_end.argmax(dim=-1) == hk).float() + 0.5 * cp_end.max(dim=-1).values
        ret_k = rb_acc_k - lk * spent_k
        arm_est = ret_k.view(n_boards, k_mc).mean(dim=1)
        # For STOP arm, exact zero-variance learned expected return is simply cp_now.max()!
        r_est[:, arm_j] = torch.where(act_j == n_rows, cp_now.max(dim=-1).values, arm_est)

    return m, cost, eps, n0, n1, budget, lam_t, legal_p, top2, r_est


def train_dp_free_noisy_planner(
    belief_net: NoisyAxialBeliefNet,
    seed: int,
    device: torch.device,
    out_dir: Path,
    pi_steps: int = 320,
    rloo_steps: int = 200,
) -> tuple[NoisyAxialPlanner, float]:
    """Train 100% DP-free variable-size `NoisyAxialPlanner` (counterfactual ranking + value + G=8 RLOO)."""
    torch.manual_seed(seed + 100)
    rng = torch.Generator().manual_seed(720000 + seed)
    planner = NoisyAxialPlanner(d_cell=belief_net.d, d_plan=64, ff=128, n_blocks=2).to(device)
    opt = torch.optim.AdamW(planner.parameters(), lr=0.0012, weight_decay=0.01)
    warm = max(1, round(pi_steps * 0.08))

    # Independently sample size in {6, 8, 10, 12}, budget in {3, 4, 5}, and lambda in {0.0, 0.04, 0.12}
    size_pool = [6, 8, 8, 10, 12, 12]
    budget_pool = [3, 4, 4, 5]
    lam_pool = [0.0, 0.0, 0.0, 0.04, 0.12]

    t0 = time.perf_counter()
    # Stage 1: Variable-size VOI-aligned counterfactual paired ranking + value regression (ZERO DP labels)
    for step in range(1, pi_steps + 1):
        u = max(0.0, (step - warm) / max(pi_steps - warm, 1))
        opt.param_groups[0]["lr"] = 0.0012 * min(step / warm, 1.0) * (0.55 + 0.45 * math.cos(math.pi * u))
        nr = size_pool[int(torch.randint(0, len(size_pool), (1,), generator=rng).item())]
        nc = nr
        b_init = budget_pool[int(torch.randint(0, len(budget_pool), (1,), generator=rng).item())]
        lam = lam_pool[int(torch.randint(0, len(lam_pool), (1,), generator=rng).item())]
        nb = 20 if nr <= 8 else (12 if nr == 10 else 8)

        m, cost, eps, n0, n1, budget, lam_t, legal_p, top2, r_est = sample_noisy_counterfactual_batch(
            belief_net, nb, nr, nc, b_init, lam, rng, device, k_mc=4
        )
        with torch.no_grad():
            rl, cl, cells = belief_net.forward_with_cells(m, n0, n1, eps)
            rp, cp = rl.sigmoid(), cl.softmax(dim=-1)

        logits, v_pred = planner(m, n0, n1, eps, cells, rp, cp, cost, budget, lam_t, legal_p)
        q_pair = logits.gather(1, top2)
        diff = r_est[:, 0] - r_est[:, 1]
        # Keep BCE active across ALL lam to anchor absolute logit scale across 6x6..12x12!
        loss_bce = F.binary_cross_entropy_with_logits(q_pair, r_est.clamp(0.0, 1.0))
        has_diff = diff.abs() > 0.005
        if has_diff.any():
            w_d = (diff[has_diff].abs() * float(nc)).clamp(0.25, 4.0)
            loss_rank = (w_d * F.softplus(-diff[has_diff].sign() * (q_pair[has_diff, 0] - q_pair[has_diff, 1]))).mean()
        else:
            loss_rank = logits.new_tensor(0.0)
        # Unbiased value target on VOI-arm (avoids max-of-noisy-MC upward bias!)
        is_voi_row = (torch.arange(nb, device=device) % 2 == 0)
        v_target = torch.where(is_voi_row, r_est[:, 0], r_est.max(dim=1).values).clamp(-0.5, 1.0)
        loss_val = F.smooth_l1_loss(v_pred, v_target)
        # When lam == 0.0, train detached stop_head to stay strictly below the best affordable probe!
        if lam == 0.0:
            best_p_logit = logits[:, :nr].masked_fill(~legal_p, -1e9).max(dim=1).values.detach()
            loss_stop_free = 0.20 * F.softplus(logits[:, nr] - best_p_logit + 2.0).mean()
        else:
            loss_stop_free = logits.new_tensor(0.0)
        loss = loss_bce + 0.75 * loss_rank + 0.75 * loss_val + loss_stop_free

        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(planner.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()

    # Stage 2: End-to-end G=8 RLOO fine-tuning on terminal Bayes-risk reward (independent size/budget/noise!)
    opt_rl = torch.optim.AdamW(planner.parameters(), lr=0.00018, weight_decay=0.01)
    warm_rl = max(1, round(rloo_steps * 0.06))
    for step in range(1, rloo_steps + 1):
        u = max(0.0, (step - warm_rl) / max(rloo_steps - warm_rl, 1))
        opt_rl.param_groups[0]["lr"] = 0.00018 * min(step / warm_rl, 1.0) * (0.55 + 0.45 * math.cos(math.pi * u))
        nr = size_pool[int(torch.randint(0, len(size_pool), (1,), generator=rng).item())]
        nc = nr
        b_init = budget_pool[int(torch.randint(0, len(budget_pool), (1,), generator=rng).item())]
        lam = lam_pool[int(torch.randint(0, len(lam_pool), (1,), generator=rng).item())]
        n_b = 4 if nr <= 10 else 2
        m, cost, eps = sample_noisy_boards(n_b, nr, nc, rng, noise_regime="mixed_regimes", cost_regime="mixed")
        h = torch.randint(nc, (n_b,), generator=rng)
        mg = m.repeat_interleave(8, 0).to(device)
        cg = cost.repeat_interleave(8, 0).to(device)
        eg = eps.repeat_interleave(8, 0).to(device)
        hg = h.repeat_interleave(8, 0).to(device)
        lam_g = torch.full((n_b * 8,), lam, dtype=torch.float32, device=device)

        ret, logp, ent, _ = simulate_noisy_episodes(
            belief_net, planner, mg, cg, eg, hg, b_init, lam_g,
            allow_repeats=True, mode="sample", rng=rng, temperature=0.55,
        )
        # Keep detached value_head calibrated to the final RLOO policy's realized terminal returns (0 extra rollouts!)
        with torch.no_grad():
            z_b = torch.zeros((n_b, nr), dtype=torch.long, device=device)
            rl0, cl0, cells0 = belief_net.forward_with_cells(m.to(device), z_b, z_b, eps.to(device))
            rp0, cp0 = rl0.sigmoid(), cl0.softmax(dim=-1)
        b_v = torch.full((n_b,), b_init, dtype=torch.long, device=device)
        lam_v = torch.full((n_b,), lam, dtype=torch.float32, device=device)
        _, v_root = planner(m.to(device), z_b, z_b, eps.to(device), cells0, rp0, cp0, cost.to(device), b_v, lam_v, cost.to(device) <= b_v[:, None])
        ret_mean_b = ret.view(n_b, 8).mean(dim=1).detach()
        adv = rloo_advantages(ret.view(n_b, 8)).flatten()
        loss = -(adv.detach() * logp).mean() - 0.004 * ent.mean() + 0.40 * F.smooth_l1_loss(v_root, ret_mean_b)
        opt_rl.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(planner.parameters(), 1.0, error_if_nonfinite=True)
        opt_rl.step()

    elapsed = time.perf_counter() - t0
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "arm": "dp_free",
            "seed": seed,
            "params": sum(p.numel() for p in planner.parameters()),
            "model": {k: v.detach().cpu() for k, v in planner.state_dict().items()},
        },
        ckpt_dir / f"noisy_planner_dp_free-seed{seed}.pt",
    )
    planner.eval()
    return planner, elapsed


def train_distilled_8x8_reference(
    belief_net: NoisyAxialBeliefNet,
    seed: int,
    device: torch.device,
    out_dir: Path,
    n_train_boards: int = 96,
    epochs: int = 18,
) -> tuple[NoisyAxialPlanner, float]:
    """Explicitly labeled Expert-Distillation reference trained ONLY on 8x8 Exact Probabilistic DP targets.

    Supervises BOTH root (b=4) and mid-episode reachable DP states (b in {1..4}) so the distillation
    reference is genuinely strong on 8x8, enabling an honest comparison against DP-free training and
    a fair test of zero-shot size transfer to 12x12 / 16x16.
    """
    t0 = time.perf_counter()
    torch.manual_seed(seed + 200)
    rng = torch.Generator().manual_seed(790000 + seed)
    planner = NoisyAxialPlanner(d_cell=belief_net.d, d_plan=64, ff=128, n_blocks=2).to(device)

    samples = []
    for idx_b in range(n_train_boards):
        regime = "fixed_10" if (idx_b % 3 == 0) else ("heterogeneous" if (idx_b % 3 == 1) else "uniform_0_30")
        lam = 0.12 if (idx_b % 5 == 4) else (0.04 if (idx_b % 5 == 3) else 0.0)
        m_b, c_b, e_b = sample_noisy_boards(1, 8, 8, rng, noise_regime=regime, cost_regime="mixed")
        m, c, e = m_b[0], c_b[0], e_b[0]

        dp_res = solve_exact_noisy_dp(
            m, c, e, budget=4, allow_repeats=True, cost_penalty=lam, allow_stop=True, return_policy_table=True
        )
        assert dp_res.policy_table is not None
        # Collect root + up to 6 reachable mid-episode DP states along optimal trajectories
        queue = [(tuple([0] * 8), 4)]
        visited = set(queue)
        added = 0
        while queue and added < 8:
            st, b_cur = queue.pop(0)
            entry = dp_res.policy_table.get((st, b_cur))
            if entry is None or b_cur <= 0:
                continue
            val_st, opt_a = entry
            n1 = torch.tensor([v if v > 0 else 0 for v in st], dtype=torch.long)
            n0 = torch.tensor([-v if v < 0 else 0 for v in st], dtype=torch.long)
            act_lbl = opt_a if opt_a >= 0 else 8
            samples.append((m, c, e, n0, n1, b_cur, lam, act_lbl, val_st))
            added += 1
            if opt_a >= 0:
                nb = b_cur - int(c[opt_a].item())
                if nb > 0:
                    for nxt in (
                        st[:opt_a] + (st[opt_a] + 1,) + st[opt_a + 1 :],
                        st[:opt_a] + (st[opt_a] - 1,) + st[opt_a + 1 :],
                    ):
                        if (nxt, nb) not in visited:
                            visited.add((nxt, nb))
                            queue.append((nxt, nb))

    opt = torch.optim.AdamW(planner.parameters(), lr=0.0015, weight_decay=0.01)
    for ep in range(epochs):
        perm = torch.randperm(len(samples), generator=rng).tolist()
        for i0 in range(0, len(samples), 24):
            batch_s = [samples[j] for j in perm[i0 : i0 + 24]]
            mb = torch.stack([x[0] for x in batch_s]).to(device)
            cb = torch.stack([x[1] for x in batch_s]).to(device)
            eb = torch.stack([x[2] for x in batch_s]).to(device)
            n0b = torch.stack([x[3] for x in batch_s]).to(device)
            n1b = torch.stack([x[4] for x in batch_s]).to(device)
            bb = torch.tensor([x[5] for x in batch_s], dtype=torch.long, device=device)
            lb = torch.tensor([x[6] for x in batch_s], dtype=torch.float32, device=device)
            ab = torch.tensor([x[7] for x in batch_s], dtype=torch.long, device=device)
            vb = torch.tensor([x[8] for x in batch_s], dtype=torch.float32, device=device)

            with torch.no_grad():
                rl, cl, cells = belief_net.forward_with_cells(mb, n0b, n1b, eb)
                rp, cp = rl.sigmoid(), cl.softmax(dim=-1)
            legal_p = cb <= bb[:, None]
            logits, v_pred = planner(mb, n0b, n1b, eb, cells, rp, cp, cb, bb, lb, legal_p)
            legal_all = torch.cat((legal_p, torch.ones((len(batch_s), 1), dtype=torch.bool, device=device)), dim=-1)
            logits_m = logits.masked_fill(~legal_all, -1e9)
            loss = F.cross_entropy(logits_m, ab) + 0.5 * F.smooth_l1_loss(v_pred, vb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(planner.parameters(), 1.0)
            opt.step()

    elapsed = time.perf_counter() - t0
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "arm": "distilled_8x8",
            "seed": seed,
            "n_samples": len(samples),
            "train_sec": round(elapsed, 2),
            "params": sum(p.numel() for p in planner.parameters()),
            "model": {k: v.detach().cpu() for k, v in planner.state_dict().items()},
        },
        ckpt_dir / f"noisy_planner_distilled_8x8-seed{seed}.pt",
    )
    planner.eval()
    return planner, elapsed


def evaluate_exact_classical_prob_search(
    m: torch.Tensor,
    cost: torch.Tensor,
    eps: torch.Tensor,
    budget: int,
    allow_repeats: bool,
    cost_penalty: float,
    rank_mode: str = "voi",
    max_nodes: int = 12,
    max_depth: int = 3,
    branch_k: int = 3,
) -> tuple[float, float, float]:
    """Exact expected `(net_return, mean_nodes, mean_ms)` of classical IG- or VOI-ranked probabilistic search."""
    from src.noisy_envs import _bayesian_step_posterior
    m_rows = m.tolist()
    n_rows, n_cols = len(m_rows), len(m_rows[0])
    costs = [int(c) for c in cost.tolist()]
    eps_list = [float(e) for e in eps.tolist()]
    cache: dict[tuple[tuple[int, ...], tuple[int, ...], int], tuple[int, int, float]] = {}

    def rec(n0_t: tuple[int, ...], n1_t: tuple[int, ...], b: int, p: list[float]) -> tuple[float, float, float]:
        ckey = (n0_t, n1_t, b)
        hit = cache.get(ckey)
        if hit is None:
            dec = prob_lookahead_choose_action(
                m_rows, costs, eps_list, p, list(n0_t), list(n1_t), b,
                allow_repeats=allow_repeats, cost_penalty=cost_penalty, allow_stop=True,
                max_nodes=max_nodes, max_depth=max_depth, branch_k=branch_k,
                rank_mode=rank_mode, root_scores=None,
            )
            hit = (dec.action, dec.nodes_expanded, dec.wall_ms)
            cache[ckey] = hit
        act, nd, ms = hit
        if act < 0:
            return max(p), float(nd), ms
        c = costs[act]
        q1, p1, p0 = _bayesian_step_posterior(p, m_rows[act], eps_list[act])
        nb = b - c
        r1, nd1, ms1 = rec(n0_t, n1_t[:act] + (n1_t[act] + 1,) + n1_t[act + 1 :], nb, p1)
        r0, nd0, ms0 = rec(n0_t[:act] + (n0_t[act] + 1,) + n0_t[act + 1 :], n1_t, nb, p0)
        return q1 * r1 + (1.0 - q1) * r0 - cost_penalty * c, float(nd) + q1 * nd1 + (1.0 - q1) * nd0, ms + q1 * ms1 + (1.0 - q1) * ms0

    z = tuple([0] * n_rows)
    return rec(z, z, budget, [1.0 / n_cols] * n_cols)


@torch.no_grad()
def evaluate_value_head_vs_exact_dp(
    trained_models: list[tuple[int, NoisyAxialBeliefNet, NoisyAxialPlanner, NoisyAxialPlanner]],
    suite_boards: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> list[dict]:
    """Audit trained `planner.value_head` accuracy against Exact Probabilistic DP V*(s) on root + mid-episode states."""
    from src.noisy_search import neural_step_scores

    specs = [
        ("8x8_hetero", 4, 0.0, 24),
        ("8x8_hetero_stop12", 4, 0.12, 24),
        ("12x12_hetero", 4, 0.0, 24),
        ("16x16_zeroshot_hetero", 4, 0.0, 16),
    ]
    rows: list[dict] = []
    for sname, bud, lam, n_sub in specs:
        if sname not in suite_boards:
            continue
        ms, cs, es = suite_boards[sname]
        n_b = min(n_sub, len(ms))
        n_rows = int(ms.size(1))
        # Collect root + reachable mid-episode DP states along optimal trajectories
        states: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, float]] = []
        for i in range(n_b):
            dp = solve_exact_noisy_dp(
                ms[i], cs[i], es[i], budget=bud, allow_repeats=True, cost_penalty=lam, allow_stop=True, return_policy_table=True
            )
            assert dp.policy_table is not None
            queue = [(tuple([0] * n_rows), bud)]
            seen = set(queue)
            added = 0
            while queue and added < 6:
                st, b_cur = queue.pop(0)
                ent = dp.policy_table.get((st, b_cur))
                if ent is None or b_cur <= 0:
                    continue
                v_star, opt_a = ent
                n1 = torch.tensor([v if v > 0 else 0 for v in st], dtype=torch.long)
                n0 = torch.tensor([-v if v < 0 else 0 for v in st], dtype=torch.long)
                states.append((ms[i], cs[i], es[i], n0, n1, b_cur, float(v_star)))
                added += 1
                if opt_a >= 0:
                    nb = b_cur - int(cs[i][opt_a].item())
                    if nb > 0:
                        for nxt in (
                            st[:opt_a] + (st[opt_a] + 1,) + st[opt_a + 1 :],
                            st[:opt_a] + (st[opt_a] - 1,) + st[opt_a + 1 :],
                        ):
                            if (nxt, nb) not in seen:
                                seen.add((nxt, nb))
                                queue.append((nxt, nb))

        y_true = [x[6] for x in states]
        y_mean = statistics.mean(y_true)
        ss_tot = sum((y - y_mean) ** 2 for y in y_true) + 1e-12
        for arm_name, use_dist in [("dp_free", False), ("distilled_8x8", True)]:
            seed_mae, seed_rmse, seed_r, seed_r2, seed_bias = [], [], [], [], []
            for _, bnet, p_free, p_dist in trained_models:
                pln = p_dist if use_dist else p_free
                preds = [
                    neural_step_scores(bnet, pln, m_i, n0_i, n1_i, e_i, c_i, b_i, lam, True, device)[2]
                    for (m_i, c_i, e_i, n0_i, n1_i, b_i, _) in states
                ]
                errs = [p - y for p, y in zip(preds, y_true)]
                mae = sum(abs(e) for e in errs) / len(errs)
                rmse = math.sqrt(sum(e * e for e in errs) / len(errs))
                bias = sum(errs) / len(errs)
                p_mean = statistics.mean(preds)
                cov = sum((p - p_mean) * (y - y_mean) for p, y in zip(preds, y_true))
                den = math.sqrt(sum((p - p_mean) ** 2 for p in preds) * ss_tot) + 1e-12
                r_corr = cov / den
                r2 = 1.0 - sum(e * e for e in errs) / ss_tot
                seed_mae.append(mae); seed_rmse.append(rmse)
                seed_r.append(r_corr); seed_r2.append(r2); seed_bias.append(bias)
            row = {
                "suite": sname,
                "arm": arm_name,
                "n_states": len(states),
                "mae": round(statistics.mean(seed_mae), 5),
                "rmse": round(statistics.mean(seed_rmse), 5),
                "pearson_r": round(statistics.mean(seed_r), 4),
                "r2": round(statistics.mean(seed_r2), 4),
                "mean_bias": round(statistics.mean(seed_bias), 5),
            }
            rows.append(row)
            print(
                f"ValHead {sname:21s} | {arm_name:13s} (N={len(states):3d}) | MAE {row['mae']:.4f} | "
                f"RMSE {row['rmse']:.4f} | r {row['pearson_r']:+.3f} | R^2 {row['r2']:+.3f} | bias {row['mean_bias']:+.4f}",
                flush=True,
            )
    return rows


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
    p.add_argument("--belief-steps", type=int, default=2200)
    p.add_argument("--pi-steps", type=int, default=420)
    p.add_argument("--rloo-steps", type=int, default=240)
    p.add_argument("--n-eval", type=int, default=64)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--reuse-belief", action="store_true", help="Reload saved belief checkpoints if present")
    p.add_argument("--eval-only", action="store_true", help="Reload all saved belief and planner checkpoints without retraining")
    p.add_argument("--skip-b6", action="store_true", help="Skip Stage 4 B6 adaptive sweep when only refreshing B5 board JSON")
    p.add_argument("--out", default="results/phase_b4_b5")
    opt = p.parse_args(argv)

    torch.set_num_threads(opt.threads)
    device = device_for("cpu")
    out_dir = Path(opt.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # STAGE 1 & 2: TRAIN 3 SEEDS OF NOISY BELIEF + DP-FREE & DISTILLED PLANNERS
    # =========================================================================
    belief_rows: list[dict] = []
    trained_models: list[tuple[int, NoisyAxialBeliefNet, NoisyAxialPlanner, NoisyAxialPlanner]] = []

    print("=== STAGE 1 & 2: TRAINING VARIABLE-SIZE NOISY BELIEF & PLANNERS (3 SEEDS) ===", flush=True)
    for seed in opt.seeds:
        ckpt_b = out_dir / "checkpoints" / f"noisy_belief-seed{seed}.pt"
        if (opt.reuse_belief or opt.eval_only) and ckpt_b.exists():
            ckpt_obj = torch.load(ckpt_b, map_location=device, weights_only=False)
            bnet = NoisyAxialBeliefNet(d=64, ff=160, depth=3).to(device)
            bnet.load_state_dict(ckpt_obj["model"])
            bnet.eval().requires_grad_(False)
            saved_sec = float(ckpt_obj.get("train_sec", 0.0))
            brows = []
            for sname, nr, nc, ts, nreg, eseed in [
                ("8x8_fixed10_t2", 8, 8, 2, "fixed_10", 81001),
                ("8x8_hetero_t3", 8, 8, 3, "heterogeneous", 81002),
                ("12x12_unif030_t3", 12, 12, 3, "uniform_0_30", 81003),
                ("16x16_zeroshot_fixed10_t3", 16, 16, 3, "fixed_10", 81004),
            ]:
                ev = evaluate_noisy_belief_suite(bnet, 256, nr, nc, ts, nreg, eseed, device)
                brows.append({"seed": seed, "suite": sname, "train_sec": round(saved_sec, 2), **ev})
            print(f"Reloaded Belief s={seed} (saved {saved_sec:.1f}s) | 8x8-f10 gap {brows[0]['gap_closed']*100:5.1f}% | 16x16 ZS gap {brows[3]['gap_closed']*100:5.1f}%", flush=True)
        else:
            bnet, brows = train_noisy_belief(seed, opt.belief_steps, device, out_dir, aux_weight=0.50)
        belief_rows.extend(brows)
        if opt.eval_only:
            ck_f = torch.load(out_dir / "checkpoints" / f"noisy_planner_dp_free-seed{seed}.pt", map_location=device, weights_only=False)
            dp_free_p = NoisyAxialPlanner(d_cell=bnet.d, d_plan=64, ff=128, n_blocks=2).to(device)
            dp_free_p.load_state_dict(ck_f["model"])
            dp_free_p.eval().requires_grad_(False)
            ck_d = torch.load(out_dir / "checkpoints" / f"noisy_planner_distilled_8x8-seed{seed}.pt", map_location=device, weights_only=False)
            dist_p = NoisyAxialPlanner(d_cell=bnet.d, d_plan=64, ff=128, n_blocks=2).to(device)
            dist_p.load_state_dict(ck_d["model"])
            dist_p.eval().requires_grad_(False)
            print(f"Reloaded Planners s={seed} (eval-only, zero retraining)", flush=True)
        else:
            dp_free_p, t_free = train_dp_free_noisy_planner(bnet, seed, device, out_dir, opt.pi_steps, opt.rloo_steps)
            dist_p, t_dist = train_distilled_8x8_reference(bnet, seed, device, out_dir)
            print(f"Planners s={seed} trained: dp_free {t_free:.1f}s | distilled_8x8 {t_dist:.1f}s", flush=True)
        trained_models.append((seed, bnet, dp_free_p, dist_p))

    if not opt.eval_only:
        write_csv(out_dir / "belief_metrics.csv", belief_rows)

    # =========================================================================
    # STAGE 3: PHASE B5.2 NOISY PLANNING BENCHMARK (EXACT EQUAL-BOARD PARITY + PAIRED CIs!)
    # =========================================================================
    torch.set_num_threads(1)  # Single-threaded for clean latency comparison!
    print("\n=== STAGE 3: PHASE B5.2 NOISY PLANNING BENCHMARK (64 EQUAL BOARDS ON ALL 6 SUITES) ===", flush=True)
    # Every method — including Exact Probabilistic DP — runs on 100% of boards (N=64) in every suite!
    b5_suites = [
        ("8x8_fixed10", 8, 8, 4, "fixed_10", True, 0.0, 910001, 64),
        ("8x8_hetero", 8, 8, 4, "heterogeneous", True, 0.0, 910002, 64),
        ("8x8_hetero_stop", 8, 8, 4, "heterogeneous", True, 0.04, 910003, 64),
        ("8x8_hetero_stop12", 8, 8, 4, "heterogeneous", True, 0.12, 910006, 64),
        ("12x12_hetero", 12, 12, 4, "heterogeneous", True, 0.0, 910004, 64),
        ("16x16_zeroshot_hetero", 16, 16, 4, "heterogeneous", True, 0.0, 910005, 64),
    ]

    b5_rows: list[dict] = []
    b5_raw_boards: dict[str, dict] = {}
    suite_boards: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    for sname, nr, nc, bud, nreg, allow_rep, lam, bseed, suite_n in b5_suites:
        n_eval = min(opt.n_eval, suite_n)
        ms, cs, es = sample_noisy_boards(n_eval, nr, nc, torch.Generator().manual_seed(bseed), nreg, "mixed")
        suite_boards[sname] = (ms, cs, es)
        b_digest = hashlib.sha256(
            json.dumps([ms.tolist(), cs.tolist(), [[round(x, 6) for x in r] for r in es.tolist()]]).encode("utf-8")
        ).hexdigest()[:16]

        # Classical baselines + Exact IG/VOI Search (n=12) + Exact DP on ALL 100% of boards!
        ig_rets, voi_rets, dp_rets, dp_costs, dp_es, dp_ms, dp_states = [], [], [], [], [], [], []
        ig_srch_rets, ig_srch_ms = [], []
        voi_srch_rets, voi_srch_ms = [], []
        for i in range(n_eval):
            ir, _, _, _ = evaluate_exact_noisy_heuristic(ms[i], cs[i], es[i], bud, "ig_greedy", allow_rep, lam, True)
            vr, _, _, _ = evaluate_exact_noisy_heuristic(ms[i], cs[i], es[i], bud, "myopic_voi", allow_rep, lam, True)
            isr, _, isms = evaluate_exact_classical_prob_search(ms[i], cs[i], es[i], bud, allow_rep, lam, rank_mode="ig", max_nodes=12, max_depth=3, branch_k=3)
            vsr, _, vsms = evaluate_exact_classical_prob_search(ms[i], cs[i], es[i], bud, allow_rep, lam, rank_mode="voi", max_nodes=12, max_depth=3, branch_k=3)
            dp = solve_exact_noisy_dp(ms[i], cs[i], es[i], bud, allow_rep, lam, True)
            ig_rets.append(ir); voi_rets.append(vr)
            ig_srch_rets.append(isr); ig_srch_ms.append(isms)
            voi_srch_rets.append(vsr); voi_srch_ms.append(vsms)
            dp_rets.append(dp.expected_return); dp_costs.append(dp.expected_cost)
            dp_es.append(dp.expected_early_stop)
            dp_ms.append(dp.wall_ms); dp_states.append(dp.states_visited)
        assert len(dp_rets) == n_eval, "Exact DP must evaluate 100% of boards in every suite!"

        # Evaluate 3 seeds across ALL pure-neural (0-search) & hybrid neural-analytic search arms on identical boards
        arms_eval = [
            ("learned_ig_0search", None, 0, "neural", "voi", False),
            ("learned_voi_search_n12", None, 12, "learned_voi", "voi", False),
            ("dp_free_0search", "dp_free", 0, "neural", "voi", False),
            ("distilled_8x8_0search", "distilled", 0, "neural", "voi", False),
            ("dp_free_search_n12", "dp_free", 12, "neural", "voi", False),
            ("dp_free_vleaf_search_n12", "dp_free", 12, "neural", "voi", True),
            ("hybrid_neural_voi_search_n12", "dp_free", 12, "hybrid_neural_voi", "voi", False),
        ]
        arm_results = {}
        arm_board_means: dict[str, list[float]] = {}
        arm_per_seed_arrays: dict[str, dict[str, list[float]]] = {}
        for aname, pkind, s_nodes, r_rank, s_rmode, use_vleaf in arms_eval:
            per_seed_board_rets: list[list[float]] = []
            seed_arr_map: dict[str, list[float]] = {}
            seed_rets, seed_costs, seed_reps, seed_es, seed_nds, seed_ms = [], [], [], [], [], []
            max_step_nd_obs = 0
            for seed_id, bnet, p_free, p_dist in trained_models:
                pln = None if pkind is None else (p_free if pkind == "dp_free" else p_dist)
                rets, csts, reps, ess, nds, lms = [], [], [], [], [], []
                for i in range(n_eval):
                    ev = evaluate_noisy_neural_exact_tree(
                        bnet, pln, ms[i], cs[i], es[i], budget=bud, allow_repeats=allow_rep,
                        cost_penalty=lam, allow_stop=True, device=device, use_learned_commit=True,
                        search_max_nodes=s_nodes, search_depth=3, search_branch_k=3,
                        search_rank_mode=s_rmode, root_ranking=r_rank,
                        use_neural_value_leaf=use_vleaf,
                    )
                    step_max = int(ev["max_step_nodes_observed"])
                    assert step_max <= s_nodes, f"{aname} violated per-step cap: {step_max} > {s_nodes}"
                    if step_max > max_step_nd_obs:
                        max_step_nd_obs = step_max
                    rets.append(ev["expected_return"])
                    csts.append(ev["expected_cost"]); reps.append(ev["expected_repeats"])
                    ess.append(ev["early_stop_rate"])
                    nds.append(ev["expected_search_nodes"]); lms.append(ev["expected_latency_ms"])
                per_seed_board_rets.append(rets)
                seed_arr_map[str(seed_id)] = [float(x) for x in rets]
                seed_rets.append(statistics.mean(rets))
                seed_costs.append(statistics.mean(csts))
                seed_reps.append(statistics.mean(reps))
                seed_es.append(statistics.mean(ess))
                seed_nds.append(statistics.mean(nds))
                seed_ms.append(statistics.mean(lms))
            arm_board_means[aname] = [
                statistics.mean(per_seed_board_rets[s][i] for s in range(len(trained_models)))
                for i in range(n_eval)
            ]
            arm_per_seed_arrays[aname] = seed_arr_map
            arm_results[aname] = {
                "ret": statistics.mean(seed_rets),
                "cost": statistics.mean(seed_costs),
                "rep": statistics.mean(seed_reps),
                "es": statistics.mean(seed_es),
                "nodes": statistics.mean(seed_nds),
                "max_step_nodes": max_step_nd_obs,
                "ms": statistics.mean(seed_ms),
            }

        # Paired bootstrap 95% CIs on shared boards (clustered at board level!)
        dpf_vs_voi_m, dpf_vs_voi_lo, dpf_vs_voi_hi = paired_bootstrap_ci(
            [arm_board_means["dp_free_search_n12"][i] - voi_srch_rets[i] for i in range(n_eval)]
        )
        hyb_vs_voi_m, hyb_vs_voi_lo, hyb_vs_voi_hi = paired_bootstrap_ci(
            [arm_board_means["hybrid_neural_voi_search_n12"][i] - voi_srch_rets[i] for i in range(n_eval)]
        )
        dpf_vs_ig_m, dpf_vs_ig_lo, dpf_vs_ig_hi = paired_bootstrap_ci(
            [arm_board_means["dp_free_0search"][i] - ig_rets[i] for i in range(n_eval)]
        )
        vl_vs_voi_m, vl_vs_voi_lo, vl_vs_voi_hi = paired_bootstrap_ci(
            [arm_board_means["dp_free_vleaf_search_n12"][i] - arm_board_means["dp_free_search_n12"][i] for i in range(n_eval)]
        )

        row = {
            "suite": sname,
            "size": f"{nr}x{nc}",
            "budget": bud,
            "lambda": lam,
            "n_boards": n_eval,
            "exact_dp_n_boards": len(dp_rets),
            "per_step_node_cap": 12,
            "exact_ig_ret": round(statistics.mean(ig_rets), 5),
            "exact_voi_ret": round(statistics.mean(voi_rets), 5),
            "exact_ig_search_n12_ret": round(statistics.mean(ig_srch_rets), 5),
            "exact_ig_search_n12_ms": round(statistics.mean(ig_srch_ms), 3),
            "exact_voi_search_n12_ret": round(statistics.mean(voi_srch_rets), 5),
            "exact_voi_search_n12_ms": round(statistics.mean(voi_srch_ms), 3),
            "learned_ig_ret": round(arm_results["learned_ig_0search"]["ret"], 5),
            "learned_voi_search_n12_ret": round(arm_results["learned_voi_search_n12"]["ret"], 5),
            "dp_free_ret": round(arm_results["dp_free_0search"]["ret"], 5),
            "dp_free_cost": round(arm_results["dp_free_0search"]["cost"], 3),
            "dp_free_rep": round(arm_results["dp_free_0search"]["rep"], 3),
            "dp_free_early_stop_rate": round(arm_results["dp_free_0search"]["es"], 4),
            "dp_free_ms": round(arm_results["dp_free_0search"]["ms"], 3),
            "distilled_ret": round(arm_results["distilled_8x8_0search"]["ret"], 5),
            "dp_free_search_n12_ret": round(arm_results["dp_free_search_n12"]["ret"], 5),
            "dp_free_search_n12_ep_nodes": round(arm_results["dp_free_search_n12"]["nodes"], 2),
            "dp_free_search_n12_max_step_nodes": arm_results["dp_free_search_n12"]["max_step_nodes"],
            "dp_free_search_n12_early_stop_rate": round(arm_results["dp_free_search_n12"]["es"], 4),
            "dp_free_search_n12_ms": round(arm_results["dp_free_search_n12"]["ms"], 3),
            "dp_free_vleaf_search_n12_ret": round(arm_results["dp_free_vleaf_search_n12"]["ret"], 5),
            "dp_free_vleaf_search_n12_ms": round(arm_results["dp_free_vleaf_search_n12"]["ms"], 3),
            "hybrid_neural_voi_search_n12_ret": round(arm_results["hybrid_neural_voi_search_n12"]["ret"], 5),
            "hybrid_neural_voi_search_n12_ms": round(arm_results["hybrid_neural_voi_search_n12"]["ms"], 3),
            "exact_dp_ret": round(statistics.mean(dp_rets), 5),
            "exact_dp_cost": round(statistics.mean(dp_costs), 3),
            "exact_dp_early_stop_rate": round(statistics.mean(dp_es), 4),
            "exact_dp_med_ms": round(statistics.median(dp_ms), 3),
            "exact_dp_states": round(statistics.mean(dp_states), 1),
            "ci95_dpfree_vs_ig_pp": f"[{dpf_vs_ig_lo*100:+.2f}, {dpf_vs_ig_hi*100:+.2f}]",
            "ci95_dpfree_srch_vs_voi_srch_pp": f"[{dpf_vs_voi_lo*100:+.2f}, {dpf_vs_voi_hi*100:+.2f}]",
            "ci95_hybrid_vs_voi_srch_pp": f"[{hyb_vs_voi_lo*100:+.2f}, {hyb_vs_voi_hi*100:+.2f}]",
            "ci95_vleaf_vs_voi_leaf_pp": f"[{vl_vs_voi_lo*100:+.2f}, {vl_vs_voi_hi*100:+.2f}]",
        }
        b5_rows.append(row)
        b5_raw_boards[sname] = {
            "boards_sha256": b_digest,
            "seed": bseed,
            "n_boards": n_eval,
            "exact_ig": [float(x) for x in ig_rets],
            "exact_voi": [float(x) for x in voi_rets],
            "exact_ig_search_n12": [float(x) for x in ig_srch_rets],
            "exact_voi_search_n12": [float(x) for x in voi_srch_rets],
            "learned_ig": [float(x) for x in arm_board_means["learned_ig_0search"]],
            "learned_voi_search_n12": [float(x) for x in arm_board_means["learned_voi_search_n12"]],
            "dp_free": [float(x) for x in arm_board_means["dp_free_0search"]],
            "distilled": [float(x) for x in arm_board_means["distilled_8x8_0search"]],
            "dp_free_search_n12": [float(x) for x in arm_board_means["dp_free_search_n12"]],
            "dp_free_vleaf_search_n12": [float(x) for x in arm_board_means["dp_free_vleaf_search_n12"]],
            "hybrid_neural_voi_search_n12": [float(x) for x in arm_board_means["hybrid_neural_voi_search_n12"]],
            "exact_dp": [float(x) for x in dp_rets],
            "per_seed": {
                "learned_ig": arm_per_seed_arrays["learned_ig_0search"],
                "learned_voi_search_n12": arm_per_seed_arrays["learned_voi_search_n12"],
                "dp_free": arm_per_seed_arrays["dp_free_0search"],
                "distilled": arm_per_seed_arrays["distilled_8x8_0search"],
                "dp_free_search_n12": arm_per_seed_arrays["dp_free_search_n12"],
                "dp_free_vleaf_search_n12": arm_per_seed_arrays["dp_free_vleaf_search_n12"],
                "hybrid_neural_voi_search_n12": arm_per_seed_arrays["hybrid_neural_voi_search_n12"],
            },
        }
        print(
            f"{sname:21s} (N={n_eval:2d}) | VOI+S12 {row['exact_voi_search_n12_ret']*100:5.2f}% | "
            f"DP-Free {row['dp_free_ret']*100:5.2f}% (ES {row['dp_free_early_stop_rate']*100:4.1f}%) | "
            f"S12 {row['dp_free_search_n12_ret']*100:5.2f}% | VLeaf+S12 {row['dp_free_vleaf_search_n12_ret']*100:5.2f}% | "
            f"Hyb+S12 {row['hybrid_neural_voi_search_n12_ret']*100:5.2f}% (CI {row['ci95_hybrid_vs_voi_srch_pp']}) | "
            f"DP {row['exact_dp_ret']*100:5.2f}% (c={row['exact_dp_cost']:.2f}, ES {row['exact_dp_early_stop_rate']*100:4.1f}%)",
            flush=True,
        )
    if not opt.eval_only:
        write_csv(out_dir / "b5_planning.csv", b5_rows)
    (out_dir / "b5_board_scores.json").write_text(json.dumps(b5_raw_boards, indent=2), encoding="utf-8")
    if opt.eval_only and opt.skip_b6:
        print(f"Saved full-precision B5 board scores to {out_dir / 'b5_board_scores.json'} (preserved existing CSVs)", flush=True)
        return 0

    print("\n=== STAGE 3B: VALUE-HEAD ACCURACY AUDIT VS. EXACT DP V*(s) ===", flush=True)
    vh_rows = evaluate_value_head_vs_exact_dp(trained_models, suite_boards, device)
    write_csv(out_dir / "value_head_metrics.csv", vh_rows)

    # =========================================================================
    # STAGE 4: PHASE B6 — ADAPTIVE TEST-TIME COMPUTE PARETO BENCHMARK
    # =========================================================================
    print("\n=== STAGE 4: PHASE B6 ADAPTIVE TEST-TIME COMPUTE BENCHMARK (UNIFORM + BINARY + 2-TIER) ===", flush=True)
    b6_rows: list[dict] = []
    for sname in ("8x8_hetero", "12x12_hetero"):
        ms, cs, es = suite_boards[sname]
        n_eval = len(ms)
        # Uniform vs. binary {0,12} logit-margin gating vs. 2-tier {1,12} value-margin gating (strict cap <= 12/step!)
        configs = [
            ("uniform_n0", "uniform", 0, None, 0.99, None),
            ("uniform_n1", "uniform", 1, None, 0.99, None),
            ("uniform_n3", "uniform", 3, None, 0.99, None),
            ("uniform_n6", "uniform", 6, None, 0.99, None),
            ("uniform_n12", "uniform", 12, None, 0.99, None),
            ("adaptive_m0.15_n12", "adaptive_binary", 12, 0.15, 0.70, None),
            ("adaptive_m0.35_n12", "adaptive_binary", 12, 0.35, 0.78, None),
            ("adaptive_m0.65_n12", "adaptive_binary", 12, 0.65, 0.85, None),
            ("adaptive_m1.10_n12", "adaptive_binary", 12, 1.10, 0.92, None),
            ("twotier_v0.005_n12", "adaptive_two_tier", 12, None, 0.99, 0.005),
            ("twotier_v0.015_n12", "adaptive_two_tier", 12, None, 0.99, 0.015),
            ("twotier_v0.030_n12", "adaptive_two_tier", 12, None, 0.99, 0.030),
            ("twotier_v0.060_n12", "adaptive_two_tier", 12, None, 0.99, 0.060),
        ]
        for cname, mode_tag, max_nd, m_thresh, c_thresh, v_margin in configs:
            s_rets, s_nds, s_ms = [], [], []
            max_step_nd = 0
            for _, bnet, p_free, _ in trained_models:
                rets, nds, lms = [], [], []
                for i in range(n_eval):
                    ev = evaluate_noisy_neural_exact_tree(
                        bnet, p_free, ms[i], cs[i], es[i], budget=4, allow_repeats=True,
                        cost_penalty=0.0, allow_stop=True, device=device, use_learned_commit=True,
                        search_max_nodes=max_nd, search_depth=3, search_branch_k=3,
                        search_rank_mode="voi", root_ranking="neural",
                        adaptive_margin_thresh=m_thresh,
                        adaptive_conf_thresh=c_thresh,
                        two_tier_val_margin=v_margin,
                    )
                    st_obs = int(ev["max_step_nodes_observed"])
                    assert st_obs <= max_nd, f"B6 {cname} violated per-step cap: {st_obs} > {max_nd}"
                    if st_obs > max_step_nd:
                        max_step_nd = st_obs
                    rets.append(ev["expected_return"])
                    nds.append(ev["expected_search_nodes"])
                    lms.append(ev["expected_latency_ms"])
                s_rets.append(statistics.mean(rets))
                s_nds.append(statistics.mean(nds))
                s_ms.append(statistics.mean(lms))
            row = {
                "suite": sname,
                "n_boards": n_eval,
                "policy": cname,
                "mode": mode_tag,
                "per_step_node_cap": max_nd,
                "max_step_nodes_observed": max_step_nd,
                "margin_thresh": m_thresh if m_thresh is not None else -1.0,
                "val_margin_thresh": v_margin if v_margin is not None else -1.0,
                "expected_return": round(statistics.mean(s_rets), 5),
                "mean_episode_search_nodes": round(statistics.mean(s_nds), 2),
                "mean_latency_ms": round(statistics.mean(s_ms), 3),
            }
            b6_rows.append(row)
            print(
                f"B6 {sname:12s} | {cname:18s} ({mode_tag:17s}) | return {row['expected_return']*100:5.2f}% | "
                f"ep_nodes {row['mean_episode_search_nodes']:5.2f} (max/step {row['max_step_nodes_observed']:2d}/{max_nd:2d}) | "
                f"latency {row['mean_latency_ms']:5.2f}ms",
                flush=True,
            )
    write_csv(out_dir / "b6_adaptive_compute.csv", b6_rows)

    summary = {
        "seeds": opt.seeds,
        "belief_steps": opt.belief_steps,
        "pi_steps": opt.pi_steps,
        "rloo_steps": opt.rloo_steps,
        "b5_planning": b5_rows,
        "value_head_metrics": vh_rows,
        "b6_adaptive_compute": b6_rows,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved all Phase B4/B5/B6 results to {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
