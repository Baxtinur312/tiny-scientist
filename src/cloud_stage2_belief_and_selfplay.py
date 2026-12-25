"""Stage 2 Cloud GPU Pipeline: Multi-Scale Correlated-Bank Belief Learning, Exact-vs-Learned Gap Check,
Step-0 Lookahead Diagnostic, and 16x16 Learned-Belief Self-Learning with Matched Controls.

Designed to run cleanly on Google Colab (T4/L4/A100 CUDA), Kaggle (T4/P100 CUDA), Apple Silicon (MPS),
or CPU (`--device auto`), with a fast `--smoke` mode (~3s on CPU) for local CI verification.

STRICT SCIENTIFIC & GATE-10 PURITY GUARANTEES:
1. Zero Oracle Leakage in Training:
   - `train_multiscale_corr_belief`, `compute_learned_lookahead_targets_batch`, `train_selflearning_arm`,
     and `train_ordinary_rl_control` NEVER import or call exact-Bayes or exact-DP functions and NEVER
     pass `z_clean`, `true_eps`, or raw `bank_id` integers to any neural network or loss.
   - Only binary simulated probe outcomes `(y_next, h)` and observable history `(m, same_bank, n0, n1,
     cal_eq, cal_neq, cost, rem)` are ever seen by neural models.
2. Exact Architecture Symmetries:
   - `BankLatentValuePolicyNet` uses ONLY `same_bank[r, r'] = (bank[r] == bank[r'])` to construct
     symmetric bank-conditional column contexts from `CorrBankBeliefNet`'s `(cells, rp, cp)`, guaranteeing
     row/column equivariance (`< 1e-5`) and BIT-EXACT (`0.0`) bank-label swap invariance across K={2,3,4}.
3. Brand-New Non-Overlapping Seed Block:
   - Dev64 suites:    `8600001..8600006`
   - Confirm128:      `8610001..8610006` (sealed; evaluated once at final lock)
   - Internal Val32:  `8620001..8620004` (used ONLY for soft-step gating inside self-learning)
   - Model seeds:     `4101, 4102, 4103` (zero overlap with spent seeds `11..143`, `2001..2016`, `3001..3324`)
4. Unbiased Variance-Reduced Evaluation:
   - Uses Rao-Blackwellized Common Random Numbers (RB-CRN) in CPU `float64`: every comparator rolls out
     on identical `(board, z_clean, h, flip_table)` trajectories and is scored analytically by exact
     `P_true(h = h_hat | n0, n1)` (unbiased by the Law of Iterated Expectations, compatible with MPS & CUDA).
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
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from src.corr_unknown import (
    BANKGRID_EPS,
    BANKGRID_PS,
    EPS_HI,
    EPS_LO,
    CorrBankBeliefNet,
    SymmetricBankMixin,
    _corr_boards_digest,
    _fmt_ci,
    exact_corr_posterior_batch,
    fit_corr_frozen_probe,
    sample_corr_bank_boards,
    sample_corr_belief_batch,
    seed_level_paired_t_ci,
)
from src.envs import device_for, sync_device
from src.models import TransformerBlock
from src.noisy_envs import expected_calibration_error
from src.train_planner import rloo_advantages
from src.unknown_noise import one_row_bayes_trust_batch, paired_bootstrap_ci, roc_auc_binary, write_csv
from src.verify_paired_results import crossed_seed_board_bootstrap_ci

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "results" / "stage2_cloud"
DEFAULT_SEEDS = (4101, 4102, 4103)


@dataclass(frozen=True)
class Stage2Suite:
    name: str
    size: int
    n_banks: int
    budget: int
    cost_regime: str
    k_cal_single: int
    cost_coupled: bool
    seed: int
    n_boards: int
    eval_mc: int


DEV64_SUITES: tuple[Stage2Suite, ...] = (
    Stage2Suite("8x8_bank2_cold_b5", 8, 2, 5, "uniform", 0, False, 8600001, 64, 32),
    Stage2Suite("12x12_bank2_cal1_b4", 12, 2, 4, "mixed", 2, False, 8600002, 64, 32),
    Stage2Suite("12x12_bank2_cold_b6", 12, 2, 6, "uniform", 0, False, 8600003, 64, 32),
    Stage2Suite("16x16_bank2_cold_b8", 16, 2, 8, "uniform", 0, False, 8600004, 64, 32),
    Stage2Suite("16x16_bank4_cold_b10", 16, 4, 10, "uniform", 0, False, 8600005, 64, 32),
    Stage2Suite("32x32_bank4_cold_b10", 32, 4, 10, "uniform", 0, False, 8600006, 32, 16),
)

CONFIRM128_SUITES: tuple[Stage2Suite, ...] = (
    Stage2Suite("8x8_bank2_cold_b5", 8, 2, 5, "uniform", 0, False, 8610001, 128, 32),
    Stage2Suite("12x12_bank2_cal1_b4", 12, 2, 4, "mixed", 2, False, 8610002, 128, 32),
    Stage2Suite("12x12_bank2_cold_b6", 12, 2, 6, "uniform", 0, False, 8610003, 128, 32),
    Stage2Suite("16x16_bank2_cold_b8", 16, 2, 8, "uniform", 0, False, 8610004, 128, 32),
    Stage2Suite("16x16_bank4_cold_b10", 16, 4, 10, "uniform", 0, False, 8610005, 128, 32),
    Stage2Suite("32x32_bank4_cold_b10", 32, 4, 10, "uniform", 0, False, 8610006, 64, 16),
)

VAL_GATE_SUITES: tuple[Stage2Suite, ...] = (
    Stage2Suite("8x8_bank2_cold_b5", 8, 2, 5, "uniform", 0, False, 8620001, 32, 16),
    Stage2Suite("12x12_bank2_cal1_b4", 12, 2, 4, "mixed", 2, False, 8620002, 32, 16),
    Stage2Suite("16x16_bank2_cold_b8", 16, 2, 8, "uniform", 0, False, 8620003, 32, 16),
    Stage2Suite("16x16_bank4_cold_b10", 16, 4, 10, "uniform", 0, False, 8620004, 32, 16),
)

SMOKE_SUITES: tuple[Stage2Suite, ...] = (
    Stage2Suite("8x8_bank2_cold_b5", 8, 2, 3, "uniform", 0, False, 8600001, 2, 2),
    Stage2Suite("12x12_bank2_cal1_b4", 12, 2, 2, "mixed", 2, False, 8600002, 2, 2),
    Stage2Suite("16x16_bank2_cold_b8", 16, 2, 2, "uniform", 0, False, 8600004, 2, 2),
    Stage2Suite("16x16_bank4_cold_b10", 16, 4, 2, "uniform", 0, False, 8600005, 2, 2),
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. Symmetric Bank-Latent Value & Policy Network (Zero z-labels, Exact K-Swap Invariance)
# ---------------------------------------------------------------------------
class BankLatentValuePolicyNet(nn.Module):
    """Bridges `CorrBankBeliefNet`'s `(cells, rp, cp)` to multi-bank value/policy planning.

    Addresses the missing joint `(bank, column)` belief interface WITHOUT any hidden-`z` supervision:
    constructs symmetric bank-conditional cell & column summaries using ONLY `same_bank[r, r'] = (bank[r] == bank[r'])`.
    Guarantees:
      - Row-permutation equivariance (`< 1e-5`)
      - Column-permutation equivariance (`< 1e-5`)
      - Bit-exact (`0.0`) bank-label permutation invariance for ANY number of banks K >= 2
      - Size-agnostic execution across 8x8, 12x12, 16x16, and 32x32 boards.
    """

    def __init__(self, d_cell: int = 64, d_plan: int = 64, ff: int = 128, n_blocks: int = 2):
        super().__init__()
        self.d_cell = d_cell
        self.d_plan = d_plan
        # Input per cell: cells (D), same-bank cell mean (D), other-bank cell mean (D), + 8 scalar cell features
        self.cell_proj = nn.Linear(3 * d_cell + 8, d_plan)
        self.blocks = nn.ModuleList([TransformerBlock(d_plan, ff, axial=True) for _ in range(n_blocks)])
        self.bank_mix = nn.ModuleList([SymmetricBankMixin(d_plan) for _ in range(n_blocks)])
        self.norm = nn.LayerNorm(d_plan)
        # Row policy / Q-ranking head (row_emb + col-weighted row_emb + bank-mean row_emb + 12 scalar features)
        self.row_head = nn.Sequential(
            nn.Linear(3 * d_plan + 12, d_plan),
            nn.GELU(),
            nn.Linear(d_plan, 1),
        )
        # Value head predicts logit for V(s) in (0, 1): global mean + global max + bank-dispersion + 6 scalars
        self.val_head = nn.Sequential(
            nn.Linear(3 * d_plan + 6, d_plan),
            nn.GELU(),
            nn.Linear(d_plan, 1),
        )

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
        d_c = cells.shape[-1]
        mf = m.float()
        cp = col_prob.clamp_min(1e-7)
        rp = row_prob.clamp(1e-5, 1.0 - 1e-5)

        # Symmetric bank relation masks (ZERO raw bank_id integers!)
        same = (bank[:, :, None] == bank[:, None, :]).float()  # (B, R, R)
        diff = 1.0 - same
        w_same_incl = same / same.sum(dim=-1, keepdim=True).clamp_min(1.0)
        w_diff = diff / diff.sum(dim=-1, keepdim=True).clamp_min(1.0)

        # Bank-conditional column embeddings (latent joint bank-x-column context from CorrBankBeliefNet!)
        c_flat = cells.reshape(b, r, c * d_c)
        bank_cells = torch.bmm(w_same_incl, c_flat).reshape(b, r, c, d_c)
        other_cells = torch.bmm(w_diff, c_flat).reshape(b, r, c, d_c)

        # Row-level observable & posterior-derived statistics (all size/bank-equivariant)
        mu_r = (mf * cp.unsqueeze(1)).sum(dim=-1)
        sharp_r = ((2.0 * rp - 1.0).abs() / (2.0 * mu_r - 1.0).abs().clamp_min(0.15)).clamp(0.0, 1.2)
        h_rp = -(rp * rp.log() + (1.0 - rp) * (1.0 - rp).log()) / math.log(2.0)
        h_cost = h_rp / cost.float().clamp_min(1.0)
        obs_tot = (n0 + n1).float()
        contra = ((n0 > 0) & (n1 > 0)).float()
        # Bank-level pooled observation & contradiction counts (size-normalized)
        bank_obs = torch.bmm(w_same_incl, obs_tot.unsqueeze(-1)).squeeze(-1) / 4.0
        bank_contra = torch.bmm(w_same_incl, contra.unsqueeze(-1)).squeeze(-1)
        bank_sharp = torch.bmm(w_same_incl, sharp_r.unsqueeze(-1)).squeeze(-1)

        post_ent = -(cp * cp.log()).sum(dim=-1) / math.log(max(c, 2))
        max_cp = cp.max(dim=-1).values
        bud_norm = budget.float() / 10.0
        cost_norm = cost.float() / 2.0
        # Estimated effective bank fraction (size_of_row_bank / R) -> 1/K, invariant to bank-label swaps!
        inv_k_row = same.sum(dim=-1) / float(max(r, 1))
        inv_k_mean = inv_k_row.mean(dim=-1)

        cell_aug = torch.cat(
            (
                cells,
                bank_cells,
                other_cells,
                mf.unsqueeze(-1),
                cp.unsqueeze(1).expand(b, r, c).unsqueeze(-1),
                rp.unsqueeze(-1).expand(b, r, c).unsqueeze(-1),
                sharp_r.unsqueeze(-1).expand(b, r, c).unsqueeze(-1),
                bank_sharp.unsqueeze(-1).expand(b, r, c).unsqueeze(-1),
                cost_norm.unsqueeze(-1).expand(b, r, c).unsqueeze(-1),
                bud_norm[:, None, None, None].expand(b, r, c, 1),
                inv_k_row.unsqueeze(-1).expand(b, r, c).unsqueeze(-1),
            ),
            dim=-1,
        )
        x = self.cell_proj(cell_aug)
        for blk, bmix in zip(self.blocks, self.bank_mix):
            x = blk(x)
            x = bmix(x, bank)
        x = self.norm(x)

        row_emb = x.mean(dim=2)  # (B, R, Dp)
        row_cp_emb = (x * cp[:, None, :, None]).sum(dim=2)  # Posterior-weighted column summary per row
        bank_row_emb = torch.bmm(w_same_incl, row_emb)

        row_feats = torch.stack(
            (
                h_rp,
                h_cost,
                sharp_r,
                bank_sharp,
                cost_norm,
                obs_tot / 4.0,
                contra,
                bank_obs,
                bank_contra,
                (cal_eq.float() - cal_neq.float()) / 4.0,
                legal.float(),
                bud_norm[:, None].expand(b, r),
            ),
            dim=-1,
        )
        act_logits = self.row_head(torch.cat((row_emb, row_cp_emb, bank_row_emb, row_feats), dim=-1)).squeeze(-1)

        g_mean = x.mean(dim=(1, 2))
        g_max = row_emb.max(dim=1).values
        g_bank_disp = (bank_row_emb - g_mean.unsqueeze(1)).abs().mean(dim=1)
        g_ctx = torch.stack(
            (
                max_cp,
                post_ent,
                bud_norm,
                1.0 / float(max(c, 1)) * torch.ones_like(max_cp),
                inv_k_mean,
                bank_sharp.max(dim=-1).values - bank_sharp.min(dim=-1).values,
            ),
            dim=-1,
        )
        val_logit = self.val_head(torch.cat((g_mean, g_max, g_bank_disp, g_ctx), dim=-1)).squeeze(-1)
        val = torch.sigmoid(val_logit)
        return act_logits, val


# ---------------------------------------------------------------------------
# 2. Vectorized Exact BankGrid & Exact Joint Posterior Helpers (Evaluation & Comparators)
# ---------------------------------------------------------------------------
_BG_EPS_T = torch.tensor(BANKGRID_EPS, dtype=torch.float64)
_BG_LOG_E = torch.log(_BG_EPS_T)
_BG_LOG_1ME = torch.log(1.0 - _BG_EPS_T)
_BG_PS_T = torch.tensor(BANKGRID_PS, dtype=torch.float64)
_BG_LOG_PS = torch.log(_BG_PS_T)
_BG_LOG_1MPS = torch.log(1.0 - _BG_PS_T)


def vectorized_bankgrid_posterior_batch(
    m: torch.Tensor,
    bank: torch.Tensor,
    n0: torch.Tensor,
    n1: torch.Tensor,
    cal_eq: torch.Tensor,
    cal_neq: torch.Tensor,
    n_banks: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact 25-point BankGrid posterior `(col_post [B, C], log_evidence [B])` in CPU float64 for ANY K >= 2.

    Matches `evaluate_bankgrid_on_corr` in `src/corr_unknown.py` to < 1e-12 while running 50x-200x faster
    on batched 12x12, 16x16, and 32x32 boards.
    """
    m_d = m.to(device="cpu", dtype=torch.float64)
    n0_d = n0.to(device="cpu", dtype=torch.float64)
    n1_d = n1.to(device="cpu", dtype=torch.float64)
    ce_d = cal_eq.to(device="cpu", dtype=torch.float64)
    cn_d = cal_neq.to(device="cpu", dtype=torch.float64)
    bk_l = bank.to(device="cpu", dtype=torch.long)

    bm = F.one_hot(bk_l, num_classes=n_banks).to(torch.float64)  # (B, R, K)
    # Calibration counts per bank: (B, K)
    ceq_bk = torch.einsum("brk,br->bk", bm, ce_d)
    cneq_bk = torch.einsum("brk,br->bk", bm, cn_d)
    cal_log_w = ceq_bk.unsqueeze(-1) * _BG_LOG_PS + cneq_bk.unsqueeze(-1) * _BG_LOG_1MPS  # (B, K, 25)

    # Match/mismatch counts per bank and candidate column: (B, K, C)
    v_rc = m_d * n1_d.unsqueeze(-1) + (1.0 - m_d) * n0_d.unsqueeze(-1)
    w_rc = m_d * n0_d.unsqueeze(-1) + (1.0 - m_d) * n1_d.unsqueeze(-1)
    v_bkc = torch.einsum("brk,brc->bkc", bm, v_rc)
    w_bkc = torch.einsum("brk,brc->bkc", bm, w_rc)

    # Log-likelihood per (b, k, c, g): (B, K, C, 25)
    ll = cal_log_w.unsqueeze(2) + w_bkc.unsqueeze(-1) * _BG_LOG_E + v_bkc.unsqueeze(-1) * _BG_LOG_1ME
    log_marg_bkc = torch.logsumexp(ll, dim=-1) - math.log(25.0)  # (B, K, C)
    log_unnorm = log_marg_bkc.sum(dim=1)  # (B, C)
    log_ev = torch.logsumexp(log_unnorm, dim=-1)  # (B,)
    col_post = torch.softmax(log_unnorm, dim=-1)  # (B, C)
    return col_post, log_ev


def vectorized_bankgrid_1step_choose(
    m: torch.Tensor,
    cost: torch.Tensor,
    bank: torch.Tensor,
    n0: torch.Tensor,
    n1: torch.Tensor,
    cal_eq: torch.Tensor,
    cal_neq: torch.Tensor,
    budget: torch.Tensor,
    n_banks: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched exact BankGrid 1-step VOI+EIG_tie action selector for arbitrary K >= 2 and board size."""
    b, r, c = m.shape
    cur_p, _ = vectorized_bankgrid_posterior_batch(m, bank, n0, n1, cal_eq, cal_neq, n_banks)
    cur_max = cur_p.max(dim=-1).values
    h_cur = -(cur_p.clamp_min(1e-12) * cur_p.clamp_min(1e-12).log()).sum(dim=-1) / math.log(2.0)

    # Build all (B, R) children for y=1 and y=0 simultaneously
    eye = torch.eye(r, dtype=torch.long).unsqueeze(0).expand(b, -1, -1)  # (B, R, R)
    n1_cand = (n1.cpu().unsqueeze(1) + eye).reshape(b * r, r)
    n0_keep = n0.cpu().unsqueeze(1).expand(b, r, r).reshape(b * r, r)
    n0_cand = (n0.cpu().unsqueeze(1) + eye).reshape(b * r, r)
    n1_keep = n1.cpu().unsqueeze(1).expand(b, r, r).reshape(b * r, r)

    m_rep = m.cpu().unsqueeze(1).expand(b, r, r, c).reshape(b * r, r, c)
    bk_rep = bank.cpu().unsqueeze(1).expand(b, r, r).reshape(b * r, r)
    ce_rep = cal_eq.cpu().unsqueeze(1).expand(b, r, r).reshape(b * r, r)
    cn_rep = cal_neq.cpu().unsqueeze(1).expand(b, r, r).reshape(b * r, r)

    p1, le1 = vectorized_bankgrid_posterior_batch(m_rep, bk_rep, n0_keep, n1_cand, ce_rep, cn_rep, n_banks)
    p0, le0 = vectorized_bankgrid_posterior_batch(m_rep, bk_rep, n0_cand, n1_keep, ce_rep, cn_rep, n_banks)
    p1 = p1.reshape(b, r, c)
    p0 = p0.reshape(b, r, c)
    le1 = le1.reshape(b, r)
    le0 = le0.reshape(b, r)

    q1 = torch.sigmoid(le1 - le0).clamp(1e-9, 1.0 - 1e-9)
    q0 = 1.0 - q1
    c_f = cost.cpu().to(torch.float64).clamp_min(1.0)
    voi = (q1 * p1.max(dim=-1).values + q0 * p0.max(dim=-1).values - cur_max.unsqueeze(1)) / c_f
    h1 = -(p1.clamp_min(1e-12) * p1.clamp_min(1e-12).log()).sum(dim=-1) / math.log(2.0)
    h0 = -(p0.clamp_min(1e-12) * p0.clamp_min(1e-12).log()).sum(dim=-1) / math.log(2.0)
    eig = (h_cur.unsqueeze(1) - (q1 * h1 + q0 * h0)) / c_f

    legal = cost.cpu() <= budget.cpu().unsqueeze(1)
    # Lexicographic VOI (rounded 1e-6) then EIG tie-break
    score = torch.round(voi * 1e6) * 1e-6 + 1e-4 * eig
    score = score.masked_fill(~legal, -1e18)
    act = score.argmax(dim=-1)
    return act, cur_p


def vectorized_bankgrid_2step_choose(
    m: torch.Tensor,
    cost: torch.Tensor,
    bank: torch.Tensor,
    n0: torch.Tensor,
    n1: torch.Tensor,
    cal_eq: torch.Tensor,
    cal_neq: torch.Tensor,
    budget: torch.Tensor,
    n_banks: int,
    branch_k: int = 3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched exact 25-pt BankGrid depth-2 search (root top-k -> full 1-step leaf value) for ANY K >= 2."""
    b, r, c = m.shape
    m_c, co_c, bk_c = m.cpu(), cost.cpu(), bank.cpu()
    n0_c, n1_c, ce_c, cn_c, bud_c = n0.cpu(), n1.cpu(), cal_eq.cpu(), cal_neq.cpu(), budget.cpu()

    cur_p, _ = vectorized_bankgrid_posterior_batch(m_c, bk_c, n0_c, n1_c, ce_c, cn_c, n_banks)
    cur_max = cur_p.max(dim=-1).values
    h_cur = -(cur_p.clamp_min(1e-12) * cur_p.clamp_min(1e-12).log()).sum(dim=-1) / math.log(2.0)

    eye = torch.eye(r, dtype=torch.long).unsqueeze(0).expand(b, -1, -1)
    n1_1 = (n1_c.unsqueeze(1) + eye).reshape(b * r, r)
    n0_1 = n0_c.unsqueeze(1).expand(b, r, r).reshape(b * r, r)
    n0_0 = (n0_c.unsqueeze(1) + eye).reshape(b * r, r)
    n1_0 = n1_c.unsqueeze(1).expand(b, r, r).reshape(b * r, r)
    m_r = m_c.unsqueeze(1).expand(b, r, r, c).reshape(b * r, r, c)
    bk_r = bk_c.unsqueeze(1).expand(b, r, r).reshape(b * r, r)
    ce_r = ce_c.unsqueeze(1).expand(b, r, r).reshape(b * r, r)
    cn_r = cn_c.unsqueeze(1).expand(b, r, r).reshape(b * r, r)

    p1, le1 = vectorized_bankgrid_posterior_batch(m_r, bk_r, n0_1, n1_1, ce_r, cn_r, n_banks)
    p0, le0 = vectorized_bankgrid_posterior_batch(m_r, bk_r, n0_0, n1_0, ce_r, cn_r, n_banks)
    p1 = p1.reshape(b, r, c)
    p0 = p0.reshape(b, r, c)
    q1 = torch.sigmoid(le1.reshape(b, r) - le0.reshape(b, r)).clamp(1e-9, 1.0 - 1e-9)
    q0 = 1.0 - q1

    c_f = co_c.to(torch.float64).clamp_min(1.0)
    voi = (q1 * p1.max(dim=-1).values + q0 * p0.max(dim=-1).values - cur_max.unsqueeze(1)) / c_f
    h1 = -(p1.clamp_min(1e-12) * p1.clamp_min(1e-12).log()).sum(dim=-1) / math.log(2.0)
    h0 = -(p0.clamp_min(1e-12) * p0.clamp_min(1e-12).log()).sum(dim=-1) / math.log(2.0)
    eig = (h_cur.unsqueeze(1) - (q1 * h1 + q0 * h0)) / c_f
    legal = co_c <= bud_c.unsqueeze(1)
    rank_sc = (torch.round(voi * 1e6) * 1e-6 + 1e-4 * eig).masked_fill(~legal, -1e18)

    k_eff = min(branch_k, r)
    top_idx = rank_sc.topk(k_eff, dim=-1).indices  # (B, K_eff)
    top_leg = legal.gather(1, top_idx)
    top_cost = co_c.gather(1, top_idx)
    top_q1 = q1.gather(1, top_idx)
    top_rem = (bud_c.unsqueeze(1) - top_cost).clamp_min(0)  # (B, K_eff)

    # Expand both y=1 and y=0 outcomes for the top-k root actions and compute 1-step best child value
    oh = F.one_hot(top_idx, num_classes=r).long()  # (B, K_eff, R)
    d1_n0 = torch.cat((n0_c.unsqueeze(1).expand(b, k_eff, r), n0_c.unsqueeze(1) + oh), dim=1).reshape(b * 2 * k_eff, r)
    d1_n1 = torch.cat((n1_c.unsqueeze(1) + oh, n1_c.unsqueeze(1).expand(b, k_eff, r)), dim=1).reshape(b * 2 * k_eff, r)
    d1_rem = torch.cat((top_rem, top_rem), dim=1).reshape(b * 2 * k_eff)
    d1_m = m_c.unsqueeze(1).expand(b, 2 * k_eff, r, c).reshape(b * 2 * k_eff, r, c)
    d1_co = co_c.unsqueeze(1).expand(b, 2 * k_eff, r).reshape(b * 2 * k_eff, r)
    d1_bk = bk_c.unsqueeze(1).expand(b, 2 * k_eff, r).reshape(b * 2 * k_eff, r)
    d1_ce = ce_c.unsqueeze(1).expand(b, 2 * k_eff, r).reshape(b * 2 * k_eff, r)
    d1_cn = cn_c.unsqueeze(1).expand(b, 2 * k_eff, r).reshape(b * 2 * k_eff, r)

    d1_p, _ = vectorized_bankgrid_posterior_batch(d1_m, d1_bk, d1_n0, d1_n1, d1_ce, d1_cn, n_banks)
    d1_stop = d1_p.max(dim=-1).values
    d1_leg = d1_co <= d1_rem.unsqueeze(1)
    has_d2 = d1_leg.any(dim=-1)

    d1_val = d1_stop.clone()
    if bool(has_d2.any().item()):
        act_m = has_d2.nonzero(as_tuple=False).flatten()
        na = int(act_m.numel())
        eye_a = torch.eye(r, dtype=torch.long).unsqueeze(0).expand(na, -1, -1)
        a_n0 = d1_n0[act_m]
        a_n1 = d1_n1[act_m]
        a_m = d1_m[act_m].unsqueeze(1).expand(na, r, r, c).reshape(na * r, r, c)
        a_bk = d1_bk[act_m].unsqueeze(1).expand(na, r, r).reshape(na * r, r)
        a_ce = d1_ce[act_m].unsqueeze(1).expand(na, r, r).reshape(na * r, r)
        a_cn = d1_cn[act_m].unsqueeze(1).expand(na, r, r).reshape(na * r, r)
        p2_1, l2_1 = vectorized_bankgrid_posterior_batch(
            a_m, a_bk, a_n0.unsqueeze(1).expand(na, r, r).reshape(na * r, r),
            (a_n1.unsqueeze(1) + eye_a).reshape(na * r, r), a_ce, a_cn, n_banks,
        )
        p2_0, l2_0 = vectorized_bankgrid_posterior_batch(
            a_m, a_bk, (a_n0.unsqueeze(1) + eye_a).reshape(na * r, r),
            a_n1.unsqueeze(1).expand(na, r, r).reshape(na * r, r), a_ce, a_cn, n_banks,
        )
        q2_1 = torch.sigmoid(l2_1.reshape(na, r) - l2_0.reshape(na, r)).clamp(1e-9, 1.0 - 1e-9)
        ev2 = q2_1 * p2_1.reshape(na, r, c).max(dim=-1).values + (1.0 - q2_1) * p2_0.reshape(na, r, c).max(dim=-1).values
        ev2 = ev2.masked_fill(~d1_leg[act_m], -1.0)
        d1_val[act_m] = torch.maximum(d1_stop[act_m], ev2.max(dim=-1).values)

    d1_val = d1_val.reshape(b, 2, k_eff)
    ev_top = top_q1 * d1_val[:, 0, :] + (1.0 - top_q1) * d1_val[:, 1, :]
    top_eig = eig.gather(1, top_idx)
    top_sc = (torch.round(ev_top * 1e6) * 1e-6 + 1e-4 * top_eig).masked_fill(~top_leg, -1e18)
    best_k = top_sc.argmax(dim=-1, keepdim=True)
    act = top_idx.gather(1, best_k).squeeze(1)
    return act, cur_p


def vectorized_exact_1step_choose(
    m: torch.Tensor,
    cost: torch.Tensor,
    bank: torch.Tensor,
    n0: torch.Tensor,
    n1: torch.Tensor,
    cal_eq: torch.Tensor,
    cal_neq: torch.Tensor,
    budget: torch.Tensor,
    n_banks: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched Exact Joint Correlated Bayes 1-step VOI+EIG_tie action selector (EVAL ONLY!)."""
    b, r, c = m.shape
    cur_p, cur_rp, _ = exact_corr_posterior_batch(m.cpu(), bank.cpu(), n0.cpu(), n1.cpu(), cal_eq.cpu(), cal_neq.cpu(), n_banks)
    cur_max = cur_p.max(dim=-1).values
    h_cur = -(cur_p.clamp_min(1e-12) * cur_p.clamp_min(1e-12).log()).sum(dim=-1) / math.log(2.0)

    eye = torch.eye(r, dtype=torch.long).unsqueeze(0).expand(b, -1, -1)
    n1_cand = (n1.cpu().unsqueeze(1) + eye).reshape(b * r, r)
    n0_keep = n0.cpu().unsqueeze(1).expand(b, r, r).reshape(b * r, r)
    n0_cand = (n0.cpu().unsqueeze(1) + eye).reshape(b * r, r)
    n1_keep = n1.cpu().unsqueeze(1).expand(b, r, r).reshape(b * r, r)

    m_rep = m.cpu().unsqueeze(1).expand(b, r, r, c).reshape(b * r, r, c)
    bk_rep = bank.cpu().unsqueeze(1).expand(b, r, r).reshape(b * r, r)
    ce_rep = cal_eq.cpu().unsqueeze(1).expand(b, r, r).reshape(b * r, r)
    cn_rep = cal_neq.cpu().unsqueeze(1).expand(b, r, r).reshape(b * r, r)

    p1, _, _ = exact_corr_posterior_batch(m_rep, bk_rep, n0_keep, n1_cand, ce_rep, cn_rep, n_banks)
    p0, _, _ = exact_corr_posterior_batch(m_rep, bk_rep, n0_cand, n1_keep, ce_rep, cn_rep, n_banks)
    p1 = p1.reshape(b, r, c)
    p0 = p0.reshape(b, r, c)
    q1 = cur_rp.clamp(1e-6, 1.0 - 1e-6)
    q0 = 1.0 - q1

    c_f = cost.cpu().float().clamp_min(1.0)
    voi = (q1 * p1.max(dim=-1).values + q0 * p0.max(dim=-1).values - cur_max.unsqueeze(1)) / c_f
    h1 = -(p1.clamp_min(1e-12) * p1.clamp_min(1e-12).log()).sum(dim=-1) / math.log(2.0)
    h0 = -(p0.clamp_min(1e-12) * p0.clamp_min(1e-12).log()).sum(dim=-1) / math.log(2.0)
    eig = (h_cur.unsqueeze(1) - (q1 * h1 + q0 * h0)) / c_f

    legal = cost.cpu() <= budget.cpu().unsqueeze(1)
    score = torch.round(voi * 1e5) * 1e-5 + 1e-4 * eig
    score = score.masked_fill(~legal, -1e18)
    act = score.argmax(dim=-1)
    return act, cur_p


def fit_two_bank_moments_multiscale(seed: int, steps: int = 1200) -> dict[str, float]:
    """Fit 2-bank empirical-Bayes moments `(lo, hi, rho)` strictly from observable `(y_next, h)` examples (K=2 only)."""
    rng = torch.Generator().manual_seed(865000 + seed)
    specs = [(8, "uniform", 0, False), (12, "mixed", 2, False), (16, "uniform", 0, False)]
    sz = 0
    total = 0.0
    within = 0.0
    between = 0.0
    for step in range(1, steps + 1):
        nr, reg, kc, cc = specs[step % len(specs)]
        t_obs = int(torch.randint(0, 8, (1,), generator=rng).item())
        nb = 16
        m, _, bank, _, _, _, _, y_next, h, _ = sample_corr_belief_batch(nb, nr, nr, t_obs, kc, rng, reg, 2, cc)
        err = y_next.ne(m[torch.arange(nb), :, h]).double()
        c0 = (err * (bank == 0)).sum(1)
        c1 = err.sum(1) - c0
        k = nr // 2
        total += float(err.mean(1).sum().item())
        within += float(((c0 * (c0 - 1) + c1 * (c1 - 1)) / (2.0 * k * (k - 1))).sum().item())
        between += float((c0 * c1 / (k * k)).sum().item())
        sz += nb
    mu = total / sz
    d2 = max(0.0, within / sz - mu * mu)
    rho = min(1.0, max(-1.0, (between / sz - mu * mu) / max(d2, 1e-12)))
    return {
        "seed": seed,
        "n_examples": sz,
        "lo": max(1e-4, mu - math.sqrt(d2)),
        "hi": min(0.499, mu + math.sqrt(d2)),
        "rho": rho,
    }


def vectorized_fitted_joint_posterior_batch(
    m: torch.Tensor,
    bank: torch.Tensor,
    n0: torch.Tensor,
    n1: torch.Tensor,
    cal_eq: torch.Tensor,
    cal_neq: torch.Tensor,
    fit_lo: float,
    fit_hi: float,
    rho: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched 2-bank Fitted Joint posterior `(col_post [B, C], log_evidence [B])` in CPU float64 (K=2 only)."""
    m_d = m.to(device="cpu", dtype=torch.float64)
    n0_d = n0.to(device="cpu", dtype=torch.float64)
    n1_d = n1.to(device="cpu", dtype=torch.float64)
    ce_d = cal_eq.to(device="cpu", dtype=torch.float64)
    cn_d = cal_neq.to(device="cpu", dtype=torch.float64)
    bm = F.one_hot(bank.to(device="cpu", dtype=torch.long), num_classes=2).to(torch.float64)

    rates = torch.tensor([fit_lo, fit_hi], dtype=torch.float64)
    log_e = torch.log(rates)
    log_1me = torch.log(1.0 - rates)
    ps = rates * rates + (1.0 - rates) * (1.0 - rates)
    log_ps = torch.log(ps)
    log_1mps = torch.log(1.0 - ps)

    ceq_bk = torch.einsum("brk,br->bk", bm, ce_d)
    cneq_bk = torch.einsum("brk,br->bk", bm, cn_d)
    cal_ll = ceq_bk.unsqueeze(-1) * log_ps + cneq_bk.unsqueeze(-1) * log_1mps  # (B, 2, 2)

    v_rc = m_d * n1_d.unsqueeze(-1) + (1.0 - m_d) * n0_d.unsqueeze(-1)
    w_rc = m_d * n0_d.unsqueeze(-1) + (1.0 - m_d) * n1_d.unsqueeze(-1)
    v_bkc = torch.einsum("brk,brc->bkc", bm, v_rc)
    w_bkc = torch.einsum("brk,brc->bkc", bm, w_rc)

    # ll[b, k, c, rate_idx]
    ll = cal_ll.unsqueeze(2) + w_bkc.unsqueeze(-1) * log_e + v_bkc.unsqueeze(-1) * log_1me
    # Four joint bank-rate pairs: (0,0), (1,1) weight (1+rho)/4; (0,1), (1,0) weight (1-rho)/4
    w_same = max(1e-12, 0.25 * (1.0 + rho))
    w_diff = max(1e-12, 0.25 * (1.0 - rho))
    l00 = ll[:, 0, :, 0] + ll[:, 1, :, 0] + math.log(w_same)
    l11 = ll[:, 0, :, 1] + ll[:, 1, :, 1] + math.log(w_same)
    l01 = ll[:, 0, :, 0] + ll[:, 1, :, 1] + math.log(w_diff)
    l10 = ll[:, 0, :, 1] + ll[:, 1, :, 0] + math.log(w_diff)
    log_unnorm = torch.logsumexp(torch.stack((l00, l11, l01, l10), dim=-1), dim=-1)  # (B, C)
    log_ev = torch.logsumexp(log_unnorm, dim=-1)
    col_post = torch.softmax(log_unnorm, dim=-1)
    return col_post, log_ev


def vectorized_fitted_joint_1step_choose(
    m: torch.Tensor,
    cost: torch.Tensor,
    bank: torch.Tensor,
    n0: torch.Tensor,
    n1: torch.Tensor,
    cal_eq: torch.Tensor,
    cal_neq: torch.Tensor,
    budget: torch.Tensor,
    fit_lo: float,
    fit_hi: float,
    rho: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched 2-bank Fitted Joint 1-step VOI+EIG_tie action selector."""
    b, r, c = m.shape
    cur_p, _ = vectorized_fitted_joint_posterior_batch(m, bank, n0, n1, cal_eq, cal_neq, fit_lo, fit_hi, rho)
    cur_max = cur_p.max(dim=-1).values
    h_cur = -(cur_p.clamp_min(1e-12) * cur_p.clamp_min(1e-12).log()).sum(dim=-1) / math.log(2.0)

    eye = torch.eye(r, dtype=torch.long).unsqueeze(0).expand(b, -1, -1)
    n1_cand = (n1.cpu().unsqueeze(1) + eye).reshape(b * r, r)
    n0_keep = n0.cpu().unsqueeze(1).expand(b, r, r).reshape(b * r, r)
    n0_cand = (n0.cpu().unsqueeze(1) + eye).reshape(b * r, r)
    n1_keep = n1.cpu().unsqueeze(1).expand(b, r, r).reshape(b * r, r)

    m_rep = m.cpu().unsqueeze(1).expand(b, r, r, c).reshape(b * r, r, c)
    bk_rep = bank.cpu().unsqueeze(1).expand(b, r, r).reshape(b * r, r)
    ce_rep = cal_eq.cpu().unsqueeze(1).expand(b, r, r).reshape(b * r, r)
    cn_rep = cal_neq.cpu().unsqueeze(1).expand(b, r, r).reshape(b * r, r)

    p1, le1 = vectorized_fitted_joint_posterior_batch(m_rep, bk_rep, n0_keep, n1_cand, ce_rep, cn_rep, fit_lo, fit_hi, rho)
    p0, le0 = vectorized_fitted_joint_posterior_batch(m_rep, bk_rep, n0_cand, n1_keep, ce_rep, cn_rep, fit_lo, fit_hi, rho)
    p1 = p1.reshape(b, r, c)
    p0 = p0.reshape(b, r, c)
    q1 = torch.sigmoid(le1.reshape(b, r) - le0.reshape(b, r)).clamp(1e-9, 1.0 - 1e-9)
    q0 = 1.0 - q1

    c_f = cost.cpu().to(torch.float64).clamp_min(1.0)
    voi = (q1 * p1.max(dim=-1).values + q0 * p0.max(dim=-1).values - cur_max.unsqueeze(1)) / c_f
    h1 = -(p1.clamp_min(1e-12) * p1.clamp_min(1e-12).log()).sum(dim=-1) / math.log(2.0)
    h0 = -(p0.clamp_min(1e-12) * p0.clamp_min(1e-12).log()).sum(dim=-1) / math.log(2.0)
    eig = (h_cur.unsqueeze(1) - (q1 * h1 + q0 * h0)) / c_f

    legal = cost.cpu() <= budget.cpu().unsqueeze(1)
    score = torch.round(voi * 1e6) * 1e-6 + 1e-4 * eig
    score = score.masked_fill(~legal, -1e18)
    return score.argmax(dim=-1), cur_p


# ---------------------------------------------------------------------------
# 3. PURE Learned-Belief Lookahead Engine (ZERO Exact Bayes / ZERO DP / GPU-Batched!)
# ---------------------------------------------------------------------------
@torch.no_grad()
def learned_belief_1step_choose_batch(
    bnet: CorrBankBeliefNet,
    m: torch.Tensor,
    cost: torch.Tensor,
    bank: torch.Tensor,
    n0: torch.Tensor,
    n1: torch.Tensor,
    cal_eq: torch.Tensor,
    cal_neq: torch.Tensor,
    budget: torch.Tensor,
    chunk_size: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GPU-batched 1-step VOI+EIG_tie selector using ONLY frozen `CorrBankBeliefNet` (0 exact Bayes, 0 DP!)."""
    device = m.device
    b, r, c = m.shape
    rl_cur, cl_cur = bnet(m, bank, n0, n1, cal_eq, cal_neq, cost)
    rp_cur = rl_cur.sigmoid().clamp(1e-5, 1.0 - 1e-5)
    cp_cur = cl_cur.softmax(dim=-1)
    cur_max = cp_cur.max(dim=-1).values
    h_cur = -(cp_cur.clamp_min(1e-7) * cp_cur.clamp_min(1e-7).log()).sum(dim=-1) / math.log(2.0)

    eye = torch.eye(r, dtype=torch.long, device=device).unsqueeze(0).expand(b, -1, -1)
    n1_1 = (n1.unsqueeze(1) + eye).reshape(b * r, r)
    n0_1 = n0.unsqueeze(1).expand(b, r, r).reshape(b * r, r)
    n0_0 = (n0.unsqueeze(1) + eye).reshape(b * r, r)
    n1_0 = n1.unsqueeze(1).expand(b, r, r).reshape(b * r, r)

    m_rep = m.unsqueeze(1).expand(b, r, r, c).reshape(b * r, r, c)
    bk_rep = bank.unsqueeze(1).expand(b, r, r).reshape(b * r, r)
    ce_rep = cal_eq.unsqueeze(1).expand(b, r, r).reshape(b * r, r)
    cn_rep = cal_neq.unsqueeze(1).expand(b, r, r).reshape(b * r, r)
    co_rep = cost.unsqueeze(1).expand(b, r, r).reshape(b * r, r)

    all_n0 = torch.cat((n0_1, n0_0), dim=0)
    all_n1 = torch.cat((n1_1, n1_0), dim=0)
    all_m = torch.cat((m_rep, m_rep), dim=0)
    all_bk = torch.cat((bk_rep, bk_rep), dim=0)
    all_ce = torch.cat((ce_rep, ce_rep), dim=0)
    all_cn = torch.cat((cn_rep, cn_rep), dim=0)
    all_co = torch.cat((co_rep, co_rep), dim=0)

    cp_list = []
    tot = all_n0.shape[0]
    for s in range(0, tot, chunk_size):
        e = min(s + chunk_size, tot)
        _, cl_ch = bnet(all_m[s:e], all_bk[s:e], all_n0[s:e], all_n1[s:e], all_ce[s:e], all_cn[s:e], all_co[s:e])
        cp_list.append(cl_ch.softmax(dim=-1))
    cp_all = torch.cat(cp_list, dim=0)
    cp1 = cp_all[: b * r].reshape(b, r, c)
    cp0 = cp_all[b * r :].reshape(b, r, c)

    q1 = rp_cur
    q0 = 1.0 - q1
    c_f = cost.float().clamp_min(1.0)
    voi = (q1 * cp1.max(dim=-1).values + q0 * cp0.max(dim=-1).values - cur_max.unsqueeze(1)) / c_f
    h1 = -(cp1.clamp_min(1e-7) * cp1.clamp_min(1e-7).log()).sum(dim=-1) / math.log(2.0)
    h0 = -(cp0.clamp_min(1e-7) * cp0.clamp_min(1e-7).log()).sum(dim=-1) / math.log(2.0)
    eig = (h_cur.unsqueeze(1) - (q1 * h1 + q0 * h0)) / c_f

    legal = cost <= budget.unsqueeze(1)
    score = torch.round(voi * 1e5) * 1e-5 + 1e-4 * eig
    score = score.masked_fill(~legal, -1e9)
    return score.argmax(dim=-1), cp_cur


@torch.no_grad()
def compute_learned_lookahead_targets_batch(
    bnet: CorrBankBeliefNet,
    teacher_net: BankLatentValuePolicyNet,
    m: torch.Tensor,
    cost: torch.Tensor,
    bank: torch.Tensor,
    n0: torch.Tensor,
    n1: torch.Tensor,
    cal_eq: torch.Tensor,
    cal_neq: torch.Tensor,
    budget: torch.Tensor,
    lookahead_depth: int = 1,
    depth2_k: int = 4,
    chunk_size: int = 512,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """GPU-batched 100% pure learned-belief 1-step or 2-step Bellman lookahead targets!

    Returns `(q_actions [B, R], v_target [B], legal [B, R])`.
    NEVER calls exact Bayes or exact DP — uses ONLY `CorrBankBeliefNet` + `teacher_net`.
    """
    device = m.device
    b, r, c = m.shape
    legal = cost <= budget.unsqueeze(1)
    rl_cur, cl_cur = bnet(m, bank, n0, n1, cal_eq, cal_neq, cost)
    rp_cur = rl_cur.sigmoid().clamp(1e-5, 1.0 - 1e-5)
    cp_cur = cl_cur.softmax(dim=-1)
    stop_v = cp_cur.max(dim=-1).values  # (B,)

    def eval_bnet_and_teacher(
        mm: torch.Tensor, bk: torch.Tensor, a0: torch.Tensor, a1: torch.Tensor,
        ce: torch.Tensor, cn: torch.Tensor, co: torch.Tensor, bd: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        n_tot = mm.shape[0]
        rps, cps, lgs, vs = [], [], [], []
        for s in range(0, n_tot, chunk_size):
            e = min(s + chunk_size, n_tot)
            rl_c, cl_c, cells_c, _ = bnet.forward_with_cells(
                mm[s:e], bk[s:e], a0[s:e], a1[s:e], ce[s:e], cn[s:e], co[s:e]
            )
            rp_c = rl_c.sigmoid().clamp(1e-5, 1.0 - 1e-5)
            cp_c = cl_c.softmax(dim=-1)
            lg_mask = co[s:e] <= bd[s:e].unsqueeze(1)
            act_l, v_c = teacher_net(
                mm[s:e], bk[s:e], a0[s:e], a1[s:e], ce[s:e], cn[s:e],
                cells_c, rp_c, cp_c, co[s:e], bd[s:e], lg_mask,
            )
            stop_c = cp_c.max(dim=-1).values
            has_leg = lg_mask.any(dim=-1)
            # Terminal states have exact value = stop_c; non-terminal states bounded in [stop_c, 1.0]
            v_eff = torch.where(has_leg, torch.maximum(stop_c, v_c.clamp(0.0, 1.0)), stop_c)
            rps.append(rp_c)
            cps.append(cp_c)
            lgs.append(act_l.masked_fill(~lg_mask, -1e9))
            vs.append(v_eff)
        return torch.cat(rps, 0), torch.cat(cps, 0), torch.cat(lgs, 0), torch.cat(vs, 0)

    # Depth-1 children for all (B, R) actions x {y=1, y=0}
    eye = torch.eye(r, dtype=torch.long, device=device).unsqueeze(0).expand(b, -1, -1)
    n1_1 = (n1.unsqueeze(1) + eye).reshape(b * r, r)
    n0_1 = n0.unsqueeze(1).expand(b, r, r).reshape(b * r, r)
    n0_0 = (n0.unsqueeze(1) + eye).reshape(b * r, r)
    n1_0 = n1.unsqueeze(1).expand(b, r, r).reshape(b * r, r)
    rem1 = (budget.unsqueeze(1) - cost).clamp_min(0).reshape(b * r)

    m_rep = m.unsqueeze(1).expand(b, r, r, c).reshape(b * r, r, c)
    bk_rep = bank.unsqueeze(1).expand(b, r, r).reshape(b * r, r)
    ce_rep = cal_eq.unsqueeze(1).expand(b, r, r).reshape(b * r, r)
    cn_rep = cal_neq.unsqueeze(1).expand(b, r, r).reshape(b * r, r)
    co_rep = cost.unsqueeze(1).expand(b, r, r).reshape(b * r, r)

    d1_m = torch.cat((m_rep, m_rep), dim=0)
    d1_bk = torch.cat((bk_rep, bk_rep), dim=0)
    d1_n0 = torch.cat((n0_1, n0_0), dim=0)
    d1_n1 = torch.cat((n1_1, n1_0), dim=0)
    d1_ce = torch.cat((ce_rep, ce_rep), dim=0)
    d1_cn = torch.cat((cn_rep, cn_rep), dim=0)
    d1_co = torch.cat((co_rep, co_rep), dim=0)
    d1_rem = torch.cat((rem1, rem1), dim=0)

    d1_rp, d1_cp, d1_logits, d1_v = eval_bnet_and_teacher(d1_m, d1_bk, d1_n0, d1_n1, d1_ce, d1_cn, d1_co, d1_rem)

    if lookahead_depth >= 2:
        # 2-step pruned lookahead: expand top-k teacher actions at each non-terminal depth-1 child!
        n_d1 = d1_m.shape[0]
        k_eff = min(depth2_k, r)
        d1_leg = d1_co <= d1_rem.unsqueeze(1)
        has_d2 = d1_leg.any(dim=-1)
        if has_d2.any():
            act_idx = d1_logits.topk(k_eff, dim=-1).indices  # (N_d1, k_eff)
            act_leg = d1_leg.gather(1, act_idx)  # (N_d1, k_eff)
            act_cost = d1_co.gather(1, act_idx)  # (N_d1, k_eff)
            act_q1 = d1_rp.gather(1, act_idx)    # (N_d1, k_eff)
            oh = F.one_hot(act_idx, num_classes=r).long()  # (N_d1, k_eff, R)

            d2_n1_1 = (d1_n1.unsqueeze(1) + oh).reshape(n_d1 * k_eff, r)
            d2_n0_1 = d1_n0.unsqueeze(1).expand(n_d1, k_eff, r).reshape(n_d1 * k_eff, r)
            d2_n0_0 = (d1_n0.unsqueeze(1) + oh).reshape(n_d1 * k_eff, r)
            d2_n1_0 = d1_n1.unsqueeze(1).expand(n_d1, k_eff, r).reshape(n_d1 * k_eff, r)
            d2_rem_half = (d1_rem.unsqueeze(1) - act_cost).clamp_min(0).reshape(n_d1 * k_eff)

            d2_m_h = d1_m.unsqueeze(1).expand(n_d1, k_eff, r, c).reshape(n_d1 * k_eff, r, c)
            d2_bk_h = d1_bk.unsqueeze(1).expand(n_d1, k_eff, r).reshape(n_d1 * k_eff, r)
            d2_ce_h = d1_ce.unsqueeze(1).expand(n_d1, k_eff, r).reshape(n_d1 * k_eff, r)
            d2_cn_h = d1_cn.unsqueeze(1).expand(n_d1, k_eff, r).reshape(n_d1 * k_eff, r)
            d2_co_h = d1_co.unsqueeze(1).expand(n_d1, k_eff, r).reshape(n_d1 * k_eff, r)

            _, _, _, d2_v_all = eval_bnet_and_teacher(
                torch.cat((d2_m_h, d2_m_h), 0),
                torch.cat((d2_bk_h, d2_bk_h), 0),
                torch.cat((d2_n0_1, d2_n0_0), 0),
                torch.cat((d2_n1_1, d2_n1_0), 0),
                torch.cat((d2_ce_h, d2_ce_h), 0),
                torch.cat((d2_cn_h, d2_cn_h), 0),
                torch.cat((d2_co_h, d2_co_h), 0),
                torch.cat((d2_rem_half, d2_rem_half), 0),
            )
            v2_1 = d2_v_all[: n_d1 * k_eff].reshape(n_d1, k_eff)
            v2_0 = d2_v_all[n_d1 * k_eff :].reshape(n_d1, k_eff)
            q2_ev = act_q1 * v2_1 + (1.0 - act_q1) * v2_0
            q2_ev = q2_ev.masked_fill(~act_leg, -1.0)
            d1_stop = d1_cp.max(dim=-1).values
            d1_v = torch.where(has_d2, torch.maximum(d1_stop, q2_ev.max(dim=-1).values), d1_stop)

    v1 = d1_v[: b * r].reshape(b, r)
    v0 = d1_v[b * r :].reshape(b, r)
    q_actions = rp_cur * v1 + (1.0 - rp_cur) * v0
    q_actions = q_actions.masked_fill(~legal, -1.0)
    best_q = q_actions.max(dim=-1).values
    v_target = torch.where(legal.any(dim=-1), torch.maximum(stop_v, best_q), stop_v).clamp(0.0, 1.0)
    return q_actions, v_target, legal


# ---------------------------------------------------------------------------
# 4. Part 1: Multi-Scale CorrBankBeliefNet Training (8x8, 12x12, 16x16; K={2,3,4})
# ---------------------------------------------------------------------------
def train_multiscale_corr_belief(
    seed: int,
    steps: int,
    device: torch.device,
    out_dir: Path,
) -> tuple[CorrBankBeliefNet, nn.Linear, dict[str, Any]]:
    """Train zero-input-eps multi-scale `CorrBankBeliefNet` on binary outcomes ONLY (0 exact Bayes, 0 z-labels!)."""
    torch.manual_seed(seed + 1000)
    rng = torch.Generator().manual_seed(866000 + seed)
    net = CorrBankBeliefNet(d=64, ff=160, depth=3).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0012, weight_decay=0.01)
    warm = max(1, round(steps * 0.06))

    # Multi-scale curriculum covering 8x8, 12x12, and 16x16 across K in {2, 3, 4} banks and deeper budgets!
    specs = [
        (8, 2, "uniform", 0, False, 6, 24),
        (8, 2, "mixed", 2, False, 6, 24),
        (8, 2, "mixed", 2, True, 6, 24),
        (12, 2, "mixed", 2, False, 7, 20),
        (12, 2, "uniform", 0, False, 7, 20),
        (12, 3, "uniform", 0, False, 7, 20),
        (16, 2, "uniform", 0, False, 9, 16),
        (16, 4, "uniform", 0, False, 11, 16),
    ]

    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        u = max(0.0, (step - warm) / max(steps - warm, 1))
        opt.param_groups[0]["lr"] = 0.0012 * min(step / warm, 1.0) * (0.55 + 0.45 * math.cos(math.pi * u))
        nr, nbk, creg, kc, t_max, batch = (
            specs[step % len(specs)][0],
            specs[step % len(specs)][1],
            specs[step % len(specs)][2],
            specs[step % len(specs)][3],
            specs[step % len(specs)][5],
            specs[step % len(specs)][6],
        )
        cc = specs[step % len(specs)][4]
        t_obs = int(torch.randint(0, t_max, (1,), generator=rng).item())
        m, cost, bank, n0, n1, ce, cn, y_next, h, _ = sample_corr_belief_batch(
            batch, nr, nr, t_obs, kc, rng, cost_regime=creg, n_banks=nbk, cost_coupled=cc
        )
        rl, cl = net(
            m.to(device), bank.to(device), n0.to(device), n1.to(device),
            ce.to(device), cn.to(device), cost.to(device),
        )
        # PURE outcome-only supervision (ZERO z_clean, ZERO eps, ZERO exact Bayes!)
        loss = F.binary_cross_entropy_with_logits(rl, y_next.to(device)) + 0.50 * F.cross_entropy(cl, h.to(device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    sync_device(device)
    elapsed = time.perf_counter() - t0
    net.eval().requires_grad_(False)

    probe = fit_corr_frozen_probe(net, seed, device)

    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ck_path = ckpt_dir / f"corr_belief_multiscale-seed{seed}.pt"
    torch.save(
        {
            "seed": seed,
            "steps": steps,
            "train_sec": round(elapsed, 2),
            "device_trained": str(device),
            "pytorch_version": str(torch.__version__),
            "params": sum(p.numel() for p in net.parameters()),
            "model": {k: v.detach().cpu() for k, v in net.state_dict().items()},
            "probe": {k: v.detach().cpu() for k, v in probe.state_dict().items()},
        },
        ck_path,
    )
    info = {
        "seed": seed,
        "steps": steps,
        "train_sec": round(elapsed, 2),
        "ckpt": str(ck_path.relative_to(ROOT)) if ck_path.is_relative_to(ROOT) else str(ck_path),
        "sha256": _sha256_file(ck_path),
    }
    print(f"[Part 1] MultiScale CorrBelief seed={seed} finished {steps} steps in {elapsed:.1f}s on {device}", flush=True)
    return net, probe, info


# ---------------------------------------------------------------------------
# 5. Rao-Blackwellized Common-Random-Number (RB-CRN) Batched Evaluator
# ---------------------------------------------------------------------------
def build_suite_crn_bundle(suite: Stage2Suite) -> dict[str, Any]:
    """Generate deterministic boards + paired latent worlds `(z_clean, h, flips)` shared by ALL methods.

    When `k_cal_single > 0`, samples `z_mc` from the EXACT conditional calibration posterior `P(z | cal_eq, cal_neq)`
    so Rao-Blackwellized expected accuracy is 100% mathematically unbiased on calibrated suites too!
    """
    rng_b = torch.Generator().manual_seed(suite.seed)
    m, cost, bank, _, _, ce, cn = sample_corr_bank_boards(
        suite.n_boards, suite.size, suite.size, rng_b,
        cost_regime=suite.cost_regime, n_banks=suite.n_banks,
        k_cal_single=suite.k_cal_single, cost_coupled=suite.cost_coupled,
    )
    digest = _corr_boards_digest(m, cost, bank, ce, cn)
    rng_w = torch.Generator().manual_seed(suite.seed + 500000)
    n, m_ep = suite.n_boards, suite.eval_mc
    if suite.k_cal_single > 0:
        p_same_lo = (1.0 - EPS_LO) ** 2 + EPS_LO ** 2
        p_same_hi = (1.0 - EPS_HI) ** 2 + EPS_HI ** 2
        lps_lo, lpd_lo = math.log(p_same_lo), math.log(1.0 - p_same_lo)
        lps_hi, lpd_hi = math.log(p_same_hi), math.log(1.0 - p_same_hi)
        log_z = torch.zeros((n, suite.n_banks), dtype=torch.float64)
        for z in range(suite.n_banks):
            isc = (bank == z).double()
            log_z[:, z] = (
                isc * (ce.double() * lps_lo + cn.double() * lpd_lo)
                + (1.0 - isc) * (ce.double() * lps_hi + cn.double() * lpd_hi)
            ).sum(dim=1)
        z_probs = torch.softmax(log_z, dim=-1).float()
        z_mc = torch.multinomial(z_probs, m_ep, replacement=True, generator=rng_w)
    else:
        z_mc = torch.randint(0, suite.n_banks, (n, m_ep), generator=rng_w, dtype=torch.long)
    h_mc = torch.randint(0, suite.size, (n, m_ep), generator=rng_w, dtype=torch.long)
    u_flips = torch.rand((n, m_ep, suite.budget), generator=rng_w, dtype=torch.float32)
    return {
        "suite": suite,
        "digest": digest,
        "m": m,
        "cost": cost,
        "bank": bank,
        "cal_eq": ce,
        "cal_neq": cn,
        "z_mc": z_mc,
        "h_mc": h_mc,
        "u_flips": u_flips,
    }


@torch.no_grad()
def evaluate_neural_sim_accuracy_oracle_free(
    bundle: dict[str, Any],
    bnet: CorrBankBeliefNet,
    pnet: BankLatentValuePolicyNet,
    device: torch.device,
    eval_chunk: int = 256,
) -> float:
    """100% Oracle-Free simulated accuracy for internal self-learning validation gates (0 exact Bayes, 0 DP!)."""
    suite: Stage2Suite = bundle["suite"]
    n, m_ep = suite.n_boards, suite.eval_mc
    nr, nc, bud = suite.size, suite.size, suite.budget
    total_ep = n * m_ep

    m_all = bundle["m"].unsqueeze(1).expand(n, m_ep, nr, nc).reshape(total_ep, nr, nc)
    cost_all = bundle["cost"].unsqueeze(1).expand(n, m_ep, nr).reshape(total_ep, nr)
    bank_all = bundle["bank"].unsqueeze(1).expand(n, m_ep, nr).reshape(total_ep, nr)
    ce_all = bundle["cal_eq"].unsqueeze(1).expand(n, m_ep, nr).reshape(total_ep, nr)
    cn_all = bundle["cal_neq"].unsqueeze(1).expand(n, m_ep, nr).reshape(total_ep, nr)
    z_all = bundle["z_mc"].reshape(total_ep)
    h_all = bundle["h_mc"].reshape(total_ep)
    u_all = bundle["u_flips"].reshape(total_ep, bud)
    true_eps_all = torch.where(
        bank_all == z_all.unsqueeze(1),
        torch.full((total_ep, nr), EPS_LO, dtype=torch.float32),
        torch.full((total_ep, nr), EPS_HI, dtype=torch.float32),
    )

    hits = 0.0
    for s in range(0, total_ep, eval_chunk):
        e = min(s + eval_chunk, total_ep)
        bs = e - s
        m_c = m_all[s:e].to(device)
        co_c = cost_all[s:e].to(device)
        bk_c = bank_all[s:e].to(device)
        ce_c = ce_all[s:e].to(device)
        cn_c = cn_all[s:e].to(device)
        n0_c = torch.zeros((bs, nr), dtype=torch.long, device=device)
        n1_c = torch.zeros((bs, nr), dtype=torch.long, device=device)
        rem_c = torch.full((bs,), bud, dtype=torch.long, device=device)
        h_c = h_all[s:e]
        eps_c = true_eps_all[s:e]
        u_c = u_all[s:e]
        idx_cpu = torch.arange(bs)
        idx_dev = torch.arange(bs, device=device)

        for step_i in range(bud):
            leg_c = co_c <= rem_c.unsqueeze(1)
            live = leg_c.any(dim=-1)
            if not bool(live.any().item()):
                break
            rl, cl, cells, _ = bnet.forward_with_cells(m_c, bk_c, n0_c, n1_c, ce_c, cn_c, co_c)
            lg, _ = pnet(m_c, bk_c, n0_c, n1_c, ce_c, cn_c, cells, rl.sigmoid(), cl.softmax(-1), co_c, rem_c, leg_c)
            act = lg.masked_fill(~leg_c, -1e9).argmax(dim=-1)
            act_cpu = act.cpu()
            tb = m_all[s:e][idx_cpu, act_cpu, h_c].float()
            fl = (u_c[:, step_i] < eps_c[idx_cpu, act_cpu]).float()
            ob = ((tb + fl) % 2.0 > 0.5).to(device)
            n1_c[idx_dev, act] += (live & ob).long()
            n0_c[idx_dev, act] += (live & (~ob)).long()
            rem_c = rem_c - co_c[idx_dev, act] * live.long()

        _, cl_f = bnet(m_c, bk_c, n0_c, n1_c, ce_c, cn_c, co_c)
        pred_h = cl_f.argmax(dim=-1).cpu()
        hits += float((pred_h == h_c).float().sum().item())
    return hits / float(total_ep)


@torch.no_grad()
def evaluate_policy_rb_crn(
    bundle: dict[str, Any],
    policy_kind: str,
    device: torch.device,
    bnet: CorrBankBeliefNet | None = None,
    pnet: BankLatentValuePolicyNet | None = None,
    lookahead_depth: int = 0,
    depth2_k: int = 4,
    fit_params: dict[str, float] | None = None,
    eval_chunk: int = 256,
) -> dict[str, Any]:
    """Evaluate any policy via unbiased Rao-Blackwellized Common Random Numbers (RB-CRN).

    Supported `policy_kind`:
      - `neural_0search`:      `bnet` + `pnet` argmax logits (0 search)
      - `neural_lookahead`:    `bnet` + `pnet` with `lookahead_depth` in {1, 2}
      - `lb_1step`:            `bnet` 1-step VOI+EIG_tie (0 exact Bayes)
      - `exact_1step`:         Exact Joint Correlated Bayes 1-step VOI+EIG_tie
      - `bankgrid_0search`:    Vectorized 25-pt BankGrid 1-step VOI+EIG_tie (any K)
      - `fitted_joint_0search`: Vectorized 2-bank Fitted Joint 1-step VOI+EIG_tie (K=2)
    """
    suite: Stage2Suite = bundle["suite"]
    n, m_ep = suite.n_boards, suite.eval_mc
    nr, nc, nbk, bud = suite.size, suite.size, suite.n_banks, suite.budget
    total_ep = n * m_ep

    m_all = bundle["m"].unsqueeze(1).expand(n, m_ep, nr, nc).reshape(total_ep, nr, nc)
    cost_all = bundle["cost"].unsqueeze(1).expand(n, m_ep, nr).reshape(total_ep, nr)
    bank_all = bundle["bank"].unsqueeze(1).expand(n, m_ep, nr).reshape(total_ep, nr)
    ce_all = bundle["cal_eq"].unsqueeze(1).expand(n, m_ep, nr).reshape(total_ep, nr)
    cn_all = bundle["cal_neq"].unsqueeze(1).expand(n, m_ep, nr).reshape(total_ep, nr)
    z_all = bundle["z_mc"].reshape(total_ep)
    h_all = bundle["h_mc"].reshape(total_ep)
    u_all = bundle["u_flips"].reshape(total_ep, bud)

    is_clean_all = bank_all == z_all.unsqueeze(1)
    true_eps_all = torch.where(
        is_clean_all,
        torch.full((total_ep, nr), EPS_LO, dtype=torch.float32),
        torch.full((total_ep, nr), EPS_HI, dtype=torch.float32),
    )

    use_gpu = policy_kind in ("neural_0search", "neural_lookahead", "lb_1step")
    run_dev = device if use_gpu else torch.device("cpu")
    ch_sz = eval_chunk if use_gpu else min(64, eval_chunk)
    if policy_kind == "neural_lookahead" and lookahead_depth >= 2:
        ch_sz = min(32, eval_chunk)
    elif policy_kind in ("neural_lookahead", "lb_1step"):
        ch_sz = min(64, eval_chunk)

    ep_rb_scores = torch.zeros(total_ep, dtype=torch.float64)
    ep_term_tv = torch.zeros(total_ep, dtype=torch.float64)
    step_repeat_cnt = 0
    step_total_cnt = 0

    t0 = time.perf_counter()
    for s in range(0, total_ep, ch_sz):
        e = min(s + ch_sz, total_ep)
        bs = e - s
        m_c = m_all[s:e].to(run_dev)
        co_c = cost_all[s:e].to(run_dev)
        bk_c = bank_all[s:e].to(run_dev)
        ce_c = ce_all[s:e].to(run_dev)
        cn_c = cn_all[s:e].to(run_dev)
        n0_c = torch.zeros((bs, nr), dtype=torch.long, device=run_dev)
        n1_c = torch.zeros((bs, nr), dtype=torch.long, device=run_dev)
        rem_c = torch.full((bs,), bud, dtype=torch.long, device=run_dev)
        h_c = h_all[s:e]
        eps_c = true_eps_all[s:e]
        u_c = u_all[s:e]
        idx_cpu = torch.arange(bs)
        idx_dev = torch.arange(bs, device=run_dev)

        for step_i in range(bud):
            leg_c = co_c <= rem_c.unsqueeze(1)
            live = leg_c.any(dim=-1)
            if not bool(live.any().item()):
                break
            if policy_kind == "neural_0search":
                assert bnet is not None and pnet is not None
                rl, cl, cells, _ = bnet.forward_with_cells(m_c, bk_c, n0_c, n1_c, ce_c, cn_c, co_c)
                lg, _ = pnet(m_c, bk_c, n0_c, n1_c, ce_c, cn_c, cells, rl.sigmoid(), cl.softmax(-1), co_c, rem_c, leg_c)
                act = lg.masked_fill(~leg_c, -1e9).argmax(dim=-1)
            elif policy_kind == "neural_lookahead":
                assert bnet is not None and pnet is not None
                qa, _, _ = compute_learned_lookahead_targets_batch(
                    bnet, pnet, m_c, co_c, bk_c, n0_c, n1_c, ce_c, cn_c, rem_c,
                    lookahead_depth=lookahead_depth, depth2_k=depth2_k,
                )
                act = qa.masked_fill(~leg_c, -1e9).argmax(dim=-1)
            elif policy_kind == "lb_1step":
                assert bnet is not None
                act, _ = learned_belief_1step_choose_batch(bnet, m_c, co_c, bk_c, n0_c, n1_c, ce_c, cn_c, rem_c)
            elif policy_kind == "exact_1step":
                act, _ = vectorized_exact_1step_choose(m_c, co_c, bk_c, n0_c, n1_c, ce_c, cn_c, rem_c, nbk)
            elif policy_kind == "bankgrid_0search":
                act, _ = vectorized_bankgrid_1step_choose(m_c, co_c, bk_c, n0_c, n1_c, ce_c, cn_c, rem_c, nbk)
            elif policy_kind == "bankgrid_2step":
                act, _ = vectorized_bankgrid_2step_choose(m_c, co_c, bk_c, n0_c, n1_c, ce_c, cn_c, rem_c, nbk, branch_k=3)
            elif policy_kind == "fitted_joint_0search":
                assert fit_params is not None and nbk == 2
                act, _ = vectorized_fitted_joint_1step_choose(
                    m_c, co_c, bk_c, n0_c, n1_c, ce_c, cn_c, rem_c,
                    fit_params["lo"], fit_params["hi"], fit_params["rho"],
                )
            else:
                raise ValueError(f"Unknown policy_kind={policy_kind}")

            if step_i == 1:
                # Track Step-2 repeat rate on live episodes
                was_obs = ((n0_c[idx_dev, act] + n1_c[idx_dev, act]) > 0) & live
                step_repeat_cnt += int(was_obs.sum().item())
                step_total_cnt += int(live.sum().item())

            act_cpu = act.cpu()
            tb = m_all[s:e][idx_cpu, act_cpu, h_c].float()
            fl = (u_c[:, step_i] < eps_c[idx_cpu, act_cpu]).float()
            ob = ((tb + fl) % 2.0 > 0.5).to(run_dev)
            n1_c[idx_dev, act] += (live & ob).long()
            n0_c[idx_dev, act] += (live & (~ob)).long()
            rem_c = rem_c - co_c[idx_dev, act] * live.long()

        # Final prediction using agent's OWN posterior, scored analytically by EXACT CPU float64 posterior!
        n0_cpu = n0_c.cpu()
        n1_cpu = n1_c.cpu()
        exact_cp, _, _ = exact_corr_posterior_batch(
            m_all[s:e], bank_all[s:e], n0_cpu, n1_cpu, ce_all[s:e], cn_all[s:e], n_banks=nbk
        )
        if policy_kind in ("neural_0search", "neural_lookahead", "lb_1step"):
            assert bnet is not None
            _, cl_f = bnet(m_c, bk_c, n0_c, n1_c, ce_c, cn_c, co_c)
            agent_cp = cl_f.softmax(dim=-1).cpu()
        elif policy_kind == "exact_1step":
            agent_cp = exact_cp
        elif policy_kind in ("bankgrid_0search", "bankgrid_2step"):
            agent_cp, _ = vectorized_bankgrid_posterior_batch(m_all[s:e], bank_all[s:e], n0_cpu, n1_cpu, ce_all[s:e], cn_all[s:e], nbk)
            agent_cp = agent_cp.float()
        elif policy_kind == "fitted_joint_0search":
            assert fit_params is not None
            agent_cp, _ = vectorized_fitted_joint_posterior_batch(
                m_all[s:e], bank_all[s:e], n0_cpu, n1_cpu, ce_all[s:e], cn_all[s:e],
                fit_params["lo"], fit_params["hi"], fit_params["rho"],
            )
            agent_cp = agent_cp.float()

        pred_h = agent_cp.argmax(dim=-1)
        rb_hit = exact_cp.double()[idx_cpu, pred_h]
        tv = 0.5 * (agent_cp.double() - exact_cp.double()).abs().sum(dim=-1)
        ep_rb_scores[s:e] = rb_hit
        ep_term_tv[s:e] = tv

    if use_gpu:
        sync_device(run_dev)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    board_scores = ep_rb_scores.reshape(n, m_ep).mean(dim=1).tolist()
    return {
        "mean_return": float(ep_rb_scores.mean().item()),
        "board_scores": board_scores,
        "terminal_tv": float(ep_term_tv.mean().item()),
        "step2_repeat_rate": step_repeat_cnt / max(step_total_cnt, 1),
        "total_eval_ms": round(elapsed_ms, 2),
    }


# ---------------------------------------------------------------------------
# 6. Part 2: Belief Adequacy + Exact-vs-Learned Gap Check + End-to-End Latency
# ---------------------------------------------------------------------------
@torch.no_grad()
def benchmark_end_to_end_latency(
    bnet: CorrBankBeliefNet,
    pnet: BankLatentValuePolicyNet,
    device: torch.device,
    sizes: tuple[tuple[int, int], ...] = ((8, 2), (12, 2), (16, 2), (16, 4), (32, 4)),
    reps: int = 20,
) -> list[dict[str, Any]]:
    """Honest end-to-end decision latency INCLUDING `CorrBankBeliefNet` (single-board B=1 & batched B=16)."""
    rows: list[dict[str, Any]] = []
    rng = torch.Generator().manual_seed(869001)
    for nr, nbk in sizes:
        for bs in (1, 16):
            m, co, bk, _, _, ce, cn = sample_corr_bank_boards(bs, nr, nr, rng, "uniform", nbk, 0, False)
            n0 = torch.zeros((bs, nr), dtype=torch.long)
            n1 = torch.zeros((bs, nr), dtype=torch.long)
            rem = torch.full((bs,), 5, dtype=torch.long)
            m_d, co_d, bk_d, ce_d, cn_d = m.to(device), co.to(device), bk.to(device), ce.to(device), cn.to(device)
            n0_d, n1_d, rem_d = n0.to(device), n1.to(device), rem.to(device)
            leg_d = co_d <= rem_d.unsqueeze(1)
            # Warmup
            for _ in range(3):
                rl, cl, cells, _ = bnet.forward_with_cells(m_d, bk_d, n0_d, n1_d, ce_d, cn_d, co_d)
                pnet(m_d, bk_d, n0_d, n1_d, ce_d, cn_d, cells, rl.sigmoid(), cl.softmax(-1), co_d, rem_d, leg_d)
            sync_device(device)
            times_ms = []
            for _ in range(reps):
                t0 = time.perf_counter()
                rl, cl, cells, _ = bnet.forward_with_cells(m_d, bk_d, n0_d, n1_d, ce_d, cn_d, co_d)
                pnet(m_d, bk_d, n0_d, n1_d, ce_d, cn_d, cells, rl.sigmoid(), cl.softmax(-1), co_d, rem_d, leg_d)
                sync_device(device)
                times_ms.append((time.perf_counter() - t0) * 1000.0)
            med_batch = statistics.median(times_ms)
            rows.append({
                "device": str(device),
                "size": f"{nr}x{nr}_k{nbk}",
                "batch_size": bs,
                "median_batch_ms": round(med_batch, 3),
                "median_per_decision_ms": round(med_batch / bs, 3),
            })
    return rows


@torch.no_grad()
def evaluate_belief_adequacy_suite(
    bnet: CorrBankBeliefNet,
    probe: nn.Linear,
    suite: Stage2Suite,
    device: torch.device,
) -> dict[str, float]:
    """Measure static belief metrics (gap_closed, KL, TV, ECE, zero-obs probe AUC vs One-Row Bayes)."""
    rng = torch.Generator().manual_seed(suite.seed + 200000)
    t_obs = max(2, suite.budget // 2)
    nb = min(128, max(suite.n_boards, 16))
    m, cost, bank, n0, n1, ce, cn, _, h, is_c = sample_corr_belief_batch(
        nb, suite.size, suite.size, t_obs, suite.k_cal_single, rng,
        cost_regime=suite.cost_regime, n_banks=suite.n_banks, cost_coupled=suite.cost_coupled,
    )
    rl, cl, _, remb = bnet.forward_with_cells(
        m.to(device), bank.to(device), n0.to(device), n1.to(device), ce.to(device), cn.to(device), cost.to(device)
    )
    pred_rp = rl.sigmoid().cpu().clamp(1e-6, 1.0 - 1e-6)
    pred_cp = cl.softmax(dim=-1).cpu().clamp_min(1e-7)
    probe_tr = probe(remb).squeeze(-1).sigmoid().cpu()

    exact_cp, exact_rp, _ = exact_corr_posterior_batch(m, bank, n0, n1, ce, cn, n_banks=suite.n_banks)
    exact_rp = exact_rp.clamp(1e-6, 1.0 - 1e-6)
    p_eff_prior = (1.0 / suite.n_banks) * EPS_LO + (1.0 - 1.0 / suite.n_banks) * EPS_HI
    mu_blind = m.float().mean(dim=-1)
    blind_rp = (mu_blind * (1.0 - p_eff_prior) + (1.0 - mu_blind) * p_eff_prior).clamp(1e-6, 1.0 - 1e-6)

    def bkl(ph: torch.Tensor, pt: torch.Tensor) -> float:
        return float(-(pt * ph.log() + (1.0 - pt) * (1.0 - ph).log()).mean().item())

    nll_l, nll_e, nll_b = bkl(pred_rp, exact_rp), bkl(exact_rp, exact_rp), bkl(blind_rp, exact_rp)
    gap = (nll_b - nll_l) / max(nll_b - nll_e, 1e-8)
    kl_post = float((exact_cp * (exact_cp.clamp_min(1e-7).log() - pred_cp.log())).sum(dim=-1).mean().item())
    tv_post = float((0.5 * (exact_cp - pred_cp).abs().sum(dim=-1)).mean().item())
    ece_l = expected_calibration_error(pred_cp, h)

    unobs = ((n0 + n1) == 0) & ((ce + cn) == 0)
    lbl_u = is_c[unobs].long().tolist()
    one_row = one_row_bayes_trust_batch(m, n0, n1, ce, cn)
    auc_pr = roc_auc_binary(probe_tr[unobs].tolist(), lbl_u) if len(set(lbl_u)) == 2 else 0.5
    auc_1r = roc_auc_binary(one_row[unobs].tolist(), lbl_u) if len(set(lbl_u)) == 2 else 0.5
    return {
        "gap_closed": round(gap, 5),
        "posterior_kl": round(kl_post, 5),
        "static_tv": round(tv_post, 5),
        "ece": round(ece_l, 5),
        "unobs_probe_auc": round(auc_pr, 4),
        "unobs_one_row_auc": round(auc_1r, 4),
    }


# ---------------------------------------------------------------------------
# 7. Parts 3 & 4: Self-Learning (`V_r` / `pi_r`), Fixed Teacher (`V_0`), & Ordinary RL
# ---------------------------------------------------------------------------
@torch.no_grad()
def sample_on_policy_training_states(
    bnet: CorrBankBeliefNet,
    rollout_net: BankLatentValuePolicyNet,
    n_boards: int,
    nr: int,
    n_banks: int,
    budget_init: int,
    cost_regime: str,
    k_cal: int,
    rng: torch.Generator,
    device: torch.device,
    eps_explore: float = 0.20,
) -> dict[str, torch.Tensor]:
    """Collect observable on-policy states via simulated outcomes (0 exact Bayes, 0 DP!).

    `true_eps` is used ONLY by the environment simulator to flip binary probe outcomes, never exposed to models.
    """
    m, cost, bank, _, true_eps, ce, cn = sample_corr_bank_boards(
        n_boards, nr, nr, rng, cost_regime=cost_regime, n_banks=n_banks, k_cal_single=k_cal, cost_coupled=False
    )
    h = torch.randint(nr, (n_boards,), generator=rng)
    m_d, co_d, bk_d, ce_d, cn_d = m.to(device), cost.to(device), bank.to(device), ce.to(device), cn.to(device)
    n0_d = torch.zeros((n_boards, nr), dtype=torch.long, device=device)
    n1_d = torch.zeros((n_boards, nr), dtype=torch.long, device=device)
    rem_d = torch.full((n_boards,), budget_init, dtype=torch.long, device=device)
    idx_cpu = torch.arange(n_boards)
    idx_dev = torch.arange(n_boards, device=device)

    # Sample one random step per board along the on-policy rollout for balanced depth coverage!
    pick_step = torch.randint(0, max(1, budget_init), (n_boards,), generator=rng)
    saved_n0 = torch.zeros_like(n0_d)
    saved_n1 = torch.zeros_like(n1_d)
    saved_rem = torch.zeros_like(rem_d)
    captured = torch.zeros(n_boards, dtype=torch.bool, device=device)

    for step_i in range(budget_init):
        leg = co_d <= rem_d.unsqueeze(1)
        live = leg.any(dim=-1)
        if not bool(live.any().item()):
            break
        hit = (pick_step.to(device) == step_i) & live & (~captured)
        if bool(hit.any().item()):
            saved_n0[hit] = n0_d[hit]
            saved_n1[hit] = n1_d[hit]
            saved_rem[hit] = rem_d[hit]
            captured |= hit

        rl, cl, cells, _ = bnet.forward_with_cells(m_d, bk_d, n0_d, n1_d, ce_d, cn_d, co_d)
        lg, _ = rollout_net(m_d, bk_d, n0_d, n1_d, ce_d, cn_d, cells, rl.sigmoid(), cl.softmax(-1), co_d, rem_d, leg)
        greedy_act = lg.masked_fill(~leg, -1e9).argmax(dim=-1)
        rand_scores = torch.rand((n_boards, nr), generator=rng).to(device).masked_fill(~leg, -1e9)
        rand_act = rand_scores.argmax(dim=-1)
        use_rand = (torch.rand(n_boards, generator=rng).to(device) < eps_explore)
        act = torch.where(use_rand, rand_act, greedy_act)

        act_cpu = act.cpu()
        tb = m[idx_cpu, act_cpu, h].float()
        fl = (torch.rand(n_boards, generator=rng) < true_eps[idx_cpu, act_cpu]).float()
        ob = ((tb + fl) % 2.0 > 0.5).to(device)
        n1_d[idx_dev, act] += (live & ob).long()
        n0_d[idx_dev, act] += (live & (~ob)).long()
        rem_d = rem_d - co_d[idx_dev, act] * live.long()

    # Fallback: any board not captured (e.g. mixed cost ran out early) gets root state
    rem_mask = ~captured
    if bool(rem_mask.any().item()):
        saved_rem[rem_mask] = budget_init
    return {
        "m": m_d,
        "cost": co_d,
        "bank": bk_d,
        "cal_eq": ce_d,
        "cal_neq": cn_d,
        "n0": saved_n0,
        "n1": saved_n1,
        "rem": saved_rem,
    }


def _train_v0_warmup(
    bnet: CorrBankBeliefNet,
    seed: int,
    steps: int,
    device: torch.device,
) -> BankLatentValuePolicyNet:
    """Initialize `V_0 / pi_0` identically for ALL arms via outcome-only Monte Carlo value + 1-step learned belief."""
    torch.manual_seed(seed + 2000)
    rng = torch.Generator().manual_seed(867000 + seed)
    pnet = BankLatentValuePolicyNet(d_cell=64, d_plan=64, ff=128, n_blocks=2).to(device)
    opt = torch.optim.AdamW(pnet.parameters(), lr=0.001, weight_decay=0.01)
    train_cfgs = [
        (8, 2, 5, "uniform", 0, 16),
        (12, 2, 4, "mixed", 2, 16),
        (16, 2, 8, "uniform", 0, 12),
        (16, 4, 10, "uniform", 0, 12),
    ]
    for step in range(1, steps + 1):
        nr, nbk, bud, creg, kc, bs = train_cfgs[step % len(train_cfgs)]
        st = sample_on_policy_training_states(bnet, pnet.eval(), bs, nr, nbk, bud, creg, kc, rng, device, eps_explore=0.35)
        # Target = 1-step learned-belief VOI value & softmax over learned 1-step child max(cp) (0 exact Bayes!)
        with torch.no_grad():
            rl, cl, cells, _ = bnet.forward_with_cells(
                st["m"], st["bank"], st["n0"], st["n1"], st["cal_eq"], st["cal_neq"], st["cost"]
            )
            rp, cp = rl.sigmoid(), cl.softmax(-1)
            # Zero-teacher 1-step lookahead using max(cp_child) ONLY
            b_sz, r_sz, c_sz = st["m"].shape
            eye = torch.eye(r_sz, dtype=torch.long, device=device).unsqueeze(0).expand(b_sz, -1, -1)
            n1_1 = (st["n1"].unsqueeze(1) + eye).reshape(b_sz * r_sz, r_sz)
            n0_1 = st["n0"].unsqueeze(1).expand(b_sz, r_sz, r_sz).reshape(b_sz * r_sz, r_sz)
            n0_0 = (st["n0"].unsqueeze(1) + eye).reshape(b_sz * r_sz, r_sz)
            n1_0 = st["n1"].unsqueeze(1).expand(b_sz, r_sz, r_sz).reshape(b_sz * r_sz, r_sz)
            m_r = st["m"].unsqueeze(1).expand(b_sz, r_sz, r_sz, c_sz).reshape(b_sz * r_sz, r_sz, c_sz)
            bk_r = st["bank"].unsqueeze(1).expand(b_sz, r_sz, r_sz).reshape(b_sz * r_sz, r_sz)
            ce_r = st["cal_eq"].unsqueeze(1).expand(b_sz, r_sz, r_sz).reshape(b_sz * r_sz, r_sz)
            cn_r = st["cal_neq"].unsqueeze(1).expand(b_sz, r_sz, r_sz).reshape(b_sz * r_sz, r_sz)
            co_r = st["cost"].unsqueeze(1).expand(b_sz, r_sz, r_sz).reshape(b_sz * r_sz, r_sz)
            _, cl1 = bnet(m_r, bk_r, n0_1, n1_1, ce_r, cn_r, co_r)
            _, cl0 = bnet(m_r, bk_r, n0_0, n1_0, ce_r, cn_r, co_r)
            v1 = cl1.softmax(-1).max(dim=-1).values.reshape(b_sz, r_sz)
            v0 = cl0.softmax(-1).max(dim=-1).values.reshape(b_sz, r_sz)
            leg = st["cost"] <= st["rem"].unsqueeze(1)
            q_1 = (rp * v1 + (1.0 - rp) * v0).masked_fill(~leg, -1e9)
            v_tgt = torch.maximum(cp.max(dim=-1).values, q_1.max(dim=-1).values).clamp(1e-4, 1.0 - 1e-4)
            p_tgt = torch.softmax(q_1 / 0.03, dim=-1)

        pnet.train()
        lg, val = pnet(
            st["m"], st["bank"], st["n0"], st["n1"], st["cal_eq"], st["cal_neq"],
            cells, rp, cp, st["cost"], st["rem"], leg,
        )
        logp = lg.masked_fill(~leg, -1e9).log_softmax(dim=-1)
        loss_p = -(p_tgt * logp.clamp_min(-1e4)).sum(dim=-1).mean()
        loss_v = F.binary_cross_entropy(val.clamp(1e-5, 1.0 - 1e-5), v_tgt)
        loss = loss_p + 1.5 * loss_v
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(pnet.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    pnet.eval()
    return pnet


def _blend_state_dicts(sd_a: dict[str, torch.Tensor], sd_b: dict[str, torch.Tensor], alpha: float) -> dict[str, torch.Tensor]:
    return {k: (1.0 - alpha) * sd_a[k] + alpha * sd_b[k] for k in sd_a}


def train_selflearning_or_fixed_arm(
    bnet: CorrBankBeliefNet,
    init_pnet: BankLatentValuePolicyNet,
    arm_name: str,
    seed: int,
    n_rounds: int,
    steps_per_round: int,
    lookahead_depth: int,
    update_teacher: bool,
    val_bundles: dict[str, dict[str, Any]],
    device: torch.device,
    depth2_k: int = 4,
    lr: float = 0.0005,
    max_batch: int | None = None,
) -> tuple[BankLatentValuePolicyNet, list[dict[str, Any]]]:
    """Run N-round self-learning (`update_teacher=True`) or compute-matched fixed-teacher (`update_teacher=False`).

    Uses ONLY frozen `CorrBankBeliefNet` + neural teacher (0 exact Bayes, 0 DP!).
    Implements soft-step acceptance (0.5*inc + 0.5*cand fallback) protecting 8x8 & 12x12 while optimizing 16x16.
    """
    assert arm_name in ("self_learning", "fixed_teacher")
    rng = torch.Generator().manual_seed(868000 + seed + (0 if update_teacher else 50000))
    inc = copy.deepcopy(init_pnet).to(device).eval()
    teacher = copy.deepcopy(init_pnet).to(device).eval().requires_grad_(False)

    def score_val(net_eval: BankLatentValuePolicyNet) -> dict[str, float]:
        sc = {}
        for sname, bdl in val_bundles.items():
            sc[sname] = evaluate_neural_sim_accuracy_oracle_free(bdl, bnet, net_eval, device)
        return sc

    inc_scores = score_val(inc)
    base_8 = inc_scores["8x8_bank2_cold_b5"]
    base_12 = inc_scores["12x12_bank2_cal1_b4"]
    inc_16 = 0.5 * (inc_scores["16x16_bank2_cold_b8"] + inc_scores["16x16_bank4_cold_b10"])

    # Mix 75% 16x16 (K=2, K=4) + 25% rehearsal on 8x8 & 12x12 to avoid forgetting!
    round_cfgs = [
        (16, 2, 8, "uniform", 0, 12),
        (16, 4, 10, "uniform", 0, 12),
        (16, 2, 8, "uniform", 0, 12),
        (16, 4, 10, "uniform", 0, 12),
        (16, 2, 8, "uniform", 0, 12),
        (16, 4, 10, "uniform", 0, 12),
        (8, 2, 5, "uniform", 0, 16),
        (12, 2, 4, "mixed", 2, 16),
    ]

    history: list[dict[str, Any]] = [
        {
            "arm": arm_name,
            "seed": seed,
            "round": 0,
            "accepted": "init",
            "val_8x8": round(base_8, 5),
            "val_12x12": round(base_12, 5),
            "val_16x16_k2": round(inc_scores["16x16_bank2_cold_b8"], 5),
            "val_16x16_k4": round(inc_scores["16x16_bank4_cold_b10"], 5),
            "val_16x16_mean": round(inc_16, 5),
            "cand_16x16_mean": round(inc_16, 5),
            "round_sec": 0.0,
        }
    ]

    for rnd in range(1, n_rounds + 1):
        t0 = time.perf_counter()
        if update_teacher:
            teacher.load_state_dict(inc.state_dict())
            teacher.eval().requires_grad_(False)

        cand = copy.deepcopy(inc).to(device)
        opt = torch.optim.AdamW(cand.parameters(), lr=lr, weight_decay=0.01)

        for step in range(1, steps_per_round + 1):
            nr, nbk, bud, creg, kc, bs = round_cfgs[(rnd * 7 + step) % len(round_cfgs)]
            if lookahead_depth >= 2 and nr == 16:
                bs = min(bs, 6)
            if max_batch is not None:
                bs = min(bs, max_batch)
            st = sample_on_policy_training_states(
                bnet, inc, bs, nr, nbk, bud, creg, kc, rng, device, eps_explore=max(0.08, 0.25 - 0.012 * rnd)
            )
            qa, vt, leg = compute_learned_lookahead_targets_batch(
                bnet, teacher, st["m"], st["cost"], st["bank"],
                st["n0"], st["n1"], st["cal_eq"], st["cal_neq"], st["rem"],
                lookahead_depth=lookahead_depth, depth2_k=depth2_k,
            )
            with torch.no_grad():
                rl, cl, cells, _ = bnet.forward_with_cells(
                    st["m"], st["bank"], st["n0"], st["n1"], st["cal_eq"], st["cal_neq"], st["cost"]
                )
                rp, cp = rl.sigmoid(), cl.softmax(-1)
                p_tgt = torch.softmax(qa.masked_fill(~leg, -1e9) / 0.025, dim=-1)

            cand.train()
            lg, val = cand(
                st["m"], st["bank"], st["n0"], st["n1"], st["cal_eq"], st["cal_neq"],
                cells, rp, cp, st["cost"], st["rem"], leg,
            )
            logp = lg.masked_fill(~leg, -1e9).log_softmax(dim=-1)
            loss_p = -(p_tgt * logp.clamp_min(-1e4)).sum(dim=-1).mean()
            loss_v = F.binary_cross_entropy(val.clamp(1e-5, 1.0 - 1e-5), vt.clamp(1e-4, 1.0 - 1e-4))
            loss = loss_p + 1.5 * loss_v
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(cand.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()

        cand.eval()
        # Evaluate full candidate and soft-step 0.5 blend against protected suites
        c_scores = score_val(cand)
        c_16 = 0.5 * (c_scores["16x16_bank2_cold_b8"] + c_scores["16x16_bank4_cold_b10"])
        c_safe = (c_scores["8x8_bank2_cold_b5"] >= base_8 - 0.008) and (c_scores["12x12_bank2_cal1_b4"] >= base_12 - 0.008)

        decision = "rejected"
        chosen_net = inc
        chosen_scores = inc_scores
        chosen_16 = inc_16

        if c_safe and c_16 > inc_16 + 1e-4:
            decision = "full"
            chosen_net = cand
            chosen_scores = c_scores
            chosen_16 = c_16
        else:
            blend = copy.deepcopy(inc).to(device).eval()
            blend.load_state_dict(_blend_state_dicts(inc.state_dict(), cand.state_dict(), 0.5))
            b_scores = score_val(blend)
            b_16 = 0.5 * (b_scores["16x16_bank2_cold_b8"] + b_scores["16x16_bank4_cold_b10"])
            b_safe = (b_scores["8x8_bank2_cold_b5"] >= base_8 - 0.008) and (b_scores["12x12_bank2_cal1_b4"] >= base_12 - 0.008)
            if b_safe and b_16 > inc_16 + 1e-4:
                decision = "soft_0.5"
                chosen_net = blend
                chosen_scores = b_scores
                chosen_16 = b_16

        if decision != "rejected":
            inc = chosen_net
            inc_scores = chosen_scores
            inc_16 = chosen_16

        sync_device(device)
        r_sec = time.perf_counter() - t0
        history.append({
            "arm": arm_name,
            "seed": seed,
            "round": rnd,
            "accepted": decision,
            "val_8x8": round(inc_scores["8x8_bank2_cold_b5"], 5),
            "val_12x12": round(inc_scores["12x12_bank2_cal1_b4"], 5),
            "val_16x16_k2": round(inc_scores["16x16_bank2_cold_b8"], 5),
            "val_16x16_k4": round(inc_scores["16x16_bank4_cold_b10"], 5),
            "val_16x16_mean": round(inc_16, 5),
            "cand_16x16_mean": round(c_16, 5),
            "round_sec": round(r_sec, 2),
        })
        print(
            f"  [{arm_name} s={seed} r={rnd:02d}/{n_rounds}] {decision:8s} | 16x16={inc_16*100:.2f}% "
            f"(cand={c_16*100:.2f}%) | 8x8={inc_scores['8x8_bank2_cold_b5']*100:.2f}% | "
            f"12x12={inc_scores['12x12_bank2_cal1_b4']*100:.2f}% ({r_sec:.1f}s)",
            flush=True,
        )

    return inc, history


def train_ordinary_rl_control(
    bnet: CorrBankBeliefNet,
    init_pnet: BankLatentValuePolicyNet,
    seed: int,
    total_steps: int,
    device: torch.device,
    lr: float = 0.0005,
) -> BankLatentValuePolicyNet:
    """Equal-step ordinary RLOO RL control (ZERO lookahead bootstrapping, ZERO exact Bayes, ZERO DP!)."""
    rng = torch.Generator().manual_seed(869500 + seed)
    pnet = copy.deepcopy(init_pnet).to(device)
    ref = copy.deepcopy(init_pnet).to(device).eval().requires_grad_(False)
    opt = torch.optim.AdamW(pnet.parameters(), lr=lr, weight_decay=0.01)

    cfgs = [
        (16, 2, 8, "uniform", 0, 6),
        (16, 4, 10, "uniform", 0, 6),
        (8, 2, 5, "uniform", 0, 8),
        (12, 2, 4, "mixed", 2, 8),
    ]
    g_rep = 4
    for step in range(1, total_steps + 1):
        nr, nbk, bud, creg, kc, n_b = cfgs[step % len(cfgs)]
        m, cost, bank, _, true_eps, ce, cn = sample_corr_bank_boards(
            n_b, nr, nr, rng, cost_regime=creg, n_banks=nbk, k_cal_single=kc, cost_coupled=False
        )
        h = torch.randint(nr, (n_b,), generator=rng)
        m_g = m.repeat_interleave(g_rep, 0).to(device)
        co_g = cost.repeat_interleave(g_rep, 0).to(device)
        bk_g = bank.repeat_interleave(g_rep, 0).to(device)
        ce_g = ce.repeat_interleave(g_rep, 0).to(device)
        cn_g = cn.repeat_interleave(g_rep, 0).to(device)
        eps_g = true_eps.repeat_interleave(g_rep, 0)
        h_g = h.repeat_interleave(g_rep, 0)
        bs = n_b * g_rep

        n0_d = torch.zeros((bs, nr), dtype=torch.long, device=device)
        n1_d = torch.zeros((bs, nr), dtype=torch.long, device=device)
        rem_d = torch.full((bs,), bud, dtype=torch.long, device=device)
        logp_sum = torch.zeros(bs, dtype=torch.float32, device=device)
        kl_sum = torch.zeros(bs, dtype=torch.float32, device=device)
        v_preds = []
        idx_cpu = torch.arange(bs)
        idx_dev = torch.arange(bs, device=device)

        pnet.train()
        for _ in range(bud):
            leg = co_g <= rem_d.unsqueeze(1)
            live = leg.any(dim=-1)
            if not bool(live.any().item()):
                break
            with torch.no_grad():
                rl, cl, cells, _ = bnet.forward_with_cells(m_g, bk_g, n0_d, n1_d, ce_g, cn_g, co_g)
                rp, cp = rl.sigmoid(), cl.softmax(-1)
                ref_lg, _ = ref(m_g, bk_g, n0_d, n1_d, ce_g, cn_g, cells, rp, cp, co_g, rem_d, leg)
                ref_lp = ref_lg.masked_fill(~leg, -1e9).log_softmax(dim=-1)
            lg, vp = pnet(m_g, bk_g, n0_d, n1_d, ce_g, cn_g, cells, rp, cp, co_g, rem_d, leg)
            v_preds.append(vp)
            masked = lg.masked_fill(~leg, -1e9)
            lp_raw = masked.log_softmax(dim=-1)
            lp = (masked / 0.70).log_softmax(dim=-1)
            pick = torch.multinomial(lp.exp().cpu(), 1, generator=rng).squeeze(1).to(device)
            logp_sum = logp_sum + lp[idx_dev, pick] * live.float()
            kl_step = (lp_raw.exp() * (lp_raw.clamp_min(-1e5) - ref_lp.clamp_min(-1e5))).sum(dim=-1)
            kl_sum = kl_sum + kl_step * live.float()

            pick_cpu = pick.cpu()
            tb = m_g.cpu()[idx_cpu, pick_cpu, h_g].float()
            fl = (torch.rand(bs, generator=rng) < eps_g[idx_cpu, pick_cpu]).float()
            ob = ((tb + fl) % 2.0 > 0.5).to(device)
            n1_d = n1_d.clone()
            n0_d = n0_d.clone()
            n1_d[idx_dev, pick] += (live & ob).long()
            n0_d[idx_dev, pick] += (live & (~ob)).long()
            rem_d = rem_d - co_g[idx_dev, pick] * live.long()

        with torch.no_grad():
            _, cl_fin = bnet(m_g, bk_g, n0_d, n1_d, ce_g, cn_g, co_g)
            cp_fin = cl_fin.softmax(dim=-1)
            rew = 0.5 * (cp_fin.argmax(dim=-1) == h_g.to(device)).float() + 0.5 * cp_fin[idx_dev, h_g.to(device)]
        adv = rloo_advantages(rew.reshape(n_b, g_rep)).reshape(bs)
        loss_pg = -(adv.detach() * logp_sum).mean() + 0.03 * kl_sum.mean()
        loss_v = F.binary_cross_entropy(v_preds[0].clamp(1e-5, 1.0 - 1e-5), rew.detach().clamp(1e-4, 1.0 - 1e-4))
        loss = loss_pg + 0.5 * loss_v
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(pnet.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    pnet.eval()
    return pnet


# ---------------------------------------------------------------------------
# 8. Full Orchestrator + Zip Bundler for Google Drive Sync
# ---------------------------------------------------------------------------
def bundle_results_zip(out_dir: Path, zip_path: Path) -> Path:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(out_dir.rglob("*")):
            if p.is_file() and p != zip_path:
                zf.write(p, p.relative_to(out_dir))
    return zip_path


def run_stage2_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    t_all0 = time.perf_counter()
    device = device_for(args.device)
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    smoke = bool(args.smoke)
    seeds = [4101] if smoke else [int(s) for s in args.seeds]
    belief_steps = 2 if smoke else int(args.belief_steps)
    v0_steps = 2 if smoke else int(args.v0_steps)
    n_rounds = 1 if smoke else int(args.rounds)
    steps_per_round = 2 if smoke else int(args.steps_per_round)
    dev_suites = SMOKE_SUITES if smoke else DEV64_SUITES
    confirm_suites = SMOKE_SUITES if smoke else CONFIRM128_SUITES
    val_suites = SMOKE_SUITES if smoke else VAL_GATE_SUITES

    print(
        f"=== TinyScientist Stage 2 Cloud Pipeline ===\n"
        f"Device: {device} | Smoke: {smoke} | Seeds: {seeds}\n"
        f"Belief steps: {belief_steps} | V0 steps: {v0_steps} | Rounds: {n_rounds} x {steps_per_round} steps\n"
        f"Output dir: {out_dir}",
        flush=True,
    )

    ckpt_hashes: dict[str, str] = {}
    bnets: dict[int, CorrBankBeliefNet] = {}
    probes: dict[int, nn.Linear] = {}
    belief_meta: list[dict[str, Any]] = []

    # ---- PART 1: Multi-Scale CorrBankBeliefNet ----
    for s in seeds:
        ck_p = ckpt_dir / f"corr_belief_multiscale-seed{s}.pt"
        if ck_p.exists() and not args.force_retrain:
            ck = torch.load(ck_p, map_location="cpu", weights_only=True)
            bn = CorrBankBeliefNet(d=64, ff=160, depth=3).to(device).eval()
            bn.load_state_dict(ck["model"])
            bn.requires_grad_(False)
            pr = nn.Linear(64, 1).to(device).eval()
            pr.load_state_dict(ck["probe"])
            pr.requires_grad_(False)
            bnets[s], probes[s] = bn, pr
            ckpt_hashes[ck_p.name] = _sha256_file(ck_p)
            print(f"[Part 1] Loaded existing belief checkpoint {ck_p.name}", flush=True)
        else:
            bn, pr, info = train_multiscale_corr_belief(s, belief_steps, device, out_dir)
            bnets[s], probes[s] = bn, pr
            belief_meta.append(info)
            ckpt_hashes[ck_p.name] = info["sha256"]

    # Build deterministic CRN evaluation bundles
    dev_bundles = {st.name: build_suite_crn_bundle(st) for st in dev_suites}
    val_bundles = {st.name: build_suite_crn_bundle(st) for st in val_suites}

    # ---- PART 2: Belief Adequacy + Exact-vs-Learned Search Gap + Classical Baselines + Latency ----
    print("\n[Part 2] Running Belief Adequacy, Exact-vs-Learned Gap Check, Classical Baselines, & Latency...", flush=True)
    belief_rows: list[dict[str, Any]] = []
    gap_rows: list[dict[str, Any]] = []
    classical_dev: dict[str, dict[str, dict[str, Any]]] = {}

    fit_params_by_seed = {s: fit_two_bank_moments_multiscale(s, steps=8 if smoke else 600) for s in seeds}

    for st in dev_suites:
        bdl = dev_bundles[st.name]
        ex1 = evaluate_policy_rb_crn(bdl, "exact_1step", device)
        bg0 = evaluate_policy_rb_crn(bdl, "bankgrid_0search", device)
        classical_dev[st.name] = {"exact_1step": ex1, "bankgrid_0search": bg0}
        fj0_means = []
        if st.n_banks == 2:
            for s in seeds:
                fj_r = evaluate_policy_rb_crn(bdl, "fitted_joint_0search", device, fit_params=fit_params_by_seed[s])
                fj0_means.append(fj_r)
            classical_dev[st.name]["fitted_joint_0search"] = {
                "mean_return": statistics.mean(r["mean_return"] for r in fj0_means),
                "per_seed": [r["board_scores"] for r in fj0_means],
            }

        lb1_per_seed = []
        tv_per_seed = []
        for s in seeds:
            bm = evaluate_belief_adequacy_suite(bnets[s], probes[s], st, device)
            belief_rows.append({"seed": s, "suite": st.name, "digest": bdl["digest"], **bm})
            lb1 = evaluate_policy_rb_crn(bdl, "lb_1step", device, bnet=bnets[s])
            lb1_per_seed.append(lb1["board_scores"])
            tv_per_seed.append(lb1["terminal_tv"])

        lb1_mean = statistics.mean(statistics.mean(a) for a in lb1_per_seed)
        ex1_mean = ex1["mean_return"]
        bg0_mean = bg0["mean_return"]
        gap_pp = (lb1_mean - ex1_mean) * 100.0
        row = {
            "suite": st.name,
            "n_boards": st.n_boards,
            "eval_mc": st.eval_mc,
            "digest": bdl["digest"],
            "exact_1step_ret": round(ex1_mean, 5),
            "lb_1step_ret": round(lb1_mean, 5),
            "delta_lb_vs_exact_1step_pp": round(gap_pp, 3),
            "bankgrid_0search_ret": round(bg0_mean, 5),
            "fitted_joint_0search_ret": round(classical_dev[st.name]["fitted_joint_0search"]["mean_return"], 5) if st.n_banks == 2 else "",
            "mean_terminal_tv": round(statistics.mean(tv_per_seed), 5),
        }
        gap_rows.append(row)
        print(
            f"  {st.name:22s} | Exact-1Step={ex1_mean*100:5.2f}% | LB-1Step={lb1_mean*100:5.2f}% "
            f"(gap={gap_pp:+5.2f} pp) | BankGrid={bg0_mean*100:5.2f}% | termTV={row['mean_terminal_tv']:.4f}",
            flush=True,
        )

    write_csv(out_dir / "part2_belief_adequacy.csv", belief_rows)
    write_csv(out_dir / "part2_exact_vs_learned_gap.csv", gap_rows)

    # ---- PART 3: V0 Warmup + Step Zero (2-Step vs. 1-Step Lookahead Check) + Latency ----
    print("\n[Part 3] Initializing V0/pi0, Benchmarking End-to-End Latency, & Running Step-0 (2-step vs 1-step)...", flush=True)
    v0_nets: dict[int, BankLatentValuePolicyNet] = {}
    for s in seeds:
        v0_nets[s] = _train_v0_warmup(bnets[s], s, v0_steps, device)

    lat_sizes = ((8, 2), (16, 2)) if smoke else ((8, 2), (12, 2), (16, 2), (16, 4), (32, 4))
    lat_rows = benchmark_end_to_end_latency(bnets[seeds[0]], v0_nets[seeds[0]], device, sizes=lat_sizes, reps=3 if smoke else 20)
    write_csv(out_dir / "part2_e2e_latency.csv", lat_rows)
    for lr_row in lat_rows:
        print(f"  Latency {lr_row['device']} {lr_row['size']:10s} B={lr_row['batch_size']:2d}: {lr_row['median_per_decision_ms']:.3f} ms/decision", flush=True)

    step0_rows: list[dict[str, Any]] = []
    step0_deltas: list[float] = []
    for sname in ("16x16_bank2_cold_b8", "16x16_bank4_cold_b10"):
        bdl = dev_bundles[sname]
        r0_list, r1_list, r2_list = [], [], []
        t1_ms, t2_ms = [], []
        for s in seeds:
            e0 = evaluate_policy_rb_crn(bdl, "neural_0search", device, bnet=bnets[s], pnet=v0_nets[s])
            e1 = evaluate_policy_rb_crn(bdl, "neural_lookahead", device, bnet=bnets[s], pnet=v0_nets[s], lookahead_depth=1)
            e2 = evaluate_policy_rb_crn(bdl, "neural_lookahead", device, bnet=bnets[s], pnet=v0_nets[s], lookahead_depth=2, depth2_k=3 if smoke else 4)
            r0_list.append(e0["mean_return"])
            r1_list.append(e1["mean_return"])
            r2_list.append(e2["mean_return"])
            t1_ms.append(e1["total_eval_ms"])
            t2_ms.append(e2["total_eval_ms"])
        m0, m1, m2 = statistics.mean(r0_list), statistics.mean(r1_list), statistics.mean(r2_list)
        d21 = (m2 - m1) * 100.0
        step0_deltas.append(d21)
        step0_rows.append({
            "suite": sname,
            "v0_0search_ret": round(m0, 5),
            "v0_1step_lookahead_ret": round(m1, 5),
            "v0_2step_lookahead_ret": round(m2, 5),
            "delta_2step_vs_1step_pp": round(d21, 3),
            "eval_1step_ms": round(statistics.mean(t1_ms), 1),
            "eval_2step_ms": round(statistics.mean(t2_ms), 1),
        })
        print(
            f"  [Step-0 {sname}] V0-0srch={m0*100:.2f}% | 1-step={m1*100:.2f}% | 2-step={m2*100:.2f}% "
            f"(2-step - 1-step = {d21:+.2f} pp)",
            flush=True,
        )
    write_csv(out_dir / "part3_step0_lookahead.csv", step0_rows)

    chosen_depth = int(args.lookahead_depth)
    if chosen_depth <= 0:
        chosen_depth = 2 if (statistics.mean(step0_deltas) >= 0.5) else 1
    print(f"  -> Selected lookahead depth for Part 4 self-learning: depth={chosen_depth}", flush=True)

    # ---- PART 4: 12-Round 16x16 Self-Learning vs. Fixed Teacher vs. Ordinary RL ----
    print(f"\n[Part 4] Running {n_rounds}-round Self-Learning vs. Fixed Teacher vs. Ordinary RL across {len(seeds)} seeds...", flush=True)
    sl_nets: dict[int, BankLatentValuePolicyNet] = {}
    ft_nets: dict[int, BankLatentValuePolicyNet] = {}
    rl_nets: dict[int, BankLatentValuePolicyNet] = {}
    all_round_hist: list[dict[str, Any]] = []

    for s in seeds:
        sl_net, sl_hist = train_selflearning_or_fixed_arm(
            bnets[s], v0_nets[s], "self_learning", s, n_rounds, steps_per_round,
            lookahead_depth=chosen_depth, update_teacher=True, val_bundles=val_bundles, device=device,
            depth2_k=2 if smoke else 4, max_batch=2 if smoke else None,
        )
        ft_net, ft_hist = train_selflearning_or_fixed_arm(
            bnets[s], v0_nets[s], "fixed_teacher", s, n_rounds, steps_per_round,
            lookahead_depth=chosen_depth, update_teacher=False, val_bundles=val_bundles, device=device,
            depth2_k=2 if smoke else 4, max_batch=2 if smoke else None,
        )
        rl_net = train_ordinary_rl_control(
            bnets[s], v0_nets[s], s, total_steps=n_rounds * steps_per_round, device=device,
        )
        sl_nets[s], ft_nets[s], rl_nets[s] = sl_net, ft_net, rl_net
        all_round_hist.extend(sl_hist)
        all_round_hist.extend(ft_hist)

        for tag, model in (("self_learning", sl_net), ("fixed_teacher", ft_net), ("ordinary_rl", rl_net)):
            cp = ckpt_dir / f"stage2_{tag}-seed{s}.pt"
            torch.save(
                {
                    "arm": tag,
                    "seed": s,
                    "rounds": n_rounds,
                    "lookahead_depth": chosen_depth,
                    "pytorch_version": str(torch.__version__),
                    "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                },
                cp,
            )
            ckpt_hashes[cp.name] = _sha256_file(cp)

    write_csv(out_dir / "part4_round_history.csv", all_round_hist)

    # ---- PART 5: Final Paired Evaluation on Dev64 & Sealed Confirm128 ----
    def eval_split(split_name: str, suites_tup: tuple[Stage2Suite, ...], bundles: dict[str, dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        rows_out = []
        raw_out: dict[str, Any] = {}
        print(f"\n[Eval {split_name}] Scoring all arms & comparators on paired CRN boards...", flush=True)
        for st in suites_tup:
            bdl = bundles[st.name]
            ex1 = evaluate_policy_rb_crn(bdl, "exact_1step", device)
            bg0 = evaluate_policy_rb_crn(bdl, "bankgrid_0search", device)
            bg2 = evaluate_policy_rb_crn(bdl, "bankgrid_2step", device)
            fj_ps = [
                evaluate_policy_rb_crn(bdl, "fitted_joint_0search", device, fit_params=fit_params_by_seed[s])["board_scores"]
                for s in seeds
            ] if st.n_banks == 2 else []

            ps_map: dict[str, list[list[float]]] = {
                "lb_1step": [], "v0_0search": [], "ordinary_rl": [], "fixed_teacher": [], "self_learning": []
            }
            rep_sl = []
            for s in seeds:
                ps_map["lb_1step"].append(evaluate_policy_rb_crn(bdl, "lb_1step", device, bnet=bnets[s])["board_scores"])
                ps_map["v0_0search"].append(evaluate_policy_rb_crn(bdl, "neural_0search", device, bnet=bnets[s], pnet=v0_nets[s])["board_scores"])
                ps_map["ordinary_rl"].append(evaluate_policy_rb_crn(bdl, "neural_0search", device, bnet=bnets[s], pnet=rl_nets[s])["board_scores"])
                ps_map["fixed_teacher"].append(evaluate_policy_rb_crn(bdl, "neural_0search", device, bnet=bnets[s], pnet=ft_nets[s])["board_scores"])
                sl_r = evaluate_policy_rb_crn(bdl, "neural_0search", device, bnet=bnets[s], pnet=sl_nets[s])
                ps_map["self_learning"].append(sl_r["board_scores"])
                rep_sl.append(sl_r["step2_repeat_rate"])

            def m_ps(arrs: list[list[float]]) -> float:
                return statistics.mean(statistics.mean(a) for a in arrs)

            sl_m = m_ps(ps_map["self_learning"])
            ft_m = m_ps(ps_map["fixed_teacher"])
            rl_m = m_ps(ps_map["ordinary_rl"])
            v0_m = m_ps(ps_map["v0_0search"])
            lb1_m = m_ps(ps_map["lb_1step"])

            # Paired CIs (SL vs FixedTeacher, SL vs BankGrid-2Step)
            diff_sl_ft = [[ps_map["self_learning"][si][i] - ps_map["fixed_teacher"][si][i] for i in range(st.n_boards)] for si in range(len(seeds))]
            if len(seeds) >= 2:
                _, c_lo_ft, c_hi_ft = crossed_seed_board_bootstrap_ci(diff_sl_ft, [0.0] * st.n_boards)
                _, c_lo_bg, c_hi_bg = crossed_seed_board_bootstrap_ci(ps_map["self_learning"], bg2["board_scores"])
                _, t_lo_ft, t_hi_ft = seed_level_paired_t_ci(diff_sl_ft, [0.0] * st.n_boards)
                _, t_lo_bg, t_hi_bg = seed_level_paired_t_ci(ps_map["self_learning"], bg2["board_scores"])
            else:
                _, c_lo_ft, c_hi_ft = paired_bootstrap_ci(diff_sl_ft[0])
                diff_sl_bg0 = [a - b for a, b in zip(ps_map["self_learning"][0], bg2["board_scores"])]
                _, c_lo_bg, c_hi_bg = paired_bootstrap_ci(diff_sl_bg0)
                t_lo_ft, t_hi_ft = c_lo_ft, c_hi_ft
                t_lo_bg, t_hi_bg = c_lo_bg, c_hi_bg

            row = {
                "split": split_name,
                "suite": st.name,
                "n_boards": st.n_boards,
                "eval_mc": st.eval_mc,
                "digest": bdl["digest"],
                "exact_1step_ret": round(ex1["mean_return"], 5),
                "bankgrid_0search_ret": round(bg0["mean_return"], 5),
                "bankgrid_2step_ret": round(bg2["mean_return"], 5),
                "fitted_joint_0search_ret": round(m_ps(fj_ps), 5) if fj_ps else "",
                "lb_1step_ret": round(lb1_m, 5),
                "v0_0search_ret": round(v0_m, 5),
                "ordinary_rl_ret": round(rl_m, 5),
                "fixed_teacher_ret": round(ft_m, 5),
                "self_learning_ret": round(sl_m, 5),
                "delta_sl_vs_fixed_pp": round((sl_m - ft_m) * 100.0, 3),
                "ci95_crossed_sl_vs_fixed_pp": _fmt_ci(c_lo_ft, c_hi_ft),
                "ci95_seed_t_sl_vs_fixed_pp": _fmt_ci(t_lo_ft, t_hi_ft),
                "delta_sl_vs_bankgrid2_pp": round((sl_m - bg2["mean_return"]) * 100.0, 3),
                "ci95_crossed_sl_vs_bankgrid2_pp": _fmt_ci(c_lo_bg, c_hi_bg),
                "ci95_seed_t_sl_vs_bankgrid2_pp": _fmt_ci(t_lo_bg, t_hi_bg),
                "sl_step2_repeat_rate": round(statistics.mean(rep_sl), 4),
            }
            rows_out.append(row)
            raw_out[st.name] = {
                "digest": bdl["digest"],
                "exact_1step": ex1["board_scores"],
                "bankgrid_0search": bg0["board_scores"],
                "bankgrid_2step": bg2["board_scores"],
                "per_seed": {k: {str(s): v for s, v in zip(seeds, arrs)} for k, arrs in ps_map.items()},
            }
            print(
                f"  {st.name:22s} | BG0={bg0['mean_return']*100:5.2f}% | BG2={bg2['mean_return']*100:5.2f}% | "
                f"LB1={lb1_m*100:5.2f}% | RL={rl_m*100:5.2f}% | FT={ft_m*100:5.2f}% | SL={sl_m*100:5.2f}% "
                f"(SL-FT={row['delta_sl_vs_fixed_pp']:+5.2f} pp {row['ci95_crossed_sl_vs_fixed_pp']})",
                flush=True,
            )
        return rows_out, raw_out

    dev_rows, dev_raw = eval_split("dev64", dev_suites, dev_bundles)
    write_csv(out_dir / "part4_dev64_comparison.csv", dev_rows)
    (out_dir / "part4_dev64_boards.json").write_text(json.dumps(dev_raw, indent=2), encoding="utf-8")

    confirm_bundles = {st.name: build_suite_crn_bundle(st) for st in confirm_suites}
    conf_rows, conf_raw = eval_split("confirm128", confirm_suites, confirm_bundles)
    write_csv(out_dir / "part4_confirm128_comparison.csv", conf_rows)
    (out_dir / "part4_confirm128_boards.json").write_text(json.dumps(conf_raw, indent=2), encoding="utf-8")

    summary = {
        "device": str(device),
        "smoke": smoke,
        "seeds": seeds,
        "belief_steps": belief_steps,
        "v0_steps": v0_steps,
        "rounds": n_rounds,
        "steps_per_round": steps_per_round,
        "chosen_lookahead_depth": chosen_depth,
        "total_wall_sec": round(time.perf_counter() - t_all0, 2),
        "checkpoint_hashes": ckpt_hashes,
        "confirm128_rows": conf_rows,
    }
    (out_dir / "stage2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if args.zip_out:
        zp = bundle_results_zip(out_dir, Path(args.zip_out).resolve())
        print(f"\n[Bundle] Wrote complete results archive: {zp} ({zp.stat().st_size / 1e6:.2f} MB)", flush=True)

    print(f"\n=== Stage 2 Cloud Pipeline Complete in {summary['total_wall_sec']:.1f}s ===", flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="TinyScientist Stage 2 Cloud GPU Pipeline")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.add_argument("--zip-out", default="")
    p.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    p.add_argument("--belief-steps", type=int, default=6000)
    p.add_argument("--v0-steps", type=int, default=200)
    p.add_argument("--rounds", type=int, default=12)
    p.add_argument("--steps-per-round", type=int, default=120)
    p.add_argument("--lookahead-depth", type=int, default=0, help="0=auto from Step-0 diagnostic, 1 or 2 to force")
    p.add_argument("--force-retrain", action="store_true")
    p.add_argument("--smoke", action="store_true", help="Fast ~3s CPU end-to-end verification")
    args = p.parse_args()
    run_stage2_pipeline(args)


if __name__ == "__main__":
    main()
