"""Phase B4/B5 Neural Architectures for Variable-Size Noisy Probabilistic Experimentation.

1. `NoisyAxialBeliefNet` (~195K params):
   - 2D permutation-equivariant Axial Transformer over arbitrary (R, C) boards with repeated
     noisy observation counts `(n0, n1)` and per-probe sensor flip rates `eps_r in [0, 0.35]`.
   - Zero hardcoded Bayesian likelihoods: learns log-odds belief tracking from raw observations.
   - Outputs `(row_logits, col_logits, cells)`.

2. `NoisyAxialPlanner` (~128K params):
   - 2-block Axial Planning Transformer on top of frozen `NoisyAxialBeliefNet` cell states.
   - Outputs:
       - `action_logits` `(B, R + 1)`: scores for all R probes PLUS explicit `STOP / COMMIT` (index R)
       - `value_pred` `(B,)`: objective-aligned expected terminal Bayes-risk value E[1[h_hat==h] - lambda*cost]
"""

from __future__ import annotations

import torch
from torch import nn

from src.models import TransformerBlock, binary_entropy
from src.noisy_envs import exact_mutual_information_batch, voi_scores_batch


class NoisyAxialBeliefNet(nn.Module):
    """Variable-size 2D Axial Belief Transformer for noisy, repeatable observations."""

    def __init__(self, d: int = 64, ff: int = 160, depth: int = 3):
        super().__init__()
        self.d = d
        # Raw cell features (7): [m_rc, n0/4, n1/4, (n1-n0)/4, observed_any, eps_r, 1-2*eps_r]
        self.embed = nn.Linear(7, d)
        self.body = nn.Sequential(*[TransformerBlock(d, ff, axial=True) for _ in range(depth)], nn.LayerNorm(d))
        self.row_head = nn.Linear(d, 1)
        self.col_head = nn.Linear(d, 1)

    def encode_cells(
        self,
        m: torch.Tensor,
        n0: torch.Tensor,
        n1: torch.Tensor,
        eps: torch.Tensor,
    ) -> torch.Tensor:
        b, r, c = m.shape
        n0_f = n0.float() / 4.0
        n1_f = n1.float() / 4.0
        diff_f = (n1 - n0).float() / 4.0
        seen_f = ((n0 + n1) > 0).float()
        eps_f = eps.float()
        rel_f = 1.0 - 2.0 * eps_f
        row_feats = torch.stack((n0_f, n1_f, diff_f, seen_f, eps_f, rel_f), dim=-1)  # (B, R, 6)
        feats = torch.cat((m.float().unsqueeze(-1), row_feats[:, :, None, :].expand(b, r, c, 6)), dim=-1)
        return self.body(self.embed(feats))

    def forward_with_cells(
        self,
        m: torch.Tensor,
        n0: torch.Tensor,
        n1: torch.Tensor,
        eps: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cells = self.encode_cells(m, n0, n1, eps)
        row_logits = self.row_head(cells.mean(dim=2)).squeeze(-1)
        col_logits = self.col_head(cells.mean(dim=1)).squeeze(-1)
        return row_logits, col_logits, cells

    def forward(
        self,
        m: torch.Tensor,
        n0: torch.Tensor,
        n1: torch.Tensor,
        eps: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        row_logits, col_logits, _ = self.forward_with_cells(m, n0, n1, eps)
        return row_logits, col_logits


class NoisyAxialPlanner(nn.Module):
    """Unified Variable-Size Action Ranking + Explicit STOP/COMMIT + Value Network."""

    def __init__(self, d_cell: int = 64, d_plan: int = 64, ff: int = 128, n_blocks: int = 2):
        super().__init__()
        # Per-cell inputs: cells (d_cell) + [m_rc, cost/2, budget/5, lam*10, eps, n0/4, n1/4, legal, col_prob, max_cp, learned_mi, learned_voi]
        self.in_proj = nn.Linear(d_cell + 12, d_plan)
        self.blocks = nn.Sequential(
            *[TransformerBlock(d_plan, ff, axial=True) for _ in range(n_blocks)],
            nn.LayerNorm(d_plan),
        )
        self.probe_head = nn.Linear(d_plan, 1)
        # Dedicated norm-matched encoder for size/budget/noise/cost context scalars so they aren't drowned by ||g||!
        self.ctx_enc = nn.Sequential(
            nn.Linear(10, 32),
            nn.SiLU(),
            nn.LayerNorm(32),
        )
        self.stop_head = nn.Sequential(
            nn.Linear(d_plan + 32, d_plan),
            nn.SiLU(),
            nn.Linear(d_plan, 1),
        )
        # Mild negative initial bias so untrained policies explore probes rather than stopping at t=0
        nn.init.constant_(self.stop_head[-1].bias, -1.5)
        self.value_head = nn.Sequential(
            nn.Linear(d_plan + 32, d_plan),
            nn.SiLU(),
            nn.Linear(d_plan, 1),
        )

    def forward(
        self,
        m: torch.Tensor,
        n0: torch.Tensor,
        n1: torch.Tensor,
        eps: torch.Tensor,
        cells: torch.Tensor,
        row_prob: torch.Tensor,
        col_prob: torch.Tensor,
        costs: torch.Tensor,
        budget: torch.Tensor,
        cost_penalty: torch.Tensor,
        legal_probes: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(all_action_logits (B, R+1), value_pred (B,))`.

        Index `0..R-1` corresponds to probing row `r`; index `R` corresponds to `STOP / COMMIT`.
        """
        b, r, c, _ = cells.shape
        learned_mi_cost = exact_mutual_information_batch(row_prob, eps) / costs.float()  # LEARNED row_prob only
        # Scale-invariant 1-step VOI (multiplied by C so signal stays O(1) across 6x6..32x32!)
        learned_voi_scaled = voi_scores_batch(m, col_prob, eps, costs, cost_penalty) * float(c)
        max_cp = col_prob.max(dim=-1).values  # (B,)
        cp_clamped = col_prob.clamp_min(1e-7)
        post_ent = -(cp_clamped * cp_clamped.log()).sum(dim=-1) / max(float(torch.tensor(c).float().log()), 1.0)

        row_feats = torch.stack(
            (
                costs.float() / 2.0,
                budget[:, None].expand(b, r).float() / 5.0,
                cost_penalty[:, None].expand(b, r).float() * 10.0,
                eps.float(),
                n0.float() / 4.0,
                n1.float() / 4.0,
                legal_probes.float(),
                max_cp[:, None].expand(b, r),
                learned_mi_cost,
                learned_voi_scaled,
            ),
            dim=-1,
        )  # (B, R, 10)

        cell_in = torch.cat(
            (
                cells,
                m.float().unsqueeze(-1),
                row_feats[:, :, None, :].expand(b, r, c, 10),
                col_prob[:, None, :, None].expand(b, r, c, 1),
            ),
            dim=-1,
        )
        h = self.blocks(self.in_proj(cell_in))
        probe_logits = self.probe_head(h.mean(dim=2)).squeeze(-1)  # (B, R)

        # Global pooled representation (detached so STOP/value gradients never pollute probe ranking trunk!)
        g = h.mean(dim=(1, 2)).detach()  # (B, d_plan)
        inv_c = torch.full_like(max_cp, 1.0 / float(max(c, 1)))
        log_c = torch.full_like(max_cp, float(torch.tensor(float(max(c, 2))).log()) / 4.0)
        cap_ratio = (torch.pow(2.0, budget.float().clamp_max(8.0)) / float(max(c, 1))).clamp_max(1.0)
        mean_eps = eps.float().mean(dim=-1)
        min_eps_leg = eps.float().masked_fill(~legal_probes, 1.0).min(dim=-1).values.clamp_max(0.5)
        best_voi_raw = (learned_voi_scaled / float(max(c, 1))).masked_fill(~legal_probes, -0.5).max(dim=-1).values.clamp(-0.5, 1.0)
        ctx_raw = torch.stack(
            (
                max_cp,
                post_ent,
                budget.float() / 5.0,
                cost_penalty.float() * 10.0,
                inv_c * 8.0,
                log_c,
                cap_ratio,
                mean_eps * 4.0,
                min_eps_leg * 4.0,
                best_voi_raw * 4.0,
            ),
            dim=-1,
        )
        g_ctx = torch.cat((g, self.ctx_enc(ctx_raw)), dim=-1)
        stop_logit = self.stop_head(g_ctx)  # (B, 1)
        value_pred = self.value_head(g_ctx).squeeze(-1)  # (B,)
        all_logits = torch.cat((probe_logits, stop_logit), dim=-1)  # (B, R + 1)
        return all_logits, value_pred
