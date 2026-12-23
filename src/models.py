"""Neural architectures for TinyScientist:
- Phase A: FlatCausalNet (baseline) vs. AxialBeliefNet (permutation-equivariant 2D Axial Transformer)
- Phase B0: MarginalPolicyHead (negative-control baseline using only row marginals)
- Phase B1: PairwisePolicyHead (depth-2 pair MLP baseline) vs. AxialPlanner (2-block Axial Planning Transformer)
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from src.envs import K

HEADS = 4


class Attention(nn.Module):
    def __init__(self, d: int, causal: bool):
        super().__init__()
        self.causal = causal
        self.norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        if causal:
            size = d // HEADS
            phase = torch.arange(96)[:, None] * 10000.0 ** (-torch.arange(0, size, 2).float() / size)
            self.register_buffer("cos", phase.cos())
            self.register_buffer("sin", phase.sin())

    def rotate(self, z: torch.Tensor) -> torch.Tensor:
        left, right = z.chunk(2, -1)
        c, s = self.cos[: z.shape[2]], self.sin[: z.shape[2]]
        return torch.cat((left * c - right * s, left * s + right * c), -1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, t, 3, HEADS, d // HEADS).permute(2, 0, 3, 1, 4).unbind()
        if self.causal:
            q, k = self.rotate(q), self.rotate(k)
        z = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        return x + self.out(z.transpose(1, 2).reshape(b, t, d))


class TransformerBlock(nn.Module):
    def __init__(self, d: int, ff: int, axial: bool):
        super().__init__()
        self.axial = axial
        if axial:
            self.over_rows = Attention(d, causal=False)
        self.attn = Attention(d, causal=not axial)
        self.proj = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * ff, bias=False))
        self.down = nn.Linear(ff, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.axial:
            b, r, c, d = x.shape
            x = self.over_rows(x.transpose(1, 2).reshape(b * c, r, d)).reshape(b, c, r, d).transpose(1, 2)
            x = self.attn(x.reshape(b * r, c, d)).reshape(b, r, c, d)
        else:
            x = self.attn(x)
        gate, val = self.proj(x).chunk(2, -1)
        return x + self.down(F.silu(gate) * val)


class BeliefNetwork(nn.Module):
    """Phase A belief predictor supporting both `flat` (1D causal + RoPE) and `axial` (2D equivariant)."""

    def __init__(self, arch: str = "axial", size: str = "small"):
        super().__init__()
        self.arch = arch
        self.axial = arch == "axial"
        d, ff, n_axial, n_flat = (64, 160, 3, 4) if size == "small" else (128, 352, 5, 6)
        self.d = d
        self.embed = nn.Linear(5, d) if self.axial else nn.Embedding(3 + K, d)
        depth = n_axial if self.axial else n_flat
        self.body = nn.Sequential(*[TransformerBlock(d, ff, self.axial) for _ in range(depth)], nn.LayerNorm(d))
        if self.axial:
            self.row = nn.Linear(d, 1)
            self.col = nn.Linear(d, 1)
        else:
            self.head = nn.Linear(d, 2 * K)

    def encode_cells(self, m: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        """Return (B, R, C, d) cell embeddings for the Axial model (zero lookahead, unit cost)."""
        assert self.axial, "encode_cells is only defined for the axial architecture"
        local = torch.stack((torch.ones_like(obs), obs >= 0, obs == 0, obs == 1), -1)
        features = torch.cat((m[..., None], local[:, :, None, :].expand(-1, -1, m.size(2), -1)), -1)
        return self.body(self.embed(features.float()))

    def forward_with_cells(self, m: torch.Tensor, obs: torch.Tensor):
        """Return (row_logits, col_logits, cell_states) for the Axial model."""
        x = self.encode_cells(m, obs)
        return self.row(x.mean(2)).squeeze(-1), self.col(x.mean(1)).squeeze(-1), x

    def forward(self, m: torch.Tensor, a: torch.Tensor | None, obs: torch.Tensor):
        if self.axial:
            row_logits, col_logits, _ = self.forward_with_cells(m, obs)
            return row_logits, col_logits
        assert a is not None
        seq = torch.stack((a + 3, obs.gather(1, a), torch.full_like(a, 2)), -1).flatten(1)
        tokens = torch.cat((m.flatten(1), m.new_full((len(m), 1), 2), seq), 1)
        return self.head(self.body(self.embed(tokens))[:, -1]).chunk(2, -1)


def binary_entropy(prob: torch.Tensor) -> torch.Tensor:
    z = torch.maximum(prob, 1.0 - prob).clamp(0.5, 1.0 - 1e-7)
    return -z * z.log() - (1.0 - z) * (1.0 - z).log()


class MarginalPolicyHead(nn.Module):
    """Phase B0 negative-control head: sees only scalar row marginals, costs, and budget."""

    def __init__(self, prior_scale: float = 0.0):
        super().__init__()
        self.prior_scale = prior_scale
        self.local = nn.Sequential(nn.Linear(3, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
        self.out = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(
        self,
        m: torch.Tensor,
        obs: torch.Tensor,
        cells: torch.Tensor,
        row_prob: torch.Tensor,
        col_prob: torch.Tensor,
        costs: torch.Tensor,
        budget: torch.Tensor,
        legal: torch.Tensor,
    ) -> torch.Tensor:
        del m, obs, cells, col_prob
        b_norm = budget[:, None].expand_as(row_prob).float() / 4.0
        c_norm = costs.float() / 2.0

        def embed(p: torch.Tensor) -> torch.Tensor:
            return self.local(torch.stack([p, c_norm, b_norm], -1))

        row = 0.5 * (embed(row_prob) + embed(1.0 - row_prob))
        ctx = (row * legal[:, :, None]).sum(1, keepdim=True) / max(row.size(1), 1)
        scores = self.out(torch.cat([row, ctx.expand_as(row)], -1)).squeeze(-1)
        if self.prior_scale:
            scores = scores + self.prior_scale * binary_entropy(row_prob) / costs.float()
        return scores


class PairwisePolicyHead(nn.Module):
    """Phase B1-Orig baseline: depth-2 pairwise (i, j, c) MLP over frozen cell embeddings."""

    def __init__(self, d_cell: int = 64, d_pair: int = 48, d_proj: int = 24):
        super().__init__()
        self.d_proj = d_proj
        # Per-pair cell features: cell_i (d_proj), cell_j (d_proj), bit_i, bit_j, cost_i, cost_j, budget, col_prob
        self.cell_proj = nn.Linear(d_cell, d_proj)
        self.pair_mlp = nn.Sequential(
            nn.Linear(d_proj * 2 + 6, d_pair),
            nn.SiLU(),
            nn.Linear(d_pair, d_pair),
            nn.SiLU(),
        )
        self.attn_over_j = Attention(d_pair, causal=False)
        self.out = nn.Sequential(nn.LayerNorm(d_pair), nn.Linear(d_pair, 1))

    def forward(
        self,
        m: torch.Tensor,
        obs: torch.Tensor,
        cells: torch.Tensor,
        row_prob: torch.Tensor,
        col_prob: torch.Tensor,
        costs: torch.Tensor,
        budget: torch.Tensor,
        legal: torch.Tensor,
        row_chunk: int = 4,
    ) -> torch.Tensor:
        del obs, row_prob
        b, r, c, _ = cells.shape
        dp = self.d_proj
        z = self.cell_proj(cells)  # (B, R, C, dp)

        # Factorized first linear projection + row chunking: exact algebraic equivalent of
        # concatenating [zi, zj, bi, bj, ci, cj, bg, cp] without materializing (B, R, R, C, 2*dp+6).
        lin0 = self.pair_mlp[0]
        w = lin0.weight  # (d_pair, 2*dp + 6)
        bias = lin0.bias
        w_i = torch.cat((w[:, :dp], w[:, 2 * dp : 2 * dp + 1]), dim=1)       # (d_pair, dp + 1)
        w_j = torch.cat((w[:, dp : 2 * dp], w[:, 2 * dp + 1 : 2 * dp + 2]), dim=1)
        w_ci = w[:, 2 * dp + 2]
        w_cj = w[:, 2 * dp + 3]
        w_bg = w[:, 2 * dp + 4]
        w_cp = w[:, 2 * dp + 5]

        m_f = m.float().unsqueeze(-1)
        zc = torch.cat((z, m_f), dim=-1)  # (B, R, C, dp + 1)
        c_norm = costs.float() / 2.0      # (B, R)

        h_i = F.linear(zc, w_i) + c_norm[:, :, None, None] * w_ci
        h_j = F.linear(zc, w_j) + c_norm[:, :, None, None] * w_cj
        shared = (budget.float() / 4.0)[:, None, None] * w_bg + col_prob[:, :, None] * w_cp
        if bias is not None:
            shared = shared + bias
        h_j = h_j + shared[:, None, :, :]  # (B, R, C, d_pair)

        tail = self.pair_mlp[1:]
        step = r if r <= 8 else max(1, row_chunk)
        chunks = []
        for i0 in range(0, r, step):
            i1 = min(r, i0 + step)
            pre = h_i[:, i0:i1, None, :, :] + h_j[:, None, :, :, :]  # (B, ci, R, C, d_pair)
            chunks.append(tail(pre).mean(dim=3))
        pair_feat = torch.cat(chunks, dim=1)  # (B, R, R, d_pair)

        # Mask illegal j rows softly via zeroing before attention pooling
        j_mask = legal[:, None, :, None].float()
        pair_feat = pair_feat * j_mask
        attended = self.attn_over_j(pair_feat.reshape(b * r, r, -1)).reshape(b, r, r, -1)
        pooled = (attended * j_mask).sum(dim=2) / j_mask.sum(dim=2).clamp_min(1.0)
        return self.out(pooled).squeeze(-1)


class AxialPlanner(nn.Module):
    """Upgraded Phase B1 Planner: 2 permutation-equivariant Axial Planning Blocks on frozen cells.

    Captures depth-2, depth-3, and depth-4 cross-probe synergies and exact mixed-cost budget
    interactions using pure row/column self-attention—zero DP labels, zero hardcoded planning rules.
    """

    def __init__(self, d_cell: int = 64, d_plan: int = 64, ff: int = 128, n_blocks: int = 2):
        super().__init__()
        # Inputs per cell (r, c): frozen cell (64) + [m_rc, cost_r/2, budget/4, legal_r, obs_r>=0, col_prob_c, row_ent_r]
        self.in_proj = nn.Linear(d_cell + 7, d_plan)
        self.blocks = nn.Sequential(
            *[TransformerBlock(d_plan, ff, axial=True) for _ in range(n_blocks)],
            nn.LayerNorm(d_plan),
        )
        self.head = nn.Linear(d_plan, 1)

    def forward(
        self,
        m: torch.Tensor,
        obs: torch.Tensor,
        cells: torch.Tensor,
        row_prob: torch.Tensor,
        col_prob: torch.Tensor,
        costs: torch.Tensor,
        budget: torch.Tensor,
        legal: torch.Tensor,
    ) -> torch.Tensor:
        b, r, c, _ = cells.shape
        ent = binary_entropy(row_prob)
        row_feats = torch.stack(
            (
                costs.float() / 2.0,
                budget[:, None].expand(b, r).float() / 4.0,
                legal.float(),
                (obs >= 0).float(),
                ent,
            ),
            dim=-1,
        )  # (B, R, 5)
        cell_in = torch.cat(
            (
                cells,
                m[..., None].float(),
                row_feats[:, :, None, :].expand(b, r, c, 5),
                col_prob[:, None, :, None].expand(b, r, c, 1),
            ),
            dim=-1,
        )
        h = self.blocks(self.in_proj(cell_in))
        return self.head(h.mean(dim=2)).squeeze(-1)
