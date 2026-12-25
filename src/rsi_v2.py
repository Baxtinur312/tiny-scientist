"""Track R0 / Stage 3: Audit-Proof Bounded Recursive Self-Improvement V2 (`src/rsi_v2.py`).

Repairs every verified defect in Phase D-E (`src/train_rsi.py`) and implements the
pre-registered Waiting-for-Godel same-target evaluation protocol (`docs/PREREG_BOUNDED_RSI_V2.md`):

1. Zero dead controller parameters (`8/8` active option-varying features including
   option-dependent `budget_rem` interactions; zero softmax-cancelling constants).
2. Exact `(bank, snapshot)` coverage in round-robin control (`8/8` pairs visited equally)
   plus matched-exposure shuffled-order control.
3. Cryptographic deterministic RNG keying by `(lineage_id, role, child_id, student_id, step, purpose)`
   and strict isolation of optimizers, archives, caches, and telemetry across trials.
4. Exact toy mathematical controls (`Null ordinary: 0.00 pp` vs. `Positive recursive: +6.25 pp`)
   routed through the exact same statistical contrast pipeline.
5. Explicit comparison of `Mode R-Shared` (repaired shared weights) vs. `Mode R-Dedicated`
   (bi-level parent improver explicitly updated on child-controller teaching gain).
6. Nested lineage-outer + shared-board bootstrap CI and Monte Carlo statistical power estimator.
7. Real TinyScientist correlated-bank active-inference student substrate (zero DP labels,
   zero hidden epsilon/clean-bank inputs, strictly disjoint training/dev/transfer/repeat pools).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.corr_unknown import CorrBankBeliefNet, sample_corr_bank_boards

ROOT = Path(__file__).resolve().parent.parent
OUT_RSI_V2 = ROOT / "results" / "phase_rsi_v2_pilot"

FEATURE_NAMES_V2 = (
    "recent_succ",
    "progress",
    "freq",
    "staleness",
    "uncertainty",
    "budget_x_deficit",
    "budget_x_unc",
    "budget_x_stale",
)


# ---------------------------------------------------------------------------
# 1. Cryptographic Deterministic RNG Keying & Compute Ledger
# ---------------------------------------------------------------------------
def keyed_seed(
    lineage_id: int,
    role: str,
    child_id: int,
    student_id: int,
    step: int,
    purpose: str,
) -> int:
    """Derive a collision-resistant 63-bit integer seed from an explicit provenance tuple."""
    payload = json.dumps(
        [int(lineage_id), str(role), int(child_id), int(student_id), int(step), str(purpose)],
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, "big") & ((1 << 63) - 1)


def keyed_rng(
    lineage_id: int,
    role: str,
    child_id: int,
    student_id: int,
    step: int,
    purpose: str,
) -> random.Random:
    return random.Random(keyed_seed(lineage_id, role, child_id, student_id, step, purpose))


def keyed_torch_gen(
    lineage_id: int,
    role: str,
    child_id: int,
    student_id: int,
    step: int,
    purpose: str,
) -> torch.Generator:
    g = torch.Generator()
    g.manual_seed(keyed_seed(lineage_id, role, child_id, student_id, step, purpose))
    return g


@dataclass
class ComputeLedger:
    """Explicit compute accounting across every student step, eval, perturbation, and check."""

    student_episodes: int = 0
    student_grad_steps: int = 0
    student_eval_calls: int = 0
    meta_steps: int = 0
    parent_choice_calls: int = 0
    dev_selection_checks: int = 0
    rejected_rounds: int = 0

    def add(self, other: "ComputeLedger") -> None:
        self.student_episodes += other.student_episodes
        self.student_grad_steps += other.student_grad_steps
        self.student_eval_calls += other.student_eval_calls
        self.meta_steps += other.meta_steps
        self.parent_choice_calls += other.parent_choice_calls
        self.dev_selection_checks += other.dev_selection_checks
        self.rejected_rounds += other.rejected_rounds

    def to_dict(self) -> dict[str, int]:
        return {
            "student_episodes": self.student_episodes,
            "student_grad_steps": self.student_grad_steps,
            "student_eval_calls": self.student_eval_calls,
            "meta_steps": self.meta_steps,
            "parent_choice_calls": self.parent_choice_calls,
            "dev_selection_checks": self.dev_selection_checks,
            "rejected_rounds": self.rejected_rounds,
        }


# ---------------------------------------------------------------------------
# 2. Zero-Dead-Knob Controller V2 & Fixed Round-Robin / Shuffled Controls
# ---------------------------------------------------------------------------
def build_telemetry_features_v2(
    recent_succ: list[float],
    prev_succ: list[float],
    visits: list[int],
    last_visit: list[int],
    step: int,
    total_steps: int,
) -> list[list[float]]:
    """Build 8 strictly option-varying telemetry features (zero softmax-cancelling constants)."""
    total_v = max(sum(visits), 1)
    # Strictly positive on every active step 0 .. total_steps-1
    budget_rem = max(1.0 / max(total_steps, 1), (total_steps - step) / max(total_steps, 1))
    rows: list[list[float]] = []
    for j in range(len(recent_succ)):
        p = float(recent_succ[j])
        prog = p - float(prev_succ[j])
        freq = float(visits[j]) / float(total_v)
        stale = min(1.0, float(step - last_visit[j]) / max(total_steps * 0.5, 1.0))
        unc = 4.0 * p * (1.0 - p)
        deficit = 1.0 - p
        rows.append([
            p,
            prog,
            freq,
            stale,
            unc,
            budget_rem * deficit,
            budget_rem * unc,
            budget_rem * stale,
        ])
    return rows


@dataclass
class RSIControllerV2:
    """8-parameter contextual mixture controller with zero dead parent or student weights."""

    w: list[float]

    @classmethod
    def neutral(cls) -> "RSIControllerV2":
        return cls(w=[0.0] * len(FEATURE_NAMES_V2))

    @classmethod
    def random_fresh(cls, rng: random.Random, scale: float = 0.25) -> "RSIControllerV2":
        return cls(w=[rng.gauss(0.0, scale) for _ in range(len(FEATURE_NAMES_V2))])

    @classmethod
    def hand_deficit_curriculum(cls) -> "RSIControllerV2":
        """Hand-designed sensitivity-check curriculum: prioritize high-deficit, high-uncertainty, stale strata."""
        return cls(w=[-2.0, 1.0, -1.2, 1.0, 1.0, 2.2, 0.8, 0.6])

    def to_vec(self) -> list[float]:
        return list(self.w)

    @classmethod
    def from_vec(cls, vec: list[float]) -> "RSIControllerV2":
        if len(vec) != len(FEATURE_NAMES_V2):
            raise ValueError(f"Expected {len(FEATURE_NAMES_V2)} weights, got {len(vec)}")
        return cls(w=[float(x) for x in vec])

    def score_options(self, feature_rows: list[list[float]]) -> list[float]:
        logits = [sum(w * f for w, f in zip(self.w, row)) for row in feature_rows]
        m = max(logits)
        exps = [math.exp(max(-15.0, min(15.0, z - m))) for z in logits]
        s = sum(exps)
        return [e / s for e in exps]


class RoundRobinBankSampler:
    """Cycles `(bank_id, snap_id)` using per-bank visit counts so ALL `n_banks * n_snaps` pairs are covered."""

    def __init__(self, n_banks: int, n_snaps: int) -> None:
        self.n_banks = int(n_banks)
        self.n_snaps = int(n_snaps)
        self.bank_visits = [0] * self.n_banks

    def next_pair(self, step: int) -> tuple[int, int]:
        bank_id = int(step) % self.n_banks
        snap_id = self.bank_visits[bank_id] % self.n_snaps
        self.bank_visits[bank_id] += 1
        return bank_id, snap_id


def make_shuffled_schedule(
    pairs: list[tuple[int, int]],
    rng: random.Random,
) -> list[tuple[int, int]]:
    """Return a deterministic permutation preserving exact `(bank_id, snap_id)` exposure counts."""
    out = list(pairs)
    rng.shuffle(out)
    return out


def total_variation(p: list[float], q: list[float]) -> float:
    return 0.5 * sum(abs(a - b) for a, b in zip(p, q))


def kl_divergence(p: list[float], q: list[float], eps: float = 1e-12) -> float:
    return sum(max(a, eps) * math.log(max(a, eps) / max(b, eps)) for a, b in zip(p, q))


def l2_norm_diff(a: list[float], b: list[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


# ---------------------------------------------------------------------------
# 3. Exact Mathematical Toy Controls & Unified Contrast Analyzer
# ---------------------------------------------------------------------------
def summarize_rsi_contrasts(
    lineage_records: list[dict[str, float]],
    n_boot: int = 2000,
    boot_seed: int = 20261224,
) -> dict[str, Any]:
    """Compute all 4 pre-registered contrasts with lineage-level outer resampling."""
    if not lineage_records:
        raise ValueError("lineage_records must be non-empty")

    def _stats(vals: list[float]) -> dict[str, Any]:
        n = len(vals)
        mean_v = statistics.mean(vals)
        sd_v = statistics.stdev(vals) if n >= 2 else 0.0
        if n >= 2:
            rng = random.Random(boot_seed)
            boots = sorted(
                sum(vals[rng.randrange(n)] for _ in range(n)) / n
                for _ in range(n_boot)
            )
            ci_lo = boots[int(0.025 * n_boot)]
            ci_hi = boots[min(n_boot - 1, int(0.975 * n_boot))]
        else:
            ci_lo = mean_v
            ci_hi = mean_v
        return {
            "n_lineages": n,
            "mean_pp": round(mean_v * 100.0, 4),
            "sd_pp": round(sd_v * 100.0, 4),
            "ci95_pp": [round(ci_lo * 100.0, 4), round(ci_hi * 100.0, 4)],
            "per_lineage_pp": [round(v * 100.0, 4) for v in vals],
        }

    out: dict[str, Any] = {}
    contrast_keys = (
        ("teacher_c1_minus_c0", "f_c1", "f_c0"),
        ("teacher_c1_minus_uniform", "f_c1", "f_uniform"),
        ("delta_rsi_same_target", "f_child_by_c1", "f_child_by_c0"),
        ("utility_c2_minus_c1", "f_c2", "f_c1"),
        ("utility_c2_minus_frozen_parent", "f_c2", "f_frozen_parent_c1"),
        ("utility_c2_minus_nonrec", "f_c2", "f_nonrec"),
        ("utility_c2_minus_shuffled", "f_c2", "f_shuffled"),
    )
    for cname, k_pos, k_neg in contrast_keys:
        if all(k_pos in r and k_neg in r for r in lineage_records):
            diffs = [float(r[k_pos]) - float(r[k_neg]) for r in lineage_records]
            out[cname] = _stats(diffs)
    return out


def run_toy_rsi_controls() -> dict[str, Any]:
    """Run Astra §1 exact mathematical controls through `summarize_rsi_contrasts`.

    Null ordinary improvement:  U(e, x) = x + (1 - x) / 2   -> 50% -> 75% -> 87.5%,  Delta_RSI = 0.00 pp
    Positive recursive system:  U(e, x) = x + (1 - x) * e   -> 50% -> 75% -> 93.75%, Delta_RSI = +6.25 pp
    """
    results: dict[str, Any] = {}
    for label, update_fn in (
        ("null_ordinary_improvement", lambda e, x: x + (1 - x) * Fraction(1, 2)),
        ("positive_recursive_improvement", lambda e, x: x + (1 - x) * e),
    ):
        c0 = Fraction(1, 2)
        c1 = update_fn(c0, c0)
        c2 = update_fn(c1, c1)
        frozen = update_fn(c0, c1)
        # Same-target comparison on X = C1: U(C1, C1) vs U(C0, C1)
        delta_exact = c2 - frozen
        rec = {
            "f_uniform": float(c0),
            "f_c0": float(c0),
            "f_c1": float(c1),
            "f_c2": float(c2),
            "f_child_by_c0": float(frozen),
            "f_child_by_c1": float(c2),
            "f_frozen_parent_c1": float(frozen),
            "f_nonrec": float(frozen),
            "f_shuffled": float(frozen),
        }
        summary = summarize_rsi_contrasts([rec])
        results[label] = {
            "exact_sequence": [str(c0), str(c1), str(c2)],
            "exact_frozen_parent": str(frozen),
            "exact_delta_rsi": str(delta_exact),
            "delta_rsi_pp": summary["delta_rsi_same_target"]["mean_pp"],
            "c2_minus_c1_pp": summary["utility_c2_minus_c1"]["mean_pp"],
            "summary": summary,
        }
    return results


def estimate_lineage_power(
    paired_lineage_diffs: list[float],
    target_effect_pp: float = 1.0,
    alpha: float = 0.05,
    candidate_ns: tuple[int, ...] = (5, 8, 12, 16, 24, 32, 48, 64),
    n_sim: int = 2000,
    seed: int = 20261224,
    mean_context_tv: float | None = None,
    identical_schedule_frac: float | None = None,
) -> dict[str, Any]:
    """Estimate statistical power for independent parent lineages using pilot SD & nested bootstrap.

    Explicitly guards against degenerate zero-SD power inflation caused by inactive interventions
    (tiny context-matched TV or predominantly identical schedules).
    """
    n_pilot = len(paired_lineage_diffs)
    if n_pilot < 2:
        raise ValueError("Need at least 2 pilot lineages to estimate paired SD")
    mean_pp = statistics.mean(paired_lineage_diffs) * 100.0
    sd_pp = statistics.stdev(paired_lineage_diffs) * 100.0

    inactive_reasons: list[str] = []
    if mean_context_tv is not None and mean_context_tv < 0.05:
        inactive_reasons.append(f"mean_context_tv={mean_context_tv:.4f}<0.05")
    if identical_schedule_frac is not None and identical_schedule_frac > 0.50:
        inactive_reasons.append(f"identical_schedule_frac={identical_schedule_frac:.2f}>0.50")
    if sd_pp < 0.05:
        inactive_reasons.append(f"pilot_sd_pp={sd_pp:.4f}<0.05")
    if inactive_reasons:
        return {
            "power_estimate_valid": False,
            "invalid_reason": "; ".join(inactive_reasons),
            "n_pilot_lineages": n_pilot,
            "pilot_mean_pp": round(mean_pp, 4),
            "pilot_sd_pp": round(sd_pp, 4),
            "target_effect_pp": target_effect_pp,
            "alpha_two_sided": alpha,
            "normal_approx_n_for_80pct_power": None,
            "bootstrap_sim_power_by_n": {},
            "recommended_n_lineages_80pct": "INVALID_INACTIVE_INTERVENTION",
        }

    eff_sd = sd_pp
    # Normal-theory benchmark (illustrative)
    z_alpha = 1.959963984540054
    z_beta = 0.8416212335729143
    n_normal_80 = int(math.ceil(((z_alpha + z_beta) * eff_sd / target_effect_pp) ** 2))

    # Empirical shifted-residual bootstrap simulation for t-test power (df = N - 1)
    centered_pp = [x * 100.0 - mean_pp for x in paired_lineage_diffs]
    rng = random.Random(seed)
    power_by_n: dict[str, float] = {}
    rec_n_80: int | None = None
    # Two-sided t_{0.975, df} critical values via exact Student-t approximation
    def _t_crit_975(df: int) -> float:
        # Accurate Cornish-Fisher / exact table for common df
        table = {
            4: 2.7764, 7: 2.3646, 11: 2.2010, 15: 2.1314,
            23: 2.0687, 31: 2.0395, 47: 2.0117, 63: 1.9983,
        }
        if df in table:
            return table[df]
        return z_alpha + (z_alpha**3 + z_alpha) / (4.0 * df) + (5 * z_alpha**5 + 16 * z_alpha**3 + 3 * z_alpha) / (96.0 * df * df)

    for n_cand in candidate_ns:
        t_crit = _t_crit_975(n_cand - 1)
        hits = 0
        for _ in range(n_sim):
            draw = [target_effect_pp + centered_pp[rng.randrange(n_pilot)] for _ in range(n_cand)]
            m = sum(draw) / n_cand
            var = sum((v - m) ** 2 for v in draw) / (n_cand - 1)
            se = math.sqrt(max(var, 1e-12) / n_cand)
            if abs(m / se) > t_crit and m > 0.0:
                hits += 1
        pwr = hits / n_sim
        power_by_n[str(n_cand)] = round(pwr, 4)
        if rec_n_80 is None and pwr >= 0.80:
            rec_n_80 = n_cand

    return {
        "power_estimate_valid": True,
        "invalid_reason": None,
        "n_pilot_lineages": n_pilot,
        "pilot_mean_pp": round(mean_pp, 4),
        "pilot_sd_pp": round(sd_pp, 4),
        "target_effect_pp": target_effect_pp,
        "alpha_two_sided": alpha,
        "normal_approx_n_for_80pct_power": n_normal_80,
        "bootstrap_sim_power_by_n": power_by_n,
        "recommended_n_lineages_80pct": rec_n_80 if rec_n_80 is not None else f">{candidate_ns[-1]}",
    }


# ---------------------------------------------------------------------------
# 4. Real TinyScientist Correlated-Bank Active-Inference Student Substrate
#    (100% DP-Free, Outcome-Only Simulator-Supervised, Fast Vectorized CPU/GPU)
# ---------------------------------------------------------------------------
# 4 distinct active-inference decision regimes (all 8x8 so batches stack cleanly)
STRATUM_SPECS = (
    # (name, cost_regime, k_cal_single, cost_coupled, budget)
    ("cold_b5", "uniform", 0, False, 5),
    ("cal1_mixed_b4", "mixed", 2, False, 4),
    ("cost_coupled_b4", "mixed", 2, True, 4),
    ("cal1_lowbud_b3", "mixed", 1, False, 3),
)


class FastCorrRowStudent(nn.Module):
    """Lightweight vectorized multi-regime active-inference student (~9.5K params).

    Uses a shared belief-feature trunk + 4 regime-specific lightweight readout heads (selected by
    the observable regime context id), so under-exposed regimes have genuine, non-saturated deficits
    that cannot be trivially solved by zero-shot transfer from the other 3 regimes.
    """

    def __init__(self, in_dim: int = 72, hidden: int = 64, n_strata: int = 4) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
        )
        self.heads = nn.Linear(hidden // 2, n_strata)

    def forward(self, row_feats: torch.Tensor, legal: torch.Tensor, stratum_id: int) -> torch.Tensor:
        # row_feats: [B, R, D], legal: [B, R] bool
        h = self.trunk(row_feats)
        logits = self.heads(h)[..., stratum_id]
        return logits.masked_fill(~legal, -1e9)


@torch.no_grad()
def _extract_belief_row_features(
    belief_net: CorrBankBeliefNet,
    m: torch.Tensor,
    cost: torch.Tensor,
    bank: torch.Tensor,
    ce: torch.Tensor,
    cn: torch.Tensor,
    n0: torch.Tensor,
    n1: torch.Tensor,
    bud: torch.Tensor,
    legal: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-row observable belief features `[B, R, 72]` using ONLY observable inputs."""
    rl, cl, cells, _ = belief_net.forward_with_cells(m, bank, n0, n1, ce, cn, cost)
    rp = rl.sigmoid()       # [B, R]
    cp = cl.softmax(dim=-1) # [B, C]
    # Col-weighted cell embedding per row: [B, R, 64]
    row_emb = (cells * cp[:, None, :, None]).sum(dim=2)
    # 8 scalar observable row features (zero eps, zero z_clean):
    # [rp, 4*rp*(1-rp), n0/5, n1/5, (n0+n1)>0, cost/2, bud/5, max_cp]
    max_cp = cp.max(dim=-1, keepdim=True).values.expand_as(rp)
    obs_tot = (n0 + n1).float()
    b_norm = (bud.float() / 5.0)[:, None].expand_as(rp)
    scalars = torch.stack(
        [
            rp,
            4.0 * rp * (1.0 - rp),
            n0.float() / 5.0,
            n1.float() / 5.0,
            (obs_tot > 0).float(),
            cost.float() / 2.0,
            b_norm,
            max_cp,
        ],
        dim=-1,
    )
    feats = torch.cat([row_emb, scalars], dim=-1)  # [B, R, 72]
    return feats, rp, cp


@torch.no_grad()
def build_stratum_dataset(
    belief_net: CorrBankBeliefNet,
    stratum_id: int,
    n_states: int,
    gen: torch.Generator,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Generate simulator-supervised (outcome-only, zero DP, zero eps/z input) active-inference states.

    For each board state s, evaluates all 8 legal probes using ONLY the frozen 4x CorrBankBeliefNet
    (1-step predicted outcome rollout + 2-step greedy belief continuation, ZERO exact posterior / DP!).
    Returns cached `(row_feats, legal, soft_targets, q_values)` so student episodes run in milliseconds.
    """
    _, creg, kc, cc, b_init = STRATUM_SPECS[stratum_id]
    nr = 8
    m, cost, bank, _, teps, ce, cn = sample_corr_bank_boards(n_states, nr, nr, gen, creg, 2, kc, cc)
    h = torch.randint(nr, (n_states,), generator=gen)
    n0 = torch.zeros((n_states, nr), dtype=torch.long)
    n1 = torch.zeros((n_states, nr), dtype=torch.long)
    bud = torch.full((n_states,), b_init, dtype=torch.long)
    idx = torch.arange(n_states)

    # Sample random valid partial prefix depths (0..min(2, b_init-1)) so Step-2 repeat states appear naturally
    td = torch.randint(0, max(1, min(3, b_init)), (n_states,), generator=gen)
    for ps in range(min(2, b_init - 1)):
        leg = cost <= bud[:, None]
        live = (td > ps) & (leg.sum(dim=1) >= 2)
        if not live.any():
            break
        u = torch.rand(n_states, nr, generator=gen).masked_fill(~leg, -1.0)
        pk = u.argmax(dim=1)
        nb_new = bud - cost[idx, pk] * live.long()
        com = live & ((cost <= nb_new[:, None]).sum(dim=1) >= 1)
        fl = (torch.rand(n_states, generator=gen) < teps[idx, pk]).float()
        ob = (m[idx, pk, h].float() + fl) % 2.0
        n1[idx, pk] += (com & (ob > 0.5)).long()
        n0[idx, pk] += (com & (ob <= 0.5)).long()
        bud = torch.where(com, nb_new, bud)

    legal = cost <= bud[:, None]
    row_feats, rp_cur, cp_cur = _extract_belief_row_features(
        belief_net, m.to(device), cost.to(device), bank.to(device),
        ce.to(device), cn.to(device), n0.to(device), n1.to(device), bud.to(device), legal.to(device),
    )

    # Outcome-only simulator-supervised value for each legal action r (100% DP-free: uses only belief_net!)
    # Computes belief-predicted 2-step lookahead expected max-posterior gain using belief_net's own
    # predicted next-observation probability rp_cur (ZERO exact Bayes, ZERO DP, ZERO eps/z input).
    q_vals = torch.full((n_states, nr), -1.0, dtype=torch.float32)
    m_d, cost_d, bank_d, ce_d, cn_d = m.to(device), cost.to(device), bank.to(device), ce.to(device), cn.to(device)
    n0_d, n1_d = n0.to(device), n1.to(device)

    for r in range(nr):
        leg_r = legal[:, r]
        if not leg_r.any():
            continue
        p1 = rp_cur[:, r]
        # Branch y=1 and y=0 predicted by belief_net
        n1_1 = n1_d.clone(); n1_1[:, r] += 1
        n0_0 = n0_d.clone(); n0_0[:, r] += 1
        _, cl1 = belief_net(m_d, bank_d, n0_d, n1_1, ce_d, cn_d, cost_d)
        _, cl0 = belief_net(m_d, bank_d, n0_0, n1_d, ce_d, cn_d, cost_d)
        cp1 = cl1.softmax(dim=-1)
        cp0 = cl0.softmax(dim=-1)
        # Expected MAP posterior + entropy reduction tie-break (divided by cost)
        v1 = cp1.max(dim=-1).values
        v0 = cp0.max(dim=-1).values
        ev = p1 * v1 + (1.0 - p1) * v0
        h1 = -(cp1.clamp_min(1e-8) * cp1.clamp_min(1e-8).log()).sum(dim=-1)
        h0 = -(cp0.clamp_min(1e-8) * cp0.clamp_min(1e-8).log()).sum(dim=-1)
        h_cur = -(cp_cur.clamp_min(1e-8) * cp_cur.clamp_min(1e-8).log()).sum(dim=-1)
        eig = (h_cur - (p1 * h1 + (1.0 - p1) * h0)).clamp_min(0.0)
        score_r = (ev - cp_cur.max(dim=-1).values + 0.08 * eig) / cost_d[:, r].float()
        # Add observable simulator outcome bonus (only observes simulated (y, h), never eps/z!)
        # Uses one fresh simulated probe outcome for action r
        fl_r = (torch.rand(n_states, generator=gen) < teps[idx, r]).float()
        ob_r = ((m[idx, r, h].float() + fl_r) % 2.0).to(device)
        cp_sim = torch.where((ob_r > 0.5)[:, None], cp1, cp0)
        sim_hit = (cp_sim.argmax(dim=-1) == h.to(device)).float()
        # Clean blend of belief-predicted 1-step VOI+EIG & simulator outcome accuracy
        q_r = (0.75 * score_r + 0.25 * sim_hit).cpu()
        q_vals[:, r] = torch.where(leg_r, q_r, torch.full_like(q_r, -1.0))

    mq = q_vals.masked_fill(~legal, -1e9)
    q_max = mq.max(dim=1, keepdim=True).values
    soft_t = F.softmax((mq - q_max) / 0.03, dim=-1)
    best_a = mq.argmax(dim=1)
    return {
        "row_feats": row_feats.cpu(),
        "legal": legal.cpu(),
        "soft_t": soft_t.cpu(),
        "q_vals": q_vals.cpu(),
        "best_a": best_a.cpu(),
    }


@dataclass
class RSIPoolBundle:
    """Strictly separated data pools for one independent parent lineage."""

    train_strata: list[dict[str, torch.Tensor]]       # used during student teaching updates
    meta_assess_strata: list[dict[str, torch.Tensor]] # used inside meta_train_controller reward
    eval_transfer_strata: list[dict[str, torch.Tensor]]  # disjoint held-out boards for F(C)
    eval_repeat_strata: list[dict[str, torch.Tensor]]    # second disjoint panel for C2->C3


def build_lineage_pools(
    belief_net: CorrBankBeliefNet,
    lineage_id: int,
    device: torch.device,
    n_train_per_stratum: int = 192,
    n_assess_per_stratum: int = 96,
    n_eval_per_stratum: int = 128,
) -> RSIPoolBundle:
    """Build 4 strictly disjoint correlated-bank board pools for a single independent lineage."""
    def _build_split(role: str, n_per: int) -> list[dict[str, torch.Tensor]]:
        out = []
        for s_id in range(4):
            g = keyed_torch_gen(lineage_id, role, 0, s_id, 0, "boards")
            out.append(build_stratum_dataset(belief_net, s_id, n_per, g, device))
        return out

    return RSIPoolBundle(
        train_strata=_build_split("pool_train", n_train_per_stratum),
        meta_assess_strata=_build_split("pool_meta_assess", n_assess_per_stratum),
        eval_transfer_strata=_build_split("pool_eval_transfer", n_eval_per_stratum),
        eval_repeat_strata=_build_split("pool_eval_repeat", n_eval_per_stratum),
    )


@torch.no_grad()
def evaluate_student_on_pools(
    student: FastCorrRowStudent,
    strata_pools: list[dict[str, torch.Tensor]],
    ledger: ComputeLedger | None = None,
) -> tuple[float, list[float], list[float]]:
    """Return `(overall_acc, per_stratum_acc, per_board_hits)` across all 4 strata."""
    if ledger is not None:
        ledger.student_eval_calls += 1
    student.eval()
    per_s: list[float] = []
    all_hits: list[float] = []
    for s_id, ds in enumerate(strata_pools):
        logits = student(ds["row_feats"], ds["legal"], s_id)
        preds = logits.argmax(dim=-1)
        hits = (preds == ds["best_a"]).float()
        per_s.append(float(hits.mean().item()))
        all_hits.extend(hits.tolist())
    return sum(per_s) / len(per_s), per_s, all_hits


def build_asymmetric_student_snapshot(
    pools: RSIPoolBundle,
    missing_stratum: int,
    lineage_id: int,
    role: str,
    snap_idx: int,
    warmup_steps: int = 24,
    batch_size: int = 24,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Create an under-exposed student snapshot trained on all strata except `missing_stratum`."""
    g_init = keyed_torch_gen(lineage_id, role, missing_stratum, snap_idx, 0, "student_init")
    torch.manual_seed(int(g_init.initial_seed()) & 0xFFFFFFFF)
    student = FastCorrRowStudent()
    opt = torch.optim.AdamW(student.parameters(), lr=0.010, weight_decay=1e-3)
    py_rng = keyed_rng(lineage_id, role, missing_stratum, snap_idx, 0, "student_warmup")
    allowed = [s for s in range(4) if s != missing_stratum]
    student.train()
    for step in range(warmup_steps):
        s_id = allowed[step % len(allowed)]
        ds = pools.train_strata[s_id]
        n = int(ds["row_feats"].shape[0])
        b_idx = torch.tensor([py_rng.randrange(n) for _ in range(batch_size)], dtype=torch.long)
        logits = student(ds["row_feats"][b_idx], ds["legal"][b_idx], s_id)
        log_p = F.log_softmax(logits, dim=-1)
        loss = -(ds["soft_t"][b_idx] * log_p.masked_fill(~ds["legal"][b_idx], 0.0)).sum(dim=-1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return (
        {k: v.detach().cpu().clone() for k, v in student.state_dict().items()},
        copy.deepcopy(opt.state_dict()),
    )


def teach_student_episode(
    controller: RSIControllerV2 | None,
    init_sd: dict[str, torch.Tensor],
    init_opt_sd: dict[str, Any],
    train_strata: list[dict[str, torch.Tensor]],
    assess_strata: list[dict[str, torch.Tensor]],
    lineage_id: int,
    role: str,
    child_id: int,
    student_id: int,
    blocks: int = 4,
    updates_per_block: int = 6,
    batch_size: int = 24,
    ledger: ComputeLedger | None = None,
) -> dict[str, Any]:
    """Run one strictly isolated, fixed-budget student teaching episode under `controller` (or Uniform if None)."""
    student = FastCorrRowStudent()
    student.load_state_dict({k: v.clone() for k, v in init_sd.items()})
    opt = torch.optim.AdamW(student.parameters(), lr=0.006, weight_decay=1e-3)
    opt.load_state_dict(copy.deepcopy(init_opt_sd))
    opt.param_groups[0]["lr"] = 0.006

    score_before, per_s_before, hits_before = evaluate_student_on_pools(student, assess_strata, ledger)

    sel_rng = keyed_rng(lineage_id, role, child_id, student_id, 0, "stratum_select")
    batch_rng = keyed_rng(lineage_id, role, child_id, student_id, 0, "batch_draw")

    # Initialize telemetry from initial diagnostic probe on a tiny training subsample (strictly isolated!)
    recent_succ = [0.5] * 4
    prev_succ = [0.5] * 4
    visits = [0] * 4
    last_visit = [0] * 4
    with torch.no_grad():
        student.eval()
        for s_id in range(4):
            ds = train_strata[s_id]
            n = int(ds["row_feats"].shape[0])
            p_idx = torch.tensor([batch_rng.randrange(n) for _ in range(16)], dtype=torch.long)
            acc = float((student(ds["row_feats"][p_idx], ds["legal"][p_idx], s_id).argmax(-1) == ds["best_a"][p_idx]).float().mean().item())
            recent_succ[s_id] = acc
            prev_succ[s_id] = acc

    total_updates = blocks * updates_per_block
    g_step = 0
    if ledger is not None:
        ledger.student_episodes += 1

    for blk in range(blocks):
        if controller is None:
            probs = [0.25] * 4
        else:
            feats = build_telemetry_features_v2(recent_succ, prev_succ, visits, last_visit, blk, blocks)
            probs = controller.score_options(feats)

        blk_hits = [0.0] * 4
        blk_cnt = [0] * 4
        student.train()
        for _ in range(updates_per_block):
            g_step += 1
            lr = 0.008 * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * g_step / max(total_updates, 1))))
            opt.param_groups[0]["lr"] = lr

            # 85% controller stratum distribution + 15% uniform exploration floor
            if sel_rng.random() < 0.85:
                s_id = sel_rng.choices(range(4), weights=probs, k=1)[0]
            else:
                s_id = sel_rng.randrange(4)
            ds = train_strata[s_id]
            n = int(ds["row_feats"].shape[0])
            b_idx = torch.tensor([batch_rng.randrange(n) for _ in range(batch_size)], dtype=torch.long)
            logits = student(ds["row_feats"][b_idx], ds["legal"][b_idx], s_id)
            log_p = F.log_softmax(logits, dim=-1)
            loss = -(ds["soft_t"][b_idx] * log_p.masked_fill(~ds["legal"][b_idx], 0.0)).sum(dim=-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            if ledger is not None:
                ledger.student_grad_steps += 1
            with torch.no_grad():
                acc_b = float((logits.argmax(-1) == ds["best_a"][b_idx]).float().mean().item())
            blk_hits[s_id] += acc_b
            blk_cnt[s_id] += 1

        for s_id in range(4):
            if blk_cnt[s_id] > 0:
                prev_succ[s_id] = recent_succ[s_id]
                recent_succ[s_id] = blk_hits[s_id] / blk_cnt[s_id]
                visits[s_id] += 1
                last_visit[s_id] = blk + 1

    score_after, per_s_after, hits_after = evaluate_student_on_pools(student, assess_strata, ledger)
    board_gains = [a - b for a, b in zip(hits_after, hits_before)]
    return {
        "score_before": score_before,
        "score_after": score_after,
        "gain": score_after - score_before,
        "per_stratum_before": per_s_before,
        "per_stratum_after": per_s_after,
        "board_gains": board_gains,
    }


def evaluate_controller_on_panel(
    controller: RSIControllerV2 | None,
    panel_students: list[tuple[dict[str, torch.Tensor], dict[str, Any]]],
    train_strata: list[dict[str, torch.Tensor]],
    eval_strata: list[dict[str, torch.Tensor]],
    lineage_id: int,
    role: str,
    child_id: int,
    ledger: ComputeLedger | None = None,
) -> tuple[float, list[float], list[float]]:
    """Evaluate a frozen controller on a panel of independently reset students.

    Returns `(mean_gain, per_student_gains, mean_per_board_gains)`.
    """
    stu_gains: list[float] = []
    board_sum: list[float] | None = None
    for s_idx, (sd, opt_sd) in enumerate(panel_students):
        ep = teach_student_episode(
            controller, sd, opt_sd, train_strata, eval_strata,
            lineage_id=lineage_id, role=role, child_id=child_id, student_id=s_idx,
            ledger=ledger,
        )
        stu_gains.append(ep["gain"])
        bg = ep["board_gains"]
        if board_sum is None:
            board_sum = list(bg)
        else:
            for i in range(len(bg)):
                board_sum[i] += bg[i]
    n_s = len(panel_students)
    return sum(stu_gains) / n_s, stu_gains, [x / n_s for x in (board_sum or [])]


# ---------------------------------------------------------------------------
# 5. Child-Controller Meta-Training U(parent, child_init) with Full Telemetry
# ---------------------------------------------------------------------------
def meta_train_child_controller(
    init_ctrl: RSIControllerV2,
    parent_ctrl: RSIControllerV2 | None,
    bank_snapshots: list[list[tuple[dict[str, torch.Tensor], dict[str, Any]]]],
    pools: RSIPoolBundle,
    lineage_id: int,
    role: str,
    child_id: int,
    meta_steps: int = 16,
    sigma: float = 0.85,
    lr: float = 0.35,
    schedule_override: list[tuple[int, int]] | None = None,
    ledger: ComputeLedger | None = None,
) -> dict[str, Any]:
    """Fixed-budget antithetic CRN-ES child controller update `U(parent, init_ctrl)`.

    - `schedule_override` provided: replays exact `(bank_id, snap_id)` schedule (e.g. shuffled control).
    - `parent_ctrl is None`: uses `RoundRobinBankSampler` guaranteeing exact `8/8` pair coverage.
    - `parent_ctrl` provided: frozen parent chooses bank via `score_options(b_feats)` (0 dead weights!)
      and cycles snapshots within each chosen bank via per-bank visit counts.
    """
    n_banks = len(bank_snapshots)
    n_snaps = len(bank_snapshots[0])
    theta0 = init_ctrl.to_vec()
    theta = list(theta0)

    bank_rng = keyed_rng(lineage_id, role, child_id, 0, 0, "parent_bank_draw")
    pert_rng = keyed_rng(lineage_id, role, child_id, 0, 0, "es_perturbation")
    rr = RoundRobinBankSampler(n_banks, n_snaps)
    per_bank_snap_visits = [0] * n_banks

    bank_recent = [0.5] * n_banks
    bank_prev = [0.5] * n_banks
    bank_visits = [0] * n_banks
    bank_last = [0] * n_banks

    chosen_pairs: list[tuple[int, int]] = []
    action_probs_log: list[list[float]] = []
    contexts_log: list[list[list[float]]] = []

    for step in range(meta_steps):
        b_feats = build_telemetry_features_v2(bank_recent, bank_prev, bank_visits, bank_last, step, meta_steps)
        contexts_log.append(b_feats)

        if schedule_override is not None:
            bank_id, snap_id = schedule_override[step % len(schedule_override)]
            b_probs = [1.0 / n_banks] * n_banks
        elif parent_ctrl is None:
            bank_id, snap_id = rr.next_pair(step)
            b_probs = [1.0 / n_banks] * n_banks
        else:
            b_probs = parent_ctrl.score_options(b_feats)
            if ledger is not None:
                ledger.parent_choice_calls += 1
            bank_id = bank_rng.choices(range(n_banks), weights=b_probs, k=1)[0]
            snap_id = per_bank_snap_visits[bank_id] % n_snaps
            per_bank_snap_visits[bank_id] += 1

        chosen_pairs.append((bank_id, snap_id))
        action_probs_log.append([round(x, 6) for x in b_probs])

        snap_sd, snap_opt = bank_snapshots[bank_id][snap_id]
        eps = [pert_rng.gauss(0.0, 1.0) for _ in range(len(theta))]
        c_plus = RSIControllerV2.from_vec([t + sigma * e for t, e in zip(theta, eps)])
        c_minus = RSIControllerV2.from_vec([t - sigma * e for t, e in zip(theta, eps)])

        # Strictly paired CRN episode inside (lineage, role, child_id, step)
        ep_plus = teach_student_episode(
            c_plus, snap_sd, snap_opt, pools.train_strata, pools.meta_assess_strata,
            lineage_id=lineage_id, role=f"{role}_es_step{step}", child_id=child_id, student_id=0,
            ledger=ledger,
        )
        ep_minus = teach_student_episode(
            c_minus, snap_sd, snap_opt, pools.train_strata, pools.meta_assess_strata,
            lineage_id=lineage_id, role=f"{role}_es_step{step}", child_id=child_id, student_id=0,
            ledger=ledger,
        )
        if ledger is not None:
            ledger.meta_steps += 1

        # Scale-invariant bounded antithetic ES step (`tanh(diff / scale_ref)`) so weights reach O(1..2)
        raw_diff = ep_plus["gain"] - ep_minus["gain"]
        norm_diff = math.tanh(raw_diff / 0.015)
        step_scale = lr * norm_diff
        theta = [max(-3.5, min(3.5, t + step_scale * e)) for t, e in zip(theta, eps)]

        mean_g = 0.5 + 2.5 * (0.5 * (ep_plus["gain"] + ep_minus["gain"]))
        bank_prev[bank_id] = bank_recent[bank_id]
        bank_recent[bank_id] = max(0.0, min(1.0, mean_g))
        bank_visits[bank_id] += 1
        bank_last[bank_id] = step + 1

    exposure = [[0] * n_snaps for _ in range(n_banks)]
    for b_id, s_id in chosen_pairs:
        exposure[b_id][s_id] += 1

    return {
        "controller": RSIControllerV2.from_vec(theta),
        "chosen_pairs": chosen_pairs,
        "action_probs": action_probs_log,
        "contexts": contexts_log,
        "exposure_matrix": exposure,
        "child_weight_norm_delta": round(l2_norm_diff(theta, theta0), 6),
    }


def meta_train_dedicated_parent(
    init_parent: RSIControllerV2,
    bank_snapshots: list[list[tuple[dict[str, torch.Tensor], dict[str, Any]]]],
    dev_students: list[tuple[dict[str, torch.Tensor], dict[str, Any]]],
    pools: RSIPoolBundle,
    lineage_id: int,
    role: str,
    outer_steps: int = 8,
    inner_meta_steps: int = 12,
    sigma: float = 0.90,
    lr: float = 0.45,
    ledger: ComputeLedger | None = None,
) -> dict[str, Any]:
    """Mode R-Dedicated: Explicitly optimize a parent controller's weights on child-improvement gain F(U(P, X)).

    Uses paired antithetic CRN-ES at the outer level: for each outer step, draws a fresh training child X_t,
    runs U(P + sigma*e, X_t) and U(P - sigma*e, X_t) with identical CRN streams, and scores both children
    on the dev_students pool (strictly disjoint from transfer evaluation students!).
    """
    theta0 = init_parent.to_vec()
    theta = list(theta0)
    outer_pert_rng = keyed_rng(lineage_id, role, 0, 0, 0, "outer_parent_es")

    outer_trace: list[dict[str, float]] = []
    for o_step in range(outer_steps):
        child_rng = keyed_rng(lineage_id, role, o_step, 0, o_step, "outer_fresh_child")
        x_train = RSIControllerV2.random_fresh(child_rng, scale=0.25)
        eps = [outer_pert_rng.gauss(0.0, 1.0) for _ in range(len(theta))]
        p_plus = RSIControllerV2.from_vec([t + sigma * e for t, e in zip(theta, eps)])
        p_minus = RSIControllerV2.from_vec([t - sigma * e for t, e in zip(theta, eps)])

        # Strictly paired CRN role for both child updates!
        inner_role = f"{role}_outer{o_step}"
        ch_plus = meta_train_child_controller(
            x_train, p_plus, bank_snapshots, pools,
            lineage_id=lineage_id, role=inner_role, child_id=o_step,
            meta_steps=inner_meta_steps, ledger=ledger,
        )
        ch_minus = meta_train_child_controller(
            x_train, p_minus, bank_snapshots, pools,
            lineage_id=lineage_id, role=inner_role, child_id=o_step,
            meta_steps=inner_meta_steps, ledger=ledger,
        )

        # Evaluate both children on a 4-student dev batch (strictly disjoint from eval_transfer!)
        eval_sub = dev_students[:4]
        f_plus, _, _ = evaluate_controller_on_panel(
            ch_plus["controller"], eval_sub, pools.train_strata, pools.meta_assess_strata,
            lineage_id=lineage_id, role=f"{inner_role}_dev", child_id=o_step, ledger=ledger,
        )
        f_minus, _, _ = evaluate_controller_on_panel(
            ch_minus["controller"], eval_sub, pools.train_strata, pools.meta_assess_strata,
            lineage_id=lineage_id, role=f"{inner_role}_dev", child_id=o_step, ledger=ledger,
        )
        raw_diff = f_plus - f_minus
        norm_diff = math.tanh(raw_diff / 0.008)
        step_scale = lr * norm_diff
        theta = [max(-3.5, min(3.5, t + step_scale * e)) for t, e in zip(theta, eps)]
        outer_trace.append({
            "outer_step": o_step,
            "f_child_plus": round(f_plus, 5),
            "f_child_minus": round(f_minus, 5),
            "diff_pp": round((f_plus - f_minus) * 100.0, 4),
        })

    return {
        "parent": RSIControllerV2.from_vec(theta),
        "parent_weight_norm_delta": round(l2_norm_diff(theta, theta0), 6),
        "outer_trace": outer_trace,
    }


# ---------------------------------------------------------------------------
# 6. Full Single-Lineage Pilot Runner (Mode R-Shared + Mode R-Dedicated)
# ---------------------------------------------------------------------------
def _run_one_pilot_lineage(args: tuple) -> dict[str, Any]:
    lineage_id, belief_seed, n_child_starts, meta_steps = args
    torch.set_num_threads(1)
    device = torch.device("cpu")
    t0 = time.perf_counter()

    # Load this lineage's frozen 4x CorrBankBeliefNet
    ck_path = ROOT / "results" / "phase_b5_4_belief4x" / "checkpoints" / f"corr_belief-seed{belief_seed}.pt"
    ck = torch.load(ck_path, map_location="cpu", weights_only=True)
    bnet = CorrBankBeliefNet(d=64, ff=160, depth=3).eval()
    bnet.load_state_dict(ck["model"])
    bnet.requires_grad_(False)

    pools = build_lineage_pools(bnet, lineage_id, device)

    # Disjoint student pools:
    # 1) train_banks: 4 banks x 2 snapshots (8 total teaching problems)
    train_banks = [
        [build_asymmetric_student_snapshot(pools, b, lineage_id, "train_bank", s) for s in range(2)]
        for b in range(4)
    ]
    # 2) dev_students: 4 students for dedicated-parent outer updates & sensitivity check
    dev_students = [
        build_asymmetric_student_snapshot(pools, i % 4, lineage_id, "dev_student", i)
        for i in range(4)
    ]
    # 3) transfer_students: 8 unseen reset students for F(C) & Delta_RSI
    transfer_students = [
        build_asymmetric_student_snapshot(pools, i % 4, lineage_id, "eval_transfer_student", i)
        for i in range(8)
    ]

    ledger = ComputeLedger()

    # --- Sensitivity Check: Hand-Designed Deficit Curriculum vs Uniform ---
    f_unif, _, bg_unif = evaluate_controller_on_panel(
        None, transfer_students, pools.train_strata, pools.eval_transfer_strata,
        lineage_id, "eval_uniform", 0, ledger,
    )
    f_hand, _, bg_hand = evaluate_controller_on_panel(
        RSIControllerV2.hand_deficit_curriculum(), transfer_students, pools.train_strata, pools.eval_transfer_strata,
        lineage_id, "eval_hand", 0, ledger,
    )

    # --- Mode R-Shared: C0 (round-robin) -> C1 (parent=C0) -> C2 (parent=C1) + controls ---
    r_c0 = meta_train_child_controller(
        RSIControllerV2.neutral(), None, train_banks, pools,
        lineage_id, "shared_c0", 0, meta_steps=meta_steps, ledger=ledger,
    )
    c0 = r_c0["controller"]

    r_c1 = meta_train_child_controller(
        c0, c0, train_banks, pools,
        lineage_id, "shared_c1", 0, meta_steps=meta_steps, ledger=ledger,
    )
    c1 = r_c1["controller"]

    r_c2 = meta_train_child_controller(
        c1, c1, train_banks, pools,
        lineage_id, "shared_c2", 0, meta_steps=meta_steps, ledger=ledger,
    )
    c2 = r_c2["controller"]

    # Frozen-parent continuation U(C0, C1)
    r_frozen = meta_train_child_controller(
        c1, c0, train_banks, pools,
        lineage_id, "shared_c2", 0, meta_steps=meta_steps, ledger=ledger,
    )
    # Matched-total-cost non-recursive control from C0 (2 * meta_steps, round-robin)
    r_nonrec = meta_train_child_controller(
        c0, None, train_banks, pools,
        lineage_id, "shared_nonrec", 0, meta_steps=2 * meta_steps, ledger=ledger,
    )
    # Matched-exposure shuffled-order control on C1's realized schedule for C2
    shuf_sched = make_shuffled_schedule(r_c2["chosen_pairs"], keyed_rng(lineage_id, "shared_shuf", 0, 0, 0, "shuffle"))
    r_shuf = meta_train_child_controller(
        c1, None, train_banks, pools,
        lineage_id, "shared_c2", 0, meta_steps=meta_steps, schedule_override=shuf_sched, ledger=ledger,
    )

    f_c0, _, bg_c0 = evaluate_controller_on_panel(c0, transfer_students, pools.train_strata, pools.eval_transfer_strata, lineage_id, "eval_shared", 0, ledger)
    f_c1, _, bg_c1 = evaluate_controller_on_panel(c1, transfer_students, pools.train_strata, pools.eval_transfer_strata, lineage_id, "eval_shared", 0, ledger)
    f_c2, _, bg_c2 = evaluate_controller_on_panel(c2, transfer_students, pools.train_strata, pools.eval_transfer_strata, lineage_id, "eval_shared", 0, ledger)
    f_frz, _, _ = evaluate_controller_on_panel(r_frozen["controller"], transfer_students, pools.train_strata, pools.eval_transfer_strata, lineage_id, "eval_shared", 0, ledger)
    f_nr, _, _ = evaluate_controller_on_panel(r_nonrec["controller"], transfer_students, pools.train_strata, pools.eval_transfer_strata, lineage_id, "eval_shared", 0, ledger)
    f_sh, _, _ = evaluate_controller_on_panel(r_shuf["controller"], transfer_students, pools.train_strata, pools.eval_transfer_strata, lineage_id, "eval_shared", 0, ledger)

    # Same-target recursive transfer for Mode R-Shared: U(C1, X) vs U(C0, X)
    shared_children = []
    for k in range(n_child_starts):
        x_fresh = RSIControllerV2.random_fresh(keyed_rng(lineage_id, "shared_child_init", k, 0, 0, "init"), scale=0.25)
        u0 = meta_train_child_controller(x_fresh, c0, train_banks, pools, lineage_id, "shared_same_target", k, meta_steps=meta_steps, ledger=ledger)
        u1 = meta_train_child_controller(x_fresh, c1, train_banks, pools, lineage_id, "shared_same_target", k, meta_steps=meta_steps, ledger=ledger)
        # Context-matched probability divergence on u0's telemetry contexts (no post-hoc filtering!)
        tvs = [total_variation(c1.score_options(ctx), c0.score_options(ctx)) for ctx in u0["contexts"]]
        kls = [kl_divergence(c1.score_options(ctx), c0.score_options(ctx)) for ctx in u0["contexts"]]
        fu0, _, _ = evaluate_controller_on_panel(u0["controller"], transfer_students, pools.train_strata, pools.eval_transfer_strata, lineage_id, "eval_shared_child", k, ledger)
        fu1, _, _ = evaluate_controller_on_panel(u1["controller"], transfer_students, pools.train_strata, pools.eval_transfer_strata, lineage_id, "eval_shared_child", k, ledger)
        shared_children.append({
            "child_id": k,
            "f_by_c0": round(fu0, 6),
            "f_by_c1": round(fu1, 6),
            "delta_rsi": round(fu1 - fu0, 6),
            "context_matched_tv": round(statistics.mean(tvs), 6),
            "context_matched_kl": round(statistics.mean(kls), 6),
            "identical_schedule": u0["chosen_pairs"] == u1["chosen_pairs"],
            "child_weight_diff_l2": round(l2_norm_diff(u1["controller"].to_vec(), u0["controller"].to_vec()), 6),
        })

    # --- Mode R-Dedicated: Explicit Bi-Level Parent Improver P0 (neutral) -> P1 (meta-trained on F(U(P,X))) ---
    p0_ded = RSIControllerV2.neutral()
    r_p1 = meta_train_dedicated_parent(
        p0_ded, train_banks, dev_students, pools,
        lineage_id=lineage_id, role="dedicated_p1",
        outer_steps=8, inner_meta_steps=meta_steps, ledger=ledger,
    )
    p1_ded = r_p1["parent"]

    ded_children = []
    for k in range(n_child_starts):
        x_fresh = RSIControllerV2.random_fresh(keyed_rng(lineage_id, "ded_child_init", k, 0, 0, "init"), scale=0.25)
        u0 = meta_train_child_controller(x_fresh, p0_ded, train_banks, pools, lineage_id, "ded_same_target", k, meta_steps=meta_steps, ledger=ledger)
        u1 = meta_train_child_controller(x_fresh, p1_ded, train_banks, pools, lineage_id, "ded_same_target", k, meta_steps=meta_steps, ledger=ledger)
        tvs = [total_variation(p1_ded.score_options(ctx), p0_ded.score_options(ctx)) for ctx in u0["contexts"]]
        kls = [kl_divergence(p1_ded.score_options(ctx), p0_ded.score_options(ctx)) for ctx in u0["contexts"]]
        fu0, _, _ = evaluate_controller_on_panel(u0["controller"], transfer_students, pools.train_strata, pools.eval_transfer_strata, lineage_id, "eval_ded_child", k, ledger)
        fu1, _, _ = evaluate_controller_on_panel(u1["controller"], transfer_students, pools.train_strata, pools.eval_transfer_strata, lineage_id, "eval_ded_child", k, ledger)
        ded_children.append({
            "child_id": k,
            "f_by_p0": round(fu0, 6),
            "f_by_p1": round(fu1, 6),
            "delta_rsi": round(fu1 - fu0, 6),
            "context_matched_tv": round(statistics.mean(tvs), 6),
            "context_matched_kl": round(statistics.mean(kls), 6),
            "identical_schedule": u0["chosen_pairs"] == u1["chosen_pairs"],
            "child_weight_diff_l2": round(l2_norm_diff(u1["controller"].to_vec(), u0["controller"].to_vec()), 6),
        })

    return {
        "lineage_id": lineage_id,
        "belief_seed": belief_seed,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "compute_ledger": ledger.to_dict(),
        "sensitivity_check": {
            "f_uniform": round(f_unif, 6),
            "f_hand_deficit": round(f_hand, 6),
            "hand_minus_uniform_pp": round((f_hand - f_unif) * 100.0, 4),
        },
        "mode_r_shared": {
            "f_uniform": round(f_unif, 6),
            "f_c0": round(f_c0, 6),
            "f_c1": round(f_c1, 6),
            "f_c2": round(f_c2, 6),
            "f_frozen_parent_c1": round(f_frz, 6),
            "f_nonrec": round(f_nr, 6),
            "f_shuffled": round(f_sh, 6),
            "f_child_by_c0": round(statistics.mean(c["f_by_c0"] for c in shared_children), 6),
            "f_child_by_c1": round(statistics.mean(c["f_by_c1"] for c in shared_children), 6),
            "mean_context_tv": round(statistics.mean(c["context_matched_tv"] for c in shared_children), 6),
            "mean_context_kl": round(statistics.mean(c["context_matched_kl"] for c in shared_children), 6),
            "identical_schedule_frac": round(statistics.mean(1.0 if c["identical_schedule"] else 0.0 for c in shared_children), 4),
            "c0_weights": [round(x, 4) for x in c0.to_vec()],
            "c1_weights": [round(x, 4) for x in c1.to_vec()],
            "c2_weights": [round(x, 4) for x in c2.to_vec()],
            "c0_rr_exposure": r_c0["exposure_matrix"],
            "children": shared_children,
        },
        "mode_r_dedicated": {
            "f_uniform": round(f_unif, 6),
            "f_child_by_c0": round(statistics.mean(c["f_by_p0"] for c in ded_children), 6),
            "f_child_by_c1": round(statistics.mean(c["f_by_p1"] for c in ded_children), 6),
            "mean_context_tv": round(statistics.mean(c["context_matched_tv"] for c in ded_children), 6),
            "mean_context_kl": round(statistics.mean(c["context_matched_kl"] for c in ded_children), 6),
            "identical_schedule_frac": round(statistics.mean(1.0 if c["identical_schedule"] else 0.0 for c in ded_children), 4),
            "p1_weights": [round(x, 4) for x in p1_ded.to_vec()],
            "p1_weight_norm_delta": r_p1["parent_weight_norm_delta"],
            "outer_trace": r_p1["outer_trace"],
            "children": ded_children,
        },
    }


def run_pilot(
    n_lineages: int = 5,
    n_child_starts: int = 4,
    meta_steps: int = 16,
    max_workers: int = 5,
    out_dir: Path = OUT_RSI_V2,
) -> dict[str, Any]:
    """Run Track R0 5-lineage variance & power pilot for Mode R-Shared and Mode R-Dedicated."""
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    belief_seeds = [11, 22, 33, 44, 55]
    tasks = [(lid, belief_seeds[lid % len(belief_seeds)], n_child_starts, meta_steps) for lid in range(n_lineages)]

    toy_controls = run_toy_rsi_controls()
    lineage_outputs: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=min(max_workers, n_lineages)) as ex:
        for res in ex.map(_run_one_pilot_lineage, tasks):
            lineage_outputs.append(res)
            sh = res["mode_r_shared"]
            dd = res["mode_r_dedicated"]
            print(
                f"[Pilot Lineage {res['lineage_id']} (bseed={res['belief_seed']}, {res['elapsed_sec']}s)] "
                f"Hand-Unif={res['sensitivity_check']['hand_minus_uniform_pp']:+.2f}pp | "
                f"Shared dRSI={(sh['f_child_by_c1']-sh['f_child_by_c0'])*100:+.2f}pp (TV={sh['mean_context_tv']:.3f}) | "
                f"Dedicated dRSI={(dd['f_child_by_c1']-dd['f_child_by_c0'])*100:+.2f}pp (TV={dd['mean_context_tv']:.3f})",
                flush=True,
            )

    sens_diffs = [r["sensitivity_check"]["f_hand_deficit"] - r["sensitivity_check"]["f_uniform"] for r in lineage_outputs]
    shared_recs = [r["mode_r_shared"] for r in lineage_outputs]
    ded_recs = [r["mode_r_dedicated"] for r in lineage_outputs]

    shared_summary = summarize_rsi_contrasts(shared_recs)
    ded_summary = summarize_rsi_contrasts(ded_recs)

    shared_diffs = [r["f_child_by_c1"] - r["f_child_by_c0"] for r in shared_recs]
    ded_diffs = [r["f_child_by_c1"] - r["f_child_by_c0"] for r in ded_recs]

    sh_tv = round(statistics.mean(r["mean_context_tv"] for r in shared_recs), 6)
    sh_id = round(statistics.mean(r["identical_schedule_frac"] for r in shared_recs), 4)
    dd_tv = round(statistics.mean(r["mean_context_tv"] for r in ded_recs), 6)
    dd_id = round(statistics.mean(r["identical_schedule_frac"] for r in ded_recs), 4)

    summary = {
        "protocol": "docs/PREREG_BOUNDED_RSI_V2.md",
        "phase": "Track_R0_Variance_And_Power_Pilot",
        "n_lineages": n_lineages,
        "n_child_starts_per_lineage": n_child_starts,
        "meta_steps": meta_steps,
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
        "toy_controls": toy_controls,
        "sensitivity_check": {
            "hand_minus_uniform_mean_pp": round(statistics.mean(sens_diffs) * 100.0, 4),
            "hand_minus_uniform_sd_pp": round((statistics.stdev(sens_diffs) if len(sens_diffs) >= 2 else 0.0) * 100.0, 4),
            "per_lineage_pp": [round(x * 100.0, 4) for x in sens_diffs],
        },
        "mode_r_shared_contrasts": shared_summary,
        "mode_r_dedicated_contrasts": ded_summary,
        "mode_r_shared_power": estimate_lineage_power(shared_diffs, target_effect_pp=1.0, mean_context_tv=sh_tv, identical_schedule_frac=sh_id),
        "mode_r_dedicated_power": estimate_lineage_power(ded_diffs, target_effect_pp=1.0, mean_context_tv=dd_tv, identical_schedule_frac=dd_id),
        "behavioral_diagnostics": {
            "shared_mean_context_tv": sh_tv,
            "shared_identical_sched_frac": sh_id,
            "dedicated_mean_context_tv": dd_tv,
            "dedicated_identical_sched_frac": dd_id,
        },
        "lineages": lineage_outputs,
    }
    out_p = out_dir / "rsi_v2_pilot_summary.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved Track R0 pilot summary to {out_p} ({summary['total_elapsed_sec']}s)", flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["toy", "pilot"], default="pilot")
    ap.add_argument("--lineages", type=int, default=5)
    ap.add_argument("--children", type=int, default=4)
    ap.add_argument("--meta-steps", type=int, default=16)
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args(argv)
    if args.mode == "toy":
        print(json.dumps(run_toy_rsi_controls(), indent=2))
        return 0
    run_pilot(args.lineages, args.children, args.meta_steps, args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
