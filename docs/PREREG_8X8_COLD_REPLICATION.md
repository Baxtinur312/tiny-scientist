# Pre-Registered Multi-Seed Replication Plan: Phase B5.3 `8×8` Cold-Start (`b=4`)

> **Frozen BEFORE training any new seed (`44, 55, 66, 77, 88`) or evaluating on seed `7100001`.**
> Architecture, training losses, learning rates, step counts, and model defaults remain **100% identical to commit `f49c913`** (`UnknownNoiseBeliefNet(d=64, ff=160, depth=3)`, `belief_steps=1800`; `UnknownNoisePlanner(d_cell=64, d_plan=64, ff=128, n_blocks=2)`, `pi_steps=300`, `rloo_steps=180`). No hyperparameter tuning, early stopping on the replication split, or post-hoc seed addition is permitted.

---

## 1. Research Hypothesis & Motivation

In commit `f49c913`, the 3 exploratory training seeds (`11, 22, 33`) of `hybrid_blind_marg_srch12` beat the strongest classical baseline (`exact_marg_wide_srch12`, `branch_k=8`, `≤12` nodes/step) on `8×8` cold-start (`k_cal=0, b=4`) across:
- Dev (`N=64`, seed `950002`): `+1.17 pp` (`s11 +1.11`, `s22 +1.75`, `s33 +0.67`),
- Confirmation (`N=128`, seed `2950002`): `+0.78 pp` (`s11 +0.86`, `s22 +1.51`, `s33 -0.01`),
- Independent Astra review (`N=256`, seed `5309023`): `+0.74 pp` (`s11 +0.83`, `s22 +1.38`, `s33 +0.02`).

However, only `3` training seeds produce wide run-to-run uncertainty (exploratory crossed seed×board 95% CI spanned `[-0.01, +1.58] pp` on `N=128` and `[+0.05, +1.40] pp` on Astra's `N=256`), and `seed 33` consistently trailed `seeds 11, 22`. This pre-registered study tests **training stability** across **5 brand-new independent paired training seeds** on a **fresh untouched 256-board split** while diagnosing `seed 33` and reporting **matched end-to-end whole-call timing distributions**.

---

## 2. Frozen Design Specification

| Parameter | Locked Value |
| :--- | :--- |
| **Environment** | `8×8` bimodal unknown sensor reliability ($\epsilon_r \in \{0.02, 0.45\}$ hidden, `50/50` prior), mixed costs (`4` cheap + `4` expensive), `k_cal = 0`, `budget = 4` |
| **Board Split (`results/split_manifest.json`)** | Suite `8x8_cold_b4_rep256`, `N = 256`, generator `sample_unknown_noise_boards`, **seed `7100001`**, pre-verified **`boards_sha256 = 26d6864bfd053be6`** (strictly disjoint from `950002`, `1950002`, `2950002`, `5309023`) |
| **Exploratory Cohort (unchanged ckpts)** | `S_exp = [11, 22, 33]` (`K_exp = 3`) |
| **Pre-Registered New Cohort (fixed `K=5`)** | `S_rep = [44, 55, 66, 77, 88]` (`K_rep = 5`, fresh paired `UnknownNoiseBeliefNet` + `UnknownNoisePlanner` runs with unmodified `f49c913` code) |
| **Pooled Cohort** | `S_all = [11, 22, 33, 44, 55, 66, 77, 88]` (`K_all = 8`) |
| **Classical & Reference Controls** | `simple_fixed_4cheap`, `naive_fixed_eps_voi`, `naive_fixed_eps_srch12`, `exact_marg_voi`, `exact_marg_srch12`, `exact_marg_split_ent_srch12` (`Split-Entropy`), **`exact_marg_wide_srch12` (`Wide`, primary comparator)**, `exact_scalar_trust_srch12` (`Scalar`), `exact_unknown_dp` (`100%` of `256` boards) |
| **Neural Arms** | `dp_free_blind_0search` (`0` search), `hybrid_blind_probed_srch12` (supervised trust probe readout + `≤12` nodes/step), **`hybrid_blind_marg_srch12` (primary arm, `≤12` nodes/step)** |
| **Primary Outcome & Uncertainty** | Mean expected identification accuracy of `hybrid_blind_marg_srch12` minus `exact_marg_wide_srch12`, evaluated separately on **`S_rep` (`5` fresh seeds)** and **`S_all` (`8` seeds)**, with: (1) per-seed point estimates, (2) paired board-only 95% bootstrap CI (`2,000` draws, seed `777`), (3) **crossed two-way seed×board 95% bootstrap CI** (`2,000` draws, seed `777`), and (4) seed-level paired $t$ 95% CI |
| **Matched Timing & Compute Protocol** | Single-threaded CPU (`torch.set_num_threads(1)`), non-contended solo execution; report matched **`mean_ms`, `median_ms`, and `p95_ms`** across all `256` boards for **every** method (including `Wide`, `Marginal`, `Split-Entropy`, `Scalar`, `Hybrid`, and `Exact Unknown-ε DP`), plus `mean_episode_nodes` and `max_step_nodes_observed <= 12` |
| **Secondary Diagnostics** | (a) Budget-valid (`cost = 3 <= 4`, `remaining = 1`, `N = 2048`, seed `6390003`) + stress (`7` obs, `N = 512`, seed `2988002`) cross-row trust & action-change audit for all `8` seeds; (b) per-seed diagnostic correlates of Seed 33 underperformance (belief NLL/KL/ECE, probe AUC, RLOO repeat rate, opening entropy, cross-row sign) |
| **Raw Verification Artifacts** | `results/phase_b5_3_unknown/rep_8x8_cold_256.csv`, `results/phase_b5_3_unknown/rep_8x8_cold_256_per_seed.csv`, and full-precision `results/phase_b5_3_unknown/rep_8x8_cold_256_boards.json` verified by `python3 -m src.verify_paired_results` |

---

## 3. Pre-Registered Interpretation Rules

1. **Robust Positive Replication:** On the **fresh 5-seed cohort `S_rep = [44..88]`**, `hybrid_blind_marg_srch12` beats `Wide` with **both** board-only 95% CI `> 0` AND crossed seed×board 95% CI `> 0`, with `≥ 4/5` fresh seeds positive.
2. **Real but Seed-Unstable Advantage:** On `S_rep`, mean advantage vs. `Wide` is positive with board-only 95% CI `> 0`, but crossed seed×board 95% CI spans `0` (or `≤ 3/5` seeds beat `Wide`) — report honestly as seed-sensitive and prioritize variance-reduction research before claiming stability.
3. **Null or Reversed Replication:** On `S_rep`, mean advantage vs. `Wide` `≤ 0` or board-only 95% CI spans `0` — retract the `8×8` cold-start neural lead cleanly and preserve the full negative record.

*(Note: Regardless of accuracy outcome, CPU wall-clock latency must be reported strictly using matched `mean/median/p95` distributions alongside Classical Wide and Exact Unknown-$\epsilon$ DP; never claim a speed win unless whole-call latency is strictly lower.)*
