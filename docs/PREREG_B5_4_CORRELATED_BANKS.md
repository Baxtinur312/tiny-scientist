# Pre-Registered Research Plan: Phase B5.4 — Correlated Multi-Sensor Bank Reliability

> **Document hygiene:** Sections 1–3 below preserve the **original frozen specification verbatim** from commit `3692df3` (prior to training any Phase B5.4 seed `11..55`). All post-audit additions, terminology corrections, stronger baselines, and follow-up experiments are recorded separately in dated **Post-Audit Amendments** below.

---

## Original Frozen Specification (Verbatim, Commit `3692df3`, Pre-Training)

### 1. Motivation: Cold-Start VOI Flatness & Saturation of Independent-Row Phase B5.3

During internal adversarial red-teaming of commit `feb00d5`, we proved the **Cold-Start VOI Flatness Theorem**: on any uniform-prior binary board with symmetric flip probability $\bar{\epsilon} \in [0, 1/2)$, 1-step Bayes-risk Value of Information equals the exact constant $\frac{1 - 2\bar{\epsilon}}{C}$ for every non-constant row (the normalization denominators cancel identically). Adding a 1-line `(VOI/cost, EIG/cost)` tie-break (`VOI+EIG_tie`) lifted independent-prior classical search to `42.75%` at `0.804 ms` on Phase B5.3 `8×8` cold (`98.3%` of Exact DP `43.51%`), saturating i.i.d. bimodal unknown noise.

**Phase B5.4** tests the genuinely harder regime where **independent-row classical priors fail mathematically**: **Correlated Multi-Sensor Bank Failures** (shared hardware bank reliability where one latent bank $z \in \{0, \dots, K-1\}$ is clean $\epsilon = 0.02$ and all other banks are noisy $\epsilon = 0.45$).

### 2. Frozen Design Specification (`results/split_manifest.json`)

| Parameter | Locked Value |
| :--- | :--- |
| **Neural Architecture (`src/corr_unknown.py`)** | `CorrBankBeliefNet` (`d=64, depth=3`) + `CorrBankPlanner` (`d=64, n_blocks=2`) with `SymmetricBankMixin` using **ONLY** `same_bank[r, r'] = (bank[r] == bank[r'])` — guaranteed row-equivariant, col-equivariant, and **bit-exact (`0.0`) bank-label swap invariant**, generalizing zero-shot across sizes (`12×12`) and unseen bank counts (`K=3` on `9×9`). |
| **Information Boundary** | Neural models receive **ZERO** $\epsilon_r$ values, **ZERO** $\epsilon_r$ labels, **ZERO** bank-cleanliness labels, **ZERO** DP labels, and **ZERO** hand-coded correlation math — trained solely on binary `(y_next, h)` observations with stabilized Rao-Blackwellized posterior reward `0.5*(argmax==h) + 0.5*cp[h]` + KL anchor (`β=0.03`). |
| **Training Cohort (Fixed `K=5`)** | `seeds = [11, 22, 33, 44, 55]` (`belief_steps = 1800`, `pi_steps = 320`, `rloo_steps = 180`). |
| **Evaluation & Locked Confirmation Splits** | Dev (`N=64`, seeds `8000001..8000005`) and **Locked Confirmation (`N=128`, seeds `8100001..8100005`)** across 5 suites: (1) `8x8_bank2_cold_b5` (pure cold-start, `b=5`), (2) `8x8_bank2_cal1_b4` (1 single sensor calibrated), (3) `8x8_cost_coupled_cal1_b4` (cost-coupled bank), (4) **`12x12_zs_bank2_cal1_b4`** (zero-shot size), and (5) **`9x9_zs_bank3_cal1_b4`** (zero-shot unseen 3-bank topology). |
| **Comparators (100% Equal Boards + 100% Exact Joint DP Parity)** | (1) `naive_fixed_eps_voi_eig_srch12`, (2) `indep_marg_voi_eig_srch12`, (3) `indep_marg_wide_voi_eig_srch12` (strongest independent classical comparator), (4) **`dp_free_corr_0search`** (**primary pure-neural 0-search arm**), (5) `oracle_prior_corr_voi_eig_srch12` (oracle-prior classical search), (6) `exact_joint_corr_dp` (`(n0, n1, b)` exact DP). |
| **Zero-Observation Causal Cross-Row Audit** | Strictly budget-valid (`cost = 3 <= 5, rem = 2`, `N = 1,024`, seed `8390001`) holding target row `r_target` **100% unobserved** (`One-Row Bayes == 0.500` identically, `max |Δ| == 0.0000`), measuring both frozen-probe trust shift and planner bank-selection shift for every seed. |

### 3. Original Pre-Registered Decision Criteria

1. **Prior-Free Planning Advantage (Primary):** On locked `confirm128` `8x8_bank2_cold_b5` and `8x8_bank2_cal1_b4`, **pure 0-search prior-free `dp_free_corr_0search`** beats BOTH `indep_marg_voi_eig_srch12` and `indep_marg_wide_voi_eig_srch12` across **`5/5` seeds** with **both** board-only 95% CI `> 0` AND **crossed seed×board 95% CI `> 0`**, while running substantially faster than `exact_joint_corr_dp` on `8x8_bank2_cold_b5` (`med_ms` matched 1-thread CPU).
2. **Emergent Cross-Row Inference (Secondary):** On the zero-observation budget-valid causal audit (`One-Row Bayes AUC == 0.500`, `Δ == 0.0000`), frozen probe achieves `unobs_probe_auc > 0.80`, positive probe shift with `> 85%` sign concordance across **`5/5` seeds**, and positive planner clean-bank action shift across **`5/5` seeds**.
3. **Zero-Shot Transfer (Exploratory / Honest Reporting):** Report `12x12_zs_bank2_cal1_b4` and unseen `9x9_zs_bank3_cal1_b4` honestly regardless of outcome (positive, partial, or null).

---

## Dated Post-Audit Amendments

### Amendment 1 (2026-12-23 — Post-Sonnet 5.6 Audit, Commit `71b0edc`)
- **Terminology precision:** Because training boards are drawn from the `{0.02, 0.45}` 1-clean-bank generator, trained weights encode an *implicit prior*; replace `"prior-free"` with **zero-input-$\epsilon$ / amortized (implicit-prior)** in all published claims. Note also that the VOI identity applies narrowly to 1-step 0–1 MAP scoring under uniform prior, equal $\bar{\epsilon}$, and non-constant rows, and that evaluating the same 5 trained checkpoints across 5 suites does not constitute 5 independent replications of training seeds (report seed-level paired $t$ 95% CIs, `df = 4`, alongside crossed seed×board CIs).
- **Stronger unknown-rate bank-grouped comparator (`BankGrid`):** Added symmetric bank-grouped unknown-rate Bayesian quadrature (flat `Uniform(0, 0.5)` per bank, zero rate knowledge) at `0-search`, `S12`, and `Exact DP`, plus `learned_belief_1step`, DP gap decomposition (`corr_dp_decomposition.csv`), and Seed-11 5-refit + 2-layer MLP probe audit (`corr_probe_refit_audit.csv`). Under the strict post-audit rule (`Neural0` beats `BankGrid S12` on every suite with seed-$t$ CI `> 0`), the unchanged `3692df3` checkpoints **failed** on cold-start (`-3.97 pp`) and 3-bank (`-3.57 pp`).

### Amendment 2 (2026-12-24 — Post-Astra 6.3 & Deep Code-Execution Audit)
- **Mathematical & attribution corrections:**
  1. Reward `0.5 * 1[argmax == h] + 0.5 * cp[h]` is a **shaped posterior-blended reward** (improper probability score; harmless to calibration only because `CorrBankBeliefNet` is frozen during planner training).
  2. On `confirm128` `8x8_bank2_cold_b5`, exact path-specific action-choice share is **`92.55%`** (`14.5420 / 15.7125 pp`, seed range `86.58%–95.96%`), not `>93% pure planner error`. Add exact additive per-decision telescoping breakdown (Decisions 1–5 + Final guess) and on-policy intermediate belief TV drift (`t = 0..5`).
  3. Separate frozen-probe decodability from causal planner use; mark the earlier uncommitted `0% → 32.8%` hindsight-bias dev run strictly exploratory.
  4. Seal Astra 6.3's fresh exploratory seeds **`9273101`** and **`9273103`** in `results/split_manifest.json`.
- **Stronger comparators added (Stage 1):**
  - Data-fitted 2-bank classical moment estimators (`fitted_indep_0search`, `fitted_joint_0search`, `fitted_indep_srch12`, `fitted_joint_srch12`, `fitted_joint_dp`) fitted on the exact same `40,800` belief-training `(y_next, h)` examples per seed (zero `z`/`ε` inputs; two-bank symmetric two-level parametric assumption documented explicitly; inapplicable to 3-bank `9×9`).
  - No-training multi-step lookahead on frozen `CorrBankBeliefNet` (`learned_belief_3step`, `learned_belief_dp`, zero exact oracle).
- **Stage 2 Isolated `dev64` Diagnostics (5 seeds, frozen `CorrBankBeliefNet`):**
  1. `S2_1_no_rloo`: baseline `320`-step PI without Stage-2 RLOO.
  2. `S2_2_exact_heur_labels`: exact posterior-expected shaped reward under the same `_amortized_corr_rollout_score` continuation (diagnostic isolating label variance).
  3. `S2_3_scale_4x` & `S2_3_scale_16x`: state-count scaling (`1× / 4× / 16×` PI steps, no RLOO).
  4. `S2_4_arm_a_1step_voi_eig`: oracle-target control A trained on Exact 1-step VOI + EIG tie-break across all legal probes (pass bar: within `1.0 pp` of Exact 1-step VOI+EIG).
  5. `S2_5_arm_b_exact_dp`: oracle-target control B trained on Exact DP `Q*(s, a)` across all legal probes until curve flattens (pass bar: close `≥80%` of the 1-step→DP gap, `~64.9%` on cold start).
- **Stage 3 DP-Free Multi-Round Self-Play Policy Improvement & Brand-New Locked Confirmation Split (`confirm128_v2`, seeds `8200001..8200005`):**
  - **Frozen BEFORE running Stage 3 confirmation:**
    - Primary factor: continuation policy (**1-round heuristic** vs. **3-round self-play PI**, 100% DP-free, 0 exact Bayes, 0 `ε`, 0 `z`), crossed with secondary factor **action loss** (**BCE only** vs. **BCE + pairwise ranking**), evaluated pre- and post-RLOO on `dev64` across all 5 seeds (`11..55`).
    - **Selection rule (`dev64` ONLY):** Pick the winning DP-free arm strictly on `dev64`, freeze all 5 seed checkpoints, and evaluate **ONCE** on brand-new untouched confirmation split **`confirm128_v2`** (`N = 128`, seeds `8200001..8200005`, never used in dev, `confirm128`, or any external audit).
    - **Pre-registered pass bar on `confirm128_v2`:**
      1. `8x8_bank2_cold_b5`: **≥ +4.0 pp** over `71b0edc` `Neural0` with **seed-level paired $t$ 95% CI (`df = 4`) strictly > 0** (and crossed seed×board 95% CI > 0).
      2. **All 4 non-cold suites** (`cal1_b4`, `cost_coupled`, `12x12_zs`, `9x9_zs_bank3`): **no regression worse than `-1.0 pp`** vs. `71b0edc` `Neural0`.
    - **RSI & scaling guard:** Do NOT increase model parameter count; keep Phase C / RSI paused until this planner milestone is verified.

### Amendment 3 (2026-12-24 — `4×` Belief-Net Scaling & Audit Claim Corrections)
- **Claim corrections on `3c1e622`:** (1) On `1×` (`1,800`-step) belief nets, Stage 2 Arm A **missed** its `1.0 pp` pass bar (`-1.22 pp` cold, `-1.51 pp` `12×12`); (2) Stage 2's `4×`/`16×` scaling changed `k_mc` (`4 → 1`), so ranking-loss bias is not inferred from that sweep (and Stage 3's matched `k_mc=1` arms favored `bce_plus_rank` 5/5); (3) comparing `1,500 × 4` Stage 3 against `320 × 2` `71b0edc` confounds budget with self-play (`heur1_1500x4` already got `+0.83` of `+0.99 pp` eq-5 on `1×` belief; pure matched self-play added `+0.16 pp` eq-5 / `+1.10 pp` cold).
- **Isolated `4×` (`7,200`-step) belief-net replication (`results/phase_b5_4_belief4x/`, `src/corr_belief4x.py`):** Trained all 5 seeds (`11..55`) for `4×` steps without overwriting `1×` checkpoints. Evaluated across all 5 suites on `dev64` and `confirm128` (`LB-1Step`, `LB-3Step`, `LB-DP`, terminal TV drift, zero-obs linear probe) plus exploratory `dev64` downstream planners (`Arm A`, `Arm B`, matched `320×2` vs. `1500×4 heur1` vs. `1500×4 selfplay3`). Any promotion of `4×` DP-free planners to confirmation requires a separate fresh locked confirmation split (never reusing `8000001..8000005`, `8100001..8100005`, `8200001..8200005`, `9273101`, or `9273103`).

