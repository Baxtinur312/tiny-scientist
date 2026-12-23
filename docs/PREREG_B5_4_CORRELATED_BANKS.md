# Pre-Registered Research Plan: Phase B5.4 — Correlated Multi-Sensor Bank Reliability

> **Frozen BEFORE training any Phase B5.4 seed (`11, 22, 33, 44, 55`).**

---

## 1. Motivation: Cold-Start VOI Flatness & Saturation of Independent-Row Phase B5.3

During internal adversarial red-teaming of commit `feb00d5`, we verified the **Cold-Start VOI Flatness Identity**: for 1-step lookahead under 0–1 MAP scoring on a uniform prior ($p_h = 1/C$) with non-constant binary rows and equal expected flip rate $\bar{\epsilon} \in [0, 1/2)$, 1-step Bayes-risk Value of Information equals the exact constant $\frac{1 - 2\bar{\epsilon}}{C}$ for every non-constant row (the normalization denominators cancel identically). Adding a 1-line `(VOI/cost, EIG/cost)` tie-break (`VOI+EIG_tie`, noting that post-EIG ties remain on 77.5% of random 8×8 and 98% of 9×9 boards, target-only EIG ignores bank identification, and float32 VOI drift requires rounding) lifted independent-prior classical search to `43.03–43.22%` at `0.80–1.17 ms` on Phase B5.3 `8×8` cold (`99.3%` of Exact DP `43.51%`), saturating i.i.d. bimodal unknown noise.

**Phase B5.4** tests the genuinely harder regime where **independent-row classical priors fail mathematically**: **Correlated Multi-Sensor Bank Failures** (shared hardware bank reliability where one latent bank $z \in \{0, \dots, K-1\}$ is clean $\epsilon = 0.02$ and all other banks are noisy $\epsilon = 0.45$).

---

## 2. Frozen Design Specification (`results/split_manifest.json`)

| Parameter | Locked Value |
| :--- | :--- |
| **Neural Architecture (`src/corr_unknown.py`)** | `CorrBankBeliefNet` (`d=64, depth=3`) + `CorrBankPlanner` (`d=64, n_blocks=2`) with `SymmetricBankMixin` using **ONLY** `same_bank[r, r'] = (bank[r] == bank[r'])` — guaranteed row/col equivariance (`allclose < 1e-5`, noting FP32 summation order on row permutations) and **bit-exact (`torch.equal`) bank-label swap invariance** across arbitrary $K$ banks (including zero-shot transfer from $K=2$ to unseen $K=3$). |
| **Information Boundary** | Neural models receive **ZERO** $\epsilon_r$ values, **ZERO** $\epsilon_r$ labels, **ZERO** bank-cleanliness labels, **ZERO** DP labels, and **ZERO** hand-coded correlation math — trained solely on binary `(y_next, h)` observations with stabilized Rao-Blackwellized posterior reward `0.5*(argmax==h) + 0.5*cp[h]` + KL anchor (`β=0.03`). **Terminology precision:** because training samples are drawn from the `{0.02, 0.45}` 1-clean-bank distribution, trained weights encode an *implicit prior* and are described as **zero-input-$\epsilon$ / amortized (implicit-prior)** rather than "prior-free". |
| **Training Cohort (Fixed `K=5`)** | `seeds = [11, 22, 33, 44, 55]` (`belief_steps = 1800`, `pi_steps = 320`, `rloo_steps = 180`). *(Note: evaluating the same 5 trained models across 5 suites are not independent replications of training seeds; seed-level paired $t$ 95% CIs (`df=4`) are reported alongside crossed seed×board CIs.)* |
| **Evaluation & Locked Confirmation Splits** | Dev (`N=64`, seeds `8000001..8000005`) and Confirmation (`N=128`, seeds `8100001..8100005`) across 5 suites: (1) `8x8_bank2_cold_b5` (pure cold-start, `b=5`), (2) `8x8_bank2_cal1_b4` (1 single sensor calibrated), (3) `8x8_cost_coupled_cal1_b4` (cost-coupled bank), (4) **`12x12_zs_bank2_cal1_b4`** (zero-shot size), and (5) **`9x9_zs_bank3_cal1_b4`** (zero-shot unseen 3-bank topology). |
| **Comparators (100% Equal Boards + 100% Exact Joint DP Parity)** | Original: (1) `naive_fixed_eps_voi_eig_srch12`, (2) `indep_marg_voi_eig_srch12`, (3) `indep_marg_wide_voi_eig_srch12`, (4) `dp_free_corr_0search`, (5) `oracle_prior_corr_voi_eig_srch12`, (6) `exact_joint_corr_dp`. **Post-Audit Addendum (Sonnet 5.6):** added symmetric bank-grouped unknown-rate Bayesian quadrature (`bankgrid`: flat `Uniform(0, 0.5)` per bank, zero rate knowledge) at **0-search (`bankgrid_0search`)**, **S12 (`bankgrid_voi_eig_srch12`)**, and **Exact DP (`bankgrid_dp`)**, plus **`learned_belief_1step`** (1-step VOI+EIG over frozen `CorrBankBeliefNet`). |
| **Zero-Observation Causal Cross-Row Audit** | Strictly budget-valid (`cost = 3 <= 5, rem = 2`, `N = 1,024`, seed `8390001`) holding target row `r_target` **100% unobserved** (`One-Row Bayes == 0.500` identically, `max |Δ| == 0.0000`), measuring frozen linear-probe shift (plus 5-refit & nonlinear 2-layer MLP audit for Seed 11) and planner bank-selection shift for every seed. |

---

## 3. Decision Criteria (Original + Post-Audit `BankGrid` Criterion)

1. **vs. Independent-Row Classical (Original Criterion):** On `confirm128`, `dp_free_corr_0search` beats `indep_marg_voi_eig_srch12` and `indep_marg_wide_voi_eig_srch12` across `5/5` seeds with board-only and crossed seed×board 95% CIs `> 0`. *(Passed 5/5 suites, 5/5 seeds — but insufficient on its own due to `same_bank` information asymmetry!)*
2. **vs. Bank-Grouped Unknown-Rate `BankGrid` (Post-Audit Strict Criterion, Sonnet 5.6):** To claim a general planning win over bank-grouped classical inference without rate knowledge, `dp_free_corr_0search` must beat `bankgrid_voi_eig_srch12` on **every** suite with a strictly positive seed-level paired $t$ 95% CI (`df=4`). *(Evaluated honestly on the unchanged `3692df3` checkpoints without moving goalposts — see `corr_confirm128.csv` and `README.md` for the exact pass/fail outcome per suite.)*
3. **Emergent Cross-Row Inference (Secondary):** On the zero-observation budget-valid causal audit (`One-Row Bayes AUC == 0.500`, `Δ == 0.0000`), frozen probe achieves `unobs_probe_auc > 0.70`, positive probe shift across `5/5` seeds, and positive planner clean-bank action shift across `5/5` seeds.
4. **Zero-Shot Transfer & DP Gap Decomposition:** Report `12x12_zs_bank2_cal1_b4`, unseen `9x9_zs_bank3_cal1_b4`, and the full `N=128` DP gap split (`corr_dp_decomposition.csv`) honestly regardless of outcome.
