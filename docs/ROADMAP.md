# TinyScientist Research Roadmap (Phases A → F)

This document records the complete multi-stage research protocol and strict gate criteria separating **belief updating**, **active experimental planning**, **mathematically grounded search**, **adaptive curricula**, and **bounded recursive self-improvement (RSI)**.

---

## Completed & Verified Stages

### Phase A — Bayesian Belief Updating (`✅ Passed`)
- **Gate:** Close `≥ 50%` of the log-loss gap between the history-blind row mean and exact Bayesian conditioning across 3 paired seeds, with positive advantage in every seed, exact permutation equivariance, and counterfactual flip direction verification.
- **Result:** The 192K-parameter 2D Axial Transformer closes **95.5–95.7%** of the gap (`91.5%` even with `aux = 0` under unbiased probability-weighted counterfactual twins) and transfers zero-shot to **10×10**, **12×12**, and **unseen 6-switch XOR/Majority Boolean logic families** (`> 95.7%` gap closed, `100.0%` counterfactual flip direction).

### Phase B0 — Marginal Policy Controls (`✅ Reproduced Negative Controls`)
- **Plain RLOO (`prior = 0`, no entropy bonus):** Collapses across all 3 seeds to the local shortcut *"buy all four cheap probes"* (`64.94%`).
- **Residual RLOO (`prior-scale = 8`, `G = 4`):** Freezes softmax near greedy at initialization (`85.61%`), producing zero improvement over the frozen heuristic.

### Phase B1 — Mixed-Cost Planning & Matched-Budget Ablations (`✅ Mixed-Cost Verified / 🔍 Audit Corrected`)
- Trained **100% planner-free (zero DP labels)** on top of frozen Phase A cell states via Policy Iteration + `G = 8` RLOO.
- **5-seed verification (`pair_t0_37k`, `36.8K` params, `32,768` rollouts):** Beat learned greedy on **all 5 seeds** on 512 fresh mixed-cost boards (`87.37%` vs. `84.44%`, `+2.93 pp`) and 512 fresh OOD `XOR/Majority` boards (`86.21%` vs. `83.68%`, `+2.53 pp`).
- **Audit corrections implemented:**
  - Exact canonical holdout filter excluding all **53** sealed `5×8` balanced puzzles (52 held-out + Probe-B) via a dedicated replacement RNG stream, with persisted `best`/`final` checkpoints and split manifests.
  - Documented that the 52 balanced puzzles collapse to **6 decision-equivalence classes** under reply-bit complementation (`[2, 3, 5, 9, 16, 17]`), where exact uniform-tiebreak greedy scores `79.23% / 89.62%` (`206/260`), and 5-seed `pair_t0_37k` narrows to `73.85% / 86.92%` (`+0.58 pp` vs. 5-seed learned greedy).
  - Factorized chunked `PairwisePolicyHead.forward` eliminates the $O(B R^2 C)$ `[B, R, R, C, 70]` memory blowup while preserving bit-exact `state_dict` compatibility (`max_abs_diff < 3e-7`).

### Phase B2 — Objective Alignment & Exact Endgame (`✅ Implemented & Verified`)
- **Mathematical root cause:** Information gain (entropy) and unique singleton identification conflict whenever $|S| > 2^k$ (the under-budgeted identification regime). At $n=4, k=1$, a `2+2` split gives `1.00 bit` (`0%` ID) while `1+3` gives `0.81 bits` (`25%` ID). At $n=32, k=4$, a balanced `16+16` opening caps at `14` singletons while an asymmetric `8+24` peeling opening preserves the full $2^4 - 1 = 15$ ceiling.
- **Unified solution:** Exact combinatorial upper bound $\mathrm{UB}(n, k) = \min(n, 2^k - [n > 2^k])$ drives BOTH zero-search $O(R)$ `ub_peeling` greedy AND exact `b ≤ 2` endgame solvers.

### Phase B3 — Safe Admissible Branch-and-Bound & Latency Scaling (`✅ Implemented & Benchmarked`)
- Replaces unsafe aggressive top-$k$ neural pruning (which drops all optimal openings on a majority of `32×32` boards) with **100% lossless Branch-and-Bound** using provably admissible `UB(n_0, k') + UB(n_1, k')` pre-pruning, smaller-branch-first mid-pruning, and exact `k ≤ 1` leaf resolution.
- Benchmarks unordered Exact DP vs. Admissible B&B (`natural`, `entropy`, `ub_peeling`, `neural_pair_root`, `neural_axial_root`) on exact accuracy, nodes expanded, pruned branches, and single-threaded wall-clock latency across `8×8` through `32×32` (`budget ∈ {4, 5}`), plus anytime node-budgeted and fixed-latency curves.

### Phase B4 & B5.2 — Variable-Size Noisy Belief, Calibrated Value/Stop Heads & 64-Board Parity (`✅ Implemented & Verified`)
- **Objective:** Probabilistic Bayes-risk $R = \mathbf{1}[\hat{h}=h] - \lambda \sum c_t$ with repeated verification probes, heterogeneous sensor reliability ($\epsilon_r \in [0, 0.30]$), active `STOP/COMMIT` (`λ ∈ {0.0, 0.04, 0.12}`), and held-out temperature-scaled calibration (`ece_temp_scaled`).
- **Results (`N=64` equal boards on all 6 suites, 100% Exact DP parity):** `NoisyAxialBeliefNet` closes `94.5–97.5%` of the noisy Bayesian gap (temp scaling cuts zero-shot `16×16` ECE `0.060 → 0.044`). Norm-matched `ctx_enc` + detached heads + RLOO return calibration slashed `dp_free` `value_head` MAE vs. Exact DP to `0.042` (`r=+0.788`, `R²=+0.439`) on `8×8` and `0.063` on `12×12–16×16` (`2.2×` better than `8×8`-distilled), eliminated `λ=0` stop bleed (`0.0%` early stop), and activated `λ=0.12` stopping (`DP-Free+Srch12` `13.92%` vs. `14.26%` DP). `DP-Free+Srch12` statistically beats `Exact VOI+Srch12` on `8×8 ε=0.10` (`[+0.10, +2.02]`) and `8×8 hetero` (`[+0.50, +1.90]`), while `Hybrid+Srch12` edges/matches `Exact VOI+Srch12` on `12×12` (`44.71%`) and zero-shot `16×16` (`37.97%`).

### Phase B5.3 — Unknown i.i.d. Sensor Reliability (`🔍 Saturated by VOI+EIG_tie via Cold-Start VOI Flatness Identity`)
- **Pre-registered 5-new-seed / 8-seed locked `N=256` replication (`PREREG_8X8_COLD_REPLICATION.md`, `rep_8x8_cold_256.csv`, seed `7100001`):** `5/5` fresh seeds (`44..88`) and `8/8` pooled beat old `Wide` (`42.24%` vs. `41.43%`, crossed CI `[+0.41, +1.17]`).
- **Internal red-team counterexample (`voi_flatness_audit.csv`, `tests/test_voi_flatness_and_b54.py`):** Verified the *Cold-Start VOI Flatness Identity* (for 1-step lookahead under 0–1 MAP scoring on a uniform prior with non-constant binary rows and equal expected flip rate $\bar{\epsilon}$, $\mathrm{VOI}_1(r) = \frac{1-2\bar{\epsilon}}{C}$ is identically constant). Adding a 1-line `(VOI/cost, EIG/cost)` tie-break (`VOI+EIG_tie`) jumps independent-prior classical search to `43.03–43.22%` at `0.80–1.17 ms` (`99.3%` of Exact DP `43.51%`, beating 8-seed hybrid), saturating i.i.d. Phase B5.3 (while Phase B5.2 `8x8_hetero` survives at `56.32%` vs. `54.60%` `VOI+EIG_tie`).

### Phase B5.4 — Correlated Multi-Sensor Bank Reliability (`🔍 Beats Indep Wide 5/5 & BankGrid+DP on Cost-Coupled; Trails BankGrid on Cold-Start & 3-Bank ZS`)
- **Setting (`src/corr_unknown.py`, `PREREG_B5_4_CORRELATED_BANKS.md`):** $K \ge 2$ symmetric hardware banks with one latent clean bank ($\epsilon=0.02$) and noisy remaining banks ($\epsilon=0.45$). `SymmetricBankMixin` uses ONLY `same_bank[r, r']`, giving row/col equivariance (`allclose < 1e-5`) and **bit-exact (`torch.equal`) bank-label swap invariance** across arbitrary $K$, with `0` $\epsilon$/bank/DP inputs or labels and `0` hand-coded correlation math (trained weights encode an *implicit prior* from samples).
- **Honest Post-Audit Comparison Including Bank-Grouped `BankGrid` (`corr_confirm128.csv`, 5 seeds `11..55`, 100% Exact Joint DP parity):**
  - **vs. Independent-Row Classical (`Indep Wide VOI+EIG +S12`):** `dp_free_corr_0search` (`Neural0`) beats `Indep Wide` on all `5/5` suites and `5/5` seeds.
  - **vs. Bank-Grouped Unknown-Rate `BankGrid` (flat `Uniform(0, 0.5)` per bank, zero rate knowledge; fast precomputed quadrature table `0.26–5.48 ms`):** Once a classical baseline also receives `same_bank`, `Neural0` **fails** the strict all-suite pass rule against `BankGrid +S12`: `Neural0` beats `BankGrid +S12` (and even `BankGrid +DP`!) cleanly on **`8x8_cost_coupled_cal1_b4`** (where implicit cross-bank mutual exclusivity pays off), is near-parity on `8x8_bank2_cal1_b4` and `12x12_zs_bank2_cal1_b4` (where `LearnedBelief-1Step` beats `BankGrid +S12` across `5/5` seeds), and **loses cleanly** on **`8x8_bank2_cold_b5`** (missing deliberate Step-2 self-verification repeat-probing) and unseen 3-bank **`9x9_zs_bank3_cal1_b4`** (implicit $K=2 \to K=3$ prior shift).
- **DP Gap Decomposition & Zero-Obs Cross-Row Trust (`corr_dp_decomposition.csv`, `corr_zero_obs_cross_row.csv`, `corr_probe_refit_audit.csv`):** On `8x8_bank2_cold_b5` (`N=128`), `CorrBankBeliefNet` is within `0.15–0.55 pp` of Exact Joint Bayes on DP trajectories, proving `>93%` of the `15.7 pp` DP gap is pure planner error (`0–2%` Step-2 repeat rate vs. `~80%` Exact DP, traceable to clairvoyant hindsight bias in nonlinear action-ranking losses). On `100%` unobserved rows (`One-Row Bayes = 0.500`), frozen probes shift positively across `5/5` seeds, Seed 11's smaller linear-probe shift (`+0.094..+0.160` across 5 refits) jumps to `+0.401` (`99.5%` concordance) under a frozen-embedding 2-layer MLP probe, and `5/5` planners drop target-bank querying `78.8–97.5% → 0.0–0.1%`.

### Phase B6.1 & B6.2 — Adaptive Test-Time Compute & Trained VoC Head (`🔍 uniform_n2 Wins / Oracle Needs 13.4–14.9 Attempted Nodes`)
- **B6.1 (`≤12/step` strict cap):** Uniform shallow search (`n=3`) beats heuristic binary `{0,12}` and strict 2-tier `{1,12}` gating.
- **B6.2 (`≤6/step` strict cap, `N=64` out-of-sample, tier-2 aligned to `rem_nodes=5` & faithful `STOP`):** Hindsight `oracle_0_6_pos` reaches `56.31%` (`8×8`) and `44.10%` (`12×12`) with `3.06 / 2.33` hypothetical free-selector nodes, **but actually attempts `13.39 / 14.93` search nodes** (exceeding `uniform_n6`) and is excluded from practical compute claims. Root-feature `VoCHead` (`0→6` AUC `0.59`; `1→6` positive rate `2.6–7.8%`) reaches `56.05%` (`5.78` n) / `43.76%` (`5.65` n), trailing simple **`uniform_n2`** (`56.35%` at `5.25` n / `44.17%` at `5.82` n), which remains the recommended baseline at `b=4`.

### Pre-Release Verification Protocol (`✅ Independent Numerical/CI Verifier + Hardened 12-Gate Audit + 45 Tests in CI`)
- Every release must pass `python3 -m src.verify_paired_results` (`27` board digests, `318` means, `224` board CIs, `19` crossed seed×board CIs, `248` per-seed arrays against `results/split_manifest.json`), `python3 -m src.audit_gate` (12/12 gates), and `45` unit/regression/negative-mutation tests (including B5.3 & B5.4 winner-reversal mutation traps and the Cold-Start VOI Flatness Theorem proof), all enforced in `.github/workflows/ci.yml` (see [`docs/AUDIT_PROTOCOL.md`](AUDIT_PROTOCOL.md)).

### Phase C & Phase D–E — Adaptive Curriculum & Bounded RSI (`⏸️ Paused Pending B6.3 / C2`)
- Completed honest null/inconclusive baselines (`uniform` led Phase C sealed splits; Phase D–E memory-reset control caught `+3.0–3.3 pp` archive confound; decoupled `bank_rng`/`pert_rng` RNG stream bug fixed in `src/train_rsi.py`).
- **Decision:** Keep RSI formally paused until we establish a verified positive-control teacher with demonstrably distinct teaching schedules.

---

## Next Research Stages (Gated Sequentially)

### Phase B5.4 / B6.3 — Continuous Unknown Noise, Deeper Budgets (`b ≥ 6`) & Cell-Level VoC
- Extend unknown sensor reliability from discrete bimodal $\epsilon_r \in \{0.02, 0.45\}$ to continuous Beta-prior unknown noise and non-stationary sensor drift (where closed-form exact marginal DP becomes intractable).
- Test a **cell-level axial VoC head** at deeper search horizons (`b ∈ {6, 8}`) where lookahead reversals are more frequent (`>20%` of states) to see whether richer internal representations push VoC predictability above `AUC > 0.80` and beat uniform shallow search out-of-sample.

### Phase C2 / D2–E2 — Mature-Checkpoint Curriculum & Positive-Control RSI
- Resume curriculum and recursive controller experiments ONLY after:
  1. Parent controllers produce demonstrably distinct teaching schedules (verified via bank-disagreement logs),
  2. A deliberate positive-control teacher is detected reliably above paired bootstrap noise, and
  3. All evaluation passes disjointness, memory-reset, and matched-compute controls.

### Phase F — Real-World Active Learning / Robotics Deployment & Causal Interpretability
- Apply uncertainty-aware experimental query selection to real active-sensing / robotic disambiguation tasks and run causal activation patching on internal belief, value, and emergent sensor-trust representations.
