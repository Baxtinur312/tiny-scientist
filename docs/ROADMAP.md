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

### Phase B5.4 — Correlated Multi-Sensor Bank Reliability (`🔍 Architecture Verified at 65.26%; DP-Free Self-Play Gains +1.01 pp on confirm128_v2, Misses +4 pp Bar`)
- **Setting (`src/corr_unknown.py`, `PREREG_B5_4_CORRELATED_BANKS.md`):** $K \ge 2$ symmetric hardware banks with one latent clean bank ($\epsilon=0.02$) and noisy remaining banks ($\epsilon=0.45$). `SymmetricBankMixin` uses ONLY `same_bank[r, r']`, giving row/col equivariance (`allclose < 1e-5`) and **bit-exact (`torch.equal`) bank-label swap invariance** across arbitrary $K$, with `0` $\epsilon$/bank/DP inputs or labels and `0` hand-coded correlation math (trained weights encode an *implicit prior* from samples).
- **Stage 1 Post-Audit Comparators & Diagnostics (`corr_confirm128.csv`, `corr_fitted_and_lb_baselines.csv`, `corr_telescoping_and_drift.csv`, `corr_target_ceilings.csv`):**
  - **Stronger classical baselines:** While `Neural0` beats `Indep Wide` on `5/5` suites and beats flat `BankGrid +S12/+DP` on `cost_coupled`, Astra 6.3's data-fitted 2-bank classical moment estimator (`Fitted Joint`, fitted on the exact same `40,800` observable `(y_next, h)` examples/seed) beats `Neural0` on all 4/4 two-bank suites (`0/5` seeds, even at 0-search) and `Fitted Joint + DP` matches Exact DP within `0.002 pp` (inapplicable to 3-bank `9×9`). Conversely, no-training multi-step lookahead on frozen `CorrBankBeliefNet` (`LB-3Step`, `0` oracle) reaches `60.01%` on `confirm128` cold start (`LB-DP = 62.43%` on `dev64`).
  - **Exact path-specific decomposition & TV drift:** On `confirm128` cold start, `92.55%` (`14.54 / 15.71 pp`, seed range `86.58%–95.96%`) is action-choice gap with exact additive telescoping `D1:1.39 + D2:5.48 + D3:4.17 + D4:1.27 + D5:2.23 + Final:1.17 pp`, on-policy belief TV distance drifts `0.014 → 0.133`, 1-round heuristic continuation (`34.84%` alone) caps training at `59.75%` vs. `66.51%` after 3 PI rounds, and banning Step-2 repeat from Exact DP costs only `-1.79 pp`.
  - **Zero-observation cross-row trust (`corr_zero_obs_cross_row.csv`, `corr_probe_refit_audit.csv`, `corr_counterfactual_boards.json`):** On `100%` unobserved rows (`One-Row Bayes = 0.500`), frozen probes shift positively across `5/5` seeds (Seed-11 2-layer MLP decodability `+0.401`, kept distinct from causal use) and `5/5` planners drop target-bank querying `78.8–97.5% → 0.0–0.1%`.
- **Stage 2 Isolated `dev64` Ablations & Stage 3 DP-Free 2×2 on `1×` Belief (`src/corr_stage2_3.py`, `corr_stage2_dev64_ablations.csv`, `corr_stage3_dev64_2x2.csv`, `corr_confirm128_v2.csv`):**
  - **Stage 2 on `1×` belief:** Arm B (`Exact DP Q*`) hits `65.26%` cold (`85.4%` Step-2 repeat, closing `83.5%` of 1-step→DP gap), while **Arm A (`Exact 1-step VOI+EIG`) missed its `1.0 pp` bar** (`-1.22 pp` cold, `-1.51 pp` `12×12`). Scaling `4×`/`16×` changed `k_mc` (`4 → 1`), so ranking-loss bias is not claimed from that sweep; in matched Stage 3 `k_mc=1`, `bce_plus_rank` beat `bce_only` on all 5/5 suites.
  - **Stage 3 on `1×` belief (`confirm128_v2`, seeds `8200001..8200005`):** Winner `selfplay3_bce_rank_post_rloo` improves all 5/5 suites over `71b0edc Neural0` (`+1.01 pp` avg, `0` regressions), but most of the `dev64` gain (`+0.83` of `+0.99 pp`) came from higher budget (`1500×4` vs `320×2`, pure matched self-play `+0.16 pp` eq-5 / `+1.10 pp` cold), and it missed the `+4.0 pp` cold-start bar (`+1.68 pp`, seed-$t$ `[-0.86, +4.22]`).
- **`4×` (`7,200`-Step) Belief-Net Fix (`src/corr_belief4x.py`, isolated `results/phase_b5_4_belief4x/`):**
  - Training all 5 seeds for `4×` steps (`7,200`, `188s`/seed) slashes on-policy terminal TV `2×–5×` across all 5 suites (`0.132→0.043` cold, `0.158→0.033` cal1), yields `100.0%` zero-obs linear probe concordance on all 5/5 seeds (`s11 +0.092→+0.611`), and lifts no-training `LB-3Step` (`0` oracle) on `confirm128` to **`65.91%`** cold (`+5.90 pp`, seed-$t$ `[+1.73, +10.07]`), **`58.77%`** cal1, **`55.60%`** cc, **`52.79%`** `12×12`, and **`44.85%`** 3-bank.
  - On `dev64` exploratory runs (`belief4x_planners_dev64.csv`), `4×` belief makes Arm A pass `<1.0 pp` on all 4 two-bank suites, lifts Arm B to **`65.72%`** cold (`87.1%` Step-2 repeat), lifts matched `320×2` DP-free `Neural0` by `+4.33 pp` cold (`55.76%`), and yields a genuine `+2.34 pp` matched self-play gain (`54.52% → 56.86%`, `23.1%` Step-2 repeat).
- **Stage 1 Closed-Loop `ExIt` Ablations & Locked `confirm128_v3` (`src/corr_exit_search.py`, `src/corr_exit.py`, Amendment 4):**
  - Persisted/hashed frozen `4×` Gen 0 planner pairs (`corr_planner_4x_gen0-seed{11..55}.pt`, `max_board_diff = 4.98e-7`), audited Seed-11 determinism (`0.0` weight diff at matched threads), confirmed `<0.01 pp` STOP delta, and measured `+3.50 pp` `12×12` shortlist gain from `Policy_Gen0` over heuristic top-4 at 30% fewer states.
  - Across all 6 compute-matched `dev64` arms (`E0`, `E1`, `E1_aux_rank`, `E2`, `E3`, `E3b`), pre-selected `E1_aux_rank_subablation` passed every pre-registered gate on one-shot locked `confirm128_v3` (`N=128`, seeds `8300001..8300005`): `8×8` cold `56.11% → 64.89%` (`Gen 1..3: 64.60% → 64.77% → 64.89%`, `89.8%` Step-2 repeat), closing **`84.04%`** of `Gen 0 → LB-3Step` (**`Δ70 = +1.47 pp`**, seed-$t$ `[+0.74, +2.19]`), beating `Fitted Joint 0-srch` by **`+8.88 pp`** and `BankGrid +S12` by **`+9.42 pp`**, with zero protected-suite regressions (`+0.53` to `+2.21 pp`). Controlled `E3` vs. `E3b` showed extra belief steps—not on-policy trajectory weighting—explained `E3`'s gain over `E2`.

### Track R0 — Bounded RSI V2 Measurement Repair & 5-Lineage Pilot (`src/rsi_v2.py`, `PREREG_BOUNDED_RSI_V2.md`)
- Repaired all verified Phase D–E controller defects: `0/8` dead parent weights across 1,024 contexts (replacing constant `budget_rem` with option-dependent interactions), `8/8` round-robin `(bank, snapshot)` coverage + exposure-preserving shuffle, cryptographic RNG keying, exact toy measurement controls (`0.00 pp` null vs. `+6.25 pp` positive), and an inactive-intervention power-estimation guard.
- Retained Pilot v1 (`rsi_v2_pilot_v1_inactive_diag.json`, unnormalized ES `TV=0.010`) transparently; Active Pilot v2 (`rsi_v2_pilot_summary.json`, `TV=0.154` Shared / `0.085` Dedicated, `5%` identical schedules) measured `Mode R-Shared` `Δ_RSI = +0.29 pp` (`[-0.06, +0.69]`, `SD = 0.47 pp`) and `Mode R-Dedicated` `-0.22 pp` (`[-0.50, +0.06]`), ruling out a `+1.0 pp` effect in this 1-lever substrate and sizing Stage 3 confirmation (`N ≈ 24–32` lineages or Stage 2 substrate).

### Phase B6.1 & B6.2 — Adaptive Test-Time Compute & Trained VoC Head (`🔍 uniform_n2 Wins / Oracle Needs 13.4–14.9 Attempted Nodes`)
- **B6.1 (`≤12/step` strict cap):** Uniform shallow search (`n=3`) beats heuristic binary `{0,12}` and strict 2-tier `{1,12}` gating.
- **B6.2 (`≤6/step` strict cap, `N=64` out-of-sample, tier-2 aligned to `rem_nodes=5` & faithful `STOP`):** Hindsight `oracle_0_6_pos` reaches `56.31%` (`8×8`) and `44.10%` (`12×12`) with `3.06 / 2.33` hypothetical free-selector nodes, **but actually attempts `13.39 / 14.93` search nodes** (exceeding `uniform_n6`) and is excluded from practical compute claims. Root-feature `VoCHead` (`0→6` AUC `0.59`; `1→6` positive rate `2.6–7.8%`) reaches `56.05%` (`5.78` n) / `43.76%` (`5.65` n), trailing simple **`uniform_n2`** (`56.35%` at `5.25` n / `44.17%` at `5.82` n), which remains the recommended baseline at `b=4`.

### Pre-Release Verification Protocol (`✅ Independent Numerical/CI Verifier + Hardened 12-Gate Audit + 56 Tests in CI`)
- Every release must pass `python3 -m src.verify_paired_results` (`32` board digests, `531` means, `264` board CIs, `49` crossed seed×board CIs, `20` seed-$t$ CIs, `373` per-seed arrays, `84` live classical replays, `56` hashed `.pt` digests & `20` live neural replays against `results/split_manifest.json`), `python3 -m src.audit_gate` (12/12 gates), and `56` unit/regression/negative-mutation tests (including `mutation71.py` internal-consistency traps, `tamper_checker.py` joint CSV+JSON attacks, and Stage-3 DP-free oracle purity), all enforced in `.github/workflows/ci.yml` (see [`docs/AUDIT_PROTOCOL.md`](AUDIT_PROTOCOL.md)).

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
