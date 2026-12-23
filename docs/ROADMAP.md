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

### Phase C & Phase D–E — Adaptive Curriculum & Bounded RSI (`⏸️ Paused Pending B4–B5`)
- Completed honest null/inconclusive baselines (`uniform` led Phase C sealed splits; Phase D–E memory-reset control caught `+3.0–3.3 pp` archive confound; decoupled `bank_rng`/`pert_rng` RNG stream bug fixed in `src/train_rsi.py`).
- **Decision:** Keep RSI formally paused until Phases B4–B5 produce non-trivial multi-regime neural policies and genuinely distinct teaching distributions with a working positive control.

---

## Next Research Stages (Gated Sequentially)

### Phase B4 — Variable-Size & Variable-Budget Pretraining + Value/Ranking Distillation
- Train belief and planner heads natively across variable `(R, C, budget)` regimes (e.g., `6×6` to `32×32`, under-budgeted and ample-budgeted regimes) with objective-aligned singleton-peeling training targets (rollout-derived, zero DP labels).
- Measure whether variable-size training closes the `32×32` neural ranking gap and improves anytime search under strict latency parity.

### Phase B5 — Noisy Observations & Probabilistic Belief Tracking (Where Exact Bitmask DP Breaks)
- Introduce observation flip noise $\epsilon > 0$ and continuous/partial sensor observations where exact binary bitmask elimination is no longer lossless and exact POMDP DP becomes intractable (`O(R^b)` belief trees).
- This defines the core regime where neural belief tracking + neural-guided search can genuinely beat classical exact solvers at matched wall-clock latency.

### Phase C2 / D2–E2 — Mature-Checkpoint Curriculum & Positive-Control RSI
- Resume curriculum and recursive controller experiments ONLY after:
  1. Parent controllers produce demonstrably distinct teaching schedules (verified via bank-disagreement logs),
  2. A deliberate positive-control teacher is detected reliably above paired bootstrap noise, and
  3. All evaluation passes disjointness, memory-reset, and matched-compute controls.

### Phase F — Real-World Active Learning / Robotics Deployment & Causal Interpretability
- Apply uncertainty-aware experimental query selection to real active-sensing / robotic disambiguation tasks and run causal activation patching on internal belief/value representations.
