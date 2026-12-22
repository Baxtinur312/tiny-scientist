# TinyScientist Research Roadmap (Phases A → F)

This document records the complete multi-stage research protocol and strict gate criteria separating **belief updating**, **active experimental planning**, **adaptive curricula**, and **bounded recursive self-improvement (RSI)**.

---

## Completed & Verified Stages

### Phase A — Bayesian Belief Updating (`✅ Passed`)
- **Gate:** Close `≥ 50%` of the log-loss gap between the history-blind row mean and exact Bayesian conditioning across 3 paired seeds, with positive advantage in every seed, exact permutation equivariance, and counterfactual flip direction verification.
- **Result:** The 192K-parameter 2D Axial Transformer closes **95.5–95.7%** of the gap (`91.5%` even with `aux = 0` under unbiased probability-weighted counterfactual twins) and transfers zero-shot to **10×10**, **12×12**, and **unseen 6-switch XOR/Majority Boolean logic families** (`> 95.7%` gap closed, `100.0%` counterfactual flip direction).

### Phase B0 — Marginal Policy Controls (`✅ Reproduced Negative Controls`)
- **Plain RLOO (`prior = 0`, no entropy bonus):** Collapses across all 3 seeds to the local shortcut *"buy all four cheap probes"* (`64.94%`).
- **Residual RLOO (`prior-scale = 8`, `G = 4`):** Freezes softmax near greedy at initialization (`85.61%`), producing zero improvement over the frozen heuristic.

### Phase B1 — Upgraded Multi-Step Axial Planning (`✅ Active / Evaluated`)
- Replaces the marginal-only head with **2 permutation-equivariant Axial Planning Blocks** (`~75K` params) over the frozen Phase A `(B, R, C, 64)` cell representations + `[cost, budget, legal, observed, col_belief, row_entropy]`.
- Trained **100% planner-free (zero DP labels)** via **2-round all-depth Iterated Policy Improvement (`Q(s, a)` across $t \in \{0, 1, 2, 3\}$)** with paired preference ranking, followed by **`G = 8` entropy-regularized RLOO** fine-tuning.

---

## Planned Research Stages (Gated Sequentially)

### Phase C — Self-Directed Curriculum & Anti-Forgetting Replay (RQ2)
Four matched-budget arms on disjoint 6-switch Boolean logic splits (AND/OR/NOT familiar vs. sealed XOR/Parity/Majority OOD, deduplicated by canonical 64-bit truth table and colored bipartite graph isomorphism):

| Arm | Fresh Uniform | Adaptive (Learning Progress) | Prioritized Historical Replay |
| :--- | :---: | :---: | :---: |
| `Uniform` | 100% | 0% | 0% |
| `Challenger` | 60% | 40% | 0% |
| `Archive` | 60% | 0% | 40% |
| `Combined` | 20% | 40% | 40% |

- Direct forgetting metric: re-evaluate a fixed retention cohort every 64 updates to measure the fraction of previously solved episodes lost and regained.
- Persistent AdamW state across all curriculum refreshes (fixing the optimizer-reset confounder discovered in our earlier audit).

### Phase D–E — Bounded Recursive Self-Improvement (`C0 → C1 → C2`)
Separates the **Solver $S$** from a compact telemetry-conditioned **Curriculum Controller $C$** (~8–12 parameters mapping per-stratum success, learning-progress slope, staleness, zero-advantage rate, and remaining budget to stratum allocation weights, trained with **Common Random Numbers** to control variance):

1. **Teacher Transfer Test:** Freeze $C_0, C_1, C_2$ and measure mean gain on identical freshly reset solvers:
   $$F(C) = \mathbb{E}\bigl[S_{\text{after}}(C) - S_{\text{before}}\bigr], \qquad \Delta_{\text{teacher}} = F(C_2) - F(C_0)$$
2. **Stronger Recursive Transfer Test:** Give frozen $C_0$ and $C_1$ identical copies of the *same* fresh child controller $C_{\text{fresh}}$ (equal compute budget, identical initial weights/optimizer/empty archive) and measure whether the child trained by $C_1$ becomes a stronger teacher on independent reset solvers:
   $$\Delta_{\text{RSI}} = F\bigl(\text{child trained by } C_1\bigr) - F\bigl(\text{child trained by } C_0\bigr)$$
3. **Memory-Reset Control:** Repeat with empty vs. shared vs. private archives to distinguish genuine improvement of the teaching procedure from retained board memory.

### Phase F — Interpretability & Inference-Time Compute Scaling (RQ3 & RQ4)
- **RQ3:** Model-based 1-step and depth-2 lookahead using the pretrained belief predictor at test time vs. single-pass `AxialPlanner` on an accuracy-vs-FLOPs Pareto frontier.
- **RQ4:** Causal activation patching on paired counterfactual boards to verify whether internal posterior representations causally drive probe selection (beyond correlational linear probes).
