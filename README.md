# TinyScientist (`tiny-scientist`)

> **Research Questions:**
> 1. **Belief Updating (Phase A):** *Can a small permutation-equivariant Transformer learn Bayesian belief updating from raw tables without hardcoded posterior math?*
> 2. **Active Planning (Phase B):** *Can it learn multi-step mixed-cost experimental design purely from terminal outcomes—without DP-oracle labels?*
> 3. **Adaptive Curricula & Bounded RSI (Phases C–E):** *Do adaptive curricula, prioritized replay, and multi-generation curriculum controllers (`C0 → C1 → C2`) genuinely improve fresh learners and produce stronger child controllers under strict memory-reset and matched-budget controls?*

A reproducible PyTorch research codebase covering **Phases A, B0, B1, C, and D–E**—reporting **both decisive positive breakthroughs (Phases A & B1) and honest, rigorously controlled negative/null findings (Phases C & D–E)**, with exact Dynamic Programming (DP) and exact Bayesian posteriors strictly sealed to evaluation.

---

## Executive Summary of Measured Results

| Phase | Research Question | Verdict | Headline Measured Result |
| :---: | :--- | :---: | :--- |
| **A** | Bayesian belief updating (`192K` Axial Transformer) | **✅ Passed** | **95.7%** Bayesian gap closed (`100.0%` flip direction; `91.5%` even with `aux=0`); **95.8–96.1%** zero-shot transfer to `10×10`, `12×12`, and OOD `XOR/Majority`. |
| **B0** | Marginal-only RLOO controls | **⚠️ Controls** | Plain RLOO collapsed to *"buy all 4 cheap probes"* (`64.94%`); `prior-scale=8` froze softmax at greedy (`85.61%`, `+0.00 pp`). |
| **B1** | Multi-step Axial planning (`120K` + all-depth PI + `G=8` RLOO) | **✅ Passed** | **`88.90%`** (**`+3.29 pp`** over greedy, **`55.8%`** of DP headroom closed with **zero DP labels**), **`+2.34 pp`** zero-shot OOD `XOR/Majority`, **`100.0%`** Probe-B avoidance (`300/300` perms). |
| **C** | 5-arm adaptive curriculum & direct forgetting (`5` seeds, persistent AdamW) | **🔍 Null / Honest Negative** | `uniform` (`100%` fresh) beat heuristic `challenger`, `archive`, `random_replay`, and `combined` on sealed familiar (`67.77%`) & OOD (`80.12%`); direct forgetting clustered at `11.1–12.0%` across all arms. |
| **D–E** | Bounded RSI controller transfer (`C0 → C1 → C2`, `215K` rollouts) | **🔍 Confound Caught / Inconclusive** | Memory-reset control caught a **`+3.0–3.3 pp` archive confound** (`C2` dropped `+6.95/+6.66 pp → +3.66 pp` when reset); `D_teacher = +2.00 pp` (95% CI `[-2.46, +7.19]`) and `D_recursive = +0.00 pp` (parent `C0`/`C1` weights stayed near-flat). |

---

## 1. Phase A — Bayesian Belief Updating (`192,258` Params, 3 Seeds)

Evaluated at $t = 2$ observations across 1,024 fixed $8 \times 8$ boards (history-blind = `0.62575` nats; exact Bayes = `0.40141` nats):

| Architecture | Sampling | Hidden-Col Aux | Mean Log Loss (↓) | Bayesian Gap Closed | Counterfactual Flip Dir | Perm Equivariance Max Err |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Flat Causal + RoPE (`191K`) | Natural | `0.25` | `0.68739` | `-27.5%` | `52.1%` | `1.1e-01` |
| **2D Axial (`192K`)** | Natural | `0.25` | `0.41156` | **`95.5%`** | `100.0%` | `2.7e-07` |
| **2D Axial (`192K`)** | Weighted Twins | `0.25` | **`0.41104`** | **`95.7%`** | **`100.0%`** | **`2.0e-07`** |
| **2D Axial (`192K`)** | Natural | `0.00` *(outcome-only)* | `0.43036` | `87.1%` | `100.0%` | `3.6e-07` |
| **2D Axial (`192K`)** | Weighted Twins | `0.00` *(outcome-only)* | **`0.42039`** | **`91.5%`** | `100.0%` | `3.6e-07` |

Zero-shot belief transfer (trained only on random $8 \times 8$ boards): **`96.0%`** ($10 \times 10$), **`96.1%`** ($12 \times 12$), **`95.2%`** (`AND/OR/NOT`), and **`95.8%`** (held-out OOD `XOR/Parity/Majority`).

![Phase A Belief Updating and Zero-Shot Transfer](docs/figures/phase_a_belief.png)

---

## 2. Phase B0 vs. Upgraded Phase B1 — Active Planning (Zero DP Labels, 3 Seeds)

Evaluated on **128 Mixed-Cost $8 \times 8$ boards × 8 secrets (`1,024` eps/seed)**, **128 held-out OOD `XOR/Majority` boards (`1,024` eps/seed)**, and **100 random permutations of the 5-row Probe-B trap**:

| Method | Mixed-Cost Dev | vs. Learned Greedy | DP Headroom Closed | OOD `XOR/Majority` | Avoids Trap Probe B | Probe-B 3-Step Solve | All-4-Cheap Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Actions | `34.96%` | `-50.65 pp` | — | `31.74%` | — | — | — |
| `b0_plain_rloo` *(shortcut)* | `64.94%` | `-20.67 pp` | — | `60.35%` | `91.7%` | `98.8%` | **100.0%** |
| Exact EIG / Cost *(oracle belief)* | `85.25%` | `-0.36 pp` | — | `82.91%` | — | — | — |
| `b0_prior8_rloo` *(frozen softmax)* | `85.61%` | `+0.00 pp` | `0.0%` | `83.40%` | `33.3%` | `66.7%` | `75.8%` |
| `b1_pair_t0` *(Pair MLP, `t=0`)* | `87.70%` | `+2.08 pp` | `35.4%` | `84.64%` | `100.0%` | `100.0%` | `62.3%` |
| **`b1_axial_pi` (Upgraded B1)** | **`88.90%`** | **`+3.29 pp`** | **`55.8%`** | **`85.74%`** *(+2.34 pp)* | **`100.0%`** | **`100.0%`** | **`56.4%`** |
| Exact DP Upper Bound *(eval only)* | `91.50%` | `+5.89 pp` | `100.0%` | `89.45%` | — | — | — |

- Every seed of `b1_axial_pi` (`88.57%`, `89.06%`, `89.06%`, SD `0.28 pp`) cleared the `+1.0 pp` gate by >3× using **2 Axial Planning Blocks** (`120K` params) trained via **all-depth Iterated Policy Improvement (`t ∈ {0..3}`)** + **`G=8` entropy-regularized RLOO** with zero DP training labels.

![Phase B0 vs Upgraded B1 Planning](docs/figures/phase_b_planning.png)

---

## 3. Phase C — 5-Arm Adaptive Curriculum & Direct Forgetting (5 Paired Seeds)

Run on **canonicalized, permutation-deduplicated disjoint 6-switch Boolean splits** (`0` cross-split isomorphic collisions across `dev`, `retention`, `sealed_familiar`, and `sealed_ood_xor_maj`) with **persistent AdamW** (`6,144` rollouts/arm, 4 heterogeneous strata: `shallow_mixed`, `compound_mixed`, `cost_scarce_3c`, `correlated_probes`):

| Arm | Fresh / Chal / Replay | Dev Best | Sealed Familiar (`1,536` eps) | Sealed OOD `XOR/Maj` (`1,536` eps) | Final Forgetting | Recovery Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`uniform`** | `100 / 0 / 0` | **`71.78%`** | **`67.77%`** | **`80.12%`** | `11.4%` | **`64.7%`** |
| `archive` *(prioritized)* | `60 / 0 / 40` | `70.47%` | `67.63%` | `79.57%` | `12.0%` | `61.0%` |
| `combined` | `20 / 40 / 40` | `70.12%` | `67.01%` | `78.66%` | `11.5%` | `56.0%` |
| `random_replay` | `60 / 0 / 40` | `69.65%` | `66.84%` | `79.30%` | `11.3%` | `62.2%` |
| `challenger` *(LP strata)* | `60 / 40 / 0` | `69.38%` | `66.33%` | `76.35%` | **`11.1%`** | `60.4%` |
| *Reference: Exact Greedy / DP* | — | `73.34 / 77.83%` | `68.62 / 75.72%` | `82.10 / 89.00%` | — | — |

**Key scientific findings:**
- In a fresh procedural stream, **100% fresh diversity (`uniform`) outperformed heuristic replay and learning-progress stratification** on sealed OOD (`80.12%` vs `76.35%` for `challenger`), because replaying 40% past boards reduced unique training diversity.
- With **persistent AdamW**, direct forgetting on the 512-episode fixed retention cohort remained tightly clustered (`11.1%–12.0%`) across all 5 arms—confirming that earlier sharp collapses were optimizer-induced rather than intrinsic catastrophic forgetting.
- Seed-level flips (`archive` won on seeds `11` and `22`, while `uniform` won on `33` and `55`) demonstrate why single-seed curriculum claims are unreliable.

![Phase C 5-Arm Curriculum and Direct Forgetting](docs/figures/phase_c_curriculum.png)

---

## 4. Phase D–E — Bounded Recursive Self-Improvement (`C0 → C1 → C2`)

Separates **Solver $S$** from a compact 10-parameter telemetry-conditioned **Curriculum Controller $C$** (`6` per-stratum/bank telemetry weights + `4` replay weights), trained via antithetic Common-Random-Numbers ES across 4 Teaching Problem Banks (`215,040` total solver rollouts):

| Evaluation Condition | Mean Solver Gain $F(C)$ | 95% Paired Bootstrap CI / Notes |
| :--- | :---: | :--- |
| `Uniform` Baseline *(reset archive)* | `+6.01 pp` | Baseline on 8 independent reset solvers |
| `C0` *(initial teacher, reset archive)* | `+1.66 pp` | `15,360` meta-rollouts |
| `C1` *(parent = `C0`, reset archive)* | `+5.19 pp` | `15,360` meta-rollouts |
| `C2` *(parent = `C1`, reset archive)* | `+3.66 pp` | `D_teacher = F(C2) - F(C0) = +2.00 pp`, 95% CI `[-2.46, +7.19]` |
| `NonRec` *(matched budget, uniform banks)* | `+4.90 pp` | `D(C2 - NonRec) = -1.24 pp`, 95% CI `[-4.98, +1.94]` |
| `Shuffled Parent` *(same bank counts, shuffled)* | `+6.45 pp` | Outperformed ordered `C2` under reset memory |
| **Memory Control:** `C2 + Shared Archive` | **`+6.95 pp`** | **+3.29 pp above memory-reset `C2`!** |
| **Memory Control:** `C2 + Private Archive` | **`+6.66 pp`** | **+3.00 pp above memory-reset `C2`!** |
| **Test 2 (`D_recursive`, 4 fresh child starts)** | **`+0.00 pp`** | 95% CI `[+0.00, +0.00]` — `banks_c0 == banks_c1` on all 4 children |

**Honest scientific verdict (`inconclusive_ci_spans_zero`):**
1. **Confound caught by memory-reset control:** Evaluating `C2` with a retained/shared archive produced `+6.66` to `+6.95 pp` (seemingly beating `Uniform` `+6.01 pp`), but **resetting the archive dropped `C2` to `+3.66 pp`**—proving that retained board memory, not an improved stateless teaching algorithm, drove the apparent gain.
2. **Why `D_recursive = +0.00 pp`:** After 8 meta-steps (`15,360` rollouts), `C0` and `C1`'s bank weights drifted by `< 0.13`, leaving their softmax bank distributions nearly uniform and causing both parents to draw identical bank sequences under paired RNG seeds. Establishing a non-null recursive transfer effect requires sharper controller parameterization, lower-variance inner solver initialization (bootstrapping from `learned_eig_cost` as in Phase B1), and larger meta-step budgets.

![Phase D-E Teacher Transfer and Recursive Transfer](docs/figures/phase_de_rsi.png)

---

## Interactive Lab, Cloud Notebook, & Quick Start

- **Interactive Browser Lab:** Open [`web/index.html`](web/index.html) directly to step through the **5-Row Probe-B Trap** and random **Mixed-Cost $8 \times 8$** boards against Greedy EIG/Cost and Exact DP.
- **Colab / Kaggle GPU Notebook:** [`notebooks/TinyScientist_Colab_Kaggle.ipynb`](notebooks/TinyScientist_Colab_Kaggle.ipynb) (auto-detects `cuda → mps → cpu`).

```bash
# Run all 10 unit, mathematical, permutation-equivariance, and split-disjointness tests
pytest -v

# Phase A: 3-seed Flat vs. 2D Axial Belief Pretraining + Zero-Shot Transfer
python3 -m src.train_belief --device auto --seeds 11 22 33 --save --transfer --out results/phase_a_compare
python3 -m src.train_belief --device auto --arch axial --aux 0 --seeds 11 22 33 --out results/phase_a_no_aux

# Phase B0 vs. Upgraded Phase B1 Planning
python3 -m src.train_planner --device auto --base results/phase_a_compare --sampling natural --seeds 11 22 33 --out results/phase_b

# Phase C: 5-seed Disjoint Boolean 5-Arm Curriculum & Direct Forgetting
python3 -m src.train_curriculum --device auto --seeds 11 22 33 44 55 --steps 192 --out results/phase_c

# Phase D-E: Bounded RSI Teacher & Recursive Transfer Tests
python3 -m src.train_rsi --device auto --meta-steps 8 --n-eval-solvers 8 --n-child-starts 4 --out results/phase_de_rsi

# Regenerate all 4 figures
python3 experiments/plot_results.py
```

---

## Project Structure

```text
tiny-scientist/
├── src/
│   ├── envs.py                   # Mixed-cost boards, 6-switch Boolean rules, exact evals, Probe-B trap
│   ├── models.py                 # FlatCausalNet, AxialBeliefNet (192K), B0 Marginal, B1 Pairwise, AxialPlanner (120K)
│   ├── splits.py                 # Permutation-deduplicated 6-switch Boolean splits & manifest auditor
│   ├── train_belief.py           # Phase A pretraining + weighted counterfactual twins + zero-shot transfer
│   ├── train_planner.py          # Phase B0 & B1 all-depth Iterated Policy Improvement + G=8 RLOO
│   ├── train_curriculum.py       # Phase C 5-arm matched-budget curriculum & direct forgetting study
│   └── train_rsi.py              # Phase D-E 10-param contextual controller, memory controls, Teacher & Recursive Transfer
├── tests/
│   ├── test_invariants.py        # Masking, branch weights, permutation equivariance (8/10/12), Boolean OOD dedup
│   ├── test_planner.py           # RLOO advantages, legal rollouts, all-depth continuation sampler, Probe-B
│   └── test_curriculum_rsi.py    # Zero cross-split isomorphic collisions, archive/challenger weights, bootstrap CI
├── experiments/
│   └── plot_results.py           # Generates all 4 figures from measured CSV/JSON outputs
├── notebooks/
│   └── TinyScientist_Colab_Kaggle.ipynb
├── web/index.html                # Zero-build interactive Probe-B & Mixed-Cost lab
├── docs/
│   ├── ROADMAP.md
│   └── figures/                  # phase_a_belief.png, phase_b_planning.png, phase_c_curriculum.png, phase_de_rsi.png
├── results/                      # Full reproducible CSV & JSON logs for Phases A, B, C, and D-E
└── .github/workflows/ci.yml      # Automated CPU PyTorch test suite, Phase A smoke test, JS validation
```

---

## References

- Ho, J., Kalchbrenner, N., Weissenborn, D., & Salimans, T. (2019). Axial Attention in Multidimensional Transformers. *arXiv:1912.12180*.
- Foster, A., Ivanova, D. R., Malik, I., & Rainforth, T. (2021). Deep Adaptive Design: Amortizing Sequential Bayesian Experimental Design. *ICML 2021*.
- Jiang, M., Grefenstette, E., & Rocktäschel, T. (2021). Prioritized Level Replay. *ICML 2021*.
- Ahmadian, A., et al. (2024). Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs. *ACL 2024*.
