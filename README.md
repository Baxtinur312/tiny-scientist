# TinyScientist (`tiny-scientist`)

> **Research Question:** *Can a small Transformer learn Bayesian belief updating and multi-step active experimental design purely from verifiable outcomes—without exact-planner supervision—and generalize zero-shot to unseen logic families?*

A reproducible PyTorch research codebase investigating **Phase A (Belief Updating)** and **Phase B0 / Upgraded Phase B1 (Planner-Free Active Experimental Design)** in compact, permutation-equivariant **2D Axial Transformers** (`192K` belief parameters + `120K` axial planning parameters).

---

## Core Experimental Findings (3 Paired Seeds: 11, 22, 33)

Every number below is measured directly from `src/train_belief.py` and `src/train_planner.py`. **Exact Dynamic Programming (DP) and exact Bayesian posteriors are strictly sealed to evaluation and baselines—never used as training labels or model inputs.**

### Phase A — Bayesian Belief Updating (`192,258` Params)

Evaluated at $t = 2$ observations across 1,024 fixed $8 \times 8$ development boards (history-blind baseline = `0.62575` nats; exact Bayesian conditioning = `0.40141` nats):

| Architecture | Sampling | Hidden-Col Aux (`aux`) | Mean Log Loss (↓) | Bayesian Gap Closed | Counterfactual Flip Dir | Perm Equivariance Max Err |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Flat Causal + RoPE (`191K`) | Natural | `0.25` | `0.68739` | `-27.5%` | `52.1%` | `1.1e-01` |
| **2D Axial Transformer (`192K`)** | Natural | `0.25` | **`0.41156`** | **`95.5%`** | **`100.0%`** | **`2.7e-07`** |
| **2D Axial Transformer (`192K`)** | Weighted Twins | `0.25` | **`0.41104`** | **`95.7%`** | **`100.0%`** | **`2.0e-07`** |
| **2D Axial Transformer (`192K`)** | Natural | `0.00` *(outcome-only)* | `0.43036` | `87.1%` | `100.0%` | `3.6e-07` |
| **2D Axial Transformer (`192K`)** | Weighted Twins | `0.00` *(outcome-only)* | **`0.42039`** | **`91.5%`** | **`100.0%`** | **`3.6e-07`** |

**Zero-Shot Size & Unseen Boolean-Family Transfer** (trained *only* on random $8 \times 8$ binary boards, evaluated zero-shot):
- **$10 \times 10$ boards:** **96.0%** gap closed (`100.0%` counterfactual flip direction)
- **$12 \times 12$ boards:** **96.1%** gap closed (`100.0%` direction)
- **6-switch `AND/OR/NOT` circuits:** **95.2%** gap closed (`100.0%` direction)
- **Held-out OOD 6-switch `XOR / Parity / Majority` circuits:** **95.8%** gap closed (`100.0%` direction)

![Phase A Belief Updating and Zero-Shot Transfer](docs/figures/phase_a_belief.png)

---

### Phase B0 vs. Upgraded Phase B1 — Active Experiment Planning (Zero DP Training Labels)

Evaluated on **128 Mixed-Cost $8 \times 8$ boards × 8 secrets (1,024 episodes/seed)** (4 cost-1 probes, 4 cost-2 probes, budget 4), **128 held-out OOD `XOR/Majority` Mixed-Cost boards (1,024 episodes/seed)**, and **100 randomly permuted instances of the 5-row Probe-B synergy trap**:

| Method | Mixed-Cost Dev (1,024 eps) | vs. Learned Greedy | DP Headroom Closed | OOD XOR/Majority (1,024 eps) | Avoids Trap Probe B | Probe-B 3-Step Solve | All-4-Cheap Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Actions | `34.96%` | `-50.65 pp` | — | `31.74%` | — | — | — |
| `b0_plain_rloo` *(B0 shortcut)* | `64.94%` | `-20.67 pp` | — | `60.35%` | `91.7%` | `98.8%` | **100.0%** |
| Exact EIG / Cost *(oracle belief)* | `85.25%` | `-0.36 pp` | — | `82.91%` | — | — | — |
| `b0_prior8_rloo` *(frozen softmax)* | `85.61%` | `+0.00 pp` | `0.0%` | `83.40%` | `33.3%` | `66.7%` | `75.8%` |
| `b1_pair_t0` *(Pair MLP, `t=0`)* | `87.70%` | `+2.08 pp` | `35.4%` | `84.64%` | `100.0%` | `100.0%` | `62.3%` |
| **`b1_axial_pi` (Upgraded B1)** | **`88.90%`** | **`+3.29 pp`** | **`55.8%`** | **`85.74%`** *(+2.34 pp)* | **`100.0%`** | **`100.0%`** | **`56.4%`** |
| Exact DP Upper Bound *(eval only)* | `91.50%` | `+5.89 pp` | `100.0%` | `89.45%` | — | — | — |

![Phase B0 vs Upgraded B1 Planning](docs/figures/phase_b_planning.png)

#### Key Algorithmic Takeaways
1. **Why B0 failed (`64.94%` and `85.61%`):** Passing only scalar row marginals discards cross-probe structure; plain RLOO without entropy regularization immediately collapses to *"buy all 4 cheap probes"* (`100%` of episodes, `87–92%` zero-advantage groups), while adding an `8×` greedy prior freezes softmax at initialization (`+0.00 pp`).
2. **Why `b1_axial_pi` passed the gate decisively (`+3.29 pp`, SD `0.28 pp` across seeds `88.57% / 89.06% / 89.06%`):**
   - **2 Axial Planning Blocks (`120K` params)** over the frozen Phase A `(B, R, C, 64)` cell representations preserve exact row/column permutation equivariance while capturing depth-2, 3, and 4 cross-probe synergies and mixed-cost trade-offs.
   - **All-Depth Iterated Policy Improvement (`t ∈ {0, 1, 2, 3}`)** paired with terminal outcome ranking trains every decision depth directly from verifiable `{0, 1}` singleton outcomes—closing `50.9%` of the DP gap in Round 1 alone (`88.61%` mean) without ever touching a DP solver.
   - **`G = 8` RLOO fine-tuning** with mild entropy regularization (`0.003`) and no `8×` prior freeze pushes the 3-seed mean to **`88.90%`** (`55.8%` of DP headroom) and transfers zero-shot to unseen `XOR/Majority` logic (`85.74%`, `+2.34 pp` over greedy).

---

## Interactive Browser Lab & Cloud Notebook

- **Interactive Discovery Lab:** Open [`web/index.html`](web/index.html) directly in any browser to test the **5-Row Probe-B Trap** and random **Mixed-Cost $8 \times 8$** boards step-by-step against Greedy EIG/Cost and Exact DP.
- **Colab / Kaggle Free GPU Notebook:** Open [`notebooks/TinyScientist_Colab_Kaggle.ipynb`](notebooks/TinyScientist_Colab_Kaggle.ipynb) to reproduce the full 3-seed Phase A & B1 suite with automatic `cuda → mps → cpu` device selection.

---

## Quick Start

```bash
# 1. Verify all mathematical, masking, permutation-equivariance, and OOD split invariants
python3 tests/test_invariants.py
pytest -v

# 2. Run 3-seed Phase A pretraining (Flat vs. 2D Axial + zero-shot size & Boolean OOD transfer)
python3 -m src.train_belief --device auto --seeds 11 22 33 --save --transfer --out results/phase_a_compare
python3 -m src.train_belief --device auto --arch axial --aux 0 --seeds 11 22 33 --out results/phase_a_no_aux

# 3. Run 3-seed Phase B0 vs. Upgraded Phase B1 planning benchmark
python3 -m src.train_planner --device auto --base results/phase_a_compare --sampling natural --seeds 11 22 33 --out results/phase_b

# 4. Regenerate figures
python3 experiments/plot_results.py
```

---

## Project Structure

```text
tiny-scientist/
├── src/
│   ├── envs.py                   # Mixed-cost boards, 6-switch Boolean OOD generator, exact evals, Probe-B
│   ├── models.py                 # FlatCausalNet, AxialBeliefNet (192K), B0 Marginal, B1 Pairwise, AxialPlanner (120K)
│   ├── train_belief.py           # Phase A pretraining + weighted counterfactual twins + zero-shot transfer
│   └── train_planner.py          # Phase B0 & B1 all-depth Iterated Policy Improvement + G=8 RLOO benchmark
├── tests/
│   ├── test_invariants.py        # Masking, branch weights, permutation equivariance (8/10/12), Boolean OOD dedup
│   └── test_planner.py           # RLOO advantages, legal rollouts, all-depth continuation sampler, Probe-B
├── experiments/
│   └── plot_results.py           # Generates publication PNG figures from measured CSV/JSON logs
├── notebooks/
│   └── TinyScientist_Colab_Kaggle.ipynb
├── web/
│   └── index.html                # Zero-build interactive Probe-B & Mixed-Cost discovery lab
├── docs/
│   ├── ROADMAP.md                # Full Phases A–F protocol (curriculum replay & bounded RSI transfer tests)
│   └── figures/                  # Measured Phase A & Phase B plots
├── results/                      # Reproducible CSV & JSON logs from the 3-seed runs
└── .github/workflows/ci.yml      # Automated CPU PyTorch invariant suite + smoke test + JS validation
```

---

## Known Limitations & Next Phases

- **Noiseless Public Hypothesis Matrix:** Phase A–B1 evaluates finite $8 \times 8$ noiseless binary tables with a known candidate pool; noisy bit-flip observations and partial-observability stateful prerequisites are reserved for future phases.
- **Unmatched Parameter Count in B1 Shootout:** `b1_axial_pi` (`120K` planner params, `36,864` rollouts) has more capacity than `b1_pair_t0` (`16K` params, `32,768` rollouts); both strongly beat greedy (`+3.29 pp` vs `+2.08 pp`), and strict iso-parameter ablations + 5-seed confirmation on sealed splits remain next before Phase C–E.
- **Phases C–E (Curriculum & Bounded RSI):** Adaptive learning-progress curricula, prioritized failure replay, and fresh-student controller transfer (`C0 → C1 → C2`) are formally specified in [`docs/ROADMAP.md`](docs/ROADMAP.md) and gated on these Phase B1 results.

---

## References

- Ho, J., Kalchbrenner, N., Weissenborn, D., & Salimans, T. (2019). Axial Attention in Multidimensional Transformers. *arXiv:1912.12180*.
- Foster, A., Ivanova, D. R., Malik, I., & Rainforth, T. (2021). Deep Adaptive Design: Amortizing Sequential Bayesian Experimental Design. *ICML 2021*.
- Jiang, M., Grefenstette, E., & Rocktäschel, T. (2021). Prioritized Level Replay. *ICML 2021*.
- Ahmadian, A., et al. (2024). Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs. *ACL 2024*.
