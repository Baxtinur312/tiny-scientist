# TinyScientist (`tiny-scientist`)

> **Research Questions:**
> 1. **Belief Updating (Phase A):** *Can a small permutation-equivariant Transformer learn Bayesian belief updating from raw tables without hardcoded posterior math?*
> 2. **Active Planning & Objective-Aligned Search (Phases B0–B3):** *Can neural planners trained without DP labels outperform greedy heuristics on mixed-cost tables, how does information gain conflict with singleton identification under tight budgets, and can neural ranking accelerate mathematically grounded Branch-and-Bound at matched wall-clock latency?*
> 3. **Adaptive Curricula & Bounded RSI (Phases C–E, currently paused pending B4–B5):** *Do adaptive curricula and multi-generation controllers (`C0 → C1 → C2`) improve fresh learners under strict memory-reset and matched-budget controls?*

A reproducible PyTorch research codebase covering **Phases A, B0, B1, Step-1 Audit & Holdout Repair, Phase B2 (Objective Alignment & Exact Endgame), Phase B3 (Safe Admissible Branch-and-Bound & Latency Scaling), Phase C, and Phases D–E**. Exact Dynamic Programming (DP) and exact Bayesian posteriors are strictly confined to evaluation, inference-time search, and diagnostics—never used as supervised training labels for neural weights.

---

## Executive Summary of Measured Results

| Phase | Research Question | Verdict | Headline Measured Result |
| :---: | :--- | :---: | :--- |
| **A** | Bayesian belief updating (`192K` Axial Transformer) | **✅ Passed** | **95.7%** log-loss gap closed (`91.5%` outcome-only `aux=0`); zero-shot transfer: **96.0%** (`10×10`), **96.1%** (`12×12`), **95.8%** (OOD `XOR/Majority`). |
| **B0** | Marginal-only RLOO controls | **⚠️ Controls** | Plain RLOO collapsed to *"buy all 4 cheap probes"* (`64.94%`); `prior-scale=8` froze softmax at greedy (`85.61%`, `+0.00 pp`). |
| **B1** | Mixed-cost planning (`Pairwise` vs. `Axial`, `32,768` eps) | **✅ Mixed-Cost / 🔍 5-Seed Audit** | 5-seed `pair_t0_37k` (`36.8K`, final ckpts) beat learned greedy in **all 5/5 seeds** on 512 mixed-cost (`87.37%` vs. `84.44%`, `+2.93 pp`) and 512 OOD `XOR/Majority` (`86.21%` vs. `83.68%`, `+2.53 pp`). On the **52 sealed balanced puzzles** (which collapse to **6 decision-equivalence classes** under reply-bit complementation), 5-seed `pair_t0_37k` narrowed to `73.85% / 86.92%` (`+0.58 pp` vs. 5-seed learned greedy, below exact uniform-tiebreak greedy `79.23% / 89.62%`). |
| **B2** | Objective misalignment (`2+2` vs. `1+3`) & exact endgame | **✅ Solved** | Closed-form combinatorial bound $\mathrm{UB}(n, k) = \min(n, 2^k - [n > 2^k])$ solves misalignment at **every depth**: zero-search $O(R)$ `UB-Peeling` jumps **`32×32 (b=4)`** from `0.54%` (entropy) / `5.12%` (8×8 neural) to **`36.13%`** (`+Exact b≤2`: **`37.35%`** vs. `40.48%` DP) and **`24×24 (b=4)`** from `33.53%` to **`55.60%`** (`+Exact b≤2`: **`56.58%`** vs. `58.20%` DP), with zero regression on ample-budget boards. |
| **B3** | Safe admissible Branch-and-Bound vs. DP & neural search | **✅ 4.6–103× Lossless / 🔍 Classical Wins Deterministic** | 100% lossless `BnB-UB` accelerates exact search by **`7.1×`** (`16×16 b=4`), **`22.7×`** (`24×24 b=4`, `3.32 → 0.146 ms`), **`4.6×`** (`32×32 b=4`, `14.08 → 3.04 ms`), and **`98.6×`** (`32×32 b=5`, `29.85 → 0.303 ms`) while unsafe top-2 neural pruning drops all optimal openings on **`81.9%`** of `32×32` boards. **Honest latency finding:** at matched wall-clock time on deterministic tables `≤32×32`, bitmask `BnB-UB` beats 8×8-trained `BnB-NeuralRoot` (`0.7–7.7 ms` NN pass), motivating noisy/POMDP Phase B5. |
| **C** | 5-arm adaptive curriculum & forgetting (`5` seeds, persistent AdamW) | **🔍 Null / Paused** | `uniform` (`100%` fresh) led sealed familiar (`67.77%`) & OOD (`80.12%`); direct forgetting clustered at `11.1–12.0%`. |
| **D–E** | Bounded RSI controller transfer (`C0 → C1 → C2`, `215K` rollouts) | **⏸️ Inconclusive / Paused** | Memory-reset control exposed a **`+3.0–3.3 pp` archive confound**; `D_teacher = +2.00 pp` (95% CI `[-2.46, +7.19]`), `D_recursive = +0.00 pp` (`banks_c0 == banks_c1`). Decoupled `bank_rng`/`pert_rng` bug fixed; RSI formally paused pending Phases B4–B5. |

---

## 1. Phase A — Bayesian Belief Updating (`192,258` Params, 3 Seeds)

Evaluated at $t = 2$ observations across 1,024 fixed $8 \times 8$ boards (history-blind row mean = `0.62575` nats; exact Bayesian filtering = `0.40141` nats). The gap statistic measures log-loss closure, not identification probability.

| Architecture | Sampling | Hidden-Col Aux | Mean Log Loss (↓) | Bayesian Gap Closed | Counterfactual Flip Dir | Perm Equivariance Max Err |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Flat Causal + RoPE (`191K`) | Natural | `0.25` | `0.68739` | `-27.5%` | `52.1%` | `1.1e-01` |
| **2D Axial (`192K`)** | Natural | `0.25` | `0.41156` | **`95.5%`** | `100.0%` | `2.7e-07` |
| **2D Axial (`192K`)** | Weighted Twins | `0.25` | **`0.41104`** | **`95.7%`** | `100.0%` | `2.0e-07` |
| **2D Axial (`192K`)** | Natural | `0.00` *(outcome-only)* | `0.43036` | `87.1%` | `100.0%` | `3.6e-07` |
| **2D Axial (`192K`)** | Weighted Twins | `0.00` *(outcome-only)* | **`0.42039`** | **`91.5%`** | `100.0%` | `3.6e-07` |

Zero-shot belief transfer (3-seed mean for `axial-twins`, trained only on random $8 \times 8$ boards): **`96.0%`** ($10 \times 10$), **`96.1%`** ($12 \times 12$), **`95.2%`** (`AND/OR/NOT`), and **`95.8%`** (held-out OOD `XOR/Parity/Majority`).

![Phase A Belief Updating and Zero-Shot Transfer](docs/figures/phase_a_belief.png)

---

## 2. Phase B0, Phase B1 & Audit-Verified 5-Seed Replication

### Initial Phase B0–B1 Benchmark (3 Seeds, 128 Dev / 128 OOD Boards)
Continuation sampling covers **branching depths `0–2`** (depth `3` under budget 4 leaves at most 1 affordable probe):

| Method | Dev Best | Dev Final | Paired Gain vs. Own Greedy (Best) | OOD `XOR/Majority` (Best) | Single Probe-B Board (100 Perms) | All-4-Cheap Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `b0_plain_rloo` *(B0 shortcut)* | `64.94%` | `64.94%` | `-20.67 pp` | `60.35%` | `91.7%` | **100.0%** |
| `b0_prior8_rloo` *(frozen softmax)* | `85.61%` | `85.61%` | `+0.00 pp` | `83.40%` | `33.3%` | `75.8%` |
| `b1_pair_t0` *(16K, 32,768 eps)* | `87.70%` | `87.14%` | `+2.08 pp` | `84.64%` | `100.0%` | `62.3%` |
| `b1_axial_pi` *(120K, 36,864 eps)* | **`88.90%`** | **`88.41%`** | **`+3.29 pp`** *(+2.73 / +3.52 / +3.61)* | **`85.74%`** | `100.0%` | `56.4%` |
| *Exact DP Upper Bound (eval only)* | `91.50%` | — | `+5.89 pp` | `89.45%` | `100.0%` | — |

*(Stage trajectory of `b1_axial_pi`: PI-1 `88.61%` → PI-2 regressed to `88.09%` (`-0.52 pp`) → RLOO `88.90%` best / `88.41%` final.)*

### Matched-Budget (`32,768` Rollouts) 1-Factor Ablations & Holdout-Clean Audit (`src/ablate_b1.py`)
All arms use `24,576` PI + `8,192` `G=8` RLOO rollouts. Following independent audit verification, `src/ablate_b1.py` now enforces an **exact canonical 53-board holdout guard** (all 52 sealed balanced puzzles + original Probe-B) via a dedicated replacement RNG stream, persists both `best` and `final` checkpoints with metadata (`results/phase_b1_5seed/`, `results/phase_b1_clean_multiregime/`), and records full split manifests.

| Arm (`32,768` Rollouts, Final Checkpoints) | Seeds | Params | Fresh 512 Mixed-Cost | Fresh 512 OOD `XOR/Maj` | Sealed 52 Puzzles (1st Move / Secret ID) | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| *Learned Greedy Baseline* | 5 (`11..55`) | — | `84.44%` | `83.68%` | `73.27%` / `86.63%` | 3-seed mean: `84.39%` / `83.52%` / `75.32%` |
| *Exact Greedy (Uniform Tie-Break)* | — | — | `83.94%` *(ref)* | `81.67%` *(ref)* | **`79.23%` / `89.62%`** | Exact `206/260` optimal openings across 52 boards |
| **`pair_t0_37k`** *(depth 0, BCE)* | **5 (`11..55`)** | `36,813` | **`87.37%`** | **`86.21%`** | `73.85%` / `86.92%` | Beats learned greedy in **5/5 seeds** on mixed-cost & OOD; **1/5 seeds** on 52 puzzles |
| `pair_d02_37k` *(depths `0–2`, rank)* | 3 (`11..33`) | `36,813` | `85.33%` | `84.61%` | `70.51%` / `85.26%` | Depth & rank weight changed jointly |
| **`axial_d02_37k`** *(depths `0–2`, rank)* | 3 (`11..33`) | `37,693` | `87.34%` | `85.99%` | `66.03%` / `83.01%` | Matches 120K axial on 8×8 with 3.2× smaller head |
| **`axial_d02_120k_pi1`** *(PI-1 only)* | 3 (`11..33`) | `120,257` | **`87.56%`** | **`86.25%`** | `69.23%` / `84.62%` | Matched-capacity control for PI-2 & multi-regime |
| `axial_d02_120k_pi2` *(PI-1 + PI-2)* | 3 (`11..33`) | `120,257` | `87.48%` | `86.08%` | `70.51%` / `85.26%` | No significant gain over PI-1 (`-0.08 pp` final) |
| `axial_multiregime_120k` *(clean guard)* | 3 (`11..33`) | `120,257` | `86.08%` | `85.25%` | `67.95%` / `83.97%` | **2 holdout collisions caught & replaced** (`s=22, 33`); `-1.28 pp` final vs. matched 120K PI-1 |
| *Exact DP Ceiling (eval only)* | — | — | `90.63%` | `89.38%` | `100.0%` / `100.0%` | — |

#### Audit Corrections & Architectural Findings
1. **52-puzzle structure & honest retraction:** Under probe reply-bit complementation ($0 \leftrightarrow 1$), the 52 puzzles collapse to **6 decision-equivalence classes** of sizes `[2, 3, 5, 9, 16, 17]` (`17` equivalent to Probe-B). Extending `pair_t0_37k` to 5 seeds shrank its apparent 3-seed first-move edge (`+2.24 pp`) to `+0.58 pp` (`73.85%` vs. `73.27%`, winning only seed `11`, and trailing exact uniform-tiebreak greedy `79.23%`). We therefore retract any claim of a pairwise orthogonality breakthrough on the 52-puzzle diagnostic while preserving its robust **5/5-seed** advantage on mixed-cost (`+2.93 pp`) and OOD Boolean (`+2.53 pp`) tables.
2. **Clean multi-regime comparison:** Replacing the 2 accidental `5×8` overlaps in `axial_multiregime_120k` (`seed 22: repl=1`, `seed 33: repl=1`, `seed 11: repl=0` untouched) yielded `67.95% / 83.97%` final (`73.72% / 86.86%` dev-best) vs. matched-size `axial_d02_120k_pi1` (`69.23% / 84.62%` final)—showing generic multi-regime training (`R ∈ {5, 6, 8}`) does **not** solve the 52-puzzle deficit.
3. **Memory-efficient `PairwisePolicyHead`:** Factorizing the first linear layer and chunking over rows eliminates the `[B, R, R, C, 70]` temporary (`280 MiB` at `B=32, 32×32`) while preserving identical `state_dict` keys and FP32 bit-equivalence (`max_abs_diff = 2.4e-7`).

![Matched-Budget 1-Factor B1 Ablations and 52-Puzzle Diagnosis](docs/figures/phase_b1_audit.png)

---

## 3. Phase B2 — Objective Alignment & Exact Endgame (`src/search.py`, `src/eval_b2_b3.py`)

### Mathematical Root Cause: Information Gain vs. Singleton Identification
When $|S| > 2^k$ (**under-budgeted identification**), maximizing Shannon information gain actively conflicts with uniquely identifying a hidden secret:
- At $n = 4, k = 1$: a `2 + 2` split achieves `1.00 bit` (`0%` singleton ID) whereas `1 + 3` achieves `0.81 bits` (`25%` singleton ID).
- At $n = 32, k = 4$: balanced splits `32 → 16 → 8 → 4 → 2` achieve **`0%` identification**, whereas asymmetric **"peeling"** (`32 → 8 + 24`, then resolving the 8-branch) reaches the combinatorial ceiling $2^4 - 1 = 15$ (`46.875%`).

**Unified Theorem (Exact Combinatorial Upper Bound):** Given $n = |S|$ surviving secrets and at most $k$ remaining affordable binary probes:
$$\mathrm{UB}(n, k) = \begin{cases} n & \text{if } n \le 1 \\ 0 & \text{if } k = 0 \\ n & \text{if } n \le 2^k \\ 2^k - 1 & \text{if } n > 2^k \end{cases}$$

Ranking probes by $(\mathrm{UB}(n_0, k') + \mathrm{UB}(n_1, k'),\; H(n_1/n)/c_r)$ (**`UB-Peeling` Greedy**, zero tree search!) automatically prefers `1+3` (`UB=1`) over `2+2` (`UB=0`), prefers `8+24` (`UB=15`) over `16+16` (`UB=14`) at `32×32 b=4`, and reduces seamlessly to exact entropy per cost whenever $n \le 2^k$!

### Measured Identification Rates Across Board Sizes & Budgets (`64` Boards/Config, All Secrets)

| Board | Budget | Pure Entropy | Entropy `+b≤1` | Entropy `+b≤2` | **UB-Peeling (0 Search)** | **UB-Peeling `+b≤2`** | Pure Pair (`5` Seeds) | Pair `+b≤2` | Exact DP |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `8×8` | `4` | `87.11%` | `87.11%` | `87.11%` | `87.11%` | `87.11%` | **`87.97%`** | **`88.05%`** | `94.14%` |
| `12×12` | `4` | `85.42%` | `85.42%` | `85.55%` | `85.42%` | `85.55%` | `78.72%` | `81.98%` | `92.58%` |
| `16×16` | `4` | `88.57%` | `88.57%` | `88.57%` | `88.57%` | `88.57%` | `82.52%` | `86.52%` | `91.60%` |
| **`24×24`** | **`4`** | `33.53%` | `34.90%` | `50.00%` | **`55.60%`** | **`56.58%`** | `32.98%` | `49.95%` | `58.20%` |
| **`32×32`** | **`4`** | `0.54%` | `25.00%` | `36.91%` | **`36.13%`** | **`37.35%`** | `5.12%` | `36.10%` | `40.48%` |
| `24×24` | `5` | `98.96%` | `98.96%` | `98.96%` | `98.96%` | `98.96%` | `95.08%` | `97.25%` | `100.00%` |
| `32×32` | `5` | `98.93%` | `98.93%` | `98.93%` | `98.93%` | `98.93%` | `87.79%` | `90.85%` | `99.32%` |

*(Key finding: On `24×24 b=4`, zero-search `UB-Peeling` (`55.60%`) beats both `Entropy + Exact b≤2` (`50.00%`, `+5.60 pp`) and `Pair + Exact b≤2` (`49.95%`, `+5.65 pp`) because it aligns peeling at depths `4` and `3`, not just the endgame!)*

---

## 4. Phase B3 — Safe Admissible Branch-and-Bound, Latency Parity & Unsafe Pruning Audit

Using the exact same provably admissible bound $\mathrm{UB}(n, k_{\text{eff}})$ (tightened per-node using exact remaining non-constant probe costs) for pre-recursion pruning (`ub0 + ub1 <= best`), smaller-branch-first mid-pruning (`v_small + ub_large <= best`), and exact $O(R)$ `k ≤ 1` leaf resolution gives **100.00% lossless exact search** verified identical to exact DP on every board (`results/phase_b2_b3/b3_search.csv`, single-threaded CPU, `64` boards/config):

### Lossless Exact Search Speed & Node Reduction (1-Thread CPU Median Latency)

| Board & Budget | Unordered Exact DP (`ms` / `nodes`) | Admissible `BnB-Entropy` (`ms` / `nodes`) | **Admissible `BnB-UB`** (`ms` / `nodes` / **Speedup**) | `BnB + Neural Pair Root` (`total ms` / `search ms` / `nodes`) |
| :---: | :---: | :---: | :---: | :---: |
| `8×8 (b=4)` | `0.029 ms` / `29` | `0.030 ms` / `13` | `0.030 ms` / `13` (`1.0×`) | `0.729 ms` (`0.036 ms`) / `13` |
| `12×12 (b=4)` | `0.115 ms` / `107` | `0.080 ms` / `25` | **`0.076 ms` / `25` (`1.5×`)** | `1.178 ms` (`0.087 ms`) / `25` |
| `16×16 (b=4)` | `0.585 ms` / `347` | `0.080 ms` / `23` | **`0.082 ms` / `23` (`7.1×`)** | `1.879 ms` (`0.097 ms`) / `23` |
| **`24×24 (b=4)`** | `3.321 ms` / `1,668` | `0.338 ms` / `81` | **`0.146 ms` / `32` (`22.7×`)** | `4.161 ms` (`0.257 ms`) / `44` |
| **`32×32 (b=4)`** | `14.081 ms` / `4,522` | `3.828 ms` / `642` | **`3.042 ms` / `385` (`4.6×`)** | `10.620 ms` (`3.065 ms`) / `388` |
| `24×24 (b=5)` | `0.759 ms` / `523` | `0.179 ms` / `26` | **`0.186 ms` / `26` (`4.1×`)** | `4.093 ms` (`0.192 ms`) / `26` |
| **`32×32 (b=5)`** | `29.850 ms` / `9,401` | **`0.289 ms` / `32` (`103.2×`)** | **`0.303 ms` / `32` (`98.6×`)** | `8.015 ms` (`0.312 ms`) / `32` |

### Unsafe Top-2 Neural Pruning vs. Admissible B&B & Anytime Latency Parity
- **Unsafe top-2 neural pruning fails sharply at scale (`b3_unsafe_topk.csv`):** Retaining only the top-2 neural openings drops **every exact-optimal opening** on **`11.25%`** (`8×8` random), **`4.06%`** (`8×8` OOD Boolean), **`3.12%`** (`16×16`), **`10.31%`** (`24×24`), and **`81.88%`** (`32×32`, unavoidable loss **`2.56 pp`**) for 5-seed `Pairwise` (`78.12%` / `2.44 pp` for 3-seed `Axial`), versus **`0.00%` / `0.00 pp`** for admissible Branch-and-Bound.
- **Anytime node vs. wall-clock trade-off (`b3_anytime.csv`):** Under a fixed *node* budget on `32×32 b=4`, `BnB-NeuralAxialRoot` slightly outperformed classical orderings (`39.65%` vs. `39.16%` `BnB-UB` vs. `38.48%` `BnB-Entropy` at `128` nodes). However, under matched *wall-clock latency* (`0.5–5.0 ms`), bitmask `BnB-UB` already reached **`40.09%`** in `1.5 ms` and **`40.48%` (exact optimum)** in `3.04 ms`, before a single `32×32` neural forward pass (`4.8–7.7 ms`) completed.
- **Engineering conclusion:** On deterministic binary tables `≤32×32`, combinatorial `BnB-UB` is decisively the right solver. Neural-guided search will only deliver net wall-clock wins under **variable-size objective-aligned training (Phase B4)** at much larger search horizons or under **noisy/probabilistic observations (Phase B5)** where exact bitmask elimination breaks down.

![Phase B2 Objective Alignment and Phase B3 Safe Branch-and-Bound Scaling](docs/figures/phase_b2_b3_search.png)

---

## 5. Phase C — 5-Arm Adaptive Curriculum & Direct Forgetting (`5` Paired Seeds)

Evaluated on canonicalized, permutation-deduplicated disjoint 6-switch Boolean splits (`0` cross-split isomorphic collisions) starting from early warmup checkpoints with **persistent AdamW** (`6,144` rollouts/arm):

| Arm | Fresh / Chal / Replay | Dev Best | Sealed Familiar (`1,536` eps) | Sealed OOD `XOR/Maj` (`1,536` eps) | Final Forgetting | Recovery Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`uniform`** | `100 / 0 / 0` | **`71.78%`** | **`67.77%`** | **`80.12%`** | `11.4%` | **`64.7%`** |
| `archive` *(prioritized)* | `60 / 0 / 40` | `70.47%` | `67.63%` | `79.57%` | `12.0%` | `61.0%` |
| `combined` | `20 / 40 / 40` | `70.12%` | `67.01%` | `78.66%` | `11.5%` | `56.0%` |
| `random_replay` | `60 / 0 / 40` | `69.65%` | `66.84%` | `79.30%` | `11.3%` | `62.2%` |
| `challenger` *(LP strata)* | `60 / 40 / 0` | `69.38%` | `66.33%` | `76.35%` | **`11.1%`** | `60.4%` |
| *Reference: Exact Greedy / DP* | — | `73.34 / 77.83%` | `68.62 / 75.72%` | `82.10 / 89.00%` | — | — |

![Phase C 5-Arm Curriculum and Direct Forgetting](docs/figures/phase_c_curriculum.png)

---

## 6. Phase D–E — Bounded Recursive Self-Improvement (`C0 → C1 → C2`, Paused)

Separates **Solver $S$** from a compact 10-parameter telemetry-conditioned **Curriculum Controller $C$**, trained via antithetic Common-Random-Numbers ES across 4 Teaching Problem Banks (`215,040` total solver rollouts):

| Evaluation Condition | Mean Solver Gain $F(C)$ | 95% Paired Bootstrap CI / Notes |
| :--- | :---: | :--- |
| `Uniform` Baseline *(reset archive)* | `+6.01 pp` | 8 independent freshly reset solvers |
| `C0` → `C1` → `C2` *(reset archive)* | `+1.66` → `+5.19` → `+3.66 pp` | `D_teacher = +2.00 pp`, 95% CI `[-2.46, +7.19]` *(spans zero)* |
| `NonRec` *(matched budget)* / `Shuffled` | `+4.90 pp` / `+6.45 pp` | `D(C2 - NonRec) = -1.24 pp`, 95% CI `[-4.98, +1.94]` |
| **Memory Control:** `C2 + Shared / Private Archive` | **`+6.95 pp` / `+6.66 pp`** | **+3.00 to +3.29 pp confound exposed by memory reset** |
| **Test 2 (`D_recursive`, 4 fresh child starts)** | **`+0.00 pp`** | 95% CI `[+0.00, +0.00]` — `banks_c0 == banks_c1` on all 4 children |

**Honest scientific verdict (`inconclusive_ci_spans_zero`, paused):** Resetting the archive exposed that retained boards—not a stronger stateless teaching procedure—accounted for `C2`'s apparent edge over `Uniform`, and identical bank draws across all 4 children leave recursive improvement unestablished. We fixed the shared `bank_rng`/`pert_rng` coupling bug in `src/train_rsi.py` (verified in CI) and formally pause further RSI runs until Phases B4–B5 produce non-trivial multi-regime learners and a verified positive-control teacher.

![Phase D-E Teacher Transfer and Recursive Transfer](docs/figures/phase_de_rsi.png)

---

## Quick Start & Reproducibility

```bash
# Run all 19 unit, mathematical, equivariance, holdout-guard, search, and RNG-decoupling tests
python3 -m pytest -q

# Phase A: 3-seed Flat vs. 2D Axial Belief Pretraining + Zero-Shot Transfer
python3 -m src.train_belief --device auto --seeds 11 22 33 --save --transfer --out results/phase_a_compare
python3 -m src.train_belief --device auto --arch axial --aux 0 --seeds 11 22 33 --out results/phase_a_no_aux

# Phase B0 & Initial B1 Benchmark
python3 -m src.train_planner --device auto --base results/phase_a_compare --sampling natural --seeds 11 22 33 --out results/phase_b

# Holdout-Guarded Matched-Budget B1 Ablations & 5-Seed Pairwise Persistence
python3 -m src.ablate_b1 --arms pair_t0_37k --seeds 11 22 33 44 55 --out results/phase_b1_5seed
python3 -m src.ablate_b1 --arms axial_multiregime_120k --seeds 11 22 33 --out results/phase_b1_clean_multiregime

# Phase B2 (Objective Alignment & Exact Endgame) + Phase B3 (Safe Admissible B&B Scaling)
python3 -m src.eval_b2_b3 --n-boards 64 --threads 1 --out results/phase_b2_b3

# Phase C (5-Arm Curriculum) & Phase D-E (Bounded RSI)
python3 -m src.train_curriculum --device auto --seeds 11 22 33 44 55 --steps 192 --out results/phase_c
python3 -m src.train_rsi --device auto --meta-steps 8 --n-eval-solvers 8 --n-child-starts 4 --out results/phase_de_rsi

# Regenerate all 6 figures
python3 experiments/plot_results.py
```

- **Interactive Browser Lab:** [`web/index.html`](web/index.html)
- **Colab / Kaggle GPU Notebook:** [`notebooks/TinyScientist_Colab_Kaggle.ipynb`](notebooks/TinyScientist_Colab_Kaggle.ipynb)
- **Full Roadmap:** [`docs/ROADMAP.md`](docs/ROADMAP.md)

---

## References

- Ho, J., Kalchbrenner, N., Weissenborn, D., & Salimans, T. (2019). Axial Attention in Multidimensional Transformers. *arXiv:1912.12180*.
- Foster, A., Ivanova, D. R., Malik, I., & Rainforth, T. (2021). Deep Adaptive Design: Amortizing Sequential Bayesian Experimental Design. *ICML 2021*.
- Jiang, M., Grefenstette, E., & Rocktäschel, T. (2021). Prioritized Level Replay. *ICML 2021*.
- Ahmadian, A., et al. (2024). Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs. *ACL 2024*.
