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
| **B3** | Safe admissible Branch-and-Bound vs. DP & neural search | **✅ 4.5–102× Lossless / 🔍 Classical Wins Deterministic** | 100% lossless `BnB-UB` accelerates exact search by **`6.9×`** (`16×16 b=4`), **`21.9×`** (`24×24 b=4`, `3.34 → 0.153 ms`), **`4.5×`** (`32×32 b=4`, `14.33 → 3.16 ms`), and **`99.7×`** (`32×32 b=5`, `29.68 → 0.298 ms`), with **`0/64` node-budget overruns**. Separated outer-timed `plan_bnb` hits **`99.0% / 99.0% / 100.0%`** feasibility at `0.5 / 1.5 / 5.0 ms` (`p95 = 0.459 / 1.464 / 4.178 ms`), whereas whole-call `solve_bnb` (including post-search `execute_policy_tree`, ~`0.06 ms`) hits **`16.7% / 10.9% / 100.0%`** (`med = 0.508 / 1.508 / 3.040 ms`). Unsafe top-2 neural pruning drops all optimal openings on **`81.9%`** of `32×32` boards. |
| **B4–B5.2** | Variable-size noisy belief (`0–30%`), calibrated value/stop heads & `N=64` equal-board planning | **✅ Beats VOI+Search on `8×8` / Matches at `95–96%` DP on `12×12–16×16`** | `195K` `NoisyAxialBeliefNet` closes **`97.5%`** (`8×8 ε=0.10`), **`96.7%`** (`8×8 hetero`), **`95.4%`** (`12×12 0–30%`), and **`94.5%`** zero-shot **`16×16`** gap (held-out temp scaling cuts zero-shot `16×16` ECE `0.060 → 0.044`). Norm-matched `ctx_enc` cuts `dp_free` `value_head` MAE vs. Exact DP to **`0.042`** (`r=+0.788`, `R²=+0.439`) on `8×8` and **`0.063`** on `12×12`/`16×16` (`2.2×` lower than `8×8`-distilled). Across **all 6 suites (`N=64` equal boards, 100% DP parity)**, `DP-Free` achieves `0.0%` spurious `λ=0` early stop + active `λ=0.12` stopping (`DP-Free+Srch12` `13.92%` vs. `14.26%` DP), statistically beats `Exact VOI+Srch12` on `8×8 ε=0.10` (`[+0.10, +2.02]`) and `8×8 hetero` (`[+0.50, +1.90]`), and `Hybrid+Srch12` edges/matches `Exact VOI+Srch12` on `12×12` (`44.71%`) and zero-shot `16×16` (`37.97%`). |
| **B5.3** | **Unknown i.i.d. sensor reliability** ($\epsilon_r \in \{0.02, 0.45\}$ hidden, `0` $\epsilon$ inputs/labels) | **🔍 Saturated by `VOI+EIG_tie` (Cold-Start VOI Flatness Identity)** | On locked `N=256`, `5/5` new seeds (`44..88`) and `8/8` pooled beat old `Wide` (`42.24%` vs. `41.43%`, crossed CI `[+0.41, +1.17]`). **Self-audit discovery:** for 1-step 0–1 MAP lookahead on a uniform prior with equal expected flip rate $\bar{\epsilon}$ and non-constant binary rows, 1-step `VOI` is identically constant $\frac{1-2\bar{\epsilon}}{C}$, so old `Marginal`/`Wide` broke root ties by arbitrary row index; a 1-line classical `(VOI/cost, EIG/cost)` tie-break (`VOI+EIG_tie`, [`voi_flatness_audit.csv`](results/phase_b5_3_unknown/voi_flatness_audit.csv)) jumps to **`43.03–43.22%`** at **`0.80–1.17 ms`** (`99.3%` of Exact DP `43.51%`, beating 8-seed hybrid) and saturates i.i.d. B5.3 (while B5.2 `8x8_hetero` neural win `56.32%` vs. `54.60%` `VOI+EIG_tie` survives!). |
| **B5.4** | **Correlated-bank unknown reliability** (`K` symmetric banks, `0` $\epsilon$ inputs, implicit prior, bit-exact bank-label symmetry) | **✅ Stage 1 `ExIt` Closes `84.0%` of Cold Gap (`64.89%`, `0` Search, `0` DP)** | `4×` (`7,200`-step) belief scaling slashes terminal TV `2×–5×` (`0.132→0.043` cold), hits `100%` linear probe concordance across `5/5` seeds, and lifts no-training `LB-3Step` (`0` oracle) to `65.91%` on `confirm128`. Branching from saved, hashed `4×` Gen 0 pairs (`55.76%` dev64), **Stage 1 DP-free search distillation (`src/corr_exit.py`, [`exit_confirm128_v3.csv`](results/phase_b5_4_exit/exit_confirm128_v3.csv))** lifts single-forward-pass `0`-search `E1_aux_rank` on unseen locked `confirm128_v3` (`N=128`, 5 seeds) from `56.11%` (`Gen 0`) to **`64.89%`** (`Gen 1→2→3: 64.60% → 64.77% → 64.89%`, `89.8%` Step-2 repeat) — **closing `84.04%`** of `Gen 0 → LB-3Step` (**`Δ70 = +1.47 pp`**, seed-$t$ **`[+0.74, +2.19]`**), beating **`Fitted Joint 0-srch`** (`56.01%`) by **`+8.88 pp`** (`seed-t [+8.21, +9.56]`) and **`BankGrid +S12`** (`55.47%`) by **`+9.42 pp`**, with **zero protected-suite regressions** (`+0.53` to `+2.21 pp` across all four). Controlled ablations show `E0` ordinary training stalls (`56.09%`), `E2` learned `10×10` shortlists aid `12×12`/`3-bank` transfer, and `E3 ≈ E3b` (`54.61%` vs `54.56%` eq-5) attributes belief-refresh gains over `E2` mainly to extra belief steps rather than on-policy weighting. |
| **B6.1–B6.2** | Adaptive test-time compute (`uniform`, heuristic curve, trained **VoC head**, hindsight oracle) | **🔍 `uniform_n2` Wins / Oracle Needs `13.4–14.9` Attempted Nodes** | Strict `≤12/step` B6.1 and `≤6/step` B6.2 ([`voc_pareto.csv`](results/phase_b6_2_voc/voc_pareto.csv)): hindsight `oracle_0_6_pos` reaches `56.31%` / `44.10%` with `3.06` / `2.33` *hypothetical free-selector* nodes, **but actually attempts `13.39` / `14.93` search nodes** (`69.9 / 78.0` leaf evals, exceeding `uniform_n6`) and is excluded from practical compute claims. Cheap root features weakly predict lookahead gain (`0→6` AUC `0.59`, `1→6` positive rate `2.6–7.8%`); aligned deployed `voc16_t0.006` (`56.05%` at `5.78` n; `43.76%` at `5.65` n) still trails simple **`uniform_n2`** (`56.35%` at `5.25` n; `44.17%` at `5.82` n), making `uniform_n2` the recommended baseline at `b=4`. |
| **C** | 5-arm adaptive curriculum & forgetting (`5` seeds, persistent AdamW) | **🔍 Null / Archived** | `uniform` (`100%` fresh) led sealed familiar (`67.77%`) & OOD (`80.12%`); direct forgetting clustered at `11.1–12.0%`. |
| **D–E / Track R0** | Bounded RSI V2 measurement repair & 5-lineage pilot (`src/rsi_v2.py`, [`PREREG_BOUNDED_RSI_V2.md`](docs/PREREG_BOUNDED_RSI_V2.md)) | **🔬 Measurement Repaired / Pilot Active (`+0.29 pp` CI spans 0)** | Repaired all verified Phase D–E defects (`0/8` dead parent weights across 1,024 contexts, `8/8` round-robin coverage, cryptographic RNG keying, exact toy controls `0.00 pp` null vs. `+6.25 pp` positive). Retained Pilot v1 (`TV=0.010`, inactive ES scale) honestly in [`rsi_v2_pilot_v1_inactive_diag.json`](results/phase_rsi_v2_pilot/rsi_v2_pilot_v1_inactive_diag.json). Active Pilot v2 ([`rsi_v2_pilot_summary.json`](results/phase_rsi_v2_pilot/rsi_v2_pilot_summary.json), `TV=0.154` Shared / `0.085` Dedicated, `5%` identical schedules): `Mode R-Shared` `Δ_RSI = +0.29 pp` (`95% CI [-0.06, +0.69]`, `SD = 0.47 pp`, `4/5` positive), `Mode R-Dedicated` `-0.22 pp` (`[-0.50, +0.06]`) — ruling out a `+1.0 pp` gain in this 1-lever substrate while sizing Stage 3 confirmation (`N ≈ 24–32` lineages or Stage 2 substrate). |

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

Ranking probes by $(\mathrm{UB}(n_0, k') + \mathrm{UB}(n_1, k'),\; H(n_1/n)/c_r)$ (**`UB-Peeling` Greedy**, zero tree search!) automatically prefers `1+3` (`UB=1`) over `2+2` (`UB=0`), prefers `8+24` (`UB=15`) over `16+16` (`UB=14`) at `32×32 b=4`, and coincides with exact entropy per cost whenever **every affordable probe** satisfies $\max(n_0, n_1) \le 2^{k_{\text{after}}(b - c_r)}$. *(Precise scope note: under heterogeneous costs, $n \le 2^{k_{\max}}$ alone is insufficient—for example, at $n = 16, b = 4$, a cost-2 `8+8` split yields $\mathrm{UB}(8,2)+\mathrm{UB}(8,2)=6$ while a cost-1 `1+15` split yields $\mathrm{UB}(1,3)+\mathrm{UB}(15,3)=8$, so `UB-Peeling` prefers the higher-ceiling cost-1 probe whereas entropy/cost picks cost-2 `8+8`; tested explicitly in `tests/test_search.py`.)*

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
| `8×8 (b=4)` | `0.028 ms` / `29` | `0.030 ms` / `13` | `0.030 ms` / `13` (`0.9×`) | `0.691 ms` (`0.036 ms`) / `13` |
| `12×12 (b=4)` | `0.117 ms` / `107` | `0.073 ms` / `25` | **`0.074 ms` / `25` (`1.6×`)** | `1.138 ms` (`0.085 ms`) / `25` |
| `16×16 (b=4)` | `0.580 ms` / `347` | `0.083 ms` / `23` | **`0.084 ms` / `23` (`6.9×`)** | `1.922 ms` (`0.100 ms`) / `23` |
| **`24×24 (b=4)`** | `3.342 ms` / `1,668` | `0.362 ms` / `81` | **`0.153 ms` / `32` (`21.9×`)** | `4.246 ms` (`0.250 ms`) / `44` |
| **`32×32 (b=4)`** | `14.326 ms` / `4,522` | `4.076 ms` / `642` | **`3.158 ms` / `385` (`4.5×`)** | `11.120 ms` (`3.095 ms`) / `388` |
| `24×24 (b=5)` | `0.690 ms` / `523` | `0.176 ms` / `26` | **`0.183 ms` / `26` (`3.8×`)** | `4.205 ms` (`0.187 ms`) / `26` |
| **`32×32 (b=5)`** | `29.677 ms` / `9,401` | **`0.290 ms` / `32` (`102.4×`)** | **`0.298 ms` / `32` (`99.7×`)** | `7.942 ms` (`0.313 ms`) / `32` |

### Unsafe Top-2 Neural Pruning vs. Admissible B&B & Anytime Latency Parity
- **Unsafe top-2 neural pruning fails sharply at scale (`b3_unsafe_topk.csv`):** Retaining only the top-2 neural openings drops **every exact-optimal opening** on **`11.25%`** (`8×8` random), **`4.06%`** (`8×8` OOD Boolean), **`3.12%`** (`16×16`), **`10.31%`** (`24×24`), and **`81.88%`** (`32×32`, unavoidable loss **`2.56 pp`**) for 5-seed `Pairwise` (`78.12%` / `2.44 pp` for 3-seed `Axial`), versus **`0.00%` / `0.00 pp`** for admissible Branch-and-Bound.
- **Strict computational budget & whole-call timer accounting (`results/phase_b2_b3/b3_anytime.csv`, 3 repeated passes = 192 timed calls/deadline):** Node limits are enforced BEFORE every interior and `k_eff == 1` leaf expansion (**`0/64` overruns** across all `24×24` and `32×32` anytime runs, including `max_nodes = 8` on `32×32 b=5`). For wall-clock deadlines, we strictly separate timed planning (`plan_bnb`, zero post-search scoring, `0.06 ms` unwind cushion) from whole-call `solve_bnb` (which adds ~`0.06 ms` of offline policy-tree evaluation `execute_policy_tree`), deriving `budget_feasible` directly from actual elapsed ms including `include_external_ms`:
  - **`plan_bnb` (outer-timed planner-only, `32×32 b=4`, `bnb_ub_peeling`):** **`99.0%`** feasible at `0.5 ms` (`37.74%`, med `0.449 ms`, p95 `0.459 ms`), **`99.0%`** at `1.5 ms` (`39.65%`, med `1.451 ms`, p95 `1.464 ms`), and **`100.0%`** at `5.0 ms` (`40.48%` exact optimum, med `3.085 ms`, p95 `4.178 ms`).
  - **`solve_bnb` (outer-timed whole-call including `execute_policy_tree`):** **`16.7%`** feasible at `0.5 ms` (med `0.508 ms`, p95 `0.563 ms`), **`10.9%`** at `1.5 ms` (med `1.508 ms`, p95 `1.552 ms`), and **`100.0%`** at `5.0 ms` (med `3.040 ms`, p95 `4.192 ms`) — honestly exposing the ~`0.06 ms` post-search scoring overhead previously omitted from internal wall-clock timing. `bnb_neural_pair_root` is honestly marked **`0.0%`** feasible below `15.0 ms` (`7.60 ms` single-pass neural latency; `99.5%` planner / `100.0%` whole-call feasible at `15.0 ms`). *(Singleton `solve_exact_dp(..., record_root_scores=True)` edge case on `1`-column boards is also fixed and regression-tested in `tests/test_audit_regressions_70c1ba7.py`.)*

![Phase B2 Objective Alignment and Phase B3 Safe Branch-and-Bound Scaling](docs/figures/phase_b2_b3_search.png)

---

## 5. Phases B4, B5.2 & B6 — Variable-Size Noisy Environments, VOI-Aligned Ranking & Adaptive Compute

With independent per-probe flip noise $\epsilon_r \in [0, 0.30]$, every candidate retains nonzero posterior probability after every observation—so exact binary bitmask elimination breaks down, repeated verification probes become valuable, and exact probabilistic DP explodes across sizes (`1.6 ms / 731` states on `8×8` → `7.3 ms / 2,479` states on `12×12` → `23.0 ms / 6,259` states on `16×16`). We optimize probabilistic Bayes-risk:
$$R = \mathbf{1}[\hat{h} = h] - \lambda \sum_t c_{r_t}, \qquad \hat{h} = \arg\max_c P(c \mid \text{history})$$
with explicit **`STOP / COMMIT`** decisions (`src/noisy_envs.py`, `src/noisy_models.py`, `src/noisy_search.py`, `src/train_noisy.py`).

### Phase B4/B5A — Variable-Size Noisy Belief Pretraining (`195K` Params, 3 Seeds, Zero Exact Bayes Labels)
Trained on `{6×6, 8×8, 10×10, 12×12}` boards with repeated observations and randomized `0–30%` mixed/heterogeneous noise (`results/phase_b4_b5/belief_metrics.csv`, including held-out validation-fitted scalar temperature scaling `ece_temp_scaled`):

| Evaluation Suite (`256` Boards × `3` Seeds) | Unseen-Row NLL (↓) | Exact Bayes NLL | **Bayesian Gap Closed** | Posterior KL (nats) | Learned vs. Exact MAP Acc | ECE (Raw → Temp-Scaled / Exact) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `8×8` homogeneous `ε=0.10` (`t=2`) | `0.55686` | `0.55451` | **`97.5%`** | `0.0143` | `40.9%` vs. `31.6%` | `0.092 → 0.097` / `0.060` |
| `8×8` heterogeneous reliability (`t=3`) | `0.52810` | `0.52379` | **`96.7%`** | `0.0125` | `44.9%` vs. `40.2%` | `0.040 → 0.044` / `0.062` |
| `12×12` uniform `ε∈[0, 0.30]` (`t=3`) | `0.59381` | `0.59022` | **`95.4%`** | `0.0225` | `33.3%` vs. `39.5%` | `0.056 → 0.045` / `0.073` |
| **`16×16` Zero-Shot** (`ε=0.10`, `t=3`) | `0.59078` | `0.58599` | **`94.5%`** | `0.0435` | **`32.0%` vs. `31.2%`** | `0.060 → 0.044` / `0.038` |

### Phase B5.2 — 64-Board Equal-Parity Planning, Active `STOP` & Calibrated Value-Head Audit (3 Seeds)
Every method—including Exact Probabilistic DP—runs on **all `N=64` identical boards** across all 6 suites (`results/phase_b4_b5/b5_planning.csv`, `results/phase_b4_b5/value_head_metrics.csv`). We explicitly separate **pure neural (`0` search)** policies from **hybrid neural-analytic search (`≤12` nodes/step)**:

| Suite (`b=4`, **`N=64` Equal Boards**) | Exact IG | Exact VOI (`0` Srch) | **Exact VOI `+Srch12`** (`ms`) | **Pure Neural DP-Free (`0` Srch)** *(ES%)* | Distilled `8×8` (`0` Srch) | **Hybrid DP-Free `+Srch12`** *(VLeaf)* | **Hybrid N+VOI `+Srch12`** (`95% CI vs. VOI+S12`) | Exact DP *(cost / ES% / ms)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`8×8` `ε=0.10`** | `65.23%` | `63.59%` | `66.61%` (`0.57 ms`) | **`66.79%`** *(0.0%)* | `66.47%` | **`67.64%`** *(67.49%)* | **`67.45%`** (`[-0.04, +1.73]`) | `70.17%` *(3.88 / 11.8% / 2.5 ms)* |
| **`8×8` Hetero** | `48.22%` | `49.42%` | `55.14%` (`0.52 ms`) | **`52.43%`** *(0.0%)* | `56.62%` | **`56.32%`** *(**56.36%**)* | **`56.16%`** (`[+0.43, +1.65]`) | `59.47%` *(3.98 / 1.9% / 2.2 ms)* |
| **`8×8` Hetero+`STOP`** (`λ=0.04`) | `33.74%` | `36.60%` | `40.62%` (`0.35 ms`) | `36.24%` *(8.3%)* | `42.14%` | **`41.17%`** *(40.89%)* | **`40.99%`** (`[-0.31, +1.12]`) | `44.62%` *(3.93 / 7.3% / 2.1 ms)* |
| **`8×8` Active `STOP`** (`λ=0.12`) | `12.50%` | `12.50%` | `13.92%` (`0.41 ms`) | `11.88%` *(92.1%)* | `13.06%` | **`13.92%`** *(13.80%)* | **`13.93%`** (`[-0.09, +0.13]`) | `14.26%` *(**2.16** / **57.3%** / 2.1 ms)* |
| **`12×12` Hetero** | `32.35%` | `40.77%` | `44.61%` (`1.13 ms`) | **`41.67%`** *(0.0%)* | `42.17%` | `44.32%` *(43.56%)* | **`44.71%`** (`[-0.20, +0.48]`) | `46.44%` *(3.99 / 1.0% / 9.3 ms)* |
| **`16×16` Zero-Shot Hetero** | `24.20%` | `35.67%` | `38.04%` (`1.92 ms`) | **`35.74%`** *(0.0%)* | `33.94%` | `37.46%` *(36.19%)* | **`37.97%`** (`[-0.30, +0.16]`) | `39.90%` *(3.99 / 1.0% / 29.2 ms)* |

- **Value-head accuracy & leaf integration (`value_head_metrics.csv`):** Adding a norm-matched context encoder `ctx_enc` (`LayerNorm(32)` over `[max_cp, post_ent, budget, λ, 1/C, log C, 2^b/C, mean_ε, min_ε, best_voi]`) plus detached heads and Stage-2 RLOO return calibration slashed `dp_free` `value_head` MAE vs. Exact DP $V^*(s)$ to **`0.0420`** (`r=+0.788`, `R²=+0.439`, matching DP-distilled `0.0424`) on `8×8 hetero`, **`r=+0.921`** (`R²=+0.597`) on `8×8 λ=0.12`, **`0.0635`** on `12×12`, and **`0.0633`** on zero-shot `16×16` (`2.2×` better than `8×8`-distilled `0.1418`). Inside `n≤12` search, replacing analytic VOI leaves with `value_head` (`VLeaf+Srch12`) matched analytic leaves on `8×8 hetero` (`56.36%` vs. `56.32%`, CI `[-0.60, +0.65]`) and `8×8 ε=0.10` (`67.49%`), while trailing fast analytic VOI leaves by `-0.76` to `-1.27 pp` on `12×12`/`16×16` at `8×` higher CPU latency (`47–85 ms`).
- **Pure neural vs. hybrid search & active stopping:** Pure neural `DP-Free (0 search)` maintains **`0.0%`** spurious early stop across all four `λ=0.0` suites, actively stops on `λ=0.12` (`ES = 92.1%`, cost `0.97`), and beats BOTH `Exact IG` and `Exact 1-Step VOI` on `8×8 ε=0.10` (`66.79%`), `12×12` (`41.67%`), and zero-shot `16×16` (`35.74%`). Hybrid `DP-Free+Srch12` statistically beats `Exact VOI+Srch12` on `8×8 ε=0.10` (`[+0.10, +2.02]`) and `8×8 hetero` (`[+0.50, +1.90]`), while `Hybrid N+VOI+Srch12` edges/matches `Exact VOI+Srch12` on `12×12` (`44.71%`) and zero-shot `16×16` (`37.97%`, `95.2%` of Exact DP).
- **Honest CPU latency boundary:** Under *known* $\epsilon_r$, classical `VOI+Srch12` (`0.35–1.92 ms`) remains faster on CPU than neural passes (`2.0–10.2 ms`), directly motivating **Phase B5.3** below.

![Phase B4/B5.2/B6.1 Variable-Size Noisy Belief, 64-Board Planning, and Adaptive Compute](docs/figures/phase_b4_b5_b6_noisy.png)

---

## 5B. Phase B5.3 (Unknown Sensor Reliability) & Phase B6.2 (Trained Value-of-Computation)

### Phase B5.3 — Unknown Bimodal Sensor Reliability ($\epsilon_r \in \{0.02, 0.45\}$ Hidden, `src/unknown_noise.py`)
Each sensor row has a hidden flip rate $\epsilon_r \in \{0.02, 0.45\}$ (`50/50` prior, **never passed to the neural model and never used as a training label**). Crucially, unlike known-$\epsilon$, observing `(1, 0)` on the same row does **not** cancel: it yields a `12.6×` Bayes factor against cleanliness, dropping exact sensor trust $P(\epsilon_r = 0.02)$ from `50.0% → 7.34%`.
- **Belief accuracy & dual causal cross-row trust audit (`results/phase_b5_3_unknown/unknown_belief_metrics.csv`, `results/phase_b5_3_unknown/cross_row_trust_audit.csv`, all 8 seeds):** Trained solely on simulated binary `(y_next, h)` outcomes, `UnknownNoiseBeliefNet` closes **`92.5%`** (`6×6` cold), **`95.3%`** (`8×8` cold), **`94.8%`** (`8×8 cal=2`), and **`94.7%`** zero-shot `12×12` of the unknown-$\epsilon$ Bayesian gap (`KL = 0.004–0.019`), and drops probed trust **`0.472 → 0.111`** on `(1,0)` self-contradictions. **Dual causal cross-row audit holding target row `0` 100% FIXED (`One-Row Bayes max |Δ| = 0.0000`):**
  - Closed-form **One-Row Bayes** (`0.703` on `6×6` cold, `0.688` on `8×8` cold) still **outperforms** the frozen linear probe (`0.641` / `0.656`, range `0.630–0.668` across 8 seeds), so probe AUC alone does not establish cross-row inference.
  - **Budget-valid causal intervention (`regime="budget_valid_3of4"`, `budget=4`, spent `3` cheap probes, `remaining=1`, `N=2,048` boards, `1,072` selected with `Exact Δ > 0.05`, mean `Exact Δ = +0.144`):** **`7/8` seeds** show positive linear probe shift (`s11 +0.066`, `s22 +0.043`, `s44 +0.087`, `s55 +0.039`, `s66 +0.036`, `s77 +0.066`, `s88 +0.021`; sign concordance `69.6%–92.5%`) while **only `s33` inverts (`-0.036`, `25.7%`)**; at the action level, **all `8/8` planners** reduce row-0 re-probing when corroborated (`Δ = -0.015` to `-0.197`) and change their argmax next probe on `27.5%–71.0%` of informative pairs. *(The earlier 7-observation intervention is explicitly retained and labeled as a non-budget-valid extrapolation stress test `regime="stress_7obs_extrap"`, `N=512`, `416` selected, `Exact Δ = +0.252`, where again `7/8` probes are positive `+0.033` to `+0.123` and only `s33` inverts `-0.097`.)* Cross-row linear trust is thus **partially present in `7/8` seeds (and `8/8` action-level) yet substantially weaker than Exact Bayes and not 100% seed-invariant**.
  - Note on supervision boundary: `hybrid_blind_probed_srch12` uses a **supervised frozen-probe trust readout** (`fit_frozen_trust_probe`, fitted with true $\epsilon_r$ labels on separate boards) inside search, whereas `dp_free_blind_0search` (`Blind-ε 0-Srch`) and the planner logits of `hybrid_blind_marg_srch12` receive **zero** $\epsilon_r$ labels.
- **Equal-board planning against stronger classical comparators (`results/phase_b5_3_unknown/unknown_planning.csv` for `N=64` + reviewed `results/phase_b5_3_unknown/confirm_128.csv` for `N=128`, 100% Exact Unknown-$\epsilon$ DP parity):**

| Suite (`Reviewed N=128 Confirmation`, `3` Seeds) | Naive Fixed-$\bar{\epsilon}$ `+Srch12` | Exact Marginal `+Srch12` | **Classical `Split-Entropy` `+Srch12`** | **Classical `Wide` (`k=R`) `+Srch12`** | Pure Neural `Blind-ε` (`0` Srch) | **Hybrid `Blind+Marg` `+Srch12`** *(s11 / s22 / s33)* | `95% CI` vs. `Marg / SplitEnt / Wide` | Exact Unknown-$\epsilon$ DP (`ms`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`6×6` Cold (`b=5`, `cal=0`)** | `51.74%` | `54.52%` | **`56.53%`** | `55.62%` | `54.82%` | `55.95%` *(55.73 / 56.37 / 55.75)* | `[+1.23, +1.65]` / **`[-0.68, -0.46]`** / `[+0.17, +0.49]` | `57.09%` (`18.8 ms`) |
| **`8×8` Cold (`b=4`, `cal=0`)** | `41.04%` | `41.26%` | `40.31%` | `41.64%` | `40.57%` | **`42.42%`** *(42.50 / 43.14 / 41.63)* | **`[+0.80, +1.54]` / `[+1.78, +2.48]` / `[+0.45, +1.15]`** | `43.72%` (`2.3 ms`) |
| **`8×8` Cal=2 (`b=4`, unlabeled)** | `40.00%` | `54.99%` | `47.10%` | **`55.30%`** | `52.11%` | `54.60%` *(55.13 / 54.27 / 54.40)* | `[-0.91, +0.20]` / `[+6.32, +8.69]` / **`[-1.20, -0.15]`** | `56.20%` (`2.3 ms`) |
| **`12×12` Zero-Shot Cal=2 (`b=4`)** | `36.75%` | **`50.18%`** | `43.52%` | `50.16%` | `46.35%` | `49.07%` *(49.78 / 47.96 / 49.48)* | **`[-1.65, -0.52]`** / `[+4.27, +6.93]` / **`[-1.64, -0.45]`** | `52.09%` (`10.2 ms`) |

- **Pre-Registered 5-New-Seed / 8-Seed Locked Replication on `8×8` Cold (`b=4`, `N=256`, seed `7100001`, [`docs/PREREG_8X8_COLD_REPLICATION.md`](docs/PREREG_8X8_COLD_REPLICATION.md), [`results/phase_b5_3_unknown/rep_8x8_cold_256.csv`](results/phase_b5_3_unknown/rep_8x8_cold_256.csv), [`rep_8x8_cold_256_per_seed.csv`](results/phase_b5_3_unknown/rep_8x8_cold_256_per_seed.csv)):** Frozen BEFORE training `5` brand-new paired seeds (`44, 55, 66, 77, 88`) with unmodified `f49c913` hyperparameters and matched single-threaded CPU timing distributions (`median / mean / p95 ms`):

| Method / Cohort (`8×8 Cold, Locked N=256`) | Expected Accuracy | Δ vs. `Wide` | Board-Only 95% CI | **Crossed Seed×Board 95% CI** | Seeds > Wide | Matched 1-Thread CPU (`med / mean / p95 ms`) | Ep-Nodes (`max/step`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Simple Fixed 4-Cheap` *(non-adaptive)* | `39.39%` | `-2.04 pp` | `[-2.32, -1.77]` | — | — | `0.032 / 0.040 / 0.035 ms` | `0.0` (`0`) |
| `Split-Entropy +Srch12` | `40.31%` | `-1.12 pp` | `[-1.42, -0.84]` | — | — | `0.615 / 0.645 / 0.729 ms` | `31.8` (`12`) |
| `Exact Marginal +Srch12` | `40.93%` | `-0.50 pp` | `[-0.71, -0.32]` | — | — | `0.588 / 0.611 / 0.698 ms` | `28.7` (`12`) |
| `Exact Scalar-Trust +Srch12` | `41.14%` | `-0.30 pp` | `[-0.53, -0.06]` | — | — | `0.974 / 0.969 / 1.172 ms` | `28.8` (`12`) |
| **`Classical Wide (k=8) +Srch12`** *(primary ctrl)* | `41.43%` | `0.00 pp` | `[+0.00, +0.00]` | — | — | **`1.014 / 1.020 / 1.135 ms`** | `33.6` (`12`) |
| `Pure Neural Blind-ε (0 Srch)` *(all 8 seeds)* | `40.33%` | `-1.10 pp` | `[-1.36, -0.85]` | `[-1.64, -0.59]` | `0/8` | `2.861 / 2.868 / 3.210 ms` | `0.0` (`0`) |
| `Hybrid Blind+Marg +Srch12` *(exp 3: `11..33`)* | `42.24%` | `+0.80 pp` | `[+0.55, +1.07]` | `[+0.18, +1.36]` | `3/3` | `3.454 / 3.414 / 3.801 ms` | `26.8` (`12`) |
| **`Hybrid Blind+Marg +Srch12` *(pre-reg NEW 5: `44..88`)*** | **`42.24%`** | **`+0.81 pp`** | **`[+0.56, +1.08]`** | **`[+0.41, +1.19]`** | **`5/5`** | `3.541 / 3.517 / 3.850 ms` | `27.6` (`12`) |
| **`Hybrid Blind+Marg +Srch12` *(pooled ALL 8: `11..88`)*** | **`42.24%`** | **`+0.81 pp`** | **`[+0.56, +1.07]`** | **`[+0.41, +1.17]`** | **`8/8`** | `3.510 / 3.478 / 3.839 ms` | `27.3` (`12`) |
| *Exact Unknown-$\epsilon$ DP Ceiling (`256/256`)* | `43.51%` | `+2.08 pp` | `[+1.81, +2.36]` | — | — | **`2.271 / 2.430 / 2.757 ms`** | `891` states |

- **Per-seed stability, Seed-33 diagnosis & CPU latency breakdown ([`hybrid_latency_profile.json`](results/phase_b5_3_unknown/hybrid_latency_profile.json)):**
  - **Robust Positive Replication (per pre-registered rule):** All `5/5` brand-new seeds (`s44 +0.31`, `s55 +0.72`, `s66 +0.69`, `s77 +1.20`, `s88 +1.15 pp`) and `8/8` pooled seeds (`s11 +0.96`, `s22 +1.30`, `s33 +0.16 pp`) beat `Wide`; seed-level paired $t$ 95% CIs are strictly positive (`[+0.36, +1.27]` on new 5; `[+0.46, +1.16]` on all 8), closing `38.9%` of the remaining `Wide → Exact DP` gap.
  - **Why Seed 33 underperformed (`rep_8x8_cold_256_per_seed.csv`):** Seed 33's belief network is actually top-tier (`95.5%` gap, lowest ECE `0.036`, tied-best probe AUC `0.668`), whereas its `RLOO` planner collapsed to the lowest `0`-search accuracy of all 8 seeds (`39.16%`, below `Simple Fixed 4-Cheap` `39.39%`) with the lowest cheap-opening rate (`84.4%` vs. `98–100%` for `s11/44/55/66/77/88`) and highest re-probing rate (`30.0%/49.7%`), alongside being the sole `1/8` seed with an inverted linear trust probe.
  - **Honest CPU latency boundary & exploratory root-only speedup:** Matched end-to-end 1-thread timings show full per-step hybrid (`med 3.51 ms`) is `3.46×` slower than `Wide` (`1.01 ms`) and `1.55×` slower than `Exact Unknown-ε DP` (`2.27 ms`), because `83.3%` of wall-clock time is repeated per-step neural forward passes (`46.4%` BeliefNet `1.68 ms`, `36.9%` Planner `1.34 ms`, `16.6%` Search `0.60 ms` on 64 profiled boards). An exploratory diagnostic applying the neural ranker at the root (`b=4`) only (`root_only_hybrid`, zero retraining, model defaults unchanged) cuts CPU latency **`2.91×`** to **`med 1.20 / mean 1.25 / p95 1.36 ms`** (`42.78%` vs. `42.63%` on those 64 boards), faster than Exact DP while near Classical Wide latency.

![Phase B5.3 Pre-Registered 8-Seed Replication, Budget-Valid Cross-Row Audit, and Matched CPU Latency](docs/figures/phase_b5_3_prereg_8seed_replication.png)

- **Internal Red-Team Counterexample — *Cold-Start VOI Flatness Identity* (`results/phase_b5_3_unknown/voi_flatness_audit.csv`, verified in `tests/test_voi_flatness_and_b54.py`):** Under the specific conditions of a **uniform prior** ($p_h = 1/C$), **equal expected flip rate** $\bar{\epsilon} \in [0, 1/2)$, **non-constant binary rows**, **0–1 MAP scoring**, and **1-step lookahead**, 1-step Bayes-risk VOI is identically constant across all non-constant rows because predictive normalization denominators cancel (the same reason decision trees avoid splitting on misclassification error):
  $$\mathrm{VOI}_1(r) = \frac{1 - 2\bar{\epsilon}}{C} \quad \forall\, r \text{ with } 0 < m_1(r) < C.$$
  Both old `Exact Marginal` and old `Classical Wide` therefore broke root ties by arbitrary row index. Adding a 1-line `(VOI/cost, EIG/cost)` tie-break (`rank_mode="voi_eig_tie"`, computed in `float64` with `round(voi, 9)` to prevent FP32 tie drift) lifts independent-prior classical search to **`43.03%` (`0.799 ms`, `k=3`) / `43.22%` (`1.170 ms`, `Wide`)** on `8x8_cold_rep256` (`99.3%` of Exact DP `43.51%`, beating our 8-seed `42.24%` hybrid at `3–4.4×` speedup), **`56.86%`** on `6×6` cold (`99.6%` of DP), **`35.81%`** on `12×12` cold (`1.72 ms`), and **`33.00%`** on `16×16` cold (`2.91–7.06 ms` vs. `29.6 ms` DP). On Phase B5.2 (`N=64`), `VOI+EIG_tie` likewise lifts homogeneous `8x8_fixed10` (`66.61% → 68.29%`, beating neural `67.64%`), while **our heterogeneous `8x8_hetero` win survives cleanly** (`Neural DP-Free+S12` `56.32%` vs. `54.60%` `VOI+EIG_tie` and `55.14%` old `VOI`). *Scope & limitations of `voi_eig_tie` (audited):* (i) ties remain after both VOI and EIG on `77.5%` of random `8×8` and `98%` of `9×9` cold-start boards (broken by row index), (ii) target-only EIG gives no direct credit for identifying which bank is clean, and (iii) VOI is identically zero for every probe in `3–16%` of later states after `1–4` readings. With i.i.d. Phase B5.3 saturated at `99.3%` of Exact DP, we advanced to **Phase B5.4** below.

---

### Phase B5.4 — Correlated Multi-Sensor Bank Reliability (`src/corr_unknown.py`, [`docs/PREREG_B5_4_CORRELATED_BANKS.md`](docs/PREREG_B5_4_CORRELATED_BANKS.md))
Sensor rows are partitioned into $K \ge 2$ symmetric hardware banks where one latent bank $z \sim \mathrm{Uniform}(\{0, \dots, K-1\})$ is clean ($\epsilon = 0.02$) and all other banks are noisy ($\epsilon = 0.45$). `CorrBankBeliefNet` and `CorrBankPlanner` receive **zero $\epsilon$ values, zero $\epsilon$/bank-cleanliness labels, zero DP labels, zero hand-coded correlation math, and zero raw bank IDs** — only the symmetric relation `same_bank[r, r'] = (bank[r] == bank[r'])` (`SymmetricBankMixin`), guaranteeing row/column equivariance (`allclose < 1e-5`, reflecting FP32 summation order across rows) and **bit-exact (`torch.equal`) bank-label swap invariance** across arbitrary $K$ banks (verified on all `6` label permutations of $K=3$ in `tests/test_sonnet_audit_regressions.py`). *Terminology precision:* because neural networks are trained on rollouts drawn from the `{0.02, 0.45}` 1-clean-bank distribution, their weights encode an **implicit prior**; we therefore refer to them as **zero-input-$\epsilon$ / amortized (implicit-prior)** models (explicitly distinct from flat-prior classical quadrature).

- **Honest Post-Audit Confirmation (`N=128`) Including Bank-Grouped `BankGrid` (`results/phase_b5_4_correlated/corr_confirm128.csv`, `5` Seeds `11..55`, 100% Exact Joint Correlated DP Parity; Dev `N=64` in `corr_dev64.csv`):**
  *(Note: all 5 suites evaluate the **same 5 trained model checkpoints** across disjoint board suites and are therefore not 5 independent model replications; we report both crossed seed×board 95% CIs and exact seed-level paired Student-$t$ 95% CIs (`df = 4`). `BankGrid` uses Sonnet 5.6's exact 25-point `Uniform(0, 0.5)` per-bank quadrature — zero knowledge of `{0.02, 0.45}` — accelerated via a machine-epsilon-exact `<1e-16` precomputed lookup table for unhandicapped CPU timing.)*

| Suite (`confirm128`, `5` Seeds) | Indep Wide `+S12` | **`BankGrid 0-Srch`** (`ms`) | **`BankGrid +S12`** (`ms`) | **`BankGrid +DP`** (`ms`) | **Amortized `Neural0`** *(min..max / `ms`)* | **Seed-$t$ 95% CI vs. `BG+S12`** *(Wins)* | **`LearnedBelief 1-Step`** (`ms`) | Oracle `+S12` | Exact Joint DP (`ms`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`8×8` 2-Bank Cold (`b=5`)** | `48.61%` | `55.17%` (`0.43`) | `55.34%` (`6.18`) | **`65.29%`** (`105.1`) | `51.37%` *(49.72..52.89 / `5.90`)* | **`[-5.40, -2.54]` (`0/5`)** | `52.86%` (`19.4`) | `55.93%` | `67.08%` (`130.5`) |
| **`8×8` 2-Bank Cal-1 (`b=4`)** | `43.13%` | `48.11%` (`0.29`) | `54.84%` (`1.76`) | `55.79%` (`3.94`) | `54.46%` *(52.98..55.27 / `3.54`)* | `[-1.47, +0.70]` (`1/5`) | **`55.84%`** (`11.7`, `4/5`) | `58.74%` | `59.07%` (`4.24`) |
| **`8×8` Cost-Coupled (`b=4`)** | `49.53%` | `50.20%` (`0.29`) | `50.66%` (`1.74`) | `50.53%` (`4.01`) | **`53.13%`** *(50.55..54.40 / `4.03`)* | **`[+0.53, +4.42]` (`4/5`)** | `50.64%` (`13.3`, `2/5`) | `55.66%` | `55.68%` (`4.33`) |
| **`12×12` ZS 2-Bank (`b=4`)** | `38.13%` | `47.97%` (`0.69`) | `50.66%` (`5.81`) | **`51.89%`** (`23.3`) | `50.27%` *(48.61..51.21 / `6.00`)* | `[-1.63, +0.85]` (`2/5`) | **`51.69%`** (`39.7`, `3/5`) | `55.61%` | `56.40%` (`21.1`) |
| **`9×9` ZS 3-Bank (`b=4`)** | `33.82%` | `44.85%` (`0.47`) | `44.82%` (`5.39`) | **`47.19%`** (`43.4`) | `41.25%` *(40.67..41.98 / `5.47`)* | **`[-4.26, -2.87]` (`0/5`)** | `43.80%` (`23.0`, `0/5`) | `44.74%` | `47.91%` (`58.8`) |

- **Critical Post-Audit Verdict & Mechanistic Insights (Sonnet 5.6, Astra 6.3 & Deep Execution Audit):**
  1. **Information-matched `BankGrid` & Data-Fitted `Fitted Joint` (`results/phase_b5_4_correlated/corr_fitted_and_lb_baselines.csv`):** While `Neural0` beats `Indep Wide` on `5/5` suites (`5/5` seeds) and beats flat `BankGrid +S12/+DP` on `8x8_cost_coupled_cal1_b4` (`53.13%` vs. `50.66%`/`50.53%`), fitting a 2-bank classical moment estimator (`Fitted Joint`, assuming `K=2` symmetric equal-weight rates, fitted on the **exact same 40,800 observable `(y_next, h)` belief-training examples/seed** with zero `z`/`ε` access) recovers `lo ≈ 0.020, hi ≈ 0.450, ρ ∈ [-1.000, -0.993]` and **beats `Neural0` in `5/5` seeds across ALL four 2-bank suites even at zero tree expansion** (`cost_coupled`: `55.60%` vs. `53.13%`, `cal1`: `58.10%` vs. `54.46%`, `cold`: `55.86%` vs. `51.37%`, `12×12`: `55.22%` vs. `50.27%`), while `Fitted Joint + DP` matches `Exact Joint DP` within `0.002 pp` on all four 2-bank suites (`67.08%`, `59.07%`, `55.68%`, `56.40%`). We therefore retract any claim that `Neural0` beats data-fitted classical inference on `cost_coupled` (noting `Fitted Joint` relies on its 2-bank symmetric parametric assumption and is inapplicable to 3-bank `9×9`). Conversely, **no-training multi-step lookahead on frozen `CorrBankBeliefNet`** (`LB-3Step` / `LB-DP`, zero exact oracle) reaches **`60.01%`** on `confirm128` cold start (`59.51%` / **`62.43%`** on `dev64`, vs. `51.43%` `Neural0`) and `43.49%` on 3-bank `9×9` at higher CPU latency.
  2. **Exact `N=128` Path-Specific DP Decomposition, Additive Telescoping & On-Policy Belief Drift (`corr_dp_decomposition.csv`, `corr_telescoping_and_drift.csv`, `corr_target_ceilings.csv`):**
     - On `confirm128` `8x8_bank2_cold_b5`: `Exact DP = 67.08%`, `Neural0 = 51.37%`, `NN_act + ExactCommit = 52.54%`. Total deficit is **`15.71 pp`**: terminal commit improvement on neural histories recovers **`1.17 pp`** (`7.45%`), leaving **`14.54 pp`** = **`92.55%`** path-specific action-choice share (seed range **`86.58%–95.96%`**; `DP_act + NNCommit` shows `0.13–0.49 pp` terminal error on DP-visited histories, which answers a different question). Exact additive per-decision telescoping sums identically to `15.71 pp`: **Decision 1: `1.39` + Decision 2: `5.48` + Decision 3: `4.17` + Decision 4: `1.27` + Decision 5: `2.23` + Final guess: `1.17 pp`** (`dev64`: `1.34 + 5.56 + 4.14 + 1.30 + 2.20 + 1.15 = 15.69 pp`).
     - **On-policy intermediate belief drift:** Along `Neural0`'s own histories, total-variation distance $\mathrm{TV}(p_{\text{NN}}, p_{\text{exact}})$ grows monotonically across steps `t = 0..5` from **`0.014 → 0.040 → 0.076 → 0.097 → 0.118 → 0.133`** (`dev64`: `0.014 → 0.132`), so `CorrBankBeliefNet` is **not** exact for multi-step planning even though terminal DP-path error is small.
     - **Training-target ceilings & Step-2 repeat diagnosis (`corr_target_ceilings.csv`):** On `confirm128` cold start, the `_amortized_corr_rollout_score` continuation heuristic scores only **`34.84%`** alone (`dev64`: `34.39%`), capping a perfect 1-round fit to the current training target at **`59.75%`** (`dev64`: `59.21%`), whereas 3 rounds of tabular policy improvement lift the ceiling to **`66.51%`** (`dev64`: `66.44%`). Banning Step-2 repeat from Exact DP costs only **`-1.79 pp`** (`67.08% → 65.29%`; `dev64`: `-1.85 pp`), proving missing Step-2 repeat is a symptom rather than the sole cause, and forcing Step-2 repeat unconditionally loses `-4.54 pp` across suites (Astra `transfer71.py`). *(Note: the shaped posterior-blended reward `0.5*(argmax==h) + 0.5*cp[h]` is an improper probability score — harmless to belief calibration only because `CorrBankBeliefNet` is frozen — and its exact optimum `66.99%` costs only `-0.09 pp` vs. Exact DP; the earlier uncommitted `0% → 32.8%` hindsight-bias dev run is strictly exploratory.)*
  3. **Stage 2 Isolated `dev64` Diagnostics & Stage 3 DP-Free 2×2 Ablation on `1×` Belief (`corr_stage2_dev64_ablations.csv`, `corr_stage3_dev64_2x2.csv`, `corr_confirm128_v2.csv`):**
     - **Stage 2 oracle controls on `1×` belief (`dev64`, 5 seeds) — honest pass/fail:** Training the unchanged `CorrBankPlanner` (frozen `1×` belief net, all legal probes) on **Exact DP `Q*` (Arm B)** reaches **`65.26%`** cold (`85.4%` Step-2 repeat, closing **`83.5%`** of 1-step→DP gap — passes `80%` bar), `60.01%` `cal1`, `54.04%` `cost_coupled`, `54.02%` `12×12`, and `44.32%` 3-bank. However, **Arm A (Exact 1-step `VOI+EIG`) MISSED its pre-registered `1.0 pp` pass bar on `1×` belief** (`54.66%` vs. `55.88%` Exact 1-step = `-1.22 pp` cold; `52.66%` vs. `54.17%` `Fitted Joint 0-srch` = `-1.51 pp` on `12×12`), which the `4×` belief experiment below traces directly to undertrained `1×` beliefs. Isolating DP-free factors on `1×`: removing RLOO (`S2_1_no_rloo`, `k_mc=4`) lifts cold start (`52.91%`, `12.6%` repeat) while hurting calibrated suites (`cal1` `49.92%`); exact expected heuristic labels (`S2_2_exact_heur_labels`) lift all 5 suites (`53.87%` cold / `20.8%` repeat, `57.63%` `cal1`, `50.20%` `12×12`, `41.55%` 3-bank); scaling `4×`/`16×` (`1,280`/`5,120` steps) switched to `k_mc=1` for CPU speed (`53.14% → 52.10%` cold, `4.1% → 1.2%` repeat, `cal1` `52.69% → 55.84%`) — because `k_mc` changed (`4 → 1`), we explicitly do **not** claim this scaling sweep alone proves ranking-loss bias (and in Stage 3's matched `k_mc=1` comparison below, `bce_plus_rank` beat `bce_only` across all 5/5 suites).
     - **Stage 3 Controlled 2×2 on `1×` belief (`heur1` vs. `selfplay3` × `bce_only` vs. `bce_plus_rank`, 100% DP-free, `1,500` steps, `4` candidates/state, `k_mc=1`):** Across all 8 pre/post-RLOO arms on `dev64`, `bce_plus_rank` beat `bce_only` on all 5/5 suites under both continuations. **Separating budget vs. self-play cleanly (audit correction):** relative to `71b0edc Neural0` (`320` steps × `2` candidates), matched-budget `heur1_bce_rank_post_rloo` (`1,500 × 4`) already accounts for **`+0.83 pp`** of the `+0.99 pp` equal-5 gain (`+0.45 pp` cold), while `selfplay3_bce_rank_post_rloo` adds **`+0.16 pp` equal-5 / `+1.10 pp` cold** (`52.98%` vs. `51.88%`) over matched `heur1`. Thus, comparing Stage 3 against `71b0edc` conflates self-play with higher training budget; the pure matched self-play gain on `1×` belief was modest (`+1.10 pp` cold, `+0.16 pp` overall). Freezing `selfplay3_bce_rank_post_rloo` and evaluating **ONCE** on brand-new untouched confirmation split **`confirm128_v2`** (`seeds 8200001..8200005`, `N=128`, 100% Exact DP parity):

| Suite (`confirm128_v2`, Fresh Seeds `8200001..8200005`, `5` Seeds) | `Neural0` (`71b0edc`) | **`S3 Winner`** (`1×` belief, 0-srch) | **Δ vs. `Neural0`** (`Wins`, Crossed / Seed-$t$ 95% CI) | `BankGrid +S12` | `Fitted Joint 0-srch` (`K=2`) | `LB-3Step` (`1×`, `0` oracle) | Exact Joint DP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`8×8` 2-Bank Cold (`b=5`)** | `51.75%` | **`53.44%`** *(51.49..57.50)* | **`+1.68 pp`** (`5/5`, `[+0.38, +3.55]` / `[-0.86, +4.22]`) | `55.63%` | `56.18%` | **`60.47%`** | `67.84%` |
| **`8×8` 2-Bank Cal-1 (`b=4`)** | `53.61%` | **`54.13%`** *(53.82..54.62)* | **`+0.52 pp`** (`5/5`, `[-0.03, +1.10]` / **`[+0.09, +0.96]`**) | `55.08%` | `57.27%` | `54.12%` | `58.41%` |
| **`8×8` Cost-Coupled (`b=4`)** | `52.22%` | **`53.51%`** *(53.15..53.85)* | **`+1.28 pp`** (`5/5`, `[+0.19, +2.96]` / `[-0.92, +3.48]`) | `49.29%` | `54.80%` | `50.13%` | `54.87%` |
| **`12×12` ZS 2-Bank (`b=4`)** | `48.90%` | **`49.71%`** *(47.96..51.17)* | **`+0.82 pp`** (`4/5`, `[-0.73, +2.15]` / `[-1.26, +2.90]`) | `49.72%` | `54.37%` | `46.25%` | `55.70%` |
| **`9×9` ZS 3-Bank (`b=4`)** | `40.80%` | **`41.54%`** *(40.64..42.63)* | **`+0.74 pp`** (`5/5`, `[+0.17, +1.54]` / `[-0.29, +1.76]`) | `44.60%` | `N/A` | `43.17%` | `47.50%` |

     - **Honest verdict on `1×` `confirm128_v2`:** Clears `≤ 1.0 pp` regression bar (`0` regressions), **but FAILS the pre-registered `≥ +4.0 pp` cold-start pass bar** (`+1.68 pp`, seed-$t$ `[-0.86, +4.22]`).
  4. **Fixing the Belief Net First (`4×` / `7,200` Steps, All 5 Seeds, Isolated `results/phase_b5_4_belief4x/`, `src/corr_belief4x.py`):**
     - Following audit evidence that `1,800`-step `CorrBankBeliefNet` checkpoints were severely undertrained (wide `7–11 pp` seed spread, Seed 11 TV `0.141`), training all 5 seeds (`11..55`) for **`4×` steps (`7,200`, ~`188s`/seed, zero architecture/data/label changes)** into a separate output directory (`results/phase_b5_4_belief4x/`, original `1×` checkpoints untouched) produced a step-change across **all 5/5 seeds (including Seed 33)**:
       - **Belief TV drift & zero-obs linear trust (`belief4x_lookahead_comparison.csv`, `belief4x_zero_obs_cross_row.csv`):** Terminal on-policy TV on `dev64` drops **`2×–5×`** across all 5 suites (`8×8` cold `0.132 → 0.043`, `cal1` `0.158 → 0.033`, `cc` `0.151 → 0.038`, `12×12` `0.282 → 0.142`, `3-bank` `0.108 → 0.052`), and the frozen 65-param linear trust probe hits **`100.0%` concordance on ALL `5/5` seeds** (`Δ = +0.466..+0.611`; Seed 11 jumps `+0.092 → +0.611` linearly without an MLP).
       - **No-training `LB-3Step` (`0` exact oracle, `confirm128`, 5 seeds):** `8×8` cold jumps **`60.00% → 65.91%`** (`+5.90 pp`, seed-$t$ **`[+1.73, +10.07]`**, per-seed `65.17%–66.29%`, beating `BankGrid +DP` `65.29%` & `Fitted Joint +S12` `56.01%` vs. Exact DP `67.08%`), `cal1` **`55.23% → 58.77%`** (`+3.54 pp`, seed-$t$ `[+0.33, +6.75]`, beating `Fitted Joint +S12` `58.56%`; `LB-DP` `58.81%`), `cost_coupled` **`51.70% → 55.60%`** (`+3.90 pp`, seed-$t$ `[+0.83, +6.96]`, matching `Fitted Joint +S12` `55.61%` and within `0.09 pp` of Exact DP `55.69%`), `12×12` **`47.14% → 52.79%`** (`+5.65 pp`, seed-$t$ `[+1.14, +10.16]`), and `9×9` 3-bank **`43.49% → 44.85%`** (`+1.36 pp`, seed-$t$ `[-1.58, +4.31]`, Seed 33 dipped `-0.98 pp` on `dev64` 3-bank — honest $K=2 \to 3$ trade-off).
       - **Exploratory `dev64` downstream planners on frozen `4×` belief (`belief4x_planners_dev64.csv`, 5 seeds — NOT yet evaluated on a locked confirmation split!):**
         - **Arm A (`Exact 1-step VOI+EIG`):** now **PASSES** its `1.0 pp` bar on all four 2-bank suites (`55.65%` vs `55.88%` cold = `-0.23 pp`; `59.75%` vs `59.70%` cal1; `54.20%` vs `54.24%` cc; `54.18%` vs `54.17%` `12×12`). **Arm B (`Exact DP Q*`):** reaches **`65.72%`** cold (`87.1%` Step-2 repeat, closing `87.6%` of 1-step→DP gap), `60.26%` cal1, `54.22%` cc, `54.08%` `12×12`, `44.60%` 3-bank.
         - **Decoupled DP-free gains (`0` search, `0` oracle):** Matched-budget `4x_dpfree_320x2_heur1` (exact same `320×2` budget as `71b0edc`, zero budget confound) jumps **`+4.33 pp`** cold (`51.43% → 55.76%`, seed-$t$ `[+3.47, +5.19]`) and `+2.01 pp` equal-5 average purely from fixing the belief net; matched-budget `4x_dpfree_1500x4_selfplay3` vs. `4x_dpfree_1500x4_heur1` isolates a genuine **`+2.34 pp`** self-play gain on cold start (`54.52% → 56.86%`, Step-2 repeat `0.4% → 23.1%`, max seed `61.06%`, beating `Fitted Joint 0-srch` `55.88%` & `S12` `55.99%` on `dev64` cold in 0 search; `+5.43 pp` cold / `+2.65 pp` eq-5 over `71b0edc`). RSI (Phases C–E) remains paused pending locked confirmation of `4×` DP-free planning + learned-model tree-search amortization and continuous/asymmetric unknown-noise benchmarks.
  5. **Zero-Observation Cross-Row Trust & Seed-11 Readout Audit (`corr_belief_metrics.csv`, `corr_zero_obs_cross_row.csv`, `corr_probe_refit_audit.csv`, per-board replay in `corr_counterfactual_boards.json`):**
     - **100% Unobserved-Row Trust ROC-AUC (`One-Row Bayes = 0.500` identically):** On `1×` belief, frozen linear probe achieves `0.788` (`8×8` cold vs. `0.596` ctrl / `0.824` exact), `0.802` (`8×8` cal-1), `0.854` (`12×12` ZS), and `0.737` (unseen 3-bank `9×9`); on `4×` belief, `8×8` cold rises to `0.815` and `cal1` to `0.881`.
     - **Budget-Valid Zero-Obs Causal Intervention (`cost=3 <= 5, rem=2`, `N=1,024`, target row held at `0` obs):** `One-Row Bayes` has `max |Δ| = 0.0000`; `Exact Joint Bayes` shifts `0.649 → 0.082` (`Δ = +0.567`); `1×` frozen linear probe shifts positively across **`5/5` seeds** (`+0.092..+0.521`; Seed-11 2-layer MLP decodability `+0.401`, kept distinct from causal use) and `5/5` planners abandon the contradicted bank (`78.8–97.5% → 0.0–0.1%`). On `4×` belief, the linear probe alone shifts `+0.466..+0.611` (`100.0%` concordance across all `5/5` seeds).

![Phase B5.4 Correlated-Bank Amortized Neural vs. BankGrid, Zero-Observation Cross-Row Trust, and Scaling](docs/figures/phase_b5_4_correlated_banks.png)

![Phase B5.4 Exact Telescoping Gap, On-Policy TV Drift, Stage 2 Diagnostic Ladder, and Locked confirm128_v2](docs/figures/phase_b5_4_planner_diagnostics_and_s3.png)

![Phase B5.4 4x Belief Scaling: Per-Seed LB-3Step Convergence, TV Drift Collapse, and Decoupled Planner Gains](docs/figures/phase_b5_4_belief4x_breakthrough.png)

### Stage 1 Closed-Loop Self-Improvement (`ExIt`) & Track R0 Bounded RSI V2 Pilot (`src/corr_exit.py`, `src/rsi_v2.py`)
- **Stage 0 Determinism & Frozen Starting Pairs:** Audited Seed-11 determinism in [`seed11_determinism_audit.json`](results/phase_b5_4_belief4x/seed11_determinism_audit.json) (`0.0` exact weight diff at matched CPU thread counts; `t=1` vs `t=4` differs only via FP reduction order with `0.0` score change), persisted/hashed all five `4×` Gen 0 planner pairs (`corr_planner_4x_gen0-seed{11..55}.pt`, `max_board_diff = 4.98e-7` vs. archived `dev64`), and verified `STOP` vs. `no-stop` teacher delta (`<0.01 pp`) plus `12×12` shortlist quality (`Gen 0` learned top-4 `57.49%` at `321` states vs. heuristic top-4 `53.99%` at `458` states, `+3.50 pp`).
- **Stage 1 `dev64` Causal Ablations (`exit_dev64_ablations.csv`, `exit_dev64_ledger.json`, 100% physically isolated oracle-free search `src/corr_exit_search.py`):**
  - `E0_continued_ordinary` stalled at `56.09%` cold (`+0.33 pp`, `3.4%` repeat).
  - `E1_static_fullwidth_distill` reached `62.36%` incumbent (`64.62%` raw `G3`; Seed 44 rolled back on `12×12`).
  - **`E1_aux_rank_subablation`** (selected strictly on `dev64` before opening `confirm128_v3`) hit **`64.50%`** cold (`+8.74 pp`, `90.0%` repeat, `Δ70 = +1.54 pp`, seed-$t$ `[+0.72, +2.35]`, positive on all 4 protected suites).
  - `E2_valueboot_exit_frozen_belief` (`62.09%` cold) gained `+1.77 pp` on `12×12` and `+2.34 pp` on `9×9` 3-bank via learned `10×10` shortlists, while noisy `V_0` leaves reduced 8×8 cold repeat (`53.0%`).
  - `E3_full_exit_refresh` (`63.28%` cold, `54.61%` eq-5) matched mandatory random-belief control `E3b_extra_random_belief_ctrl` (`63.07%` cold, `54.56%` eq-5; identical `0.0273` on-policy terminal TV), honestly attributing `E3`'s gain over `E2` to extra belief gradient steps rather than on-policy trajectory weighting.
- **One-Shot Locked `confirm128_v3` Confirmation ([`exit_confirm128_v3.csv`](results/phase_b5_4_exit/exit_confirm128_v3.csv), seeds `8300001..8300005`, sealed in [`split_manifest.json`](results/split_manifest.json)):**
  - **`8×8` Cold-Start (Primary):** `Gen 0` `56.11%` → `Gen 1..3` `64.60% → 64.77% → 64.89%` → **Final `64.89%`** (`min=64.03%`, `max=65.43%`, `89.84%` Step-2 repeat), closing **`84.04%`** of the `Gen 0 → LB-3Step` (`66.56%`) gap (**`Δ70 = +1.467 pp`**, crossed CI `[+0.87, +2.04]`, seed-$t$ **`[+0.74, +2.19]`**), beating **`Fitted Joint 0-srch`** (`56.01%`) by **`+8.884 pp`** (`seed-t [+8.21, +9.56]`) and **`BankGrid +S12`** (`55.47%`) by **`+9.42 pp`** (`seed-t [+8.74, +10.09]`) in a single forward pass with `0` exact DP.
  - **All 4 Protected Suites Improved Over `Gen 0` (Zero Regression):** `cal1` `55.47% → 57.69%` (`+2.21 pp`), `cost_coupled` `52.76% → 53.29%` (`+0.53 pp`), `12×12` ZS `51.52% → 52.18%` (`+0.66 pp`), `9×9` 3-bank ZS `41.66% → 42.79%` (`+1.13 pp`). *(Honest attribution: `E1_aux_rank` proves massive DP-free search-to-policy compression on frozen `Belief_0`, not multi-generation belief-refresh RSI.)*
- **Track R0 Bounded RSI V2 Measurement Repair & 5-Lineage Pilot ([`PREREG_BOUNDED_RSI_V2.md`](docs/PREREG_BOUNDED_RSI_V2.md), [`rsi_v2_pilot_summary.json`](results/phase_rsi_v2_pilot/rsi_v2_pilot_summary.json)):**
  - Verified all 4 pre-pilot unit controls ([`test_rsi_v2_controls.py`](tests/test_rsi_v2_controls.py)): exact toy null (`0.00 pp`) vs. positive (`+6.25 pp`), `0/8` dead parent weights across 1,024 contexts, `8/8` round-robin `(bank, snapshot)` coverage + exposure-preserving shuffle, and cryptographic RNG keying + inactive-intervention power guard.
  - Retained Pilot v1 (`rsi_v2_pilot_v1_inactive_diag.json`, unnormalized ES `TV=0.010`) honestly in the record. Active Pilot v2 (`TV=0.154` Shared / `0.085` Dedicated, `5%` identical schedules) yields `Mode R-Shared` `Δ_RSI = +0.29 pp` (`95% CI [-0.06, +0.69]`, `SD = 0.47 pp`, `4/5` positive) and `Mode R-Dedicated` `-0.22 pp` (`[-0.50, +0.06]`) — ruling out a `+1.0 pp` gain in this 1-lever substrate and sizing Stage 3 confirmation (`N ≈ 24–32` independent lineages or a higher-headroom Stage 2 substrate).

![Stage 1 ExIt Ablations, Locked confirm128_v3, and Track R0 Bounded RSI V2 Pilot](docs/figures/stage1_exit_and_rsi_v2_pilot.png)

### Phase B6.1 & B6.2 — Strict Adaptive Compute & Trained Value-of-Computation Head (`src/train_voc.py`)
- **Phase B6.1 (`results/phase_b4_b5/b6_adaptive_compute.csv`, strict `max_step_nodes <= per_step_node_cap` on all 3 modes including 2-tier `1+11<=12`):** Uniform shallow search (`n=3`: **`56.34%`** at `7.54` ep-nodes on `8×8`; **`44.17%`** at `8.34` ep-nodes on `12×12`) beats both binary `{0, 12}` (`53.77–56.32%`) and 2-tier `{1, 12}` (`55.66–55.96%`).
- **Phase B6.2 (`results/phase_b6_2_voc/voc_predictor_metrics.csv`, `results/phase_b6_2_voc/voc_pareto.csv`, `N=64` strictly out-of-sample, 3 seeds; tier-2 labels aligned to deployed `rem_nodes = 5` and faithful `STOP` handling):** We trained compact `VoCHead` MLPs on disjoint boards to predict realized marginal search gains $\Delta R_{0\to 6}(s)$ and $\Delta R_{1\to 6}(s)$, and audited full compute (selected nodes, attempted nodes, NN calls, and leaf evaluations):
  - **Honest hindsight oracle accounting (excluded from practical compute claims):** `oracle_0_6_pos` reports **`3.06`** (`8×8`, `56.31%`) and **`2.33`** (`12×12`, `44.10%`) *hypothetical free-selector* nodes — assuming a zero-cost oracle knew in advance which states benefit from search — **but actually attempts `13.39` (`8×8`, `69.93` leaf evals) and `14.93` (`12×12`, `77.99` leaf evals) search nodes per episode**, exceeding `uniform_n6` (`13.24` / `14.90` nodes)! It is therefore strictly a non-deployable hindsight bound, never a practical compute comparator.
  - **Full heuristic curve & `uniform_n2` baseline (honest negative result for root-level VoC):** Cheap root features weakly predict lookahead reversals (`0→6` AUC `0.590` on `8×8`, `0.587` on `12×12`; aligned `1→6` positive-gain rate only `2.6–5.7%` on `8×8` [`AUC = 0.340`] and `5.7–7.8%` on `12×12` [`AUC = 0.665`]). Full `heuristic_0_6` margin curve (`m = 0.25 / 0.55 / 0.95`) spans `54.89% (6.65n) → 55.69% (10.56n) → 56.27% (12.47n)` on `8×8` and `43.18% (8.34n) → 43.92% (12.94n) → 44.18% (14.44n)` on `12×12`. Deployed trained `voc16_t0.006` reaches **`56.05%` at `5.78` nodes** on `8×8` (CI vs. `u1` `[+0.16, +0.61]`, CI vs. `u2` **`[-0.71, +0.09]`**) and **`43.76%` at `5.65` nodes** on `12×12` (CI vs. `u1` `[+0.10, +0.43]`, CI vs. `u2` **`[-0.62, -0.21]`**), trailing simple **`uniform_n2`** (**`56.35%` at `5.25` nodes** / **`44.17%` at `5.82` nodes**). At `b=4`, **`uniform_n2` is the recommended practical Pareto baseline**.
- *(Historical audit preservation: pre-repair CSVs and audit outputs are archived untouched in `results/archive_70c1ba7/`, `results/archive_f49c913/`, `results/archive_feb00d5/`, and `results/archive_3692df3/`; all evaluation/confirmation/replication splits are locked in [`results/split_manifest.json`](results/split_manifest.json) and all local `.pt` checkpoint SHA-256 digests are recorded in [`results/checkpoint_hashes.json`](results/checkpoint_hashes.json).)*

![Phase B5.3 Unknown Sensor Reliability and Phase B6.2 Trained Value-of-Computation Frontier](docs/figures/phase_b5_3_unknown_and_b6_2_voc.png)

---

## 6. Phase C — 5-Arm Adaptive Curriculum & Direct Forgetting (`5` Paired Seeds)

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

## 7. Phase D–E — Bounded Recursive Self-Improvement (`C0 → C1 → C2`, Paused)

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
# Run the independent manifest-driven numerical, CI, board-digest & live replay verifier (defeats joint CSV+JSON tampering!)
python3 -m src.verify_paired_results

# Run the automated 12-gate adversarial pre-release audit protocol (MUST PASS before any external review!)
python3 -m src.audit_gate

# Run all 64 unit, mathematical, equivariance, holdout-guard, ExIt purity, RSI V2 control & mutation tests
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

# Phases B4, B5.2 & B6.1: Variable-Size Noisy Belief, 64-Board Planning, Value-Head Audit & Adaptive Compute
python3 -m src.train_noisy --seeds 11 22 33 --belief-steps 2200 --pi-steps 420 --rloo-steps 240 --n-eval 64 --out results/phase_b4_b5

# Phase B5.3 (Unknown i.i.d. Reliability) + Phase B5.4 (Correlated-Bank Reliability) + Phase B6.2 (Trained VoC Head + Oracle)
python3 -m src.unknown_noise --seeds 11 22 33 --n-eval 64 --n-confirm 128 --out results/phase_b5_3_unknown
python3 -m src.replicate_8x8_cold --out results/phase_b5_3_unknown
python3 -m src.corr_unknown --seeds 11 22 33 44 55 --n-dev 64 --n-confirm 128 --out results/phase_b5_4_correlated
python3 -m src.corr_diagnostics
python3 -m src.corr_stage2_3 --stage 2
python3 -m src.corr_stage2_3 --stage 3 --pi-steps 1500 --n-candidates 4 --rloo-steps 180
python3 -m src.corr_stage2_3 --stage confirm_v2
python3 -m src.corr_belief4x --step all
python3 -m src.corr_exit --step diag && python3 -m src.corr_exit --step train_dev && python3 -m src.corr_exit --step confirm_v3
python3 -m src.rsi_v2 --mode pilot --lineages 5 --children 4 --meta-steps 16
python3 -m src.train_voc --seeds 11 22 33 --n-train-per-size 64 --n-eval 64 --out results/phase_b6_2_voc

# Phase C (5-Arm Curriculum) & Phase D-E (Bounded RSI)
python3 -m src.train_curriculum --device auto --seeds 11 22 33 44 55 --steps 192 --out results/phase_c
python3 -m src.train_rsi --device auto --meta-steps 8 --n-eval-solvers 8 --n-child-starts 4 --out results/phase_de_rsi

# Regenerate all 10 figures
python3 experiments/plot_results.py
```

- **Pre-Registered Study Plans:** [`docs/PREREG_8X8_COLD_REPLICATION.md`](docs/PREREG_8X8_COLD_REPLICATION.md) · [`docs/PREREG_B5_4_CORRELATED_BANKS.md`](docs/PREREG_B5_4_CORRELATED_BANKS.md) · [`docs/PREREG_BOUNDED_RSI_V2.md`](docs/PREREG_BOUNDED_RSI_V2.md) (`results/split_manifest.json`)
- **Pre-Release Adversarial Audit Protocol:** [`docs/AUDIT_PROTOCOL.md`](docs/AUDIT_PROTOCOL.md) (`python3 -m src.verify_paired_results && python3 -m src.audit_gate`)
- **Interactive Browser Lab:** [`web/index.html`](web/index.html)
- **Colab / Kaggle GPU Notebook:** [`notebooks/TinyScientist_Colab_Kaggle.ipynb`](notebooks/TinyScientist_Colab_Kaggle.ipynb)
- **Full Roadmap:** [`docs/ROADMAP.md`](docs/ROADMAP.md)

---

## References

- Ho, J., Kalchbrenner, N., Weissenborn, D., & Salimans, T. (2019). Axial Attention in Multidimensional Transformers. *arXiv:1912.12180*.
- Foster, A., Ivanova, D. R., Malik, I., & Rainforth, T. (2021). Deep Adaptive Design: Amortizing Sequential Bayesian Experimental Design. *ICML 2021*.
- Jiang, M., Grefenstette, E., & Rocktäschel, T. (2021). Prioritized Level Replay. *ICML 2021*.
- Ahmadian, A., et al. (2024). Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs. *ACL 2024*.
