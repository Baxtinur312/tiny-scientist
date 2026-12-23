# TinyScientist Pre-Release Adversarial Audit Protocol

Every new phase, model upgrade, or README claim MUST pass this two-part verification protocol **before** any external audit (Astra / Opus / Gemini verification) or GitHub release.

---

## 1. Automated 12-Gate Adversarial Suite (`python3 -m src.audit_gate`)

Run the executable audit gate locally before committing or pushing:

```bash
python3 -m src.verify_paired_results
python3 -m src.audit_gate
python3 -m pytest -q
```

| Gate | Target Failure Class | Automated Adversarial Check |
| :---: | :--- | :--- |
| **G1** | Sampler starvation & modulo bias | Fuzzes `sample_noisy_boards(..., "mixed_regimes")` at edge-case batch sizes `n ∈ {1, 2, 3, 4}` to prove all 4 noise regimes fire; verifies deterministic branching depths `{0, 1, 2}` (`depth 3 == 0`). |
| **G2** | Evaluation leakage / split overlap | Permutes all **53** sealed `5×8` balanced puzzles and asserts `0` residual leaks; verifies `0` Boolean cross-split isomorphic collisions and valid clean split manifests. |
| **G3** | Unmatched denominators, silent winner flips & joint CSV+JSON fabrication | Invokes `src.verify_paired_results.verify_all(ROOT)` against versioned `results/split_manifest.json` (enforcing zero seed reuse with reviewed external splits): regenerates all **27** board SHA-256 digests from source generators, recomputes every published comparator & per-seed mean, checks **100%** of DP upper bounds, recomputes all paired board-only 95% CIs, crossed two-way seed×board 95% CIs, and seed-level paired $t$ 95% CIs, **and performs deterministic live replay spot-checks** of classical comparators (`Wide`, `BankGrid`, `Oracle+S12`, `Exact DP` — always active, even in CI!) plus hashed neural checkpoints (`results/checkpoint_hashes.json`, active whenever local `.pt` exist), defeating simultaneous CSV+JSON fabrication (`tamper_checker.py`). |
| **G4** | Strawman classical baselines & information asymmetry | Asserts every planning benchmark includes the strongest information-matched non-neural comparators (`Exact VOI + Search` alongside `Exact IG`; `BnB-UB` alongside `BnB-Entropy`; Phase B5.3 `Split-Entropy`, `Wide k=R`, `Scalar-Trust`, and `One-Row Bayes` controls; Phase B5.4 bank-grouped unknown-rate **`BankGrid`** at `0-search`, `S12`, and `Exact DP`) and separates DP-free from DP-distilled/supervised arms. |
| **G5** | Computational budget overruns | Fuzzes deterministic `32×32 b=5` B&B and noisy `12×12` lookahead across `max_nodes ∈ {0, 1, 4, 8, 12}` asserting **`0` node overruns**; checks `0%` wall-clock overrun slack (`strict_feasible_rate`) in `b3_anytime.csv`. |
| **G6** | Overclaimed mathematical theorems | Fuzzes `combinatorial_ub >= exact_dp` and lossless `BnB == DP` under adversarial reversed priorities across 90 boards; regression-tests explicit counterexamples (`2+2 vs 1+3`, `16`-cand mixed-cost UB vs. Entropy, noisy repeat cancellation, singleton `1`-col `solve_exact_dp`). |
| **G7** | Broken equivariance & memory blowups | Verifies row/col permutation equivariance (`<1e-5`), STOP/value invariance, and chunked `PairwisePolicyHead` exact equivalence (`<1e-6`). |
| **G8** | Coupled RNG streams & non-reproducible weights | Verifies decoupled `bank_rng`/`pert_rng` in `meta_train_controller`, temp save/reload round-trip determinism, and SHA-256 verification of persisted local `.pt` files against `results/checkpoint_hashes.json` (explicitly reporting verified count vs. CI mode without gitignored `.pt`). |
| **G9** | Uncommitted artifacts, README drift & zombie claims | Parses `README.md` to confirm 100% of referenced CSVs/JSONs/PNGs exist and are non-empty, cross-checks live published B5.3/B5.4 headline percentages in `README.md` directly against live CSVs, and blocks retracted/imprecise phrases (including `"prior-free"`). |
| **G10** | Hidden DP leakage & malformed CIs | Combines static AST scanning with a **runtime monkeypatch purity trap** (replacing exact DP/Bayes functions with raising sentinels during live training smoke steps); parses **every** `ci95_*` cell across all B5.2/B5.3/B5.4/B6.2 CSVs with strict numeric regex (`[lo, hi]` with `lo <= hi`, rejecting `[garbage]`). |
| **G11** | Inactive STOP, unaudited value heads & unknown-ε physics | Verifies active `STOP/COMMIT` on `λ=0.12` (`exact_dp_cost < 3.6`, `dp_free_early_stop_rate > 15%`) with zero spurious `λ=0.0` stop bleed (`<5%`), audits `value_head_metrics.csv`, checks the `(1,0)` self-contradiction trust-drop invariant (`0.50 → <0.10`), verifies 8-seed B5.3 dual cross-row interventions (`stress_7obs_extrap` + `budget_valid_3of4`), verifies `voi_flatness_audit.csv`, and verifies Phase B5.4 `corr_zero_obs_cross_row.csv`, `corr_dp_decomposition.csv`, and `corr_probe_refit_audit.csv`. |
| **G12** | Per-step cap leaks, deleted deadline rows & oracle work omission | Verifies `max_step_nodes_observed <= per_step_node_cap` across every row of B5.2, B6.1, B5.3, and B6.2; asserts required `{0.5, 1.5}` ms rows exist with both planner-only (`strict_feasible_rate`) and whole-call (`whole_call_strict_feasible_rate`) timer columns; checks non-zero `train_sec` + temp-scaled ECE; and asserts `oracle_0_6_pos` explicitly reports `mean_episode_attempted_nodes > mean_episode_search_nodes` plus `mean_nn_calls` and `mean_leaf_evals`. |

All 12 gates and the independent numerical verifier are backed by **permanent negative mutation, leakage-intervention & replay tests** (`tests/test_audit_regressions_70c1ba7.py`, `tests/test_audit_regressions_f49c913.py`, `tests/test_voi_flatness_and_b54.py`, `tests/test_sonnet_audit_regressions.py`) proving that malformed CIs (`[garbage]`), deleted required timing rows, seed overlap with externally reviewed splits, joint mean+CI winner-reversal tampering, **AND simultaneous CSV+JSON fabrication (`tamper_checker.py`)** all trigger hard failures. Both `python3 -m src.verify_paired_results` and `python3 -m src.audit_gate` run as dedicated CI steps in `.github/workflows/ci.yml`.

---

## 2. Scientific Filtering & Honesty Policy (What to Keep vs. Drop)

When running exploratory ablations or stress tests during development:
1. **Broken or confounded engineering trials** (e.g., buggy samplers, uncalibrated stop biases, ad-hoc one-off scripts not yet logged cleanly): **fix or discard**—never cite unlogged numbers in `README.md`.
2. **Pre-registered research hypotheses & negative controls** (e.g., Phase B3 classical `BnB-UB` beating neural root at matched deterministic latency; Phase B5.3 `Split-Entropy`/`Wide` beating hybrid on `6×6` and `12×12` and cross-row trust failing causal seed consistency; Phase B6 naive/root-VoC gating trailing `uniform_n2`; Phase C/D–E null RSI results): **NEVER hide or cherry-pick away negative outcomes!** Always keep them in the final output with paired confidence intervals and an explicit mechanistic diagnosis—honest negative results prevent publication bias and directly justify the next architecture upgrade.
3. **Counterexample-first rule:** Before stating any mathematical claim (*"Method X reduces to Y whenever condition Z"* or *"Algorithm A is optimal/lossless"*), actively search for a minimal counterexample across mixed costs, boundary budgets (`b ∈ {0, 1}`), extreme noise (`ε ∈ {0, 0.5}`), singleton boards (`C = 1`), and small batch sizes (`n ∈ {1, 2}`). Narrow the claim to the exact proven scope and commit the counterexample as a permanent unit test.

---

## 3. Agent Research Governance Loop (Pre-Registration, Confirmation & Rollback)

Before introducing any new architecture, loss, search heuristic, or training loop, follow this six-step scientific governance loop:

1. **Pre-register before running:** Write down the exact hypothesis, primary metric, strongest classical comparator, exact compute/wall-clock budget (counting **all** attempted search nodes, NN calls, leaf evaluations, and post-search execution), and promotion/stopping rule before launching training.
2. **Try to break the claim first:** Write a minimal failing test or small adversarial counterexample (wrong timer boundary, cheaper classical heuristic, 1-row Bayes control, causal invariance test, or deleted CSV row) before claiming a win.
3. **Separate tuning splits from locked confirmation splits:** Never iterate on the confirmation split! Tune hyperparameters and select thresholds on dev/eval suites (`N=64`), then evaluate **once** on a fresh, seed-disjoint locked confirmation split (`N=128`, e.g., `confirm_128.csv`) with full raw-board scores and SHA-256 digests.
4. **Promote only verified gains; keep rollback snapshots:** Preserve pre-change baseline CSVs and audit reports separately (e.g., `results/archive_70c1ba7/`) and maintain a clean git rollback commit. Promote a candidate change into the default pipeline ONLY when it beats or matches the strongest classical baseline under equal compute across multiple seeds with paired 95% CIs and passes 12/12 audit gates + all unit/mutation tests.
5. **Preserve rejected and null trials in the research record:** Keep null/negative experiments (`Phase B0`, `Phase B3` neural latency, `Phase B5.3` cross-row intervention & `6×6`/`12×12` classical wins, `Phase B6.2` `uniform_n2` dominance, `Phase C/D–E` null RSI) documented and reproducible so future iterations never repeat dead ends.
6. **Keep RSI strictly separated from solver engineering:** Do not label solver improvements, curriculum heuristics, or bug fixes as Recursive Self-Improvement; keep RSI paused until independent multi-generation teacher tests pass memory-reset and positive-control verification.
