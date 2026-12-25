# Pre-Registered Research Plan: Bounded Recursive Self-Improvement V2 (Track R0 Pilot & Stage 3 Confirmation)

> **Status:** Locked **pre-training** (`2026-12-24`, aligned to `602458e6` / `82b8f8d`). Motivated by Astra's independent audit discovering that `5/10` parent parameters in Phase D–E (`src/train_rsi.py`) were mathematically inactive and the round-robin baseline covered only `4/8` `(bank, snapshot)` pairs, reopening Bounded RSI as a testable empirical hypothesis.

---

## 1. Exact Mathematical Formulation & Four Separate Contrasts

Let $F(C)$ denote the mean held-out accuracy gain (`score_after - score_before`) when a frozen controller $C$ teaches independently reset student models under a fixed compute budget on a held-out evaluation board pool. Let $U(E, X)$ denote the fixed-budget meta-training procedure in which a frozen parent controller $E$ guides the training of an independently initialized child controller $X$, with identical initial child weights, initial optimizer state, compute allowance, environment generator, and paired exogenous Common Random Numbers (CRN) across arms.

Define the primary **same-target recursive improver effect** (adapting *Waiting for Gödel*, arXiv:2612.06167) in percentage points as:

$$\Delta_{\mathrm{RSI}} = \mathbb{E}_X \Big[ F\big(U(C_1, X)\big) - F\big(U(C_0, X)\big) \Big]$$

where $C_1$ itself was produced by the registered improvement procedure from $C_0$, and resulting children are evaluated on disjoint fresh student pools never used during controller training or dev selection.

Report all **four contrasts separately** (never conflating them):

| # | Contrast | Formula | Permitted Interpretation |
| :---: | :--- | :--- | :--- |
| **1** | **Better Teacher** | $F(C_1)$ vs. $F(C_0)$ and $F(\text{Uniform})$ | Did the controller learn to teach reset students better? |
| **2** | **Better Improver (Primary)** | $\Delta_{\mathrm{RSI}} = \mathbb{E}_X[F(U(C_1, X)) - F(U(C_0, X))]$ | Does upgrading the **parent alone** produce a stronger child controller from identical fresh $X$? |
| **3** | **End-to-End Utility** | $F(C_2)$ vs. $F(C_1)$, frozen-parent $F(U(C_0, C_1))$, shuffled-order control, tuned fixed curriculum, and equal-total-cost non-recursive optimization | Is the recursive lineage useful relative to continued ordinary optimization at matched total compute? |
| **4** | **Repeatability (Transition 2)** | $\Delta_{\mathrm{RSI},2} = \mathbb{E}_{X'}[F(U(C_2, X')) - F(U(C_1, X'))]$ on a second disjoint panel (`C3` transition) | If Transition 1 passes, does the parent advantage persist for a second recursive step? |

---

## 2. Mandatory Pre-Pilot Unit Controls (`tests/test_rsi_v2_controls.py`)

No empirical controller training may run until all four automated unit controls pass:

1. **Exact Toy Measurement Controls:**
   - *Null ordinary improvement* ($U(e, x) = x + (1-x)/2$, $C_0 = 1/2 \to C_1 = 3/4 \to C_2 = 7/8$, frozen-parent $U(C_0, C_1) = 7/8$): assert analysis harness reports exact `Δ_RSI == 0.00 pp`.
   - *Positive recursive improvement* ($U(e, x) = x + (1-x)e$, $C_0 = 1/2 \to C_1 = 3/4 \to C_2 = 15/16$, frozen-parent $U(C_0, C_1) = 7/8$): assert analysis harness reports exact `Δ_RSI == +6.25 pp` and distinguishes it from `F(C2) - F(C1)`.
2. **Zero-Dead-Knob Sensitivity Probe:**
   - Eliminate all option-constant features under softmax (replace bare `budget_rem` with option-dependent interactions such as `budget_rem * unc`, `budget_rem * (1 - recent_succ)`, `budget_rem * staleness`).
   - Across `1,024` synthetic telemetry contexts, flipping **every single parent parameter** individually must produce measurable probability shifts (mean max $|\Delta p| > 0.01$) and nonzero coupled decision flips.
3. **Full `(Bank, Snapshot)` Control-Sampler Coverage:**
   - Cycle snapshot indices by per-bank visit count (`bank_visit_count[bank_id] % n_snaps`) or `(step // n_banks) % n_snaps`; assert round-robin visits all `n_banks × n_snaps` (`8/8`) pairs equally, and include a matched-exposure shuffled-order control.
4. **Strict RNG Keying & Memory Isolation:**
   - Key every RNG deterministically by `(lineage_id, role, child_id, student_id, step, purpose)` via cryptographic hash seeding.
   - Assert zero shared mutable state across optimizers, replay buffers, failure archives, telemetry trackers, or caches across paired trials.

---

## 3. Track R0 Pilot Protocol (Variance Estimation & Power Sizing)

- **Two explicit parent parameterizations tested side-by-side in the pilot:**
  - **`Mode R-Shared`:** Repaired shared telemetry-policy parameterization (every parameter active at both student and parent levels; single controllable parent dimension: teaching-bank difficulty mixture). Tests whether optimizing a controller to teach students transfers to guiding child controllers.
  - **`Mode R-Dedicated` (Bi-Level Meta-Improver):** Dedicated parent meta-parameters updated explicitly to maximize **child-controller teaching improvement** on a held-out meta-validation student batch (using the same single controllable parent dimension: teaching-bank difficulty mixture). Tests whether explicit meta-optimization produces a stronger parent improver than passive shared-weight transfer.
- **Sensitivity Check (Not an Impossibility Gate):** Compare a hand-designed deficit-tracking curriculum against uniform sampling on the student teaching pool to quantify learnable curriculum headroom without treating a weak hand-crafted heuristic as proof against learned curricula.
- **Zero Post-Hoc Filtering:** Log exact action-probability TV/KL distances at matched telemetry contexts, realized bank/snapshot sequences, visit matrices, compute ledgers, and child parameter norms. **Never** retry, re-seed, or discard runs to force schedule divergence.
- **Pilot Sample Size & Power Simulation:**
  - Run `N_pilot = 5` fully independent parent lineages per mode (`lineages 0..4`), each with paired fresh child starts (`X_0..X_3`), evaluated on disjoint reset student pools and disjoint held-out boards.
  - Estimate empirical outer-unit (parent-lineage) paired SD $\hat{\sigma}_{\text{lineage}}$, within-lineage child variance, and wall-clock time per lineage.
  - Run a nested bootstrap/Monte Carlo power simulation (resampling parent lineages as the outer unit and shared test board IDs jointly) to determine the exact required lineage count $N_{\text{confirm}}$ for `80%` power at two-sided $\alpha = 0.05$ on smallest meaningful effect **`+1.0 pp`** before freezing Stage 3 confirmation.

---

## 4. Stage 3 Confirmation Rules & Honest Verdict Contract

- **Disjoint Pools:** Strictly separate (i) controller training students/boards, (ii) development selection students/boards, and (iii) locked confirmation students/boards (recording generator version, board/config digests, and evaluation access log).
- **Compute Accounting:** Count every student update, child evaluation, candidate perturbation, dev selection check, and rollback attempt in a unified compute ledger. If a dev selection gate rejects a round, log the attempt, charge its compute, and branch from the predeclared incumbent (never silently rerun).
- **Resampling Unit:** Outer resampling unit is the **independent parent lineage**; child contrasts remain paired within lineages; shared test board IDs are resampled jointly across arms.
- **Permitted Conclusions:**

| Observed Confirmation Outcome | Permitted Scientific Conclusion |
| :--- | :--- |
| Parent has no measured effect on child training inputs | Intervention was inactive or too weak in this run; diagnose and retain result. |
| Better Teacher ($F(C_1) > F(C_0)$) with unresolved $\Delta_{\mathrm{RSI}}$ | Teaching improved; recursive transfer remains unresolved. |
| Positive paired $\Delta_{\mathrm{RSI}}$ (95% CI $> 0$) with all controls intact | Evidence of bounded recursive improvement under registered conditions; report compute & utility comparison, then test `C2 → C3` repeatability. |
| Upper 95% CI bound $< +1.0\text{ pp}$ | Rules out a `+1.0 pp` gain at 95% confidence under this architecture, update rule, and compute budget (never claims universal impossibility). |
| 95% CI spans both `0` and `+1.0 pp` | Insufficient precision; report uncertainty honestly without claiming positive or negative proof. |
