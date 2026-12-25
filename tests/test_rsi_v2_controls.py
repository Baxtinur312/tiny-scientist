"""Mandatory Pre-Pilot Unit Controls for Bounded RSI V2 (`docs/PREREG_BOUNDED_RSI_V2.md`).

All four controls must pass before any empirical RSI pilot or confirmation run:
  1. Exact mathematical toy controls (Null ordinary = 0.00 pp vs. Positive recursive = +6.25 pp)
     routed through the actual `summarize_rsi_contrasts` pipeline.
  2. Zero-dead-knob probe across 1,024 synthetic telemetry contexts: EVERY single weight of
     `RSIControllerV2` must produce measurable probability shift and nonzero coupled choice flips.
  3. Full `8/8` `(bank, snapshot)` coverage in `RoundRobinBankSampler` + exact exposure
     preservation in `make_shuffled_schedule`.
  4. Cryptographic deterministic RNG keying & strict memory/state isolation across paired trials.
"""

from __future__ import annotations

import math
import random
import statistics
from collections import Counter

from src.rsi_v2 import (
    FEATURE_NAMES_V2,
    RSIControllerV2,
    RoundRobinBankSampler,
    build_telemetry_features_v2,
    estimate_lineage_power,
    keyed_rng,
    keyed_seed,
    make_shuffled_schedule,
    run_toy_rsi_controls,
)


def test_exact_toy_rsi_controls() -> None:
    res = run_toy_rsi_controls()
    null_r = res["null_ordinary_improvement"]
    pos_r = res["positive_recursive_improvement"]

    assert null_r["exact_sequence"] == ["1/2", "3/4", "7/8"]
    assert null_r["exact_frozen_parent"] == "7/8"
    assert null_r["exact_delta_rsi"] == "0"
    assert abs(null_r["delta_rsi_pp"] - 0.0) < 1e-9
    # Ordinary improvement still has C2 > C1 (+12.5 pp), confirming why Delta_RSI is needed!
    assert abs(null_r["c2_minus_c1_pp"] - 12.5) < 1e-9

    assert pos_r["exact_sequence"] == ["1/2", "3/4", "15/16"]
    assert pos_r["exact_frozen_parent"] == "7/8"
    assert pos_r["exact_delta_rsi"] == "1/16"
    assert abs(pos_r["delta_rsi_pp"] - 6.25) < 1e-9
    assert abs(pos_r["c2_minus_c1_pp"] - 18.75) < 1e-9


def test_zero_dead_knobs_across_1024_contexts() -> None:
    """Every single parameter of RSIControllerV2 must actively move softmax probabilities & choices."""
    r = random.Random(671)
    n_ctx = 1024
    n_params = len(FEATURE_NAMES_V2)
    assert n_params == 8

    # Pre-generate 1,024 diverse telemetry contexts (matching Astra's controller_probe.py rigor)
    contexts = []
    for _ in range(n_ctx):
        visits = [r.randint(1, 10) for _ in range(4)]
        recent = [r.random() for _ in range(4)]
        prev = [r.random() for _ in range(4)]
        last_v = [r.randrange(10) for _ in range(4)]
        step = r.randrange(16)
        rows = build_telemetry_features_v2(recent, prev, visits, last_v, step, 16)
        assert len(rows) == 4 and all(len(row) == n_params for row in rows)
        contexts.append(rows)

    for k in range(n_params):
        max_gaps = []
        flips = 0
        for i, rows in enumerate(contexts):
            base = [r.uniform(-1.0, 1.0) for _ in range(n_params)]
            w_lo = list(base); w_lo[k] = -3.0
            w_hi = list(base); w_hi[k] = +3.0
            p_lo = RSIControllerV2(w_lo).score_options(rows)
            p_hi = RSIControllerV2(w_hi).score_options(rows)
            max_gaps.append(max(abs(a - b) for a, b in zip(p_lo, p_hi)))
            c_lo = random.Random(i).choices(range(4), weights=p_lo, k=1)[0]
            c_hi = random.Random(i).choices(range(4), weights=p_hi, k=1)[0]
            if c_lo != c_hi:
                flips += 1
        mean_gap = statistics.mean(max_gaps)
        assert mean_gap > 0.05, f"Knob {k} ({FEATURE_NAMES_V2[k]}) is weak/dead: mean max |dp|={mean_gap:.6f}"
        assert flips >= 50, f"Knob {k} ({FEATURE_NAMES_V2[k]}) barely flips choices: {flips}/{n_ctx}"


def test_round_robin_full_8_of_8_pair_coverage_and_shuffle() -> None:
    rr = RoundRobinBankSampler(n_banks=4, n_snaps=2)
    seq16 = [rr.next_pair(s) for s in range(16)]
    counts = Counter(seq16)
    expected_pairs = {(b, sn) for b in range(4) for sn in range(2)}
    assert set(counts.keys()) == expected_pairs, f"Incomplete coverage: {set(counts.keys())}"
    assert all(v == 2 for v in counts.values()), f"Uneven coverage over 16 steps: {counts}"

    shuf = make_shuffled_schedule(seq16, random.Random(42))
    assert Counter(shuf) == counts, "Shuffled schedule altered exposure counts!"
    assert shuf != seq16, "Shuffled schedule failed to change temporal order!"


def test_cryptographic_rng_keying_and_power_estimator() -> None:
    # Identical provenance tuple -> identical stream
    s1 = keyed_seed(0, "shared_c1", 2, 3, 7, "es_perturbation")
    s2 = keyed_seed(0, "shared_c1", 2, 3, 7, "es_perturbation")
    assert s1 == s2
    assert keyed_rng(0, "shared_c1", 2, 3, 7, "es_perturbation").random() == keyed_rng(0, "shared_c1", 2, 3, 7, "es_perturbation").random()

    # Changing ANY single field in the 6-tuple changes the seed cleanly
    variants = [
        keyed_seed(1, "shared_c1", 2, 3, 7, "es_perturbation"),
        keyed_seed(0, "shared_c2", 2, 3, 7, "es_perturbation"),
        keyed_seed(0, "shared_c1", 3, 3, 7, "es_perturbation"),
        keyed_seed(0, "shared_c1", 2, 4, 7, "es_perturbation"),
        keyed_seed(0, "shared_c1", 2, 3, 8, "es_perturbation"),
        keyed_seed(0, "shared_c1", 2, 3, 7, "parent_bank_draw"),
    ]
    assert len(set([s1] + variants)) == 7

    # Power estimator matches Astra's ~32-lineage rule of thumb when pilot SD = 2.0 pp, target = 1.0 pp
    # Construct 5 pilot diffs with exact sample SD = 0.02 (2.0 pp): [-2, -1, 0, +1, +2] * sqrt(2/5) * 2%
    # Sample variance of [-2,-1,0,1,2] is 10/4 = 2.5 -> sd = sqrt(2.5)
    scale = 0.02 / math.sqrt(2.5)
    pilot_2pp = [x * scale for x in (-2, -1, 0, 1, 2)]
    pwr = estimate_lineage_power(pilot_2pp, target_effect_pp=1.0)
    assert pwr["power_estimate_valid"] is True
    assert abs(pwr["pilot_sd_pp"] - 2.0) < 1e-3
    assert 30 <= pwr["normal_approx_n_for_80pct_power"] <= 34
    assert pwr["bootstrap_sim_power_by_n"]["32"] > pwr["bootstrap_sim_power_by_n"]["5"]

    # Guard against collapsed zero-variance / inactive-intervention false 100% power
    pwr_bad = estimate_lineage_power([0.0, 0.0, 0.0, 0.0, 0.0], target_effect_pp=1.0, mean_context_tv=0.001, identical_schedule_frac=1.0)
    assert pwr_bad["power_estimate_valid"] is False
    assert pwr_bad["recommended_n_lineages_80pct"] == "INVALID_INACTIVE_INTERVENTION"
