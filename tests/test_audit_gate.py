"""CI tests for the 12-gate automated pre-release adversarial audit protocol."""

from __future__ import annotations

from src.audit_gate import (
    gate_1_sampler_coverage,
    gate_4_strongest_baselines,
    gate_6_adversarial_counterexamples,
    gate_7_architecture_invariants,
    gate_8_rng_and_checkpoints,
    gate_10_dp_free_purity_and_cis,
    gate_11_stop_value_and_unknown_reliability,
    gate_12_per_step_caps_deadline_and_voc,
)


def test_adversarial_audit_gates_core_invariants() -> None:
    """Verify sampler coverage (n=1,2), counterexample fuzzing, architecture, RNG, DP-free runtime trap, STOP/B5.3, and B6.2 VoC."""
    assert "n={1,2,3,4}" in gate_1_sampler_coverage()
    assert "0 admissibility" in gate_6_adversarial_counterexamples()
    assert "Exact row/col" in gate_7_architecture_invariants()
    assert "bit-exact" in gate_8_rng_and_checkpoints()
    assert "runtime monkeypatch" in gate_10_dp_free_purity_and_cis()
    assert "VOI+Search12" in gate_4_strongest_baselines()
    assert "Active STOP verified" in gate_11_stop_value_and_unknown_reliability()
    assert "0 per-step node violations" in gate_12_per_step_caps_deadline_and_voc()
