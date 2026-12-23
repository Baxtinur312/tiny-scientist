"""Unit tests for Phase C disjoint Boolean splits, forgetting tracker, and Phase D-E RSI controller."""

from __future__ import annotations

import random

import torch

from src.splits import DisjointBooleanSuite, matrix_permutation_fingerprint
from src.train_curriculum import FailureArchive, LearningProgressChallenger
from src.train_rsi import ControllerParams, build_telemetry_features, paired_bootstrap_ci


def test_disjoint_boolean_splits_zero_isomorphic_collisions() -> None:
    suite = DisjointBooleanSuite(
        seed=999,
        dev_per_stratum=8,
        retention_per_stratum=4,
        sealed_familiar_per_stratum=8,
        sealed_ood_total=16,
    )
    manifest = suite.build_manifest()
    assert manifest["isomorphic_cross_split_collisions"] == 0
    assert manifest["split_sizes"]["dev"] == 32
    assert manifest["split_sizes"]["sealed_ood_xor_maj"] == 16

    # Verify fingerprint invariance under arbitrary row & column permutations
    m = suite.dev_m[0]
    r = torch.randperm(8)
    c = torch.randperm(8)
    assert matrix_permutation_fingerprint(m) == matrix_permutation_fingerprint(m[r][:, c])

    # Verify fresh training samples exclude reserved fingerprints
    py_rng = random.Random(123)
    for s_id in range(4):
        mt, ct = suite.sample_train_board(s_id, py_rng)
        assert matrix_permutation_fingerprint(mt) not in suite.reserved_fps
        expected_cheap = 3 if s_id == 2 else 4
        assert int((ct == 1).sum().item()) == expected_cheap


def test_archive_and_challenger_weights() -> None:
    py_rng = random.Random(7)
    arch = FailureArchive(max_size=10)
    for i in range(15):
        m = torch.zeros((8, 8), dtype=torch.long)
        c = torch.ones(8, dtype=torch.long)
        arch.add(m, c, stratum=i % 4, fail_rate=0.1 * (i % 5), step=i, py_rng=py_rng)
    assert len(arch) == 10
    draws = arch.sample(4, step=20, prioritized=True, py_rng=py_rng)
    assert len(draws) == 4

    chal = LearningProgressChallenger(n_strata=4, window=4)
    for _ in range(4):
        chal.record(0, 0.4)
        chal.record(1, 0.8)
    for _ in range(4):
        chal.record(0, 0.7)  # +0.3 positive progress
        chal.record(1, 0.8)  # 0.0 progress
    w = chal.refresh()
    assert abs(sum(w) - 1.0) < 1e-6
    assert w[0] > w[1], "Stratum with positive learning progress should receive higher weight"


def test_controller_symmetry_and_bootstrap_ci() -> None:
    c = ControllerParams.neutral()
    feats = build_telemetry_features([0.5] * 4, [0.5] * 4, [1] * 4, [1] * 4, step=1, total_steps=4)
    probs = c.score_options(feats)
    assert all(abs(p - 0.25) < 1e-9 for p in probs)
    rp = c.replay_prob([0.5, 0.5, 0.5, 0.5])
    assert 0.0 < rp < 0.55

    mean, lo, hi = paired_bootstrap_ci([0.02, 0.03, 0.025, 0.035])
    assert lo > 0.0 and lo <= mean <= hi
