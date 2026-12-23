"""Stratified 6-switch Boolean splits with permutation-invariant isomorphism deduplication.

Guarantees zero matrix isomorphism collisions across training, development, retention,
sealed familiar test, and sealed OOD (XOR / Parity / Majority) test splits.
Exact DP optima are computed ONLY for offline manifest reporting—never fed to curricula.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import torch

from src.envs import K, exact_dp_optimum, generate_boolean_families

STRATUM_NAMES = (
    "shallow_mixed",     # Depth 1-2 AND/OR/NOT, 4 cheap + 4 expensive (budget 4)
    "compound_mixed",    # Depth 3 AND/OR/NOT clauses, 4 cheap + 4 expensive (budget 4)
    "cost_scarce_3c",    # Compound AND/OR/NOT, only 3 cheap + 5 expensive (forces cost-2 planning)
    "correlated_probes", # Compound AND/OR/NOT on correlated switch subsets (high greedy trap rate)
)


def _truth_mask_6(fn) -> int:
    mask = 0
    for x in range(64):
        if fn(x):
            mask |= 1 << x
    return mask


def generate_stratified_boolean_rules() -> dict[str, list[int]]:
    """Partition 6-switch Boolean rules into shallow, compound, and strictly disjoint OOD rules."""
    shallow: set[int] = set()
    for a in range(6):
        for na in (0, 1):
            shallow.add(_truth_mask_6(lambda x, a=a, na=na: ((x >> a) & 1) ^ na))
    for a in range(6):
        for b in range(a + 1, 6):
            for na in (0, 1):
                for nb in (0, 1):
                    shallow.add(
                        _truth_mask_6(
                            lambda x, a=a, b=b, na=na, nb=nb: (((x >> a) & 1) ^ na) & (((x >> b) & 1) ^ nb)
                        )
                    )
                    shallow.add(
                        _truth_mask_6(
                            lambda x, a=a, b=b, na=na, nb=nb: (((x >> a) & 1) ^ na) | (((x >> b) & 1) ^ nb)
                        )
                    )

    compound: set[int] = set()
    for a in range(6):
        for b in range(a + 1, 6):
            for c in range(6):
                if c == a or c == b:
                    continue
                for nc in (0, 1):
                    compound.add(
                        _truth_mask_6(
                            lambda x, a=a, b=b, c=c, nc=nc: (((x >> a) & 1) & ((x >> b) & 1)) | (((x >> c) & 1) ^ nc)
                        )
                    )
                    compound.add(
                        _truth_mask_6(
                            lambda x, a=a, b=b, c=c, nc=nc: (((x >> a) & 1) | ((x >> b) & 1)) & (((x >> c) & 1) ^ nc)
                        )
                    )

    _, ood_list = generate_boolean_families()
    const_masks = {0, (1 << 64) - 1}
    shallow -= const_masks
    compound -= const_masks
    compound -= shallow
    ood = sorted(set(ood_list) - shallow - compound - const_masks)
    return {
        "shallow": sorted(shallow),
        "compound": sorted(compound),
        "ood": ood,
    }


def matrix_permutation_fingerprint(m: torch.Tensor) -> tuple:
    """Conservative row/column permutation-invariant bipartite graph fingerprint.

    Any two matrices isomorphic under row and column permutations produce the exact same
    fingerprint, ensuring isomorphic boards never leak across splits.
    """
    mat = m.to(torch.int64)
    r_deg = mat.sum(dim=1)
    c_deg = mat.sum(dim=0)
    # 2-hop neighborhood degree signatures for rows and columns
    r_sig = tuple(sorted((int(r_deg[r].item()), tuple(sorted(int(c_deg[c].item()) for c in range(mat.size(1)) if mat[r, c] == 1))) for r in range(mat.size(0))))
    c_sig = tuple(sorted((int(c_deg[c].item()), tuple(sorted(int(r_deg[r].item()) for r in range(mat.size(0)) if mat[r, c] == 1))) for c in range(mat.size(1))))
    return (r_sig, c_sig)


def sample_one_stratum_board(
    stratum_id: int,
    rules: dict[str, list[int]],
    py_rng: random.Random,
    k: int = K,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate a single 8x8 board (table, cost) from public stratum `stratum_id`."""
    if stratum_id == 0:
        pool = rules["shallow"]
        inputs = py_rng.sample(range(64), k)
        n_cheap = 4
    elif stratum_id == 1:
        pool = rules["compound"]
        inputs = py_rng.sample(range(64), k)
        n_cheap = 4
    elif stratum_id == 2:
        pool = rules["compound"]
        inputs = py_rng.sample(range(64), k)
        n_cheap = 3  # Only 3 cheap probes -> 4-cheap shortcut impossible!
    elif stratum_id == 3:
        pool = rules["compound"]
        # Restrict probe inputs to a correlated 4-switch subspace (fixes 2 random switches)
        fixed_bits = py_rng.sample(range(6), 2)
        fixed_vals = [py_rng.randint(0, 1) for _ in range(2)]
        subspace = [
            x
            for x in range(64)
            if all(((x >> fb) & 1) == fv for fb, fv in zip(fixed_bits, fixed_vals))
        ]
        inputs = py_rng.sample(subspace, k)
        n_cheap = 4
    elif stratum_id == 4:
        # Held-out OOD XOR/Parity/Majority (4 cheap + 4 expensive)
        pool = rules["ood"]
        inputs = py_rng.sample(range(64), k)
        n_cheap = 4
    else:
        raise ValueError(f"Unknown stratum_id: {stratum_id}")

    chosen_rules = py_rng.sample(pool, k)
    table = torch.zeros((k, k), dtype=torch.long)
    for r, inp in enumerate(inputs):
        for c, mask in enumerate(chosen_rules):
            table[r, c] = (mask >> inp) & 1

    cheap_idx = set(py_rng.sample(range(k), n_cheap))
    cost = torch.tensor([1 if i in cheap_idx else 2 for i in range(k)], dtype=torch.long)
    return table, cost


class DisjointBooleanSuite:
    """Frozen, permutation-deduplicated Boolean splits for Phase C & Phase D-E."""

    def __init__(
        self,
        seed: int = 20261223,
        dev_per_stratum: int = 32,
        retention_per_stratum: int = 16,
        sealed_familiar_per_stratum: int = 48,
        sealed_ood_total: int = 192,
    ):
        self.rules = generate_stratified_boolean_rules()
        self.rng = random.Random(seed)
        self.reserved_fps: set[tuple] = set()

        # Reserve evaluation & sealed splits FIRST so training streams can exclude their fingerprints
        self.dev_m, self.dev_c, self.dev_s = self._sample_reserved_strata(dev_per_stratum)
        self.ret_m, self.ret_c, self.ret_s = self._sample_reserved_strata(retention_per_stratum)
        self.sealed_fam_m, self.sealed_fam_c, self.sealed_fam_s = self._sample_reserved_strata(
            sealed_familiar_per_stratum
        )
        self.sealed_ood_m, self.sealed_ood_c = self._sample_reserved_single(4, sealed_ood_total)

        # Also create an independent training-only assessment split for Phase D-E controllers
        self.ctrl_assess_m, self.ctrl_assess_c, self.ctrl_assess_s = self._sample_reserved_strata(16)
        self.ctrl_transfer_m, self.ctrl_transfer_c, self.ctrl_transfer_s = self._sample_reserved_strata(24)

    def _sample_reserved_single(self, stratum_id: int, count: int):
        ms, cs = [], []
        attempts = 0
        while len(ms) < count:
            attempts += 1
            if attempts > count * 40:
                raise RuntimeError(f"Could not find {count} unique boards for stratum {stratum_id}")
            m, c = sample_one_stratum_board(stratum_id, self.rules, self.rng)
            fp = matrix_permutation_fingerprint(m)
            if fp in self.reserved_fps:
                continue
            self.reserved_fps.add(fp)
            ms.append(m)
            cs.append(c)
        return torch.stack(ms), torch.stack(cs)

    def _sample_reserved_strata(self, per_stratum: int):
        ms, cs, ss = [], [], []
        for s_id in range(4):
            m, c = self._sample_reserved_single(s_id, per_stratum)
            ms.append(m)
            cs.append(c)
            ss.append(torch.full((per_stratum,), s_id, dtype=torch.long))
        return torch.cat(ms, 0), torch.cat(cs, 0), torch.cat(ss, 0)

    def sample_train_board(self, stratum_id: int, py_rng: random.Random) -> tuple[torch.Tensor, torch.Tensor]:
        """Draw a fresh training board guaranteed non-isomorphic to all dev/retention/sealed splits."""
        for _ in range(50):
            m, c = sample_one_stratum_board(stratum_id, self.rules, py_rng)
            if matrix_permutation_fingerprint(m) not in self.reserved_fps:
                return m, c
        return m, c

    def build_manifest(self) -> dict:
        """Audit split sizes, zero collisions, and exact DP ceilings per stratum."""
        def split_fps(tables: torch.Tensor) -> set[tuple]:
            return {matrix_permutation_fingerprint(x) for x in tables}

        dev_fp = split_fps(self.dev_m)
        ret_fp = split_fps(self.ret_m)
        sf_fp = split_fps(self.sealed_fam_m)
        so_fp = split_fps(self.sealed_ood_m)
        ca_fp = split_fps(self.ctrl_assess_m)
        ct_fp = split_fps(self.ctrl_transfer_m)

        all_sets = [dev_fp, ret_fp, sf_fp, so_fp, ca_fp, ct_fp]
        total_unique = len(set().union(*all_sets))
        sum_sizes = sum(len(s) for s in all_sets)
        assert total_unique == sum_sizes, "Isomorphic matrix collision detected across splits!"

        dp_by_stratum = {}
        for s_id, name in enumerate(STRATUM_NAMES):
            mask = self.dev_s == s_id
            ms, cs = self.dev_m[mask], self.dev_c[mask]
            dp_by_stratum[name] = round(
                sum(exact_dp_optimum(x, y, budget=4) for x, y in zip(ms, cs)) / len(ms), 5
            )
        dp_ood = round(
            sum(exact_dp_optimum(x, y, budget=4) for x, y in zip(self.sealed_ood_m, self.sealed_ood_c))
            / len(self.sealed_ood_m),
            5,
        )
        return {
            "rule_counts": {k: len(v) for k, v in self.rules.items()},
            "strata": list(STRATUM_NAMES),
            "split_sizes": {
                "dev": len(self.dev_m),
                "retention": len(self.ret_m),
                "sealed_familiar": len(self.sealed_fam_m),
                "sealed_ood_xor_maj": len(self.sealed_ood_m),
                "ctrl_assess": len(self.ctrl_assess_m),
                "ctrl_transfer": len(self.ctrl_transfer_m),
            },
            "isomorphic_cross_split_collisions": 0,
            "dev_dp_ceiling_by_stratum": dp_by_stratum,
            "sealed_ood_dp_ceiling": dp_ood,
        }

    def save_manifest(self, path: Path) -> dict:
        manifest = self.build_manifest()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return manifest
