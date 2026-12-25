"""Independent manifest-driven numerical, CI, per-seed, DP-bound, and board-digest verifier.

Rebuilds every published mean, per-seed mean, paired board-only 95% bootstrap CI,
crossed two-way (seed x board) 95% bootstrap CI, DP upper-bound invariant, and
regenerated board SHA-256 fingerprint across Phases B4-B5, B5.3 (dev64, confirm128,
and pre-registered 8-seed rep256), and B6.2 VoC.

Usage:
    python3 -m src.verify_paired_results
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import re
import statistics
import sys
from functools import lru_cache
from pathlib import Path

import torch

from src.noisy_envs import sample_noisy_boards
from src.unknown_noise import sample_unknown_noise_boards

ROOT = Path(__file__).resolve().parent.parent
CI_RE = re.compile(r"^\[([+-]?\d+\.\d{2}), ([+-]?\d+\.\d{2})\]$")


def _require(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


@lru_cache(maxsize=None)
def _board_boot_indices(n: int, n_boot: int = 2000, seed: int = 777) -> tuple[tuple[int, ...], ...]:
    rng = random.Random(seed)
    return tuple(tuple(rng.randrange(n) for _ in range(n)) for _ in range(n_boot))


def crossed_seed_board_bootstrap_ci(
    per_seed_scores: list[list[float]],
    baseline_scores: list[float],
    n_boot: int = 2000,
    seed: int = 777,
) -> tuple[float, float, float]:
    """Two-way crossed bootstrap resampling BOTH seed identities and board indices (in fraction units)."""
    k_seeds = len(per_seed_scores)
    n_boards = len(baseline_scores)
    _require(k_seeds >= 2 and n_boards >= 2, "Need >=2 seeds and >=2 boards for crossed bootstrap")
    diffs = [[per_seed_scores[s][i] - baseline_scores[i] for i in range(n_boards)] for s in range(k_seeds)]
    point = sum(sum(row) for row in diffs) / (k_seeds * n_boards)
    rng = random.Random(seed)
    samples: list[float] = []
    for _ in range(n_boot):
        s_draw = [rng.randrange(k_seeds) for _ in range(k_seeds)]
        b_draw = [rng.randrange(n_boards) for _ in range(n_boards)]
        tot = 0.0
        for s in s_draw:
            row = diffs[s]
            for b in b_draw:
                tot += row[b]
        samples.append(tot / (k_seeds * n_boards))
    samples.sort()
    lo = samples[int(0.025 * n_boot)]
    hi = samples[min(n_boot - 1, int(0.975 * n_boot))]
    return point, lo, hi


def _read_csv(path: Path) -> list[dict[str, str]]:
    _require(path.exists(), f"Missing CSV: {path}")
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _check_series(
    values: list[float],
    n: int,
    expected_mean: str | float,
    ctx: str,
    stats: dict[str, int],
    tol: float = 5.51e-6,
    allow_negative: bool = False,
) -> None:
    _require(len(values) == n, f"{ctx}: expected length {n}, got {len(values)}")
    for v in values:
        _require(math.isfinite(v), f"{ctx}: non-finite value {v}")
        if allow_negative:
            _require(-1.0 <= v <= 1.0 + 1e-9, f"{ctx}: out-of-range value {v}")
        else:
            _require(0.0 <= v <= 1.0 + 1e-9, f"{ctx}: out-of-range value {v}")
    mean_v = statistics.mean(values)
    exp_v = float(expected_mean)
    _require(
        abs(mean_v - exp_v) <= tol,
        f"{ctx}: mean inconsistent with board scores ({mean_v:.7f} vs {exp_v:.7f})",
    )
    stats["means"] += 1


def _check_ci_pp(
    arm: list[float],
    baseline: list[float],
    observed: str,
    ctx: str,
    stats: dict[str, int],
    tol_pp: float = 0.00511,
) -> None:
    m = CI_RE.fullmatch(observed.strip())
    _require(m is not None, f"{ctx}: malformed CI string {observed!r}")
    lo_obs, hi_obs = float(m.group(1)), float(m.group(2))
    _require(lo_obs <= hi_obs, f"{ctx}: reversed CI bounds {observed!r}")
    _require(len(arm) == len(baseline), f"{ctx}: mismatched array lengths")
    n = len(arm)
    deltas_pp = [100.0 * (a - b) for a, b in zip(arm, baseline)]
    samples = sorted(sum(deltas_pp[i] for i in draw) / n for draw in _board_boot_indices(n))
    lo_est, hi_est = samples[50], samples[1950]
    _require(
        abs(lo_est - lo_obs) <= tol_pp and abs(hi_est - hi_obs) <= tol_pp,
        f"{ctx}: CI inconsistent with board differences: [{lo_est:+.5f}, {hi_est:+.5f}] vs {observed}",
    )
    stats["intervals"] += 1


def _check_crossed_ci_pp(
    per_seed_scores: list[list[float]],
    baseline: list[float],
    observed: str,
    ctx: str,
    stats: dict[str, int],
    tol_pp: float = 0.00511,
) -> None:
    m = CI_RE.fullmatch(observed.strip())
    _require(m is not None, f"{ctx}: malformed crossed CI string {observed!r}")
    lo_obs, hi_obs = float(m.group(1)), float(m.group(2))
    _require(lo_obs <= hi_obs, f"{ctx}: reversed crossed CI bounds {observed!r}")
    _, lo_est, hi_est = crossed_seed_board_bootstrap_ci(per_seed_scores, baseline)
    _require(
        abs(lo_est * 100.0 - lo_obs) <= tol_pp and abs(hi_est * 100.0 - hi_obs) <= tol_pp,
        f"{ctx}: crossed CI inconsistent: [{lo_est*100:+.5f}, {hi_est*100:+.5f}] vs {observed}",
    )
    stats["crossed_intervals"] += 1


def _check_per_seed_consistency(
    per_seed_map: dict[str, list[float]],
    board_mean: list[float],
    expected_seeds: list[int],
    ctx: str,
    stats: dict[str, int],
) -> None:
    expected_keys = {str(s) for s in expected_seeds}
    _require(set(per_seed_map.keys()) == expected_keys, f"{ctx}: seed keys {set(per_seed_map.keys())} != {expected_keys}")
    n = len(board_mean)
    ordered = [per_seed_map[str(s)] for s in expected_seeds]
    for s, arr in zip(expected_seeds, ordered):
        _require(len(arr) == n, f"{ctx} seed {s}: length {len(arr)} != {n}")
    for i in range(n):
        m_i = statistics.mean(arr[i] for arr in ordered)
        _require(abs(m_i - board_mean[i]) <= 1e-6, f"{ctx} board {i}: per-seed mean {m_i} != {board_mean[i]}")
    stats["per_seed_arrays"] += len(expected_seeds)


def _digest_noisy(n: int, size: int, seed: int, noise_regime: str, cost_regime: str) -> str:
    m, c, e = sample_noisy_boards(n, size, size, torch.Generator().manual_seed(seed), noise_regime, cost_regime)
    payload = json.dumps([m.tolist(), c.tolist(), [[round(x, 6) for x in row] for row in e.tolist()]]).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _digest_unknown(n: int, size: int, seed: int, cost_regime: str, k_cal: int) -> str:
    m, c, _, _, a, b = sample_unknown_noise_boards(
        n, size, size, torch.Generator().manual_seed(seed), cost_regime=cost_regime, k_cal=k_cal
    )
    payload = json.dumps([m.tolist(), c.tolist(), a.tolist(), b.tolist()], separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def verify_manifest_disjointness(manifest: dict, stats: dict[str, int]) -> None:
    """Verify every evaluation/confirmation/replication seed against external reviewed seeds."""
    ext_seeds: set[int] = set()
    for seeds in manifest.get("external_reviewed_do_not_reuse", {}).values():
        ext_seeds.update(int(s) for s in seeds)

    seen_by_group: dict[str, set[int]] = {}
    for split_name, spec in manifest["splits"].items():
        if "suites" in spec:
            s_set = {int(cfg["seed"]) for cfg in spec["suites"].values()}
            _require(len(s_set) == len(spec["suites"]), f"Duplicate seeds inside split {split_name}")
            _require(s_set.isdisjoint(ext_seeds), f"Split {split_name} overlaps external reviewed seeds: {s_set & ext_seeds}")
            seen_by_group[split_name] = s_set
        elif "regimes" in spec:
            s_set = {int(cfg["seed"]) for cfg in spec["regimes"].values()}
            _require(s_set.isdisjoint(ext_seeds), f"Diagnostics {split_name} overlaps external reviewed seeds")
            seen_by_group[split_name] = s_set

    # Disjointness across distinct unknown-noise & correlated-bank splits
    for group_list in (
        ["phase_b5_3_unknown_dev64", "phase_b5_3_unknown_confirm128", "phase_b5_3_prereg_8x8_cold_rep256"],
        [
            "phase_b5_4_corr_dev64",
            "phase_b5_4_corr_confirm128",
            "phase_b5_4_corr_confirm128_v2",
            "phase_b5_4_corr_confirm128_v3",
        ],
    ):
        for i in range(len(group_list)):
            for j in range(i + 1, len(group_list)):
                g1, g2 = group_list[i], group_list[j]
                if g1 in seen_by_group and g2 in seen_by_group:
                    overlap = seen_by_group[g1] & seen_by_group[g2]
                    _require(not overlap, f"Overlap between {g1} and {g2}: {overlap}")
    stats["manifest_checks"] += 1


def verify_b4_b5(root: Path, manifest: dict, stats: dict[str, int]) -> None:
    spec = manifest["splits"]["phase_b4_b5"]
    csv_path = root / spec["csv"]
    raw_path = root / spec["raw_json"]
    _require(raw_path.exists(), f"Missing Phase B4-B5 per-board JSON: {raw_path}")
    rows = _read_csv(csv_path)
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    suites = spec["suites"]
    _require(set(suites) == set(raw) == {r["suite"] for r in rows} and len(rows) == len(suites), "B5 suite mismatch")

    classical_cols = [
        "exact_ig",
        "exact_voi",
        "exact_ig_search_n12",
        "exact_voi_search_n12",
        "exact_dp",
    ]
    neural_cols = [
        ("learned_ig", "learned_ig_ret"),
        ("learned_voi_search_n12", "learned_voi_search_n12_ret"),
        ("dp_free", "dp_free_ret"),
        ("distilled", "distilled_ret"),
        ("dp_free_search_n12", "dp_free_search_n12_ret"),
        ("dp_free_vleaf_search_n12", "dp_free_vleaf_search_n12_ret"),
        ("hybrid_neural_voi_search_n12", "hybrid_neural_voi_search_n12_ret"),
    ]
    seeds = list(spec["seeds_trained"])

    for row in rows:
        sname = row["suite"]
        cfg = suites[sname]
        r = raw[sname]
        n = int(cfg["n_boards"])
        _require((int(row["n_boards"]), int(row["exact_dp_n_boards"]), r["n_boards"], r["seed"]) == (n, n, n, cfg["seed"]), sname)
        gen_dig = _digest_noisy(n, int(cfg["size"]), int(cfg["seed"]), cfg["noise_regime"], cfg["cost_regime"])
        _require(gen_dig == cfg["boards_sha256"] == r["boards_sha256"], f"B5 digest mismatch on {sname}")
        stats["digests"] += 1

        allow_neg = float(cfg["lambda"]) > 0.0
        dp_arr = r["exact_dp"]
        for key in classical_cols:
            _check_series(r[key], n, row[f"{key}_ret"], f"B5:{sname}:{key}", stats, allow_negative=allow_neg)
            if key != "exact_dp":
                _require(all(v <= dp + 1.1e-6 for v, dp in zip(r[key], dp_arr)), f"B5:{sname}:{key} exceeds Exact DP")

        for key, csv_col in neural_cols:
            _check_series(r[key], n, row[csv_col], f"B5:{sname}:{key}", stats, allow_negative=allow_neg)
            _require(all(v <= dp + 1.1e-6 for v, dp in zip(r[key], dp_arr)), f"B5:{sname}:{key} exceeds Exact DP")
            if "per_seed" in r and key in r["per_seed"]:
                _check_per_seed_consistency(r["per_seed"][key], r[key], seeds, f"B5:{sname}:{key}", stats)

        _check_ci_pp(r["dp_free"], r["exact_ig"], row["ci95_dpfree_vs_ig_pp"], f"B5:{sname}:dpf_vs_ig", stats)
        _check_ci_pp(r["dp_free_search_n12"], r["exact_voi_search_n12"], row["ci95_dpfree_srch_vs_voi_srch_pp"], f"B5:{sname}:dpfs_vs_vois", stats)
        _check_ci_pp(r["hybrid_neural_voi_search_n12"], r["exact_voi_search_n12"], row["ci95_hybrid_vs_voi_srch_pp"], f"B5:{sname}:hyb_vs_vois", stats)
        _check_ci_pp(r["dp_free_vleaf_search_n12"], r["dp_free_search_n12"], row["ci95_vleaf_vs_voi_leaf_pp"], f"B5:{sname}:vl_vs_dpfs", stats)


def verify_b5_3_splits(root: Path, manifest: dict, stats: dict[str, int]) -> None:
    all_keys = (
        "naive_fixed_eps_voi",
        "naive_fixed_eps_srch12",
        "exact_marg_voi",
        "exact_marg_srch12",
        "exact_marg_split_ent_srch12",
        "exact_marg_wide_srch12",
        "exact_scalar_trust_srch12",
        "dp_free_blind_0search",
        "hybrid_blind_probed_srch12",
        "hybrid_blind_marg_srch12",
        "exact_unknown_dp",
    )
    neural_keys = ("dp_free_blind_0search", "hybrid_blind_probed_srch12", "hybrid_blind_marg_srch12")

    for split_key in ("phase_b5_3_unknown_dev64", "phase_b5_3_unknown_confirm128"):
        spec = manifest["splits"][split_key]
        rows = _read_csv(root / spec["csv"])
        raw = json.loads((root / spec["raw_json"]).read_text(encoding="utf-8"))
        suites = spec["suites"]
        seeds = list(spec["seeds_trained"])
        _require(set(suites) == set(raw) == {r["suite"] for r in rows} and len(rows) == len(suites), split_key)

        for row in rows:
            sname = row["suite"]
            cfg = suites[sname]
            r = raw[sname]
            n = int(cfg["n_boards"])
            _require(
                (int(row["n_boards"]), int(row["exact_dp_n_boards"]), r["n_boards"], r["seed"])
                == (n, n, n, int(cfg["seed"])),
                f"{split_key}:{sname} metadata mismatch",
            )
            _require(
                (int(row["budget"]), int(row["k_cal"]), row["cost_regime"], row["size"])
                == (int(cfg["budget"]), int(cfg["k_cal"]), cfg["cost_regime"], f"{cfg['size']}x{cfg['size']}"),
                f"{split_key}:{sname} env config mismatch",
            )
            gen_dig = _digest_unknown(n, int(cfg["size"]), int(cfg["seed"]), cfg["cost_regime"], int(cfg["k_cal"]))
            _require(gen_dig == cfg["boards_sha256"] == row["boards_sha256"] == r["boards_sha256"], f"{split_key}:{sname} digest mismatch")
            stats["digests"] += 1

            dp_arr = r["exact_unknown_dp"]
            for key in all_keys:
                _require(key in r, f"{split_key}:{sname} missing raw comparator array '{key}'")
                _check_series(r[key], n, row[f"{key}_ret"], f"{split_key}:{sname}:{key}", stats)
                if key != "exact_unknown_dp":
                    _require(all(v <= dp + 1.1e-6 for v, dp in zip(r[key], dp_arr)), f"{split_key}:{sname}:{key} exceeds Exact DP")

            _require("per_seed" in r, f"{split_key}:{sname} missing per_seed arrays")
            for nkey in neural_keys:
                _check_per_seed_consistency(r["per_seed"][nkey], r[nkey], seeds, f"{split_key}:{sname}:{nkey}", stats)
            for s in seeds:
                _check_series(
                    r["per_seed"]["hybrid_blind_marg_srch12"][str(s)],
                    n,
                    row[f"hybrid_blind_marg_srch12_s{s}"],
                    f"{split_key}:{sname}:hyb_s{s}",
                    stats,
                )

            _check_ci_pp(r["dp_free_blind_0search"], r["naive_fixed_eps_voi"], row["ci95_blind0_vs_naive0_pp"], f"{split_key}:{sname}:b0_vs_n0", stats)
            _check_ci_pp(r["dp_free_blind_0search"], r["naive_fixed_eps_srch12"], row["ci95_blind0_vs_naive12_pp"], f"{split_key}:{sname}:b0_vs_n12", stats)
            _check_ci_pp(r["hybrid_blind_probed_srch12"], r["naive_fixed_eps_srch12"], row["ci95_hyb_probed_vs_naive12_pp"], f"{split_key}:{sname}:hp_vs_n12", stats)
            _check_ci_pp(r["hybrid_blind_marg_srch12"], r["exact_marg_srch12"], row["ci95_hyb_marg_vs_exact_marg12_pp"], f"{split_key}:{sname}:hm_vs_m12", stats)
            _check_ci_pp(r["hybrid_blind_marg_srch12"], r["exact_marg_split_ent_srch12"], row["ci95_hyb_marg_vs_split_ent12_pp"], f"{split_key}:{sname}:hm_vs_s12", stats)
            _check_ci_pp(r["hybrid_blind_marg_srch12"], r["exact_marg_wide_srch12"], row["ci95_hyb_marg_vs_wide12_pp"], f"{split_key}:{sname}:hm_vs_w12", stats)


def verify_b5_3_prereg_rep256(root: Path, manifest: dict, stats: dict[str, int]) -> None:
    spec = manifest["splits"]["phase_b5_3_prereg_8x8_cold_rep256"]
    csv_path = root / spec["csv"]
    raw_path = root / spec["raw_json"]
    per_seed_csv = root / "results" / "phase_b5_3_unknown" / "rep_8x8_cold_256_per_seed.csv"
    _require(csv_path.exists() and raw_path.exists() and per_seed_csv.exists(), "Missing pre-registered rep256 artifacts")

    rows = _read_csv(csv_path)
    ps_rows = _read_csv(per_seed_csv)
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    cfg = spec["suites"]["8x8_cold_b4_rep256"]
    n = int(cfg["n_boards"])
    gen_dig = _digest_unknown(n, int(cfg["size"]), int(cfg["seed"]), cfg["cost_regime"], int(cfg["k_cal"]))
    _require(gen_dig == cfg["boards_sha256"] == raw["boards_sha256"], "rep256 board digest mismatch")
    stats["digests"] += 1

    dp_arr = raw["exact_unknown_dp"]
    wide_arr = raw["exact_marg_wide_srch12"]
    all_seeds = list(spec["all_seeds"])
    exp_seeds = list(spec["exploratory_seeds"])
    new_seeds = list(spec["prereg_new_seeds"])

    row_map = {(r["cohort"], r["method"]): r for r in rows}
    _require(len(row_map) == len(rows), "Duplicate (cohort, method) rows in rep_8x8_cold_256.csv")

    classical_methods = (
        "simple_fixed_4cheap",
        "naive_fixed_eps_voi",
        "naive_fixed_eps_srch12",
        "exact_marg_voi",
        "exact_marg_srch12",
        "exact_marg_split_ent_srch12",
        "exact_marg_wide_srch12",
        "exact_scalar_trust_srch12",
        "exact_unknown_dp",
    )
    for mname in classical_methods:
        r = row_map[("classical", mname)]
        _require(r["boards_sha256"] == gen_dig and int(r["n_boards"]) == n, f"rep256:{mname} metadata mismatch")
        _check_series(raw[mname], n, r["expected_return"], f"rep256:classical:{mname}", stats)
        if mname != "exact_unknown_dp":
            _require(all(v <= dp + 1.1e-6 for v, dp in zip(raw[mname], dp_arr)), f"rep256:{mname} exceeds Exact DP")
        _require(
            abs((statistics.mean(raw[mname]) - statistics.mean(wide_arr)) * 100.0 - float(r["delta_vs_wide_pp"])) <= 0.0051,
            f"rep256:classical:{mname} delta_vs_wide_pp mismatch",
        )
        _check_ci_pp(raw[mname], wide_arr, r["ci95_board_vs_wide_pp"], f"rep256:{mname}:vs_wide", stats)

    neural_methods = ("dp_free_blind_0search", "hybrid_blind_probed_srch12", "hybrid_blind_marg_srch12")
    cohorts = [
        ("exploratory_3seeds", exp_seeds),
        ("prereg_new_5seeds", new_seeds),
        ("all_8seeds", all_seeds),
    ]
    for cname, cseeds in cohorts:
        for mname in neural_methods:
            r = row_map[(cname, mname)]
            _require(r["boards_sha256"] == gen_dig and int(r["n_boards"]) == n and int(r["n_seeds"]) == len(cseeds), f"rep256:{cname}:{mname}")
            ps_list = [raw["per_seed"][mname][str(s)] for s in cseeds]
            b_means = [statistics.mean(ps_list[k][i] for k in range(len(cseeds))) for i in range(n)]
            _check_series(b_means, n, r["expected_return"], f"rep256:{cname}:{mname}", stats)
            _require(all(v <= dp + 1.1e-6 for v, dp in zip(b_means, dp_arr)), f"rep256:{cname}:{mname} exceeds DP")
            _require(
                abs((statistics.mean(b_means) - statistics.mean(wide_arr)) * 100.0 - float(r["delta_vs_wide_pp"])) <= 0.0051,
                f"rep256:{cname}:{mname} delta_vs_wide_pp mismatch",
            )
            _check_ci_pp(b_means, wide_arr, r["ci95_board_vs_wide_pp"], f"rep256:{cname}:{mname}:board_vs_wide", stats)
            _check_crossed_ci_pp(ps_list, wide_arr, r["ci95_crossed_seed_board_vs_wide_pp"], f"rep256:{cname}:{mname}:crossed_vs_wide", stats)

    # Verify per-seed table for all 8 seeds
    _require(len(ps_rows) == len(all_seeds), f"Expected {len(all_seeds)} rows in rep_8x8_cold_256_per_seed.csv")
    for prow in ps_rows:
        s = int(prow["seed"])
        _require(s in all_seeds and prow["boards_sha256"] == gen_dig, f"Unexpected seed {s}")
        for mname in neural_methods:
            arr = raw["per_seed"][mname][str(s)]
            _check_series(arr, n, prow[f"{mname}_ret"], f"rep256:seed{s}:{mname}", stats)
            _require(all(v <= dp + 1.1e-6 for v, dp in zip(arr, dp_arr)), f"rep256:seed{s}:{mname} exceeds DP")
        _require(
            abs((statistics.mean(raw["per_seed"]["hybrid_blind_marg_srch12"][str(s)]) - statistics.mean(wide_arr)) * 100.0 - float(prow["delta_vs_wide_pp"])) <= 0.0051,
            f"rep256:seed{s} delta_vs_wide_pp mismatch",
        )
        _check_ci_pp(
            raw["per_seed"]["hybrid_blind_marg_srch12"][str(s)],
            wide_arr,
            prow["ci95_hyb_marg_vs_wide_pp"],
            f"rep256:seed{s}:vs_wide",
            stats,
        )


def verify_b6_2_voc(root: Path, manifest: dict, stats: dict[str, int]) -> None:
    spec = manifest["splits"]["phase_b6_2_voc"]
    rows = _read_csv(root / spec["csv"])
    raw = json.loads((root / spec["raw_json"]).read_text(encoding="utf-8"))
    _require(len(rows) == len({(r["suite"], r["policy"]) for r in rows}) == 32, "Missing or duplicate VoC policies")
    for sname, cfg in spec["suites"].items():
        s = raw[sname]
        rr = [r for r in rows if r["suite"] == sname]
        _require(len(rr) == 16 and {r["policy"] for r in rr} == set(s["board_scores"]), f"VoC suite {sname} mismatch")
        gen_dig = _digest_noisy(int(cfg["n_boards"]), int(cfg["size"]), int(cfg["seed"]), cfg["noise_regime"], cfg["cost_regime"])
        _require(gen_dig == cfg["boards_sha256"] == rr[0]["boards_sha256"] == s["boards_sha256"], f"VoC digest mismatch {sname}")
        stats["digests"] += 1
        scores = s["board_scores"]
        for row in rr:
            pol = row["policy"]
            _require(row["boards_sha256"] == gen_dig and int(row["n_boards"]) == 64, f"VoC {pol} metadata")
            _check_series(scores[pol], 64, row["expected_return"], f"VoC:{sname}:{pol}", stats)
            for k in (1, 2, 3):
                _check_ci_pp(scores[pol], scores[f"uniform_n{k}"], row[f"ci95_vs_uniform_n{k}_pp"], f"VoC:{sname}:{pol}:vs_n{k}", stats)


def _check_seed_t_ci_pp(
    per_seed_scores: list[list[float]],
    baseline: list[float],
    observed: str,
    ctx: str,
    stats: dict[str, int],
    tol_pp: float = 0.00511,
) -> None:
    from src.corr_unknown import seed_level_paired_t_ci

    m = CI_RE.fullmatch(observed.strip())
    _require(m is not None, f"{ctx}: malformed seed-t CI string {observed!r}")
    lo_obs, hi_obs = float(m.group(1)), float(m.group(2))
    _require(lo_obs <= hi_obs, f"{ctx}: reversed seed-t CI bounds {observed!r}")
    _, lo_est, hi_est = seed_level_paired_t_ci(per_seed_scores, baseline)
    _require(
        abs(lo_est * 100.0 - lo_obs) <= tol_pp and abs(hi_est * 100.0 - hi_obs) <= tol_pp,
        f"{ctx}: seed-t CI inconsistent: [{lo_est*100:+.5f}, {hi_est*100:+.5f}] vs {observed}",
    )
    stats["seed_t_intervals"] += 1


def verify_b5_4_correlated(root: Path, manifest: dict, stats: dict[str, int]) -> None:
    from src.corr_unknown import _corr_boards_digest, sample_corr_bank_boards

    all_keys = (
        "naive_fixed_eps_voi_eig_srch12",
        "indep_marg_voi_eig_srch12",
        "indep_marg_wide_voi_eig_srch12",
        "bankgrid_0search",
        "bankgrid_voi_eig_srch12",
        "bankgrid_dp",
        "dp_free_corr_0search",
        "learned_belief_1step",
        "oracle_prior_corr_voi_eig_srch12",
        "exact_joint_corr_dp",
    )
    conf_raw_cache = None
    for split_key in ("phase_b5_4_corr_dev64", "phase_b5_4_corr_confirm128"):
        spec = manifest["splits"][split_key]
        rows = _read_csv(root / spec["csv"])
        raw = json.loads((root / spec["raw_json"]).read_text(encoding="utf-8"))
        if split_key == "phase_b5_4_corr_confirm128":
            conf_raw_cache = raw
        suites = spec["suites"]
        seeds = list(spec["seeds_trained"])
        _require(set(suites) == set(raw) == {r["suite"] for r in rows} and len(rows) == len(suites), split_key)

        for row in rows:
            sname = row["suite"]
            cfg = suites[sname]
            r = raw[sname]
            n = int(cfg["n_boards"])
            _require(
                (int(row["n_boards"]), int(row["exact_dp_n_boards"]), int(row["n_seeds"]), r["n_boards"], r["seed"])
                == (n, n, len(seeds), n, int(cfg["seed"])),
                f"{split_key}:{sname} metadata mismatch",
            )
            m, c, bk, _, _, ce, cn = sample_corr_bank_boards(
                n, int(cfg["size"]), int(cfg["size"]), torch.Generator().manual_seed(int(cfg["seed"])),
                cost_regime=cfg["cost_regime"], n_banks=int(cfg["n_banks"]),
                k_cal_single=int(cfg["k_cal_single"]), cost_coupled=bool(cfg["cost_coupled"]),
            )
            gen_dig = _corr_boards_digest(m, c, bk, ce, cn)
            _require(gen_dig == cfg["boards_sha256"] == row["boards_sha256"] == r["boards_sha256"], f"{split_key}:{sname} digest mismatch")
            stats["digests"] += 1

            dp_arr = r["exact_joint_corr_dp"]
            for key in all_keys:
                _require(key in r, f"{split_key}:{sname} missing array {key}")
                _check_series(r[key], n, row[f"{key}_ret"], f"{split_key}:{sname}:{key}", stats)
                if key != "exact_joint_corr_dp":
                    _require(all(v <= dp + 1.1e-6 for v, dp in zip(r[key], dp_arr)), f"{split_key}:{sname}:{key} exceeds Exact DP")

            for nkey, pfx in (("dp_free_corr_0search", "dp_free_corr_0search"), ("learned_belief_1step", "learned_belief_1step")):
                ps_map = r["per_seed"][nkey]
                _check_per_seed_consistency(ps_map, r[nkey], seeds, f"{split_key}:{sname}:{nkey}", stats)
                ps_l = [ps_map[str(s)] for s in seeds]
                s_means = [statistics.mean(arr) for arr in ps_l]
                _require(abs(min(s_means) - float(row[f"{pfx}_min_seed"])) <= 5.51e-6, f"{split_key}:{sname} {pfx} min_seed mismatch")
                _require(abs(max(s_means) - float(row[f"{pfx}_max_seed"])) <= 5.51e-6, f"{split_key}:{sname} {pfx} max_seed mismatch")

            ps_list = [r["per_seed"]["dp_free_corr_0search"][str(s)] for s in seeds]
            lb1_list = [r["per_seed"]["learned_belief_1step"][str(s)] for s in seeds]

            _check_ci_pp(r["dp_free_corr_0search"], r["indep_marg_voi_eig_srch12"], row["ci95_neural0_vs_indep_pp"], f"{split_key}:{sname}:vs_indep", stats)
            _check_ci_pp(r["dp_free_corr_0search"], r["indep_marg_wide_voi_eig_srch12"], row["ci95_neural0_vs_wide_pp"], f"{split_key}:{sname}:vs_wide", stats)
            _check_crossed_ci_pp(ps_list, r["indep_marg_wide_voi_eig_srch12"], row["ci95_crossed_neural0_vs_wide_pp"], f"{split_key}:{sname}:crossed_vs_wide", stats)
            _check_ci_pp(r["dp_free_corr_0search"], r["bankgrid_0search"], row["ci95_neural0_vs_bankgrid0_pp"], f"{split_key}:{sname}:vs_bg0", stats)
            _check_ci_pp(r["dp_free_corr_0search"], r["bankgrid_voi_eig_srch12"], row["ci95_neural0_vs_bankgrid12_pp"], f"{split_key}:{sname}:vs_bg12", stats)
            _check_crossed_ci_pp(ps_list, r["bankgrid_voi_eig_srch12"], row["ci95_crossed_neural0_vs_bankgrid12_pp"], f"{split_key}:{sname}:crossed_vs_bg12", stats)
            _check_seed_t_ci_pp(ps_list, r["bankgrid_voi_eig_srch12"], row["ci95_seed_t_neural0_vs_bankgrid12_pp"], f"{split_key}:{sname}:seed_t_vs_bg12", stats)
            _check_ci_pp(r["dp_free_corr_0search"], r["bankgrid_dp"], row["ci95_neural0_vs_bankgrid_dp_pp"], f"{split_key}:{sname}:vs_bgdp", stats)
            _check_ci_pp(r["learned_belief_1step"], r["bankgrid_voi_eig_srch12"], row["ci95_lb1_vs_bankgrid12_pp"], f"{split_key}:{sname}:lb1_vs_bg12", stats)
            _check_crossed_ci_pp(lb1_list, r["bankgrid_voi_eig_srch12"], row["ci95_crossed_lb1_vs_bankgrid12_pp"], f"{split_key}:{sname}:crossed_lb1_vs_bg12", stats)
            _check_ci_pp(r["dp_free_corr_0search"], r["oracle_prior_corr_voi_eig_srch12"], row["ci95_neural0_vs_oracle_srch_pp"], f"{split_key}:{sname}:vs_oracle", stats)

    # Verify DP gap decomposition, Seed-11 probe refit, & zero-obs cross-row CSVs (internal arithmetic + unique keys!)
    p_dec = root / "results" / "phase_b5_4_correlated" / "corr_dp_decomposition.csv"
    dec_rows = _read_csv(p_dec)
    _require(len(dec_rows) == 5 and conf_raw_cache is not None, "Expected 5 seeds in corr_dp_decomposition.csv")
    dec_seeds = [dr["seed"] for dr in dec_rows]
    _require(len(set(dec_seeds)) == 5 and set(dec_seeds) == {"11", "22", "33", "44", "55"}, f"DPDecomp expected unique seeds 11..55, got {dec_seeds}")
    c8 = conf_raw_cache["8x8_bank2_cold_b5"]
    dp_m = statistics.mean(c8["exact_joint_corr_dp"])
    for dr in dec_rows:
        s = dr["seed"]
        _require(dr["boards_sha256"] == c8["boards_sha256"] and int(dr["n_boards"]) == 128, f"DPDecomp metadata s={s}")
        _require(abs(float(dr["exact_dp_ret"]) - dp_m) <= 5.51e-6, f"DPDecomp exact_dp_ret mismatch s={s}")
        s_m = statistics.mean(c8["per_seed"]["dp_free_corr_0search"][s])
        _require(abs(float(dr["nn0_ret"]) - s_m) <= 5.51e-6, f"DPDecomp nn0_ret mismatch s={s}")
        _require(
            abs((float(dr["exact_dp_ret"]) - float(dr["dp_act_nn_commit_ret"])) * 100.0 - float(dr["dp_traj_terminal_belief_gap_pp"])) <= 0.0051,
            f"DPDecomp dp_traj belief gap arithmetic mismatch s={s}",
        )
        _require(
            abs((float(dr["nn_act_exact_commit_ret"]) - float(dr["nn0_ret"])) * 100.0 - float(dr["nn_traj_terminal_belief_gap_pp"])) <= 0.0051,
            f"DPDecomp nn_traj terminal belief gap arithmetic mismatch s={s}",
        )
        _require(
            abs((float(dr["exact_dp_ret"]) - float(dr["nn_act_exact_commit_ret"])) * 100.0 - float(dr["pure_planner_action_gap_pp"])) <= 0.0051,
            f"DPDecomp planner gap arithmetic mismatch s={s}",
        )
        _require(
            abs((float(dr["exact_dp_ret"]) - float(dr["nn0_ret"])) * 100.0 - (float(dr["nn_traj_terminal_belief_gap_pp"]) + float(dr["pure_planner_action_gap_pp"]))) <= 0.0101,
            f"DPDecomp total gap sum mismatch s={s}",
        )

    p_ref = root / "results" / "phase_b5_4_correlated" / "corr_probe_refit_audit.csv"
    ref_rows = _read_csv(p_ref)
    _require(len(ref_rows) == 6, f"Expected 6 rows (5 linear + 1 MLP) in corr_probe_refit_audit.csv, got {len(ref_rows)}")
    ref_keys = [(r["seed"], r["probe_type"], r["probe_seed"]) for r in ref_rows]
    expected_ref_keys = {("11", "linear_65p", str(ps)) for ps in (11, 101, 202, 303, 404)} | {("11", "mlp_64_32_1", "11")}
    _require(len(set(ref_keys)) == 6 and set(ref_keys) == expected_ref_keys, f"ProbeRefit unexpected keys: {ref_keys}")
    for r in ref_rows:
        recomp_delta = float(r["probe_trust_corrob"]) - float(r["probe_trust_contra"])
        _require(
            abs(recomp_delta - float(r["delta_probe_mean"])) <= 0.00055,
            f"ProbeRefit delta_probe_mean arithmetic mismatch {r['probe_type']}/{r['probe_seed']}: {recomp_delta:.5f} vs {r['delta_probe_mean']}",
        )
    _require(sum(1 for r in ref_rows if r["probe_type"] == "linear_65p" and float(r["delta_probe_mean"]) > 0.05) == 5, "Seed-11 linear refit check failed")
    _require(any(r["probe_type"] == "mlp_64_32_1" and float(r["delta_probe_mean"]) > 0.30 for r in ref_rows), "Seed-11 MLP probe check failed")

    p_zo = root / "results" / "phase_b5_4_correlated" / "corr_zero_obs_cross_row.csv"
    zo_rows = _read_csv(p_zo)
    zo_seeds = [r["seed"] for r in zo_rows]
    _require(len(set(zo_seeds)) == 5 and set(zo_seeds) == {"11", "22", "33", "44", "55"}, f"ZeroObs expected unique seeds 11..55, got {zo_seeds}")
    for r in zo_rows:
        _require(abs((float(r["exact_trust_corrob"]) - float(r["exact_trust_contra"])) - float(r["delta_exact_mean"])) <= 0.00055, f"ZeroObs exact delta mismatch s={r['seed']}")
        _require(abs((float(r["probe_trust_corrob"]) - float(r["probe_trust_contra"])) - float(r["delta_probe_mean"])) <= 0.00055, f"ZeroObs probe delta mismatch s={r['seed']}")
        _require(abs((float(r["pick_target_bank_corrob"]) - float(r["pick_target_bank_contra"])) - float(r["delta_pick_target_bank"])) <= 0.00055, f"ZeroObs action delta mismatch s={r['seed']}")

    # Verify persisted per-board counterfactuals against corr_zero_obs_cross_row.csv
    p_cf = root / "results" / "phase_b5_4_correlated" / "corr_counterfactual_boards.json"
    _require(p_cf.exists(), f"Missing persisted counterfactual boards JSON: {p_cf}")
    cf = json.loads(p_cf.read_text(encoding="utf-8"))
    _require(int(cf["n_boards"]) == 1024 and len(cf["exact_trust_corrob"]) == 1024, "Counterfactual board count mismatch")
    for r in zo_rows:
        s = r["seed"]
        cs = cf["per_seed"][s]
        _require(abs(statistics.mean(cs["probe_trust_corrob"]) - float(r["probe_trust_corrob"])) <= 0.00055, f"CF probe_corrob mismatch s={s}")
        _require(abs(statistics.mean(cs["probe_trust_contra"]) - float(r["probe_trust_contra"])) <= 0.00055, f"CF probe_contra mismatch s={s}")
        _require(abs(statistics.mean(cs["pick_target_bank_corrob"]) - float(r["pick_target_bank_corrob"])) <= 0.00055, f"CF action_corrob mismatch s={s}")
        _require(abs(statistics.mean(cs["pick_target_bank_contra"]) - float(r["pick_target_bank_contra"])) <= 0.00055, f"CF action_contra mismatch s={s}")

    # Verify exact telescoping breakdown & target ceilings
    p_tele = root / "results" / "phase_b5_4_correlated" / "corr_telescoping_and_drift.csv"
    tele_rows = _read_csv(p_tele)
    _require(len(tele_rows) == 10, f"Expected 10 rows (2 splits x 5 seeds) in corr_telescoping_and_drift.csv, got {len(tele_rows)}")
    tele_keys = {(r["split"], r["seed"]) for r in tele_rows}
    _require(len(tele_keys) == 10, "Duplicate keys in corr_telescoping_and_drift.csv")
    for tr in tele_rows:
        gap_recomp = (float(tr["exact_dp_ret"]) - float(tr["nn0_ret"])) * 100.0
        _require(abs(gap_recomp - float(tr["total_gap_pp"])) <= 0.0055, f"Telescoping total gap mismatch {tr['split']}:{tr['seed']}")
        parts_sum = sum(float(tr[f"loss_dec{k}_pp"]) for k in range(1, 6)) + float(tr["loss_final_guess_pp"])
        _require(abs(parts_sum - float(tr["total_gap_pp"])) <= 0.0055, f"Telescoping additive sum mismatch {tr['split']}:{tr['seed']}")

    p_ceil = root / "results" / "phase_b5_4_correlated" / "corr_target_ceilings.csv"
    ceil_rows = _read_csv(p_ceil)
    _require(len(ceil_rows) == 2, f"Expected 2 rows in corr_target_ceilings.csv, got {len(ceil_rows)}")
    for cr in ceil_rows:
        _require(
            float(cr["heur_continuation_alone_s11_ret"]) < float(cr["exact_1step_voi_eig_ret"]) < float(cr["pi_round1_ceiling_ret"]) < float(cr["pi_round3_ceiling_ret"]) <= float(cr["exact_dp_ret"]) + 1e-6,
            f"Target ceiling ordering violated in {cr['split']}",
        )

    # Verify Fitted Indep/Joint & LearnedBelief lookahead baselines CSV vs JSON
    p_flb = root / "results" / "phase_b5_4_correlated" / "corr_fitted_and_lb_baselines.csv"
    p_flb_j = root / "results" / "phase_b5_4_correlated" / "corr_fitted_and_lb_boards.json"
    flb_rows = _read_csv(p_flb)
    flb_raw = json.loads(p_flb_j.read_text(encoding="utf-8"))
    _require(len(flb_rows) == 10, f"Expected 10 rows in corr_fitted_and_lb_baselines.csv, got {len(flb_rows)}")
    for fr in flb_rows:
        sk, sn, n_b = fr["split"], fr["suite"], int(fr["n_boards"])
        srec = flb_raw["splits"][sk][sn]
        _check_series(srec["lb_3step"], n_b, fr["lb_3step_ret"], f"FLB:{sk}:{sn}:lb_3step", stats)
        if fr["lb_dp_ret"] != "NA":
            _check_series(srec["lb_dp"], n_b, fr["lb_dp_ret"], f"FLB:{sk}:{sn}:lb_dp", stats)
        if int(fr["n_banks"]) == 2:
            for mk in ("fitted_indep_0search", "fitted_joint_0search", "fitted_indep_srch12", "fitted_joint_srch12", "fitted_joint_dp"):
                _check_series(srec[mk], n_b, fr[f"{mk}_ret"], f"FLB:{sk}:{sn}:{mk}", stats)

    # Verify Stage 2 & Stage 3 dev64 ablation CSVs vs JSONs
    p_s2 = root / "results" / "phase_b5_4_correlated" / "corr_stage2_dev64_ablations.csv"
    p_s2_j = root / "results" / "phase_b5_4_correlated" / "corr_stage2_dev64_boards.json"
    s2_rows = _read_csv(p_s2)
    s2_raw = json.loads(p_s2_j.read_text(encoding="utf-8"))
    _require(len(s2_rows) == 30, f"Expected 30 rows (6 arms x 5 suites) in corr_stage2_dev64_ablations.csv, got {len(s2_rows)}")
    for sr in s2_rows:
        ps = [s2_raw[sr["arm"]][sr["suite"]]["per_seed"][str(s)] for s in (11, 22, 33, 44, 55)]
        mean_v = statistics.mean(statistics.mean(a) for a in ps)
        _require(abs(mean_v - float(sr["ret"])) <= 5.51e-6, f"Stage2 ret mismatch {sr['arm']}:{sr['suite']}")
        stats["means"] += 1

    p_s3 = root / "results" / "phase_b5_4_correlated" / "corr_stage3_dev64_2x2.csv"
    p_s3_j = root / "results" / "phase_b5_4_correlated" / "corr_stage3_dev64_boards.json"
    s3_rows = _read_csv(p_s3)
    s3_raw = json.loads(p_s3_j.read_text(encoding="utf-8"))
    _require(len(s3_rows) == 40, f"Expected 40 rows (8 arms x 5 suites) in corr_stage3_dev64_2x2.csv, got {len(s3_rows)}")
    for sr in s3_rows:
        ps = [s3_raw["arms"][sr["arm"]][sr["suite"]]["per_seed"][str(s)] for s in (11, 22, 33, 44, 55)]
        mean_v = statistics.mean(statistics.mean(a) for a in ps)
        _require(abs(mean_v - float(sr["ret"])) <= 5.51e-6, f"Stage3 ret mismatch {sr['arm']}:{sr['suite']}")
        stats["means"] += 1

    # Verify brand-new locked confirm128_v2 split (manifest digests, means, per-seed, DP bound, CIs!)
    v2_spec = manifest["splits"]["phase_b5_4_corr_confirm128_v2"]
    v2_rows = _read_csv(root / v2_spec["csv"])
    v2_raw = json.loads((root / v2_spec["raw_json"]).read_text(encoding="utf-8"))
    v2_by = {r["suite"]: r for r in v2_rows}
    seeds_v2 = v2_spec["seeds_trained"]
    for sname, cfg in v2_spec["suites"].items():
        row = v2_by[sname]
        r = v2_raw[sname]
        nb = int(cfg["n_boards"])
        m, c, bk, _, _, ce, cn = sample_corr_bank_boards(
            nb, int(cfg["size"]), int(cfg["size"]), torch.Generator().manual_seed(int(cfg["seed"])),
            cost_regime=cfg["cost_regime"], n_banks=int(cfg["n_banks"]),
            k_cal_single=int(cfg["k_cal_single"]), cost_coupled=bool(cfg["cost_coupled"]),
        )
        got_dig = _corr_boards_digest(m, c, bk, ce, cn)
        _require(got_dig == cfg["boards_sha256"] == row["boards_sha256"] == r["boards_sha256"], f"confirm128_v2:{sname} digest mismatch")
        stats["digests"] += 1
        dp_arr = r["exact_joint_corr_dp"]
        check_ks = [
            "bankgrid_0search", "bankgrid_voi_eig_srch12", "bankgrid_dp", "lb_3step",
            "dp_free_corr_0search", "s3_winner_0search", "oracle_prior_corr_voi_eig_srch12", "exact_joint_corr_dp",
        ]
        if int(cfg["n_banks"]) == 2:
            check_ks.extend(["fitted_joint_0search", "fitted_joint_srch12"])
        for ck in check_ks:
            _check_series(r[ck], nb, row[f"{ck}_ret"], f"confirm128_v2:{sname}:{ck}", stats)
            if ck != "exact_joint_corr_dp":
                _require(all(v <= dp + 1.1e-6 for v, dp in zip(r[ck], dp_arr)), f"confirm128_v2:{sname}:{ck} exceeds Exact DP")
        for nk in ("dp_free_corr_0search", "s3_winner_0search", "lb_3step"):
            _check_per_seed_consistency(r["per_seed"][nk], r[nk], seeds_v2, f"confirm128_v2:{sname}:{nk}", stats)
        nn0_ps = [r["per_seed"]["dp_free_corr_0search"][str(s)] for s in seeds_v2]
        s3_ps = [r["per_seed"]["s3_winner_0search"][str(s)] for s in seeds_v2]
        diff_ps = [[s3_ps[si][i] - nn0_ps[si][i] for i in range(nb)] for si in range(len(seeds_v2))]
        _check_crossed_ci_pp(diff_ps, [0.0] * nb, row["ci95_crossed_s3_vs_nn0_pp"], f"confirm128_v2:{sname}:crossed_s3_vs_nn0", stats)
        _check_seed_t_ci_pp(diff_ps, [0.0] * nb, row["ci95_seed_t_s3_vs_nn0_pp"], f"confirm128_v2:{sname}:seed_t_s3_vs_nn0", stats)
        _check_crossed_ci_pp(s3_ps, r["bankgrid_voi_eig_srch12"], row["ci95_crossed_s3_vs_bankgrid12_pp"], f"confirm128_v2:{sname}:crossed_s3_vs_bg12", stats)
        _check_seed_t_ci_pp(s3_ps, r["bankgrid_voi_eig_srch12"], row["ci95_seed_t_s3_vs_bankgrid12_pp"], f"confirm128_v2:{sname}:seed_t_s3_vs_bg12", stats)

    # Verify 4x (7,200-step) belief-net scaling CSVs & JSONs (isolated results/phase_b5_4_belief4x/)
    b4x_dir = root / "results" / "phase_b5_4_belief4x"
    b4x_zo = _read_csv(b4x_dir / "belief4x_zero_obs_cross_row.csv")
    _require(len(b4x_zo) == 5 and {r["seed"] for r in b4x_zo} == {"11", "22", "33", "44", "55"}, "belief4x zero-obs expected 5 unique seeds")
    for r in b4x_zo:
        _require(abs((float(r["probe_trust_corrob"]) - float(r["probe_trust_contra"])) - float(r["delta_probe_mean"])) <= 0.00055, f"belief4x zero-obs delta mismatch s={r['seed']}")
    b4x_lk = _read_csv(b4x_dir / "belief4x_lookahead_comparison.csv")
    b4x_lk_j = json.loads((b4x_dir / "belief4x_lookahead_boards.json").read_text(encoding="utf-8"))
    _require(len(b4x_lk) == 10, f"Expected 10 rows in belief4x_lookahead_comparison.csv, got {len(b4x_lk)}")
    for lr in b4x_lk:
        sk, sn, nb_l = lr["split"], lr["suite"], int(lr["n_boards"])
        srec = b4x_lk_j[sk][sn]
        _check_series(srec["lb1_4x"], nb_l, lr["lb1_4x_ret"], f"belief4x:{sk}:{sn}:lb1", stats)
        _check_series(srec["lb3_4x"], nb_l, lr["lb3_4x_ret"], f"belief4x:{sk}:{sn}:lb3", stats)
        if lr["lbdp_4x_ret"] != "NA":
            _check_series(srec["lbdp_4x"], nb_l, lr["lbdp_4x_ret"], f"belief4x:{sk}:{sn}:lbdp", stats)
    b4x_pl = _read_csv(b4x_dir / "belief4x_planners_dev64.csv")
    b4x_pl_j = json.loads((b4x_dir / "belief4x_planners_dev64_boards.json").read_text(encoding="utf-8"))
    _require(len(b4x_pl) == 25, f"Expected 25 rows (5 arms x 5 suites) in belief4x_planners_dev64.csv, got {len(b4x_pl)}")
    for pr in b4x_pl:
        ps = [b4x_pl_j[pr["arm"]][pr["suite"]]["per_seed"][str(s)] for s in (11, 22, 33, 44, 55)]
        _require(abs(statistics.mean(statistics.mean(a) for a in ps) - float(pr["ret"])) <= 5.51e-6, f"belief4x planner ret mismatch {pr['arm']}:{pr['suite']}")
        stats["means"] += 1


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_live_replay_spot_checks(root: Path, manifest: dict, stats: dict[str, int]) -> None:
    """Deterministic live replay defeating joint CSV+JSON fabrication (tamper_checker.py attack).

    Part A (ALWAYS runs, even in clean CI without gitignored `.pt`):
      Recomputes classical comparators (`Wide`, `BankGrid`, `Oracle+S12`, `Exact DP`, `Simple4Cheap`)
      on deterministic board slice `boards[0:4]` and verifies exact match (<1e-6) against stored JSONs.
    Part B (runs automatically whenever local `.pt` checkpoints exist on disk):
      Verifies every present `.pt` SHA-256 against `results/checkpoint_hashes.json` and replays Seed-11
      neural policies on `boards[0:4]` directly from hashed weights, verifying exact match (<1e-5).
    """
    from src.corr_unknown import (
        CorrBankBeliefNet,
        CorrBankPlanner,
        evaluate_bankgrid_on_corr,
        evaluate_classical_on_corr,
        evaluate_corr_learned_belief_1step,
        evaluate_corr_neural_exact_tree,
        sample_corr_bank_boards,
        solve_exact_corr_dp,
    )
    from src.noisy_envs import solve_exact_noisy_dp
    from src.train_noisy import evaluate_exact_classical_prob_search
    from src.unknown_noise import (
        UnknownNoiseBeliefNet,
        UnknownNoisePlanner,
        evaluate_classical_unknown_policy,
        evaluate_simple_fixed_4cheap,
        evaluate_unknown_neural_exact_tree,
        solve_exact_unknown_dp,
    )

    k_slice = 4

    # 1. Phase B4/B5 classical replay (8x8_hetero, boards[0:4])
    b5_spec = manifest["splits"]["phase_b4_b5"]
    b5_raw = json.loads((root / b5_spec["raw_json"]).read_text(encoding="utf-8"))["8x8_hetero"]
    c_b5 = b5_spec["suites"]["8x8_hetero"]
    m5, co5, e5 = sample_noisy_boards(
        int(c_b5["n_boards"]), 8, 8, torch.Generator().manual_seed(int(c_b5["seed"])), c_b5["noise_regime"], c_b5["cost_regime"]
    )
    for i in range(k_slice):
        v_voi = evaluate_exact_classical_prob_search(m5[i], co5[i], e5[i], 4, True, 0.0, rank_mode="voi", max_nodes=12, max_depth=3, branch_k=3)[0]
        v_dp = solve_exact_noisy_dp(m5[i], co5[i], e5[i], 4, True, 0.0, True).expected_return
        _require(abs(v_voi - b5_raw["exact_voi_search_n12"][i]) < 1e-6, f"Live replay mismatch B5 exact_voi_search_n12[{i}]")
        _require(abs(v_dp - b5_raw["exact_dp"][i]) < 1e-6, f"Live replay mismatch B5 exact_dp[{i}]")
        stats["classical_replays"] += 2

    # 2. Phase B5.3 confirm128 + rep256 classical replay (boards[0:4])
    for split_k, sname, is_flat in (
        ("phase_b5_3_unknown_confirm128", "8x8_cold_b4", False),
        ("phase_b5_3_prereg_8x8_cold_rep256", "8x8_cold_b4_rep256", True),
    ):
        sp = manifest["splits"][split_k]
        raw_j = json.loads((root / sp["raw_json"]).read_text(encoding="utf-8"))
        rec = raw_j if is_flat else raw_j[sname]
        cfg = sp["suites"][sname]
        mu, cu, _, _, ceu, cnu = sample_unknown_noise_boards(
            int(cfg["n_boards"]), 8, 8, torch.Generator().manual_seed(int(cfg["seed"])), cfg["cost_regime"], int(cfg["k_cal"])
        )
        for i in range(k_slice):
            v_wd = evaluate_classical_unknown_policy(mu[i], cu[i], ceu[i], cnu[i], int(cfg["budget"]), False, 12, branch_k=8)[0]
            v_dp = solve_exact_unknown_dp(mu[i], cu[i], ceu[i], cnu[i], int(cfg["budget"])).expected_return
            _require(abs(v_wd - rec["exact_marg_wide_srch12"][i]) < 1e-6, f"Live replay mismatch {split_k} Wide[{i}]")
            _require(abs(v_dp - rec["exact_unknown_dp"][i]) < 1e-6, f"Live replay mismatch {split_k} DP[{i}]")
            stats["classical_replays"] += 2
            if is_flat:
                v_f4 = evaluate_simple_fixed_4cheap(mu[i], cu[i], ceu[i], cnu[i], int(cfg["budget"]))[0]
                _require(abs(v_f4 - rec["simple_fixed_4cheap"][i]) < 1e-6, f"Live replay mismatch rep256 fixed4[{i}]")
                stats["classical_replays"] += 1

    # 3. Phase B5.4 confirm128 classical + BankGrid replay (cal1 & cost_coupled, boards[0:4])
    b54_sp = manifest["splits"]["phase_b5_4_corr_confirm128"]
    b54_raw = json.loads((root / b54_sp["raw_json"]).read_text(encoding="utf-8"))
    for sname in ("8x8_bank2_cal1_b4", "8x8_cost_coupled_cal1_b4"):
        cfg = b54_sp["suites"][sname]
        rec = b54_raw[sname]
        mc, cc, bkc, _, _, cec, cnc = sample_corr_bank_boards(
            int(cfg["n_boards"]), int(cfg["size"]), int(cfg["size"]), torch.Generator().manual_seed(int(cfg["seed"])),
            cost_regime=cfg["cost_regime"], n_banks=int(cfg["n_banks"]),
            k_cal_single=int(cfg["k_cal_single"]), cost_coupled=bool(cfg["cost_coupled"]),
        )
        for i in range(k_slice):
            v_wd = evaluate_classical_on_corr(mc[i], cc[i], bkc[i], cec[i], cnc[i], int(cfg["budget"]), "indep_wide", int(cfg["n_banks"]), 12, int(cfg["size"]))["expected_return"]
            v_bg0 = evaluate_bankgrid_on_corr(mc[i], cc[i], bkc[i], cec[i], cnc[i], int(cfg["budget"]), "0search", int(cfg["n_banks"]), 0, 3)["expected_return"]
            v_bg12 = evaluate_bankgrid_on_corr(mc[i], cc[i], bkc[i], cec[i], cnc[i], int(cfg["budget"]), "s12", int(cfg["n_banks"]), 12, 3)["expected_return"]
            v_bgdp = evaluate_bankgrid_on_corr(mc[i], cc[i], bkc[i], cec[i], cnc[i], int(cfg["budget"]), "dp", int(cfg["n_banks"]), 12, 3)["expected_return"]
            v_or = evaluate_classical_on_corr(mc[i], cc[i], bkc[i], cec[i], cnc[i], int(cfg["budget"]), "oracle_prior", int(cfg["n_banks"]), 12, 3)["expected_return"]
            v_dp = solve_exact_corr_dp(mc[i], cc[i], bkc[i], cec[i], cnc[i], int(cfg["budget"]), int(cfg["n_banks"]))[0]
            _require(abs(v_wd - rec["indep_marg_wide_voi_eig_srch12"][i]) < 1e-6, f"Live replay mismatch B5.4 {sname} Wide[{i}]")
            _require(abs(v_bg0 - rec["bankgrid_0search"][i]) < 1e-6, f"Live replay mismatch B5.4 {sname} BG0[{i}]")
            _require(abs(v_bg12 - rec["bankgrid_voi_eig_srch12"][i]) < 1e-6, f"Live replay mismatch B5.4 {sname} BG+S12[{i}]")
            _require(abs(v_bgdp - rec["bankgrid_dp"][i]) < 1e-6, f"Live replay mismatch B5.4 {sname} BG+DP[{i}]")
            _require(abs(v_or - rec["oracle_prior_corr_voi_eig_srch12"][i]) < 1e-6, f"Live replay mismatch B5.4 {sname} Oracle[{i}]")
            _require(abs(v_dp - rec["exact_joint_corr_dp"][i]) < 1e-6, f"Live replay mismatch B5.4 {sname} DP[{i}]")
            stats["classical_replays"] += 6

    # 4. Phase B5.4 confirm128_v2 classical replay (ALWAYS runs, even in CI!)
    v2_sp = manifest["splits"]["phase_b5_4_corr_confirm128_v2"]
    v2_raw = json.loads((root / v2_sp["raw_json"]).read_text(encoding="utf-8"))
    cfg2 = v2_sp["suites"]["8x8_bank2_cal1_b4"]
    rec2 = v2_raw["8x8_bank2_cal1_b4"]
    mc2, cc2, bkc2, _, _, cec2, cnc2 = sample_corr_bank_boards(
        int(cfg2["n_boards"]), 8, 8, torch.Generator().manual_seed(int(cfg2["seed"])),
        cost_regime=cfg2["cost_regime"], n_banks=int(cfg2["n_banks"]),
        k_cal_single=int(cfg2["k_cal_single"]), cost_coupled=bool(cfg2["cost_coupled"]),
    )
    for i in range(k_slice):
        v_bg2 = evaluate_bankgrid_on_corr(mc2[i], cc2[i], bkc2[i], cec2[i], cnc2[i], int(cfg2["budget"]), "s12", 2, 12, 3)["expected_return"]
        v_dp2 = solve_exact_corr_dp(mc2[i], cc2[i], bkc2[i], cec2[i], cnc2[i], int(cfg2["budget"]), 2)[0]
        _require(abs(v_bg2 - rec2["bankgrid_voi_eig_srch12"][i]) < 1e-6, f"Live replay mismatch confirm128_v2 BG+S12[{i}]")
        _require(abs(v_dp2 - rec2["exact_joint_corr_dp"][i]) < 1e-6, f"Live replay mismatch confirm128_v2 DP[{i}]")
        stats["classical_replays"] += 2

    # 5. Stage 1 ExIt confirm128_v3 classical replay (ALWAYS runs, even in CI!)
    v3_sp = manifest["splits"]["phase_b5_4_corr_confirm128_v3"]
    v3_raw = json.loads((root / v3_sp["raw_json"]).read_text(encoding="utf-8"))
    cfg3 = v3_sp["suites"]["8x8_bank2_cal1_b4"]
    rec3 = v3_raw["8x8_bank2_cal1_b4"]
    mc3, cc3, bkc3, _, _, cec3, cnc3 = sample_corr_bank_boards(
        int(cfg3["n_boards"]), 8, 8, torch.Generator().manual_seed(int(cfg3["seed"])),
        cost_regime=cfg3["cost_regime"], n_banks=int(cfg3["n_banks"]),
        k_cal_single=int(cfg3["k_cal_single"]), cost_coupled=bool(cfg3["cost_coupled"]),
    )
    for i in range(k_slice):
        v_bg3 = evaluate_bankgrid_on_corr(mc3[i], cc3[i], bkc3[i], cec3[i], cnc3[i], int(cfg3["budget"]), "s12", 2, 12, 3)["expected_return"]
        v_dp3 = solve_exact_corr_dp(mc3[i], cc3[i], bkc3[i], cec3[i], cnc3[i], int(cfg3["budget"]), 2)[0]
        _require(abs(v_bg3 - rec3["bankgrid_voi_eig_srch12"][i]) < 1e-6, f"Live replay mismatch confirm128_v3 BG+S12[{i}]")
        _require(abs(v_dp3 - rec3["exact_joint_corr_dp"][i]) < 1e-6, f"Live replay mismatch confirm128_v3 DP[{i}]")
        stats["classical_replays"] += 2

    # Part B: Hashed checkpoint integrity + neural replay when local `.pt` exist on disk
    hash_p = root / "results" / "checkpoint_hashes.json"
    _require(hash_p.exists(), f"Missing checkpoint hash manifest: {hash_p}")
    ck_manifest = json.loads(hash_p.read_text(encoding="utf-8"))
    for rel_ck, meta in ck_manifest.get("checkpoints", {}).items():
        fp = root / rel_ck
        if fp.exists():
            actual_sha = _file_sha256(fp)
            _require(actual_sha == meta["sha256"], f"Checkpoint SHA-256 mismatch for {rel_ck}: {actual_sha} != {meta['sha256']}")
            stats["ckpt_hashes_verified"] += 1

    # Replay Phase B5.3 Seed-11 hybrid if local checkpoints exist
    b53_b = root / "results" / "phase_b5_3_unknown" / "checkpoints" / "unknown_belief-seed11.pt"
    b53_p = root / "results" / "phase_b5_3_unknown" / "checkpoints" / "unknown_planner_dp_free-seed11.pt"
    if b53_b.exists() and b53_p.exists():
        bn53 = UnknownNoiseBeliefNet(d=64, ff=160, depth=3).eval()
        bn53.load_state_dict(torch.load(b53_b, map_location="cpu", weights_only=False)["model"])
        pl53 = UnknownNoisePlanner(d_cell=64, d_plan=64, ff=128, n_blocks=2).eval()
        pl53.load_state_dict(torch.load(b53_p, map_location="cpu", weights_only=False)["model"])
        for split_k, sname, is_flat in (
            ("phase_b5_3_unknown_confirm128", "8x8_cold_b4", False),
            ("phase_b5_3_prereg_8x8_cold_rep256", "8x8_cold_b4_rep256", True),
        ):
            sp = manifest["splits"][split_k]
            raw_j = json.loads((root / sp["raw_json"]).read_text(encoding="utf-8"))
            rec = raw_j if is_flat else raw_j[sname]
            cfg = sp["suites"][sname]
            mu, cu, _, _, ceu, cnu = sample_unknown_noise_boards(
                int(cfg["n_boards"]), 8, 8, torch.Generator().manual_seed(int(cfg["seed"])), cfg["cost_regime"], int(cfg["k_cal"])
            )
            for i in range(k_slice):
                v_h = evaluate_unknown_neural_exact_tree(
                    bn53, pl53, mu[i], cu[i], ceu[i], cnu[i], int(cfg["budget"]),
                    torch.device("cpu"), search_max_nodes=12, probe=None,
                )["expected_return"]
                _require(abs(v_h - rec["per_seed"]["hybrid_blind_marg_srch12"]["11"][i]) < 1e-5, f"Neural replay mismatch {split_k} s11[{i}]")
                stats["neural_ckpt_replays"] += 1

    # Replay Phase B5.4 Seed-11 Neural0 & LearnedBelief-1Step if local checkpoints exist
    b54_b = root / "results" / "phase_b5_4_correlated" / "checkpoints" / "corr_belief-seed11.pt"
    b54_p = root / "results" / "phase_b5_4_correlated" / "checkpoints" / "corr_planner_dp_free-seed11.pt"
    if b54_b.exists() and b54_p.exists():
        bn54 = CorrBankBeliefNet(d=64, ff=160, depth=3).eval()
        bn54.load_state_dict(torch.load(b54_b, map_location="cpu", weights_only=False)["model"])
        pl54 = CorrBankPlanner(d_cell=64, d_plan=64, ff=128, n_blocks=2).eval()
        pl54.load_state_dict(torch.load(b54_p, map_location="cpu", weights_only=False)["model"])
        cfg = b54_sp["suites"]["8x8_bank2_cal1_b4"]
        rec = b54_raw["8x8_bank2_cal1_b4"]
        mc, cc, bkc, _, _, cec, cnc = sample_corr_bank_boards(
            int(cfg["n_boards"]), 8, 8, torch.Generator().manual_seed(int(cfg["seed"])),
            cost_regime=cfg["cost_regime"], n_banks=int(cfg["n_banks"]),
            k_cal_single=int(cfg["k_cal_single"]), cost_coupled=bool(cfg["cost_coupled"]),
        )
        for i in range(k_slice):
            v_n0 = evaluate_corr_neural_exact_tree(bn54, pl54, mc[i], cc[i], bkc[i], cec[i], cnc[i], int(cfg["budget"]), int(cfg["n_banks"]), torch.device("cpu"))["expected_return"]
            v_lb = evaluate_corr_learned_belief_1step(bn54, mc[i], cc[i], bkc[i], cec[i], cnc[i], int(cfg["budget"]), int(cfg["n_banks"]), torch.device("cpu"))["expected_return"]
            _require(abs(v_n0 - rec["per_seed"]["dp_free_corr_0search"]["11"][i]) < 1e-5, f"Neural replay mismatch B5.4 NN0 s11[{i}]")
            _require(abs(v_lb - rec["per_seed"]["learned_belief_1step"]["11"][i]) < 1e-5, f"Neural replay mismatch B5.4 LB1 s11[{i}]")
            stats["neural_ckpt_replays"] += 2

        # Replay confirm128_v2 Seed-11 Stage-3 winner from hashed weights
        s3_p = root / "results" / "phase_b5_4_correlated" / "checkpoints" / "corr_planner_s3_winner-seed11.pt"
        if s3_p.exists():
            pl_s3 = CorrBankPlanner(d_cell=64, d_plan=64, ff=128, n_blocks=2).eval()
            pl_s3.load_state_dict(torch.load(s3_p, map_location="cpu", weights_only=False)["model"])
            for i in range(k_slice):
                v_s3 = evaluate_corr_neural_exact_tree(bn54, pl_s3, mc2[i], cc2[i], bkc2[i], cec2[i], cnc2[i], int(cfg2["budget"]), 2, torch.device("cpu"))["expected_return"]
                _require(abs(v_s3 - rec2["per_seed"]["s3_winner_0search"]["11"][i]) < 1e-5, f"Neural replay mismatch confirm128_v2 S3 s11[{i}]")
                stats["neural_ckpt_replays"] += 1

        # Replay 4x belief Seed-11 LB-1Step on confirm128 8x8_bank2_cal1_b4[0:4]
        b4x_p = root / "results" / "phase_b5_4_belief4x" / "checkpoints" / "corr_belief-seed11.pt"
        if b4x_p.exists():
            bn4x = CorrBankBeliefNet(d=64, ff=160, depth=3).eval()
            bn4x.load_state_dict(torch.load(b4x_p, map_location="cpu", weights_only=False)["model"])
            b4x_j = json.loads((root / "results" / "phase_b5_4_belief4x" / "belief4x_lookahead_boards.json").read_text(encoding="utf-8"))
            b4x_rec = b4x_j["phase_b5_4_corr_confirm128"]["8x8_bank2_cal1_b4"]["per_seed"]["lb1_4x"]["11"]
            for i in range(k_slice):
                v_lb4 = evaluate_corr_learned_belief_1step(bn4x, mc[i], cc[i], bkc[i], cec[i], cnc[i], int(cfg["budget"]), 2, torch.device("cpu"))["expected_return"]
                _require(abs(v_lb4 - b4x_rec[i]) < 1e-5, f"Neural replay mismatch belief4x LB1 s11[{i}]")
                stats["neural_ckpt_replays"] += 1

            # Replay Stage 1 ExIt Gen0 & winning incumbent on confirm128_v3 cold[0:4] from hashed weights
            g0_p = root / "results" / "phase_b5_4_belief4x" / "checkpoints" / "corr_planner_4x_gen0-seed11.pt"
            w_arm = str(v3_sp.get("winner_arm", "E1_aux_rank_subablation"))
            ex_p = root / "results" / "phase_b5_4_exit" / "checkpoints" / w_arm / f"{w_arm}_incumbent_final-seed11.pt"
            if g0_p.exists() and ex_p.exists():
                pl_g0 = CorrBankPlanner(d_cell=64, d_plan=64, ff=128, n_blocks=2).eval()
                pl_g0.load_state_dict(torch.load(g0_p, map_location="cpu", weights_only=True)["model"])
                pl_ex = CorrBankPlanner(d_cell=64, d_plan=64, ff=128, n_blocks=2).eval()
                pl_ex.load_state_dict(torch.load(ex_p, map_location="cpu", weights_only=True)["model"])
                cfg3c = v3_sp["suites"]["8x8_bank2_cold_b5"]
                rec3c = v3_raw["8x8_bank2_cold_b5"]
                mc3c, cc3c, bkc3c, _, _, cec3c, cnc3c = sample_corr_bank_boards(
                    int(cfg3c["n_boards"]), 8, 8, torch.Generator().manual_seed(int(cfg3c["seed"])),
                    cost_regime=cfg3c["cost_regime"], n_banks=2, k_cal_single=0, cost_coupled=False,
                )
                for i in range(k_slice):
                    vg0 = evaluate_corr_neural_exact_tree(bn4x, pl_g0, mc3c[i], cc3c[i], bkc3c[i], cec3c[i], cnc3c[i], 5, 2, torch.device("cpu"))["expected_return"]
                    vex = evaluate_corr_neural_exact_tree(bn4x, pl_ex, mc3c[i], cc3c[i], bkc3c[i], cec3c[i], cnc3c[i], 5, 2, torch.device("cpu"))["expected_return"]
                    _require(abs(vg0 - rec3c["per_seed"]["gen0_0search"]["11"][i]) < 1e-5, f"Neural replay mismatch confirm128_v3 Gen0 s11[{i}]")
                    _require(abs(vex - rec3c["per_seed"]["exit_final_0search"]["11"][i]) < 1e-5, f"Neural replay mismatch confirm128_v3 ExIt s11[{i}]")
                    stats["neural_ckpt_replays"] += 2


def verify_b5_4_exit_and_rsi_v2(root: Path, manifest: dict, stats: dict[str, int]) -> None:
    """Verify Stage 1 ExIt (dev64 ablations + locked confirm128_v3 + Delta_70 CIs) and Track R0 RSI V2 pilot."""
    from src.corr_unknown import _corr_boards_digest, sample_corr_bank_boards
    from src.rsi_v2 import run_toy_rsi_controls

    # 1. Stage 1 ExIt dev64 ablations
    dev_csv = root / "results" / "phase_b5_4_exit" / "exit_dev64_ablations.csv"
    dev_json = root / "results" / "phase_b5_4_exit" / "exit_dev64_boards.json"
    _require(dev_csv.exists() and dev_json.exists(), "Missing Stage 1 ExIt dev64 artifacts")
    dev_rows = _read_csv(dev_csv)
    dev_raw = json.loads(dev_json.read_text(encoding="utf-8"))
    gen0_dev = json.loads((root / "results" / "phase_b5_4_belief4x" / "belief4x_planners_dev64_boards.json").read_text(encoding="utf-8"))["4x_dpfree_320x2_heur1"]
    lb3_dev = json.loads((root / "results" / "phase_b5_4_belief4x" / "belief4x_lookahead_boards.json").read_text(encoding="utf-8"))["phase_b5_4_corr_dev64"]["8x8_bank2_cold_b5"]["per_seed"]["lb3_4x"]
    seeds = [11, 22, 33, 44, 55]
    for r in dev_rows:
        arm, sname, nb = r["arm"], r["suite"], int(r["n_boards"])
        ps = [dev_raw[arm]["incumbent_final"][sname]["per_seed"][str(s)] for s in seeds]
        g0_ps = [gen0_dev[sname]["per_seed"][str(s)] for s in seeds]
        flat = [statistics.mean(ps[si][i] for si in range(5)) for i in range(nb)]
        _check_series(flat, nb, r["ret"], f"exit_dev64:{arm}:{sname}", stats)
        diff_ps = [[ps[si][i] - g0_ps[si][i] for i in range(nb)] for si in range(5)]
        _check_crossed_ci_pp(diff_ps, [0.0] * nb, r["ci95_crossed_vs_gen0_pp"], f"exit_dev64:{arm}:{sname}:cr", stats)
        _check_seed_t_ci_pp(diff_ps, [0.0] * nb, r["ci95_seed_t_vs_gen0_pp"], f"exit_dev64:{arm}:{sname}:st", stats)
        if sname == "8x8_bank2_cold_b5":
            t_ps = [lb3_dev[str(s)] for s in seeds]
            d70_ps = [[ps[si][i] - 0.30 * g0_ps[si][i] - 0.70 * t_ps[si][i] for i in range(nb)] for si in range(5)]
            _check_seed_t_ci_pp(d70_ps, [0.0] * nb, r["ci95_seed_t_delta70_pp"], f"exit_dev64:{arm}:d70", stats)

    # 2. Locked confirm128_v3 (all 5 suites, digests, Gen0..3, Final, Teacher T, Delta_70 CIs!)
    v3_sp = manifest["splits"]["phase_b5_4_corr_confirm128_v3"]
    _require(v3_sp.get("status") == "prereg_locked_confirm_v3_evaluated", f"confirm128_v3 unexpected status: {v3_sp.get('status')}")
    _require(len(v3_sp.get("eval_access_log", [])) == 1, "confirm128_v3 must have exactly 1 access log entry")
    v3_rows = _read_csv(root / v3_sp["csv"])
    v3_raw = json.loads((root / v3_sp["raw_json"]).read_text(encoding="utf-8"))
    _require(len(v3_rows) == 5, f"Expected 5 confirm128_v3 rows, got {len(v3_rows)}")
    for r in v3_rows:
        sname = r["suite"]
        cfg = v3_sp["suites"][sname]
        rec = v3_raw[sname]
        nb = int(cfg["n_boards"])
        m, c, bk, _, _, ce, cn = sample_corr_bank_boards(
            nb, int(cfg["size"]), int(cfg["size"]), torch.Generator().manual_seed(int(cfg["seed"])),
            cfg["cost_regime"], int(cfg["n_banks"]), int(cfg["k_cal_single"]), bool(cfg["cost_coupled"]),
        )
        dig = _corr_boards_digest(m, c, bk, ce, cn)
        _require(dig == cfg["boards_sha256"] == r["boards_sha256"] == rec["boards_sha256"], f"confirm128_v3:{sname} digest mismatch")
        stats["digests"] += 1

        for key in ("gen0_0search", "exit_gen1_0search", "exit_gen2_0search", "exit_gen3_0search", "exit_final_0search"):
            _check_series(rec[key], nb, r[f"{key}_ret"], f"confirm128_v3:{sname}:{key}", stats)
            _check_per_seed_consistency(rec["per_seed"][key], rec[key], seeds, f"confirm128_v3:{sname}:{key}", stats)
        _check_series(rec["bankgrid_voi_eig_srch12"], nb, r["bankgrid_voi_eig_srch12_ret"], f"confirm128_v3:{sname}:bg12", stats)

        pf_ps = [rec["per_seed"]["exit_final_0search"][str(s)] for s in seeds]
        g0_ps = [rec["per_seed"]["gen0_0search"][str(s)] for s in seeds]
        diff_g0 = [[pf_ps[si][i] - g0_ps[si][i] for i in range(nb)] for si in range(5)]
        _check_crossed_ci_pp(diff_g0, [0.0] * nb, r["ci95_crossed_exit_vs_gen0_pp"], f"confirm128_v3:{sname}:vs_g0_cr", stats)
        _check_seed_t_ci_pp(diff_g0, [0.0] * nb, r["ci95_seed_t_exit_vs_gen0_pp"], f"confirm128_v3:{sname}:vs_g0_st", stats)
        _check_crossed_ci_pp(pf_ps, rec["bankgrid_voi_eig_srch12"], r["ci95_crossed_exit_vs_bg12_pp"], f"confirm128_v3:{sname}:vs_bg12_cr", stats)
        _check_seed_t_ci_pp(pf_ps, rec["bankgrid_voi_eig_srch12"], r["ci95_seed_t_exit_vs_bg12_pp"], f"confirm128_v3:{sname}:vs_bg12_st", stats)

        if r["fitted_joint_0search_ret"]:
            _check_series(rec["fitted_joint_0search"], nb, r["fitted_joint_0search_ret"], f"confirm128_v3:{sname}:fj0", stats)
            fj_ps = [rec["per_seed"]["fitted_joint_0search"][str(s)] for s in seeds]
            diff_fj = [[pf_ps[si][i] - fj_ps[si][i] for i in range(nb)] for si in range(5)]
            _check_seed_t_ci_pp(diff_fj, [0.0] * nb, r["ci95_seed_t_exit_vs_fitted_joint_pp"], f"confirm128_v3:{sname}:vs_fj0", stats)

        if r["teacher_lb3_ret"]:
            _check_series(rec["teacher_lb3"], nb, r["teacher_lb3_ret"], f"confirm128_v3:{sname}:teacher", stats)
            t_ps = [rec["per_seed"]["teacher_lb3"][str(s)] for s in seeds]
            d70_ps = [[pf_ps[si][i] - 0.30 * g0_ps[si][i] - 0.70 * t_ps[si][i] for i in range(nb)] for si in range(5)]
            d70_m = statistics.mean(statistics.mean(a) for a in d70_ps) * 100.0
            _require(abs(d70_m - float(r["delta70_pp"])) <= 0.0055, f"confirm128_v3:{sname} delta70 mismatch: {d70_m} vs {r['delta70_pp']}")
            _check_crossed_ci_pp(d70_ps, [0.0] * nb, r["ci95_crossed_delta70_pp"], f"confirm128_v3:{sname}:d70_cr", stats)
            _check_seed_t_ci_pp(d70_ps, [0.0] * nb, r["ci95_seed_t_delta70_pp"], f"confirm128_v3:{sname}:d70_st", stats)

        if r["exact_joint_corr_dp_ret"]:
            _check_series(rec["exact_joint_corr_dp"], nb, r["exact_joint_corr_dp_ret"], f"confirm128_v3:{sname}:dp", stats)

    # 3. Track R0 Bounded RSI V2 Pilot integrity & toy controls
    p_rsi = root / "results" / "phase_rsi_v2_pilot" / "rsi_v2_pilot_summary.json"
    p_rsi_v1 = root / "results" / "phase_rsi_v2_pilot" / "rsi_v2_pilot_v1_inactive_diag.json"
    _require(p_rsi.exists() and p_rsi_v1.exists(), "Missing Track R0 RSI V2 pilot or retained v1 diagnostic JSON")
    rsi = json.loads(p_rsi.read_text(encoding="utf-8"))
    toys = run_toy_rsi_controls()
    _require(rsi["toy_controls"]["null_ordinary_improvement"]["delta_rsi_pp"] == toys["null_ordinary_improvement"]["delta_rsi_pp"] == 0.0, "Toy null control mismatch")
    _require(rsi["toy_controls"]["positive_recursive_improvement"]["delta_rsi_pp"] == toys["positive_recursive_improvement"]["delta_rsi_pp"] == 6.25, "Toy positive control mismatch")
    _require(rsi["mode_r_shared_power"]["power_estimate_valid"] is True and rsi["behavioral_diagnostics"]["shared_mean_context_tv"] >= 0.05, "Pilot v2 Shared intervention inactive")
    _require(rsi["mode_r_dedicated_power"]["power_estimate_valid"] is True and rsi["behavioral_diagnostics"]["dedicated_mean_context_tv"] >= 0.05, "Pilot v2 Dedicated intervention inactive")
    # Recompute exact lineage means for primary Delta_RSI
    sh_diffs = [(lin["mode_r_shared"]["f_child_by_c1"] - lin["mode_r_shared"]["f_child_by_c0"]) * 100.0 for lin in rsi["lineages"]]
    dd_diffs = [(lin["mode_r_dedicated"]["f_child_by_c1"] - lin["mode_r_dedicated"]["f_child_by_c0"]) * 100.0 for lin in rsi["lineages"]]
    _require(abs(statistics.mean(sh_diffs) - rsi["mode_r_shared_contrasts"]["delta_rsi_same_target"]["mean_pp"]) <= 0.001, "RSI v2 Shared Delta_RSI arithmetic mismatch")
    _require(abs(statistics.mean(dd_diffs) - rsi["mode_r_dedicated_contrasts"]["delta_rsi_same_target"]["mean_pp"]) <= 0.001, "RSI v2 Dedicated Delta_RSI arithmetic mismatch")
    stats["means"] += 2


def verify_all(root: Path = ROOT) -> dict[str, int]:
    """Run all independent numerical, CI, per-seed, DP-bound, manifest digest, and live replay checks."""
    torch.set_num_threads(1)
    manifest_path = root / "results" / "split_manifest.json"
    _require(manifest_path.exists(), f"Missing versioned split manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    stats = {
        "manifest_checks": 0,
        "digests": 0,
        "means": 0,
        "intervals": 0,
        "crossed_intervals": 0,
        "seed_t_intervals": 0,
        "per_seed_arrays": 0,
        "classical_replays": 0,
        "ckpt_hashes_verified": 0,
        "neural_ckpt_replays": 0,
    }
    verify_manifest_disjointness(manifest, stats)
    verify_b4_b5(root, manifest, stats)
    verify_b5_3_splits(root, manifest, stats)
    verify_b5_3_prereg_rep256(root, manifest, stats)
    verify_b5_4_correlated(root, manifest, stats)
    verify_b5_4_exit_and_rsi_v2(root, manifest, stats)
    verify_b6_2_voc(root, manifest, stats)
    verify_live_replay_spot_checks(root, manifest, stats)
    return stats


def main(argv: list[str] | None = None) -> int:
    target = Path(argv[0]).resolve() if (argv and len(argv) > 0) else ROOT
    stats = verify_all(target)
    print(f"PASS verify_paired_results: {stats}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
