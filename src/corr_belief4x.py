"""Phase B5.4 4x Belief-Net Scaling Experiment (`7,200` steps vs. `1,800` steps, all 5 seeds `11..55`).

Strictly isolated output folder `results/phase_b5_4_belief4x/` so the original `1,800`-step frozen
checkpoints in `results/phase_b5_4_correlated/checkpoints/` remain 100% untouched.

Measures across all 5 seeds and all 5 suites (`dev64` and `confirm128`):
1. Belief quality (`gap_closed`, `posterior_kl`, `ece`, `unobs_probe_auc`) & zero-obs cross-row shift.
2. On-policy intermediate belief TV drift (t=0..5) on cold-start trajectories (`LB-3Step` & `1x` Neural0 paths).
3. No-training lookahead on frozen 4x belief net (`LB-1Step`, `LB-3Step`, `LB-DP` on 8x8 suites; `0` exact oracle!).
4. Downstream planner checks on frozen 4x belief net (`dev64`, all 5 seeds):
   - Claude Arm A (Exact 1-step VOI+EIG) — checking if 4x belief fixes Arm A's missed 1.0 pp bar!
   - Claude Arm B (Exact DP Q*) — checking if 4x belief pushes 0-search ceiling closer to Exact DP!
   - Matched-budget DP-free `heur1_bce_rank` vs. `selfplay3_bce_rank` (controlling budget vs. self-play cleanly!).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import torch
import torch.nn.functional as F

from src.corr_diagnostics import evaluate_corr_learned_belief_lookahead
from src.corr_stage2_3 import (
    PLANNER_SPECS,
    SEEDS,
    _build_exact_dp_teacher_dataset,
    _compute_exact_1step_voi_eig_targets,
    eval_planner_on_split,
    train_dp_free_corr_planner_v2,
)
from src.corr_unknown import (
    CorrBankBeliefNet,
    CorrBankPlanner,
    _col_marg_from_joint,
    _fmt_ci,
    evaluate_corr_learned_belief_1step,
    evaluate_zero_obs_cross_row_intervention,
    exact_corr_step_posterior,
    init_corr_joint_p,
    sample_corr_bank_boards,
    seed_level_paired_t_ci,
    train_corr_belief,
)
from src.verify_paired_results import crossed_seed_board_bootstrap_ci

ROOT = Path(__file__).resolve().parents[1]
ORIG_DIR = ROOT / "results" / "phase_b5_4_correlated"
OUT_4X = ROOT / "results" / "phase_b5_4_belief4x"


def _load_belief(ckpt_dir: Path, seed: int) -> tuple[CorrBankBeliefNet, torch.nn.Linear]:
    ck = torch.load(ckpt_dir / f"corr_belief-seed{seed}.pt", map_location="cpu", weights_only=True)
    bnet = CorrBankBeliefNet(d=64, ff=160, depth=3).eval()
    bnet.load_state_dict(ck["model"])
    bnet.requires_grad_(False)
    probe = torch.nn.Linear(64, 1).eval()
    probe.load_state_dict(ck["probe"])
    probe.requires_grad_(False)
    return bnet, probe


# ---------------------------------------------------------------------------
# Part 1: Train 4x (7,200-step) CorrBankBeliefNet across all 5 seeds
# ---------------------------------------------------------------------------
def _worker_train_4x_belief(seed: int) -> tuple[int, list[dict], dict]:
    torch.set_num_threads(1)
    ck_p = OUT_4X / "checkpoints" / f"corr_belief-seed{seed}.pt"
    device = torch.device("cpu")
    net, probe, rows = train_corr_belief(seed=seed, steps=7200, device=device, out_dir=OUT_4X)
    zo = evaluate_zero_obs_cross_row_intervention(net, probe, None, n_boards=1024, seed=8390001, device=device)
    zo["seed"] = seed
    return seed, rows, zo


def run_train_4x() -> None:
    OUT_4X.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print(f"Training 4x (7,200-step) CorrBankBeliefNet for all 5 seeds into {OUT_4X}...", flush=True)
    all_belief_rows: list[dict] = []
    all_zo_rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=5) as ex:
        for seed, rows, zo in ex.map(_worker_train_4x_belief, SEEDS):
            all_belief_rows.extend(rows)
            all_zo_rows.append(zo)
    p_bm = OUT_4X / "belief4x_metrics.csv"
    with p_bm.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_belief_rows[0].keys()))
        w.writeheader()
        w.writerows(all_belief_rows)
    p_zo = OUT_4X / "belief4x_zero_obs_cross_row.csv"
    with p_zo.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_zo_rows[0].keys()))
        w.writeheader()
        w.writerows(all_zo_rows)
    print(f"Finished 4x belief training for all 5 seeds in {time.perf_counter()-t0:.1f}s!", flush=True)
    for r in all_zo_rows:
        print(f"  4x Zero-Obs s={r['seed']}: probe {r['probe_trust_corrob']:.4f}->{r['probe_trust_contra']:.4f} (delta={r['delta_probe_mean']:+.4f}, conc={r['probe_sign_concordance']*100:.1f}%)", flush=True)


# ---------------------------------------------------------------------------
# Part 2: Score ALL 5 4x Belief Nets (TV drift + LB-1Step / LB-3Step / LB-DP)
# ---------------------------------------------------------------------------
@torch.no_grad()
def _measure_tv_drift_on_paths(
    bnet: CorrBankBeliefNet,
    planner_1x: CorrBankPlanner,
    bnet_1x: CorrBankBeliefNet,
    cfg: dict,
) -> list[float]:
    """Measure mean TV(p_bnet, p_exact) at t=0..budget along the exact 1x Neural0 trajectory distribution."""
    nb = int(cfg["n_boards"])
    nr = int(cfg["size"])
    bud = int(cfg["budget"])
    nbk = int(cfg["n_banks"])
    rng = torch.Generator().manual_seed(int(cfg["seed"]))
    m, cost, bank, _, _, ce, cn = sample_corr_bank_boards(
        nb, nr, nr, rng,
        cost_regime=cfg["cost_regime"], n_banks=nbk,
        k_cal_single=int(cfg["k_cal_single"]), cost_coupled=bool(cfg["cost_coupled"]),
    )
    tv_sums = [0.0] * (bud + 1)
    w_sums = [0.0] * (bud + 1)
    for i in range(nb):
        m_d = m[i:i+1]; bk_d = bank[i:i+1]; ce_d = ce[i:i+1]; cn_d = cn[i:i+1]; co_d = cost[i:i+1]
        m_rows = m[i].tolist(); costs_i = cost[i].tolist(); banks_i = bank[i].tolist()
        p0 = init_corr_joint_p(nr, banks_i, ce[i].tolist(), cn[i].tolist(), nbk)

        def walk(n0: tuple[int, ...], n1: tuple[int, ...], rem: int, jp: list[float], step: int, pw: float) -> None:
            n0_d = torch.tensor([n0], dtype=torch.long); n1_d = torch.tensor([n1], dtype=torch.long)
            _, cl_eval = bnet(m_d, bk_d, n0_d, n1_d, ce_d, cn_d, co_d)
            cp_eval = cl_eval.softmax(dim=-1)[0].tolist()
            true_cm = _col_marg_from_joint(jp, nr, nbk)
            tv_sums[step] += pw * 0.5 * sum(abs(a - b) for a, b in zip(cp_eval, true_cm))
            w_sums[step] += pw
            if rem <= 0 or all(costs_i[r] > rem for r in range(nr)):
                return
            rl1, cl1, c1, _ = bnet_1x.forward_with_cells(m_d, bk_d, n0_d, n1_d, ce_d, cn_d, co_d)
            bud_d = torch.tensor([rem], dtype=torch.long); leg_d = co_d <= bud_d[:, None]
            lg, _ = planner_1x(m_d, bk_d, n0_d, n1_d, ce_d, cn_d, c1, rl1.sigmoid(), cl1.softmax(-1), co_d, bud_d, leg_d)
            act = int(lg.masked_fill(~leg_d, -torch.inf).argmax(-1).item())
            q1, jp1, jp0_o = exact_corr_step_posterior(jp, m_rows[act], banks_i[act], nbk)
            if q1 > 1e-12:
                walk(n0, n1[:act] + (n1[act] + 1,) + n1[act + 1:], rem - costs_i[act], jp1, step + 1, pw * q1)
            if 1.0 - q1 > 1e-12:
                walk(n0[:act] + (n0[act] + 1,) + n0[act + 1:], n1, rem - costs_i[act], jp0_o, step + 1, pw * (1.0 - q1))

        walk((0,) * nr, (0,) * nr, bud, p0, 0, 1.0)
    return [tv_sums[t] / max(w_sums[t], 1e-12) for t in range(bud + 1)]


def _worker_eval_4x_suite(args: tuple) -> tuple[str, str, int, dict]:
    split_k, sname, cfg, seed, run_dp = args
    torch.set_num_threads(1)
    bnet4, _ = _load_belief(OUT_4X / "checkpoints", seed)
    bnet1, _ = _load_belief(ORIG_DIR / "checkpoints", seed)
    pln1 = CorrBankPlanner(d_cell=64, d_plan=64, ff=128, n_blocks=2).eval()
    pln1.load_state_dict(torch.load(ORIG_DIR / "checkpoints" / f"corr_planner_dp_free-seed{seed}.pt", map_location="cpu", weights_only=True)["model"])

    nb = int(cfg["n_boards"])
    nr = int(cfg["size"])
    bud = int(cfg["budget"])
    nbk = int(cfg["n_banks"])
    rng = torch.Generator().manual_seed(int(cfg["seed"]))
    m, cost, bank, _, _, ce, cn = sample_corr_bank_boards(
        nb, nr, nr, rng,
        cost_regime=cfg["cost_regime"], n_banks=nbk,
        k_cal_single=int(cfg["k_cal_single"]), cost_coupled=bool(cfg["cost_coupled"]),
    )

    bk = None if nr == 8 else 4
    lb1_list, lb3_list, lbdp_list = [], [], []
    for i in range(nb):
        r1 = evaluate_corr_learned_belief_1step(bnet4, m[i], cost[i], bank[i], ce[i], cn[i], bud, nbk, torch.device("cpu"))
        lb1_list.append(float(r1["expected_return"]))
        shared: dict = {}
        if run_dp:
            rdp = evaluate_corr_learned_belief_lookahead(bnet4, m[i], cost[i], bank[i], ce[i], cn[i], bud, nbk, bud, branch_k=None, shared_cache=shared)
            lbdp_list.append(float(rdp["expected_return"]))
        r3 = evaluate_corr_learned_belief_lookahead(bnet4, m[i], cost[i], bank[i], ce[i], cn[i], bud, nbk, 3, branch_k=bk, shared_cache=shared)
        lb3_list.append(float(r3["expected_return"]))

    tv_4x = _measure_tv_drift_on_paths(bnet4, pln1, bnet1, cfg) if split_k == "phase_b5_4_corr_dev64" else []
    tv_1x = _measure_tv_drift_on_paths(bnet1, pln1, bnet1, cfg) if split_k == "phase_b5_4_corr_dev64" else []
    out = {"lb1": lb1_list, "lb3": lb3_list, "tv_4x": tv_4x, "tv_1x": tv_1x}
    if run_dp:
        out["lbdp"] = lbdp_list
    return split_k, sname, seed, out


def run_eval_4x() -> None:
    t0 = time.perf_counter()
    manifest = json.loads((ROOT / "results" / "split_manifest.json").read_text(encoding="utf-8"))
    orig_flb = json.loads((ORIG_DIR / "corr_fitted_and_lb_boards.json").read_text(encoding="utf-8"))

    # Evaluate on dev64 (all 5 suites x 5 seeds; LB-DP on 8x8 b=4 cal1/cc; LB-3Step full on 8x8, k=4 on 12x12/9x9)
    # AND on confirm128 (all 5 suites x 5 seeds; LB-DP on 8x8 b=4 cal1/cc; LB-3Step full on 8x8, k=4 on 12x12/9x9)
    tasks = []
    for split_k in ("phase_b5_4_corr_dev64", "phase_b5_4_corr_confirm128"):
        for sname, cfg in manifest["splits"][split_k]["suites"].items():
            # LB-DP on 8x8 b=4 suites is ultra-fast (891 states = 15s total); skip 20k-state cold LB-DP here to keep eval <6 min total!
            run_dp = (int(cfg["size"]) == 8 and int(cfg["budget"]) <= 4)
            for s in SEEDS:
                tasks.append((split_k, sname, cfg, s, run_dp))

    print(f"Scoring 4x belief nets across {len(tasks)} (split, suite, seed) tasks on 5 workers...", flush=True)
    res_map: dict[str, dict[str, dict[str, dict]]] = {}
    with ProcessPoolExecutor(max_workers=5) as ex:
        futs = [ex.submit(_worker_eval_4x_suite, t) for t in tasks]
        done = 0
        for fut in as_completed(futs):
            sk, sn, s, r = fut.result()
            res_map.setdefault(sk, {}).setdefault(sn, {})[str(s)] = r
            done += 1
            if done % 10 == 0 or done == len(futs):
                print(f"  4x eval progress: {done}/{len(futs)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    rows_csv = []
    boards_out: dict[str, dict] = {}
    for split_k in ("phase_b5_4_corr_dev64", "phase_b5_4_corr_confirm128"):
        orig_raw = json.loads((ROOT / manifest["splits"][split_k]["raw_json"]).read_text(encoding="utf-8"))
        boards_out[split_k] = {}
        for sname, cfg in manifest["splits"][split_k]["suites"].items():
            nb = int(cfg["n_boards"])
            dp_m = statistics.mean(orig_raw[sname]["exact_joint_corr_dp"])
            lb1_1x_ps = [orig_raw[sname]["per_seed"]["learned_belief_1step"][str(s)] for s in SEEDS]
            lb3_1x_ps = [orig_flb["splits"][split_k][sname]["per_seed"]["lb_3step"][str(s)] for s in SEEDS]
            lb1_4x_ps = [res_map[split_k][sname][str(s)]["lb1"] for s in SEEDS]
            lb3_4x_ps = [res_map[split_k][sname][str(s)]["lb3"] for s in SEEDS]

            d3_ps = [[lb3_4x_ps[si][i] - lb3_1x_ps[si][i] for i in range(nb)] for si in range(5)]
            _, clo3, chi3 = crossed_seed_board_bootstrap_ci(d3_ps, [0.0] * nb)
            _, tlo3, thi3 = seed_level_paired_t_ci(d3_ps, [0.0] * nb)

            row = {
                "split": split_k,
                "suite": sname,
                "n_boards": nb,
                "exact_dp_ret": round(dp_m, 5),
                "lb1_1x_ret": round(statistics.mean(statistics.mean(a) for a in lb1_1x_ps), 5),
                "lb1_4x_ret": round(statistics.mean(statistics.mean(a) for a in lb1_4x_ps), 5),
                "lb3_1x_ret": round(statistics.mean(statistics.mean(a) for a in lb3_1x_ps), 5),
                "lb3_4x_ret": round(statistics.mean(statistics.mean(a) for a in lb3_4x_ps), 5),
                "delta_lb3_4x_vs_1x_pp": round((statistics.mean(statistics.mean(a) for a in lb3_4x_ps) - statistics.mean(statistics.mean(a) for a in lb3_1x_ps)) * 100.0, 3),
                "ci95_crossed_lb3_4x_vs_1x_pp": _fmt_ci(clo3, chi3),
                "ci95_seed_t_lb3_4x_vs_1x_pp": _fmt_ci(tlo3, thi3),
                "lb3_4x_per_seed": " / ".join(f"{statistics.mean(lb3_4x_ps[si])*100:.2f}%" for si in range(5)),
                "lb3_1x_per_seed": " / ".join(f"{statistics.mean(lb3_1x_ps[si])*100:.2f}%" for si in range(5)),
            }
            if "lbdp" in res_map[split_k][sname]["11"]:
                lbdp_4x_ps = [res_map[split_k][sname][str(s)]["lbdp"] for s in SEEDS]
                row["lbdp_4x_ret"] = round(statistics.mean(statistics.mean(a) for a in lbdp_4x_ps), 5)
            else:
                row["lbdp_4x_ret"] = "NA"
            if split_k == "phase_b5_4_corr_dev64":
                tv1_end = statistics.mean(res_map[split_k][sname][str(s)]["tv_1x"][-1] for s in SEEDS)
                tv4_end = statistics.mean(res_map[split_k][sname][str(s)]["tv_4x"][-1] for s in SEEDS)
                row["tv_terminal_1x"] = round(tv1_end, 4)
                row["tv_terminal_4x"] = round(tv4_end, 4)
                row["tv_terminal_4x_per_seed"] = " / ".join(f"{res_map[split_k][sname][str(s)]['tv_4x'][-1]:.3f}" for s in SEEDS)
            else:
                row["tv_terminal_1x"] = "NA"
                row["tv_terminal_4x"] = "NA"
                row["tv_terminal_4x_per_seed"] = "NA"
            rows_csv.append(row)
            boards_out[split_k][sname] = {
                "lb1_4x": [round(statistics.mean(lb1_4x_ps[si][i] for si in range(5)), 6) for i in range(nb)],
                "lb3_4x": [round(statistics.mean(lb3_4x_ps[si][i] for si in range(5)), 6) for i in range(nb)],
                "per_seed": {
                    "lb1_4x": {str(s): [round(x, 6) for x in res_map[split_k][sname][str(s)]["lb1"]] for s in SEEDS},
                    "lb3_4x": {str(s): [round(x, 6) for x in res_map[split_k][sname][str(s)]["lb3"]] for s in SEEDS},
                },
            }
            if "lbdp" in res_map[split_k][sname]["11"]:
                lbdp_4x_ps = [res_map[split_k][sname][str(s)]["lbdp"] for s in SEEDS]
                boards_out[split_k][sname]["lbdp_4x"] = [round(statistics.mean(lbdp_4x_ps[si][i] for si in range(5)), 6) for i in range(nb)]
                boards_out[split_k][sname]["per_seed"]["lbdp_4x"] = {str(s): [round(x, 6) for x in res_map[split_k][sname][str(s)]["lbdp"]] for s in SEEDS}
            print(
                f"[4x {split_k.split('_')[-1]:10s}] {sname:26s} | LB1:{row['lb1_1x_ret']*100:5.2f}->{row['lb1_4x_ret']*100:5.2f}% "
                f"| LB3:{row['lb3_1x_ret']*100:5.2f}->{row['lb3_4x_ret']*100:5.2f}% ({row['delta_lb3_4x_vs_1x_pp']:+.2f}pp, seed-t {row['ci95_seed_t_lb3_4x_vs_1x_pp']}) "
                f"| TV:{row['tv_terminal_1x']}->{row['tv_terminal_4x']} | DP:{dp_m*100:5.2f}%",
                flush=True,
            )
            if split_k == "phase_b5_4_corr_dev64":
                print(f"    1x seeds: {row['lb3_1x_per_seed']}", flush=True)
                print(f"    4x seeds: {row['lb3_4x_per_seed']} (TV: {row['tv_terminal_4x_per_seed']})", flush=True)

    p_csv = OUT_4X / "belief4x_lookahead_comparison.csv"
    with p_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_csv[0].keys()))
        w.writeheader()
        w.writerows(rows_csv)
    (OUT_4X / "belief4x_lookahead_boards.json").write_text(json.dumps(boards_out), encoding="utf-8")
    print(f"Saved {p_csv} in {time.perf_counter()-t0:.1f}s!", flush=True)


# ---------------------------------------------------------------------------
# Part 3: Downstream Planner Tests on Frozen 4x Belief Nets (Arm A, Arm B, DP-free)
# ---------------------------------------------------------------------------
def _worker_planner_on_4x(args: tuple) -> tuple[str, int, dict]:
    arm, seed, suites_dev, dp_examples = args
    torch.set_num_threads(1)
    device = torch.device("cpu")
    bnet4, _ = _load_belief(OUT_4X / "checkpoints", seed)
    t0 = time.perf_counter()

    if arm == "4x_arm_a_1step_voi_eig":
        steps = 1200
        torch.manual_seed(seed + 900)
        rng = torch.Generator().manual_seed(850000 + seed)
        planner = CorrBankPlanner(d_cell=bnet4.d, d_plan=64, ff=128, n_blocks=2).to(device)
        opt = torch.optim.AdamW(planner.parameters(), lr=0.0015, weight_decay=0.01)
        warm = 80
        for step in range(1, steps + 1):
            u = max(0.0, (step - warm) / max(steps - warm, 1))
            opt.param_groups[0]["lr"] = 0.0015 * min(step / warm, 1.0) * (0.55 + 0.45 * math.cos(math.pi * u))
            nr, b_init, creg, kc, cc = PLANNER_SPECS[step % len(PLANNER_SPECS)]
            nb = 16 if nr <= 8 else 10
            m, cost, bank, _, teps, ce, cn = sample_corr_bank_boards(nb, nr, nr, rng, creg, 2, kc, cc)
            h = torch.randint(nr, (nb,), generator=rng)
            n0 = torch.zeros((nb, nr), dtype=torch.long); n1 = torch.zeros((nb, nr), dtype=torch.long)
            bud = m.new_full((nb,), b_init); idx = torch.arange(nb)
            td = torch.randint(0, b_init, (nb,), generator=rng)
            with torch.no_grad():
                for ps in range(b_init - 1):
                    leg = cost <= bud[:, None]
                    live = (td > ps) & (leg.sum(dim=1) >= 1)
                    if not live.any(): break
                    pk = torch.rand(nb, nr, generator=rng).masked_fill(~leg, -1.0).argmax(dim=1)
                    nb_new = bud - cost[idx, pk] * live.long()
                    com = live & ((cost <= nb_new[:, None]).sum(dim=1) >= 1)
                    fl = (torch.rand(nb, generator=rng) < teps[idx, pk]).float()
                    ob = (m[idx, pk, h].float() + fl) % 2.0
                    n1[idx, pk] += (com & (ob > 0.5)).long(); n0[idx, pk] += (com & (ob <= 0.5)).long()
                    bud = torch.where(com, nb_new, bud)
                legal = cost <= bud[:, None]
                rl_now, cl_now, cells_now, _ = bnet4.forward_with_cells(m, bank, n0, n1, ce, cn, cost)
                rp_now, cp_now = rl_now.sigmoid(), cl_now.softmax(dim=-1)
                q_targ, v_targ = _compute_exact_1step_voi_eig_targets(m, cost, bank, ce, cn, n0, n1, bud)
            logits, v_pred = planner(m, bank, n0, n1, ce, cn, cells_now, rp_now, cp_now, cost, bud, legal)
            mq = q_targ.masked_fill(~legal, -1e9)
            t_prob = F.softmax((mq - mq.max(dim=1, keepdim=True).values) / 0.002, dim=-1)
            log_p = F.log_softmax(logits.masked_fill(~legal, -1e9), dim=-1)
            loss = -(t_prob * log_p.masked_fill(~legal, 0.0)).sum(dim=-1).mean() + 0.50 * F.smooth_l1_loss(v_pred, v_targ)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(planner.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        ev = eval_planner_on_split(bnet4, planner, suites_dev, device)
        ev["_train_sec"] = round(time.perf_counter() - t0, 2)
        return arm, seed, ev

    elif arm == "4x_arm_b_exact_dp":
        torch.manual_seed(seed + 900)
        rng = torch.Generator().manual_seed(870000 + seed)
        planner = CorrBankPlanner(d_cell=bnet4.d, d_plan=64, ff=128, n_blocks=2).to(device)
        opt = torch.optim.AdamW(planner.parameters(), lr=0.0015, weight_decay=0.01)
        by_nr: dict[int, list[dict]] = {}
        for ex in dp_examples:
            by_nr.setdefault(ex["nr"], []).append(ex)
        cached: list[tuple] = []
        with torch.no_grad():
            for nr, exs in sorted(by_nr.items()):
                bs = 32 if nr <= 8 else 16
                for start in range(0, len(exs), bs):
                    chunk = exs[start: start + bs]
                    if len(chunk) < 4: continue
                    m = torch.stack([e["m"] for e in chunk]); cost = torch.stack([e["cost"] for e in chunk])
                    bank = torch.stack([e["bank"] for e in chunk]); ce = torch.stack([e["ce"] for e in chunk]); cn = torch.stack([e["cn"] for e in chunk])
                    n0 = torch.stack([e["n0"] for e in chunk]); n1 = torch.stack([e["n1"] for e in chunk])
                    bud = torch.tensor([e["bud"] for e in chunk], dtype=torch.long); leg = cost <= bud[:, None]
                    q_st = torch.stack([e["q_star"] for e in chunk]); v_st = torch.tensor([e["v_star"] for e in chunk], dtype=torch.float32)
                    rl, cl, cells, _ = bnet4.forward_with_cells(m, bank, n0, n1, ce, cn, cost)
                    cached.append((m, cost, bank, ce, cn, n0, n1, bud, leg, cells, rl.sigmoid(), cl.softmax(-1), q_st, v_st))
        epochs = 24
        total_steps = epochs * len(cached)
        step_i = 0
        for _ in range(epochs):
            for bi in torch.randperm(len(cached), generator=rng).tolist():
                step_i += 1
                u = step_i / max(total_steps, 1)
                opt.param_groups[0]["lr"] = 0.0015 * min(step_i / 40.0, 1.0) * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * u)))
                m, cost, bank, ce, cn, n0, n1, bud, leg, cells, rp, cp, q_st, v_st = cached[bi]
                logits, v_pred = planner(m, bank, n0, n1, ce, cn, cells, rp, cp, cost, bud, leg)
                mq = q_st.masked_fill(~leg, -1e9)
                t_prob = F.softmax((mq - mq.max(dim=1, keepdim=True).values) / 0.005, dim=-1)
                log_p = F.log_softmax(logits.masked_fill(~leg, -1e9), dim=-1)
                loss = -(t_prob * log_p.masked_fill(~leg, 0.0)).sum(dim=-1).mean() + 0.50 * F.binary_cross_entropy_with_logits(logits[leg], q_st[leg].clamp(0.0, 1.0)) + 0.50 * F.smooth_l1_loss(v_pred, v_st)
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(planner.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
        ev = eval_planner_on_split(bnet4, planner, suites_dev, device)
        ev["_train_sec"] = round(time.perf_counter() - t0, 2)
        return arm, seed, ev

    else:
        # Matched DP-free planners on 4x belief: baseline 320x2 vs 1500x4 heur1 vs 1500x4 selfplay3
        cfg_map = {
            "4x_dpfree_320x2_heur1": ("heur1", "bce_plus_rank", 320, 180, 2, 4),
            "4x_dpfree_1500x4_heur1": ("heur1", "bce_plus_rank", 1500, 180, 4, 1),
            "4x_dpfree_1500x4_selfplay3": ("selfplay3", "bce_plus_rank", 1500, 180, 4, 1),
        }
        cm, lm, psteps, rsteps, ncand, kmc = cfg_map[arm]
        _, post_p, tel = train_dp_free_corr_planner_v2(
            bnet4, seed, device,
            continuation_mode=cm, loss_mode=lm,
            total_pi_steps=psteps, rloo_steps=rsteps, n_candidates=ncand, k_mc=kmc,
        )
        ev = eval_planner_on_split(bnet4, post_p, suites_dev, device)
        ev["_train_sec"] = tel["total_sec"]
        return arm, seed, ev


def run_planners_on_4x() -> None:
    t0 = time.perf_counter()
    manifest = json.loads((ROOT / "results" / "split_manifest.json").read_text(encoding="utf-8"))
    suites_dev = manifest["splits"]["phase_b5_4_corr_dev64"]["suites"]
    orig_dev = json.loads((ROOT / manifest["splits"]["phase_b5_4_corr_dev64"]["raw_json"]).read_text(encoding="utf-8"))

    print("Building Exact DP teacher dataset for 4x Arm B...", flush=True)
    dp_examples = _build_exact_dp_teacher_dataset(n_boards_per_spec=400, seed=860000)

    arms = [
        "4x_arm_a_1step_voi_eig",
        "4x_arm_b_exact_dp",
        "4x_dpfree_320x2_heur1",
        "4x_dpfree_1500x4_heur1",
        "4x_dpfree_1500x4_selfplay3",
    ]
    res: dict[str, dict[str, dict]] = {}
    for arm in arms:
        ta = time.perf_counter()
        tasks = [(arm, s, suites_dev, dp_examples if arm == "4x_arm_b_exact_dp" else None) for s in SEEDS]
        with ProcessPoolExecutor(max_workers=5) as ex:
            for a_name, s, ev in ex.map(_worker_planner_on_4x, tasks):
                res.setdefault(a_name, {})[str(s)] = ev
        cold_m = statistics.mean(res[arm][str(s)]["8x8_bank2_cold_b5"]["mean"] for s in SEEDS)
        cal_m = statistics.mean(res[arm][str(s)]["8x8_bank2_cal1_b4"]["mean"] for s in SEEDS)
        cc_m = statistics.mean(res[arm][str(s)]["8x8_cost_coupled_cal1_b4"]["mean"] for s in SEEDS)
        z12_m = statistics.mean(res[arm][str(s)]["12x12_zs_bank2_cal1_b4"]["mean"] for s in SEEDS)
        b3_m = statistics.mean(res[arm][str(s)]["9x9_zs_bank3_cal1_b4"]["mean"] for s in SEEDS)
        rep_m = statistics.mean(res[arm][str(s)]["8x8_bank2_cold_b5"]["step2_repeat"] for s in SEEDS)
        print(
            f"[4x Planner] {arm:28s} ({time.perf_counter()-ta:5.1f}s) | cold:{cold_m*100:5.2f}% (s2rep:{rep_m*100:4.1f}%) "
            f"| cal1:{cal_m*100:5.2f}% | cc:{cc_m*100:5.2f}% | 12x12:{z12_m*100:5.2f}% | 3bank:{b3_m*100:5.2f}%",
            flush=True,
        )

    csv_rows = []
    boards_out: dict[str, dict] = {}
    for arm in arms:
        boards_out[arm] = {}
        for sname in suites_dev:
            ps = [res[arm][str(s)][sname]["scores"] for s in SEEDS]
            base_ps = [orig_dev[sname]["per_seed"]["dp_free_corr_0search"][str(s)] for s in SEEDS]
            nb = len(ps[0])
            mv = statistics.mean(statistics.mean(a) for a in ps)
            bv = statistics.mean(statistics.mean(a) for a in base_ps)
            diff_ps = [[ps[si][i] - base_ps[si][i] for i in range(nb)] for si in range(5)]
            _, clo, chi = crossed_seed_board_bootstrap_ci(diff_ps, [0.0] * nb)
            _, tlo, thi = seed_level_paired_t_ci(diff_ps, [0.0] * nb)
            csv_rows.append({
                "arm": arm,
                "suite": sname,
                "n_boards": nb,
                "ret": round(mv, 5),
                "min_seed": round(min(statistics.mean(a) for a in ps), 5),
                "max_seed": round(max(statistics.mean(a) for a in ps), 5),
                "nn0_1x_ret": round(bv, 5),
                "delta_vs_nn0_1x_pp": round((mv - bv) * 100.0, 3),
                "ci95_crossed_vs_nn0_1x_pp": _fmt_ci(clo, chi),
                "ci95_seed_t_vs_nn0_1x_pp": _fmt_ci(tlo, thi),
                "step2_repeat_rate": round(statistics.mean(res[arm][str(s)][sname]["step2_repeat"] for s in SEEDS), 4),
            })
            boards_out[arm][sname] = {"per_seed": {str(s): [round(x, 6) for x in res[arm][str(s)][sname]["scores"]] for s in SEEDS}}

    p_csv = OUT_4X / "belief4x_planners_dev64.csv"
    with p_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    (OUT_4X / "belief4x_planners_dev64_boards.json").write_text(json.dumps(boards_out), encoding="utf-8")
    print(f"Saved {p_csv} in {time.perf_counter()-t0:.1f}s!", flush=True)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _worker_save_gen0(args: tuple) -> tuple[int, str, int, str, float, dict]:
    seed, suites_dev = args
    torch.set_num_threads(1)
    device = torch.device("cpu")
    bpath = OUT_4X / "checkpoints" / f"corr_belief-seed{seed}.pt"
    bnet4, _ = _load_belief(OUT_4X / "checkpoints", seed)
    t0 = time.perf_counter()
    pre_p, post_p, tel, opt_pi_sd, opt_rl_sd = train_dp_free_corr_planner_v2(
        bnet4,
        seed,
        device,
        continuation_mode="heur1",
        loss_mode="bce_plus_rank",
        total_pi_steps=320,
        rloo_steps=180,
        n_candidates=2,
        k_mc=4,
        return_optimizers=True,
    )
    ev = eval_planner_on_split(bnet4, post_p, suites_dev, device)
    ck_path = OUT_4X / "checkpoints" / f"corr_planner_4x_gen0-seed{seed}.pt"
    payload = {
        "seed": seed,
        "role": "stage1_exit_gen0_frozen_start",
        "arm": "4x_dpfree_320x2_heur1",
        "belief_checkpoint": str(bpath.relative_to(ROOT)),
        "belief_sha256": _sha256_file(bpath),
        "config": {
            "continuation_mode": "heur1",
            "loss_mode": "bce_plus_rank",
            "total_pi_steps": 320,
            "rloo_steps": 180,
            "n_candidates": 2,
            "k_mc": 4,
            "torch_num_threads": 1,
            "pytorch_version": str(torch.__version__),
        },
        "params": sum(p.numel() for p in post_p.parameters()),
        "telemetry": tel,
        "model": {k: v.detach().cpu() for k, v in post_p.state_dict().items()},
        "pre_rloo_model": {k: v.detach().cpu() for k, v in pre_p.state_dict().items()},
        "optimizer_pi": opt_pi_sd,
        "optimizer_rloo": opt_rl_sd,
    }
    torch.save(payload, ck_path)
    return (
        seed,
        str(ck_path.relative_to(ROOT)),
        ck_path.stat().st_size,
        _sha256_file(ck_path),
        round(time.perf_counter() - t0, 2),
        ev,
    )


def run_save_gen0() -> None:
    """Reproduce, freeze, save (with optimizer state), verify, and hash exact 4x Gen 0 planner pairs."""
    t0 = time.perf_counter()
    manifest = json.loads((ROOT / "results" / "split_manifest.json").read_text(encoding="utf-8"))
    suites_dev = manifest["splits"]["phase_b5_4_corr_dev64"]["suites"]
    archived = json.loads((OUT_4X / "belief4x_planners_dev64_boards.json").read_text(encoding="utf-8"))[
        "4x_dpfree_320x2_heur1"
    ]

    results: dict[int, dict] = {}
    new_hashes: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=5) as ex:
        for seed, rel_p, nbytes, h_hex, dt, ev in ex.map(_worker_save_gen0, [(s, suites_dev) for s in SEEDS]):
            results[seed] = ev
            new_hashes[rel_p] = {"bytes": nbytes, "sha256": h_hex}
            print(
                f"Saved {rel_p} ({nbytes} B, sha256={h_hex[:16]}..., {dt}s) | cold={ev['8x8_bank2_cold_b5']['mean']*100:.4f}%",
                flush=True,
            )

    max_board_diff = 0.0
    for sname in suites_dev:
        for s in SEEDS:
            got = results[s][sname]["scores"]
            exp = archived[sname]["per_seed"][str(s)]
            for a, b in zip(got, exp):
                max_board_diff = max(max_board_diff, abs(a - b))
    cold_mean = statistics.mean(results[s]["8x8_bank2_cold_b5"]["mean"] for s in SEEDS) * 100.0
    print(
        f"GEN0 VERIFIED: cold_mean={cold_mean:.6f}% | max_board_diff_vs_archived={max_board_diff:.2e} ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )
    assert max_board_diff < 1e-5, f"Gen 0 reproduction mismatch: {max_board_diff}"

    hp = ROOT / "results" / "checkpoint_hashes.json"
    hdata = json.loads(hp.read_text(encoding="utf-8"))
    for rel_p, entry in new_hashes.items():
        hdata["checkpoints"][rel_p] = entry
    hdata["total_checkpoints"] = len(hdata["checkpoints"])
    hp.write_text(json.dumps(hdata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Updated {hp} -> total_checkpoints={hdata['total_checkpoints']}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["train", "eval", "planners", "gen0", "all"], required=True)
    args = ap.parse_args()
    if args.step in ("train", "all"):
        run_train_4x()
    if args.step in ("eval", "all"):
        run_eval_4x()
    if args.step in ("planners", "all"):
        run_planners_on_4x()
    if args.step in ("gen0", "all"):
        run_save_gen0()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
