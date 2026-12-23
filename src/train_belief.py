"""Phase A: Belief Updating Pretraining (Flat Causal vs. 2D Axial Transformer).

Supports natural conditional draws and unbiased probability-weighted counterfactual twins,
plus zero-shot size transfer (10x10, 12x12) and unseen Boolean-family (XOR/Majority) diagnostics.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from src.envs import (
    K,
    device_for,
    exact_posterior,
    generate_boolean_families,
    make_examples,
    sample_boolean_boards,
    sample_natural_eval,
    sample_pairs,
    sync_device,
)
from src.models import BeliefNetwork


def belief_loss_fn(model: BeliefNetwork, batch, aux_weight: float) -> torch.Tensor:
    m, a, obs, y, h, w = batch
    rows, cols = model(m, a, obs)
    keep = (obs < 0).float()
    bce = (F.binary_cross_entropy_with_logits(rows, y, reduction="none") * keep).sum(-1) / keep.sum(-1)
    if aux_weight > 0.0:
        bce = bce + aux_weight * F.cross_entropy(cols, h, reduction="none")
    return (w * bce).sum() / w.sum()


@torch.no_grad()
def evaluate_belief(
    model: BeliefNetwork,
    device: torch.device,
    n: int,
    t: int = 2,
    k: int = K,
    boards_override: torch.Tensor | None = None,
    eval_seed: int = 70401,
) -> dict[str, float | int]:
    model.eval()

    def predict(m: torch.Tensor, a: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [
                model(mi.to(device), ai.to(device), oi.to(device))[0].cpu()
                for mi, ai, oi in zip(m.split(64), a.split(64), obs.split(64))
            ]
        )

    if boards_override is not None:
        rng = torch.Generator().manual_seed(eval_seed)
        m = boards_override[:n]
        secret = torch.randint(k, (len(m),), generator=rng)
        acts = torch.rand(len(m), k, generator=rng).argsort(1)[:, :t]
        m, a, obs = make_examples(m, acts, secret)[:3]
    else:
        m, a, obs = sample_natural_eval(n, t, k, seed=eval_seed)

    p, _ = exact_posterior(m, obs)
    logits = predict(m, a, obs)
    unseen = obs < 0

    def risk(q: torch.Tensor) -> float:
        return F.binary_cross_entropy(q[unseen], p[unseen]).item()

    blind = risk(m.float().mean(-1))
    bayes = risk(p)
    learned = F.binary_cross_entropy_with_logits(logits[unseen], p[unseen]).item()
    gap = (blind - learned) / max(blind - bayes, 1e-9)
    result: dict[str, float | int] = dict(blind=blind, exact=bayes, learned=learned, gap=gap)

    if t > 0:
        changed = obs.scatter(1, a[:, -1:], 1 - obs.gather(1, a[:, -1:]))
        p2, feasible = exact_posterior(m, changed)
        delta = p2 - p
        use = feasible[:, None] & unseen & (delta.abs() >= 0.2)
        if use.any():
            pred_delta = predict(m, a, changed).sigmoid() - logits.sigmoid()
            result["direction"] = ((delta[use] * pred_delta[use]) > 0).float().mean().item()
            result["delta_mae"] = (delta[use] - pred_delta[use]).abs().mean().item()
            result["informative_rows"] = int(use.sum().item())

    r = torch.arange(k).roll(3)
    c = torch.arange(k).flip(0)
    shifted = predict(m[:64, r][:, :, c], r.argsort()[a[:64]], obs[:64, r])
    result["perm_max"] = (shifted.sigmoid() - logits[:64, r].sigmoid()).abs().max().item()
    model.train()
    return result


def train_seed(opt, device: torch.device, arch: str, sampler: str, seed: int) -> dict:
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(8000 + seed)
    model = BeliefNetwork(arch, opt.size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=opt.lr, weight_decay=0.01)

    tag = f"{arch}-{sampler}-{seed}"
    out_dir = Path(opt.out)
    ckpt = out_dir / f"{tag}.pt"
    fields: dict = dict(
        arch=arch,
        sampling=sampler,
        seed=seed,
        aux=opt.aux,
        params=sum(p.numel() for p in model.parameters()),
    )

    start_step = 0
    elapsed = 0.0
    if opt.resume and ckpt.exists():
        saved = torch.load(ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        start_step = saved["step"]
        rng.set_state(saved["rng"])
        elapsed = saved["elapsed"]

    warm = max(1, round(opt.steps * 0.05))
    sync_device(device)
    start = time.perf_counter()

    for i in range(start_step, opt.steps):
        u = max(0.0, (i + 1 - warm) / max(opt.steps - warm, 1))
        mult = min((i + 1) / warm, 1.0) * (0.55 + 0.45 * math.cos(math.pi * u))
        optimizer.param_groups[0]["lr"] = opt.lr * mult

        batch = tuple(x.to(device) for x in sample_pairs(rng, opt.batch, i % 4, sampler == "twins"))
        optimizer.zero_grad(set_to_none=True)
        loss = belief_loss_fn(model, batch, opt.aux)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if (i + 1) % opt.every == 0 or (i + 1) == opt.steps:
            sync_device(device)
            elapsed += time.perf_counter() - start
            if not math.isfinite(grad.item() + loss.item()):
                raise RuntimeError("Nonfinite loss or gradients")
            rec = dict(
                step=i + 1,
                last_batch_loss=loss.item(),
                grad=grad.item(),
                lr=optimizer.param_groups[0]["lr"],
                train_sec=elapsed,
                **evaluate_belief(model, device, min(256, opt.dev)),
            )
            with (out_dir / f"{tag}.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            if opt.save:
                tmp = ckpt.with_suffix(".tmp")
                torch.save(
                    dict(
                        model=model.state_dict(),
                        optimizer=optimizer.state_dict(),
                        step=i + 1,
                        rng=rng.get_state(),
                        elapsed=elapsed,
                    ),
                    tmp,
                )
                tmp.replace(ckpt)
            sync_device(device)
            start = time.perf_counter()

    metrics = evaluate_belief(model, device, opt.dev)
    fields.update(train_sec=elapsed, **metrics)

    if opt.transfer and model.axial:
        familiar_rules, ood_rules = generate_boolean_families()
        fam_m, _ = sample_boolean_boards(familiar_rules, 512, seed=91001)
        ood_m, _ = sample_boolean_boards(ood_rules, 512, seed=92001)
        transfer = {
            "size_10x10": evaluate_belief(model, device, opt.dev, k=10),
            "size_12x12": evaluate_belief(model, device, opt.dev, k=12),
            "bool_and_or_not": evaluate_belief(model, device, 512, boards_override=fam_m, eval_seed=91002),
            "bool_xor_majority_ood": evaluate_belief(model, device, 512, boards_override=ood_m, eval_seed=92002),
        }
        (out_dir / f"{tag}-transfer.json").write_text(json.dumps(transfer, indent=2), encoding="utf-8")

    print(
        f"{tag:22s} | NLL {metrics['learned']:.5f} | gap {100 * metrics['gap']:5.1f}% | "
        f"dir {100 * metrics.get('direction', 0.0):5.1f}% | perm {metrics['perm_max']:.1e} | {elapsed:.2f}s",
        flush=True,
    )
    return fields


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arch", choices=["flat", "axial"], nargs="+", default=["flat", "axial"])
    p.add_argument("--sampling", choices=["natural", "twins"], nargs="+", default=["natural", "twins"])
    p.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    p.add_argument("--steps", type=int, default=384)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--size", choices=["small", "large"], default="small")
    p.add_argument("--dev", type=int, default=1024)
    p.add_argument("--every", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.0003)
    p.add_argument("--aux", type=float, default=0.25)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", choices=["auto", "mps", "cuda", "cpu"], default="auto")
    p.add_argument("--out", default="results/phase_a")
    p.add_argument("--save", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--transfer", action="store_true")
    opt = p.parse_args(argv)

    if opt.batch % 2 or min(opt.batch, opt.steps, opt.every, opt.dev, opt.threads) < 1 or opt.dev < 64:
        p.error("Use positive counts, an even batch, and at least 64 development boards.")
    if opt.resume and not opt.save:
        p.error("--resume requires --save")

    torch.set_num_threads(opt.threads)
    device = device_for(opt.device)
    out_dir = Path(opt.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    conf = dict(
        vars(opt),
        resume=False,
        backend=str(device),
        python=platform.python_version(),
        torch=str(torch.__version__),
    )
    meta_path = out_dir / "config.json"
    if opt.resume:
        if not meta_path.exists() or json.loads(meta_path.read_text(encoding="utf-8")) != conf:
            p.error("Resume requires matching original flags, device, and software versions.")
    else:
        meta_path.write_text(json.dumps(conf, indent=2), encoding="utf-8")
    print("Phase A config:", json.dumps(conf), flush=True)

    rows = []
    for arch in opt.arch:
        for sampler in opt.sampling:
            for seed in opt.seeds:
                row = train_seed(opt, device, arch, sampler, seed)
                rows.append(row)
                tmp = out_dir / "metrics.tmp"
                with tmp.open("w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=list(row.keys()))
                    w.writeheader()
                    w.writerows(rows)
                tmp.replace(out_dir / "metrics.csv")
            gaps = [r["gap"] for r in rows if r["arch"] == arch and r["sampling"] == sampler]
            avg = sum(gaps) / len(gaps)
            ok = len(set(opt.seeds)) >= 3 and min(gaps) > 0 and avg >= 0.5
            print(f"SUMMARY {arch:5s} {sampler:7s} | avg gap {avg * 100:5.1f}% | {'PASS' if ok else 'NO PASS'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
