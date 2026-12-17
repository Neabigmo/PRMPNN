"""Train PRMPNN on Train-1641 and select optimal branch epochs on Val-205."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import shutil
import time

import torch

from data_pipeline.splits import SplitManifests
from data_pipeline.structures import read_complex
from evaluation.evaluate_prmpnn import evaluate, save_model
from prmpnn import PRMPNN, PriorsBundle
from prmpnn.inference import decode, pin, prepare
from prmpnn.model import ModelOptions
from prmpnn.physics import ACTIVE_GATE, FEATURE_COUNT, GEOMETRY_COUNT, features
from .build_cache import EncodedContexts, StaticInputs, load_library, fit_library
from .selector import branch_scores, validation_score, passes_validation
from evaluation.metrics import cluster_ci
from .trainer import draw_task, optimization_step


def digest(priors) -> str:
    sha = hashlib.sha256()
    for wrapper in (priors.protein, priors.rna):
        for param in wrapper.prior.model.parameters():
            sha.update(param.detach().cpu().contiguous().numpy().tobytes())
    return sha.hexdigest()


@torch.no_grad()
def calibrate(model, priors, root, ids, device, static, field_transform=None) -> None:
    squares = [torch.zeros(1, FEATURE_COUNT, device=device) for _ in range(2)]
    counts = [0, 0]
    geom_sq = torch.zeros(2, 1, GEOMETRY_COUNT, device=device)
    geom_count = [0, 0]
    for cid in random.Random(3367).sample(ids, min(32, len(ids))):
        if cid not in static.structures:
            static.structures[cid] = read_complex(root / "data/complexes/train" / f"{cid}.pt")
        s = static.structures[cid].to(device)
        task = draw_task(s, random.Random(cid))
        ctx, fields = static.get(s, model)
        if field_transform is not None:
            fields = field_transform(fields)
        p = prepare(model, priors, s, task, ctx, fields)
        q = tuple(pin(p.tokens[i], p.visible[i], decode(p, i, p.tokens[i], p.visible[i]).softmax(-1)) for i in (0, 1))
        for i, field in enumerate(p.fields):
            geom = field.geometry[field.gate > ACTIVE_GATE]
            geom_sq[i] += geom.square().sum(0)
            geom_count[i] += len(geom)
            for ix in torch.where(field.gate > ACTIVE_GATE)[0].split(12):
                if not len(ix):
                    continue
                raw = features(field, p.fields[1 - i], q[i], q[1 - i], ix)
                valid = field.conformer_ok[ix]
                squares[i] += (raw.square() * valid[..., None]).sum((0, 1, 2))
                counts[i] += int(valid.sum())
    for i, adapter in enumerate(model.adapters):
        adapter.geom_scale.copy_((geom_sq[i] / max(geom_count[i], 1)).sqrt().clamp_min(0.05))
    for adapter, sum_sq, count in zip(model.adapters, squares, counts):
        if count == 0:
            raise RuntimeError("no valid training conformer features")
        adapter.fit_scale((sum_sq / count).sqrt())


def assemble(best: dict, output: Path) -> None:
    protein = torch.load(best["protein"]["path"], map_location="cpu", weights_only=True)
    rna = torch.load(best["rna"]["path"], map_location="cpu", weights_only=True)
    if protein["options"] != rna["options"] or any(
        not torch.equal(value, rna["state"][key]) for key, value in protein["state"].items()
        if not key.startswith("adapters.")
    ):
        raise ValueError("Incompatible branch configurations or templates")
    for key, value in rna["state"].items():
        if key.startswith("adapters.1."):
            protein["state"][key] = value
    temporary = output.with_suffix(".partial")
    torch.save(protein, temporary)
    temporary.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--config", type=Path, help="Optional JSON config (e.g. configs/pose_attention.json)")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--rounds", type=int)
    parser.add_argument("--site-steps", type=int)
    parser.add_argument("--validation-count", type=int, default=0)
    parser.add_argument("--validation-dir", type=Path)
    parser.add_argument("--limit-train", type=int, help="Optional subset size for smoke or data-efficiency runs")
    parser.add_argument("--subset-ids", type=Path, help="Optional JSONL list of training complex_ids")
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    cfg_path = args.config if args.config is not None else (args.root / "configs/default.json")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    epochs = args.epochs if args.epochs is not None else int(cfg.get("epochs", 6))
    rounds = args.rounds if args.rounds is not None else int(cfg.get("rounds", 2))
    site_steps = args.site_steps if args.site_steps is not None else int(cfg.get("site_steps", 2))
    grad_accum = max(1, int(cfg.get("grad_accum", 1)))
    p_cfg, r_cfg = cfg["protein"], cfg["rna"]

    start = time.monotonic()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    device = torch.device("cuda")
    torch.manual_seed(args.seed)

    if args.subset_ids is not None:
        ids = [json.loads(line)["complex_id"] for line in args.subset_ids.read_text().splitlines() if line.strip()]
    else:
        ids = SplitManifests(args.root).rows("train")
    if args.limit_train is not None:
        ids = ids[:args.limit_train]

    train_ids = SplitManifests(args.root).rows("train")
    if not ids or len(ids) != len(set(ids)) or not set(ids) <= set(train_ids):
        raise ValueError("Training IDs must uniquely belong to Train")
    if args.output.name == "prmpnn.pt" and (len(ids) != len(train_ids) or args.validation_count
                                            or not args.validation_dir or epochs < 2 or epochs % 2):
        raise ValueError("Formal output requires full train and validation with even epochs")
    # Descriptive architecture keys in the config are validated against the
    # implementation constants they describe; they are not tuneable switches,
    # because tensor layouts and trained weights depend on them.
    from prmpnn.physics import PARTNER_CATEGORIES
    if int(cfg.get("partner_categories", PARTNER_CATEGORIES)) != PARTNER_CATEGORIES:
        raise ValueError("partner_categories is an architecture constant of the implementation, not a tuneable config key")
    if cfg.get("partner_conformers", "all_collision_free") != "all_collision_free":
        raise ValueError("partner_conformers is an architecture constant of the implementation, not a tuneable config key")
    # Context cache budgets are per-process memory. On a memory-capped container
    # several processes each caching up to their budget can collectively exceed
    # the limit and get the largest one SIGKILLed (the historical exit-137
    # failure mode). Budgets are validated against the container limit when one
    # is detectable; the check is skipped where cgroups are unavailable.
    from training.build_cache import container_memory_bytes
    total_budget_gib = int(cfg.get("train_context_budget_gib", 35)) + int(cfg.get("val_context_budget_gib", 2))
    container = container_memory_bytes()
    if container is not None:
        # Reserve headroom for the python processes, model, activations, CUDA
        # context, system page cache and packaging. 10 GiB is conservative for
        # this workload on a single GPU; document any tighter fit explicitly.
        headroom_gib = 10
        if total_budget_gib + headroom_gib > container / 2**30:
            raise ValueError(
                f"context cache budgets ({total_budget_gib} GiB) plus {headroom_gib} GiB headroom "
                f"exceed the container memory limit ({container / 2**30:.1f} GiB); lower "
                "train_context_budget_gib in the config rather than risking an OOM kill"
            )
    opts = ModelOptions.from_config(cfg, rounds=rounds, site_steps=site_steps)
    src_conf = args.output.parent / "conformers.pt"
    if args.output.parent.exists() and any(args.output.parent.iterdir()):
        raise FileExistsError("Use an empty staging directory to keep released weights and templates together")
    # The validation scratch directory receives epoch candidates and seals; the
    # same hygiene applies there or stale candidates from earlier runs could be
    # mistaken for this run's evidence.
    if args.validation_dir and args.validation_dir.exists() and any(args.validation_dir.iterdir()):
        raise FileExistsError("Use an empty validation directory to keep epoch candidates unambiguous")
    fit_library(args.root, src_conf, ids)
    if args.validation_dir is not None:
        # Epoch candidates are evaluated beside their own conformer library:
        # load_model resolves conformers.pt next to the checkpoint path, so the
        # validation staging directory needs a copy of this run's fit.
        args.validation_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src_conf, args.validation_dir / "conformers.pt")
    conformers = load_library(src_conf, device)
    model = PRMPNN(conformers, opts).to(device)
    priors = PriorsBundle.load(device)
    before = digest(priors)
    contexts = EncodedContexts(args.root / "cache/encoded", priors, device)
    rng = random.Random(args.seed)
    optimizer = torch.optim.AdamW([
        {"params": model.adapters[0].parameters(), "lr": float(p_cfg["learning_rate"]), "weight_decay": float(p_cfg["weight_decay"])},
        {"params": model.adapters[1].parameters(), "lr": float(r_cfg["learning_rate"]), "weight_decay": float(r_cfg["weight_decay"])},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.00008)
    static = StaticInputs(contexts, device, budget_gib=int(cfg.get("train_context_budget_gib", 35)))
    val_static = StaticInputs(contexts, device, budget_gib=int(cfg.get("val_context_budget_gib", 2)))
    best = {}
    args.output.parent.mkdir(parents=True, exist_ok=True)

    calibrate(model, priors, args.root, ids, device, static)
    print(json.dumps({
        "stage": "train", "config": str(cfg_path), "complexes": len(ids),
        "parameters": model.parameter_count(), "grad_accum": grad_accum,
        "seconds": time.monotonic() - start,
    }), flush=True)

    grad_clips = (float(p_cfg.get("gradient_clip", 1.4)), float(r_cfg.get("gradient_clip", 1.0)))
    for epoch in range(1, epochs + 1):
        epoch_start = time.monotonic()
        order = ids[:]
        rng.shuffle(order)
        for n, cid in enumerate(order, 1):
            if cid not in static.structures:
                static.structures[cid] = read_complex(args.root / "data/complexes/train" / f"{cid}.pt")
            struct = static.structures[cid].to(device)
            ctx, fields = static.get(struct, model)
            task = draw_task(struct, rng)
            is_zero = ((n - 1) % grad_accum == 0)
            is_step = (n % grad_accum == 0) or (n == len(order))
            rem = ((len(order) - 1) % grad_accum) + 1 if (n > len(order) - ((len(order) - 1) % grad_accum + 1) and len(order) % grad_accum != 0) else grad_accum
            loss, grad, shifts = optimization_step(
                model, priors, struct, task, ctx, optimizer, rng, fields=fields,
                grad_scale=1.0 / rem, zero_grad=is_zero, step=is_step, grad_clips=grad_clips,
            )
            if n == 1 or n % 20 == 0 or n == len(order):
                print(json.dumps({
                    "epoch": epoch, "done": n, "loss": loss, "gradient": grad,
                    "shift_by_round": shifts, "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
                    "seconds": time.monotonic() - start,
                }), flush=True)
        print(json.dumps({
            "epoch": epoch, "train_seconds": time.monotonic() - epoch_start,
            "cache_count": len(static.encoded), "cache_gib": sum(static.bytes) / 2**30,
            # Resident entries and capacity alone say nothing about effectiveness;
            # the hit/miss counters are what diagnose a misconfigured budget.
            "cache_hits": static.hits, "cache_misses": static.misses,
        }), flush=True)
        scheduler.step()
        if args.validation_dir is not None and epoch % 2 == 0:
            args.validation_dir.mkdir(parents=True, exist_ok=True)
            path = args.validation_dir / f"candidate_epoch{epoch}.pt"
            save_model(model, path)
            torch.cuda.empty_cache()
            out = args.validation_dir / f"epoch_{epoch}.json"
            data = evaluate(args.root, "val", path, (0, 1), out, device, count=args.validation_count, static=val_static)
            rank = validation_score(data["summary"])
            print(json.dumps({"epoch": epoch, "validation_score": rank, "val_complexes": len(data["cids"])}), flush=True)
            for side, score in branch_scores(data["summary"]).items():
                if side not in best or tuple(score) > tuple(best[side]["score"]):
                    best[side] = {"path": str(path), "score": score, "epoch": epoch}

    if best and args.validation_dir is not None:
        assembled = args.validation_dir / "candidate_assembled.pt"
        assemble(best, assembled)
        report = args.validation_dir / "assembled_final.json"
        data = evaluate(args.root, "val", assembled, (0, 1), report, device, count=args.validation_count, static=val_static)
        trials = [(validation_score(data["summary"]), assembled, data, {k: v["epoch"] for k, v in best.items()})]
        for ep in range(2, epochs + 1, 2):
            ep_ck = args.validation_dir / f"candidate_epoch{ep}.pt"
            ep_rep = args.validation_dir / f"epoch_{ep}.json"
            if ep_rep.exists():
                ep_data = json.loads(ep_rep.read_text())
                trials.append((validation_score(ep_data["summary"]), ep_ck, ep_data, {"protein": ep, "rna": ep}))
        win_score, win_path, win_data, win_epochs = max(trials, key=lambda x: x[0])
        if digest(priors) != before:
            raise RuntimeError("frozen prior changed")
        if args.output.name == "prmpnn.pt":
            from collections import defaultdict
            from statistics import mean
            by_cid = defaultdict(lambda: defaultdict(list))
            for row in win_data["records"]:
                if row["region"] == "interface_5A" and row["condition"].endswith("/rna"):
                    by_cid[row["complex_id"]][row["condition"]].append(row["delta_pp"])
            averages = {cid: mean(mean(v) for v in groups.values()) for cid, groups in by_cid.items()}
            rna_point, ci, _ = cluster_ci(averages, SplitManifests(args.root).components())
            rows = {k: v["interface_5A"] for k, v in win_data["summary"].items()}
            if set(win_data["cids"]) != set(SplitManifests(args.root).rows("val")) or not passes_validation(rows, {"ci95_pp": ci, "delta_pp": rna_point}):
                raise ValueError("Selected model did not pass full validation")
        shutil.copyfile(win_path, args.output)
        if args.output.name == "prmpnn.pt" and len(win_data["cids"]) == 205:
            sha = hashlib.sha256(args.output.read_bytes()).hexdigest()
            seal_payload = {
                "split": "val",
                "source_count": len(win_data["cids"]),
                "sha256": sha,
                "score": list(win_score),
                "validation": win_data["summary"],
            }
            (args.output.parent / "validation_seal.json").write_text(json.dumps(seal_payload, indent=2), encoding="utf-8")
            p_params = sum(p.numel() for p in model.adapters[0].parameters() if p.requires_grad)
            r_params = sum(p.numel() for p in model.adapters[1].parameters() if p.requires_grad)
            summary_payload = {
                "architecture": "PRMPNN (asymmetric: cross-chain pose-attention protein adapter + compact RNA physical core)",
                "options": {**{k: getattr(opts, k) for k in opts.__dataclass_fields__}, "grad_accum": grad_accum},
                "trainable_parameters": {"protein": p_params, "rna": r_params, "total": p_params + r_params},
                "selected_branch_epochs": win_epochs,
                "train_complexes": len(ids),
                "val_complexes": len(win_data["cids"]),
                "input_mode": "backbone_only",
                "checkpoint_sha256": sha,
                "validation": win_data["summary"],
                # Cache effectiveness belongs in the persisted summary, not only
                # in the epoch log stream: a misconfigured memory budget is only
                # diagnosable post-hoc through these counters.
                "cache": {
                    "train_hits": static.hits, "train_misses": static.misses,
                    "val_hits": val_static.hits, "val_misses": val_static.misses,
                    "resident_entries": len(static.encoded),
                    "resident_gib": round(sum(static.bytes) / 2**30, 3),
                },
            }
            (args.output.parent / "training_summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    else:
        save_model(model, args.output)

    if digest(priors) != before:
        raise RuntimeError("frozen prior changed")
    print(json.dumps({"done": str(args.output), "seconds": time.monotonic() - start}), flush=True)


if __name__ == "__main__":
    main()
