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
from .build_cache import EncodedContexts, StaticInputs, load_library
from .selector import branch_scores, validation_score
from .trainer import draw_task, optimization_step


def digest(priors) -> str:
    sha = hashlib.sha256()
    for wrapper in (priors.protein, priors.rna):
        for param in wrapper.prior.model.parameters():
            sha.update(param.detach().cpu().contiguous().numpy().tobytes())
    return sha.hexdigest()


@torch.no_grad()
def calibrate(model, priors, root, ids, device, static) -> None:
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
    for key, value in rna["state"].items():
        if key.startswith("adapters.1."):
            protein["state"][key] = value
    temporary = output.with_suffix(".partial")
    torch.save(protein, temporary)
    temporary.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--site-steps", type=int, default=2)
    parser.add_argument("--validation-count", type=int, default=0)
    parser.add_argument("--validation-dir", type=Path)
    parser.add_argument("--limit-train", type=int, help="Optional subset size for smoke or data-efficiency runs")
    parser.add_argument("--subset-ids", type=Path, help="Optional JSONL list of training complex_ids")
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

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

    opts = ModelOptions(site_steps=args.site_steps, rounds=args.rounds)
    conformers = load_library(args.root / "weights/prmpnn/conformers.pt", device)
    model = PRMPNN(conformers, opts).to(device)
    priors = PriorsBundle.load(device)
    before = digest(priors)
    contexts = EncodedContexts(args.root / "cache/encoded", priors, device)
    rng = random.Random(args.seed)
    optimizer = torch.optim.AdamW([
        {"params": model.adapters[0].parameters(), "lr": 0.0009, "weight_decay": 0.02},
        {"params": model.adapters[1].parameters(), "lr": 0.00065, "weight_decay": 0.03},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=0.00009)
    static = StaticInputs(contexts, device)
    val_static = StaticInputs(contexts, device, budget_gib=2)
    best = {}
    args.output.parent.mkdir(parents=True, exist_ok=True)

    calibrate(model, priors, args.root, ids, device, static)
    print(json.dumps({
        "stage": "train", "complexes": len(ids), "parameters": model.parameter_count(),
        "seconds": time.monotonic() - start,
    }), flush=True)

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.monotonic()
        order = ids[:]
        rng.shuffle(order)
        for n, cid in enumerate(order, 1):
            if cid not in static.structures:
                static.structures[cid] = read_complex(args.root / "data/complexes/train" / f"{cid}.pt")
            struct = static.structures[cid].to(device)
            ctx, fields = static.get(struct, model)
            task = draw_task(struct, rng)
            loss, grad, shifts = optimization_step(model, priors, struct, task, ctx, optimizer, rng, fields=fields)
            if n == 1 or n % 20 == 0 or n == len(order):
                print(json.dumps({
                    "epoch": epoch, "done": n, "loss": loss, "gradient": grad,
                    "shift_by_round": shifts, "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
                    "seconds": time.monotonic() - start,
                }), flush=True)
        print(json.dumps({
            "epoch": epoch, "train_seconds": time.monotonic() - epoch_start,
            "cache_count": len(static.encoded), "cache_gib": sum(static.bytes) / 2**30,
        }), flush=True)
        scheduler.step()
        if args.validation_dir is not None and epoch % 2 == 0:
            args.validation_dir.mkdir(parents=True, exist_ok=True)
            path = args.output.with_stem(args.output.stem + f"_epoch{epoch}")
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
        assembled = args.output.with_stem(args.output.stem + "_assembled")
        assemble(best, assembled)
        report = args.validation_dir / "assembled_final.json"
        data = evaluate(args.root, "val", assembled, (0, 1), report, device, count=args.validation_count, static=val_static)
        trials = [(validation_score(data["summary"]), assembled)]
        for ep in range(2, args.epochs + 1, 2):
            ep_ck = args.output.with_stem(args.output.stem + f"_epoch{ep}")
            ep_rep = args.validation_dir / f"epoch_{ep}.json"
            if ep_rep.exists():
                ep_data = json.loads(ep_rep.read_text())
                trials.append((validation_score(ep_data["summary"]), ep_ck))
        winner = max(trials, key=lambda x: x[0])
        shutil.copyfile(winner[1], args.output)
    else:
        save_model(model, args.output)

    if digest(priors) != before:
        raise RuntimeError("frozen prior changed")
    print(json.dumps({"done": str(args.output), "seconds": time.monotonic() - start}), flush=True)


if __name__ == "__main__":
    main()
