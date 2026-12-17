"""Evaluate a validation candidate or the sealed final PRMPNN checkpoint."""
import argparse
from dataclasses import asdict, replace
import hashlib
import json
import random
import time
from pathlib import Path

import torch

from data_pipeline.splits import SplitManifests
from data_pipeline.structures import read_complex
from data_pipeline.tasks import benchmark_seed, seed_for, task_for
from prmpnn import PRMPNN, PriorsBundle, design_complex
from prmpnn.inference import direct_prior
from prmpnn.model import ModelOptions
from training.build_cache import EncodedContexts, load_library
from .metrics import paired_metrics, summary
from .readout_labels import load_labels


PRIMARY = (("protein_only", "protein_first"), ("rna_only", "rna_first"), ("joint", "joint_random"))
EXTENDED = PRIMARY + (("joint", "alternating"), ("joint", "rna_first"))


def task_specs():
    for scope, settings, seeds in (
        ("global", PRIMARY, (20261190,)),
        ("interface_region", EXTENDED, (20261190, 20261191, 20261192)),
    ):
        for task, policy in settings:
            for seed in (seeds if policy == "joint_random" else seeds[:1]):
                yield scope, task, policy, seed


def load_model(checkpoint, device):
    path = Path(checkpoint)
    data = torch.load(path, map_location=device, weights_only=True)
    library = load_library(path.parent / "conformers.pt", device)
    valid_fields = set(ModelOptions.__dataclass_fields__.keys())
    raw_opts = {k: v for k, v in data.get("options", {}).items() if k in valid_fields}
    model = PRMPNN(library, ModelOptions(**raw_opts)).to(device)
    for name, value in vars(library).items():
        if not torch.equal(value, data["state"][name]):
            raise ValueError(f"Checkpoint and external conformer library differ: {name}")
    model.load_state_dict(data["state"])
    return model.eval()


def save_model(model, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"options": asdict(model.options), "state": model.state_dict()}, path)


@torch.no_grad()
def evaluate(root, split, checkpoint, source, out, device, count=0, allow_test=False, static=None):
    if split == "test" and (not allow_test or Path(checkpoint).name != "prmpnn.pt"):
        raise PermissionError("Test-205 requires the sealed final model and explicit unlock")
    manifests = SplitManifests(root, checkpoint if allow_test or split == "external" else None)
    if split == "external":
        from data_pipeline.external_inputs import external_inputs
        if manifests.checkpoint is None or static is not None or count or source != (0, 1):
            raise ValueError("External evaluation uses a selected checkpoint and the complete separate cohort")
        cids, comp, external = external_inputs(root)
        audited = {cid: (s.interface, None) for cid,(s,_) in external.items()}
        readout = {cid: v[1] for cid,v in external.items()}
    else:
        cids = manifests.rows(split)
        comp = manifests.components()
        audited = manifests.interface_labels(split)
        readout = load_labels(manifests, split)
    if count:
        if split == "test":
            raise ValueError("partial Test-205 previews are disabled")
        cids = sorted(random.Random(20261211).sample(cids, min(count, len(cids))))
    shard_id, num_shards = source
    if not 0 <= shard_id < num_shards:
        raise ValueError("invalid shard index")
    assigned = cids[shard_id::num_shards]
    # Hash the checkpoint bytes before loading so the provenance record always
    # describes the model that was actually evaluated, even if the file on disk
    # were replaced while the run is in flight.
    checkpoint_sha = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
    model = load_model(checkpoint, device)
    priors = PriorsBundle.load(device)
    cache = EncodedContexts(root / "cache/encoded", priors, device)
    started = time.monotonic()
    if static is not None and not hasattr(static, "references"):
        static.references = {}
    records = []
    diagnostics = []
    skipped = 0
    coverage = {}
    expected_tasks = list(task_specs())
    # Phase-level timing: the cloud review showed validation can cost more than
    # training without anyone being able to say why. Waiting, structure reads,
    # context encoding, inference and writing are accumulated separately.
    timing = {"read_s": 0.0, "encode_s": 0.0, "inference_s": 0.0, "scoring_s": 0.0}
    for i, cid in enumerate(assigned, 1):
        tick = time.monotonic()
        if split == "external":
            structure = external[cid][0]
        elif static is not None and cid in static.structures:
            structure = static.structures[cid]
        else:
            structure = read_complex(manifests.path(split, cid))
            if structure.id != cid:
                raise ValueError("Complex file ID differs from manifest")
            if static is not None and split != "test":
                static.structures[cid] = structure
        timing["read_s"] += time.monotonic() - tick
        labels, _ = audited[cid]
        structure = replace(structure, interface=labels).to(device)
        base_readout = readout[cid].to(device)
        if base_readout.shape != structure.targets[1].shape:
            raise ValueError(f"RNA scoring mask length mismatch: {cid}")
        tick = time.monotonic()
        if static is not None and split != "test":
            contexts, fields = static.get(structure, model)
        else:
            contexts = cache.get(structure, cached=(split == "val"))
            fields = model.fields(structure)
        timing["encode_s"] += time.monotonic() - tick
        cov = {"evaluated": 0, "skipped": [], "rows": {}}
        for scope, task_name, policy, seed in expected_tasks:
            task_key = f"{scope}|{task_name}|{policy}|{seed}"
            task = task_for(
                structure, scope, task_name, policy,
                benchmark_seed(seed, cid, task_name, scope, policy),
            )
            if task is None:
                cov["skipped"].append(task_key)
                skipped += 1
                continue
            cov["evaluated"] += 1
            rows_before = len(records)
            details = {}
            tick = time.monotonic()
            pred = design_complex(
                model, priors, structure, task, contexts=contexts, fields=fields, diagnostics=details
            )
            timing["inference_s"] += time.monotonic() - tick
            score_tick = time.monotonic()
            diagnostics.append(dict(details, complex_id=cid, scope=scope, task=task_name, policy=policy, seed=seed))
            reference_key = (cid, scope, task_name, policy, seed)
            baseline = static.references.get(reference_key) if static is not None else None
            if baseline is None:
                baseline = direct_prior(priors, structure, task, contexts)
                if static is not None:
                    static.references[reference_key] = tuple(t.cpu() for t in baseline)
            else:
                baseline = tuple(t.to(device) for t in baseline)
            for side, name in enumerate(("protein", "rna")):
                regions = [("global", task.design[side]), ("interface_5A", task.design[side] & structure.interface[side])]
                if side == 1:
                    regions.append(("base_readout_4A", task.design[side] & base_readout))
                for region, mask in regions:
                    row = paired_metrics(structure.targets[side], baseline[side], pred[side], mask)
                    if row:
                        records.append(dict(
                            row, condition=f"{scope}|{task_name}|{policy}/{name}",
                            complex_id=cid, seed=seed, region=region,
                        ))
            # scoring_s covers the reference prior rollout plus metrics and row
            # assembly: everything after the model's own design inference that
            # still belongs to this task's evaluation cost.
            timing["scoring_s"] += time.monotonic() - score_tick
            cov["rows"][task_key] = len(records) - rows_before
        coverage[cid] = cov
        if i % 10 == 0 or i == len(assigned):
            print(json.dumps({
                "split": split, "shard": shard_id, "done": i, "total": len(assigned),
                "seconds": time.monotonic() - started,
            }), flush=True)
    timing["total_s"] = round(time.monotonic() - started, 2)
    timing["complexes"] = len(assigned)
    timing["tasks_evaluated"] = sum(c["evaluated"] for c in coverage.values())
    result = {
        "split": split, "checkpoint": str(checkpoint), "input_mode": "backbone_only",
        "checkpoint_sha256": checkpoint_sha,
        "source": list(source), "cids": assigned, "skip": skipped,
        "coverage": coverage,
        "records": records, "summary": summary(records, comp), "diagnostics": diagnostics,
        "base_readout_labels_available": any(r["region"] == "base_readout_4A" for r in records),
        "timing": {k: (round(v, 2) if isinstance(v, float) else v) for k, v in timing.items()},
    }
    if split == "external":
        incomplete = {cid for cid,(s,_) in external.items() if not s.rna.atom_mask[:,15].all()}
        result["missing_c1_assemblies"] = sorted(incomplete)
        result["complete_anchor_sensitivity"] = summary(
            [r for r in records if r["complex_id"] not in incomplete], comp)
        result["components_by_id"] = comp
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_suffix(".partial")
    partial.write_text(json.dumps(result, indent=2))
    partial.replace(out)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--split", choices=("val", "test", "external"), default="val")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--count", type=int, default=0)
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--unlock-test-final", action="store_true")
    args = p.parse_args()
    with torch.no_grad():
        evaluate(
            args.root, args.split, args.checkpoint, (args.shard_id, args.num_shards),
            args.output, "cuda" if torch.cuda.is_available() else "cpu",
            args.count, args.unlock_test_final,
        )


if __name__ == "__main__":
    main()
