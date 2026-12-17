"""Shared setup for frozen-checkpoint experiments on the benchmark protocol."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch

from data_pipeline.splits import SplitManifests
from data_pipeline.structures import read_complex
from data_pipeline.tasks import benchmark_seed, seed_for, task_for
from evaluation.evaluate_prmpnn import load_model
from prmpnn import PriorsBundle
from training.build_cache import move_static


def setup(description, extra=()):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("val","test"), default="test")
    for name, attrs in extra:
        parser.add_argument(name, **attrs)
    args = parser.parse_args()
    manifests = SplitManifests(args.root, args.checkpoint if args.split == "test" else None)
    labels = manifests.interface_labels(args.split)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Hash the checkpoint bytes at load time: the provenance written at the end
    # of the experiment must describe the model actually used, even if the file
    # on disk were replaced mid-run.
    args.checkpoint_sha256 = checkpoint_sha256(args.checkpoint)
    model = load_model(args.checkpoint,device)
    priors = PriorsBundle.load(device)

    def examples(policy="joint_random", name="joint", seed=20261190):
        for cid in manifests.rows(args.split):
            structure = read_complex(manifests.path(args.split,cid))
            interface, _ = labels[cid]
            structure = replace(structure,interface=interface).to(device)
            scope = "interface_region"
            task = task_for(structure,scope,name,policy,benchmark_seed(seed,cid,name,scope,policy))
            if task is not None:
                yield structure, task
    return args, model, priors, examples


def contexts(priors, structure):
    encoded=tuple(w.encode(p,structure.id) for w,p in zip((priors.protein,priors.rna),(structure.protein,structure.rna)))
    return move_static(move_static(encoded,"cpu",compact=True),structure.protein.coords.device,restore=True)


def checkpoint_sha256(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(args, records, **metadata):
    args.output.parent.mkdir(parents=True,exist_ok=True)
    tmp=args.output.with_suffix(".partial")
    sha = getattr(args, "checkpoint_sha256", None) or checkpoint_sha256(args.checkpoint)
    tmp.write_text(json.dumps({"split":args.split,"checkpoint":str(args.checkpoint),
                               "checkpoint_sha256":sha,
                               "input_mode":"backbone_only",
                               "records":records,**metadata},indent=2))
    tmp.replace(args.output)
