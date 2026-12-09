"""Train a small directional residual on actual frozen-prior generated histories."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F
import yaml


class DirectPrior:
    def __call__(self, **kwargs):
        return {"protein_logits": kwargs["protein_prior_logits"],
                "rna_logits": kwargs["rna_prior_logits"]}


def _score(model, examples: list[tuple], mean, std, direction: str) -> dict:
    side = getattr(model, f"{direction}_head")
    data = []
    with torch.no_grad():
        for features, prior, truth, _, component in examples:
            x = ((features - mean) / std).clamp(-6, 6)
            adapted = prior + side.max_correction_logit * torch.tanh(
                side.probe(x) / side.max_correction_logit)
            old = prior.argmax(-1)
            new = adapted.argmax(-1)
            data.append({
                "component": component, "n": len(truth),
                "prior_correct": int((old == truth).sum()),
                "model_correct": int((new == truth).sum()),
                "repairs": int(((old != truth) & (new == truth)).sum()),
                "regressions": int(((old == truth) & (new != truth)).sum()),
            })
    delta = np.array([100 * (x["model_correct"] - x["prior_correct"]) / x["n"]
                      for x in data])
    return {"n_complexes": len(data), "n_covered_sites": sum(x["n"] for x in data),
            "macro_delta_pp": float(delta.mean()),
            "repairs": sum(x["repairs"] for x in data),
            "regressions": sum(x["regressions"] for x in data)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--side", choices=("protein", "rna"), default="protein")
    parser.add_argument("--history", choices=("generated", "teacher_forced"),
                        default="generated")
    parser.add_argument("--fit-components", type=int, default=80)
    parser.add_argument("--held-components", type=int, default=40)
    parser.add_argument("--rollout-check", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=200)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "scripts"))
    from train_prmpnn import _install_pri_root, _load_jsonl, _prepare
    from prmpnn_benchmark.audit import (interface_contact_pairs_from_payload,
                                        interface_masks_from_payload)
    from prmpnn_benchmark.data import backbone_from_payload, load_payload
    from prmpnn_benchmark.geometry import FEATURE_DIM, build_safe_graph
    from prmpnn_benchmark.inference import generate_autoregressive
    from prmpnn_benchmark.normalized_geometry import NormalizedGeometryAdapter
    from prmpnn_benchmark.prior import FrozenMPNNWrapper
    from prmpnn_benchmark.tasks import (make_design_masks, make_global_decode_ranks,
                                        make_hierarchical_decode_ranks,
                                        make_paired_hierarchical_decode_ranks,
                                        stable_seed)
    from prmpnn_benchmark.v3 import graph_shells, neighbor_adjacency

    config = yaml.safe_load((root / "configs/benchmark_normalized_geometry_v1.yaml")
                            .read_text())
    _install_pri_root(config)
    from pri import priors
    modules = locals()
    device = torch.device("cuda:0")
    pp, rp = priors.load("cuda:0")
    rows = {row["complex_id"]: row for row in
            _load_jsonl(root / "baselines/common/train.jsonl")}
    by_component = defaultdict(list)
    with (root / "data/split/component_manifest.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["split"] == "train" and row["complex_id"] in rows:
                by_component[row["component_id"]].append(row["complex_id"])
    components = list(by_component)
    np.random.default_rng(20261124).shuffle(components)
    if not 0 < args.rollout_check <= args.held_components:
        raise ValueError("rollout-check must be within held-components")
    if args.fit_components + args.held_components > len(components):
        raise ValueError("more components than Train contains")
    selected = [(component, sorted(by_component[component])[0])
                for component in components[:args.fit_components + args.held_components]]
    model = NormalizedGeometryAdapter(128, 128, FEATURE_DIM).to(device)
    conditions = (f"{args.side}_only", "global", "known_partner",
                  f"{args.side}_first")
    fit, held = [], []
    with torch.no_grad():
        for index, (component, complex_id) in enumerate(selected):
            batch = _prepare(rows[complex_id], *conditions,
                             stable_seed("prior-generated-history", complex_id),
                             config, pp, rp, device, modules)
            keep_baseline = (args.fit_components <= index
                             < args.fit_components + args.rollout_check)
            baseline = (generate_autoregressive(DirectPrior(), batch, temperature=0)
                        if args.history == "generated" or keep_baseline else None)
            prior = (getattr(baseline, f"{args.side}_step_logits")
                     if args.history == "generated" else
                     batch[f"{args.side}_prior_logits"])
            design = batch[f"{args.side}_design"].bool()
            if not torch.isfinite(prior[design]).all():
                raise ValueError(f"missing generated prior logits for {complex_id}")
            graph = batch["graph"]
            side = getattr(model, f"{args.side}_head")
            graph_side = 0 if args.side == "protein" else 1
            features, evidence = side.encode_features(
                prior, graph.edge_index[graph_side],
                graph.edge_features, graph.distances)
            covered = design & evidence
            if covered.any():
                (fit if index < args.fit_components else held).append((
                    features[covered].detach(), prior[covered].detach(),
                    batch[f"{args.side}_target"][covered].detach(),
                    (batch, baseline) if keep_baseline else None,
                    component))
            if (index + 1) % 10 == 0:
                print(json.dumps({"completed": index + 1, "total": len(selected),
                                  "fit_covered_sites": sum(len(x[2]) for x in fit),
                                  "held_covered_sites": sum(len(x[2]) for x in held)}),
                      flush=True)
    if not fit or not held:
        raise ValueError("no covered Train examples")
    all_features = torch.cat([x[0] for x in fit])
    mean = all_features.mean(0)
    std = all_features.std(0).clamp_min(0.1)
    x = torch.cat([((item[0] - mean) / std).clamp(-6, 6) for item in fit])
    prior = torch.cat([item[1] for item in fit])
    target = torch.cat([item[2] for item in fit])
    weights = torch.cat([prior.new_full((len(item[2]),),
                          1.0 / (len(fit) * len(item[2]))) for item in fit])
    side = getattr(model, f"{args.side}_head")
    optimizer = torch.optim.AdamW(side.probe.parameters(), lr=0.01, weight_decay=0)
    for epoch in range(args.epochs):
        optimizer.zero_grad(set_to_none=True)
        adapted = prior + side.max_correction_logit * torch.tanh(
            side.probe(x) / side.max_correction_logit)
        loss = (F.cross_entropy(adapted, target, reduction="none") * weights).sum()
        loss = loss + 0.001 * side.probe.weight.square().mean()
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 50 == 0:
            print(json.dumps({"epoch": epoch + 1, "loss": float(loss.detach())}),
                  flush=True)
    with torch.no_grad():
        side.mean.copy_(mean)
        side.std.copy_(std)
        # The other direction remains exactly at its frozen prior.
        other = model.rna_head if args.side == "protein" else model.protein_head
        other.probe.weight.zero_()
        other.probe.bias.zero_()
    scores = {"fit_same_history": _score(model, fit, mean, std, args.side),
              "held_same_history": _score(model, held, mean, std, args.side)}
    rollout = []
    for _, _, _, payload, component in held:
        if payload is None:
            continue
        batch, baseline = payload
        adapted = generate_autoregressive(model, batch, temperature=0)
        design = batch[f"{args.side}_design"].bool()
        truth = batch[f"{args.side}_target"][design]
        p = getattr(baseline, f"{args.side}_sequence")[design] == truth
        a = getattr(adapted, f"{args.side}_sequence")[design] == truth
        rollout.append({"component": component,
                        "design": int(design.sum()),
                        "delta_pp": 100 * float(a.float().mean() - p.float().mean()),
                        "repairs": int((~p & a).sum()),
                        "regressions": int((p & ~a).sum())})
    scores["held_free_running"] = {
        "n_components": len(rollout),
        "delta_macro_pp": float(np.mean([item["delta_pp"] for item in rollout])),
        "repairs": sum(item["repairs"] for item in rollout),
        "regressions": sum(item["regressions"] for item in rollout),
        "rows": rollout}
    output = root / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = output.with_suffix(".pt")
    torch.save({"model": model.state_dict(), "architecture": "normalized_geometry_v1",
                "config": config, "hidden_dim": 128, "step": args.epochs,
                "provenance": {"split": "train", "fit_components": components[:args.fit_components],
                               "held_components": components[args.fit_components:
                                                             args.fit_components + args.held_components],
                               "side": args.side,
                               "history": args.history,
                               "test_accessed": False}}, checkpoint)
    output.write_text(json.dumps({"scores": scores, "checkpoint": str(checkpoint),
                                   "test_accessed": False}, indent=2))
    print(json.dumps({"output": str(output), "scores": {
        key: {name: value for name, value in entry.items() if name != "rows"}
        for key, entry in scores.items()}}), flush=True)


if __name__ == "__main__":
    main()
