"""Train-only test of candidate RNA atoms against truly fixed Protein atoms.

This is a site-level generated-prior-history information probe, not a
deployable joint checkpoint or a free-running evaluation.
"""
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


def _score(examples, weight, bias, mean, std, bound, ablate=False):
    rows = []
    with torch.no_grad():
        for features, prior, target, component, design_count in examples:
            if not len(target):
                rows.append({"component": component, "covered": 0,
                             "design": design_count, "repairs": 0,
                             "regressions": 0, "delta_pp": 0.,
                             "overall_delta_pp": 0., "nll_delta": 0.})
                continue
            x = torch.zeros_like(features) if ablate else features
            x = ((x - mean) / std).clamp(-6, 6)
            delta = bound * torch.tanh(
                (x * weight[None]).sum(-1) / bound + bias[None] / bound)
            old = prior.argmax(-1)
            new = (prior + delta).argmax(-1)
            repaired = int(((old != target) & (new == target)).sum())
            regressed = int(((old == target) & (new != target)).sum())
            rows.append({
                "component": component, "covered": len(target),
                "design": design_count,
                "repairs": repaired, "regressions": regressed,
                "delta_pp": 100 * float((new == target).float().mean() -
                                         (old == target).float().mean()),
                "overall_delta_pp": 100 * (repaired - regressed) / design_count,
                "nll_delta": float(F.cross_entropy(prior + delta, target) -
                                   F.cross_entropy(prior, target)),
            })
    return {
        "n_components": len(rows),
        "n_covered_sites": sum(row["covered"] for row in rows),
        "delta_macro_pp": float(np.mean([row["delta_pp"] for row in rows])),
        "delta_macro_overall_pp": float(np.mean([
            row["overall_delta_pp"] for row in rows])),
        "nll_delta_macro": float(np.mean([row["nll_delta"] for row in rows])),
        "repairs": sum(row["repairs"] for row in rows),
        "regressions": sum(row["regressions"] for row in rows),
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--bound", type=float, default=1.0)
    parser.add_argument("--fit-components", type=int, default=80)
    parser.add_argument("--held-offset", type=int, default=80)
    parser.add_argument("--held-components", type=int, default=40)
    parser.add_argument("--partner-atom-policy", choices=("element", "roles"),
                        default="element")
    parser.add_argument("--eligibility-threshold", type=float, default=None,
                        help="Safe candidate-atom evidence threshold; no native label")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root / "scripts"), str(root)]
    from train_generated_geometry import DirectPrior
    from train_prmpnn import _install_pri_root, _load_jsonl, _prepare
    if Path(_prepare.__code__.co_filename).resolve() != (
            root / "scripts/train_prmpnn.py").resolve():
        raise RuntimeError("loaded obsolete training task builder")
    from prmpnn_benchmark.audit import (interface_contact_pairs_from_payload,
                                        interface_masks_from_payload)
    from prmpnn_benchmark.candidate_atom_contact import (
        fixed_protein_contact_features, train_templates)
    from prmpnn_benchmark.data import backbone_from_payload, load_payload
    from prmpnn_benchmark.geometry import build_safe_graph
    from prmpnn_benchmark.inference import generate_autoregressive
    from prmpnn_benchmark.prior import FrozenMPNNWrapper
    from prmpnn_benchmark.tasks import (make_design_masks,
                                        make_global_decode_ranks,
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
    groups = defaultdict(list)
    with (root / "data/split/component_manifest.csv").open(newline="") as handle:
        for record in csv.DictReader(handle):
            if record["split"] == "train" and record["complex_id"] in rows:
                groups[record["component_id"]].append(record["complex_id"])
    components = list(groups)
    np.random.default_rng(20261124).shuffle(components)
    if (args.fit_components > args.held_offset or
            args.held_offset + args.held_components > len(components)):
        raise ValueError("fit and held Train components must be disjoint")
    fit_ids = components[:args.fit_components]
    held_ids = components[args.held_offset:
                          args.held_offset + args.held_components]
    chosen = [(key, sorted(groups[key])[0]) for key in fit_ids + held_ids]
    exemplars = []
    for _, complex_id in chosen[:args.fit_components]:
        exemplars.extend(load_payload(
            rows[complex_id]["payload_path"])["atoms"]["rna"])
    templates = train_templates(exemplars)
    fit, held = [], []
    with torch.no_grad():
        for index, (component, complex_id) in enumerate(chosen):
            row = rows[complex_id]
            batch = _prepare(
                row, "rna_only", "global", "known_partner", "rna_first",
                stable_seed("prior-generated-history", complex_id),
                config, pp, rp, device, modules)
            baseline = generate_autoregressive(DirectPrior(), batch,
                                                temperature=0)
            payload = load_payload(row["payload_path"])
            features = fixed_protein_contact_features(
                payload["sample"]["rna"], payload["atoms"]["protein"],
                batch["graph"], ~batch["protein_design"], templates,
                partner_atom_policy=args.partner_atom_policy)
            prior = baseline.rna_step_logits
            design = batch["rna_design"].bool()
            covered = design & batch["graph"].r_has_edge & (
                features.abs().sum(dim=(1, 2)) > 0)
            if args.eligibility_threshold is not None:
                covered = covered & (
                    features.amax(dim=(1, 2)) > args.eligibility_threshold)
            if covered.any():
                (fit if index < args.fit_components else held).append(
                    (features[covered], prior[covered],
                     batch["rna_target"][covered], component, int(design.sum())))
            elif index >= args.fit_components:
                held.append((features[:0], prior[:0],
                             batch["rna_target"][:0], component, int(design.sum())))
            if (index + 1) % 10 == 0:
                print(json.dumps({"completed": index + 1, "fit": len(fit),
                                  "held": len(held)}), flush=True)
    if len(fit) < 0.7 * args.fit_components or len(held) < 0.7 * args.held_components:
        raise ValueError("insufficient atomic contact evidence")
    f = torch.cat([item[0] for item in fit])
    mean = f.mean(0)
    std = f.std(0).clamp_min(0.1)
    x = ((f - mean) / std).clamp(-6, 6)
    prior = torch.cat([item[1] for item in fit])
    target = torch.cat([item[2] for item in fit])
    weights = torch.cat([prior.new_full((len(item[2]),),
                          1. / (len(fit) * len(item[2]))) for item in fit])
    w = torch.nn.Parameter(torch.zeros(4, 24, device=device))
    bias = torch.nn.Parameter(torch.zeros(4, device=device))
    optimizer = torch.optim.AdamW([w, bias], lr=0.01, weight_decay=0)
    for epoch in range(args.epochs):
        optimizer.zero_grad(set_to_none=True)
        raw = (x * w[None]).sum(-1) + bias[None]
        adapted = prior + args.bound * torch.tanh(raw / args.bound)
        ce = (F.cross_entropy(adapted, target, reduction="none") * weights).sum()
        prior_correct = prior.argmax(-1) == target
        preserve = F.kl_div(
            F.log_softmax(adapted[prior_correct], -1),
            F.softmax(prior[prior_correct], -1), reduction="batchmean")
        loss = ce + 0.3 * preserve + 0.001 * w.square().mean()
        loss.backward()
        optimizer.step()
    report = {
        "split": "train", "test_accessed": False,
        "status": "site-level actual prior-generated-history diagnostic",
        "fit_components": fit_ids, "held_components": held_ids,
        "bound": args.bound, "epochs": args.epochs,
        "partner_atom_policy": args.partner_atom_policy,
        "eligibility_threshold": args.eligibility_threshold,
        "fit": _score(fit, w, bias, mean, std, args.bound),
        "held": _score(held, w, bias, mean, std, args.bound),
        "held_full_atom_ablation": _score(
            held, w, bias, mean, std, args.bound, ablate=True),
    }
    output = root / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2))
    torch.save({"weight": w.detach().cpu(), "bias": bias.detach().cpu(),
                "mean": mean.cpu(), "std": std.cpu(), "templates": templates,
                "fit_components": fit_ids,
                "partner_atom_policy": args.partner_atom_policy,
                "eligibility_threshold": args.eligibility_threshold,
                "test_accessed": False},
               output.with_suffix(".pt"))
    print(json.dumps({"output": str(output), "scores": {
        key: {k: v for k, v in report[key].items() if k != "rows"}
        for key in ("fit", "held", "held_full_atom_ablation")}}), flush=True)


if __name__ == "__main__":
    main()
