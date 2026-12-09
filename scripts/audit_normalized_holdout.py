"""Independent Train-component confirmation for the packaged geometric probe."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--component-offset", type=int, default=120)
    parser.add_argument("--components", type=int, default=40)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "scripts"))
    from train_prmpnn import _install_pri_root, _load_jsonl, _prepare
    from prmpnn_benchmark.audit import (interface_contact_pairs_from_payload,
                                        interface_masks_from_payload)
    from prmpnn_benchmark.data import backbone_from_payload, load_payload
    from prmpnn_benchmark.geometry import FEATURE_DIM, build_safe_graph
    from prmpnn_benchmark.normalized_geometry import NormalizedGeometryAdapter
    from prmpnn_benchmark.prior import FrozenMPNNWrapper
    from prmpnn_benchmark.tasks import (make_design_masks, make_global_decode_ranks,
                                        make_hierarchical_decode_ranks,
                                        make_paired_hierarchical_decode_ranks,
                                        stable_seed)
    from prmpnn_benchmark.v3 import graph_shells, neighbor_adjacency

    modules = locals()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if checkpoint["architecture"] != "normalized_geometry_v1":
        raise ValueError("wrong checkpoint architecture")
    config = checkpoint["config"]
    _install_pri_root(config)
    from pri import priors
    device = torch.device("cuda:0")
    pp, rp = priors.load("cuda:0")
    model = NormalizedGeometryAdapter(
        128, 128, FEATURE_DIM, hidden_dim=checkpoint["hidden_dim"],
        protein_correction_radius_angstrom=float(
            config["model"]["protein_correction_radius_angstrom"]),
        rna_correction_radius_angstrom=float(
            config["model"]["rna_correction_radius_angstrom"])).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    rows = {row["complex_id"]: row for row in
            _load_jsonl(root / "baselines/common/train.jsonl")}
    by_component: dict[str, list[str]] = defaultdict(list)
    with (root / "data/split/component_manifest.csv").open(newline="") as handle:
        for record in csv.DictReader(handle):
            if record["split"] == "train" and record["complex_id"] in rows:
                by_component[record["component_id"]].append(record["complex_id"])
    selected = list(by_component)
    np.random.default_rng(20261123).shuffle(selected)
    if args.component_offset < 120 or args.component_offset + args.components > len(selected):
        raise ValueError("independent holdout must start after the original 80/40 fit/check")
    held = [(component, sorted(by_component[component])[0])
            for component in selected[args.component_offset:
                                      args.component_offset + args.components]]
    conditions = [
        ("joint", "global", "partial_partner", "joint_random"),
        ("protein_only", "global", "known_partner", "protein_first"),
        ("rna_only", "global", "known_partner", "rna_first")]
    keys = ("protein_prior_logits", "rna_prior_logits", "protein_decode",
            "rna_decode", "protein_struct", "rna_struct", "protein_tokens",
            "rna_tokens", "protein_visible", "rna_visible", "protein_rank",
            "rna_rank", "graph", "protein_design", "rna_design")
    report = {"split": "train", "test_accessed": False,
              "component_offset": args.component_offset,
              "component_ids": [item[0] for item in held],
              "checkpoint": args.checkpoint, "conditions": {}}
    with torch.no_grad():
        for cond in conditions:
            stats = {side: [] for side in ("protein", "rna")}
            for index, (component, complex_id) in enumerate(held):
                seed = stable_seed("normalized-independent-holdout", complex_id, *cond)
                batch = _prepare(rows[complex_id], *cond, seed, config,
                                 pp, rp, device, modules)
                out = model(**{key: batch[key] for key in keys})
                for side in stats:
                    design = batch[f"{side}_design"].bool()
                    if not design.any():
                        continue
                    truth = batch[f"{side}_target"][design]
                    prior = batch[f"{side}_prior_logits"].argmax(-1)[design] == truth
                    adapted = out[f"{side}_logits"].argmax(-1)[design] == truth
                    stats[side].append({
                        "component": component, "complex_id": complex_id,
                        "design": int(design.sum()),
                        "covered": int((design & out[f"{side}_evidence_mask"]).sum()),
                        "prior_correct": int(prior.sum()),
                        "model_correct": int(adapted.sum()),
                        "repairs": int((~prior & adapted).sum()),
                        "regressions": int((prior & ~adapted).sum()),
                    })
                if (index + 1) % 10 == 0:
                    print(f"{'/'.join(cond)}: {index + 1}/{len(held)}", flush=True)
            entry = {}
            for side, items in stats.items():
                if not items:
                    continue
                delta = np.array([100 * (item["model_correct"] -
                                  item["prior_correct"]) / item["design"]
                                  for item in items])
                rng = np.random.default_rng(20261123)
                bootstrap = [float(delta[rng.integers(len(delta), size=len(delta))].mean())
                             for _ in range(2000)]
                entry[side] = {
                    "n_components": len(items), "design": sum(x["design"] for x in items),
                    "covered": sum(x["covered"] for x in items),
                    "repairs": sum(x["repairs"] for x in items),
                    "regressions": sum(x["regressions"] for x in items),
                    "delta_macro_pp": float(delta.mean()),
                    "delta_micro_pp": 100 * sum(
                        x["model_correct"] - x["prior_correct"]
                        for x in items) / sum(x["design"] for x in items),
                    "component_bootstrap_95_pp": np.quantile(
                        bootstrap, [0.025, 0.975]).tolist(),
                    "rows": items}
            report["conditions"]["/".join(cond)] = entry
            print(json.dumps({"condition": cond,
                              "scores": {side: {key: value for key, value in data.items()
                                                if key != "rows"}
                                         for side, data in entry.items()}}), flush=True)
    Path(args.output).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
