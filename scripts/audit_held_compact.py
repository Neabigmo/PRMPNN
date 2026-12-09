"""Explain a rejected checkpoint on its disjoint Train-component holdout."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
import yaml


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "scripts"))
    from train_edge_residual import _component_holdout, _load_jsonl, _side_stats
    from train_prmpnn import _install_pri_root, _prepare
    from prmpnn_benchmark.audit import (interface_contact_pairs_from_payload,
                                        interface_masks_from_payload)
    from prmpnn_benchmark.compact_edge import CompactEdgeAdapter
    from prmpnn_benchmark.reciprocal_chemistry import ReciprocalChemistryAdapter
    from prmpnn_benchmark.data import backbone_from_payload, load_payload
    from prmpnn_benchmark.geometry import FEATURE_DIM, build_safe_graph
    from prmpnn_benchmark.prior import FrozenMPNNWrapper
    from prmpnn_benchmark.tasks import (make_design_masks, make_global_decode_ranks,
                                        make_hierarchical_decode_ranks,
                                        make_paired_hierarchical_decode_ranks,
                                        stable_seed)
    from prmpnn_benchmark.v3 import graph_shells, neighbor_adjacency
    modules = locals()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    _install_pri_root(config)
    from pri import priors
    device = torch.device("cuda:0")
    pp, rp = priors.load("cuda:0")
    train_rows = _load_jsonl(root / "baselines/common/train.jsonl")
    run = Path(args.checkpoint).parent
    provenance = json.loads((run / "PROVENANCE.json").read_text())
    _, held, held_ids = _component_holdout(
        train_rows, root / "data/split/component_manifest.csv",
        provenance["args"]["held_components"], provenance["args"]["seed"])
    assert held_ids == provenance["held_component_ids"]
    model_type = {"compact_edge_v1": CompactEdgeAdapter,
                  "reciprocal_chem_v1": ReciprocalChemistryAdapter}[checkpoint["architecture"]]
    model = model_type(128, 128, hidden_dim=checkpoint["hidden_dim"],
                       edge_dim=FEATURE_DIM,
                       protein_correction_radius_angstrom=float(
                           config["model"]["protein_correction_radius_angstrom"]),
                       rna_correction_radius_angstrom=float(
                           config["model"]["rna_correction_radius_angstrom"])).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    conditions = [
        ("joint", "global", "partial_partner", "joint_random"),
        ("protein_only", "global", "known_partner", "protein_first"),
        ("rna_only", "global", "known_partner", "rna_first")]
    keys = ("protein_prior_logits", "rna_prior_logits", "protein_decode",
            "rna_decode", "protein_struct", "rna_struct", "protein_tokens",
            "rna_tokens", "protein_visible", "rna_visible", "protein_rank",
            "rna_rank", "graph", "protein_design", "rna_design")
    report = {"split": "train", "test_accessed": False,
              "checkpoint": str(args.checkpoint), "step": checkpoint["step"],
              "conditions": {}}
    with torch.no_grad():
        for cond in conditions:
            results = {side: [] for side in ("protein", "rna")}
            for row in held:
                seed = stable_seed("edge-residual-val", provenance["args"]["val_seed"],
                                   row["complex_id"], *cond)
                batch = _prepare(row, *cond, seed, config, pp, rp, device, modules)
                inputs = {key: batch[key] for key in keys}
                out = model(**inputs)
                for side, partner in (("protein", "rna"), ("rna", "protein")):
                    mask = batch[f"{side}_design"].bool()
                    if not mask.any():
                        continue
                    ablated = dict(inputs)
                    ablated[f"{partner}_visible"] = torch.zeros_like(
                        inputs[f"{partner}_visible"])
                    ablated[f"{partner}_rank"] = torch.full_like(
                        inputs[f"{partner}_rank"], -1)
                    hidden_out = model(**ablated)
                    stats = _side_stats(out, batch, side)
                    delta = out[f"{side}_delta"] - hidden_out[f"{side}_delta"]
                    correct = (out[f"{side}_logits"].argmax(-1)[mask] ==
                               batch[f"{side}_target"][mask])
                    hidden_correct = (hidden_out[f"{side}_logits"].argmax(-1)[mask] ==
                                      batch[f"{side}_target"][mask])
                    stats.update(model_correct=int(correct.sum()),
                                 identity_ablated_correct=int(hidden_correct.sum()),
                                 identity_mean_abs=float(delta[mask].abs().mean()),
                                 complex_id=row["complex_id"])
                    results[side].append(stats)
            entry = {}
            for side, items in results.items():
                if not items:
                    continue
                n = sum(item["design"] for item in items)
                entry[side] = {
                    "n_complexes": len(items), "design": n,
                    "covered": sum(item["covered"] for item in items),
                    "repairs": sum(item["repairs"] for item in items),
                    "regressions": sum(item["regressions"] for item in items),
                    "delta_micro_pp": 100 * sum(
                        item["model_correct"] - item["prior_correct"]
                        for item in items) / n,
                    "delta_macro_pp": float(np.mean([
                        100 * (item["model_correct"] - item["prior_correct"])
                        / item["design"] for item in items])),
                    "identity_ablation_delta_macro_pp": float(np.mean([
                        100 * (item["model_correct"] -
                               item["identity_ablated_correct"]) / item["design"]
                        for item in items])),
                    "identity_mean_abs_logit": float(np.mean([
                        item["identity_mean_abs"] for item in items])),
                }
            report["conditions"]["/".join(cond)] = entry
            print(json.dumps({"condition": cond, "metrics": entry}), flush=True)
    Path(args.output).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
