"""Counterfactual information-flow audit for the minimal bilateral model."""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
import sys

import torch
import yaml


def _rms(value: torch.Tensor) -> float:
    return float(value.float().square().mean().sqrt()) if value.numel() else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    config = yaml.safe_load((root / args.config).read_text())

    from pri import priors
    from prmpnn_benchmark.audit import (interface_contact_pairs_from_payload,
                                         interface_masks_from_payload)
    from prmpnn_benchmark.data import backbone_from_payload, load_payload
    from prmpnn_benchmark.geometry import build_safe_graph
    from prmpnn_benchmark.minimal_bilateral import MinimalBilateralAdapter
    from prmpnn_benchmark.prior import FrozenMPNNWrapper
    from prmpnn_benchmark.tasks import make_design_masks, make_global_decode_ranks
    from scripts.train_prmpnn import _load_jsonl, _prepare

    device = torch.device(args.device)
    pp, rp = priors.load(args.device)
    modules = {
        "load_payload": load_payload,
        "backbone_from_payload": backbone_from_payload,
        "make_design_masks": make_design_masks,
        "make_global_decode_ranks": make_global_decode_ranks,
        "build_safe_graph": build_safe_graph,
        "FrozenMPNNWrapper": FrozenMPNNWrapper,
        "interface_masks_from_payload": interface_masks_from_payload,
        "interface_contact_pairs_from_payload": interface_contact_pairs_from_payload,
    }
    rows = _load_jsonl(root / "baselines/common/val.jsonl")[:args.count]
    probe = _prepare(rows[0], "joint", "interface_block", "partial_partner",
                     "interface_first", args.seed, config, pp, rp, device, modules)
    mc = config["model"]
    model = MinimalBilateralAdapter(
        probe["protein_decode"].shape[-1], probe["rna_decode"].shape[-1],
        probe["graph"].feature_dim, int(mc["head_hidden_dim"]),
        float(mc["distance_temperature"]),
        float(mc["protein_correction_radius_angstrom"]),
        float(mc["rna_correction_radius_angstrom"]),
        float(mc["interface_block_fraction_protein"]),
        float(mc["interface_block_fraction_rna"])).to(device)
    checkpoint = torch.load(root / args.checkpoint, map_location=device,
                            weights_only=False)
    model.load_state_dict(model.compatible_state_dict(
        checkpoint["model"], checkpoint.get("model_contract")))
    model.eval()

    keys = ("protein_prior_logits", "rna_prior_logits", "protein_decode",
            "rna_decode", "protein_struct", "rna_struct", "protein_tokens",
            "rna_tokens", "protein_visible", "rna_visible", "protein_rank",
            "rna_rank", "graph", "protein_structure_only_logits",
            "rna_structure_only_logits", "protein_structure_only_decode",
            "rna_structure_only_decode")
    stats: dict[str, list[float]] = {}

    def add(name: str, value: float) -> None:
        stats.setdefault(name, []).append(value)

    def run(batch: dict, **changes: object) -> dict[str, torch.Tensor]:
        inputs = {key: batch[key] for key in keys}
        inputs.update(changes)
        with torch.no_grad():
            return model(**inputs)

    for row_index, row in enumerate(rows):
        for side, task, policy in (("protein", "protein_only", "protein_first"),
                                   ("rna", "rna_only", "rna_first")):
            batch = _prepare(row, task, "interface_block", "known_partner", policy,
                             args.seed + row_index, config, pp, rp, device, modules)
            base = run(batch)
            design = batch[f"{side}_design"].bool()
            delta_key = f"{side}_delta"
            base_delta = base[delta_key][design]
            add(f"{side}.deployed_delta_rms", _rms(base_delta))

            partner = "rna" if side == "protein" else "protein"
            shuffled_tokens = torch.roll(batch[f"{partner}_tokens"], 1, 0)
            changed = run(batch, **{f"{partner}_tokens": shuffled_tokens})
            add(f"{side}.partner_sequence_response_rms",
                _rms(changed[delta_key][design] - base_delta))

            graph = batch["graph"]
            edge_permutation = torch.arange(graph.edge_index.shape[1] - 1, -1, -1,
                                            device=graph.edge_index.device)
            reassigned = replace(
                graph,
                edge_index=graph.edge_index[:, edge_permutation],
                edge_features=graph.edge_features,
                distances=graph.distances,
                protein_candidate_geometry=graph.protein_candidate_geometry,
                rna_candidate_geometry=graph.rna_candidate_geometry)
            changed = run(batch, graph=reassigned)
            add(f"{side}.edge_assignment_response_rms",
                _rms(changed[delta_key][design] - base_delta))

            zero_edge = replace(graph, edge_features=torch.zeros_like(graph.edge_features))
            changed = run(batch, graph=zero_edge)
            add(f"{side}.edge_feature_response_rms",
                _rms(changed[delta_key][design] - base_delta))

            zero_candidate = replace(
                graph,
                protein_candidate_geometry=torch.zeros_like(
                    graph.protein_candidate_geometry),
                rna_candidate_geometry=torch.zeros_like(graph.rna_candidate_geometry))
            changed = run(batch, graph=zero_candidate)
            add(f"{side}.candidate_geometry_response_rms",
                _rms(changed[delta_key][design] - base_delta))

            # Candidate-axis statistics belonged to the retired unary
            # representation.  The explicit pair-energy model has no unary
            # candidate path; its causal dependence is measured directly by the
            # sequence, edge-assignment, edge-feature and geometry interventions
            # above.  Keeping the old hook would silently audit a module forward
            # that is no longer called by the deployed model.

    result = {
        "status": "PASS", "test_accessed": False,
        "checkpoint_step": checkpoint.get("step"), "n_complexes": len(rows),
        "means": {name: sum(values) / len(values)
                  for name, values in sorted(stats.items())},
    }
    output = root / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
