"""Trace where known-partner identity changes a fixed single-side forward pass."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch
import yaml


def rms(a: torch.Tensor, b: torch.Tensor) -> float:
    value = (a.detach().float() - b.detach().float())
    return float(value.square().mean().sqrt()) if value.numel() else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest-dir", default="baselines/common")
    parser.add_argument("--side", choices=("protein", "rna"), default="protein")
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    config = yaml.safe_load((root / args.config).read_text(encoding="utf-8"))
    device = torch.device(args.device)
    from scripts.train_prmpnn import _install_pri_root, _prepare
    _install_pri_root(config)
    from pri import priors
    from prmpnn_benchmark.audit import (interface_contact_pairs_from_payload,
                                         interface_masks_from_payload)
    from prmpnn_benchmark.data import backbone_from_payload, load_payload
    from prmpnn_benchmark.geometry import build_safe_graph
    from prmpnn_benchmark.prior import FrozenMPNNWrapper
    from prmpnn_benchmark.tasks import make_design_masks, make_global_decode_ranks
    from scripts.evaluate_prmpnn import _load_jsonl
    from scripts.audit_same_history_counterfactual import _load_minimal_model

    pp, rp = priors.load(args.device)
    modules = {"load_payload": load_payload, "backbone_from_payload": backbone_from_payload,
               "make_design_masks": make_design_masks,
               "make_global_decode_ranks": make_global_decode_ranks,
               "build_safe_graph": build_safe_graph, "FrozenMPNNWrapper": FrozenMPNNWrapper,
               "interface_masks_from_payload": interface_masks_from_payload,
               "interface_contact_pairs_from_payload": interface_contact_pairs_from_payload}
    row = _load_jsonl(root / args.manifest_dir / "val.jsonl")[0]
    task = f"{args.side}_only"
    batches = {condition: _prepare(row, task, "interface_block", condition,
                                    f"{args.side}_first_reverse", args.seed,
                                    config, pp, rp, device, modules)
               for condition in ("geometry_only", "known_partner")}
    checkpoint = torch.load(root / args.checkpoint, map_location=device, weights_only=False)
    model = _load_minimal_model(root, config, batches["known_partner"], checkpoint, device)
    model.eval()

    outputs = {}
    with torch.no_grad():
        for condition, batch in batches.items():
            kwargs = {key: batch[key] for key in (
                "protein_prior_logits", "rna_prior_logits", "protein_decode", "rna_decode",
                "protein_struct", "rna_struct", "protein_tokens", "rna_tokens",
                "protein_visible", "rna_visible", "protein_rank", "rna_rank", "graph")}
            kwargs.update({
                "protein_structure_only_logits": batch["protein_structure_only_logits"],
                "rna_structure_only_logits": batch["rna_structure_only_logits"],
                "protein_structure_only_decode": batch["protein_structure_only_decode"],
                "rna_structure_only_decode": batch["rna_structure_only_decode"],
                "protein_fixed": batch["protein_visible"], "rna_fixed": batch["rna_visible"]})
            outputs[condition] = model(**kwargs)
    g, k = batches["geometry_only"], batches["known_partner"]
    go, ko = outputs["geometry_only"], outputs["known_partner"]
    report = {
        "complex_id": row["complex_id"], "side": args.side,
        "visible_counts": {
            c: {s: int(batches[c][f"{s}_visible"].sum()) for s in ("protein", "rna")}
            for c in batches},
        "input_rms": {key: rms(g[key], k[key]) for key in (
            "protein_prior_logits", "rna_prior_logits", "protein_decode", "rna_decode")},
        "output_rms": {key: rms(go[key], ko[key]) for key in (
            f"{args.side}_partner_distribution", f"{args.side}_candidate_delta",
            f"{args.side}_repair_gate_logits", f"{args.side}_effective_repair_gate",
            f"{args.side}_logits")},
        "top1_changes": int((go[f"{args.side}_logits"].argmax(-1)
                             != ko[f"{args.side}_logits"].argmax(-1)).sum()),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
