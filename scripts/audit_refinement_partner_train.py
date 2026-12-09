"""Compare partner interventions on the exact prior-first Protein query.

Train only: no optimization, validation selection, or Test access. For each
selected target site the target prior and generated target history stay fixed;
only the complete partner sequence/state is changed and recomputed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch
import yaml


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--sites-per-complex", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.count < 1 or args.sites_per_complex < 1:
        raise ValueError("count and sites-per-complex must be positive")
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    from scripts.train_prmpnn import (
        _generate_prior_baseline, _install_pri_root, _load_jsonl, _prepare)
    _install_pri_root(config)
    from pri import priors
    from prmpnn_benchmark.audit import (
        interface_contact_pairs_from_payload, interface_masks_from_payload)
    from prmpnn_benchmark.data import backbone_from_payload, load_payload
    from prmpnn_benchmark.engine import (
        _autoregressive_model_inputs, _deranged_visible_tokens)
    from prmpnn_benchmark.geometry import build_safe_graph
    from prmpnn_benchmark.prior import FrozenMPNNWrapper
    from prmpnn_benchmark.tasks import make_design_masks, make_global_decode_ranks
    from scripts.audit_same_history_counterfactual import _load_minimal_model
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
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    records = []
    model = None
    inspected = 0
    for index, row in enumerate(_load_jsonl(root / "baselines/common/train.jsonl")):
        if inspected >= args.count:
            break
        try:
            batch = _prepare(row, "joint", "interface_block", "partial_partner",
                             "interface_first", 20270408 + index, config,
                             pp, rp, device, modules)
        except ValueError:
            continue
        if model is None:
            model = _load_minimal_model(root, config, batch, checkpoint, device)
            model.core.directional_stage = {"protein": "all", "rna": "all"}
        graph = batch["graph"]
        pi = graph.edge_index[0, graph.distances <= float(
            config["model"]["protein_correction_radius_angstrom"])]
        evidence = torch.zeros_like(batch["protein_design"], dtype=torch.bool)
        evidence[pi] = True
        sites = torch.where(
            batch["protein_design"].bool()
            & batch["protein_interface"].bool() & evidence)[0].tolist()
        if not sites:
            continue
        batch["refinement_generation_seed"] = 20270408 + index
        p_tokens, r_tokens = _generate_prior_baseline(batch, config)
        inspected += 1
        for position in sites[:args.sites_per_complex]:
            p_fixed = torch.ones_like(batch["protein_design"], dtype=torch.bool)
            p_fixed[position] = False
            r_fixed = torch.ones_like(batch["rna_design"], dtype=torch.bool)
            p_out = batch["protein_wrapper"].forward_teacher_forced(
                batch["protein_context"], p_tokens, p_fixed,
                batch["protein_rank"], design_mask=batch["protein_design"])
            label = int(batch["protein_target"][position])
            views = {}
            for condition, partner in (
                ("generated", r_tokens),
                ("native", batch["rna_target"]),
                ("deranged", _deranged_visible_tokens(
                    batch["rna_target"], r_fixed, 4,
                    batch.get("rna_chain_labels"))),
            ):
                r_out = batch["rna_wrapper"].forward_teacher_forced(
                    batch["rna_context"], partner, r_fixed,
                    batch["rna_rank"], design_mask=batch["rna_design"])
                inputs = _autoregressive_model_inputs(
                    dict(batch, model=model), p_out, r_out, p_tokens,
                    partner, p_fixed, r_fixed, p_fixed, r_fixed)
                with torch.no_grad():
                    outputs = model(**inputs)
                prior = p_out.logits[position]
                correction = outputs["protein_candidate_delta"][position]
                candidate = prior + correction
                views[condition] = {
                    "prior_top1": int(prior.argmax()),
                    "candidate_top1": int(candidate.argmax()),
                    "candidate_target_logprob": float(
                        candidate.log_softmax(-1)[label]),
                    "candidate_delta": correction.detach().cpu().tolist(),
                    "pair_delta": outputs[
                        "protein_pair_primary_delta"][position].detach().cpu().tolist(),
                }
            records.append({
                "complex_id": row["complex_id"],
                "position": position, "native_target": label,
                "conditions": views,
            })
    if not records:
        raise RuntimeError("no Train sites with both interface label and safe evidence")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "split": "train", "checkpoint": str(args.checkpoint),
        "n_complexes": inspected, "n_sites": len(records),
        "records": records,
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "n_complexes": inspected,
                      "n_sites": len(records)}))


if __name__ == "__main__":
    main()
