"""Protocol audit for the clean-bilateral causal proposal path.

This is a real one-complex GPU audit, not a unit-test substitute.  It checks
that future partner sequence values cannot affect an earlier target position,
that task-aware full atoms are only used for a fixed partner, and that the
new independent chemistry/priority paths are finite.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import torch
import yaml


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/root/autodl-tmp/pri/experiments/PRMPNN")
    parser.add_argument("--manifest", default="baselines/common/val.jsonl")
    parser.add_argument("--config", default="configs/benchmark_v7_causal_bilateral.yaml")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    root = Path(args.root)
    config = yaml.safe_load((root / args.config).read_text())
    from train_prmpnn import _load_jsonl, _prepare
    from prmpnn_benchmark.audit import interface_contact_pairs_from_payload, interface_masks_from_payload
    from prmpnn_benchmark.clean_bilateral import CleanBilateralAdapter
    from prmpnn_benchmark.data import backbone_from_payload, load_payload
    from prmpnn_benchmark.geometry import build_safe_graph
    from prmpnn_benchmark.prior import FrozenMPNNWrapper
    from prmpnn_benchmark.tasks import (make_design_masks, make_global_decode_ranks,
                                        make_hierarchical_decode_ranks,
                                        make_paired_hierarchical_decode_ranks)
    from prmpnn_benchmark.v3 import graph_shells, neighbor_adjacency
    from pri import priors

    device = torch.device(args.device)
    pp, rp = priors.load(args.device)
    modules = {
        "load_payload": load_payload, "backbone_from_payload": backbone_from_payload,
        "make_design_masks": make_design_masks, "make_global_decode_ranks": make_global_decode_ranks,
        "make_hierarchical_decode_ranks": make_hierarchical_decode_ranks,
        "make_paired_hierarchical_decode_ranks": make_paired_hierarchical_decode_ranks,
        "graph_shells": graph_shells, "neighbor_adjacency": neighbor_adjacency,
        "build_safe_graph": build_safe_graph, "FrozenMPNNWrapper": FrozenMPNNWrapper,
        "interface_masks_from_payload": interface_masks_from_payload,
        "interface_contact_pairs_from_payload": interface_contact_pairs_from_payload,
    }
    rows = _load_jsonl(root / args.manifest)
    if not rows:
        raise RuntimeError("empty validation manifest")
    row = rows[0]
    partial = _prepare(row, "joint", "global", "partial_partner", "joint_random",
                       20261130, config, pp, rp, device, modules)
    known = _prepare(row, "protein_only", "interface_block", "known_partner", "protein_first",
                     20261131, config, pp, rp, device, modules)
    known_rna = _prepare(row, "rna_only", "interface_block", "known_partner", "rna_first",
                         20261132, config, pp, rp, device, modules)
    assert partial["atom_policy"] == "safe_only", partial["atom_policy"]
    assert known["atom_policy"] == "fixed_partner_full", known["atom_policy"]
    assert known_rna["atom_policy"] == "fixed_partner_full", known_rna["atom_policy"]

    model = CleanBilateralAdapter(
        partial["protein_decode"].shape[-1], partial["rna_decode"].shape[-1],
        partial["graph"].feature_dim,
        int(config["model"]["pair_hidden_dim"]),
        float(config["model"]["distance_temperature"]),
        float(config["model"]["protein_correction_radius_angstrom"]),
        float(config["model"]["rna_correction_radius_angstrom"]),
        float(config["model"]["protein_prior_margin_threshold"]),
        float(config["model"]["rna_prior_margin_threshold"]),
        float(config["model"]["prior_margin_gate_temperature"]),
        float(config["model"]["prior_margin_gate_floor"]),
        float(config["model"]["interface_block_fraction_protein"]),
        float(config["model"]["interface_block_fraction_rna"]),
        1.0, 1.0, True,
        bool(config["model"].get("rna_direct_reranker", False)),
        bool(config["model"].get("protein_candidate_neighborhood", False)),
        bool(config["model"].get("protein_direct_reranker", False))).to(device).eval()

    def run(batch: dict):
        inputs = {key: batch[key] for key in (
            "protein_prior_logits", "rna_prior_logits", "protein_decode", "rna_decode",
            "protein_struct", "rna_struct", "protein_tokens", "rna_tokens",
            "protein_visible", "rna_visible", "protein_rank", "rna_rank", "graph",
            "protein_design", "rna_design",
            "protein_structure_only_logits", "rna_structure_only_logits",
            "protein_structure_only_decode", "rna_structure_only_decode")}
        inputs["protein_interface"] = batch["protein_model_interface"]
        inputs["rna_interface"] = batch["rna_model_interface"]
        return model(**inputs)

    with torch.no_grad():
        output = run(partial)
    for key in ("protein_logits", "rna_logits", "j_raw", "protein_priority_logits",
                "rna_priority_logits"):
        assert torch.isfinite(output[key]).all(), key

    # Choose an earliest protein design site.  Mutate only RNA sites that are
    # strictly later than that rank.  Its output must be bit-identical because
    # those sites are represented by the structure-only causal proposal.
    p_sites = torch.where(partial["protein_design"])[0]
    p_site = p_sites[torch.argmin(partial["protein_rank"][p_sites])]
    p_rank = int(partial["protein_rank"][p_site])
    mutated = copy.copy(partial)
    mutated["rna_tokens"] = partial["rna_tokens"].clone()
    future = partial["rna_design"] & (partial["rna_rank"] > p_rank)
    mutated["rna_tokens"][future] = (mutated["rna_tokens"][future] + 1) % 4
    with torch.no_grad():
        counterfactual = run(mutated)
    diff = (output["protein_logits"][p_site] - counterfactual["protein_logits"][p_site]).abs().max()
    assert float(diff) < 1.0e-7, float(diff)

    # The proposal itself must also be sequence-free.  This catches a subtler
    # leak than the target-logit counterfactual above: the prior wrapper used
    # to treat earlier decode ranks as visible even when ``visible_mask`` was
    # all false, so a structure-only proposal could still contain native
    # earlier-rank tokens.  Mutating every designed token must not change the
    # structure-only logits when the explicit no-rank-causal contract is used.
    def structure_only(batch: dict, side: str):
        wrapper = batch[f"{side}_wrapper"]
        context = batch[f"{side}_context"]
        target = batch[f"{side}_target"]
        design = batch[f"{side}_design"]
        ranks = batch[f"{side}_rank"]
        return wrapper.forward_teacher_forced(
            context, target, torch.zeros_like(design), ranks,
            design_mask=design, use_rank_causal=False).logits

    mutated_all = copy.copy(partial)
    mutated_all["protein_target"] = partial["protein_target"].clone()
    mutated_all["rna_target"] = partial["rna_target"].clone()
    mutated_all["protein_target"][partial["protein_design"]] = (
        mutated_all["protein_target"][partial["protein_design"]] + 1) % 20
    mutated_all["rna_target"][partial["rna_design"]] = (
        mutated_all["rna_target"][partial["rna_design"]] + 1) % 4
    with torch.no_grad():
        p_structure_a = structure_only(partial, "protein")
        r_structure_a = structure_only(partial, "rna")
        # The wrapper receives the mutated target only; all other structure
        # and visibility inputs remain identical.
        p_structure_b = mutated_all["protein_wrapper"].forward_teacher_forced(
            mutated_all["protein_context"], mutated_all["protein_target"],
            torch.zeros_like(mutated_all["protein_design"]),
            mutated_all["protein_rank"],
            design_mask=mutated_all["protein_design"], use_rank_causal=False).logits
        r_structure_b = mutated_all["rna_wrapper"].forward_teacher_forced(
            mutated_all["rna_context"], mutated_all["rna_target"],
            torch.zeros_like(mutated_all["rna_design"]),
            mutated_all["rna_rank"],
            design_mask=mutated_all["rna_design"], use_rank_causal=False).logits
    structure_diff = max(float((p_structure_a - p_structure_b).abs().max()),
                         float((r_structure_a - r_structure_b).abs().max()))
    assert structure_diff < 1.0e-7, structure_diff

    report = {
        "status": "PASS", "complex_id": partial["complex_id"],
        "partial_atom_policy": partial["atom_policy"],
        "known_partner_atom_policy": known["atom_policy"],
        "known_partner_rna_atom_policy": known_rna["atom_policy"],
        "future_token_counterfactual_max_abs_diff": float(diff),
        "structure_only_native_counterfactual_max_abs_diff": structure_diff,
        "graph_feature_dim": partial["graph"].feature_dim,
        "protein_edge_count": int(partial["graph"].edge_index.shape[1]),
        "finite": True,
        "chemistry_parameters": int(sum(p.numel() for n, p in model.named_parameters()
                                         if "chemistry_table" in n)),
        "priority_parameters": int(sum(p.numel() for n, p in model.named_parameters()
                                        if "priority_head" in n)),
        "test_accessed": False,
    }
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
