"""Train the PRMPNN cross-polymer adapter on the active strict split.

This script deliberately trains only on ``train.jsonl`` and selects the best
checkpoint from a fixed, natural-distribution validation plan.  Test is not
opened by this code path.  The frozen ProteinMPNN/RNA-MPNN priors are used
only through the audited causal wrapper; partner sequence visibility is
explicitly controlled by the task condition and global decode ranks.
"""

from __future__ import annotations

import argparse
import csv
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
from typing import Any

import numpy as np
import torch
import yaml


def _code_digest(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted((root / "prmpnn_benchmark").glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _install_pri_root(config: dict[str, Any]) -> Path:
    root = Path(config["paths"]["pri_root"])
    os.environ["PRMPNN_PRI_ROOT"] = str(root)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def _sample_choice(rng: random.Random, values: dict[str, float]) -> str:
    names, weights = zip(*values.items())
    return rng.choices(names, weights=weights, k=1)[0]


def _resolve_model_type(config: dict[str, Any], override: str | None) -> str:
    if override:
        return override
    declared = str(config.get("model", {}).get("architecture", "")).lower()
    if declared:
        return declared
    name = str(config.get("model", {}).get("name", "")).lower()
    if "v3" in name:
        return "pairwise_v3"
    if "v2" in name or "pairwise" in name:
        return "pairwise_v2"
    return "sparse_graph"


def _training_spec(step: int, rng: random.Random, config: dict[str, Any],
                   balanced: bool = False) -> tuple[str, str, str]:
    """Return one auditable task/mask/decode draw for a training step."""
    if not balanced:
        task_type = _sample_choice(rng, config["training"]["task_sampling"])
        mask_mode = _sample_choice(rng, config["training"]["mask_sampling"])
        if task_type == "joint":
            partner_condition = "partial_partner"
            decode_policy = _sample_choice(rng, config["training"].get(
                "decode_sampling", {"protein_first": 1, "rna_first": 1, "joint_random": 1}))
        else:
            partner_condition = _sample_choice(
                rng, config["training"].get("single_side_partner_sampling",
                                            {"geometry_only": 0.5, "known_partner": 0.5}))
            default = ({"protein_first": 0.4, "protein_first_reverse": 0.3,
                        "joint_random": 0.3} if task_type == "protein_only" else
                       {"rna_first": 0.4, "rna_first_reverse": 0.3,
                        "joint_random": 0.3})
            decode_policy = _sample_choice(rng, config["training"].get(
                f"{task_type}_decode_sampling", default))
        return task_type, mask_mode, decode_policy

    # Balanced mode remains deterministic, but it must still execute the
    # configured distributions rather than replacing them with a hidden
    # hard-coded curriculum.
    draw = random.Random(int(hashlib.sha256(
        f"balanced|{step}".encode()).hexdigest()[:16], 16))
    task_type = _sample_choice(draw, config["training"]["task_sampling"])
    mask_mode = _sample_choice(draw, config["training"]["mask_sampling"])
    if task_type == "joint":
        partner_condition = "partial_partner"
        decode_policy = _sample_choice(draw, config["training"].get(
            "decode_sampling", {"interface_first": 1.0}))
    else:
        partner_condition = _sample_choice(draw, config["training"].get(
            "single_side_partner_sampling", {"geometry_only": 0.5, "known_partner": 0.5}))
        default = ({"protein_first": 0.4, "protein_first_reverse": 0.3,
                    "joint_random": 0.3} if task_type == "protein_only" else
                   {"rna_first": 0.4, "rna_first_reverse": 0.3,
                    "joint_random": 0.3})
        decode_policy = _sample_choice(draw, config["training"].get(
            f"{task_type}_decode_sampling", default))
    return task_type, mask_mode, decode_policy


def _hard_pool(rows: list[dict[str, Any]], audit_path: Path) -> list[dict[str, Any]]:
    scores: dict[str, float] = {}
    interface_path = audit_path / "interface_manifest.csv"
    if interface_path.is_file():
        with interface_path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                scores[row["complex_id"]] = float(row.get("interface_atom_pair_count", 0.0))
    if not scores:
        return rows
    ordered = sorted(rows, key=lambda row: scores.get(row["complex_id"], 0.0), reverse=True)
    return ordered[:max(1, len(ordered) // 3)]


def _interface_pool(rows: list[dict[str, Any]], audit_path: Path,
                    task_type: str) -> list[dict[str, Any]]:
    """Select complexes with audited interface sites on every active side."""
    counts: dict[str, tuple[int, int]] = {}
    interface_path = audit_path / "interface_manifest.csv"
    if interface_path.is_file():
        with interface_path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                counts[row["complex_id"]] = (
                    int(float(row.get("protein_interface_count", 0))),
                    int(float(row.get("rna_interface_count", 0))))
    def eligible(row: dict[str, Any]) -> bool:
        p_count, r_count = counts.get(row["complex_id"], (0, 0))
        return ((task_type == "rna_only" or p_count > 0)
                and (task_type == "protein_only" or r_count > 0))
    selected = [row for row in rows if eligible(row)]
    if not selected:
        raise ValueError(f"no audited interface-eligible rows for {task_type}")
    return selected


def _make_plan(rows: list[dict[str, Any]], seed: int, count: int,
               phase: str = "standard",
               refinement_mask_mode: str = "interface_block") -> list[dict[str, Any]]:
    """Create a deterministic joint interface-first selection panel.

    Checkpoint selection targets the deployed bilateral generator.  Cycling
    task families here previously meant small panels could contain no joint
    example at all while still being labelled interface-first validation.
    """
    rng = random.Random(seed)
    selected = list(rows)
    rng.shuffle(selected)
    selected = selected[:min(count, len(selected))]
    plan = []
    directional_phases = {"protein_direction": "protein", "rna_direction": "rna",
                          "protein_gate": "protein", "rna_gate": "rna",
                          "protein_delta": "protein", "rna_delta": "rna"}
    refinement_phases = {
        "protein_refine", "rna_refine", "protein_refine_gate",
        "rna_refine_gate", "protein_refine_delta", "rna_refine_delta"}
    if phase in directional_phases:
        side = directional_phases[phase]
        task_type = f"{side}_only"
        decodes = (f"{side}_first", f"{side}_first_reverse")
        for index, row in enumerate(selected):
            decode_policy = decodes[index % len(decodes)]
            plan.append({"row": row, "task_type": task_type,
                         "partner_condition": "known_partner",
                         "decode_policy": decode_policy,
                         "mask_mode": "interface_block",
                        "seed": int(hashlib.sha256(
                            # Gate, delta and all-parameter stages for one
                            # direction must be evaluated on the identical
                            # masks and decode orders.  Using the phase name
                            # here silently changed the validation problem at
                            # every stage transition.
                            f"val|{side}_direction|{seed}|{row['complex_id']}|{index}".encode()
                         ).hexdigest()[:16], 16)})
        return plan
    if phase in refinement_phases:
        # Refinement training is a fixed prior-first interface problem.  The
        # old fall-through below silently changed validation to global,
        # contiguous and scattered joint masks, so the refinement stages did
        # not select on the state distribution they trained on.  Keep one
        # canonical plan for all refinement/gate/delta stages so checkpoints
        # are comparable and the same generated-history contract is measured.
        for index, row in enumerate(selected):
            plan.append({"row": row, "task_type": "joint",
                         "partner_condition": "partial_partner",
                         "decode_policy": "interface_first",
                         "mask_mode": refinement_mask_mode,
                         "seed": int(hashlib.sha256(
                             f"val|prior_refinement|{seed}|{row['complex_id']}|{index}".encode()
                         ).hexdigest()[:16], 16)})
        return plan
    modes = ("global", "contiguous", "scattered")
    for index, row in enumerate(selected):
        mode = modes[index % len(modes)]
        plan.append({"row": row, "task_type": "joint",
                     "partner_condition": "partial_partner",
                     "decode_policy": "interface_first", "mask_mode": mode,
                     "seed": int(hashlib.sha256(
                         f"val|{seed}|{row['complex_id']}|{index}".encode()).hexdigest()[:16], 16)})
    return plan


def _prepare(row: dict[str, Any], task_type: str, mask_mode: str,
             partner_condition: str, decode_policy: str, seed: int,
             config: dict[str, Any], pp, rp, device: torch.device,
             modules: dict[str, Any], base_cache: dict[str, Any] | None = None) -> dict[str, Any]:
    load_payload = modules["load_payload"]
    backbone_from_payload = modules["backbone_from_payload"]
    make_design_masks = modules["make_design_masks"]
    make_global_decode_ranks = modules["make_global_decode_ranks"]
    build_safe_graph = modules["build_safe_graph"]
    FrozenMPNNWrapper = modules["FrozenMPNNWrapper"]

    cache_hit = (base_cache is not None
                 and base_cache.get("complex_id") == row["complex_id"])
    if cache_hit:
        base = base_cache
    else:
        payload = load_payload(row["payload_path"])
        sample = payload["sample"]
        p_backbone = backbone_from_payload(payload, "protein")
        r_backbone = backbone_from_payload(payload, "rna")
        interface_masks = modules["interface_masks_from_payload"](
            payload, float(config["geometry"]["interface_eval_threshold_angstrom"]))
        p_wrapper, r_wrapper = FrozenMPNNWrapper(pp), FrozenMPNNWrapper(rp)
        p_context = p_wrapper.encode(p_backbone, sample["id"])
        r_context = r_wrapper.encode(r_backbone, sample["id"])
        from prmpnn_benchmark.v3 import (graph_shells, neighbor_adjacency,
                                         safe_cross_interface_masks)
        zero_p = torch.zeros(len(sample["p_seq"]), dtype=torch.bool)
        zero_r = torch.zeros(len(sample["r_seq"]), dtype=torch.bool)
        graph = build_safe_graph(
            sample["protein"], sample["rna"], zero_p, zero_r,
            atom_policy="safe_only",
            radius=float(config["geometry"]["candidate_radius_angstrom"]),
            max_neighbors=int(config["geometry"]["max_neighbors_per_side"]),
            include_pair_candidate_geometry=bool(
                config["model"].get("protein_contact_geometry", False))).to(device)
        proxy_p_interface, proxy_r_interface = safe_cross_interface_masks(
            graph, float(config["geometry"]["interface_eval_threshold_angstrom"]))
        p_shell = graph_shells(len(sample["p_seq"]), neighbor_adjacency(p_context.idx, p_context.mask),
                               proxy_p_interface.to(device)).cpu()
        r_shell = graph_shells(len(sample["r_seq"]), neighbor_adjacency(r_context.idx, r_context.mask),
                               proxy_r_interface.to(device)).cpu()
        base = {
            "complex_id": row["complex_id"], "payload": payload, "sample": sample,
            "interface_masks": interface_masks, "p_wrapper": p_wrapper,
            "r_wrapper": r_wrapper, "p_context": p_context, "r_context": r_context,
            "graph": graph, "proxy_p_interface": proxy_p_interface,
            "proxy_r_interface": proxy_r_interface, "p_shell": p_shell,
            "r_shell": r_shell,
        }
        if base_cache is not None:
            base_cache.clear()
            base_cache.update(base)
    payload = base["payload"]
    sample = base["sample"]
    interface_masks = base["interface_masks"]
    p_wrapper, r_wrapper = base["p_wrapper"], base["r_wrapper"]
    p_context, r_context = base["p_context"], base["r_context"]
    graph = base["graph"]
    proxy_p_interface, proxy_r_interface = base["proxy_p_interface"], base["proxy_r_interface"]
    p_shell, r_shell = base["p_shell"], base["r_shell"]
    from prmpnn_benchmark.tasks import (make_hierarchical_decode_ranks,
                                        make_paired_hierarchical_decode_ranks)
    p_design, r_design = make_design_masks(len(sample["p_seq"]), len(sample["r_seq"]),
                                           task_type, mask_mode, seed,
                                           sample["protein"]["chain_labels"],
                                           sample["rna"]["chain_labels"],
                                           proxy_p_interface.cpu(), proxy_r_interface.cpu(),
                                           p_shell, r_shell)
    from prmpnn_benchmark.tasks import make_trajectory_visibility
    p_stage_visible = make_trajectory_visibility(mask_mode, p_design, p_shell).to(device)
    r_stage_visible = make_trajectory_visibility(mask_mode, r_design, r_shell).to(device)
    if partner_condition == "known_partner":
        p_visible, r_visible = p_stage_visible.clone(), r_stage_visible.clone()
        if task_type == "protein_only":
            r_visible.fill_(True)
        elif task_type == "rna_only":
            p_visible.fill_(True)
    elif partner_condition == "geometry_only":
        # Keep the target side's fixed sequence visible; hide only the
        # partner side's native sequence.  In a joint geometry-only task both
        # sides are treated as hidden partners (the formal plan does not use
        # this combination, but the rule remains explicit).
        p_visible, r_visible = p_stage_visible.clone(), r_stage_visible.clone()
        if task_type != "protein_only":
            p_visible.zero_()
        if task_type != "rna_only":
            r_visible.zero_()
    elif partner_condition == "partial_partner":
        p_visible, r_visible = p_stage_visible.clone(), r_stage_visible.clone()
    else:
        raise ValueError(partner_condition)
    # Cross-polymer visibility and prior visibility are distinct.  In a
    # geometry-only single-side task the partner sequence must not leak into
    # its frozen-prior hidden state, while the target side keeps its own fixed
    # residues available to its prior.
    p_prior_visible, r_prior_visible = p_stage_visible.clone(), r_stage_visible.clone()
    if partner_condition == "geometry_only":
        if task_type != "protein_only":
            p_prior_visible.zero_()
        if task_type != "rna_only":
            r_prior_visible.zero_()
    if decode_policy == "interface_first":
        p_rank, r_rank = make_paired_hierarchical_decode_ranks(
            p_design, r_design, p_shell, r_shell, graph.edge_index.cpu(), seed ^ 0x5A17,
            pair_edge_scores=-graph.distances.cpu())
    else:
        p_rank, r_rank = make_global_decode_ranks(
            p_design, r_design, decode_policy, seed ^ 0x5A17)
    configured_atom_policy = str(config.get("geometry", {}).get(
        "atom_policy", "safe_only"))
    if configured_atom_policy == "task_aware_fixed_partner_full":
        effective_atom_policy = (
            "fixed_partner_full"
            if partner_condition == "known_partner"
            and task_type in {"protein_only", "rna_only"}
            else "safe_only")
    else:
        effective_atom_policy = configured_atom_policy.replace("task_aware_", "")
    if effective_atom_policy not in {"safe_only", "fixed_partner_full"}:
        raise ValueError(f"unsupported effective atom policy: {effective_atom_policy}")
    if effective_atom_policy == "fixed_partner_full":
        # Full atom context is permitted only for a genuinely fixed partner.
        # It is never used for a designed/partially generated partner, where
        # native identity-dependent atoms would be information leakage.
        graph = build_safe_graph(
            sample["protein"], sample["rna"], p_design, r_design,
            protein_visible=p_visible, rna_visible=r_visible,
            atom_policy="fixed_partner_full",
            radius=float(config["geometry"]["candidate_radius_angstrom"]),
            max_neighbors=int(config["geometry"]["max_neighbors_per_side"]),
            protein_full_atoms=payload["atoms"]["protein"],
            rna_full_atoms=payload["atoms"]["rna"],
            include_pair_candidate_geometry=bool(
                config["model"].get("protein_contact_geometry", False))).to(device)
    p_output = p_wrapper.forward_teacher_forced(
        p_context, sample["p_seq"].to(device), p_prior_visible.to(device), p_rank.to(device),
        design_mask=p_design.to(device))
    r_output = r_wrapper.forward_teacher_forced(
        r_context, sample["r_seq"].to(device), r_prior_visible.to(device), r_rank.to(device),
        design_mask=r_design.to(device))
    # Future partner proposals must be structure-only and target-rank causal.
    # They are deliberately computed with every sequence position hidden; the
    # visible/generated cases are represented by one-hot values in the model.
    p_structure_only = p_wrapper.forward_teacher_forced(
        p_context, sample["p_seq"].to(device),
        torch.zeros_like(p_design, dtype=torch.bool, device=device),
        p_rank.to(device), design_mask=p_design.to(device),
        use_rank_causal=False)
    r_structure_only = r_wrapper.forward_teacher_forced(
        r_context, sample["r_seq"].to(device),
        torch.zeros_like(r_design, dtype=torch.bool, device=device),
        r_rank.to(device), design_mask=r_design.to(device),
        use_rank_causal=False)
    contact_pairs = modules["interface_contact_pairs_from_payload"](
        payload, float(config["geometry"]["interface_eval_threshold_angstrom"])).to(device)
    if graph.edge_index.numel() and contact_pairs.numel():
        width = len(sample["r_seq"])
        graph_keys = graph.edge_index[0].long() * width + graph.edge_index[1].long()
        contact_keys = contact_pairs[:, 0].long() * width + contact_pairs[:, 1].long()
        pair_contact_mask = torch.isin(graph_keys, contact_keys)
    else:
        pair_contact_mask = torch.zeros(graph.edge_index.shape[1], dtype=torch.bool, device=device)
    if config.get("model", {}).get("edge_policy", "all_candidates") == "audited_contacts_only":
        raise RuntimeError(
            "audited_contacts_only is invalid as a model-input edge policy: the mask is "
            "computed from native full-atom contacts, including identity-dependent atoms at "
            "design sites. It may be used only as a training label or evaluation region.")

    return {
        "protein_wrapper": p_wrapper,
        "rna_wrapper": r_wrapper,
        "protein_context": p_context,
        "rna_context": r_context,
        "protein_prior_logits": p_output.logits,
        "rna_prior_logits": r_output.logits,
        "protein_structure_only_logits": p_structure_only.logits,
        "rna_structure_only_logits": r_structure_only.logits,
        "protein_structure_only_decode": p_structure_only.h_decode,
        "rna_structure_only_decode": r_structure_only.h_decode,
        "protein_decode": p_output.h_decode,
        "rna_decode": r_output.h_decode,
        "protein_struct": p_output.h_struct,
        "rna_struct": r_output.h_struct,
        "protein_tokens": sample["p_seq"].to(device),
        "rna_tokens": sample["r_seq"].to(device),
        "protein_visible": p_visible.to(device),
        "rna_visible": r_visible.to(device),
        "protein_prior_visible": p_prior_visible.to(device),
        "rna_prior_visible": r_prior_visible.to(device),
        "protein_rank": p_rank.to(device),
        "rna_rank": r_rank.to(device),
        "graph": graph,
        "protein_target": sample["p_seq"].to(device),
        "rna_target": sample["r_seq"].to(device),
        "protein_chain_labels": sample["protein"]["chain_labels"].to(device),
        "rna_chain_labels": sample["rna"]["chain_labels"].to(device),
        "protein_design": p_design.to(device),
        "rna_design": r_design.to(device),
        "protein_interface": interface_masks[0].to(device),
        "rna_interface": interface_masks[1].to(device),
        # Identity-neutral model inputs.  Native full-atom interface labels
        # above remain supervision/evaluation labels only.
        "protein_model_interface": proxy_p_interface.to(device),
        "rna_model_interface": proxy_r_interface.to(device),
        "protein_shell": p_shell.to(device),
        "rna_shell": r_shell.to(device),
        "protein_coords": sample["protein"]["coords"].to(device),
        "rna_coords": sample["rna"]["coords"].to(device),
        "protein_atom_mask": sample["protein"]["atom_mask"].to(device),
        "rna_atom_mask": sample["rna"]["atom_mask"].to(device),
        "pair_contact_mask": pair_contact_mask,
        "task_type": task_type,
        "complex_id": sample["id"],
        "mask_mode": mask_mode,
        "partner_condition": partner_condition,
        "decode_policy": decode_policy,
        "atom_policy": effective_atom_policy,
    }


def _forward_metrics(model, batch: dict[str, Any], metrics_module) -> tuple[dict[str, torch.Tensor], list[dict]]:
    model_inputs = {key: batch[key] for key in (
        "protein_prior_logits", "rna_prior_logits", "protein_decode", "rna_decode",
        "protein_struct", "rna_struct", "protein_tokens", "rna_tokens",
        "protein_visible", "rna_visible", "protein_rank", "rna_rank", "graph")}
    if getattr(model, "requires_design_masks", False):
        model_inputs["protein_design"] = batch["protein_design"]
        model_inputs["rna_design"] = batch["rna_design"]
    if getattr(model, "supports_interface_masks", False):
        model_inputs["protein_interface"] = batch["protein_model_interface"]
        model_inputs["rna_interface"] = batch["rna_model_interface"]
    if getattr(model, "requires_structure_only_proposals", False):
        model_inputs["protein_structure_only_logits"] = batch[
            "protein_structure_only_logits"]
        model_inputs["rna_structure_only_logits"] = batch[
            "rna_structure_only_logits"]
        model_inputs["protein_structure_only_decode"] = batch[
            "protein_structure_only_decode"]
        model_inputs["rna_structure_only_decode"] = batch[
            "rna_structure_only_decode"]
    if getattr(model, "requires_fixed_partner_masks", False):
        model_inputs["protein_fixed"] = batch["protein_visible"]
        model_inputs["rna_fixed"] = batch["rna_visible"]
    with torch.no_grad():
        output = model(**model_inputs)
    rows = []
    common = {"task_type": batch["task_type"], "mask_mode": batch["mask_mode"],
              "partner_condition": batch["partner_condition"], "decode_policy": batch["decode_policy"]}
    if batch["protein_design"].any():
        rows.extend(metrics_module.evaluate_side(
            "PRMPNN", batch["complex_id"], "protein", output["protein_logits"],
            batch["protein_target"], batch["protein_design"], batch["protein_interface"],
            shell=batch["protein_shell"], **common))
        rows.extend(metrics_module.evaluate_side(
            "proteinmpnn_official", batch["complex_id"], "protein",
            batch["protein_prior_logits"], batch["protein_target"],
            batch["protein_design"], batch["protein_interface"],
            shell=batch["protein_shell"], **common))
    if batch["rna_design"].any():
        rows.extend(metrics_module.evaluate_side(
            "PRMPNN", batch["complex_id"], "rna", output["rna_logits"],
            batch["rna_target"], batch["rna_design"], batch["rna_interface"],
            shell=batch["rna_shell"], **common))
        rows.extend(metrics_module.evaluate_side(
            "rna_only_mpnn_prior", batch["complex_id"], "rna",
            batch["rna_prior_logits"], batch["rna_target"],
            batch["rna_design"], batch["rna_interface"],
            shell=batch["rna_shell"], **common))
    return output, rows


def _geometry_decode_region(batch: dict[str, Any], side: str, fraction: float):
    """Return the label-free interface seed and shells used at deployment."""
    from prmpnn_benchmark.v3 import graph_shells, neighbor_adjacency

    design = batch[f"{side}_design"].bool()
    edge_axis = 0 if side == "protein" else 1
    node_index = batch["graph"].edge_index[edge_axis]
    priority = batch["graph"].distances.new_full((len(design),), float("-inf"))
    for node in torch.unique(node_index):
        node_edges = node_index == node
        priority[node] = (-batch["graph"].distances[node_edges]).max()
    interface = torch.zeros_like(design)
    indices = torch.where(design)[0]
    if indices.numel():
        count = max(1, int(indices.numel() * fraction))
        chosen = indices[torch.topk(
            priority[indices], min(count, int(indices.numel()))).indices]
        interface[chosen] = True
    shell = graph_shells(
        len(design), neighbor_adjacency(
            batch[f"{side}_context"].idx, batch[f"{side}_context"].mask),
        interface)
    return interface, shell


@torch.no_grad()
def _generate_prior_baseline(batch: dict[str, Any], config: dict[str, Any]):
    """Generate the exact frozen-prior sequence used by formal evaluation."""
    from prmpnn_benchmark.v3_inference import (
        generate_interface_first, refine_prior_sequences_bilaterally)

    pd, rd = batch["protein_design"].bool(), batch["rna_design"].bool()

    def prior_step(p_tokens, r_tokens, p_fixed, r_fixed, p_rank, r_rank):
        p_visible = batch["protein_prior_visible"] | (p_fixed & pd)
        r_visible = batch["rna_prior_visible"] | (r_fixed & rd)
        p_out = batch["protein_wrapper"].forward_teacher_forced(
            batch["protein_context"], p_tokens, p_visible, p_rank,
            design_mask=pd)
        r_out = batch["rna_wrapper"].forward_teacher_forced(
            batch["rna_context"], r_tokens, r_visible, r_rank,
            design_mask=rd)
        edge_count = batch["graph"].edge_index.shape[1]
        return {"protein_logits": p_out.logits, "rna_logits": r_out.logits,
                "pair_edge_index": batch["graph"].edge_index,
                "j_aggregate": p_out.logits.new_zeros((edge_count, 20, 4)),
                "protein_partner_distribution": p_out.logits.new_zeros(
                    (edge_count, 20)),
                "rna_partner_distribution": r_out.logits.new_zeros(
                    (edge_count, 4))}

    if batch["decode_policy"] != "interface_first":
        raise ValueError("prior-refinement training requires interface_first decoding")
    _, protein_shell = _geometry_decode_region(
        batch, "protein", float(config["model"].get(
            "interface_block_fraction_protein", 0.15)))
    _, rna_shell = _geometry_decode_region(
        batch, "rna", float(config["model"].get(
            "interface_block_fraction_rna", 0.50)))
    generated = generate_interface_first(
        prior_step, batch["protein_target"], batch["rna_target"], pd, rd,
        protein_shell, rna_shell,
        beam_size=int(config["inference"].get("beam_size", 8)),
        candidates_per_site=int(config["inference"].get(
            "candidates_per_site", 4)),
        pair_weight=0.0,
        seed=int(batch["refinement_generation_seed"]),
        pair_edge_scores=-batch["graph"].distances,
        refinement_sweeps=int(config["inference"].get("refinement_sweeps", 0)),
        completion_candidates=int(config["inference"].get(
            "completion_candidates", 4)))
    # Formal refinement validation first performs the same interface-first
    # prior generation, then runs the decoder-matched Jacobi prior-control
    # sweep.  Training previously stopped after the legacy in-generator
    # refinement, so gate/delta heads learned on a different generated-history
    # distribution than deployment.  Reuse the exact second-stage control
    # here; no native target sequence enters either stage.
    refined = refine_prior_sequences_bilaterally(
        prior_step, generated.protein_sequence, generated.rna_sequence,
        pd, rd, protein_shell, rna_shell,
        batch["protein_rank"], batch["rna_rank"],
        sweeps=int(config["inference"].get("prior_refinement_sweeps", 1)),
        side_order=tuple(config["inference"].get(
            "prior_refinement_side_order", ["protein", "rna"])),
        max_shell=int(config["inference"].get(
            "prior_refinement_max_shell", 1)))
    return (refined.protein_sequence.detach(),
            refined.rna_sequence.detach())


def _optimizer_parameter_groups(model: torch.nn.Module, learning_rate: float,
                                head_multiplier: float) -> list[dict[str, Any]]:
    """Warm up PRMPNN residual/output heads without changing the protocol."""
    if learning_rate <= 0.0 or head_multiplier <= 0.0:
        raise ValueError("learning_rate and head_multiplier must be positive")
    # These are the newly added causal residual paths. The frozen priors are
    # not part of ``model``; all remaining adapter parameters keep the base LR.
    fast_fragments = (
        "core.protein_from_rna.", "core.rna_from_protein.",
        "core.pair_factor.pair_head.", "core.pair_factor.p_unary.",
        "core.pair_factor.rna_pair_head.",
        "core.pair_factor.r_unary.", "core.global_protein.",
        "core.global_rna.", "core.local_protein.", "core.local_rna.",
        "core.interface_memory.p_read.", "core.interface_memory.r_read.",
    )
    base, fast = [], []
    for name, parameter in model.named_parameters():
        (fast if any(name.startswith(fragment) for fragment in fast_fragments)
         else base).append(parameter)
    if not fast:
        return [{"params": base, "lr": learning_rate}]
    groups: list[dict[str, Any]] = []
    if base:
        groups.append({"params": base, "lr": learning_rate})
    groups.append({"params": fast, "lr": learning_rate * head_multiplier})
    return groups


def _independent_side_optimizer_groups(model: torch.nn.Module, side: str,
                                       learning_rate: float,
                                       head_multiplier: float) -> list[dict[str, Any]]:
    """Build an optimizer for exactly one directional PRMPNN partition."""
    if not hasattr(model, "trainable_parameter_groups"):
        raise ValueError("independent_side_optimizers requires PRMPNN side partitions")
    if side not in {"protein", "rna"}:
        raise ValueError(f"unknown side: {side}")
    owned = {id(value) for value in model.trainable_parameter_groups()[side]}
    fast_fragments = (
        "protein_from_rna.", "rna_from_protein.",
        "pair_factor.pair_head.", "pair_factor.p_unary.",
        "pair_factor.rna_pair_head.", "pair_factor.r_unary.",
        "global_protein.", "global_rna.", "local_protein.", "local_rna.",
        "interface_memory.p_read.", "interface_memory.r_read.",
    )
    base, fast = [], []
    for name, parameter in model.named_parameters():
        # Optimizer ownership is a stable model contract; ``requires_grad``
        # is transient stage state.  Filtering frozen parameters here made
        # optimizer construction depend on the old bug that kept the inactive
        # direction trainable.  Keep the complete owned partition in each
        # optimizer. PyTorch safely skips parameters with no gradient, and a
        # later directional/joint stage can re-enable them without rebuilding
        # or losing optimizer state.
        if id(parameter) not in owned:
            continue
        (fast if any(fragment in name for fragment in fast_fragments)
         else base).append(parameter)
    groups: list[dict[str, Any]] = []
    if base:
        groups.append({"params": base, "lr": learning_rate})
    if fast:
        groups.append({"params": fast, "lr": learning_rate * head_multiplier})
    if not groups:
        raise ValueError(f"empty optimizer partition: {side}")
    return groups


@contextmanager
def _validation_runtime(model, runtime: str = "deployment"):
    """Select explicit gated-deployment or phase-candidate semantics."""
    if runtime not in {"deployment", "candidate"}:
        raise ValueError(f"unsupported validation runtime: {runtime}")
    if runtime == "candidate":
        yield
        return
    core = getattr(model, "core", None)
    if core is None or not hasattr(core, "directional_stage"):
        yield
        return
    saved = dict(core.directional_stage)
    core.directional_stage = {"protein": "all", "rna": "all"}
    try:
        yield
    finally:
        core.directional_stage = saved


def _run_validation(model, plan, config, pp, rp, device, modules) -> tuple[float, dict[str, Any]]:
    # Validation must be deterministic even if a future adapter revision adds
    # dropout/batch-statistics.  train_step() explicitly restores train mode
    # on the next optimization step.
    model.eval()
    metrics_module = modules["metrics"]
    rows = []
    generated_recovery: dict[str, list[float]] = {"protein": [], "rna": []}
    generated_prior_recovery: dict[str, list[float]] = {"protein": [], "rna": []}
    decision_transitions = {
        side: {"wrong_to_right": 0, "right_to_wrong": 0,
               "both_right": 0, "both_wrong": 0, "tokens": 0}
        for side in ("protein", "rna")}
    generation_regions = ("overall", "interface", "non_interface",
                          "shell_1", "shell_2", "shell_3", "distal")
    generated_region_values = {
        side: {region: {"model": [], "prior": []}
               for region in generation_regions}
        for side in ("protein", "rna")}
    generated_per_complex: list[dict[str, Any]] = []
    generated_region_transitions = {
        side: {region: {"wrong_to_right": 0, "right_to_wrong": 0,
                        "both_right": 0, "both_wrong": 0, "tokens": 0}
               for region in generation_regions}
        for side in ("protein", "rna")}
    gate_logits_by_side: dict[str, list[torch.Tensor]] = {"protein": [], "rna": []}
    gate_targets_by_side: dict[str, list[torch.Tensor]] = {"protein": [], "rna": []}
    actual_gate_logits_by_side: dict[str, list[torch.Tensor]] = {
        "protein": [], "rna": []}
    actual_gate_targets_by_side: dict[str, list[torch.Tensor]] = {
        "protein": [], "rna": []}
    gate_trace_summary = {
        side: {"sites": 0, "evidence_sites": 0, "positive": 0,
               "repairs": 0, "regressions": 0}
        for side in ("protein", "rna")}
    # Teacher-forced candidate_audit is retained for compatibility, but it is
    # not a valid certificate for a refinement checkpoint.  This audit is
    # populated from the generated-prior refinement trace below.
    causal_refinement_audit = {
        side: {"sites": 0, "prior_wrong_sites": 0,
               "candidate_top1": 0, "actual_top1": 0,
               "candidate_repairs": 0, "candidate_regressions": 0,
               "actual_repairs": 0, "actual_regressions": 0,
               "trace_records": 0,
               "trace_with_candidate": 0, "trace_with_gate": 0,
               "trace_with_evidence": 0}
        for side in ("protein", "rna")}
    refinement_trace_observability = {
        "complexes": 0, "generated_trace_records": 0,
        "control_trace_records": 0,
        "plan_items": 0, "interface_first_items": 0,
        "refine_condition_true": 0,
        "runtime_phase": None,
        "prior_then_bilateral_refine": bool(config.get("inference", {}).get(
            "prior_then_bilateral_refine", False)),
        "phase": phase if "phase" in locals() else "unknown"}
    calibration_records: list[dict[str, Any]] = []
    phase = str(config.get("training", {}).get("phase", "standard"))
    refinement_trace_observability["phase"] = phase
    refinement_phase = phase in {
        "protein_refine", "rna_refine", "protein_refine_gate",
        "rna_refine_gate", "protein_refine_delta", "rna_refine_delta"}
    refinement_trace_observability["refinement_phase"] = refinement_phase
    gate_identity_audit = {
        "phase": phase,
        "comparisons": 0,
        "mismatches": 0,
        "semantics": (
            "A refine-gate checkpoint is initialized from a non-identity "
            "candidate checkpoint.  The gate stage freezes the correction "
            "path but is allowed to select that candidate; therefore output "
            "identity with the prior is an audit statistic, not a validity "
            "contract."
        ),
    }
    candidate_audit = {side: {"sites": 0, "rank_improved": 0,
                              "top1_improved": 0,
                              "design_sites": 0, "prior_top1": 0,
                              "prior_top4": 0, "candidate_top1": 0,
                              "prior_rank_sum": 0.0, "adapted_rank_sum": 0.0,
                              "prior_margin_sum": 0.0, "adapted_margin_sum": 0.0,
                              "deployed_gate_sum": 0.0, "delta_l2_sum": 0.0}
                       for side in ("protein", "rna")}
    early_metric = str(config.get("training", {}).get(
        "early_stopping", {}).get("metric", ""))
    for item in plan:
        refinement_trace_observability["plan_items"] += 1
        refinement_trace_observability["interface_first_items"] += int(
            item.get("decode_policy") == "interface_first")
        batch = _prepare(item["row"], item["task_type"], item["mask_mode"],
                         item["partner_condition"], item["decode_policy"], item["seed"],
                         config, pp, rp, device, modules)
        adapted, records = _forward_metrics(model, batch, metrics_module)
        rows.extend(records)
        for side in ("protein", "rna"):
            gate_key = f"{side}_repair_gate_logits"
            evidence_key = f"{side}_evidence_mask"
            if gate_key in adapted and evidence_key in adapted:
                active = batch[f"{side}_design"].bool() & adapted[evidence_key].bool()
                if active.any():
                    gate_logits_by_side[side].append(adapted[gate_key][active].detach())
                    prior_wrong = (batch[f"{side}_prior_logits"].argmax(-1)
                                   != batch[f"{side}_target"].long())
                    losses = config.get("training", {}).get("losses", {})
                    target_mode = str(losses.get(
                        f"{side}_repair_gate_target",
                        losses.get("repair_gate_target", "prior_wrong")))
                    gate_target = prior_wrong
                    if target_mode == "interface_prior_wrong":
                        gate_target = prior_wrong & batch[f"{side}_interface"].bool()
                    elif target_mode == "helpful_correction":
                        candidate = adapted.get(f"{side}_candidate_logits")
                        if candidate is None:
                            raise RuntimeError(
                                "helpful_correction gate validation requires candidate logits")
                        labels = batch[f"{side}_target"].long()
                        native_candidate = candidate.gather(1, labels[:, None]).squeeze(1)
                        candidate_other = candidate.clone()
                        candidate_other.scatter_(1, labels[:, None], float("-inf"))
                        candidate_margin = (native_candidate
                                            - candidate_other.max(-1).values)
                        # Match the actual sequence objective: helpful means
                        # the frozen candidate makes the native token the
                        # argmax, not merely that its margin is larger than
                        # the prior's still-wrong margin.
                        helpful = candidate_margin > 0.0
                        gate_target = prior_wrong & helpful
                    elif target_mode != "prior_wrong":
                        raise ValueError(f"unsupported gate validation target: {target_mode}")
                    gate_targets_by_side[side].append(gate_target[active].detach())
            design = batch[f"{side}_design"].bool()
            labels = batch[f"{side}_target"].long()
            prior_logits = batch[f"{side}_prior_logits"].detach()
            adapted_logits = adapted[f"{side}_logits"].detach()
            candidate_logits = adapted.get(
                f"{side}_candidate_logits", adapted_logits).detach()
            candidate_delta = adapted.get(f"{side}_candidate_delta")
            risk_probability = adapted.get(f"{side}_error_probability")
            if candidate_delta is not None and risk_probability is not None:
                interface_values = batch[f"{side}_interface"].bool()
                shell_values = batch[f"{side}_shell"].long()
                for position in torch.where(design)[0].tolist():
                    calibration_records.append({
                        "complex_id": str(batch["complex_id"]),
                        "side": side,
                        "task_type": item["task_type"],
                        "mask_mode": item["mask_mode"],
                        "partner_condition": item["partner_condition"],
                        "decode_policy": item["decode_policy"],
                        "region": ("interface" if bool(interface_values[position])
                                   else "shell_" + str(int(shell_values[position]))),
                        "target": int(labels[position]),
                        "prior_logits": prior_logits[position].cpu().tolist(),
                        "candidate_delta": candidate_delta[position].detach().cpu().tolist(),
                        "risk_probability": float(risk_probability[position]),
                    })
            audit = candidate_audit[side]
            if design.any():
                design_index = torch.where(design)[0]
                design_labels = labels[design_index]
                audit["design_sites"] += int(design.sum())
                audit["prior_top1"] += int(
                    (prior_logits[design_index].argmax(-1) == design_labels).sum())
                audit["candidate_top1"] += int(
                    (candidate_logits[design_index].argmax(-1) == design_labels).sum())
                audit["prior_top4"] += int((
                    prior_logits[design_index].topk(
                        min(4, prior_logits.shape[-1]), dim=-1).indices
                    == design_labels[:, None]).any(-1).sum())
            wrong = design & (prior_logits.argmax(-1) != labels)
            if wrong.any():
                index = torch.where(wrong)[0]
                selected_labels = labels[index]

                def rank_and_margin(values):
                    chosen = values[index]
                    target_value = chosen.gather(
                        1, selected_labels[:, None]).squeeze(1)
                    rank = 1 + (chosen > target_value[:, None]).sum(-1)
                    competitors = chosen.clone()
                    competitors.scatter_(1, selected_labels[:, None], float("-inf"))
                    return rank, target_value - competitors.max(-1).values

                prior_rank, prior_margin = rank_and_margin(prior_logits)
                adapted_rank, adapted_margin = rank_and_margin(candidate_logits)
                audit["sites"] += int(wrong.sum())
                audit["rank_improved"] += int((adapted_rank < prior_rank).sum())
                audit["top1_improved"] += int((adapted_rank == 1).sum())
                audit["prior_rank_sum"] += float(prior_rank.sum())
                audit["adapted_rank_sum"] += float(adapted_rank.sum())
                audit["prior_margin_sum"] += float(prior_margin.sum())
                audit["adapted_margin_sum"] += float(adapted_margin.sum())
                # ``prior_margin_gate`` belongs to the legacy clean-bilateral
                # models.  The current minimal-bilateral model exposes its
                # actual deployed repair confidence as gate logits.  Reading
                # only the legacy key silently serialized every current gate
                # as zero, making the candidate audit look as if the residual
                # path was disabled even when it was active.
                gate_value = adapted.get(f"{side}_effective_repair_gate")
                if gate_value is None:
                    gate_value = adapted.get(f"{side}_prior_margin_gate")
                if gate_value is None:
                    gate_logits = adapted.get(f"{side}_repair_gate_logits")
                    if gate_logits is not None:
                        gate_value = torch.sigmoid(gate_logits)
                if gate_value is not None:
                    audit["deployed_gate_sum"] += float(gate_value[index].sum())
                delta_value = adapted_logits[index] - prior_logits[index]
                audit["delta_l2_sum"] += float(delta_value.square().sum(-1).sqrt().sum())
        if ((early_metric in {"val/interface_first/recovery_macro",
                              "val/free_running_recovery_macro"}
             or refinement_phase)
                and hasattr(model, "core")):
            from prmpnn_benchmark.v3 import graph_shells, neighbor_adjacency
            from prmpnn_benchmark.v3_inference import (
                generate_interface_first, refine_prior_sequences_bilaterally)
            pd, rd = batch["protein_design"].bool(), batch["rna_design"].bool()
            p_fraction = float(model.core.interface_block_fraction_protein)
            r_fraction = float(model.core.interface_block_fraction_rna)

            def select(design, priority, fraction):
                indices = torch.where(design)[0]
                selected = torch.zeros_like(design)
                if len(indices):
                    count = max(1, int(len(indices) * fraction))
                    chosen = indices[torch.topk(priority[indices], min(count, len(indices))).indices]
                    selected[chosen] = True
                return selected

            # The validation problem must be invariant across checkpoints.
            # A previous implementation selected the interface and therefore
            # the decode order with the *current model's* learned priority.
            # That made even the frozen direct-prior recovery drift as the
            # adapter trained.  Use only fixed safe geometry here, identically
            # for PRMPNN and the direct-prior control.
            edge_index = batch["graph"].edge_index
            edge_distance = batch["graph"].distances

            def geometry_priority(length, side_index):
                priority = edge_distance.new_full((length,), float("-inf"))
                if edge_index.numel():
                    node_index = edge_index[side_index]
                    score = -edge_distance
                    for node in torch.unique(node_index):
                        priority[node] = score[node_index == node].max()
                return priority

            p_interface = select(pd, geometry_priority(len(pd), 0), p_fraction)
            r_interface = select(rd, geometry_priority(len(rd), 1), r_fraction)
            p_shell = graph_shells(len(pd), neighbor_adjacency(
                batch["protein_context"].idx, batch["protein_context"].mask), p_interface)
            r_shell = graph_shells(len(rd), neighbor_adjacency(
                batch["rna_context"].idx, batch["rna_context"].mask), r_interface)

            prior_cache: dict[str, dict[tuple[bytes, bytes, bytes], Any]] = {
                "protein": {}, "rna": {}}

            def cached_prior(side, tokens, visible, ranks):
                key = (tokens.detach().cpu().numpy().tobytes(),
                       visible.detach().cpu().numpy().tobytes(),
                       ranks.detach().cpu().numpy().tobytes())
                cache = prior_cache[side]
                if key not in cache:
                    wrapper = batch[f"{side}_wrapper"]
                    cache[key] = wrapper.forward_teacher_forced(
                        batch[f"{side}_context"], tokens, visible, ranks,
                        design_mask=batch[f"{side}_design"])
                return cache[key]

            def step(p_tokens, r_tokens, p_fixed, r_fixed, p_rank, r_rank):
                p_prior_visible = batch["protein_prior_visible"] | (p_fixed & pd)
                r_prior_visible = batch["rna_prior_visible"] | (r_fixed & rd)
                p_out = cached_prior("protein", p_tokens, p_prior_visible, p_rank)
                r_out = cached_prior("rna", r_tokens, r_prior_visible, r_rank)
                kwargs = {"protein_design": pd, "rna_design": rd}
                if getattr(model, "requires_structure_only_proposals", False):
                    kwargs.update({
                        "protein_structure_only_logits": batch[
                            "protein_structure_only_logits"],
                        "rna_structure_only_logits": batch[
                            "rna_structure_only_logits"],
                        "protein_structure_only_decode": batch[
                            "protein_structure_only_decode"],
                        "rna_structure_only_decode": batch[
                            "rna_structure_only_decode"]})
                if getattr(model, "requires_fixed_partner_masks", False):
                    # ``p_fixed``/``r_fixed`` are decoder-committed positions,
                    # not immutable conditioning masks. Passing them as
                    # ``*_fixed`` would harden generated history to one-hot
                    # tokens on the next rank and mismatch evaluation.
                    kwargs.update({
                        "protein_fixed": batch["protein_visible"],
                        "rna_fixed": batch["rna_visible"]})
                return model(
                    p_out.logits, r_out.logits, p_out.h_decode, r_out.h_decode,
                    p_out.h_struct, r_out.h_struct, p_tokens, r_tokens,
                    batch["protein_visible"] | (p_fixed & pd),
                    batch["rna_visible"] | (r_fixed & rd), p_rank, r_rank,
                    batch["graph"], p_interface, r_interface, **kwargs)

            def prior_step(p_tokens, r_tokens, p_fixed, r_fixed, p_rank, r_rank):
                p_prior_visible = batch["protein_prior_visible"] | (p_fixed & pd)
                r_prior_visible = batch["rna_prior_visible"] | (r_fixed & rd)
                p_out = cached_prior("protein", p_tokens, p_prior_visible, p_rank)
                r_out = cached_prior("rna", r_tokens, r_prior_visible, r_rank)
                edge_count = batch["graph"].edge_index.shape[1]
                return {"protein_logits": p_out.logits, "rna_logits": r_out.logits,
                        "pair_edge_index": batch["graph"].edge_index,
                        "j_aggregate": p_out.logits.new_zeros((edge_count, 20, 4)),
                        "protein_partner_distribution": p_out.logits.new_zeros(
                            (edge_count, 20)),
                        "rna_partner_distribution": r_out.logits.new_zeros(
                            (edge_count, 4))}

            def refinement_step(p_tokens, r_tokens, p_fixed, r_fixed,
                                p_rank, r_rank):
                # During conditional repair every committed generated token
                # is observed context; only the currently repaired target is
                # hidden.  This is deliberately different from the uncertain
                # partial-partner state used during initial joint generation.
                p_out = cached_prior("protein", p_tokens, p_fixed, p_rank)
                r_out = cached_prior("rna", r_tokens, r_fixed, r_rank)
                kwargs = {"protein_design": pd, "rna_design": rd,
                          "protein_fixed": p_fixed,
                          "rna_fixed": r_fixed}
                if getattr(model, "requires_structure_only_proposals", False):
                    kwargs.update({
                        "protein_structure_only_logits": batch[
                            "protein_structure_only_logits"],
                        "rna_structure_only_logits": batch[
                            "rna_structure_only_logits"],
                        "protein_structure_only_decode": batch[
                            "protein_structure_only_decode"],
                        "rna_structure_only_decode": batch[
                            "rna_structure_only_decode"]})
                result = model(
                    p_out.logits, r_out.logits, p_out.h_decode, r_out.h_decode,
                    p_out.h_struct, r_out.h_struct, p_tokens, r_tokens,
                    p_fixed, r_fixed, p_rank, r_rank, batch["graph"],
                    p_interface, r_interface, **kwargs)
                # The refinement trace must expose the exact prior logits used
                # for this generated-history query.  Teacher-forced batch
                # priors are not a valid substitute for gate attribution.
                result["protein_refinement_prior_logits"] = p_out.logits
                result["rna_refinement_prior_logits"] = r_out.logits
                return result

            if item["decode_policy"] == "interface_first":
                generated = generate_interface_first(
                    step, batch["protein_target"], batch["rna_target"], pd, rd,
                    p_shell, r_shell,
                    beam_size=int(config["inference"].get("beam_size", 16)),
                    candidates_per_site=int(config["inference"].get("candidates_per_site", 4)),
                    # The beam scorer adds only the realized pair residual
                    # after subtracting the proposal expectation.  It is
                    # therefore safe, and protocol-consistent, to use the
                    # declared generation pair weight here as in the formal
                    # evaluator; the old hard-coded zero selected checkpoints
                    # under a different decoder than the reported one.
                    pair_weight=float(config["inference"].get("pair_weight", 0.0)),
                    seed=item["seed"],
                    pair_edge_scores=-batch["graph"].distances,
                    refinement_sweeps=int(config["inference"].get("refinement_sweeps", 0)),
                    completion_candidates=int(config["inference"].get(
                        "completion_candidates", 4)))
                prior_generated = generate_interface_first(
                    prior_step, batch["protein_target"], batch["rna_target"], pd, rd,
                    p_shell, r_shell,
                    beam_size=int(config["inference"].get("beam_size", 16)),
                    candidates_per_site=int(config["inference"].get("candidates_per_site", 4)),
                    pair_weight=0.0, seed=item["seed"],
                    pair_edge_scores=-batch["graph"].distances,
                    refinement_sweeps=int(config["inference"].get("refinement_sweeps", 0)),
                    completion_candidates=int(config["inference"].get(
                        "completion_candidates", 4)))
            else:
                from prmpnn_benchmark.inference import generate_autoregressive
                generated = generate_autoregressive(
                    model, batch, temperature=0.0, seed=item["seed"])
                class PriorOnly:
                    def __call__(self, **kwargs):
                        return {"protein_logits": kwargs["protein_prior_logits"],
                                "rna_logits": kwargs["rna_prior_logits"]}
                prior_generated = generate_autoregressive(
                    PriorOnly(), batch, temperature=0.0, seed=item["seed"])
            configured_refine = bool(config["inference"].get(
                "prior_then_bilateral_refine", False))
            # The phase is the immutable evaluator contract.  A mutable
            # config flag was observed true at validation entry but false at
            # item execution, silently routing refinement stages through the
            # ordinary AR decoder and yielding zero causal traces.  Force the
            # declared refinement phases onto their declared decoder; retain
            # the flag only as provenance/consistency information.
            phase_now = str(config.get("training", {}).get("phase", "standard"))
            refinement_trace_observability["runtime_phase"] = phase_now
            refine_enabled = refinement_phase or configured_refine
            refinement_trace_observability["refine_condition_true"] += int(
                refine_enabled)
            if refine_enabled:
                refinement_protein_initial = prior_generated.protein_sequence
                refinement_rna_initial = prior_generated.rna_sequence
                native_partner_side = str(config["inference"].get(
                    "diagnostic_native_partner_side", "none"))
                if native_partner_side == "protein":
                    refinement_protein_initial = batch["protein_target"].clone()
                elif native_partner_side == "rna":
                    refinement_rna_initial = batch["rna_target"].clone()
                elif native_partner_side != "none":
                    raise ValueError("diagnostic native partner side must be none, protein, or rna")
                generated = refine_prior_sequences_bilaterally(
                    refinement_step,
                    refinement_protein_initial,
                    refinement_rna_initial,
                    pd, rd, p_shell, r_shell,
                    batch["protein_rank"], batch["rna_rank"],
                    sweeps=int(config["inference"].get(
                        "prior_refinement_sweeps", 1)),
                    side_order=tuple(config["inference"].get(
                        "prior_refinement_side_order", ["protein", "rna"])),
                    max_shell=int(config["inference"].get(
                        "prior_refinement_max_shell", 1)))
                # Decoder-matched control: conditional re-decoding can change
                # a sequence even when PRMPNN is exact identity. Attribute only
                # the difference between adapted and prior-only refinement to
                # the model, never the effect of adding a refinement sweep.
                prior_generated = refine_prior_sequences_bilaterally(
                    prior_step,
                    refinement_protein_initial,
                    refinement_rna_initial,
                    pd, rd, p_shell, r_shell,
                    batch["protein_rank"], batch["rna_rank"],
                    sweeps=int(config["inference"].get(
                        "prior_refinement_sweeps", 1)),
                    side_order=tuple(config["inference"].get(
                        "prior_refinement_side_order", ["protein", "rna"])),
                    max_shell=int(config["inference"].get(
                        "prior_refinement_max_shell", 1)))
                refinement_trace_observability["complexes"] += 1
                refinement_trace_observability["generated_trace_records"] += len(
                    generated.trace)
                refinement_trace_observability["control_trace_records"] += len(
                    prior_generated.trace)
                if phase in {"protein_refine", "rna_refine",
                             "protein_refine_gate", "rna_refine_gate",
                             "protein_refine_delta", "rna_refine_delta"}:
                    control_trace = {
                        (str(trace_record.get("stage")),
                         str(trace_record.get("side")),
                         int(trace_record.get("position"))): trace_record
                        for trace_record in prior_generated.trace}
                    for trace_record in generated.trace:
                        side = str(trace_record.get("side"))
                        if side not in causal_refinement_audit:
                            continue
                        causal_refinement_audit[side]["trace_records"] += 1
                        candidate_values = trace_record.get("candidate_logits")
                        position = int(trace_record["position"])
                        control = control_trace.get((
                            str(trace_record.get("stage")), side, position))
                        target_value = int(batch[f"{side}_target"][position])
                        prior_token = (int(control["token"])
                                       if control is not None
                                       else int(trace_record.get("prior_token", -1)))
                        candidate_token = -1
                        if candidate_values is not None:
                            candidate_token = int(trace_record.get(
                                "candidate_argmax",
                                max(range(len(candidate_values)),
                                    key=lambda index: candidate_values[index])))
                        actual_token = int(trace_record.get("token", -1))
                        audit = causal_refinement_audit[side]
                        audit["sites"] += 1
                        audit["trace_with_candidate"] += int(
                            candidate_values is not None)
                        audit["trace_with_gate"] += int(
                            "gate_logit" in trace_record)
                        audit["trace_with_evidence"] += int(
                            "evidence" in trace_record)
                        prior_correct = prior_token == target_value
                        candidate_correct = (candidate_values is not None
                                             and candidate_token == target_value)
                        actual_correct = actual_token == target_value
                        audit["prior_wrong_sites"] += int(not prior_correct)
                        audit["candidate_top1"] += int(
                            candidate_values is not None and candidate_correct)
                        audit["actual_top1"] += int(actual_correct)
                        audit["candidate_repairs"] += int(
                            candidate_values is not None
                            and not prior_correct and candidate_correct)
                        audit["candidate_regressions"] += int(
                            candidate_values is not None
                            and prior_correct and not candidate_correct)
                        audit["actual_repairs"] += int(
                            not prior_correct and actual_correct)
                        audit["actual_regressions"] += int(
                            prior_correct and not actual_correct)
                if phase.endswith("_refine_gate"):
                    same_output = (
                        torch.equal(generated.protein_sequence,
                                    prior_generated.protein_sequence)
                        and torch.equal(generated.rna_sequence,
                                        prior_generated.rna_sequence))
                    gate_identity_audit["comparisons"] += 1
                    gate_identity_audit["mismatches"] += int(not same_output)
                # Gate calibration must be audited on the same generated-prior
                # refinement states used by the decoder.  The ordinary
                # teacher-forced ``adapted`` output above remains useful for
                # NLL/candidate diagnostics, but is not a valid gate target
                # for this stage.
                if phase.endswith("_refine_gate"):
                    losses = config.get("training", {}).get("losses", {})
                    prior_trace = {
                        (str(item.get("stage")), str(item.get("side")),
                         int(item.get("position"))): item
                        for item in prior_generated.trace}
                    for record in generated.trace:
                        if "gate_logit" not in record:
                            continue
                        side = str(record["side"])
                        position = int(record["position"])
                        audit = gate_trace_summary[side]
                        audit["sites"] += 1
                        if not bool(record.get("evidence", True)):
                            continue
                        audit["evidence_sites"] += 1
                        target_value = int(batch[f"{side}_target"][position])
                        control_record = prior_trace.get((
                            str(record.get("stage")), str(record["side"]),
                            position))
                        # The formal metric compares the adapted refinement
                        # with the decoder-matched prior refinement.  Using
                        # ``record['prior_token']`` here compares against the
                        # pre-refinement sequence and misattributes control
                        # changes as PRMPNN repairs/regressions.
                        control_token = (int(control_record["token"])
                                         if control_record is not None
                                         else int(record["prior_token"]))
                        prior_wrong = control_token != target_value
                        target_mode = str(losses.get(
                            f"{side}_repair_gate_target",
                            losses.get("repair_gate_target", "prior_wrong")))
                        gate_label = prior_wrong
                        if target_mode == "interface_prior_wrong":
                            gate_label = (prior_wrong and bool(
                                batch[f"{side}_interface"][position]))
                        elif target_mode == "helpful_correction":
                            candidate_values = record.get("candidate_logits")
                            if candidate_values is None:
                                continue
                            candidate = torch.tensor(candidate_values)
                            gate_label = (prior_wrong and int(
                                candidate.argmax()) == target_value)
                        elif target_mode != "prior_wrong":
                            raise ValueError(
                                f"unsupported gate validation target: {target_mode}")
                        actual_gate_logits_by_side[side].append(torch.tensor(
                            [float(record["gate_logit"])]))
                        actual_gate_targets_by_side[side].append(torch.tensor(
                            [bool(gate_label)]))
                        audit["positive"] += int(bool(gate_label))
                        if bool(record.get("effective_gate", 0.0)) > 0.0:
                            if int(record.get("token", -1)) == target_value and prior_wrong:
                                audit["repairs"] += 1
                            elif int(record.get("token", -1)) != target_value and not prior_wrong:
                                audit["regressions"] += 1
            for side, design, shell in (("protein", pd, p_shell), ("rna", rd, r_shell)):
                if not design.any():
                    continue
                sequence = getattr(generated, f"{side}_sequence")
                target = batch[f"{side}_target"]
                # One observation per complex and side.  The previous loop
                # treated every non-empty shell as an independent sample,
                # over-weighting large complexes and changing weights when
                # the predicted interface partition changed.
                generated_recovery[side].append(float(
                    (sequence[design] == target[design]).float().mean()))
                prior_sequence = getattr(prior_generated, f"{side}_sequence")
                generated_prior_recovery[side].append(float(
                    (prior_sequence[design] == target[design]).float().mean()))
                model_correct = sequence[design] == target[design]
                prior_correct = prior_sequence[design] == target[design]
                transition = decision_transitions[side]
                transition["wrong_to_right"] += int((~prior_correct & model_correct).sum())
                transition["right_to_wrong"] += int((prior_correct & ~model_correct).sum())
                transition["both_right"] += int((prior_correct & model_correct).sum())
                transition["both_wrong"] += int((~prior_correct & ~model_correct).sum())
                transition["tokens"] += int(design.sum())
                interface = batch[f"{side}_interface"].bool()
                region_masks = {
                    "overall": design,
                    "interface": design & interface,
                    "non_interface": design & ~interface,
                    "shell_1": design & (shell == 1),
                    "shell_2": design & (shell == 2),
                    "shell_3": design & (shell == 3),
                    "distal": design & (shell >= 4),
                }
                for region, mask in region_masks.items():
                    if not mask.any():
                        continue
                    model_region_correct = sequence[mask] == target[mask]
                    prior_region_correct = prior_sequence[mask] == target[mask]
                    generated_region_values[side][region]["model"].append(
                        float(model_region_correct.float().mean()))
                    generated_region_values[side][region]["prior"].append(
                        float(prior_region_correct.float().mean()))
                    generated_per_complex.append({
                        "complex_id": batch["complex_id"],
                        "side": side,
                        "region": region,
                        "model_recovery": float(model_region_correct.float().mean()),
                        "prior_recovery": float(prior_region_correct.float().mean()),
                        "n_valid_tokens": int(mask.sum()),
                    })
                    region_transition = generated_region_transitions[side][region]
                    region_transition["wrong_to_right"] += int(
                        (~prior_region_correct & model_region_correct).sum())
                    region_transition["right_to_wrong"] += int(
                        (prior_region_correct & ~model_region_correct).sum())
                    region_transition["both_right"] += int(
                        (prior_region_correct & model_region_correct).sum())
                    region_transition["both_wrong"] += int(
                        (~prior_region_correct & ~model_region_correct).sum())
                    region_transition["tokens"] += int(mask.sum())
    calibration_export = config.get("evaluation", {}).get("calibration_export")
    if calibration_export:
        export_path = Path(str(calibration_export))
        export_path.parent.mkdir(parents=True, exist_ok=True)
        export_path.write_text(
            "".join(json.dumps(record, sort_keys=True) + "\n"
                    for record in calibration_records), encoding="utf-8")
    summary = metrics_module.summarize_complex_metrics(rows)
    gate_summary: dict[str, dict[str, float]] = {}
    for side in ("protein", "rna"):
        gate_threshold = float(config.get("model", {}).get(
            f"{side}_risk_threshold", 0.5))
        if gate_logits_by_side[side]:
            gate_summary[side] = metrics_module.binary_gate_metrics(
                torch.cat(gate_logits_by_side[side]),
                torch.cat(gate_targets_by_side[side]),
                threshold=gate_threshold)
        else:
            gate_summary[side] = metrics_module.binary_gate_metrics(
                torch.zeros(0), torch.zeros(0, dtype=torch.bool),
                threshold=gate_threshold)
    if phase.endswith("_refine_gate"):
        for side in ("protein", "rna"):
            if actual_gate_logits_by_side[side]:
                gate_threshold = float(config.get("model", {}).get(
                    f"{side}_risk_threshold", 0.5))
                gate_summary[side] = metrics_module.binary_gate_metrics(
                    torch.cat(actual_gate_logits_by_side[side]),
                    torch.cat(actual_gate_targets_by_side[side]),
                    threshold=gate_threshold)
    candidate_summary = {}
    for side, audit in candidate_audit.items():
        count = audit["sites"]
        design_count = audit["design_sites"]
        candidate_summary[side] = {
            "prior_wrong_sites": count,
            "rank_improved": audit["rank_improved"],
            "top1_improved": audit["top1_improved"],
            "rank_improved_rate": (audit["rank_improved"] / count
                                    if count else None),
            "top1_improved_rate": (audit["top1_improved"] / count
                                    if count else None),
            "design_sites": design_count,
            "prior_top1_accuracy": (audit["prior_top1"] / design_count
                                      if design_count else None),
            "prior_top4_coverage": (audit["prior_top4"] / design_count
                                      if design_count else None),
            "candidate_top1_accuracy": (audit["candidate_top1"] / design_count
                                          if design_count else None),
            "prior_target_rank_mean": (audit["prior_rank_sum"] / count
                                        if count else None),
            "adapted_target_rank_mean": (audit["adapted_rank_sum"] / count
                                          if count else None),
            "target_margin_delta_mean": ((audit["adapted_margin_sum"]
                                           - audit["prior_margin_sum"]) / count
                                          if count else None),
            "deployed_gate_mean": (audit["deployed_gate_sum"] / count
                                    if count else None),
            "delta_l2_mean": (audit["delta_l2_sum"] / count
                              if count else None),
        }
    generated_region_metrics = {}
    for side, regions in generated_region_values.items():
        generated_region_metrics[side] = {}
        for region, values in regions.items():
            model_values, prior_values = values["model"], values["prior"]
            model_mean = (sum(model_values) / len(model_values)
                          if model_values else None)
            prior_mean = (sum(prior_values) / len(prior_values)
                          if prior_values else None)
            generated_region_metrics[side][region] = {
                "model_recovery_macro": model_mean,
                "prior_recovery_macro": prior_mean,
                "improvement": (model_mean - prior_mean
                                if model_mean is not None and prior_mean is not None
                                else None),
                "n_complexes": len(model_values),
            }
    if early_metric == "val/candidate_margin_gain":
        phase = str(config.get("training", {}).get("phase", "standard"))
        selected_side = ("rna" if phase.startswith("rna_") else
                         "protein" if phase.startswith("protein_") else None)
        selected_sides = (selected_side,) if selected_side else ("protein", "rna")
        gains = [candidate_summary[side]["target_margin_delta_mean"]
                 for side in selected_sides]
        valid = all(value is not None and math.isfinite(float(value))
                    for value in gains)
        selected = min(float(value) for value in gains) if valid else None
        score = -selected if selected is not None else float("inf")
        return score, {"selection_score": score,
                       "candidate_margin_gain": selected,
                       "selection_side": selected_side or "worst_side",
                       "selection_valid": valid,
                       "selection_metric": early_metric,
                       "candidate_audit": candidate_summary,
                       "gate_metrics": gate_summary,
                       "rows": summary, "n_plan_complexes": len(plan)}
    if early_metric == "val/rank_top1_repair_rate":
        phase = str(config.get("training", {}).get("phase", "standard"))
        selected_side = ("rna" if phase.startswith("rna_") else
                         "protein" if phase.startswith("protein_") else None)
        selected_sides = (selected_side,) if selected_side else ("protein", "rna")
        scores = []
        for side in selected_sides:
            item = candidate_summary[side]
            rank_rate = item["rank_improved_rate"]
            top1_rate = item["top1_improved_rate"]
            # Top-1 crossings carry the main weight; rank improvements retain
            # a bounded signal before a crossing.  Both are per-site rates,
            # so a large complex cannot dominate the selection metric.
            scores.append(None if rank_rate is None or top1_rate is None
                          else float(top1_rate) + 0.25 * float(rank_rate))
        valid = all(value is not None and math.isfinite(float(value))
                    for value in scores)
        selected = min(float(value) for value in scores) if valid else None
        score = -selected if selected is not None else float("inf")
        return score, {"selection_score": score,
                       "rank_top1_repair_rate": selected,
                       "selection_side": selected_side or "worst_side",
                       "selection_valid": valid,
                       "selection_metric": early_metric,
                       "candidate_audit": candidate_summary,
                       "gate_metrics": gate_summary,
                       "rows": summary, "n_plan_complexes": len(plan)}
    if early_metric == "val/gate_auprc":
        phase = str(config.get("training", {}).get("phase", "standard"))
        selected_side = {
            "protein_gate": "protein", "rna_gate": "rna",
            "protein_direction": "protein", "rna_direction": "rna",
            "protein_delta": "protein", "rna_delta": "rna",
            "protein_refine_gate": "protein", "rna_refine_gate": "rna",
        }.get(phase)
        required_sides = ((selected_side,) if selected_side is not None
                          else ("protein", "rna"))
        values = [gate_summary[side]["auprc"] for side in required_sides]
        valid = all(value is not None and math.isfinite(float(value))
                    for value in values)
        selected = min(float(value) for value in values) if valid else None
        score = -selected if selected is not None else float("inf")
        return score, {"selection_score": score,
                       "gate_auprc_worst_side": selected,
                       "selection_valid": valid,
                       "selection_sides": list(required_sides),
                       "protein_gate": gate_summary["protein"],
                       "rna_gate": gate_summary["rna"],
                       "candidate_audit": candidate_summary,
                       "causal_refinement_audit": causal_refinement_audit,
                       "gate_trace_summary": gate_trace_summary,
                       "refinement_trace_observability": refinement_trace_observability,
                       "selection_metric": early_metric,
                       "rows": summary,
                       "metric_semantics": {
                           "candidate_audit": "ungated_teacher_forced_candidate_ranking",
                           "causal_refinement_audit": "generated_prior_refinement_trace",
                           "gate_metrics": "generated_prior_refinement_trace"},
                       "n_plan_complexes": len(plan)}
    if early_metric == "val/gate_f1":
        phase = str(config.get("training", {}).get("phase", "standard"))
        selected_side = {
            "protein_gate": "protein", "rna_gate": "rna",
            "protein_direction": "protein", "rna_direction": "rna",
            "protein_delta": "protein", "rna_delta": "rna",
            "protein_refine_gate": "protein", "rna_refine_gate": "rna",
        }.get(phase)
        required_sides = ((selected_side,) if selected_side is not None
                          else ("protein", "rna"))
        values = [gate_summary[side].get("f1") for side in required_sides]
        valid = all(value is not None and math.isfinite(float(value))
                    for value in values)
        selected = min(float(value) for value in values) if valid else None
        score = -selected if selected is not None else float("inf")
        return score, {"selection_score": score,
                       "gate_f1_worst_side": selected,
                       "selection_valid": valid,
                       "selection_sides": list(required_sides),
                       "protein_gate": gate_summary["protein"],
                       "rna_gate": gate_summary["rna"],
                       "candidate_audit": candidate_summary,
                       "causal_refinement_audit": causal_refinement_audit,
                       "gate_trace_summary": gate_trace_summary,
                       "refinement_trace_observability": refinement_trace_observability,
                       "selection_metric": early_metric,
                       "rows": summary,
                       "metric_semantics": {
                           "candidate_audit": "ungated_teacher_forced_candidate_ranking",
                           "causal_refinement_audit": "generated_prior_refinement_trace",
                           "gate_metrics": "generated_prior_refinement_trace"},
                       "n_plan_complexes": len(plan)}
    selection = config.get("validation_selection", {})
    if early_metric in {"val/interface_first/recovery_macro",
                        "val/free_running_recovery_macro"}:
        side_means = {side: (sum(values) / len(values) if values else None)
                      for side, values in generated_recovery.items()}
        prior_side_means = {
            side: (sum(values) / len(values) if values else None)
            for side, values in generated_prior_recovery.items()}
        phase = str(config.get("training", {}).get("phase", "standard"))
        selected_side = ({"protein_direction": "protein",
                          "rna_direction": "rna",
                          "protein_gate": "protein",
                          "rna_gate": "rna",
                          "protein_delta": "protein",
                          "rna_delta": "rna",
                          "protein_refine": "protein",
                          "rna_refine": "rna",
                          "protein_refine_gate": "protein",
                          "rna_refine_gate": "rna",
                          "protein_refine_delta": "protein",
                          "rna_refine_delta": "rna"}.get(phase))
        recovery_improvement = {}
        for side in ("protein", "rna"):
            current, prior = side_means[side], prior_side_means[side]
            recovery_improvement[side] = (
                float(current) - float(prior)
                if current is not None and prior is not None else None)
        if selected_side is not None:
            selected_recovery = side_means[selected_side]
            selected_improvement = recovery_improvement[selected_side]
            selection_valid = (selected_recovery is not None
                               and selected_improvement is not None
                               and math.isfinite(float(selected_recovery))
                               and math.isfinite(float(selected_improvement)))
        else:
            # Protein and RNA have different alphabets, prior strengths and
            # absolute recovery scales.  Select the checkpoint on the weaker
            # *increment over its own frozen prior*, never on the lower raw
            # recovery.  This is the bilateral objective the benchmark claims
            # to optimize and prevents either side from hiding regression.
            selection_valid = all(
                value is not None and math.isfinite(float(value))
                for value in recovery_improvement.values())
            selected_improvement = (
                min(float(value) for value in recovery_improvement.values())
                if selection_valid else None)
            selected_recovery = None
        score = (-float(selected_improvement)
                 if selection_valid else float("inf"))
        return score, {"selection_score": score,
                       "primary_free_running_recovery": selected_recovery,
                       "primary_worst_side_improvement": selected_improvement,
                       "selection_side": selected_side or "worst_side",
                       "selection_valid": selection_valid,
                       "protein_recovery_macro": side_means["protein"],
                       "rna_recovery_macro": side_means["rna"],
                       "protein_prior_recovery_macro": prior_side_means["protein"],
                       "rna_prior_recovery_macro": prior_side_means["rna"],
                       "protein_recovery_improvement": recovery_improvement["protein"],
                       "rna_recovery_improvement": recovery_improvement["rna"],
                       "selection_metric": early_metric,
                       "generation_region_observations": {
                           side: len(values) for side, values in generated_recovery.items()},
                       "decision_transitions": decision_transitions,
                       "generated_region_metrics": generated_region_metrics,
                       "generated_per_complex": generated_per_complex,
                       "generated_region_transitions": generated_region_transitions,
                       "gate_metrics": gate_summary,
                       "gate_identity_audit": gate_identity_audit,
                       "gate_trace_summary": gate_trace_summary,
                       "causal_refinement_audit": causal_refinement_audit,
                       "refinement_trace_observability": refinement_trace_observability,
                       "candidate_audit": candidate_summary,
                       "rows": summary,
                       "metric_semantics": {
                           "rows": "teacher_forced_single_pass",
                           "generated_region_metrics": "free_running_model_generated_history",
                           "candidate_audit": "ungated_corrector_candidate_ranking",
                           "causal_refinement_audit": "generated_prior_refinement_trace",
                           "gate_metrics": "frozen_prior_error_detection"},
                       "n_plan_complexes": len(plan)}
    if selection.get("objective") == "interface_gain_constrained":
        def keyed(run_id: str, region: str) -> dict[tuple, float]:
            return {
                (r["side"], r["task_type"], r["mask_mode"], r["partner_condition"],
                 r["decode_policy"]): float(r["macro_mean"])
                for r in summary if r["run_id"] == run_id and r["metric"] == "nll"
                and r["region"] == region}

        def matched(region: str) -> list[tuple[float, float]]:
            adapted = keyed("PRMPNN", region)
            prior = {**keyed("proteinmpnn_official", region),
                     **keyed("rna_only_mpnn_prior", region)}
            if not adapted or adapted.keys() != prior.keys():
                raise ValueError(f"validation plan lacks exact matched {region} prior records")
            return [(adapted[key], prior[key]) for key in sorted(adapted)]

        interface_pairs = matched("interface")
        overall_pairs = matched("overall")
        interface_gain = sum(p - a for a, p in interface_pairs) / len(interface_pairs)
        overall_degradation = sum(a - p for a, p in overall_pairs) / len(overall_pairs)
        tolerance = float(selection.get("overall_degradation_tolerance", 0.0))
        penalty = float(selection.get("overall_degradation_penalty", 5.0))
        score = -interface_gain + penalty * max(0.0, overall_degradation - tolerance)
        primary = {"selection_score": score, "interface_nll_gain": interface_gain,
                   "overall_nll_degradation": overall_degradation,
                   "overall_degradation_tolerance": tolerance}
    else:
        nll = [float(r["macro_mean"]) for r in summary
               if r["run_id"] == "PRMPNN" and r["metric"] == "nll"
               and r["region"] == "overall"]
        score = sum(nll) / len(nll) if nll else float("inf")
        primary = {"primary_balanced_overall_nll": score, "selection_score": score}
    return score, {**primary, "gate_metrics": gate_summary,
                   "candidate_audit": candidate_summary,
                   "rows": summary, "n_plan_complexes": len(plan)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest-dir", default="baselines/common")
    parser.add_argument("--audit-dir", default="artifacts/audit")
    parser.add_argument("--output", required=True)
    parser.add_argument("--init-checkpoint", default="",
                        help="Initialize adapter weights from a compatible Train/Val checkpoint")
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--val-interval", type=int, default=500)
    parser.add_argument("--val-count", type=int, default=64)
    parser.add_argument("--refinement-validation-mask",
                        choices=("interface_block", "global", "contiguous", "scattered"),
                        default="interface_block",
                        help="Val-only mask override for a fixed post-prior refinement phase")
    parser.add_argument("--early-stop-patience", type=int, default=None,
                        help="Override configured non-improving validation checks")
    parser.add_argument("--early-stop-min-steps", type=int, default=None)
    parser.add_argument("--early-stop-min-delta", type=float, default=None)
    parser.add_argument("--early-stop-metric", default=None,
                        choices=["val/free_running_recovery_macro",
                                 "val/interface_first/recovery_macro",
                         "val/gate_auprc", "val/gate_f1",
                         "val/candidate_margin_gain",
                         "val/rank_top1_repair_rate",
                                 "val/overall_nll"],
                        help="Override checkpoint selection metric explicitly")
    parser.add_argument("--validate-at-start", action="store_true",
                        help="Evaluate and save the exact zero-residual prior at step 0")
    parser.add_argument(
        "--validation-runtime", choices=("deployment", "candidate"),
        default="deployment",
        help=("Evaluate the actual gated deployment (default) or retain the "
              "phase-specific candidate semantics for causal diagnostics"))
    parser.add_argument("--seed", type=int, default=20261111)
    parser.add_argument("--val-seed", type=int, default=None,
                        help="Validation-plan seed; defaults to the training seed.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--model-type", choices=["sparse_graph", "mlp", "pairwise_v2", "pairwise_v3", "clean_bilateral", "candidate_bilateral_v9", "minimal_bilateral"],
                        default=None, help="Override model architecture declared by the config")
    parser.add_argument("--learning-rate", type=float, default=None,
                        help="Optional override for the configured AdamW learning rate")
    parser.add_argument("--head-lr-multiplier", type=float, default=None,
                        help="Multiply the PRMPNN residual/output-head learning rate")
    parser.add_argument("--protein-correction-multiplier", type=float, default=None)
    parser.add_argument("--rna-correction-multiplier", type=float, default=None)
    parser.add_argument("--protein-generated-partner-mode",
                        choices=["soft", "one_hot"], default=None,
                        help="How the generated RNA history is represented for the Protein head")
    parser.add_argument("--rna-generated-partner-mode",
                        choices=["soft", "one_hot"], default=None,
                        help="How the generated Protein history is represented for the RNA head")
    parser.add_argument("--protein-gate-policy",
                        choices=["probability", "selective"], default=None)
    parser.add_argument("--rna-gate-policy",
                        choices=["probability", "selective"], default=None)
    parser.add_argument("--repair-gate-target",
                        choices=["prior_wrong", "helpful_correction"], default=None)
    parser.add_argument("--pair-loss-weight", type=float, default=None,
                        help="Optional override for the pair supervision weight")
    parser.add_argument("--pair-loss-mode", choices=["joint", "conditioned", "v3_raw_conditioned"], default=None,
                        help="Optional pair supervision objective")
    parser.add_argument("--contact-loss-weight", type=float, default=None,
                        help="Optional override for contact supervision weight")
    parser.add_argument("--interface-priority-weight", type=float, default=None,
                        help="Optional override for safe-geometry interface-priority weight")
    parser.add_argument("--constructed-decoy-ranking-weight", type=float, default=None,
                        help="Optional override for the directional pair-ranking auxiliary")
    parser.add_argument("--complex-contrastive-weight", type=float, default=None,
                        help="Optional override for the cross-complex contrastive auxiliary")
    parser.add_argument("--objective", choices=["prior_anchored_overall", "interface_balanced",
                                                 "bilateral_decision"], default=None,
                        help="Optional training objective override; evaluation protocol is unchanged")
    parser.add_argument("--interface-aux-weight", type=float, default=None,
                        help="Optional auxiliary weight on interface CE for prior-anchored training")
    parser.add_argument("--non-interface-prior-kl-weight", type=float, default=None,
                        help="Optional trust-region weight for non-interface prior KL")
    parser.add_argument("--argmax-margin-weight", type=float, default=None,
                        help="Optional decision-aware target-vs-best-alternative margin loss")
    parser.add_argument("--argmax-margin", type=float, default=None,
                        help="Required positive margin when argmax margin loss is enabled")
    parser.add_argument("--autoregressive-free-running", action="store_true",
                        help="Train with detached argmax history exposed at later decode ranks")
    parser.add_argument("--hybrid-autoregressive", action="store_true",
                        help="Free-running history plus final-rank pair/contact/priority objectives")
    parser.add_argument("--hybrid-adapter-free-running", action="store_true",
                        help="Fast cached-prior free-running history plus final-rank auxiliary objectives")
    parser.add_argument("--free-running-rank-budget", type=int, default=None,
                        help="Screen-only deterministic decode-rank budget for cached-prior AR training")
    parser.add_argument("--adapter-free-running", action="store_true",
                        help="Train adapter with detached argmax history using one frozen-prior pass")
    parser.add_argument("--prior-history", action="store_true",
                        help="Use frozen-prior argmax values for causal design-site history")
    parser.add_argument("--prior-then-bilateral-refine", action="store_true",
                        help="Generate with frozen priors, then conditionally repair Protein and RNA")
    parser.add_argument("--prior-refinement-side-order",
                        choices=["protein_rna", "rna_protein"], default=None)
    parser.add_argument("--prior-refinement-max-shell", type=int, default=None,
                        help="Diagnostic override for the largest generated shell repaired after prior completion")
    parser.add_argument("--prior-refinement-sweeps", type=int, default=None,
                        help="Diagnostic override for synchronized post-prior interface repair sweeps")
    parser.add_argument("--diagnostic-native-partner-side",
                        choices=("none", "protein", "rna"), default="none",
                        help="Diagnostic only: replace one generated partner sequence with native identity for both model and prior controls")
    parser.add_argument("--edge-policy", choices=["all_candidates", "audited_contacts_only"],
                        default=None, help="Optional cross-edge policy for pairwise experiments")
    parser.add_argument("--atom-policy", choices=("safe_only", "fixed_partner_full"), default=None,
                        help="Optional diagnostic geometry policy; fixed_partner_full is not formal")
    parser.add_argument("--gate-init-bias", type=float, default=None,
                        help="Optional override for sparse-graph residual gate initialization")
    parser.add_argument("--local-edge-pooling", choices=("mean", "distance_weighted"), default=None,
                        help="Optional PRMPNN-v3 local edge pooling override")
    parser.add_argument("--local-edge-temperature", type=float, default=None,
                        help="Distance temperature for weighted local edge pooling")
    parser.add_argument("--disable-pair-messages", action="store_true",
                        help="Diagnostic: keep pair heads for auditing but exclude pair messages from sequence logits")
    parser.add_argument("--disable-pair-unary", action="store_true",
                        help="Force v3 sequence corrections through partner-dependent J messages only")
    parser.add_argument("--pair-message-scale", type=float, default=None,
                        help="Scale causal pair messages after audited edge normalization")
    parser.add_argument("--compatibility-only", action="store_true",
                        help="Re-rank frozen-prior top-k candidates using only cross-side J messages")
    parser.add_argument("--protein-topk", type=int, default=None)
    parser.add_argument("--rna-topk", type=int, default=None)
    parser.add_argument("--balanced-schedule", action="store_true",
                        help="Use a deterministic task/mask/decode cycle to reduce one-example sampling variance")
    parser.add_argument("--compatibility-curriculum", action="store_true",
                        help="Train the compatibility ranker only on joint, interface-bearing trajectories")
    parser.add_argument("--phase", choices=("standard", "autoregressive_calibration",
                                             "protein_direction", "rna_direction",
                                             "protein_gate", "rna_gate",
                                             "protein_delta", "rna_delta",
                                             "joint_finetune", "joint_gate",
                                              "protein_refine", "rna_refine",
                                              "protein_refine_gate", "rna_refine_gate",
                                              "protein_refine_delta", "rna_refine_delta"),
                        default="standard")
    parser.add_argument("--diagnostic-train-overfit-count", type=int, default=0,
                        help="Diagnostic only: train and validate on the same Train-only interface subset")
    parser.add_argument("--cache-train-batches", action="store_true",
                        help="Diagnostic speed mode: cache prepared batches by exact task/mask/condition/decode key")
    parser.add_argument("--train-cache-max-entries", type=int, default=8,
                        help="maximum number of GPU-resident prepared Train batches")
    parser.add_argument("--prior-refinement-sites-per-step", type=int, default=None,
                        help="Override the number of generated-prior refinement sites per update")
    parser.add_argument("--pair-primary-only", action="store_true",
                        help="Freeze auxiliary/gate/scale and fit only the selected side's categorical pair path")
    parser.add_argument("--contact-table-only", action="store_true",
                        help="Fit only the zero-initialized protein contact table on generated histories")
    parser.add_argument("--contact-geometry-only", action="store_true",
                        help="Fit only the protein pair-specific safe-geometry head")
    parser.add_argument("--pair-primary-native-partner-supervision",
                        action="store_true",
                        help="In a refinement identification stage, learn the selected directional candidate from native partner identities before generated-history calibration")
    parser.add_argument(
        "--counterfactual-partner-weight", type=float, default=None,
        help=("Override partner counterfactual weight. Generated-history "
              "calibration must use zero because a prior-generated partner "
              "is not a known positive physical partner."))
    parser.add_argument(
        "--native-partner-counterfactual-only", action="store_true",
        help=("Train deployment acceptance on generated history while using "
              "an independently recomputed native-vs-deranged partner view "
              "only for the counterfactual identification constraint."))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    config = yaml.safe_load((root / args.config).read_text(encoding="utf-8")
                            if not Path(args.config).is_absolute()
                            else Path(args.config).read_text(encoding="utf-8"))
    _install_pri_root(config)
    if args.counterfactual_partner_weight is not None:
        if args.counterfactual_partner_weight < 0.0:
            raise ValueError("counterfactual partner weight must be non-negative")
        config["training"].setdefault("losses", {})[
            "counterfactual_partner_weight"] = float(
                args.counterfactual_partner_weight)
    if args.pair_loss_weight is not None:
        config["training"]["pair_loss_weight"] = args.pair_loss_weight
        config["training"].setdefault("losses", {})["raw_conditioned_pair"] = args.pair_loss_weight
    if args.protein_correction_multiplier is not None:
        config["model"]["protein_correction_multiplier"] = args.protein_correction_multiplier
    if args.rna_correction_multiplier is not None:
        config["model"]["rna_correction_multiplier"] = args.rna_correction_multiplier
    if args.protein_generated_partner_mode is not None:
        config["model"]["protein_head_partner_mode"] = args.protein_generated_partner_mode
    if args.rna_generated_partner_mode is not None:
        config["model"]["rna_head_partner_mode"] = args.rna_generated_partner_mode
    if args.protein_gate_policy is not None:
        config["model"]["protein_gate_policy"] = args.protein_gate_policy
    if args.rna_gate_policy is not None:
        config["model"]["rna_gate_policy"] = args.rna_gate_policy
    if args.repair_gate_target is not None:
        config["training"].setdefault("losses", {})[
            "repair_gate_target"] = args.repair_gate_target
    if args.prior_refinement_sites_per_step is not None:
        if args.prior_refinement_sites_per_step < 2:
            raise ValueError("prior-refinement-sites-per-step must be >= 2")
        config["training"]["prior_refinement_sites_per_step"] = (
            args.prior_refinement_sites_per_step)
    if args.pair_loss_mode is not None:
        config["training"]["pair_loss_mode"] = args.pair_loss_mode
    if args.contact_loss_weight is not None:
        config["training"]["contact_loss_weight"] = args.contact_loss_weight
        config["training"].setdefault("losses", {})["contact_auxiliary"] = args.contact_loss_weight
    if args.constructed_decoy_ranking_weight is not None:
        config["training"].setdefault("losses", {})[
            "constructed_decoy_ranking"] = args.constructed_decoy_ranking_weight
    if args.complex_contrastive_weight is not None:
        config["training"].setdefault("losses", {})[
            "complex_contrastive"] = args.complex_contrastive_weight
    if args.head_lr_multiplier is not None:
        config["training"]["head_lr_multiplier"] = args.head_lr_multiplier
    if args.interface_priority_weight is not None:
        config["training"]["interface_priority_weight"] = args.interface_priority_weight
        config["training"].setdefault("losses", {})["interface_priority"] = args.interface_priority_weight
    if args.objective is not None:
        config["training"]["objective"] = args.objective
    if args.interface_aux_weight is not None:
        config["training"]["interface_aux_weight"] = args.interface_aux_weight
    if args.non_interface_prior_kl_weight is not None:
        config["training"]["non_interface_prior_kl_weight"] = args.non_interface_prior_kl_weight
    if args.argmax_margin_weight is not None:
        config["training"]["argmax_margin_weight"] = args.argmax_margin_weight
    if args.argmax_margin is not None:
        config["training"]["argmax_margin"] = args.argmax_margin
    if args.autoregressive_free_running:
        config["training"]["autoregressive_free_running"] = True
    if args.hybrid_autoregressive:
        config["training"]["autoregressive_free_running"] = True
        config["training"]["hybrid_autoregressive"] = True
    if args.hybrid_adapter_free_running:
        config["training"]["adapter_free_running"] = True
        config["training"]["hybrid_autoregressive"] = True
    if args.free_running_rank_budget is not None:
        if args.free_running_rank_budget < 1:
            raise ValueError("free-running rank budget must be positive")
        config["training"]["free_running_rank_budget"] = args.free_running_rank_budget
    if args.adapter_free_running:
        # This is an explicit fast exposure-bias training mode.  It keeps
        # generated tokens in the adapter rollout but intentionally uses the
        # one-shot frozen-prior outputs prepared by the batch.  Do not let a
        # config's full prior-refresh rollout silently take precedence.
        config["training"]["autoregressive_free_running"] = False
        config["training"]["adapter_free_running"] = True
    if args.prior_history:
        config["training"]["prior_history"] = True
    if args.prior_then_bilateral_refine:
        config["inference"]["prior_then_bilateral_refine"] = True
    if args.prior_refinement_side_order is not None:
        config["inference"]["prior_refinement_side_order"] = (
            args.prior_refinement_side_order.split("_"))
    if args.prior_refinement_max_shell is not None:
        if args.prior_refinement_max_shell < 0:
            raise ValueError("prior refinement max shell must be non-negative")
        config["inference"]["prior_refinement_max_shell"] = (
            args.prior_refinement_max_shell)
    if args.prior_refinement_sweeps is not None:
        if args.prior_refinement_sweeps < 1:
            raise ValueError("prior refinement sweeps must be positive")
        config["inference"]["prior_refinement_sweeps"] = (
            args.prior_refinement_sweeps)
    config["inference"]["diagnostic_native_partner_side"] = (
        args.diagnostic_native_partner_side)
    if args.edge_policy is not None:
        config["model"]["edge_policy"] = args.edge_policy
    if args.atom_policy is not None:
        config["geometry"]["atom_policy"] = args.atom_policy
    if args.local_edge_pooling is not None:
        config["model"]["local_edge_pooling"] = args.local_edge_pooling
    if args.local_edge_temperature is not None:
        config["model"]["local_edge_temperature"] = args.local_edge_temperature
    if args.disable_pair_messages:
        config["model"]["disable_pair_messages"] = True
    if args.disable_pair_unary:
        config["model"]["disable_pair_unary"] = True
    if args.pair_message_scale is not None:
        config["model"]["pair_message_scale"] = args.pair_message_scale
    if args.compatibility_only:
        config["model"]["compatibility_only"] = True
    if args.protein_topk is not None:
        config["model"]["protein_topk"] = args.protein_topk
    if args.rna_topk is not None:
        config["model"]["rna_topk"] = args.rna_topk
    if args.balanced_schedule:
        config["training"]["balanced_schedule"] = True
    if args.compatibility_curriculum:
        config["training"]["compatibility_curriculum"] = True
    if args.phase == "autoregressive_calibration":
        config["training"]["autoregressive_free_running"] = True
        config["training"]["pair_loss_weight"] = 0.0
        config["training"]["contact_loss_weight"] = 0.0
        config["training"]["interface_priority_weight"] = 0.0
    if args.early_stop_metric is not None:
        config["training"].setdefault("early_stopping", {})[
            "metric"] = args.early_stop_metric
    config["training"]["phase"] = args.phase
    directional_phases = {"protein_direction": "protein", "rna_direction": "rna",
                          "protein_gate": "protein", "rna_gate": "rna",
                          "protein_delta": "protein", "rna_delta": "rna"}
    refinement_phases = {
        "protein_refine": "protein", "rna_refine": "rna",
        "protein_refine_gate": "protein", "rna_refine_gate": "rna",
        "protein_refine_delta": "protein", "rna_refine_delta": "rna"}
    refinement_stages = {
        "protein_refine": "all", "rna_refine": "all",
        "protein_refine_gate": "gate", "rna_refine_gate": "gate",
        "protein_refine_delta": "delta", "rna_refine_delta": "delta"}
    if args.phase in {*directional_phases, *refinement_phases,
                      "joint_finetune", "joint_gate"}:
        config["training"].setdefault("early_stopping", {})["metric"] = (
            "val/free_running_recovery_macro")
    if args.phase in {"protein_gate", "rna_gate",
                      "protein_refine_gate", "rna_refine_gate"}:
        config["training"].setdefault("early_stopping", {})["metric"] = (
            "val/gate_f1")
    if args.early_stop_metric is not None:
        config["training"].setdefault("early_stopping", {})[
            "metric"] = args.early_stop_metric
    model_type = _resolve_model_type(config, args.model_type)
    early = config["training"].get("early_stopping", {})
    early_stop_patience = (int(early.get("patience", 0))
                           if args.early_stop_patience is None
                           else args.early_stop_patience)
    early_stop_min_steps = (int(early.get("min_steps", 0))
                            if args.early_stop_min_steps is None
                            else args.early_stop_min_steps)
    early_stop_min_delta = (float(early.get("min_delta", 0.0))
                            if args.early_stop_min_delta is None
                            else args.early_stop_min_delta)
    from prmpnn_benchmark.adapter import MLPBaseline, PairwiseDualPriorAdapter, SparseBidirectionalAdapter
    from prmpnn_benchmark.v3 import PRMPNNv3Adapter, graph_shells, neighbor_adjacency
    from prmpnn_benchmark.clean_bilateral import CleanBilateralAdapter
    from prmpnn_benchmark.candidate_bilateral import CandidateBilateralAdapter
    from prmpnn_benchmark.minimal_bilateral import MinimalBilateralAdapter
    from prmpnn_benchmark.audit import (interface_contact_pairs_from_payload,
                                        interface_masks_from_payload)
    from prmpnn_benchmark.data import backbone_from_payload, load_payload
    from prmpnn_benchmark.engine import checkpoint_payload, train_step
    from prmpnn_benchmark.geometry import build_safe_graph
    from prmpnn_benchmark.metrics import evaluate_side, summarize_complex_metrics
    import prmpnn_benchmark.metrics as metrics
    from prmpnn_benchmark.prior import FrozenMPNNWrapper
    from prmpnn_benchmark.tasks import (UndefinedEvaluationTask, make_design_masks,
                                        make_global_decode_ranks,
                                        make_hierarchical_decode_ranks)
    from pri import priors

    modules = locals()
    train_rows = _load_jsonl(root / args.manifest_dir / "train.jsonl")
    val_rows = _load_jsonl(root / args.manifest_dir / "val.jsonl")
    if not train_rows or not val_rows:
        raise ValueError("train and val manifests are required")
    if any(row.get("split") == "test" for row in train_rows + val_rows):
        raise RuntimeError("test row entered PRMPNN training/validation")
    device = torch.device(args.device)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    pp, rp = priors.load(args.device)
    p_hash, r_hash = FrozenMPNNWrapper(pp).parameter_sha256(), FrozenMPNNWrapper(rp).parameter_sha256()

    first = _prepare(train_rows[0], "joint", "global", "partial_partner", "joint_random",
                     args.seed, config, pp, rp, device, modules)
    config["model"]["architecture"] = model_type
    if args.gate_init_bias is not None:
        config["model"]["gate_init_bias"] = args.gate_init_bias
    if model_type == "sparse_graph":
        model = SparseBidirectionalAdapter(
            first["protein_decode"].shape[-1], first["rna_decode"].shape[-1],
            first["graph"].feature_dim, int(config["model"]["adapter_dim"]),
            bool(config["model"].get("gate_uses_message", False)),
            float(config["model"].get("gate_init_bias", -4.0))).to(device)
    elif model_type == "mlp":
        model = MLPBaseline(first["protein_decode"].shape[-1],
                            first["rna_decode"].shape[-1],
                            int(config["model"]["adapter_dim"])).to(device)
    elif model_type == "pairwise_v2":
        model = PairwiseDualPriorAdapter(
            first["protein_decode"].shape[-1], first["rna_decode"].shape[-1],
            first["graph"].feature_dim, int(config["model"]["adapter_dim"]),
            int(config["model"].get("candidate_dim", 8)),
            float(config["geometry"]["candidate_radius_angstrom"]),
            str(config["model"].get("hidden_partner_mode", "soft_prior")),
            str(config["model"].get("pair_factor_mode", "low_rank"))).to(device)
    elif model_type == "clean_bilateral":
        model = CleanBilateralAdapter(
            first["protein_decode"].shape[-1], first["rna_decode"].shape[-1],
            first["graph"].feature_dim,
            int(config["model"].get("pair_hidden_dim", 160)),
            float(config["model"].get("distance_temperature", 4.0)),
            float(config["model"].get("protein_correction_radius_angstrom", 8.0)),
            float(config["model"].get("rna_correction_radius_angstrom", 9.0)),
            float(config["model"].get("protein_prior_margin_threshold", 0.485)),
            float(config["model"].get("rna_prior_margin_threshold", 0.542)),
            float(config["model"].get("prior_margin_gate_temperature", 0.05)),
            float(config["model"].get("prior_margin_gate_floor", 0.25)),
            float(config["model"].get("interface_block_fraction_protein", 0.15)),
            float(config["model"].get("interface_block_fraction_rna", 0.50)),
            float(config["model"].get("protein_correction_multiplier", 1.0)),
            float(config["model"].get("rna_correction_multiplier", 1.0)),
            bool(config["model"].get("rna_candidate_neighborhood", False)),
            bool(config["model"].get("rna_direct_reranker", False)),
            bool(config["model"].get("protein_candidate_neighborhood", False)),
            bool(config["model"].get("protein_direct_reranker", False))).to(device)
    elif model_type == "candidate_bilateral_v9":
        model = CandidateBilateralAdapter(
            first["protein_decode"].shape[-1], first["rna_decode"].shape[-1],
            first["graph"].feature_dim,
            int(config["model"].get("pair_hidden_dim", 192)),
            float(config["model"].get("distance_temperature", 4.0)),
            float(config["model"].get("protein_correction_radius_angstrom", 8.0)),
            float(config["model"].get("rna_correction_radius_angstrom", 12.0)),
            float(config["model"].get("interface_block_fraction_protein", 0.15)),
            float(config["model"].get("interface_block_fraction_rna", 0.50)),
            str(config["model"].get("protein_head_partner_mode", "soft")),
            str(config["model"].get("rna_head_partner_mode", "soft")),
            str(config["model"].get("protein_gate_policy", "probability")),
            str(config["model"].get("rna_gate_policy", "probability")),
            bool(config["model"].get("use_target_prior_features", True)),
            float(config["model"].get("protein_max_correction_logit", 0.75)),
            float(config["model"].get("rna_max_correction_logit", 0.75))).to(device)
    elif model_type == "minimal_bilateral":
        model = MinimalBilateralAdapter(
            first["protein_decode"].shape[-1], first["rna_decode"].shape[-1],
            first["graph"].feature_dim,
            int(config["model"].get("head_hidden_dim", 64)),
            float(config["model"].get("distance_temperature", 4.0)),
            float(config["model"].get("protein_correction_radius_angstrom", 8.0)),
            float(config["model"].get("rna_correction_radius_angstrom", 12.0)),
            float(config["model"].get("interface_block_fraction_protein", 0.15)),
            float(config["model"].get("interface_block_fraction_rna", 0.50)),
            str(config["model"].get("protein_head_partner_mode", "soft")),
            str(config["model"].get("rna_head_partner_mode", "soft")),
            str(config["model"].get("protein_gate_policy", "probability")),
            str(config["model"].get("rna_gate_policy", "probability")),
            bool(config["model"].get("use_target_prior_features", True)),
            float(config["model"].get("protein_max_correction_logit", 0.75)),
            float(config["model"].get("rna_max_correction_logit", 0.75)),
            float(config["model"].get("protein_risk_threshold", 0.5)),
            float(config["model"].get("rna_risk_threshold", 0.5)),
            float(config["model"].get("protein_correction_scale", 1.0)),
            float(config["model"].get("rna_correction_scale", 1.0)),
            float(config["model"].get("risk_temperature", 0.05)),
            float(config["model"].get("max_learned_correction_scale", 4.0)),
            bool(config["model"].get("protein_contact_table", False)),
            bool(config["model"].get("protein_contact_geometry", False))).to(device)
    else:
        model = PRMPNNv3Adapter(
            first["protein_decode"].shape[-1], first["rna_decode"].shape[-1],
            first["graph"].feature_dim,
            int(config["model"].get("pair_hidden_dim", 192)),
            int(config["model"].get("memory_dim", 128)),
            float(config["model"].get("interface_block_fraction_protein", 0.15)),
            float(config["model"].get("interface_block_fraction_rna", 0.15)),
            str(config["model"].get("local_edge_pooling", "mean")),
            float(config["model"].get("local_edge_temperature", 4.0)),
            bool(config["model"].get("disable_pair_messages", False)),
            float(config["model"].get("pair_message_scale", 1.0)),
            bool(config["model"].get("compatibility_only", False)),
            int(config["model"].get("protein_topk", 5)),
             int(config["model"].get("rna_topk", 3)),
             float(config["model"].get("protein_correction_multiplier", 1.0)),
             float(config["model"].get("rna_correction_multiplier", 1.0))).to(device)
    if bool(config["model"].get("disable_pair_unary", False)):
        if not hasattr(model, "core"):
            raise ValueError("disable_pair_unary is supported only by pairwise_v3")
        model.core.pair_factor.disable_unary_messages = True
    if args.init_checkpoint:
        init_path = Path(args.init_checkpoint)
        if not init_path.is_absolute():
            init_path = root / init_path
        initial = torch.load(init_path, map_location=device, weights_only=False)
        saved_contract = initial.get("model_contract")
        if saved_contract is not None and hasattr(model, "checkpoint_contract"):
            current_contract = model.checkpoint_contract()
            saved_schema = saved_contract.get("pair_view_schema")
            current_schema = current_contract.get("pair_view_schema")
            if saved_schema != current_schema:
                raise RuntimeError(
                    "checkpoint pair-view feature schema mismatch: "
                    f"saved={saved_schema!r}, current={current_schema!r}")
        state = initial["model"]
        if hasattr(model, "compatible_state_dict"):
            state = model.compatible_state_dict(state, saved_contract)
        model.load_state_dict(state, strict=True)
        config["training"]["init_checkpoint"] = str(init_path)
        config["training"]["init_checkpoint_sha256"] = _sha256_file(init_path)
    if args.phase in directional_phases:
        if args.contact_table_only or args.contact_geometry_only:
            raise ValueError("contact-only modes require protein_refine_delta")
        stage = ("gate" if args.phase.endswith("_gate") else
                 "delta" if args.phase.endswith("_delta") else "all")
        if stage == "delta" and not args.init_checkpoint:
            raise ValueError(
                f"{args.phase} requires a fitted interface/error gate checkpoint; "
                "delta training must not deploy through a random eligibility gate")
        model.set_directional_stage(directional_phases[args.phase], stage)
        if stage == "delta":
            # Delta fitting explicitly opens the frozen deployment gate so
            # the candidate correction can learn.  In that stage the model
            # may therefore write every safe cross-graph site, not only the
            # native-interface supervision subset.  Keeping
            # ``native_interface`` here would leave off-interface sites
            # unconstrained while the open candidate is deployed there,
            # which was the direct cause of the observed non-interface
            # recovery damage.  Gate calibration remains interface-aware in
            # its own stage; this changes only the candidate-training scope.
            config["training"].setdefault("losses", {})[
                "evidence_scope"] = "safe_cross"
        if (stage == "delta" and not args.init_checkpoint
                and bool(config["training"].get(
                    "reset_correction_scale_on_delta", False))):
            side = directional_phases[args.phase]
            configured_scale = float(config["model"].get(
                f"{side}_correction_scale", 1.0))
            if configured_scale <= 0.0:
                raise ValueError("delta correction scale must be positive")
            model.core.set_correction_scale_(side, configured_scale)
        config["training"]["losses"]["gate_only"] = stage == "gate"
    elif args.phase in refinement_phases and model_type == "minimal_bilateral":
        side = refinement_phases[args.phase]
        stage = refinement_stages[args.phase]
        if stage == "delta" and not args.init_checkpoint:
            raise ValueError(f"{args.phase} requires a calibrated gate checkpoint")
        model.set_directional_stage(side, stage)
        if args.contact_table_only:
            if (args.phase != "protein_refine_delta"
                    or not config["model"].get("protein_contact_table", False)
                    or args.pair_primary_only):
                raise ValueError("contact-table-only requires a protein_refine_delta contact-table model")
            for parameter in model.core.protein_head.parameters():
                parameter.requires_grad_(False)
            model.core.protein_head.contact_table.requires_grad_(True)
            model.core.protein_correction_scale_logit.requires_grad_(False)
            config["training"]["contact_table_only"] = True
        if args.contact_geometry_only:
            if (args.phase != "protein_refine_delta"
                    or not config["model"].get("protein_contact_geometry", False)
                    or args.pair_primary_only or args.contact_table_only):
                raise ValueError("contact-geometry-only requires a protein_refine_delta geometry model")
            for parameter in model.core.protein_head.parameters():
                parameter.requires_grad_(False)
            for parameter in model.core.protein_head.pair_geometry.parameters():
                parameter.requires_grad_(True)
            model.core.protein_correction_scale_logit.requires_grad_(False)
            config["training"]["contact_geometry_only"] = True
        if args.pair_primary_native_partner_supervision:
            config["training"].setdefault("losses", {})[
                "pair_primary_native_partner_supervision"] = True
        if args.native_partner_counterfactual_only:
            losses = config["training"].setdefault("losses", {})
            losses["pair_primary_native_partner_supervision"] = True
            losses["native_partner_counterfactual_only"] = True
        if args.pair_primary_only:
            if stage != "delta":
                raise ValueError("pair-primary-only requires a refinement delta phase")
            target = (model.core.protein_head if side == "protein"
                      else model.core.rna_head)
            for parameter in target.parameters():
                parameter.requires_grad_(False)
            for parameter in target.pair.parameters():
                parameter.requires_grad_(True)
            scale = (model.core.protein_correction_scale_logit
                     if side == "protein" else model.core.rna_correction_scale_logit)
            scale.requires_grad_(False)
            config["training"]["pair_primary_only"] = True
        if (stage == "delta" and not args.init_checkpoint
                and bool(config["training"].get(
                    "reset_correction_scale_on_delta", False))):
            configured_scale = float(config["model"].get(
                f"{side}_correction_scale", 1.0))
            if configured_scale <= 0.0:
                raise ValueError("delta correction scale must be positive")
            model.core.set_correction_scale_(side, configured_scale)
        if stage == "gate" and args.init_checkpoint:
            # After delta fitting, the gate must answer whether the learned
            # candidate correction is helpful under the native target margin,
            # not merely whether the frozen prior is wrong.  The latter was
            # appropriate for a from-scratch detector but opened harmful
            # residuals when the candidate itself was imperfect.
            config["training"].setdefault("losses", {})[
                f"{side}_repair_gate_target"] = "helpful_correction"
        config["training"]["prior_refinement_side"] = side
        config["training"]["prior_refinement_stage"] = stage
        config["training"]["losses"]["gate_only"] = stage == "gate"
        config["inference"]["prior_then_bilateral_refine"] = True
    elif args.contact_table_only or args.contact_geometry_only:
        raise ValueError("contact-only modes require protein_refine_delta")
    elif args.phase == "joint_finetune" and model_type in {"clean_bilateral", "candidate_bilateral_v9", "minimal_bilateral"}:
        # The directional stages are calibrated with a fixed partner.  Joint
        # deployment exposes partial/autoregressive partner histories, so the
        # two delta branches must be adapted on that exact distribution while
        # keeping the calibrated repair gates frozen.
        if model_type == "minimal_bilateral":
            # A fresh joint delta stage is a valid first stage when the gate is
            # intentionally frozen at its identity initialization.  The old
            # guard forced every clean run through an unverified directional
            # checkpoint and made it impossible to train the two-sided causal
            # correction under one common generated-history distribution.
            # With no init checkpoint, set_joint_delta_stage() freezes both
            # zero-logit detectors, yielding the declared 0.5 probability
            # gate while the two independent correction heads learn.
            model.set_joint_delta_stage()
        else:
            model.set_directional_stage("protein", "delta")
            model.set_directional_stage("rna", "delta")
        config["training"]["losses"]["gate_only"] = False
    elif args.phase == "joint_gate" and model_type == "minimal_bilateral":
        model.set_joint_gate_stage()
        config["training"]["losses"]["gate_only"] = True
    learning_rate = float(config["training"]["learning_rate"] if args.learning_rate is None
                          else args.learning_rate)
    head_multiplier = float(config["training"].get("head_lr_multiplier", 1.0))
    independent_side_optimizers = bool(config["training"].get(
        "independent_side_optimizers", False))
    if independent_side_optimizers:
        weight_decay = float(config["training"]["weight_decay"])
        optimizer = {
            side: torch.optim.AdamW(
                _independent_side_optimizer_groups(model, side, learning_rate,
                                                   head_multiplier),
                weight_decay=weight_decay)
            for side in ("protein", "rna")
        }
        parameter_partition_sizes = {
            side: sum(value.numel() for value in model.trainable_parameter_groups()[side])
            for side in ("protein", "rna")
        }
    else:
        optimizer = torch.optim.AdamW(
            _optimizer_parameter_groups(model, learning_rate, head_multiplier),
            weight_decay=float(config["training"]["weight_decay"]))
        parameter_partition_sizes = None
    hard_rows = _hard_pool(train_rows, root / args.audit_dir)
    interface_rows = {task: _interface_pool(train_rows, root / args.audit_dir, task)
                      for task in ("protein_only", "rna_only", "joint")}
    val_seed = args.seed if args.val_seed is None else args.val_seed
    val_plan_rows = val_rows
    if args.diagnostic_train_overfit_count and (
            args.phase in refinement_phases or args.phase == "joint_finetune"):
        # Refinement training is deliberately restricted to the joint
        # interface pool.  The diagnostic validation panel must be drawn from
        # that same pool; sampling IDs from all Train rows can otherwise make
        # the later overfit filter empty and hide the actual model test.
        val_plan_rows = _interface_pool(
            train_rows, root / args.audit_dir, "joint")
    elif args.phase in refinement_phases:
        # Refinement validation is always joint + interface_block.  Building
        # that plan from the unfiltered Val manifest can select complexes
        # whose audited interface is empty on one active side; such a task is
        # undefined, not a zero-score observation.  Filter before deterministic
        # sampling so the fixed seed still defines one stable, valid panel.
        val_plan_rows = _interface_pool(
            val_rows, root / args.audit_dir, "joint")
    elif args.phase in directional_phases:
        validation_task = f"{directional_phases[args.phase]}_only"
        val_plan_rows = _interface_pool(
            train_rows if args.diagnostic_train_overfit_count else val_rows,
            root / args.audit_dir, validation_task)
    val_plan = _make_plan(
        val_plan_rows, val_seed ^ 0xBEEF,
        args.diagnostic_train_overfit_count or args.val_count, args.phase,
        args.refinement_validation_mask)
    diagnostic_overfit_ids = ({item["row"]["complex_id"] for item in val_plan}
                              if args.diagnostic_train_overfit_count else set())
    config_sha256 = hashlib.sha256(json.dumps(
        config, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    output = root / args.output
    output.mkdir(parents=True, exist_ok=True)
    split_path = root / config["paths"]["splits"] if not Path(config["paths"]["splits"]).is_absolute() else Path(config["paths"]["splits"])
    split_hash = _sha256_file(split_path)
    code_version = _code_digest(root)
    best_score = float("inf")
    best_validation: dict[str, Any] = {}
    initial_val_score: float | None = None
    bad_validation_checks = 0
    completed_step = 0
    stopped_early = False
    stop_reason = "requested_steps_completed"
    # Mask spans and decode ranks are seed-dependent. A cache entry without
    # the seed silently substitutes a different training trajectory.
    train_batch_cache: dict[tuple[str, str, str, str, str, int], dict[str, Any]] = {}
    train_cache_hits = 0
    log_path = output / "train.jsonl"
    with log_path.open("w", encoding="utf-8") as log:
        if args.validate_at_start:
            with _validation_runtime(model, args.validation_runtime):
                initial_val_score, best_validation = _run_validation(
                    model, val_plan, config, pp, rp, device, modules)
            best_score = initial_val_score
            torch.save(checkpoint_payload(model, optimizer, 0, 0, config, split_hash,
                                           {"protein": p_hash, "rna": r_hash},
                                           best_validation, code_version,
                                           config_sha256), output / "best.pt")
            log.write(json.dumps({"event": "initial_validation", "step": 0,
                                  "validation": {key: value for key, value in best_validation.items()
                                                 if key != "rows"}},
                                 sort_keys=True) + "\n")
            log.flush()
        for step in range(1, args.steps + 1):
            rng = random.Random(args.seed + step * 1009)
            if bool(config["training"].get("compatibility_curriculum", False)):
                curriculum = (
                    ("protein_only", "interface_block", "protein_first"),
                    ("rna_only", "interface_block", "rna_first"),
                    ("joint", "interface_block", "interface_first"),
                    ("protein_only", "global", "protein_first_reverse"),
                    ("rna_only", "global", "rna_first_reverse"),
                    ("joint", "global", "protein_first"),
                    ("joint", "global", "rna_first"),
                    ("joint", "scattered", "alternating"),
                    ("joint", "shell_completion", "interface_first"),
                )
                task_type, mask_mode, decode_policy = curriculum[(step - 1) % len(curriculum)]
            elif (args.phase == "standard"
                  and bool(config["training"].get(
                      "autoregressive_free_running", False)
                           or config["training"].get(
                               "adapter_free_running", False))
                  and bool(config["training"].get("causal_sampling", False))):
                # The formal causal path must be sampled from the same task
                # family it is meant to repair.  The old standard schedule
                # spent most updates on global/contiguous/scattered masks,
                # often with no safe cross-evidence at all, while deployment
                # selected interface-first causal states.
                # This sampler is deliberately restricted to the standard
                # phase.  It previously ran before every phase-specific
                # branch, so ``protein_direction`` could sample ``rna_only``
                # (and vice versa), while refinement/joint calibration phases
                # silently trained a different task family than declared.
                task_type = _sample_choice(
                    rng, config["training"].get("causal_task_sampling", {
                        "protein_only": 0.35, "rna_only": 0.35, "joint": 0.30}))
                mask_mode = _sample_choice(
                    rng, config["training"].get("causal_mask_sampling", {
                        "interface_block": 1.0}))
                decode_policy = _sample_choice(
                    rng, config["training"].get("causal_decode_sampling", {
                        "interface_first": 1.0}))
            elif args.phase == "autoregressive_calibration":
                task_type, mask_mode, decode_policy = (
                    "joint", "interface_block", "interface_first")
            elif args.phase in directional_phases:
                side = directional_phases[args.phase]
                task_type = f"{side}_only"
                mask_mode = _sample_choice(rng, config["training"].get(
                    f"{side}_directional_mask_sampling",
                    config["training"].get(
                        "directional_mask_sampling",
                        {"interface_block": 0.75, "global": 0.25})))
                default_decode = ({"protein_first": 0.5, "protein_first_reverse": 0.5}
                                  if side == "protein" else
                                  {"rna_first": 0.5, "rna_first_reverse": 0.5})
                decode_policy = _sample_choice(rng, config["training"].get(
                    f"{side}_only_decode_sampling", default_decode))
            elif args.phase in refinement_phases:
                # Match deployment exactly: both sides are generated by their
                # frozen priors before one site is revisited conditionally.
                task_type = "joint"
                # Refinement is an interface correction stage. Sampling a
                # global/scattered mask can yield no designed site in the
                # deployed interface shells and therefore no valid gradient.
                mask_mode = "interface_block"
                decode_policy = "interface_first"
            elif args.phase in {"joint_finetune", "joint_gate"}:
                task_type = "joint"
                mask_mode = _sample_choice(rng, config["training"]["mask_sampling"])
                decode_policy = _sample_choice(rng, config["training"]["decode_sampling"])
            else:
                task_type, mask_mode, decode_policy = _training_spec(
                    step, rng, config, bool(config["training"].get("balanced_schedule", False)))
            if args.diagnostic_train_overfit_count and args.phase == "joint_finetune":
                # The diagnostic IDs are drawn from the joint Train interface
                # pool.  Letting the ordinary causal sampler switch to a
                # single-side task makes that pool empty and reports a
                # sampling error instead of a capacity result.
                task_type, mask_mode, decode_policy = (
                    "joint", "interface_block", "interface_first")
            partner_condition = (_sample_choice(
                                     rng, config["training"].get(
                                         "joint_partner_sampling",
                                         {"geometry_only": 0.25,
                                          "partial_partner": 0.50,
                                          "known_partner": 0.25}))
                                 if task_type == "joint" else
                                 "known_partner" if args.phase in directional_phases else
                                 ("geometry_only", "known_partner")[(step - 1) % 2]
                                 if bool(config["training"].get("balanced_schedule", False)) else
                                 _sample_choice(rng, config["training"].get(
                                     "single_side_partner_sampling",
                                     {"geometry_only": 0.5, "known_partner": 0.5})))
            if args.phase in refinement_phases:
                # Formal refinement is evaluated on the fixed partial-partner
                # generated-history contract.  Sampling geometry-only or a
                # fully known partner here changed the causal input while the
                # objective still reported a same-history counterfactual; on
                # geometry-only batches that contrast is identically constant.
                # Train on the exact deployment condition instead.
                partner_condition = "partial_partner"
            rows = (interface_rows[task_type]
                    if (args.phase in directional_phases
                        or bool(config["training"].get(
                            "compatibility_curriculum", False))) else
                    hard_rows if rng.random() < float(
                        config["training"]["complex_sampling"]["hard_interface_train_only"])
                    else train_rows)
            if diagnostic_overfit_ids:
                rows = [candidate for candidate in interface_rows[task_type]
                        if candidate["complex_id"] in diagnostic_overfit_ids]
                if not rows:
                    raise RuntimeError("diagnostic Train-overfit subset is empty")
            if mask_mode in {"interface_region", "interface_block"}:
                eligible_ids = {row["complex_id"] for row in interface_rows[task_type]}
                rows = [row for row in rows if row["complex_id"] in eligible_ids]
                if not rows:
                    rows = interface_rows[task_type]
            batch = None
            sampling_error = None
            directional_active_sites = None
            directional_repair_sites = None
            for sampling_attempt in range(20):
                row = rows[rng.randrange(len(rows))]
                trajectory_seed = args.seed + step
                cache_key = (row["complex_id"], task_type, mask_mode,
                             partner_condition, decode_policy, trajectory_seed)
                try:
                    if args.cache_train_batches and cache_key in train_batch_cache:
                        candidate = train_batch_cache[cache_key]
                        train_cache_hits += 1
                    else:
                        candidate = _prepare(
                            row, task_type, mask_mode, partner_condition, decode_policy,
                            args.seed + step, config, pp, rp, device, modules)
                        if args.cache_train_batches:
                            if args.train_cache_max_entries < 1:
                                raise ValueError("train-cache-max-entries must be positive")
                            while len(train_batch_cache) >= args.train_cache_max_entries:
                                train_batch_cache.pop(next(iter(train_batch_cache)))
                            train_batch_cache[cache_key] = candidate
                    causal_training = bool(
                        config["training"].get("autoregressive_free_running", False)
                        or config["training"].get("adapter_free_running", False))
                    if causal_training and bool(config["training"].get(
                            "causal_require_evidence", False)):
                        # Reject deterministic zero-gradient trajectories
                        # before they enter the exact rollout.  A causal
                        # update is useful only when every active design side
                        # has at least one safe cross edge in this complex.
                        causal_specs = ([("protein", 0)] if task_type == "protein_only"
                                        else [("rna", 1)] if task_type == "rna_only"
                                        else [("protein", 0), ("rna", 1)])
                        invalid_causal = False
                        for side, axis in causal_specs:
                            design = candidate[f"{side}_design"].bool()
                            radius = float(config["model"].get(
                                f"{side}_correction_radius_angstrom", 5.0))
                            edge_active = candidate["graph"].distances <= radius
                            edge_sites = candidate["graph"].edge_index[
                                axis, edge_active].long()
                            evidence = torch.zeros_like(design)
                            if edge_sites.numel():
                                evidence[edge_sites] = True
                            active = design & evidence
                            if not active.any():
                                invalid_causal = True
                                sampling_error = ValueError(
                                    f"causal rollout has no safe {side} evidence")
                                break
                            if bool(config["training"].get(
                                    "causal_require_prior_error", False)):
                                wrong = (candidate[f"{side}_prior_logits"].argmax(-1)
                                         != candidate[f"{side}_target"].long())
                                if not (active & wrong).any():
                                    invalid_causal = True
                                    sampling_error = ValueError(
                                        f"causal rollout has no prior-wrong {side} evidence")
                                    break
                        if invalid_causal:
                            continue
                        max_tokens = int(config["training"].get(
                            "causal_max_design_tokens", 0))
                        if max_tokens > 0 and int(
                                candidate["protein_design"].sum()
                                + candidate["rna_design"].sum()) > max_tokens:
                            sampling_error = ValueError(
                                "causal rollout exceeds configured design-token budget")
                            continue
                    if args.phase in directional_phases:
                        side = directional_phases[args.phase]
                        edge_axis = 0 if side == "protein" else 1
                        evidence = torch.zeros_like(candidate[f"{side}_design"],
                                                    dtype=torch.bool)
                        correction_radius = float(config["model"].get(
                            f"{side}_correction_radius_angstrom",
                            8.0 if side == "protein" else 9.0))
                        active_edges = (candidate["graph"].distances
                                        <= correction_radius)
                        edge_sites = candidate["graph"].edge_index[
                            edge_axis, active_edges].long()
                        if edge_sites.numel():
                            evidence[edge_sites] = True
                        active = (candidate[f"{side}_design"].bool()
                                  & candidate[f"{side}_interface"].bool()
                                  & evidence)
                        directional_active_sites = int(active.sum())
                        if directional_active_sites == 0:
                            sampling_error = ValueError(
                                f"no active {side} interface sites in directional phase")
                            continue
                        prior_wrong = (candidate[f"{side}_prior_logits"].argmax(-1)
                                       != candidate[f"{side}_target"].long())
                        directional_repair_sites = int((active & prior_wrong).sum())
                        if (not args.phase.endswith("_gate")
                                and directional_repair_sites == 0):
                            sampling_error = ValueError(
                                f"no prior-wrong {side} interface sites in directional phase")
                            continue
                        # A directional compatibility phase must actually
                        # contain a native contact edge whose partner token is
                        # visible. Complex-level interface eligibility and a
                        # safe-geometry block are insufficient: the sampled
                        # block can miss every audited contact endpoint, which
                        # previously produced mostly zero pair-CE updates even
                        # in a declared known-partner phase.
                        configured_losses = config["training"].get("losses", {})
                        pair_weight = max(
                            float(configured_losses.get("raw_conditioned_pair", 0.0)),
                            float(configured_losses.get("raw_conditioned_pair_margin", 0.0)),
                            float(configured_losses.get("deployed_pair_margin_weight", 0.0)))
                        if pair_weight:
                            pi, ri = candidate["graph"].edge_index
                            contact = candidate["pair_contact_mask"].bool()
                            deployable = (candidate["graph"].distances
                                          <= correction_radius)
                            if side == "protein":
                                pair_active = (contact & deployable
                                               & candidate["protein_design"][pi].bool()
                                               & candidate["rna_visible"][ri].bool())
                                pair_wrong = pair_active & prior_wrong[pi]
                            else:
                                pair_active = (contact & deployable
                                               & candidate["rna_design"][ri].bool()
                                               & candidate["protein_visible"][pi].bool())
                                pair_wrong = pair_active & prior_wrong[ri]
                            if not pair_active.any():
                                sampling_error = ValueError(
                                    f"no causal {side} pair-supervision edge in directional phase")
                                continue
                            if (not args.phase.endswith("_gate")
                                    and not pair_wrong.any()):
                                sampling_error = ValueError(
                                    f"no prior-wrong causal {side} pair edge in directional phase")
                                continue
                    batch = candidate
                    break
                except (ValueError, UndefinedEvaluationTask) as exc:
                    if (isinstance(exc, UndefinedEvaluationTask)
                            or (mask_mode == "shell_completion" and "active" in str(exc)
                                and "no interface design sites" in str(exc))):
                        sampling_error = exc
                        continue
                    raise
            if batch is None:
                raise RuntimeError(
                    f"unable to sample a valid {task_type}/{mask_mode} trajectory after "
                    "20 complexes") from sampling_error
            if args.phase in refinement_phases:
                side = refinement_phases[args.phase]
                refinement_stage = str(config["training"].get(
                    "prior_refinement_stage", "all"))
                refinement_batch = None
                refinement_max_attempts = int(config["training"].get(
                    "refinement_max_sampling_attempts", 100))
                if refinement_max_attempts < 1:
                    raise ValueError(
                        "refinement_max_sampling_attempts must be positive")
                for refinement_attempt in range(refinement_max_attempts):
                    if refinement_attempt:
                        retry_row = rows[rng.randrange(len(rows))]
                        batch = _prepare(
                            retry_row, task_type, mask_mode, partner_condition,
                            decode_policy,
                            args.seed + step * 101 + refinement_attempt,
                            config, pp, rp, device, modules)
                    # PRMPNN is deliberately absent from sequence construction,
                    # preventing its residual from changing its own input state.
                    candidate = dict(batch)
                    candidate["refinement_generation_seed"] = (
                        args.seed + step * 101 + refinement_attempt)
                    protein_tokens, rna_tokens = _generate_prior_baseline(
                        candidate, config)
                    candidate["protein_refinement_tokens"] = protein_tokens
                    candidate["rna_refinement_tokens"] = rna_tokens
                    edge_axis = 0 if side == "protein" else 1
                    evidence = torch.zeros_like(
                        candidate[f"{side}_design"], dtype=torch.bool)
                    correction_radius = float(config["model"].get(
                        f"{side}_correction_radius_angstrom", 5.0))
                    active_edges = candidate["graph"].distances <= correction_radius
                    edge_sites = candidate["graph"].edge_index[
                        edge_axis, active_edges].long()
                    if edge_sites.numel():
                        evidence[edge_sites] = True
                    max_shell = int(config["inference"].get(
                        "prior_refinement_max_shell", 1))
                    fraction = float(getattr(
                        model.core, f"interface_block_fraction_{side}"))
                    _, deployment_shell = _geometry_decode_region(
                        candidate, side, fraction)
                    eligible = (candidate[f"{side}_design"].bool() & evidence
                                & (deployment_shell.long() <= max_shell))
                    generated_side = candidate[f"{side}_refinement_tokens"]
                    # The refinement decoder does not supervise the initial
                    # prior token directly.  It hides one position from the
                    # complete generated snapshot and recomputes the frozen
                    # prior logits before proposing the replacement.  Using
                    # ``generated_side != target`` here therefore selected
                    # sites whose *decoder-matched control* was already
                    # correct (or missed sites whose control was wrong),
                    # diluting the repair objective while the training step
                    # correctly used the recomputed logits.  Build the exact
                    # control label used by ``refine_prior_sequences_bilaterally``
                    # before sampling positions.
                    control_wrong = torch.zeros_like(
                        candidate[f"{side}_design"], dtype=torch.bool)
                    # Gate supervision is ``helpful_correction``: the rare
                    # positive class is a prior-wrong site that the frozen
                    # candidate actually repairs.  Sampling merely
                    # prior-wrong/prior-correct sites made almost every gate
                    # batch all-negative (RNA positives are about 4%), so the
                    # gate learned the trivial always-closed solution.  Audit
                    # the frozen candidate on the exact decoder query while we
                    # already have its prior states, then stratify gate batches
                    # by the label the loss truly uses.
                    helpful_correction = torch.zeros_like(control_wrong)
                    candidate_top1 = torch.zeros_like(
                        control_wrong, dtype=torch.long)
                    prior_top1 = torch.zeros_like(
                        control_wrong, dtype=torch.long)
                    for position in torch.where(eligible)[0].tolist():
                        control_p_fixed = torch.ones_like(
                            candidate["protein_design"], dtype=torch.bool)
                        control_r_fixed = torch.ones_like(
                            candidate["rna_design"], dtype=torch.bool)
                        (control_p_fixed if side == "protein"
                         else control_r_fixed)[position] = False
                        control_p_out = candidate["protein_wrapper"].forward_teacher_forced(
                            candidate["protein_context"], protein_tokens,
                            control_p_fixed, candidate["protein_rank"],
                            design_mask=candidate["protein_design"])
                        control_r_out = candidate["rna_wrapper"].forward_teacher_forced(
                            candidate["rna_context"], rna_tokens,
                            control_r_fixed, candidate["rna_rank"],
                            design_mask=candidate["rna_design"])
                        control_logits = (control_p_out.logits if side == "protein"
                                          else control_r_out.logits)
                        prior_top1[position] = control_logits[position].argmax()
                        control_wrong[position] = (
                            control_logits[position].argmax()
                            != candidate[f"{side}_target"][position].long())
                        if refinement_stage == "gate":
                            model_kwargs = {
                                "protein_design": candidate["protein_design"],
                                "rna_design": candidate["rna_design"],
                                "protein_fixed": control_p_fixed,
                                "rna_fixed": control_r_fixed,
                            }
                            if getattr(model, "supports_interface_masks", False):
                                model_kwargs.update({
                                    "protein_interface": candidate[
                                        "protein_model_interface"],
                                    "rna_interface": candidate[
                                        "rna_model_interface"],
                                })
                            if getattr(model, "requires_structure_only_proposals", False):
                                model_kwargs.update({
                                    "protein_structure_only_logits": candidate[
                                        "protein_structure_only_logits"],
                                    "rna_structure_only_logits": candidate[
                                        "rna_structure_only_logits"],
                                    "protein_structure_only_decode": candidate[
                                        "protein_structure_only_decode"],
                                    "rna_structure_only_decode": candidate[
                                        "rna_structure_only_decode"],
                                })
                            with torch.no_grad():
                                adapted_query = model(
                                    control_p_out.logits, control_r_out.logits,
                                    control_p_out.h_decode, control_r_out.h_decode,
                                    control_p_out.h_struct, control_r_out.h_struct,
                                    protein_tokens, rna_tokens,
                                    control_p_fixed, control_r_fixed,
                                    candidate["protein_rank"], candidate["rna_rank"],
                                    candidate["graph"], **model_kwargs)
                            candidate_logits = adapted_query[
                                f"{side}_candidate_logits"]
                            candidate_top1[position] = candidate_logits[
                                position].argmax()
                            helpful_correction[position] = (
                                control_wrong[position]
                                & (candidate_top1[position]
                                   == candidate[f"{side}_target"][position].long()))
                    prior_wrong = control_wrong
                    native_interface = candidate[f"{side}_interface"].bool()
                    wrong_candidates = torch.where(
                        eligible & native_interface & prior_wrong)[0].tolist()
                    correct_candidates = torch.where(
                        eligible & native_interface & ~prior_wrong)[0].tolist()
                    outside_candidates = torch.where(
                        eligible & ~native_interface)[0].tolist()
                    if not wrong_candidates and not correct_candidates:
                        continue
                    if refinement_stage == "delta" and not wrong_candidates:
                        continue
                    site_budget = int(config["training"].get(
                        "prior_refinement_sites_per_step", 8))
                    if site_budget < 2:
                        raise ValueError(
                            "prior_refinement_sites_per_step must be >= 2")
                    rng.shuffle(wrong_candidates)
                    rng.shuffle(correct_candidates)
                    rng.shuffle(outside_candidates)
                    if refinement_stage == "gate":
                        positive_candidates = torch.where(
                            eligible & helpful_correction)[0].tolist()
                        actionable = candidate_top1 != prior_top1
                        negative_candidates = torch.where(
                            eligible & actionable & ~helpful_correction)[0].tolist()
                        if not positive_candidates or not negative_candidates:
                            # A gate update is defined over the utility of real
                            # candidate actions.  All-negative and no-op-heavy
                            # batches teach only the trivial closed policy.
                            # Keep searching under the existing bounded retry
                            # contract instead of silently changing the loss.
                            continue
                        rng.shuffle(positive_candidates)
                        rng.shuffle(negative_candidates)
                        half = site_budget // 2
                        selected = (positive_candidates[:half]
                                    + negative_candidates[
                                        :site_budget - min(half, len(positive_candidates))])
                        if len(selected) < site_budget:
                            remainder = [position for position in
                                         positive_candidates[half:]
                                         + negative_candidates[
                                             site_budget - min(
                                                 half, len(positive_candidates)):]
                                         if position not in selected]
                            selected.extend(remainder[:site_budget - len(selected)])
                    else:
                        # Candidate fitting has three distinct contracts:
                        # repair native-interface prior errors, preserve
                        # native-interface correct decisions, and remain an
                        # exact prior identity outside the native interface.
                        # Mixing off-interface prior errors into the repair
                        # bucket previously gave them zero loss under the
                        # native-interface scope and silently wasted updates.
                        half = site_budget // 2
                        preserve_budget = site_budget - half
                        # Shell-0 is defined by deployable safe geometry,
                        # whereas ``native_interface`` is a full-atom
                        # evaluation label.  Requiring every *single* complex
                        # to contain both shell-0/native-interface and
                        # shell-0/non-interface residues made the declared
                        # training distribution empty, even though both
                        # contracts exist across the dataset.  Keep the stable
                        # repair-versus-preserve ratio, and let the preserve
                        # half draw from either subtype.  The loss still routes
                        # native-interface sites to KL preservation and
                        # outside sites to exact residual identity.
                        preserve_candidates = (outside_candidates
                                               + correct_candidates)
                        # A fixed per-complex 50/50 quota made larger site
                        # budgets impossible: a complex with seven genuine
                        # repair sites was rejected when ``half`` was eight,
                        # even though all seven were useful observations.
                        # Require both contracts, then use as many repair
                        # sites as this complex actually provides and fill the
                        # remaining bounded budget from preservation sites.
                        if not wrong_candidates or not preserve_candidates:
                            continue
                        repair_count = min(half, len(wrong_candidates))
                        effective_preserve_budget = min(
                            site_budget - repair_count,
                            len(preserve_candidates))
                        # Best-effort stratification: when both contracts are
                        # available, reserve capacity for a correct interface
                        # decision and an outside-interface identity site.
                        # Concatenating the pools let either subtype consume
                        # the full preservation budget and repeatedly omitted
                        # the very interface regressions observed in Val.
                        preserve_selected = []
                        if effective_preserve_budget and correct_candidates:
                            preserve_selected.append(correct_candidates[0])
                        if (len(preserve_selected) < effective_preserve_budget
                                and outside_candidates):
                            preserve_selected.append(outside_candidates[0])
                        preserve_remainder = [
                            position for position in
                            correct_candidates + outside_candidates
                            if position not in preserve_selected]
                        preserve_selected.extend(preserve_remainder[
                            :effective_preserve_budget - len(preserve_selected)])
                        selected = (wrong_candidates[:repair_count]
                                    + preserve_selected)
                        # If preservation is scarce, retain additional repair
                        # observations instead of discarding the complex.
                        if len(selected) < site_budget:
                            selected.extend(wrong_candidates[repair_count:
                                repair_count + site_budget - len(selected)])
                        if len(selected) < site_budget:
                            remainder = [position for position in
                                         wrong_candidates + preserve_candidates
                                         if position not in selected]
                            selected.extend(
                                remainder[:site_budget - len(selected)])
                    rng.shuffle(selected)
                    candidate["refinement_positions"] = selected
                    candidate["refinement_sampling_attempts"] = refinement_attempt + 1
                    refinement_batch = candidate
                    break
                if refinement_batch is None:
                    raise RuntimeError(
                        f"unable to find generated-prior error for {side} "
                        f"{refinement_stage} training after "
                        f"{refinement_max_attempts} complexes")
                batch = refinement_batch
            # Cross-complex contrastive decoys are intentionally fail-closed.
            # A previous implementation mapped an unrelated chain onto the
            # target axes with torch.linspace.  That is not an aligned
            # partner-swap and teaches length/composition artifacts rather than
            # interface compatibility.  Do not silently re-enable it until an
            # audited structure/sequence alignment is supplied.
            contrastive_weight = float(config["training"].get("losses", {}).get(
                "complex_contrastive", config["training"].get(
                    "complex_contrastive_weight", 0.0)))
            if contrastive_weight:
                raise ValueError(
                    "complex_contrastive is disabled until an audited aligned "
                    "partner-swap decoy exists; refusing invalid linear remapping")
            train_config = dict(config["training"])
            train_config["phase"] = args.phase
            schedule = train_config.get("generated_interface_condition_schedule")
            if schedule:
                start = float(schedule.get("start", 0.0))
                end = float(schedule.get("end", start))
                progress = 1.0 if args.steps <= 1 else (step - 1) / (args.steps - 1)
                train_config["generated_interface_condition_probability"] = (
                    start + (end - start) * progress)
            train_metrics = train_step(model, optimizer, batch,
                                       float(config["training"]["gradient_clip_norm"]),
                                       train_config)
            event = {"step": step, "complex_id": batch["complex_id"], "task_type": task_type,
                     "mask_mode": mask_mode, "partner_condition": partner_condition,
                     "decode_policy": decode_policy,
                     "sampling_attempts": sampling_attempt + 1, **train_metrics}
            if directional_active_sites is not None:
                event["directional_active_interface_sites"] = directional_active_sites
                event["directional_repair_interface_sites"] = directional_repair_sites
            if step % args.val_interval == 0 or step == args.steps:
                with _validation_runtime(model, args.validation_runtime):
                    score, validation = _run_validation(
                        model, val_plan, config, pp, rp, device, modules)
                event["validation"] = {key: value for key, value in validation.items()
                                       if key != "rows"}
                selection_valid = bool(validation.get("selection_valid", True))
                if selection_valid and math.isfinite(float(score)) and score < best_score - early_stop_min_delta:
                    best_score = score
                    best_validation = validation
                    bad_validation_checks = 0
                    torch.save(checkpoint_payload(model, optimizer, 0, step, config, split_hash,
                                                   {"protein": p_hash, "rna": r_hash},
                                                   best_validation, code_version,
                                                   config_sha256), output / "best.pt")
                elif selection_valid and math.isfinite(float(score)):
                    bad_validation_checks += 1
                else:
                    # A single-class gate slice has no defined AUROC/AUPRC.
                    # Do not count it as a failed checkpoint and do not early
                    # stop on an undefined selection value; the run must reach
                    # a validation plan with both classes or finish normally.
                    event["validation_skipped"] = "selection_metric_undefined"
                event["validation"]["bad_checks"] = bad_validation_checks
                if (early_stop_patience > 0 and step >= early_stop_min_steps
                        and bad_validation_checks >= early_stop_patience):
                    stopped_early = True
                    stop_reason = f"no_val_improvement_for_{bad_validation_checks}_checks"
                    event["early_stop"] = stop_reason
            log.write(json.dumps(event, sort_keys=True) + "\n")
            log.flush()
            completed_step = step
            if step % 50 == 0 or step == 1:
                print(json.dumps(event, sort_keys=True), flush=True)
            if stopped_early:
                break
    torch.save(checkpoint_payload(model, optimizer, 0, completed_step, config, split_hash,
                                  {"protein": p_hash, "rna": r_hash},
                                  best_validation, code_version,
                                  config_sha256), output / "last.pt")
    metadata = {"status": "PASS", "model": "PRMPNN", "split_version": config["project"]["split_version"],
                "train_count": len(train_rows), "val_count": len(val_rows), "test_accessed": False,
                "best_val_score": best_score, "best_validation": best_validation,
                "prior_parameter_hashes": {"protein": p_hash, "rna": r_hash},
                "split_manifest_sha256": split_hash, "code_sha256": code_version,
                "config_sha256": config_sha256,
                "seed": args.seed, "val_seed": val_seed,
                "requested_steps": args.steps, "completed_steps": completed_step,
                "stopped_early": stopped_early, "stop_reason": stop_reason,
                "early_stop_patience": early_stop_patience,
                "early_stop_min_steps": early_stop_min_steps,
                "early_stop_min_delta": early_stop_min_delta,
                "validate_at_start": args.validate_at_start,
                "diagnostic_train_overfit_count": args.diagnostic_train_overfit_count,
                "cache_train_batches": args.cache_train_batches,
                "train_cache_size": len(train_batch_cache),
                "train_cache_hits": train_cache_hits,
                "independent_side_optimizers": independent_side_optimizers,
                "parameter_partition_sizes": parameter_partition_sizes,
                "initial_val_score": initial_val_score,
                "created_at_utc": datetime.now(timezone.utc).isoformat()}
    (output / "PROVENANCE.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
