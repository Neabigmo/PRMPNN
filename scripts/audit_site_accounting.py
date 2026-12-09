"""Pre-training site accounting for the edge-residual PRMPNN design.

Answers, on Train only (never Val/Test for model selection):
  1. How many design sites have at least one safe cross-polymer edge?
  2. Of those, how many are prior-wrong (repairable) vs prior-correct
     (regression exposure)?
  3. How large is the logit gap that a correction must overcome to flip a
     prior-wrong site?
  4. How many covered sites have at least one *causally visible* partner
     token (fixed, or partner decode-rank earlier than the target)?  This is
     the population where partner identity can enter the correction at all.

A small pool of repairable, identity-visible sites bounds what any
interface-conditioned head can learn; the output gates model capacity and
supervision design before any training run.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
import yaml


CONDITIONS = [
    ("joint", "global", "partial_partner", "joint_random"),
    ("joint", "interface_block", "partial_partner", "interface_first"),
    ("protein_only", "global", "known_partner", "protein_first"),
    ("rna_only", "global", "known_partner", "rna_first"),
]


def _visible_partner(graph, partner_rank, target_rank, partner_visible,
                     target_index: int) -> torch.Tensor:
    """Boolean per-edge: is the partner token causally visible to target?"""
    pi, ri = graph.edge_index
    sel = (pi == target_index) if partner_rank.numel() == len(ri) else None
    return sel


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest-dir", default="baselines/common")
    parser.add_argument("--split", default="train")
    parser.add_argument("--count", type=int, default=400)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=20261111)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.split != "train":
        raise RuntimeError("site accounting is restricted to the Train split")
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    from prmpnn_benchmark.data import backbone_from_payload, load_payload
    from prmpnn_benchmark.audit import (interface_contact_pairs_from_payload,
                                        interface_masks_from_payload)
    from prmpnn_benchmark.geometry import build_safe_graph
    from prmpnn_benchmark.prior import FrozenMPNNWrapper
    from prmpnn_benchmark.tasks import (UndefinedEvaluationTask,
                                        make_design_masks,
                                        make_global_decode_ranks,
                                        make_hierarchical_decode_ranks,
                                        make_paired_hierarchical_decode_ranks,
                                        stable_seed)
    from prmpnn_benchmark.v3 import (graph_shells, neighbor_adjacency,
                                     physical_distance_to_interface,
                                     shell_distance_statistics)
    from train_prmpnn import _install_pri_root, _load_jsonl, _prepare
    _install_pri_root(config)
    from pri import priors
    modules = {"load_payload": load_payload, "backbone_from_payload": backbone_from_payload,
               "make_design_masks": make_design_masks, "make_global_decode_ranks": make_global_decode_ranks,
               "make_hierarchical_decode_ranks": make_hierarchical_decode_ranks,
               "make_paired_hierarchical_decode_ranks": make_paired_hierarchical_decode_ranks,
               "graph_shells": graph_shells, "neighbor_adjacency": neighbor_adjacency,
               "build_safe_graph": build_safe_graph, "FrozenMPNNWrapper": FrozenMPNNWrapper,
               "interface_masks_from_payload": interface_masks_from_payload,
               "interface_contact_pairs_from_payload": interface_contact_pairs_from_payload}
    rows = _load_jsonl(root / args.manifest_dir / f"{args.split}.jsonl")
    rows = rows[args.start:args.start + args.count]
    device = torch.device(args.device)
    pp, rp = priors.load(args.device)

    per_condition = {c: {
        side: {"design": [], "covered": [], "covered_wrong": [],
               "covered_correct": [], "covered_wrong_interface": [],
               "covered_visible_partner": [], "flip_gap": []}
        for side in ("protein", "rna")} for c in CONDITIONS}
    skipped = []

    for row_i, row in enumerate(rows):
        for task_type, mask_mode, partner_condition, decode_policy in CONDITIONS:
            seed = stable_seed("edge-site-accounting", args.seed,
                               row["complex_id"], task_type, mask_mode,
                               partner_condition, decode_policy)
            try:
                batch = _prepare(row, task_type, mask_mode, partner_condition,
                                 decode_policy, seed, config, pp, rp, device,
                                 modules)
            except UndefinedEvaluationTask as exc:
                skipped.append({"complex_id": row["complex_id"],
                                "condition": (task_type, mask_mode,
                                              partner_condition, decode_policy),
                                "reason": str(exc)})
                continue
            graph = batch["graph"]
            pi, ri = graph.edge_index
            stats = per_condition[(task_type, mask_mode, partner_condition,
                                   decode_policy)]
            for side, vocab in (("protein", 20), ("rna", 4)):
                design = batch[f"{side}_design"].bool()
                logits = batch[f"{side}_prior_logits"]
                target = batch[f"{side}_target"]
                interface = batch[f"{side}_interface"].bool()
                index, partner_index = (pi, ri) if side == "protein" else (ri, pi)
                radius = float(config["model"].get(
                    f"{side}_correction_radius_angstrom",
                    8.0 if side == "protein" else 12.0))
                in_radius = graph.distances <= radius
                has_edge = torch.zeros_like(design)
                has_edge[index[in_radius]] = True
                partner_visible = batch[
                    "rna_visible" if side == "protein" else "protein_visible"].bool()
                partner_rank = batch[
                    "rna_rank" if side == "protein" else "protein_rank"]
                target_rank = batch[f"{side}_rank"]

                covered = design & has_edge
                top1 = logits.argmax(-1)
                wrong = top1 != target
                gap = (logits.max(-1).values
                       - logits.gather(-1, target[:, None]).squeeze(-1))
                # Per-site: does at least one edge have a causally visible
                # partner token (fixed, or partner rank strictly earlier)?
                site_visible = torch.zeros_like(covered)
                if index.numel():
                    edge_vis = partner_visible[partner_index] | (
                        (partner_rank[partner_index] >= 0)
                        & (partner_rank[partner_index]
                           < target_rank[index]))
                    site_visible[index[edge_vis & in_radius]] = True

                s = stats[side]
                s["design"].append(int(design.sum()))
                s["covered"].append(int(covered.sum()))
                s["covered_wrong"].append(int((covered & wrong).sum()))
                s["covered_correct"].append(int((covered & ~wrong).sum()))
                s["covered_wrong_interface"].append(
                    int((covered & wrong & interface).sum()))
                s["covered_visible_partner"].append(
                    int((covered & site_visible).sum()))
                s["flip_gap"].extend(gap[covered & wrong].cpu().tolist())
        print(f"[{row_i + 1}/{len(rows)}] {row['complex_id']}", flush=True)

    summary = {}
    for cond, sides in per_condition.items():
        key = "/".join(cond)
        summary[key] = {}
        for side, s in sides.items():
            gaps = np.asarray(s["flip_gap"], dtype=float)
            summary[key][side] = {
                "design_sites": int(sum(s["design"])),
                "edge_covered": int(sum(s["covered"])),
                "edge_covered_fraction": (
                    sum(s["covered"]) / max(sum(s["design"]), 1)),
                "covered_prior_wrong": int(sum(s["covered_wrong"])),
                "same_history_oracle_gain_ceiling_pp": (
                    100 * sum(s["covered_wrong"]) / max(sum(s["design"]), 1)),
                "covered_prior_correct": int(sum(s["covered_correct"])),
                "covered_wrong_interface": int(sum(s["covered_wrong_interface"])),
                "covered_prior_wrong_fraction": (
                    sum(s["covered_wrong"]) / max(sum(s["covered"]), 1)),
                "covered_with_visible_partner": int(
                    sum(s["covered_visible_partner"])),
                "visible_partner_fraction_of_covered": (
                    sum(s["covered_visible_partner"])
                    / max(sum(s["covered"]), 1)),
                "flip_gap_quantiles": (
                    {str(q): float(np.quantile(gaps, q))
                     for q in (0.0, 0.25, 0.5, 0.75, 0.9, 1.0)}
                    if len(gaps) else {}),
                "flip_gap_mean": float(gaps.mean()) if len(gaps) else None,
            }
    out = {"split": args.split, "n_complexes": len(rows),
           "coverage_policy": "directional correction radius, not graph radius",
           "protein_radius_angstrom": float(
               config["model"]["protein_correction_radius_angstrom"]),
           "rna_radius_angstrom": float(
               config["model"]["rna_correction_radius_angstrom"]),
           "seed_policy": "stable_seed-v1 (not Python hash)",
           "seed": args.seed, "conditions": ["/".join(c) for c in CONDITIONS],
           "summary": summary, "skipped": skipped,
           "note": "Train-only accounting; bounds supervision population "
                   "and required residual magnitude before any training."}
    Path(args.output).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: {s: {kk: vv[kk] for kk in
                              ("edge_covered", "covered_prior_wrong",
                               "covered_with_visible_partner",
                               "flip_gap_mean")}
                          for s, vv in v.items()}
                      for k, v in summary.items()}, indent=2))


if __name__ == "__main__":
    main()
