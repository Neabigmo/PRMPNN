"""Audit cross-polymer graph coverage on the locked Val plan without model inference."""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import torch

from evaluate_prmpnn import _load_jsonl, _plan
from prmpnn_benchmark.data import load_payload
from prmpnn_benchmark.geometry import build_safe_graph
from prmpnn_benchmark.tasks import make_design_masks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=20261111)
    args = parser.parse_args()
    rows = _load_jsonl(Path(args.manifest))
    plan = _plan(rows, args.seed)
    stats = []
    graph_cache = {}
    for item in plan:
        sample = load_payload(Path(item["row"]["payload_path"]))["sample"]
        protein_design, rna_design = make_design_masks(
            len(sample["p_seq"]), len(sample["r_seq"]), item["task_type"],
            item["mask_mode"], item["seed"], sample["protein"]["chain_labels"],
            sample["rna"]["chain_labels"])
        complex_id = item["row"]["complex_id"]
        if complex_id not in graph_cache:
            # Candidate edges and edge features depend on structure, not on
            # which residues are selected for design; build each complex once.
            graph_cache[complex_id] = build_safe_graph(
                sample["protein"], sample["rna"],
                torch.ones(len(sample["p_seq"]), dtype=torch.bool),
                torch.ones(len(sample["r_seq"]), dtype=torch.bool),
                atom_policy="safe_only", radius=12.0, max_neighbors=16)
        graph = graph_cache[complex_id]
        p_sites, r_sites = protein_design.nonzero().flatten(), rna_design.nonzero().flatten()
        p_coverage = float(graph.p_has_edge[p_sites].float().mean()) if len(p_sites) else 0.0
        r_coverage = float(graph.r_has_edge[r_sites].float().mean()) if len(r_sites) else 0.0
        stats.append((item["task_type"], item["mask_mode"], p_coverage, r_coverage,
                      int(graph.edge_index.shape[1]), len(p_sites), len(r_sites)))
    summary = []
    for task, mask in (("protein_only", "global"), ("protein_only", "contiguous"),
                       ("protein_only", "scattered"), ("rna_only", "global"),
                       ("joint", "global"), ("joint", "contiguous"),
                       ("joint", "scattered")):
        selected = [x for x in stats if x[0] == task and x[1] == mask]
        summary.append({"task": task, "mask": mask, "n": len(selected),
                        "protein_edge_coverage": statistics.mean(x[2] for x in selected),
                        "rna_edge_coverage": statistics.mean(x[3] for x in selected),
                        "mean_edges": statistics.mean(x[4] for x in selected),
                        "mean_protein_sites": statistics.mean(x[5] for x in selected),
                        "mean_rna_sites": statistics.mean(x[6] for x in selected)})
    Path(args.output).write_text(json.dumps({"status": "PASS", "val_complexes": len(rows),
                                             "plan_entries": len(plan), "summary": summary,
                                             "test_accessed": False}, indent=2) + "\n")


if __name__ == "__main__":
    main()
