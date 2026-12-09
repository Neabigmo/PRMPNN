"""Coverage and information-flow summaries for design-safe candidate graphs."""
from __future__ import annotations

import torch

from .geometry import CrossGraph


def graph_coverage(graph: CrossGraph, native_contacts: torch.Tensor,
                   protein_interface: torch.Tensor,
                   rna_interface: torch.Tensor) -> dict[str, float | int]:
    edge = graph.edge_index
    native = {tuple(map(int, pair)) for pair in native_contacts.tolist()}
    candidates = {tuple(map(int, pair)) for pair in edge.T.tolist()}
    covered = native & candidates
    p_nodes = {p for p, _ in candidates}; r_nodes = {r for _, r in candidates}
    p_truth = set(torch.where(protein_interface.bool())[0].tolist())
    r_truth = set(torch.where(rna_interface.bool())[0].tolist())
    p_degree = torch.bincount(edge[0], minlength=graph.n_protein) if edge.numel() else torch.zeros(graph.n_protein, dtype=torch.long)
    r_degree = torch.bincount(edge[1], minlength=graph.n_rna) if edge.numel() else torch.zeros(graph.n_rna, dtype=torch.long)
    return {
        "candidate_edges": len(candidates), "native_contact_edges": len(native),
        "contact_edge_coverage": len(covered) / max(1, len(native)),
        "protein_interface_node_coverage": len(p_truth & p_nodes) / max(1, len(p_truth)),
        "rna_interface_node_coverage": len(r_truth & r_nodes) / max(1, len(r_truth)),
        "protein_degree_mean": float(p_degree.float().mean()) if len(p_degree) else 0.0,
        "protein_degree_max": int(p_degree.max()) if len(p_degree) else 0,
        "rna_degree_mean": float(r_degree.float().mean()) if len(r_degree) else 0.0,
        "rna_degree_max": int(r_degree.max()) if len(r_degree) else 0,
    }

