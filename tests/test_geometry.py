from __future__ import annotations

import math
import torch

from prmpnn_benchmark.geometry import (
    PAIR_CANDIDATE_GEOMETRY_DIM, build_safe_graph, rigid_transform)


def _masks(p: dict, r: dict):
    return (torch.ones(len(p["coords"]), dtype=torch.bool),
            torch.ones(len(r["coords"]), dtype=torch.bool))


def _full_records(polymer: dict) -> list[dict]:
    records = []
    for coords, mask in zip(polymer["coords"], polymer["atom_mask"]):
        xyz = coords[mask].clone()
        # Add one identity-bearing atom not present in the safe tensor.
        xyz = torch.cat([xyz, xyz[:1] + torch.tensor([[0.3, 0.4, 0.5]])], dim=0)
        elements = torch.arange(len(xyz)) % 5
        records.append({"xyz": xyz, "element": elements, "names": ["X"] * len(xyz),
                        "token": 0, "valid": True})
    return records


def test_safe_graph_shape_radius_and_bidirectional_topk(synthetic_complex) -> None:
    p, r = synthetic_complex
    pd, rd = _masks(p, r)
    graph = build_safe_graph(p, r, pd, rd, radius=12.0, max_neighbors=16)
    assert graph.edge_index.shape[0] == 2
    assert graph.edge_features.shape[0] == graph.edge_index.shape[1]
    assert graph.edge_features.shape[1] == graph.feature_dim
    assert (graph.distances <= 12.0 + 1e-6).all()
    assert graph.p_has_edge.all() and graph.r_has_edge.all()
    assert graph.protein_candidate_geometry.shape == (
        graph.edge_index.shape[1], 20, 6)
    assert graph.rna_candidate_geometry.shape == (
        graph.edge_index.shape[1], 4, 6)
    assert torch.isfinite(graph.protein_candidate_geometry).all()
    assert torch.isfinite(graph.rna_candidate_geometry).all()


def test_geometry_is_rigid_transform_invariant(synthetic_complex) -> None:
    p, r = synthetic_complex
    pd, rd = _masks(p, r)
    g1 = build_safe_graph(p, r, pd, rd)
    theta = math.pi / 3
    rotation = torch.tensor([[math.cos(theta), -math.sin(theta), 0.0],
                             [math.sin(theta), math.cos(theta), 0.0],
                             [0.0, 0.0, 1.0]], dtype=torch.float32)
    shift = torch.tensor([9.0, -3.0, 7.0])
    p2, r2 = rigid_transform(p, rotation, shift), rigid_transform(r, rotation, shift)
    g2 = build_safe_graph(p2, r2, pd, rd)
    assert torch.equal(g1.edge_index, g2.edge_index)
    assert torch.allclose(g1.edge_features, g2.edge_features, atol=2e-5)
    assert torch.allclose(g1.protein_candidate_geometry,
                          g2.protein_candidate_geometry, atol=2e-5)
    assert torch.allclose(g1.rna_candidate_geometry,
                          g2.rna_candidate_geometry, atol=2e-5)


def test_pair_candidate_geometry_is_safe_and_rigid_invariant(synthetic_complex) -> None:
    p, r = synthetic_complex
    pd, rd = _masks(p, r)
    g1 = build_safe_graph(
        p, r, pd, rd, include_pair_candidate_geometry=True)
    assert g1.pair_candidate_geometry.shape == (
        g1.edge_index.shape[1], 20, 4, PAIR_CANDIDATE_GEOMETRY_DIM)
    assert torch.isfinite(g1.pair_candidate_geometry).all()
    assert torch.equal(g1.subset(torch.zeros(
        g1.edge_index.shape[1], dtype=torch.bool)
    ).pair_candidate_geometry, g1.pair_candidate_geometry[:0])
    theta = math.pi / 3
    rotation = torch.tensor([[math.cos(theta), -math.sin(theta), 0.0],
                             [math.sin(theta), math.cos(theta), 0.0],
                             [0.0, 0.0, 1.0]], dtype=torch.float32)
    p2 = rigid_transform(p, rotation, torch.tensor([9.0, -3.0, 7.0]))
    r2 = rigid_transform(r, rotation, torch.tensor([9.0, -3.0, 7.0]))
    g2 = build_safe_graph(
        p2, r2, pd, rd, include_pair_candidate_geometry=True)
    assert torch.allclose(g1.pair_candidate_geometry,
                          g2.pair_candidate_geometry, atol=2e-5)
    p3 = {k: v.clone() if torch.is_tensor(v) else v for k, v in p.items()}
    r3 = {k: v.clone() if torch.is_tensor(v) else v for k, v in r.items()}
    p3["coords"][:, 6] = 999.0
    r3["coords"][:, 0] = -999.0
    g3 = build_safe_graph(
        p3, r3, pd, rd, include_pair_candidate_geometry=True)
    assert torch.equal(g1.pair_candidate_geometry, g3.pair_candidate_geometry)


def test_geometry_ignores_identity_bearing_non_safe_atoms(synthetic_complex) -> None:
    p, r = synthetic_complex
    pd, rd = _masks(p, r)
    g1 = build_safe_graph(p, r, pd, rd)
    p2 = {k: v.clone() if torch.is_tensor(v) else v for k, v in p.items()}
    r2 = {k: v.clone() if torch.is_tensor(v) else v for k, v in r.items()}
    p2["coords"][:, 6] = 999.0
    p2["atom_mask"][:, 6] = True
    r2["coords"][:, 0] = -999.0
    r2["atom_mask"][:, 0] = True
    g2 = build_safe_graph(p2, r2, pd, rd)
    assert torch.equal(g1.edge_index, g2.edge_index)
    assert torch.equal(g1.edge_features, g2.edge_features)
    assert torch.equal(g1.protein_candidate_geometry,
                       g2.protein_candidate_geometry)
    assert torch.equal(g1.rna_candidate_geometry,
                       g2.rna_candidate_geometry)


def test_candidate_geometry_is_candidate_specific_and_identity_neutral(synthetic_complex) -> None:
    p, r = synthetic_complex
    pd, rd = _masks(p, r)
    g1 = build_safe_graph(p, r, pd, rd)
    assert (g1.rna_candidate_geometry[:, 0] !=
            g1.rna_candidate_geometry[:, 1]).any()
    r2 = {k: v.clone() if torch.is_tensor(v) else v for k, v in r.items()}
    # RNA base-like payload atoms must not affect safe candidate probes.
    r2["coords"][:, 0] = 1234.0
    r2["atom_mask"][:, 0] = True
    g2 = build_safe_graph(p, r2, pd, rd)
    assert torch.equal(g1.protein_candidate_geometry,
                       g2.protein_candidate_geometry)


def test_missing_frame_atoms_never_produce_nan(synthetic_complex) -> None:
    p, r = synthetic_complex
    p["atom_mask"][0, 0] = False
    pd, rd = _masks(p, r)
    graph = build_safe_graph(p, r, pd, rd)
    assert torch.isfinite(graph.edge_features).all()


def test_fixed_partner_full_features_require_explicit_visibility(synthetic_complex) -> None:
    p, r = synthetic_complex
    pd, rd = _masks(p, r)
    p_full, r_full = _full_records(p), _full_records(r)
    hidden = build_safe_graph(
        p, r, pd, rd, protein_visible=torch.zeros_like(pd),
        rna_visible=torch.zeros_like(rd), atom_policy="fixed_partner_full",
        protein_full_atoms=p_full, rna_full_atoms=r_full)
    visible = build_safe_graph(
        p, r, pd, rd, protein_visible=torch.zeros_like(pd),
        rna_visible=torch.ones_like(rd), atom_policy="fixed_partner_full",
        protein_full_atoms=p_full, rna_full_atoms=r_full)
    assert torch.equal(hidden.edge_index, visible.edge_index)
    assert not torch.equal(hidden.edge_features, visible.edge_features)

    changed = _full_records(r)
    for record in changed:
        record["xyz"] = record["xyz"] + 50.0
    hidden_changed = build_safe_graph(
        p, r, pd, rd, protein_visible=torch.zeros_like(pd),
        rna_visible=torch.zeros_like(rd), atom_policy="fixed_partner_full",
        protein_full_atoms=p_full, rna_full_atoms=changed)
    assert torch.equal(hidden.edge_features, hidden_changed.edge_features)


def test_topk_is_enforced_per_both_sides() -> None:
    from tests.conftest import _polymer
    p, r = _polymer(25, 0.0, "protein"), _polymer(25, 0.0, "rna")
    pd, rd = _masks(p, r)
    graph = build_safe_graph(p, r, pd, rd, radius=100.0, max_neighbors=3)
    pi, ri = graph.edge_index
    assert max(torch.bincount(pi, minlength=25)).item() <= 6
    assert max(torch.bincount(ri, minlength=25)).item() <= 6
