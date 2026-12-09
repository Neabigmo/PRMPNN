"""Unit tests for PRMPNN-vNext v2 (ESP dipoles + Cation-Pi + Stem Shield)."""
from __future__ import annotations

from types import SimpleNamespace
import torch

from prmpnn_benchmark.deep_phys_v2 import (
    DeepPhysV2Adapter,
    generate_deep_phys_v2_autoregressive,
)
from prmpnn_benchmark.geometry import rigid_transform
from prmpnn_benchmark.inference import generate_autoregressive
from prmpnn_benchmark.physical_field_v2 import (
    ConformerLibraryV2,
    compute_causal_candidate_physics_v2,
)
from tests.test_deep_phys_adapter import _DirectPrior, _make_mock_wrapper, _rich_synthetic_complex


def _dummy_lib_v2() -> ConformerLibraryV2:
    torch.manual_seed(5)
    p_coords = torch.randn(20, 4, 5, 3) * 1.4
    p_mask = torch.ones(20, 5, dtype=torch.bool)
    p_props = torch.zeros(20, 5, 5)
    p_props[8, 0] = torch.tensor([1.0, 0.85, 1.0, 0.0, 0.0])     # Lys
    p_props[2, 0] = torch.tensor([-0.5, -0.60, 0.0, 1.0, 0.0])   # Asp
    r_coords = torch.randn(4, 2, 6, 3) * 1.4
    r_mask = torch.ones(4, 6, dtype=torch.bool)
    r_props = torch.zeros(4, 6, 5)
    r_props[2, 0] = torch.tensor([0.0, -0.58, 0.0, 1.0, 1.0])    # G O6
    r_props[0, 0] = torch.tensor([0.0, 0.38, 1.0, 0.0, 1.0])     # A N6
    return ConformerLibraryV2(p_coords, p_mask, p_props, r_coords, r_mask, r_props)


def test_v2_rigid_invariance_and_causal_contracts():
    protein, rna = _rich_synthetic_complex()
    lib = _dummy_lib_v2()
    q, _ = torch.linalg.qr(torch.randn(3, 3))
    if torch.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    t = torch.tensor([-5.1, 8.4, 2.7])
    p_rot = rigid_transform(protein, q, t)
    r_rot = rigid_transform(rna, q, t)

    p_ranks = torch.tensor([1, 2, 5, 6])
    r_ranks = torch.tensor([0, 3, 4])
    r_fixed = torch.zeros(3, dtype=torch.bool)
    r_design = torch.ones(3, dtype=torch.bool)
    r_vis = torch.ones(3, dtype=torch.bool)
    r_tok1 = torch.tensor([2, 0, 1])
    r_tok_future_mut = torch.tensor([2, 3, 2])
    r_tok_past_mut = torch.tensor([0, 0, 1])

    f1, _ = compute_causal_candidate_physics_v2(
        protein, rna, "protein", lib,
        target_rank=p_ranks, partner_tokens=r_tok1,
        partner_fixed=r_fixed, partner_design=r_design,
        partner_visible=r_vis, partner_rank=r_ranks,
    )
    f_fut, _ = compute_causal_candidate_physics_v2(
        protein, rna, "protein", lib,
        target_rank=p_ranks, partner_tokens=r_tok_future_mut,
        partner_fixed=r_fixed, partner_design=r_design,
        partner_visible=r_vis, partner_rank=r_ranks,
    )
    f_past, _ = compute_causal_candidate_physics_v2(
        protein, rna, "protein", lib,
        target_rank=p_ranks, partner_tokens=r_tok_past_mut,
        partner_fixed=r_fixed, partner_design=r_design,
        partner_visible=r_vis, partner_rank=r_ranks,
    )
    assert torch.equal(f1[:2], f_fut[:2])
    assert not torch.allclose(f1[:2], f_past[:2])

    f_rot, _ = compute_causal_candidate_physics_v2(
        p_rot, r_rot, "protein", lib,
        target_rank=p_ranks, partner_tokens=r_tok1,
        partner_fixed=r_fixed, partner_design=r_design,
        partner_visible=r_vis, partner_rank=r_ranks,
    )
    assert torch.allclose(f1, f_rot, atol=1e-4)


def test_v2_zero_init_parity():
    protein, rna = _rich_synthetic_complex()
    lib = _dummy_lib_v2()
    pw, p_ctx = _make_mock_wrapper(vocab=20, n=4, hidden=16, seed=11)
    rw, r_ctx = _make_mock_wrapper(vocab=4, n=3, hidden=16, seed=19)
    model = DeepPhysV2Adapter(lib, hidden_dim=16)

    batch = {
        "protein_wrapper": pw, "rna_wrapper": rw,
        "protein_context": p_ctx, "rna_context": r_ctx,
        "protein_target": torch.tensor([3, 8, 1, 14]),
        "rna_target": torch.tensor([2, 0, 3]),
        "protein_design": torch.ones(4, dtype=torch.bool),
        "rna_design": torch.ones(3, dtype=torch.bool),
        "protein_visible": torch.zeros(4, dtype=torch.bool),
        "rna_visible": torch.zeros(3, dtype=torch.bool),
        "protein_rank": torch.tensor([0, 2, 4, 6]),
        "rna_rank": torch.tensor([1, 3, 5]),
        "graph": SimpleNamespace(),
    }
    ref = generate_autoregressive(_DirectPrior(), batch, temperature=0.0)
    got = generate_deep_phys_v2_autoregressive(
        model, batch, protein_poly=protein, rna_poly=rna, temperature=0.0
    )
    assert torch.equal(ref.protein_sequence, got.protein_sequence)
    assert torch.equal(ref.rna_sequence, got.rna_sequence)
    assert torch.allclose(ref.protein_step_logits, got.protein_step_logits, atol=1e-6)
    assert torch.allclose(ref.rna_step_logits, got.rna_step_logits, atol=1e-6)
