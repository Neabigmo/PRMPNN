"""Unit tests for v3.1 Rotamer-Free Sidechain Launch-Cone RNA field."""
from __future__ import annotations

from types import SimpleNamespace
import torch

from prmpnn_benchmark.geometry import rigid_transform
from prmpnn_benchmark.inference import generate_autoregressive
from prmpnn_benchmark.rna_cone_field import (
    DeepPhysV31Adapter,
    RNA_CONE_ENV_DIM,
    RNA_CONE_PHYS_DIM,
    compute_rna_cone_candidate_physics,
    encode_rna_cone_env,
    generate_deep_phys_v31_autoregressive,
)
from tests.test_deep_phys_adapter import _DirectPrior, _make_mock_wrapper, _rich_synthetic_complex
from tests.test_deep_phys_v2 import _dummy_lib_v2


def test_rna_cone_se3_invariance_and_causality():
    protein, rna = _rich_synthetic_complex()
    lib = _dummy_lib_v2()
    q, _ = torch.linalg.qr(torch.randn(3, 3))
    if torch.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    t = torch.tensor([-4.2, 7.3, 1.9])
    p_rot = rigid_transform(protein, q, t)
    r_rot = rigid_transform(rna, q, t)

    p_struct = torch.randn(4, 20)
    p_fix = torch.tensor([True, False, False, False])
    p_tok = torch.tensor([14, 2, 8, 0])  # R, D, K, A

    e1, _ = encode_rna_cone_env(rna, protein, protein_fixed=p_fix, protein_tokens=p_tok, protein_struct_logits=p_struct)
    e2, _ = encode_rna_cone_env(r_rot, p_rot, protein_fixed=p_fix, protein_tokens=p_tok, protein_struct_logits=p_struct)
    assert e1.shape == (3, RNA_CONE_ENV_DIM)
    assert torch.allclose(e1, e2, atol=1e-4)

    # Mutating non-fixed tokens must not change encode_rna_cone_env
    e3, _ = encode_rna_cone_env(rna, protein, protein_fixed=p_fix, protein_tokens=torch.tensor([14, 19, 12, 5]), protein_struct_logits=p_struct)
    assert torch.equal(e1, e3)

    r_ranks = torch.tensor([1, 3, 5])
    p_ranks = torch.tensor([0, 2, 4, 6])
    f1, _, _ = compute_rna_cone_candidate_physics(
        rna, protein, lib, rna_rank=r_ranks,
        protein_tokens=torch.tensor([14, 2, 8, 0]),
        protein_fixed=torch.zeros(4, dtype=torch.bool),
        protein_design=torch.ones(4, dtype=torch.bool),
        protein_visible=torch.ones(4, dtype=torch.bool),
        protein_rank=p_ranks, protein_struct_logits=p_struct,
    )
    f_fut, _, _ = compute_rna_cone_candidate_physics(
        rna, protein, lib, rna_rank=r_ranks,
        protein_tokens=torch.tensor([14, 18, 3, 11]),  # Mutate future ranks 2,4,6!
        protein_fixed=torch.zeros(4, dtype=torch.bool),
        protein_design=torch.ones(4, dtype=torch.bool),
        protein_visible=torch.ones(4, dtype=torch.bool),
        protein_rank=p_ranks, protein_struct_logits=p_struct,
    )
    f_past, _, _ = compute_rna_cone_candidate_physics(
        rna, protein, lib, rna_rank=r_ranks,
        protein_tokens=torch.tensor([2, 2, 8, 0]),      # Mutate past rank 0 (Arg->Asp)!
        protein_fixed=torch.zeros(4, dtype=torch.bool),
        protein_design=torch.ones(4, dtype=torch.bool),
        protein_visible=torch.ones(4, dtype=torch.bool),
        protein_rank=p_ranks, protein_struct_logits=p_struct,
    )
    assert f1.shape == (3, 4, RNA_CONE_PHYS_DIM)
    assert torch.equal(f1[0], f_fut[0])
    assert not torch.allclose(f1[0], f_past[0])

    f_rot, _, _ = compute_rna_cone_candidate_physics(
        r_rot, p_rot, lib, rna_rank=r_ranks,
        protein_tokens=torch.tensor([14, 2, 8, 0]),
        protein_fixed=torch.zeros(4, dtype=torch.bool),
        protein_design=torch.ones(4, dtype=torch.bool),
        protein_visible=torch.ones(4, dtype=torch.bool),
        protein_rank=p_ranks, protein_struct_logits=p_struct,
    )
    assert torch.allclose(f1, f_rot, atol=1e-4)


def test_v31_zero_init_matches_direct_prior():
    protein, rna = _rich_synthetic_complex()
    lib = _dummy_lib_v2()
    pw, p_ctx = _make_mock_wrapper(vocab=20, n=4, hidden=16, seed=11)
    rw, r_ctx = _make_mock_wrapper(vocab=4, n=3, hidden=16, seed=19)
    model = DeepPhysV31Adapter(lib, hidden_dim=16)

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
    got = generate_deep_phys_v31_autoregressive(model, batch, protein_poly=protein, rna_poly=rna)
    assert torch.equal(ref.protein_sequence, got.protein_sequence)
    assert torch.equal(ref.rna_sequence, got.rna_sequence)
