"""Rigorous fairness, causality, SE(3), and local-mask tests for DeepPhysV3Adapter."""
from __future__ import annotations

import inspect
from types import SimpleNamespace
import torch

from prmpnn_benchmark.deep_phys_v3 import (
    DeepPhysV3Adapter,
    P_ENV_V3_DIM,
    R_ENV_V3_DIM,
    compute_causal_candidate_physics_v3,
    encode_interface_env_v3,
    generate_deep_phys_v3_autoregressive,
)
from prmpnn_benchmark.geometry import rigid_transform
from prmpnn_benchmark.inference import generate_autoregressive
from tests.test_deep_phys_adapter import _DirectPrior, _make_mock_wrapper, _rich_synthetic_complex
from tests.test_deep_phys_v2 import _dummy_lib_v2


def test_v3_strict_safe_only_signature_has_no_full_atoms():
    for fn in (encode_interface_env_v3, compute_causal_candidate_physics_v3, generate_deep_phys_v3_autoregressive):
        params = set(inspect.signature(fn).parameters)
        assert "protein_full_atoms" not in params
        assert "rna_full_atoms" not in params
        assert "partner_full_atoms" not in params


def test_v3_se3_invariance_and_4probe_rna_causality():
    protein, rna = _rich_synthetic_complex()
    lib = _dummy_lib_v2()
    q, _ = torch.linalg.qr(torch.randn(3, 3))
    if torch.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    t = torch.tensor([6.2, -9.1, 3.4])
    p_rot = rigid_transform(protein, q, t)
    r_rot = rigid_transform(rna, q, t)

    p_fix = torch.tensor([True, False, False, False])
    r_fix = torch.tensor([False, True, False])
    p_tok = torch.tensor([8, 2, 14, 5])
    r_tok = torch.tensor([2, 0, 3])

    pe1, re1, _, _ = encode_interface_env_v3(
        protein, rna, lib, protein_fixed=p_fix, rna_fixed=r_fix, protein_tokens=p_tok, rna_tokens=r_tok
    )
    pe2, re2, _, _ = encode_interface_env_v3(
        p_rot, r_rot, lib, protein_fixed=p_fix, rna_fixed=r_fix, protein_tokens=p_tok, rna_tokens=r_tok
    )
    assert pe1.shape == (4, P_ENV_V3_DIM)
    assert re1.shape == (3, R_ENV_V3_DIM)
    assert torch.allclose(pe1, pe2, atol=1e-4)
    assert torch.allclose(re1, re2, atol=1e-4)

    # Mutating non-fixed tokens must NOT change encode_interface_env_v3!
    p_tok_mut = torch.tensor([8, 19, 1, 12])
    r_tok_mut = torch.tensor([1, 0, 2])
    pe3, re3, _, _ = encode_interface_env_v3(
        protein, rna, lib, protein_fixed=p_fix, rna_fixed=r_fix, protein_tokens=p_tok_mut, rna_tokens=r_tok_mut
    )
    assert torch.equal(pe1, pe3)
    assert torch.equal(re1, re3)

    # Causal induced-fit protein rotamers -> RNA target
    r_ranks = torch.tensor([1, 3, 5])
    p_ranks = torch.tensor([0, 2, 4, 6])
    p_des = torch.ones(4, dtype=torch.bool)
    p_vis = torch.ones(4, dtype=torch.bool)
    f_a, _, rho_a = compute_causal_candidate_physics_v3(
        rna, protein, "rna", lib,
        target_rank=r_ranks, partner_tokens=torch.tensor([8, 2, 14, 5]),
        partner_fixed=torch.zeros(4, dtype=torch.bool), partner_design=p_des,
        partner_visible=p_vis, partner_rank=p_ranks,
    )
    # Mutate future protein ranks 2, 4, 6 -> RNA rank 1 (index 0) must be bitwise unchanged!
    f_fut, _, rho_fut = compute_causal_candidate_physics_v3(
        rna, protein, "rna", lib,
        target_rank=r_ranks, partner_tokens=torch.tensor([8, 17, 3, 11]),
        partner_fixed=torch.zeros(4, dtype=torch.bool), partner_design=p_des,
        partner_visible=p_vis, partner_rank=p_ranks,
    )
    # Mutate earlier protein rank 0 (Lys=8 -> Asp=2) -> RNA rank 1 (index 0) MUST change!
    f_past, _, _ = compute_causal_candidate_physics_v3(
        rna, protein, "rna", lib,
        target_rank=r_ranks, partner_tokens=torch.tensor([2, 2, 14, 5]),
        partner_fixed=torch.zeros(4, dtype=torch.bool), partner_design=p_des,
        partner_visible=p_vis, partner_rank=p_ranks,
    )
    assert torch.equal(f_a[0], f_fut[0])
    assert torch.equal(rho_a[0], rho_fut[0])
    assert not torch.allclose(f_a[0], f_past[0])

    # Rigid invariance of v3 candidate physics
    f_rot, _, rho_rot = compute_causal_candidate_physics_v3(
        r_rot, p_rot, "rna", lib,
        target_rank=r_ranks, partner_tokens=torch.tensor([8, 2, 14, 5]),
        partner_fixed=torch.zeros(4, dtype=torch.bool), partner_design=p_des,
        partner_visible=p_vis, partner_rank=p_ranks,
    )
    assert torch.allclose(f_a, f_rot, atol=1e-4)
    assert torch.allclose(rho_a, rho_rot, atol=1e-4)


def test_v3_zero_init_and_target_label_non_leakage_on_local_mask():
    protein, rna = _rich_synthetic_complex()
    lib = _dummy_lib_v2()
    pw, p_ctx = _make_mock_wrapper(vocab=20, n=4, hidden=16, seed=11)
    rw, r_ctx = _make_mock_wrapper(vocab=4, n=3, hidden=16, seed=19)
    model = DeepPhysV3Adapter(lib, hidden_dim=16)

    # Local interface_region style mask: site 0 fixed scaffold, rest designed!
    p_des = torch.tensor([False, True, True, False])
    r_des = torch.tensor([False, True, True])
    batch = {
        "protein_wrapper": pw, "rna_wrapper": rw,
        "protein_context": p_ctx, "rna_context": r_ctx,
        "protein_target": torch.tensor([3, 8, 1, 14]),
        "rna_target": torch.tensor([2, 0, 3]),
        "protein_design": p_des, "rna_design": r_des,
        "protein_visible": ~p_des, "rna_visible": ~r_des,
        "protein_prior_visible": ~p_des, "rna_prior_visible": ~r_des,
        "protein_rank": torch.tensor([-1, 0, 2, -1]),
        "rna_rank": torch.tensor([-1, 1, 3]),
        "graph": SimpleNamespace(),
    }
    ref = generate_autoregressive(_DirectPrior(), batch, temperature=0.0)
    got = generate_deep_phys_v3_autoregressive(model, batch, protein_poly=protein, rna_poly=rna)
    assert torch.equal(ref.protein_sequence, got.protein_sequence)
    assert torch.equal(ref.rna_sequence, got.rna_sequence)

    # Perturb weights away from zero and verify changing hidden design targets has ZERO effect!
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    out1 = generate_deep_phys_v3_autoregressive(model, batch, protein_poly=protein, rna_poly=rna)
    batch_mut = dict(batch)
    batch_mut["protein_target"] = torch.tensor([3, 19, 12, 14])  # Mutate ONLY designed targets!
    batch_mut["rna_target"] = torch.tensor([2, 3, 1])
    out2 = generate_deep_phys_v3_autoregressive(model, batch_mut, protein_poly=protein, rna_poly=rna)
    assert torch.equal(out1.protein_sequence, out2.protein_sequence)
    assert torch.equal(out1.rna_sequence, out2.rna_sequence)
    assert torch.equal(out1.protein_step_logits[p_des], out2.protein_step_logits[p_des])
    assert torch.equal(out1.rna_step_logits[r_des], out2.rna_step_logits[r_des])
