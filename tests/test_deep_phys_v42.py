"""Unit tests for DeepPhys v4.2 (Rank-Causal WC Featurization, Soft Safe Gate, Leakage & SE(3))."""
from __future__ import annotations

import copy
from types import SimpleNamespace
import torch

from prmpnn_benchmark.deep_phys_v42 import (
    DeepPhysV42Adapter,
    R_PHYS_V42_DIM,
    compute_causal_wc_wobble_compat_selfrank_v42,
    compute_rna_base_contact_gate_v42,
    compute_rna_v42_candidate_physics,
    generate_deep_phys_v42_autoregressive,
)
from prmpnn_benchmark.geometry import rigid_transform
from prmpnn_benchmark.inference import generate_autoregressive
from tests.test_deep_phys_adapter import _DirectPrior, _make_mock_wrapper, _rich_synthetic_complex
from tests.test_deep_phys_v2 import _dummy_lib_v2
from tests.test_deep_phys_v4 import _rotate_atom_dicts, _synthetic_full_atoms


def _hairpin():
    _, rna_base = _rich_synthetic_complex()
    coords = torch.zeros((6, 16, 3))
    mask = torch.zeros((6, 16), dtype=torch.bool)
    for k in range(3):
        coords[k] = rna_base["coords"][k]
        mask[k] = rna_base["atom_mask"][k].bool()
    for k in range(3):
        m_idx = 5 - k
        c_src = rna_base["coords"][k].clone()
        c_mirror = c_src.clone()
        c_mirror[:, 0] = 5.2 - c_src[:, 0]
        coords[m_idx] = c_mirror
        mask[m_idx] = rna_base["atom_mask"][k].bool()
    return {"coords": coords, "atom_mask": mask}


def test_selfrank_wc_strict_causality_v42():
    """Self-rank featurization: partner decoded LATER (higher rank) must contribute NOTHING."""
    hairpin = _hairpin()
    ranks = torch.tensor([0, 1, 2, 3, 4, 5])
    # nt 5 (G) decodes AFTER nt 0 -> nt 0 must see zero WC signal even though tokens are visible in the tensor
    c1, conf1 = compute_causal_wc_wobble_compat_selfrank_v42(
        hairpin, rna_tokens=torch.tensor([0, 1, 2, 1, 2, 2]), rna_fixed=torch.zeros(6, dtype=torch.bool),
        rna_design=torch.ones(6, dtype=torch.bool), rna_rank=ranks,
    )
    assert torch.equal(c1[0], torch.zeros(4))
    assert float(conf1[0]) == 0.0
    # nt 0 (A) decodes BEFORE nt 5 -> nt 5 DOES see partner A(0) -> prefers U(3)
    assert float(conf1[5]) > 0.05
    assert c1[5, 3] > c1[5, 0]
    assert c1[5, 3] > 0.0

    # Mutating the FUTURE partner token must not change anything (strict non-leakage)
    c2, _ = compute_causal_wc_wobble_compat_selfrank_v42(
        hairpin, rna_tokens=torch.tensor([0, 1, 2, 1, 2, 0]), rna_fixed=torch.zeros(6, dtype=torch.bool),
        rna_design=torch.ones(6, dtype=torch.bool), rna_rank=ranks,
    )
    assert torch.equal(c1[0], c2[0])

    # FIXED partner contributes regardless of rank ordering
    # (all opposing-strand positions are G(2) so the assertion is independent of which
    #  of positions 3/4/5 is geometrically nearest to nt 0)
    c3, conf3 = compute_causal_wc_wobble_compat_selfrank_v42(
        hairpin, rna_tokens=torch.tensor([0, 1, 2, 2, 2, 2]), rna_fixed=torch.ones(6, dtype=torch.bool),
        rna_design=torch.zeros(6, dtype=torch.bool), rna_rank=torch.full((6,), -1),
    )
    assert float(conf3[0]) > 0.05  # nt 0 sees a fixed opposing G(2) -> prefers C(1) over U(3)
    assert c3[0, 1] > 0.0
    assert c3[0, 1] > c3[0, 3]


def test_selfrank_wc_corruption_calibrates_but_never_leaks_v42():
    hairpin = _hairpin()
    ranks = torch.tensor([0, 1, 2, 3, 4, 5])
    toks = torch.tensor([0, 1, 2, 1, 2, 2])
    gen = torch.Generator().manual_seed(7)
    c_clean, _ = compute_causal_wc_wobble_compat_selfrank_v42(
        hairpin, rna_tokens=toks, rna_fixed=torch.zeros(6, dtype=torch.bool),
        rna_design=torch.ones(6, dtype=torch.bool), rna_rank=ranks,
        corrupt_frac=0.0, rng=gen,
    )
    gen2 = torch.Generator().manual_seed(7)
    c_corr, _ = compute_causal_wc_wobble_compat_selfrank_v42(
        hairpin, rna_tokens=toks, rna_fixed=torch.zeros(6, dtype=torch.bool),
        rna_design=torch.ones(6, dtype=torch.bool), rna_rank=ranks,
        corrupt_frac=1.0, rng=gen2,
    )
    # With corrupt_frac=1.0 every active position's partner token is shifted by +1..+3 (never identical)
    assert not torch.equal(c_clean[5], c_corr[5])
    # Positions without legal partners stay exactly zero regardless of corruption
    assert torch.equal(c_corr[0], torch.zeros(4))
    # Full corruption preserves pair sign structure only through the matrix lookup: values remain bounded in [-1, 1]
    assert float(c_corr.abs().max()) <= 1.0 + 1e-6


def test_soft_safe_gate_no_hard_zero_but_exact_mode_keeps_hard_zero_v42():
    protein, rna = _rich_synthetic_complex()
    lib = _dummy_lib_v2()
    protein_far = copy.deepcopy(protein)
    protein_far["coords"] = protein["coords"] + torch.tensor([0.0, 0.0, 25.0])
    p_atoms_far, _ = _synthetic_full_atoms(protein_far, rna)

    # Exact mode: hard zero retained for distant (phosphate-irrelevant) base rings
    g_exact = compute_rna_base_contact_gate_v42(
        rna, protein_far, lib,
        protein_tokens=torch.tensor([14, 4, 11, 3]),
        protein_fixed=torch.ones(4, dtype=torch.bool),
        protein_design=torch.zeros(4, dtype=torch.bool),
        protein_full_atoms=p_atoms_far,
    )
    assert torch.all(g_exact == 0.0)

    # Safe mode: soft envelope -- far protein still tiny (numerically ~0) but never a hard discontinuity
    g_safe_far = compute_rna_base_contact_gate_v42(
        rna, protein_far, lib,
        protein_tokens=torch.tensor([14, 4, 11, 3]),
        protein_fixed=torch.ones(4, dtype=torch.bool),
        protein_design=torch.zeros(4, dtype=torch.bool),
        protein_full_atoms=None,
    )
    assert torch.all(g_safe_far < 1e-4)

    # Safe mode with CLOSE protein must give substantially nonzero gate (soft, not binary)
    g_safe_near = compute_rna_base_contact_gate_v42(
        rna, protein, lib,
        protein_tokens=torch.tensor([14, 4, 11, 3]),
        protein_fixed=torch.ones(4, dtype=torch.bool),
        protein_design=torch.zeros(4, dtype=torch.bool),
        protein_full_atoms=None,
    )
    assert torch.all(g_safe_near >= 0.0) and torch.all(g_safe_near <= 1.0)
    assert float(g_safe_near.max()) > 0.3


def test_v42_se3_leakage_and_zero_init_parity():
    protein, rna = _rich_synthetic_complex()
    lib = _dummy_lib_v2()
    p_atoms, r_atoms = _synthetic_full_atoms(protein, rna)

    q, _ = torch.linalg.qr(torch.randn(3, 3))
    if torch.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    t = torch.tensor([-3.3, 5.1, 2.7])
    p_rot = rigid_transform(protein, q, t)
    r_rot = rigid_transform(rna, q, t)
    pa_rot = _rotate_atom_dicts(p_atoms, q, t)

    p_struct = torch.randn(4, 20)
    p_fix = torch.tensor([True, True, False, False])
    p_des = torch.tensor([False, False, True, True])
    r_fix = torch.tensor([True, False, False])
    r_des = torch.tensor([False, True, True])
    p_tok = torch.tensor([14, 4, 11, 3])
    r_tok = torch.tensor([2, 0, 3])

    kw = dict(
        rna_tokens=r_tok, rna_fixed=r_fix, rna_design=r_des,
        rna_visible=torch.tensor([True, True, True]), rna_rank=torch.tensor([-1, 0, 2]),
        protein_tokens=p_tok, protein_fixed=p_fix, protein_design=p_des,
        protein_visible=torch.ones(4, dtype=torch.bool), protein_rank=torch.tensor([-1, -1, 1, 3]),
        protein_struct_logits=p_struct, protein_full_atoms=p_atoms,
    )
    f1, _, _, _, g1 = compute_rna_v42_candidate_physics(rna, protein, lib, **kw)
    f_rot, _, _, _, g_rot = compute_rna_v42_candidate_physics(r_rot, p_rot, lib, **{**kw, "protein_full_atoms": pa_rot})
    assert f1.shape == (3, 4, R_PHYS_V42_DIM)
    assert torch.allclose(f1, f_rot, atol=1e-4)
    assert torch.allclose(g1, g_rot, atol=1e-4)

    # Self-rank mode must also be SE(3) invariant
    f_sr, _, _, _, _ = compute_rna_v42_candidate_physics(rna, protein, lib, **kw, wc_mode="self_rank")
    f_sr_rot, _, _, _, _ = compute_rna_v42_candidate_physics(r_rot, p_rot, lib, **{**kw, "protein_full_atoms": pa_rot}, wc_mode="self_rank")
    assert torch.allclose(f_sr, f_sr_rot, atol=1e-4)

    # Corrupting designed positions must not change rank-0 RNA features
    p_corrupt = copy.deepcopy(p_atoms)
    for idx in (2, 3):
        p_corrupt[idx]["xyz"] = [[888.0, -777.0, 666.0] for _ in p_corrupt[idx]["xyz"]]
    f_cor, _, _, _, _ = compute_rna_v42_candidate_physics(
        rna, protein, lib,
        **{**kw, "rna_tokens": torch.tensor([2, 3, 1]), "protein_tokens": torch.tensor([14, 4, 19, 0]),
           "protein_full_atoms": p_corrupt},
    )
    assert torch.equal(f1[1], f_cor[1])

    pw, p_ctx = _make_mock_wrapper(vocab=20, n=4, hidden=16, seed=11)
    rw, r_ctx = _make_mock_wrapper(vocab=4, n=3, hidden=16, seed=19)
    model = DeepPhysV42Adapter(lib, hidden_dim=16)
    batch = {
        "protein_wrapper": pw, "rna_wrapper": rw,
        "protein_context": p_ctx, "rna_context": r_ctx,
        "protein_target": p_tok, "rna_target": r_tok,
        "protein_design": p_des, "rna_design": r_des,
        "protein_visible": p_fix, "rna_visible": r_fix,
        "protein_rank": torch.tensor([-1, -1, 1, 3]),
        "rna_rank": torch.tensor([-1, 0, 2]),
        "graph": SimpleNamespace(),
    }
    ref = generate_autoregressive(_DirectPrior(), batch, temperature=0.0)
    got = generate_deep_phys_v42_autoregressive(
        model, batch, protein_poly=protein, rna_poly=rna,
        protein_full_atoms=p_atoms, rna_full_atoms=r_atoms, allow_partner_full_atoms=True,
    )
    assert torch.equal(ref.protein_sequence, got.protein_sequence)
    assert torch.equal(ref.rna_sequence, got.rna_sequence)
