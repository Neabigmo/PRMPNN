"""Unit tests for DeepPhys v4.1 (Base-Contact Gate, Causal WC Pairing, Leakage & SE(3))."""
from __future__ import annotations

import copy
from types import SimpleNamespace
import torch

from prmpnn_benchmark.deep_phys_v41 import (
    DeepPhysV41Adapter,
    R_PHYS_V41_DIM,
    compute_causal_wc_wobble_compat_v41,
    compute_rna_base_contact_gate_v41,
    compute_rna_v41_candidate_physics,
    generate_deep_phys_v41_autoregressive,
)
from prmpnn_benchmark.geometry import rigid_transform
from prmpnn_benchmark.inference import generate_autoregressive
from tests.test_deep_phys_adapter import _DirectPrior, _make_mock_wrapper, _rich_synthetic_complex
from tests.test_deep_phys_v2 import _dummy_lib_v2
from tests.test_deep_phys_v4 import _rotate_atom_dicts, _synthetic_full_atoms


def test_phosphate_only_contact_gets_zero_base_gate_v41():
    """When protein sits >5.5 A from RNA base ring (pure phosphate contact), g_base == 0."""
    protein, rna = _rich_synthetic_complex()
    lib = _dummy_lib_v2()
    # Shift protein +25.0 A in Z away from RNA base ring so base distance > 5.5 A everywhere
    protein_far = copy.deepcopy(protein)
    protein_far["coords"] = protein["coords"] + torch.tensor([0.0, 0.0, 25.0])
    p_atoms_far, _ = _synthetic_full_atoms(protein_far, rna)

    g_far = compute_rna_base_contact_gate_v41(
        rna, protein_far, lib,
        protein_tokens=torch.tensor([14, 4, 11, 3]),
        protein_fixed=torch.ones(4, dtype=torch.bool),
        protein_design=torch.zeros(4, dtype=torch.bool),
        protein_full_atoms=p_atoms_far,
    )
    assert torch.all(g_far == 0.0)


def test_causal_wc_wobble_pairing_and_nonleakage_v41():
    """Opposing A-form base-pair partner must be strictly causal (rank[j*] < rank[j])."""
    _, rna_base = _rich_synthetic_complex()
    # Build 6-nt hairpin where nt 0 pairs antiparallel with nt 5 (~4.6 A base_zone separation)
    coords = torch.zeros((6, 16, 3))
    mask = torch.zeros((6, 16), dtype=torch.bool)
    for k in range(3):
        coords[k] = rna_base["coords"][k]
        mask[k] = rna_base["atom_mask"][k].bool()
    # Mirror strand at ~8.8 A C1'-C1' with antiparallel C1'->O4'/C2' so base_zones meet at ~4.0 A!
    for k in range(3):
        m_idx = 5 - k
        c_src = rna_base["coords"][k].clone()
        c_mirror = c_src.clone()
        c_mirror[:, 0] = 5.2 - c_src[:, 0]
        coords[m_idx] = c_mirror
        mask[m_idx] = rna_base["atom_mask"][k].bool()
    hairpin = {"coords": coords, "atom_mask": mask}

    # Case 1: nt 5 is FUTURE (rank 5 > rank 0) -> nt 0 must get ZERO WC signal!
    toks1 = torch.tensor([0, 1, 2, 1, 2, 2])  # nt 5 = G(2)
    toks2 = torch.tensor([0, 1, 2, 1, 2, 0])  # mutate future nt 5 -> A(0)!
    ranks = torch.tensor([0, 1, 2, 3, 4, 5])
    c1, _ = compute_causal_wc_wobble_compat_v41(
        hairpin, rna_tokens=toks1, rna_fixed=torch.zeros(6, dtype=torch.bool),
        rna_design=torch.ones(6, dtype=torch.bool), rna_visible=torch.ones(6, dtype=torch.bool),
        rna_rank=ranks,
    )
    c2, _ = compute_causal_wc_wobble_compat_v41(
        hairpin, rna_tokens=toks2, rna_fixed=torch.zeros(6, dtype=torch.bool),
        rna_design=torch.ones(6, dtype=torch.bool), rna_visible=torch.ones(6, dtype=torch.bool),
        rna_rank=ranks,
    )
    assert torch.equal(c1[0], torch.zeros(4))
    assert torch.equal(c1[0], c2[0])

    # Case 2: opposing stem strand (nt 0,1,2) WAS ALREADY DECODED as G(2) -> nt 5 prefers C(1) > U(3) > A(0)!
    toks_past = torch.tensor([2, 2, 2, 0, 0, 0])  # nt 0..2 = G(2)
    c_past, conf = compute_causal_wc_wobble_compat_v41(
        hairpin, rna_tokens=toks_past, rna_fixed=torch.zeros(6, dtype=torch.bool),
        rna_design=torch.ones(6, dtype=torch.bool), rna_visible=torch.ones(6, dtype=torch.bool),
        rna_rank=ranks,
    )
    assert float(conf[5]) > 0.05
    assert c_past[5, 1] > c_past[5, 3] > c_past[5, 0]


def test_v41_se3_leakage_and_zero_init_parity():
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

    f1, _, _, _, g1 = compute_rna_v41_candidate_physics(
        rna, protein, lib,
        rna_tokens=r_tok, rna_fixed=r_fix, rna_design=r_des,
        rna_visible=torch.tensor([True, True, True]), rna_rank=torch.tensor([-1, 0, 2]),
        protein_tokens=p_tok, protein_fixed=p_fix, protein_design=p_des,
        protein_visible=torch.ones(4, dtype=torch.bool), protein_rank=torch.tensor([-1, -1, 1, 3]),
        protein_struct_logits=p_struct, protein_full_atoms=p_atoms,
    )
    f_rot, _, _, _, g_rot = compute_rna_v41_candidate_physics(
        r_rot, p_rot, lib,
        rna_tokens=r_tok, rna_fixed=r_fix, rna_design=r_des,
        rna_visible=torch.tensor([True, True, True]), rna_rank=torch.tensor([-1, 0, 2]),
        protein_tokens=p_tok, protein_fixed=p_fix, protein_design=p_des,
        protein_visible=torch.ones(4, dtype=torch.bool), protein_rank=torch.tensor([-1, -1, 1, 3]),
        protein_struct_logits=p_struct, protein_full_atoms=pa_rot,
    )
    assert f1.shape == (3, 4, R_PHYS_V41_DIM)
    assert torch.allclose(f1, f_rot, atol=1e-4)
    assert torch.allclose(g1, g_rot, atol=1e-4)

    # Corrupting designed positions 2,3 of protein and 1,2 of RNA must not change rank-0 RNA features
    p_corrupt = copy.deepcopy(p_atoms)
    for idx in (2, 3):
        p_corrupt[idx]["xyz"] = [[888.0, -777.0, 666.0] for _ in p_corrupt[idx]["xyz"]]
    f_cor, _, _, _, _ = compute_rna_v41_candidate_physics(
        rna, protein, lib,
        rna_tokens=torch.tensor([2, 3, 1]), rna_fixed=r_fix, rna_design=r_des,
        rna_visible=torch.tensor([True, True, True]), rna_rank=torch.tensor([-1, 0, 2]),
        protein_tokens=torch.tensor([14, 4, 19, 0]), protein_fixed=p_fix, protein_design=p_des,
        protein_visible=torch.ones(4, dtype=torch.bool), protein_rank=torch.tensor([-1, -1, 1, 3]),
        protein_struct_logits=p_struct, protein_full_atoms=p_corrupt,
    )
    assert torch.equal(f1[1], f_cor[1])

    pw, p_ctx = _make_mock_wrapper(vocab=20, n=4, hidden=16, seed=11)
    rw, r_ctx = _make_mock_wrapper(vocab=4, n=3, hidden=16, seed=19)
    model = DeepPhysV41Adapter(lib, hidden_dim=16)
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
    got = generate_deep_phys_v41_autoregressive(
        model, batch, protein_poly=protein, rna_poly=rna,
        protein_full_atoms=p_atoms, rna_full_atoms=r_atoms, allow_partner_full_atoms=True,
    )
    assert torch.equal(ref.protein_sequence, got.protein_sequence)
    assert torch.equal(ref.rna_sequence, got.rna_sequence)
