"""Strict unit tests for DeepPhys v4 (Leakage Invariance, SE(3), Causality, Parity)."""
from __future__ import annotations

import copy
from types import SimpleNamespace
import torch

from prmpnn_benchmark.deep_phys_v4 import (
    DeepPhysV4Adapter,
    P_ENV_V4_DIM,
    P_PHYS_V4_DIM,
    R_ENV_V4_DIM,
    R_PHYS_V4_DIM,
    compute_protein_v4_candidate_physics,
    compute_rna_v4_candidate_physics,
    encode_protein_v4_env,
    encode_rna_v4_env,
    generate_deep_phys_v4_autoregressive,
)
from prmpnn_benchmark.geometry import rigid_transform
from prmpnn_benchmark.inference import generate_autoregressive
from tests.test_deep_phys_adapter import _DirectPrior, _make_mock_wrapper, _rich_synthetic_complex
from tests.test_deep_phys_v2 import _dummy_lib_v2


def _synthetic_full_atoms(protein: dict, rna: dict) -> tuple[list[dict], list[dict]]:
    pc = protein["coords"]
    p_atoms = [
        {
            "names": ["N", "CA", "C", "O", "CB", "CG", "CD", "NE", "CZ", "NH1", "NH2"],
            "xyz": [
                pc[0, 0].tolist(), pc[0, 1].tolist(), pc[0, 2].tolist(), pc[0, 3].tolist(),
                (pc[0, 1] + torch.tensor([0.5, 1.2, 0.3])).tolist(),
                (pc[0, 1] + torch.tensor([0.8, 2.2, 0.5])).tolist(),
                (pc[0, 1] + torch.tensor([1.0, 3.1, 0.6])).tolist(),
                (pc[0, 1] + torch.tensor([1.2, 4.0, 0.8])).tolist(),
                (pc[0, 1] + torch.tensor([1.4, 4.9, 1.0])).tolist(),
                (pc[0, 1] + torch.tensor([1.9, 5.6, 1.2])).tolist(),
                (pc[0, 1] + torch.tensor([0.9, 5.5, 1.3])).tolist(),
            ],
        },
        {
            "names": ["N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ"],
            "xyz": [
                pc[1, 0].tolist(), pc[1, 1].tolist(), pc[1, 2].tolist(), pc[1, 3].tolist(),
                (pc[1, 1] + torch.tensor([0.2, 1.4, -0.2])).tolist(),
                (pc[1, 1] + torch.tensor([0.4, 2.6, -0.3])).tolist(),
                (pc[1, 1] + torch.tensor([1.5, 3.2, -0.3])).tolist(),
                (pc[1, 1] + torch.tensor([-0.7, 3.3, -0.3])).tolist(),
                (pc[1, 1] + torch.tensor([1.5, 4.5, -0.3])).tolist(),
                (pc[1, 1] + torch.tensor([-0.7, 4.6, -0.3])).tolist(),
                (pc[1, 1] + torch.tensor([0.4, 5.2, -0.3])).tolist(),
            ],
        },
        {
            "names": ["N", "CA", "C", "O", "CB", "CG", "OD1", "ND2"],
            "xyz": [
                pc[2, 0].tolist(), pc[2, 1].tolist(), pc[2, 2].tolist(), pc[2, 3].tolist(),
                (pc[2, 1] + torch.tensor([-0.3, 1.3, 0.4])).tolist(),
                (pc[2, 1] + torch.tensor([-0.5, 2.5, 0.7])).tolist(),
                (pc[2, 1] + torch.tensor([-1.5, 3.0, 0.9])).tolist(),
                (pc[2, 1] + torch.tensor([0.5, 3.2, 0.8])).tolist(),
            ],
        },
        {
            "names": ["N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "OE2"],
            "xyz": [
                pc[3, 0].tolist(), pc[3, 1].tolist(), pc[3, 2].tolist(), pc[3, 3].tolist(),
                (pc[3, 1] + torch.tensor([0.1, 1.2, 0.8])).tolist(),
                (pc[3, 1] + torch.tensor([0.2, 2.3, 1.4])).tolist(),
                (pc[3, 1] + torch.tensor([0.3, 3.4, 2.0])).tolist(),
                (pc[3, 1] + torch.tensor([1.2, 4.1, 2.2])).tolist(),
                (pc[3, 1] + torch.tensor([-0.6, 4.0, 2.3])).tolist(),
            ],
        },
    ]
    rc = rna["coords"]
    r_atoms = []
    for j in range(3):
        c1 = rc[j, 15]
        r_atoms.append({
            "names": ["P", "OP1", "OP2", "C1'", "O4'", "C2'", "O2'", "N9", "C8", "N7", "C5", "C6", "O6", "N1", "C2", "N2", "N3", "C4"],
            "xyz": [
                rc[j, 6].tolist(), rc[j, 4].tolist(), rc[j, 5].tolist(),
                rc[j, 15].tolist(), rc[j, 10].tolist(), rc[j, 13].tolist(), rc[j, 14].tolist(),
                (c1 + torch.tensor([1.4, 0.2, 0.0])).tolist(),
                (c1 + torch.tensor([2.2, 1.2, 0.0])).tolist(),
                (c1 + torch.tensor([3.4, 0.9, 0.0])).tolist(),
                (c1 + torch.tensor([3.3, -0.4, 0.0])).tolist(),
                (c1 + torch.tensor([4.3, -1.3, 0.0])).tolist(),
                (c1 + torch.tensor([5.5, -1.1, 0.0])).tolist(),
                (c1 + torch.tensor([3.8, -2.6, 0.0])).tolist(),
                (c1 + torch.tensor([2.5, -2.9, 0.0])).tolist(),
                (c1 + torch.tensor([2.2, -4.1, 0.0])).tolist(),
                (c1 + torch.tensor([1.6, -2.0, 0.0])).tolist(),
                (c1 + torch.tensor([2.1, -0.7, 0.0])).tolist(),
            ],
        })
    return p_atoms, r_atoms


def _rotate_atom_dicts(atom_dicts: list[dict], q: torch.Tensor, t: torch.Tensor) -> list[dict]:
    out = []
    for d in atom_dicts:
        xyz = torch.tensor(d["xyz"], dtype=torch.float32) @ q.T + t[None, :]
        out.append({"names": list(d["names"]), "xyz": xyz.tolist()})
    return out


def test_design_site_atom_corruption_invariance_v4():
    """Corrupting or deleting heavy atoms at designed positions must have ZERO effect."""
    protein, rna = _rich_synthetic_complex()
    lib = _dummy_lib_v2()
    p_atoms, r_atoms = _synthetic_full_atoms(protein, rna)
    p_struct = torch.randn(4, 20)

    # Protein pos 0,1 fixed; pos 2,3 designed! RNA pos 0 fixed; pos 1,2 designed!
    p_fixed = torch.tensor([True, True, False, False])
    p_design = torch.tensor([False, False, True, True])
    r_fixed = torch.tensor([True, False, False])
    r_design = torch.tensor([False, True, True])
    p_tok = torch.tensor([14, 4, 11, 3])  # R, F, N, E
    r_tok = torch.tensor([2, 0, 3])       # G, A, U

    p_corrupt = copy.deepcopy(p_atoms)
    for idx in (2, 3):  # designed protein positions!
        p_corrupt[idx]["xyz"] = [[999.0, -888.0, 777.0] for _ in p_corrupt[idx]["xyz"]]
    r_corrupt = copy.deepcopy(r_atoms)
    for idx in (1, 2):  # designed RNA positions!
        r_corrupt[idx]["xyz"] = [[-555.0, 444.0, -333.0] for _ in r_corrupt[idx]["xyz"]]

    re1, _ = encode_rna_v4_env(
        rna, protein, protein_fixed=p_fixed, protein_design=p_design,
        protein_tokens=p_tok, protein_struct_logits=p_struct, protein_full_atoms=p_atoms,
    )
    re2, _ = encode_rna_v4_env(
        rna, protein, protein_fixed=p_fixed, protein_design=p_design,
        protein_tokens=torch.tensor([14, 4, 18, 0]), protein_struct_logits=p_struct,
        protein_full_atoms=p_corrupt,
    )
    assert re1.shape == (3, R_ENV_V4_DIM)
    assert torch.equal(re1, re2)

    pe1, _ = encode_protein_v4_env(
        protein, rna, lib, protein_fixed=p_fixed, rna_fixed=r_fixed, rna_design=r_design,
        protein_tokens=p_tok, rna_tokens=r_tok, rna_full_atoms=r_atoms,
    )
    pe2, _ = encode_protein_v4_env(
        protein, rna, lib, protein_fixed=p_fixed, rna_fixed=r_fixed, rna_design=r_design,
        protein_tokens=p_tok, rna_tokens=torch.tensor([2, 3, 1]), rna_full_atoms=r_corrupt,
    )
    assert pe1.shape == (4, P_ENV_V4_DIM)
    assert torch.equal(pe1, pe2)

    rf1, _, _, _ = compute_rna_v4_candidate_physics(
        rna, protein, lib, rna_rank=torch.tensor([-1, 0, 2]),
        protein_tokens=p_tok, protein_fixed=p_fixed, protein_design=p_design,
        protein_visible=torch.tensor([True, True, True, True]),
        protein_rank=torch.tensor([-1, -1, 1, 3]),
        protein_struct_logits=p_struct, protein_full_atoms=p_atoms,
    )
    rf2, _, _, _ = compute_rna_v4_candidate_physics(
        rna, protein, lib, rna_rank=torch.tensor([-1, 0, 2]),
        protein_tokens=torch.tensor([14, 4, 19, 8]),  # mutate future ranks 1 & 3 + corrupt atoms!
        protein_fixed=p_fixed, protein_design=p_design,
        protein_visible=torch.tensor([True, True, True, True]),
        protein_rank=torch.tensor([-1, -1, 1, 3]),
        protein_struct_logits=p_struct, protein_full_atoms=p_corrupt,
    )
    assert rf1.shape == (3, 4, R_PHYS_V4_DIM)
    assert torch.equal(rf1[1], rf2[1])  # rank 0 cannot see rank 1 or 3 or designed sidechains!


def test_v4_se3_invariance_and_zero_init_parity():
    protein, rna = _rich_synthetic_complex()
    lib = _dummy_lib_v2()
    p_atoms, r_atoms = _synthetic_full_atoms(protein, rna)

    q, _ = torch.linalg.qr(torch.randn(3, 3))
    if torch.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    t = torch.tensor([6.5, -3.1, 4.8])
    p_rot = rigid_transform(protein, q, t)
    r_rot = rigid_transform(rna, q, t)
    pa_rot = _rotate_atom_dicts(p_atoms, q, t)
    ra_rot = _rotate_atom_dicts(r_atoms, q, t)

    p_struct = torch.randn(4, 20)
    p_fix_all = torch.ones(4, dtype=torch.bool)
    p_des_none = torch.zeros(4, dtype=torch.bool)
    r_des_all = torch.ones(3, dtype=torch.bool)
    p_tok = torch.tensor([14, 4, 11, 3])
    r_tok = torch.tensor([2, 0, 3])

    re1, _ = encode_rna_v4_env(
        rna, protein, protein_fixed=p_fix_all, protein_design=p_des_none,
        protein_tokens=p_tok, protein_struct_logits=p_struct, protein_full_atoms=p_atoms,
    )
    re2, _ = encode_rna_v4_env(
        r_rot, p_rot, protein_fixed=p_fix_all, protein_design=p_des_none,
        protein_tokens=p_tok, protein_struct_logits=p_struct, protein_full_atoms=pa_rot,
    )
    assert torch.allclose(re1, re2, atol=1e-4)

    rf1, _, _, _ = compute_rna_v4_candidate_physics(
        rna, protein, lib, rna_rank=torch.tensor([0, 1, 2]),
        protein_tokens=p_tok, protein_fixed=p_fix_all, protein_design=p_des_none,
        protein_visible=p_fix_all, protein_rank=torch.full((4,), -1),
        protein_struct_logits=p_struct, protein_full_atoms=p_atoms,
    )
    rf2, _, _, _ = compute_rna_v4_candidate_physics(
        r_rot, p_rot, lib, rna_rank=torch.tensor([0, 1, 2]),
        protein_tokens=p_tok, protein_fixed=p_fix_all, protein_design=p_des_none,
        protein_visible=p_fix_all, protein_rank=torch.full((4,), -1),
        protein_struct_logits=p_struct, protein_full_atoms=pa_rot,
    )
    assert torch.allclose(rf1, rf2, atol=1e-4)

    pf1, _, _, _ = compute_protein_v4_candidate_physics(
        protein, rna, lib, protein_rank=torch.tensor([0, 1, 2, 3]),
        rna_tokens=r_tok, rna_fixed=torch.ones(3, dtype=torch.bool),
        rna_design=torch.zeros(3, dtype=torch.bool),
        rna_visible=torch.ones(3, dtype=torch.bool),
        rna_rank=torch.full((3,), -1), rna_full_atoms=r_atoms,
    )
    pf2, _, _, _ = compute_protein_v4_candidate_physics(
        p_rot, r_rot, lib, protein_rank=torch.tensor([0, 1, 2, 3]),
        rna_tokens=r_tok, rna_fixed=torch.ones(3, dtype=torch.bool),
        rna_design=torch.zeros(3, dtype=torch.bool),
        rna_visible=torch.ones(3, dtype=torch.bool),
        rna_rank=torch.full((3,), -1), rna_full_atoms=ra_rot,
    )
    assert pf1.shape == (4, 20, P_PHYS_V4_DIM)
    assert torch.allclose(pf1, pf2, atol=1e-4)

    # Zero-init parity check in both full-atom and safe_only modes
    pw, p_ctx = _make_mock_wrapper(vocab=20, n=4, hidden=16, seed=11)
    rw, r_ctx = _make_mock_wrapper(vocab=4, n=3, hidden=16, seed=19)
    model = DeepPhysV4Adapter(lib, hidden_dim=16)
    batch = {
        "protein_wrapper": pw, "rna_wrapper": rw,
        "protein_context": p_ctx, "rna_context": r_ctx,
        "protein_target": p_tok, "rna_target": r_tok,
        "protein_design": torch.tensor([False, False, True, True]),
        "rna_design": r_des_all,
        "protein_visible": torch.tensor([True, True, False, False]),
        "rna_visible": torch.zeros(3, dtype=torch.bool),
        "protein_rank": torch.tensor([-1, -1, 1, 3]),
        "rna_rank": torch.tensor([0, 2, 4]),
        "graph": SimpleNamespace(),
    }
    ref = generate_autoregressive(_DirectPrior(), batch, temperature=0.0)
    got_full = generate_deep_phys_v4_autoregressive(
        model, batch, protein_poly=protein, rna_poly=rna,
        protein_full_atoms=p_atoms, rna_full_atoms=r_atoms, allow_partner_full_atoms=True,
    )
    got_safe = generate_deep_phys_v4_autoregressive(
        model, batch, protein_poly=protein, rna_poly=rna,
        protein_full_atoms=p_atoms, rna_full_atoms=r_atoms, allow_partner_full_atoms=False,
    )
    assert torch.equal(ref.protein_sequence, got_full.protein_sequence)
    assert torch.equal(ref.rna_sequence, got_full.rna_sequence)
    assert torch.equal(ref.rna_sequence, got_safe.rna_sequence)
