"""PRMPNN DeepPhys v4: Task-Aware Full-Atom Directional Readout + Safe Cone Field.

Implements full support for BOTH benchmark fairness tiers with ONE unified model
and ZERO leakage of designed residues' native sidechain/base coordinates:

1. **Hard Zero-Leakage Invariant (Protocol D3 §1 & §7)**:
   ``legal_fixed = partner_fixed & (~partner_design)``.
   Native heavy atoms from ``partner_full_atoms`` are ONLY ever read at positions
   where ``design_mask == 0`` AND ``visible_mask == 1`` (and ``allow_partner_full_atoms=True``).
   Designed positions (``design_mask == 1``) NEVER expose native sidechain or base
   heavy atoms in edge construction, environment encoding, or candidate scoring.

2. **Sub-Angstrom (0.48 A) Directional Full-Atom Recognition for Fixed Partners
   (DeepPBS / LigandMPNN / Seeman-Rosenberg physics)**:
   - Exact covalent polar vectors ``u_sc = normalize(x_polar - x_parent)`` on all
     fixed protein H-bond donors/acceptors (Arg, Lys, Asn, Gln, Asp, Glu, Ser,
     Thr, Tyr, His, Trp, Cys, Met);
   - Exact planar aromatic & guanidinium normals ``(c_plane, n_plane)`` on fixed
     Phe, Tyr, Trp, His, and Arg;
   - Exact candidate RNA base ring normals ``n_base`` and outward heteroatom
     edge vectors ``v_edge = normalize(x_atom - c_ring)``;
   - Bidentate multi-prong H-bond synergy (e.g. Arg==G(O6,N7), Glu==G(N1,N2),
     Asn/Gln==A(N6,N7)), polar D-D / A-A clash sieve, buried unsatisfied polar
     penalty against aliphatic walls, parallel pi-pi & cation-pi face stacking,
     and 2.58 A heavy-atom steric pocket sieve.

3. **Seamless Safe-Only / Joint Fallback (NA-MPNN / Tier-A physics)**:
   Simultaneously computes exact safe mainchain H-bonds, sugar-phosphate fields,
   decoded-RNA rigid base geometry, and rotamer-free ``CA->CB*`` Launch-Cone
   channels, conditioned on per-site ``exact_partner_frac`` and ``stem_exposure``.
"""
from __future__ import annotations

import math
from typing import Any, Mapping

import torch
from torch import nn
import torch.nn.functional as F

from .chemistry import PROTEIN_ALPHABET
from .deep_phys_v3 import (
    LatentEnvAdapterV3,
    compute_causal_candidate_physics_v3,
    encode_interface_env_v3,
)
from .inference import GenerationResult
from .physical_field import (
    PROTEIN_BACKBONE_NAMES,
    RNA_ALPHABET,
    RNA_SAFE_NAMES,
    _group_field_features,
    protein_backbone_frames,
    rna_sugar_frames,
    virtual_cb,
)
from .physical_field_v2 import (
    ConformerLibraryV2,
    compute_rna_stem_pairing_exposure,
    protein_atom_physics_v2,
    rna_atom_physics_v2,
)
from .rna_cone_field import (
    compute_rna_cone_candidate_physics,
    encode_rna_cone_env,
)

P_ENV_V4_DIM = 60
R_ENV_V4_DIM = 68
P_PHYS_V4_DIM = 20
R_PHYS_V4_DIM = 24

_PROT_POLAR_PARENT: dict[tuple[str, str], str] = {
    ("R", "NE"): "CD", ("R", "NH1"): "CZ", ("R", "NH2"): "CZ",
    ("K", "NZ"): "CE",
    ("H", "ND1"): "CG", ("H", "NE2"): "CE1",
    ("D", "OD1"): "CG", ("D", "OD2"): "CG",
    ("E", "OE1"): "CD", ("E", "OE2"): "CD",
    ("N", "OD1"): "CG", ("N", "ND2"): "CG",
    ("Q", "OE1"): "CD", ("Q", "NE2"): "CD",
    ("S", "OG"): "CB", ("T", "OG1"): "CB",
    ("C", "SG"): "CB", ("M", "SD"): "CG",
    ("Y", "OH"): "CZ", ("W", "NE1"): "CD1",
}

_AROM_RING_ATOMS: dict[str, tuple[str, ...]] = {
    "F": ("CG", "CD1", "CD2", "CE1", "CE2", "CZ"),
    "Y": ("CG", "CD1", "CD2", "CE1", "CE2", "CZ"),
    "H": ("CG", "ND1", "CD2", "CE1", "NE2"),
    "W": ("CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"),
}


def extract_fixed_protein_atomic_field_v4(
    protein_poly: Mapping[str, torch.Tensor],
    protein_tokens: torch.Tensor,
    protein_fixed: torch.Tensor,
    protein_design: torch.Tensor,
    protein_full_atoms: list[dict] | None,
) -> dict[str, torch.Tensor]:
    """Extract strictly legal fixed-protein crystal sidechain atoms, bond vectors & planes."""
    device = protein_poly["coords"].device
    dtype = protein_poly["coords"].dtype
    empty = {
        "sc_xyz": torch.zeros((0, 3), device=device, dtype=dtype),
        "sc_props": torch.zeros((0, 5), device=device, dtype=dtype),
        "sc_uvec": torch.zeros((0, 3), device=device, dtype=dtype),
        "sc_owner": torch.zeros((0,), device=device, dtype=torch.long),
        "pl_xyz": torch.zeros((0, 3), device=device, dtype=dtype),
        "pl_norm": torch.zeros((0, 3), device=device, dtype=dtype),
        "pl_type": torch.zeros((0, 2), device=device, dtype=dtype),
    }
    if protein_full_atoms is None or len(protein_poly["coords"]) == 0:
        return empty

    legal_fixed = protein_fixed.bool() & (~protein_design.bool())
    if not legal_fixed.any():
        return empty

    ca_all = protein_poly["coords"][:, 1]
    tok_cpu = protein_tokens.detach().cpu().tolist()
    legal_indices = torch.where(legal_fixed)[0].detach().cpu().tolist()

    xyz_list, prop_list, uvec_list, own_list = [], [], [], []
    pl_xyz_l, pl_nrm_l, pl_typ_l = [], [], []

    for idx in legal_indices:
        if idx >= len(protein_full_atoms):
            continue
        tok = int(tok_cpu[idx])
        if not (0 <= tok < 20):
            continue
        aa = PROTEIN_ALPHABET[tok]
        res = protein_full_atoms[idx]
        lut = {
            nm: torch.as_tensor(xyz, device=device, dtype=dtype)
            for nm, xyz in zip(res["names"], res["xyz"])
        }
        ca_pt = lut.get("CA", ca_all[idx])

        for nm in res["names"]:
            if nm in PROTEIN_BACKBONE_NAMES or nm.startswith("OXT"):
                continue
            pt = lut[nm]
            prop = protein_atom_physics_v2(aa, nm)
            parent_nm = _PROT_POLAR_PARENT.get((aa, nm))
            ref_pt = lut.get(parent_nm, ca_pt) if parent_nm is not None else ca_pt
            dv = pt - ref_pt
            dn = torch.linalg.vector_norm(dv).clamp_min(1e-5)
            xyz_list.append(pt)
            prop_list.append(pt.new_tensor(prop))
            uvec_list.append(dv / dn)
            own_list.append(idx)

        if aa in _AROM_RING_ATOMS:
            r_names = _AROM_RING_ATOMS[aa]
            if all(rn in lut for rn in r_names[:3]):
                present = [lut[rn] for rn in r_names if rn in lut]
                c_pl = torch.stack(present, 0).mean(0)
                n_raw = torch.linalg.cross(lut[r_names[1]] - lut[r_names[0]], lut[r_names[2]] - lut[r_names[0]])
                nn_len = torch.linalg.vector_norm(n_raw)
                if float(nn_len) > 1e-4:
                    pl_xyz_l.append(c_pl)
                    pl_nrm_l.append(n_raw / nn_len)
                    pl_typ_l.append(c_pl.new_tensor((1.0, 0.0)))
        elif aa == "R" and all(rn in lut for rn in ("CZ", "NH1", "NH2")):
            c_pl = lut["CZ"]
            n_raw = torch.linalg.cross(lut["NH1"] - c_pl, lut["NH2"] - c_pl)
            nn_len = torch.linalg.vector_norm(n_raw)
            if float(nn_len) > 1e-4:
                pl_xyz_l.append(c_pl)
                pl_nrm_l.append(n_raw / nn_len)
                pl_typ_l.append(c_pl.new_tensor((0.4, 1.0)))

    if not xyz_list:
        return empty

    out = dict(empty)
    out["sc_xyz"] = torch.stack(xyz_list, 0)
    out["sc_props"] = torch.stack(prop_list, 0)
    out["sc_uvec"] = torch.stack(uvec_list, 0)
    out["sc_owner"] = torch.tensor(own_list, device=device, dtype=torch.long)
    if pl_xyz_l:
        out["pl_xyz"] = torch.stack(pl_xyz_l, 0)
        out["pl_norm"] = torch.stack(pl_nrm_l, 0)
        out["pl_type"] = torch.stack(pl_typ_l, 0)
    return out


def extract_fixed_rna_atomic_field_v4(
    rna_poly: Mapping[str, torch.Tensor],
    rna_tokens: torch.Tensor,
    rna_fixed: torch.Tensor,
    rna_design: torch.Tensor,
    rna_full_atoms: list[dict] | None,
) -> dict[str, torch.Tensor]:
    """Extract strictly legal fixed-RNA crystal base heavy atoms, outward vectors & planes."""
    device = rna_poly["coords"].device
    dtype = rna_poly["coords"].dtype
    empty = {
        "bs_xyz": torch.zeros((0, 3), device=device, dtype=dtype),
        "bs_props": torch.zeros((0, 5), device=device, dtype=dtype),
        "bs_uvec": torch.zeros((0, 3), device=device, dtype=dtype),
        "bs_owner": torch.zeros((0,), device=device, dtype=torch.long),
        "pl_xyz": torch.zeros((0, 3), device=device, dtype=dtype),
        "pl_norm": torch.zeros((0, 3), device=device, dtype=dtype),
    }
    if rna_full_atoms is None or len(rna_poly["coords"]) == 0:
        return empty

    legal_fixed = rna_fixed.bool() & (~rna_design.bool())
    if not legal_fixed.any():
        return empty

    tok_cpu = rna_tokens.detach().cpu().tolist()
    legal_indices = torch.where(legal_fixed)[0].detach().cpu().tolist()

    xyz_list, prop_list, uvec_list, own_list = [], [], [], []
    pl_xyz_l, pl_nrm_l = [], []

    for idx in legal_indices:
        if idx >= len(rna_full_atoms):
            continue
        tok = int(tok_cpu[idx])
        if not (0 <= tok < 4):
            continue
        base = RNA_ALPHABET[tok]
        res = rna_full_atoms[idx]
        lut = {
            nm: torch.as_tensor(xyz, device=device, dtype=dtype)
            for nm, xyz in zip(res["names"], res["xyz"])
        }
        b_names = [nm for nm in res["names"] if nm not in RNA_SAFE_NAMES and nm != "OP3"]
        if len(b_names) < 3:
            continue
        b_pts = torch.stack([lut[nm] for nm in b_names], 0)
        c_ring = b_pts.mean(0)

        # Plane normal from non-collinear ring atoms
        v1 = b_pts[1] - c_ring
        n_best = torch.zeros(3, device=device, dtype=dtype)
        best_len = 0.0
        for k in range(2, min(len(b_pts), 6)):
            cr = torch.linalg.cross(v1, b_pts[k] - c_ring)
            cl = float(torch.linalg.vector_norm(cr))
            if cl > best_len:
                best_len = cl
                n_best = cr / max(cl, 1e-5)
        if best_len > 1e-4:
            pl_xyz_l.append(c_ring)
            pl_nrm_l.append(n_best)

        for nm in b_names:
            pt = lut[nm]
            prop = rna_atom_physics_v2(base, nm)
            dv = pt - c_ring
            dn = torch.linalg.vector_norm(dv).clamp_min(1e-5)
            xyz_list.append(pt)
            prop_list.append(pt.new_tensor(prop))
            uvec_list.append(dv / dn)
            own_list.append(idx)

    if not xyz_list:
        return empty

    out = dict(empty)
    out["bs_xyz"] = torch.stack(xyz_list, 0)
    out["bs_props"] = torch.stack(prop_list, 0)
    out["bs_uvec"] = torch.stack(uvec_list, 0)
    out["bs_owner"] = torch.tensor(own_list, device=device, dtype=torch.long)
    if pl_xyz_l:
        out["pl_xyz"] = torch.stack(pl_xyz_l, 0)
        out["pl_norm"] = torch.stack(pl_nrm_l, 0)
    return out


def _candidate_base_local_normals(lib: ConformerLibraryV2) -> torch.Tensor:
    """Compute [4, M_r, 3] unit ring normals in local sugar frame from ConformerLibraryV2."""
    rc = lib.r_coords  # [4, M, S, 3]
    rm = lib.r_mask    # [4, S]
    v_cnt, m_cnt, s_cnt, _ = rc.shape
    normals = torch.zeros((v_cnt, m_cnt, 3), device=rc.device, dtype=rc.dtype)
    for b in range(v_cnt):
        valid = torch.where(rm[b])[0]
        if len(valid) < 3:
            normals[b, :, 2] = 1.0
            continue
        pts = rc[b, :, valid, :]  # [M, S_v, 3]
        ctr = pts.mean(dim=1, keepdim=True)
        centered = pts - ctr
        # Smallest singular vector of [M, S_v, 3] is exact plane normal!
        _, _, vh = torch.linalg.svd(centered, full_matrices=False)
        normals[b] = vh[:, -1, :]
    return normals


def encode_rna_v4_env(
    rna: Mapping[str, torch.Tensor],
    protein: Mapping[str, torch.Tensor],
    *,
    protein_fixed: torch.Tensor,
    protein_design: torch.Tensor,
    protein_tokens: torch.Tensor,
    protein_struct_logits: torch.Tensor,
    protein_full_atoms: list[dict] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute [N_r, 68] SE(3)-invariant environment (56 safe/cone + 12 crystal full-atom)."""
    base_env, base_ev = encode_rna_cone_env(
        rna, protein,
        protein_fixed=protein_fixed, protein_tokens=protein_tokens,
        protein_struct_logits=protein_struct_logits,
    )
    n_r = len(rna["coords"])
    device = rna["coords"].device
    dtype = rna["coords"].dtype
    extra = torch.zeros((n_r, 12), device=device, dtype=dtype)
    if n_r == 0 or len(protein["coords"]) == 0:
        return torch.cat([base_env, extra], dim=-1), base_ev

    rich_p = extract_fixed_protein_atomic_field_v4(
        protein, protein_tokens, protein_fixed, protein_design, protein_full_atoms
    )
    if len(rich_p["sc_xyz"]) == 0:
        return torch.cat([base_env, extra], dim=-1), base_ev

    r_origin, r_frame, r_ok = rna_sugar_frames(rna)
    e1, e2 = r_frame[:, :, 0], r_frame[:, :, 1]
    probe_wc = r_origin + 3.6 * e1 - 0.1 * e2
    probe_hg = r_origin + 2.8 * e1 + 1.8 * e2
    probe_mn = r_origin + 1.8 * e1 - 1.7 * e2
    probe_st = r_origin + 2.4 * e1

    sc_x, sc_p = rich_p["sc_xyz"], rich_p["sc_props"]  # fq, eq, D, A, Ar
    d_st = torch.cdist(probe_st, sc_x)
    sc_near = (d_st.amin(dim=-1) <= 6.8) & r_ok
    has_ev = base_ev | sc_near

    # Per-edge exact crystal sidechain chemical potentials (WC, Hoogsteen, Minor): 3 x 3 + 3 = 12
    edge_feats = []
    pos_q = sc_p[:, 0].clamp(min=0.0)
    neg_q = (-sc_p[:, 0]).clamp(min=0.0)
    don_s = sc_p[:, 2]
    acc_s = sc_p[:, 3]
    for prb in (probe_wc, probe_hg, probe_mn):
        d = torch.cdist(prb, sc_x)
        k_hb = torch.exp(-((d - 3.0) / 0.85) ** 2) * (d <= 6.0).float()
        f_don = k_hb @ don_s
        f_acc = k_hb @ acc_s
        f_chg = (torch.exp(-d / 3.2) * (d <= 7.5).float()) @ (pos_q - neg_q)
        edge_feats.extend([f_don, f_acc, f_chg])

    # Steric & aromatic proximity around base center probe_st
    st_crowd = (d_st <= 3.6).float().sum(-1).log1p()
    if len(rich_p["pl_xyz"]) > 0:
        d_pl = torch.cdist(probe_st, rich_p["pl_xyz"])
        ar_prox = (torch.exp(-((d_pl - 3.6) / 0.85) ** 2) @ rich_p["pl_type"][:, 0])
        gp_prox = (torch.exp(-((d_pl - 3.7) / 0.90) ** 2) @ rich_p["pl_type"][:, 1])
    else:
        ar_prox = torch.zeros(n_r, device=device, dtype=dtype)
        gp_prox = torch.zeros(n_r, device=device, dtype=dtype)

    extra = torch.stack([*edge_feats, st_crowd, ar_prox, gp_prox], dim=-1) * has_ev[:, None].float()
    return torch.cat([base_env, extra], dim=-1), has_ev


def encode_protein_v4_env(
    protein: Mapping[str, torch.Tensor],
    rna: Mapping[str, torch.Tensor],
    lib: ConformerLibraryV2,
    *,
    protein_fixed: torch.Tensor,
    rna_fixed: torch.Tensor,
    rna_design: torch.Tensor,
    protein_tokens: torch.Tensor,
    rna_tokens: torch.Tensor,
    rna_full_atoms: list[dict] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute [N_p, 56] SE(3)-invariant environment (44 safe + 12 fixed-RNA crystal base)."""
    p_env_base, _, p_ev_base, _ = encode_interface_env_v3(
        protein, rna, lib,
        protein_fixed=protein_fixed, rna_fixed=rna_fixed,
        protein_tokens=protein_tokens, rna_tokens=rna_tokens,
    )
    n_p = len(protein["coords"])
    device = protein["coords"].device
    dtype = protein["coords"].dtype
    extra = torch.zeros((n_p, 12), device=device, dtype=dtype)
    if n_p == 0 or len(rna["coords"]) == 0:
        return torch.cat([p_env_base, extra], dim=-1), p_ev_base

    rich_r = extract_fixed_rna_atomic_field_v4(
        rna, rna_tokens, rna_fixed, rna_design, rna_full_atoms
    )
    if len(rich_r["bs_xyz"]) == 0:
        return torch.cat([p_env_base, extra], dim=-1), p_ev_base

    p_origin, p_frame, p_ok = protein_backbone_frames(protein)
    pcb, pcb_ok = virtual_cb(protein)
    p_probe = torch.where(pcb_ok[:, None], pcb, p_origin)
    bs_x, bs_p = rich_r["bs_xyz"], rich_r["bs_props"]

    d_pb = torch.cdist(p_probe, bs_x)
    has_ev = p_ev_base | ((d_pb.amin(-1) <= 7.5) & p_ok)
    don_pts = bs_x[bs_p[:, 2] > 0.5]
    acc_pts = bs_x[bs_p[:, 3] > 0.5]
    centers2 = torch.tensor([3.2, 4.8], device=device, dtype=dtype)
    f_don = _group_field_features(p_probe, p_frame, p_ok, don_pts, centers2)  # 5
    f_acc = _group_field_features(p_probe, p_frame, p_ok, acc_pts, centers2)  # 5 -> 10
    if len(rich_r["pl_xyz"]) > 0:
        d_pl = torch.cdist(p_probe, rich_r["pl_xyz"])
        pl_prox = torch.exp(-((d_pl - 3.8) / 1.0) ** 2).sum(-1)
    else:
        pl_prox = torch.zeros(n_p, device=device, dtype=dtype)
    exact_ind = (d_pb.amin(-1) <= 7.5).float()
    extra = torch.cat([f_don, f_acc, pl_prox[:, None], exact_ind[:, None]], dim=-1) * has_ev[:, None].float()
    return torch.cat([p_env_base, extra], dim=-1), has_ev


def compute_rna_v4_candidate_physics(
    rna: Mapping[str, torch.Tensor],
    protein: Mapping[str, torch.Tensor],
    lib: ConformerLibraryV2,
    *,
    rna_rank: torch.Tensor,
    protein_tokens: torch.Tensor,
    protein_fixed: torch.Tensor,
    protein_design: torch.Tensor,
    protein_visible: torch.Tensor,
    protein_rank: torch.Tensor,
    protein_struct_logits: torch.Tensor,
    protein_full_atoms: list[dict] | None = None,
    site_indices: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute [N_r, 4, 24] full-atom directional + safe cone candidate physics & exact_frac."""
    cone_feats, cone_ev, rho = compute_rna_cone_candidate_physics(
        rna, protein, lib,
        rna_rank=rna_rank, protein_tokens=protein_tokens,
        protein_fixed=protein_fixed, protein_design=protein_design,
        protein_visible=protein_visible, protein_rank=protein_rank,
        protein_struct_logits=protein_struct_logits, site_indices=site_indices,
    )
    n_r = len(rna["coords"])
    device = rna["coords"].device
    dtype = rna["coords"].dtype
    sc_feats = torch.zeros((n_r, 4, 10), device=device, dtype=dtype)
    exact_frac = torch.zeros((n_r,), device=device, dtype=dtype)
    if n_r == 0 or len(protein["coords"]) == 0:
        return torch.cat([sc_feats, cone_feats], dim=-1), cone_ev, rho, exact_frac

    rich_p = extract_fixed_protein_atomic_field_v4(
        protein, protein_tokens, protein_fixed, protein_design, protein_full_atoms
    )
    if len(rich_p["sc_xyz"]) == 0:
        return torch.cat([sc_feats, cone_feats], dim=-1), cone_ev, rho, exact_frac

    r_origin, r_frame, r_ok = rna_sugar_frames(rna)
    reach_anchor = r_origin + 2.6 * r_frame[:, :, 0]
    sc_xyz = rich_p["sc_xyz"]
    sc_props = rich_p["sc_props"]
    sc_uvec = rich_p["sc_uvec"]

    if site_indices is not None:
        s_idx = site_indices.to(device=device, dtype=torch.long)
        sub_ok = (torch.cdist(reach_anchor[s_idx], sc_xyz).amin(-1) <= 6.8) & r_ok[s_idx]
        sc_active = torch.zeros(n_r, dtype=torch.bool, device=device)
        sc_active[s_idx] = sub_ok
    else:
        sc_active = (torch.cdist(reach_anchor, sc_xyz).amin(-1) <= 6.8) & r_ok

    has_ev = cone_ev | sc_active
    if not sc_active.any():
        return torch.cat([sc_feats, cone_feats], dim=-1), has_ev, rho, exact_frac

    act_idx = torch.where(sc_active)[0]
    n_act = len(act_idx)

    # Compute fraction of nearby protein residues that have exact crystal full atoms!
    pcb, pcb_ok = virtual_cb(protein)
    d_res = torch.cdist(reach_anchor[act_idx], pcb)
    near_res = (d_res <= 8.5) & pcb_ok[None, :]
    p_fix_leg = (protein_fixed.bool().to(device) & (~protein_design.bool().to(device))).float()
    ex_f = (near_res.float() * p_fix_leg[None, :]).sum(-1) / near_res.float().sum(-1).clamp_min(1.0)
    exact_frac[act_idx] = ex_f
    rho[act_idx] = torch.maximum(rho[act_idx], ex_f)

    # Candidate base world coordinates [A, 4, M, S, 3], normals [A, 4, M, 3], outward edge vectors [A, 4, M, S, 3]
    r_local = lib.r_coords.to(device=device, dtype=dtype)
    r_mask = lib.r_mask.to(device=device)
    r_props = lib.r_props.to(device=device, dtype=dtype)  # fq, eq, D, A, Ar
    _, n_m, n_s, _ = r_local.shape
    atom_cnt = r_mask.float().sum(-1).clamp_min(1.0)

    world = r_origin[act_idx, None, None, None, :] + torch.einsum("aij,vmsj->avmsi", r_frame[act_idx], r_local)
    local_nrm = _candidate_base_local_normals(lib).to(device=device, dtype=dtype)  # [4, M, 3]
    world_nrm = torch.einsum("aij,vmj->avmi", r_frame[act_idx], local_nrm)         # [A, 4, M, 3]
    ring_ctr = (world * r_mask[None, :, None, :, None].float()).sum(dim=3, keepdim=True) / atom_cnt[None, :, None, None, None]
    edge_out = world - ring_ctr
    edge_out = edge_out / torch.linalg.vector_norm(edge_out, dim=-1, keepdim=True).clamp_min(1e-5)  # [A, 4, M, S, 3]

    # Top-K nearest exact crystal sidechain heavy atoms (within 7.5 A)
    d_all_sc = torch.cdist(reach_anchor[act_idx], sc_xyz)
    k_sc = min(48, sc_xyz.shape[0])
    scd, sci = torch.topk(d_all_sc.masked_fill(d_all_sc > 7.5, 999.0), k_sc, dim=-1, largest=False)
    scv = scd <= 7.5  # [A, K]
    px = sc_xyz[sci]     # [A, K, 3]
    pp = sc_props[sci]   # [A, K, 5]: fq, eq, D, A, Ar
    pu = sc_uvec[sci]    # [A, K, 3]

    # Displacement from base atom s to protein crystal sidechain atom k: [A, 4, M, S, K, 3]
    disp = px[:, None, None, None, :, :] - world[:, :, :, :, None, :]
    dist = torch.linalg.vector_norm(disp, dim=-1).clamp_min(1e-5)  # [A, 4, M, S, K]
    u_disp = disp / dist.unsqueeze(-1)
    v_pair = r_mask[None, :, None, :, None] & scv[:, None, None, None, :]
    ds = dist.masked_fill(~v_pair, 99.0)
    vf = v_pair.float()

    # Directional factors:
    # 1. In-plane base-edge approach (penalizes out-of-plane collision masquerading as H-bond)
    cos_norm = (u_disp * world_nrm[:, :, :, None, None, :]).sum(-1).abs()  # [A, 4, M, S, K]
    w_inplane = (1.0 - 0.60 * cos_norm).clamp(0.25, 1.0)
    # 2. Outward ring-edge exposure (protein approaches from exposed exterior of heteroatom s)
    cos_out = (u_disp * edge_out[:, :, :, :, None, :]).sum(-1)
    w_outward = torch.sigmoid(4.0 * cos_out)
    # 3. Protein covalent polar vector alignment (-u_disp . pu > 0 means polar group points at base atom s)
    cos_bond = (-u_disp * pu[:, None, None, None, :, :]).sum(-1).clamp(min=0.0)
    w_bond = 0.35 + 0.65 * cos_bond
    w_dir = w_inplane * w_outward * w_bond * vf

    eq_b = r_props[None, :, None, :, 1, None]
    dc_b = r_props[None, :, None, :, 2, None]
    ac_b = r_props[None, :, None, :, 3, None]
    ar_b = r_props[None, :, None, :, 4, None]

    fq_p = pp[:, None, None, None, :, 0]
    eq_p = pp[:, None, None, None, :, 1]
    dp_p = pp[:, None, None, None, :, 2]
    ap_p = pp[:, None, None, None, :, 3]

    # Sharp 0.48 A sub-Angstrom crystal H-bond & steric kernels!
    hb_k = torch.exp(-((ds - 2.88) / 0.48) ** 2)
    hb_p_don_b_acc_mat = dp_p * ac_b * hb_k * w_dir  # [A, 4, M, S, K]
    hb_p_acc_b_don_mat = ap_p * dc_b * hb_k * w_dir

    sc_hb_pd_ba = hb_p_don_b_acc_mat.sum((-1, -2))  # [A, 4, M]
    sc_hb_pa_bd = hb_p_acc_b_don_mat.sum((-1, -2))
    # Bidentate recognition: >= 2 distinct base heteroatoms simultaneously H-bonded!
    per_base_atom_hb = (hb_p_don_b_acc_mat + hb_p_acc_b_don_mat).sum(-1)  # [A, 4, M, S]
    sc_bidentate = F.softplus(5.0 * (torch.tanh(2.2 * per_base_atom_hb).sum(-1) - 1.05)) / 5.0

    # Polar D-D / A-A clash (< 3.35 A)
    sc_mm = (
        (dp_p * dc_b + ap_p * ac_b)
        * torch.exp(-((ds - 2.82) / 0.48) ** 2)
        * (ds < 3.40).float() * w_outward * vf
    ).sum((-1, -2))

    # Buried unsatisfied base donor/acceptor against non-polar aliphatic sidechain carbons!
    cand_pol = ((dc_b + ac_b) > 0.5).float().squeeze(-1)  # [1, 4, 1, S]
    aliph_p = ((dp_p + ap_p + eq_p.abs()) < 0.12).float() * vf
    buried_by_aliph = ((aliph_p * (ds < 3.65).float()).sum(-1) > 0.5).float()
    is_satisfied = (per_base_atom_hb > 0.20).float()
    sc_unsat = (cand_pol * buried_by_aliph * (1.0 - is_satisfied)).sum(-1)  # [A, 4, M]

    # Steric pocket sieve (< 2.58 A against ANY fixed sidechain heavy atom!)
    sc_clash = (F.relu(2.58 - ds) ** 2 * vf).sum((-1, -2))

    # AMBER/ESP dipole + formal monopole electrostatic interaction
    sc_esp = (
        (-eq_b * eq_p * torch.exp(-((ds - 3.10) / 0.72) ** 2)
         - eq_b * fq_p * 0.45 * torch.exp(-ds / 3.4) * (ds < 6.5).float()) * vf
    ).sum((-1, -2))

    # VdW dispersion snugness [3.35 - 4.10 A] normalized per base atom
    sc_vdw = ((torch.exp(-((ds - 3.68) / 0.65) ** 2) * vf).sum((-1, -2)) / atom_cnt[None, :, None])

    # Exact parallel aromatic pi-pi & Arg-guanidinium / Lys-NZ cation-pi stacking!
    if len(rich_p["pl_xyz"]) > 0:
        pl_x = rich_p["pl_xyz"]    # [P_pl, 3]
        pl_n = rich_p["pl_norm"]   # [P_pl, 3]
        pl_t = rich_p["pl_type"]   # [P_pl, 2]: [arom, guan]
        r_vec = ring_ctr.squeeze(3)[:, :, :, None, :] - pl_x[None, None, None, :, :]  # [A, 4, M, P_pl, 3]
        r_d2 = (r_vec ** 2).sum(-1)
        z_perp = (r_vec * world_nrm[:, :, :, None, :]).sum(-1).abs()
        r_lat = (r_d2 - z_perp ** 2).clamp_min(0.0).sqrt()
        coplanar = (world_nrm[:, :, :, None, :] * pl_n[None, None, None, :, :]).sum(-1).abs()
        stack_geom = (
            (coplanar ** 2)
            * torch.exp(-((z_perp - 3.45) / 0.58) ** 2)
            * torch.exp(-((r_lat / 2.15) ** 2))
            * (r_d2 <= 30.0).float()
        )  # [A, 4, M, P_pl]
        sc_arom_stack = (stack_geom * pl_t[None, None, None, :, 0]).sum(-1)
        sc_guan_stack = (stack_geom * pl_t[None, None, None, :, 1]).sum(-1)
    else:
        sc_arom_stack = torch.zeros((n_act, 4, n_m), device=device, dtype=dtype)
        sc_guan_stack = torch.zeros((n_act, 4, n_m), device=device, dtype=dtype)

    # Also add Lys-NZ spherical cation-pi over base aromatic atoms!
    lys_cat_pi = (
        (fq_p.clamp(min=0.0) * ar_b * torch.exp(-((ds - 3.80) / 0.75) ** 2) * vf).sum((-1, -2))
        / atom_cnt[None, :, None]
    )
    sc_cat_pi = sc_guan_stack + 0.65 * lys_cat_pi

    util = (
        1.6 * (sc_hb_pd_ba + sc_hb_pa_bd) + 1.2 * sc_bidentate + 1.1 * sc_esp
        + 1.2 * sc_arom_stack + 1.1 * sc_cat_pi + 0.4 * sc_vdw
        - 4.5 * sc_clash - 1.3 * sc_mm - 0.7 * sc_unsat
    )
    bm = util.argmax(dim=-1)
    ag = torch.arange(n_act, device=device)[:, None].expand(n_act, 4)
    vg = torch.arange(4, device=device)[None, :].expand(n_act, 4)

    sc_act = torch.stack([
        -sc_clash[ag, vg, bm],
        sc_hb_pd_ba[ag, vg, bm],
        sc_hb_pa_bd[ag, vg, bm],
        sc_bidentate[ag, vg, bm],
        -sc_mm[ag, vg, bm],
        -sc_unsat[ag, vg, bm],
        sc_esp[ag, vg, bm],
        sc_arom_stack[ag, vg, bm],
        sc_cat_pi[ag, vg, bm],
        sc_vdw[ag, vg, bm],
    ], dim=-1)  # 10 channels!
    sc_feats[act_idx] = sc_act

    return torch.cat([sc_feats, cone_feats], dim=-1), has_ev, rho, exact_frac


def compute_protein_v4_candidate_physics(
    protein: Mapping[str, torch.Tensor],
    rna: Mapping[str, torch.Tensor],
    lib: ConformerLibraryV2,
    *,
    protein_rank: torch.Tensor,
    rna_tokens: torch.Tensor,
    rna_fixed: torch.Tensor,
    rna_design: torch.Tensor,
    rna_visible: torch.Tensor,
    rna_rank: torch.Tensor,
    rna_full_atoms: list[dict] | None = None,
    site_indices: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute [N_p, 20, 20] protein candidate physics (15 v3 safe + 5 crystal-RNA base)."""
    v3_feats, v3_ev, rho = compute_causal_candidate_physics_v3(
        protein, rna, "protein", lib,
        target_rank=protein_rank, partner_tokens=rna_tokens,
        partner_fixed=rna_fixed, partner_design=rna_design,
        partner_visible=rna_visible, partner_rank=rna_rank,
        site_indices=site_indices,
    )
    n_p = len(protein["coords"])
    device = protein["coords"].device
    dtype = protein["coords"].dtype
    extra = torch.zeros((n_p, 20, 5), device=device, dtype=dtype)
    exact_frac = torch.zeros((n_p,), device=device, dtype=dtype)
    if n_p == 0 or len(rna["coords"]) == 0:
        return torch.cat([v3_feats, extra], dim=-1), v3_ev, rho, exact_frac

    rich_r = extract_fixed_rna_atomic_field_v4(
        rna, rna_tokens, rna_fixed, rna_design, rna_full_atoms
    )
    if len(rich_r["bs_xyz"]) == 0:
        return torch.cat([v3_feats, extra], dim=-1), v3_ev, rho, exact_frac

    p_origin, p_frame, p_ok = protein_backbone_frames(protein)
    pcb, pcb_ok = virtual_cb(protein)
    reach = torch.where(pcb_ok[:, None], pcb, p_origin)
    bs_x, bs_p, bs_u = rich_r["bs_xyz"], rich_r["bs_props"], rich_r["bs_uvec"]

    if site_indices is not None:
        s_idx = site_indices.to(device=device, dtype=torch.long)
        sub_ok = (torch.cdist(reach[s_idx], bs_x).amin(-1) <= 8.0) & p_ok[s_idx]
        bs_act = torch.zeros(n_p, dtype=torch.bool, device=device)
        bs_act[s_idx] = sub_ok
    else:
        bs_act = (torch.cdist(reach, bs_x).amin(-1) <= 8.0) & p_ok

    has_ev = v3_ev | bs_act
    if not bs_act.any():
        return torch.cat([v3_feats, extra], dim=-1), has_ev, rho, exact_frac

    act_idx = torch.where(bs_act)[0]
    n_act = len(act_idx)
    r_c1 = rna["coords"][:, 15]
    r_c1_ok = rna["atom_mask"][:, 15].bool()
    d_pr = torch.cdist(reach[act_idx], r_c1)
    near_r = (d_pr <= 9.5) & r_c1_ok[None, :]
    r_fix_leg = (rna_fixed.bool().to(device) & (~rna_design.bool().to(device))).float()
    ex_f = (near_r.float() * r_fix_leg[None, :]).sum(-1) / near_r.float().sum(-1).clamp_min(1.0)
    exact_frac[act_idx] = ex_f

    p_local = lib.p_coords.to(device=device, dtype=dtype)
    p_mask = lib.p_mask.to(device=device)
    p_props = lib.p_props.to(device=device, dtype=dtype)  # fq, eq, D, A, Ar
    _, n_m, n_s, _ = p_local.shape
    world = p_origin[act_idx, None, None, None, :] + torch.einsum("aij,vmsj->avmsi", p_frame[act_idx], p_local)

    d_all_bs = torch.cdist(reach[act_idx], bs_x)
    k_bs = min(36, bs_x.shape[0])
    bsd, bsi = torch.topk(d_all_bs.masked_fill(d_all_bs > 8.5, 999.0), k_bs, dim=-1, largest=False)
    bsv = bsd <= 8.5
    rx, rp, ru = bs_x[bsi], bs_p[bsi], bs_u[bsi]

    disp = world[:, :, :, :, None, :] - rx[:, None, None, None, :, :]  # base -> aa atom
    dist = torch.linalg.vector_norm(disp, dim=-1).clamp_min(1e-5)
    u_disp = disp / dist.unsqueeze(-1)
    vp = p_mask[None, :, None, :, None] & bsv[:, None, None, None, :]
    ds = dist.masked_fill(~vp, 99.0)
    vf = vp.float()

    w_out = torch.sigmoid(4.0 * (u_disp * ru[:, None, None, None, :, :]).sum(-1))
    dc_a = p_props[None, :, None, :, 2, None]
    ac_a = p_props[None, :, None, :, 3, None]
    ar_a = p_props[None, :, None, :, 4, None]
    fq_a = p_props[None, :, None, :, 0, None]
    dr_b = rp[:, None, None, None, :, 2]
    ar_b = rp[:, None, None, None, :, 3]

    hb_mat = (dc_a * ar_b + ac_a * dr_b) * torch.exp(-((ds - 2.90) / 0.50) ** 2) * w_out * vf
    dir_hb = hb_mat.sum((-1, -2))  # [A, 20, M]
    per_r_hb = hb_mat.sum(-2)      # [A, 20, M, K_bs]
    bident = F.softplus(5.0 * (torch.tanh(2.2 * per_r_hb).sum(-1) - 1.05)) / 5.0
    bs_clash = (F.relu(2.55 - ds) ** 2 * vf).sum((-1, -2))
    ar_norm = (p_props[:, :, 4].sum(-1) + p_props[:, :, 0].clamp(min=0.0).sum(-1)).clamp_min(1.0)[None, :, None]
    stack_s = (((ar_a + fq_a.clamp(min=0.0)) * rp[:, None, None, None, :, 4]
                * torch.exp(-((ds - 3.60) / 0.65) ** 2) * vf).sum((-1, -2)) / ar_norm)

    util = 1.5 * dir_hb + 1.0 * bident + 1.0 * stack_s - 4.0 * bs_clash
    bm = util.argmax(-1)
    ag = torch.arange(n_act, device=device)[:, None].expand(n_act, 20)
    vg = torch.arange(20, device=device)[None, :].expand(n_act, 20)

    extra[act_idx] = torch.stack([
        dir_hb[ag, vg, bm],
        bident[ag, vg, bm],
        stack_s[ag, vg, bm],
        -bs_clash[ag, vg, bm],
        ex_f[:, None].expand(n_act, 20),
    ], dim=-1)
    return torch.cat([v3_feats, extra], dim=-1), has_ev, rho, exact_frac


class SharedCandidatePhysicsHeadV4(nn.Module):
    """Regime-aware shared candidate physics scorer (zero class-frequency parameters)."""

    def __init__(
        self,
        vocab_size: int,
        phys_dim: int,
        hidden: int = 36,
        safe_logit_bound: float = 1.15,
        full_logit_bound: float = 2.15,
        stem_shield_strength: float = 0.65,
        shield_pivot: float = 0.68,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.phys_dim = int(phys_dim)
        self.safe_logit_bound = float(safe_logit_bound)
        self.full_logit_bound = float(full_logit_bound)
        self.stem_shield_strength = float(stem_shield_strength)
        self.shield_pivot = float(shield_pivot)
        self.register_buffer("phys_mean", torch.zeros(vocab_size, phys_dim))
        self.register_buffer("phys_std", torch.ones(vocab_size, phys_dim))
        # centered_p (phys_dim) + norm_p (phys_dim) + 4 prior + rho + exact_frac + stem_exp = 2*phys_dim + 7
        in_dim = 2 * phys_dim + 7
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(
        self,
        base_logits: torch.Tensor,
        phys_features: torch.Tensor,
        has_evidence: torch.Tensor,
        rho: torch.Tensor,
        exact_frac: torch.Tensor,
        stem_exp: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if len(base_logits) == 0:
            return base_logits, torch.zeros_like(base_logits)
        vocab = base_logits.shape[-1]
        norm_p = ((phys_features - self.phys_mean[None, :, :])
                  / self.phys_std[None, :, :].clamp_min(0.05)).clamp(-6.0, 6.0)
        centered_p = norm_p - norm_p.mean(dim=-2, keepdim=True)

        det = base_logits.detach()
        probs = F.softmax(det, dim=-1)
        logp = F.log_softmax(det, dim=-1)
        margin = (det - det.max(dim=-1, keepdim=True).values).clamp(min=-8.0)
        entropy = -(probs * logp).sum(dim=-1, keepdim=True).expand(-1, vocab) / math.log(max(vocab, 2))

        dt = centered_p.dtype
        rho_f = rho[:, None, None].expand(-1, vocab, 1).to(dt)
        ex_f = exact_frac[:, None, None].expand(-1, vocab, 1).to(dt)
        st_f = stem_exp[:, None, None].expand(-1, vocab, 1).to(dt)
        prior_ctx = torch.stack([probs, logp.clamp(min=-8.0) / 4.0, margin / 4.0, entropy], dim=-1).to(dt)

        x = torch.cat([centered_p, norm_p, prior_ctx, rho_f, ex_f, st_f], dim=-1)
        raw = self.net(x).squeeze(-1)
        raw = raw - raw.mean(dim=-1, keepdim=True)

        pmax = probs.max(dim=-1, keepdim=True).values
        span = max(1.0 - self.shield_pivot, 0.05)
        # Relax stem shield somewhat when exact crystal partner sidechains are known!
        eff_shield_str = self.stem_shield_strength * (1.0 - 0.35 * exact_frac[:, None].clamp(0.0, 1.0))
        shield = (1.0 - eff_shield_str * (F.relu(pmax - self.shield_pivot) / span).pow(2)).clamp(0.25, 1.0)

        dyn_bound = (
            self.safe_logit_bound
            + (self.full_logit_bound - self.safe_logit_bound) * exact_frac[:, None].clamp(0.0, 1.0)
        )
        delta = dyn_bound * torch.tanh(raw / dyn_bound.clamp_min(0.2)) * shield
        delta = delta * has_evidence[:, None].to(delta.dtype)
        return base_logits + delta, delta


class DeepPhysV4Adapter(nn.Module):
    """Unified Dual-Tier Bilateral Adapter (supports known_partner_full_context & safe_only)."""

    architecture_tag = "deep_phys_bilateral_v4"

    def __init__(
        self,
        lib: ConformerLibraryV2,
        *,
        hidden_dim: int = 128,
        protein_bottleneck: int = 32,
        rna_bottleneck: int = 24,
        phys_hidden: int = 36,
        protein_h_ratio: float = 0.28,
        rna_h_ratio: float = 0.22,
    ) -> None:
        super().__init__()
        self.register_buffer("lib_p_coords", lib.p_coords.clone())
        self.register_buffer("lib_p_mask", lib.p_mask.clone())
        self.register_buffer("lib_p_props", lib.p_props.clone())
        self.register_buffer("lib_r_coords", lib.r_coords.clone())
        self.register_buffer("lib_r_mask", lib.r_mask.clone())
        self.register_buffer("lib_r_props", lib.r_props.clone())

        self.protein_env = LatentEnvAdapterV3(
            env_dim=P_ENV_V4_DIM,
            prox_indices=[0, 1, 2, 3, 9, 10, 11, 12, 18, 19, 20, 21, 48, 53, 58],
            burial_index=28,
            hidden_dim=hidden_dim,
            bottleneck=protein_bottleneck,
            max_shift_ratio=protein_h_ratio,
        )
        self.rna_env = LatentEnvAdapterV3(
            env_dim=R_ENV_V4_DIM,
            prox_indices=[0, 1, 5, 6, 10, 11, 15, 16, 20, 21, 25, 26, 30, 31, 56, 59, 62, 66, 67],
            burial_index=37,
            hidden_dim=hidden_dim,
            bottleneck=rna_bottleneck,
            max_shift_ratio=rna_h_ratio,
        )
        self.protein_phys = SharedCandidatePhysicsHeadV4(
            vocab_size=20, phys_dim=P_PHYS_V4_DIM, hidden=phys_hidden,
            safe_logit_bound=2.00, full_logit_bound=2.35,
            stem_shield_strength=0.40, shield_pivot=0.80,
        )
        self.rna_phys = SharedCandidatePhysicsHeadV4(
            vocab_size=4, phys_dim=R_PHYS_V4_DIM, hidden=phys_hidden,
            safe_logit_bound=1.15, full_logit_bound=2.15,
            stem_shield_strength=0.68, shield_pivot=0.66,
        )

    def conformer_library(self) -> ConformerLibraryV2:
        return ConformerLibraryV2(
            self.lib_p_coords, self.lib_p_mask, self.lib_p_props,
            self.lib_r_coords, self.lib_r_mask, self.lib_r_props,
        )

    def rna_site_scale(
        self,
        r_stem_exp: torch.Tensor,
        n_rna_design: int,
        rho: torch.Tensor,
        exact_frac: torch.Tensor,
    ) -> torch.Tensor:
        # Under safe_only (exact_frac=0), keep linear small-patch guard;
        # under exact crystal full-atom context (exact_frac=1), fixed sidechains have 0.0A error
        # so even small 4-8 nt binding motifs get confident physical readout!
        safe_len = min(1.0, max(0.20, float(n_rna_design) / 16.0))
        full_len = min(1.0, max(0.65, math.sqrt(max(n_rna_design, 1) / 8.0)))
        ex = exact_frac.clamp(0.0, 1.0)
        len_factor = safe_len + (full_len - safe_len) * ex
        # Relax dsRNA stem damping slightly when exact crystal sidechains reach into the groove
        eff_stem = r_stem_exp + 0.30 * (1.0 - r_stem_exp) * ex
        rho_w = 0.28 + 0.72 * rho.clamp(0.0, 1.0)
        return eff_stem * len_factor * rho_w


@torch.no_grad()
def generate_deep_phys_v4_autoregressive(
    model: DeepPhysV4Adapter,
    batch: Mapping[str, Any],
    *,
    protein_poly: Mapping[str, torch.Tensor],
    rna_poly: Mapping[str, torch.Tensor],
    protein_full_atoms: list[dict] | None = None,
    rna_full_atoms: list[dict] | None = None,
    allow_partner_full_atoms: bool = True,
    temperature: float = 0.0,
    seed: int = 0,
) -> GenerationResult:
    """Autoregressive generation supporting BOTH Tier-B (full fixed partner) and Tier-A (safe_only)."""
    model.eval()
    p_tokens = batch["protein_target"].clone()
    r_tokens = batch["rna_target"].clone()
    p_design = batch["protein_design"].bool()
    r_design = batch["rna_design"].bool()
    p_tokens[p_design] = 0
    r_tokens[r_design] = 0

    device = p_tokens.device
    p_fixed = batch["protein_visible"].bool() & ~p_design
    r_fixed = batch["rna_visible"].bool() & ~r_design
    p_prior_base = batch.get("protein_prior_visible", ~p_design).bool()
    r_prior_base = batch.get("rna_prior_visible", ~r_design).bool()

    # Enforce strict task-aware atom policy:
    p_atoms_in = protein_full_atoms if (allow_partner_full_atoms and bool(p_fixed.any())) else None
    r_atoms_in = rna_full_atoms if (allow_partner_full_atoms and bool(r_fixed.any())) else None

    p_poly_dev = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in protein_poly.items()}
    r_poly_dev = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in rna_poly.items()}
    lib = model.conformer_library()
    n_rna_des = int(r_design.sum())

    if "protein_structure_only_logits" in batch:
        p_struct_lg = batch["protein_structure_only_logits"].to(device)
    else:
        p_struct_lg = batch["protein_wrapper"].forward_teacher_forced(
            batch["protein_context"],
            torch.zeros_like(p_tokens),
            torch.zeros_like(p_design, dtype=torch.bool),
            batch["protein_rank"],
            design_mask=p_design,
            use_rank_causal=False,
        ).logits

    p_env, p_env_ev = encode_protein_v4_env(
        p_poly_dev, r_poly_dev, lib,
        protein_fixed=p_fixed, rna_fixed=r_fixed, rna_design=r_design,
        protein_tokens=p_tokens, rna_tokens=r_tokens, rna_full_atoms=r_atoms_in,
    )
    r_env, r_env_ev = encode_rna_v4_env(
        r_poly_dev, p_poly_dev,
        protein_fixed=p_fixed, protein_design=p_design, protein_tokens=p_tokens,
        protein_struct_logits=p_struct_lg, protein_full_atoms=p_atoms_in,
    )
    r_stem_exp = compute_rna_stem_pairing_exposure(r_poly_dev)
    p_ones_stem = torch.ones(len(p_tokens), device=device, dtype=p_env.dtype)

    # Initial exact_frac estimate for latent shift scaling on RNA
    r_init_ex = (r_env[:, 56:].abs().sum(-1) > 1e-4).float() if p_atoms_in is not None else torch.zeros_like(r_stem_exp)
    r_env_sc = model.rna_site_scale(r_stem_exp, n_rna_des, rho=r_env[:, 54], exact_frac=r_init_ex)

    dh_p = model.protein_env(batch["protein_context"].h[0], p_env, p_env_ev)
    dh_r = model.rna_env(batch["rna_context"].h[0], r_env, r_env_ev) * r_env_sc[:, None]

    p_rollout = batch["protein_wrapper"].start_rollout(
        batch["protein_context"], p_tokens, p_prior_base,
        batch["protein_rank"], design_mask=p_design, delta_h_struct=dh_p,
    )
    r_rollout = batch["rna_wrapper"].start_rollout(
        batch["rna_context"], r_tokens, r_prior_base,
        batch["rna_rank"], design_mask=r_design, delta_h_struct=dh_r,
    )

    p_logits = torch.full((len(p_tokens), 20), torch.nan, device=device)
    r_logits = torch.full((len(r_tokens), 4), torch.nan, device=device)
    p_prior_logits = torch.full_like(p_logits, torch.nan)
    r_prior_logits = torch.full_like(r_logits, torch.nan)

    p_done, r_done = ~p_design, ~r_design
    generator = torch.Generator(device=device).manual_seed(seed)
    trace: list[dict[str, Any]] = []
    total = int(p_design.sum() + r_design.sum())

    static_p = None
    if p_design.any() and not r_design.any():
        static_p = compute_protein_v4_candidate_physics(
            p_poly_dev, r_poly_dev, lib,
            protein_rank=batch["protein_rank"], rna_tokens=r_tokens,
            rna_fixed=r_fixed, rna_design=r_design, rna_visible=r_fixed,
            rna_rank=batch["rna_rank"], rna_full_atoms=r_atoms_in,
        )
    static_r = None
    if r_design.any() and not p_design.any():
        static_r = compute_rna_v4_candidate_physics(
            r_poly_dev, p_poly_dev, lib,
            rna_rank=batch["rna_rank"], protein_tokens=p_tokens,
            protein_fixed=p_fixed, protein_design=p_design, protein_visible=p_fixed,
            protein_rank=batch["protein_rank"], protein_struct_logits=p_struct_lg,
            protein_full_atoms=p_atoms_in,
        )

    for rank in range(total):
        p_pos = torch.where(batch["protein_rank"] == rank)[0]
        r_pos = torch.where(batch["rna_rank"] == rank)[0]
        side = "protein" if len(p_pos) else "rna"
        pos = int((p_pos if len(p_pos) else r_pos)[0])

        if side == "protein":
            p_out = batch["protein_wrapper"].advance_rollout(p_rollout, rank)
            base_lg = p_out.logits[pos : pos + 1]
            if bool(p_env_ev[pos]):
                if static_p is not None:
                    phys_all, ev_all, rho_all, ex_all = static_p
                else:
                    r_vis_now = r_fixed | (r_done & r_design)
                    phys_all, ev_all, rho_all, ex_all = compute_protein_v4_candidate_physics(
                        p_poly_dev, r_poly_dev, lib,
                        protein_rank=batch["protein_rank"], rna_tokens=r_tokens,
                        rna_fixed=r_fixed, rna_design=r_design, rna_visible=r_vis_now,
                        rna_rank=batch["rna_rank"], rna_full_atoms=r_atoms_in,
                        site_indices=p_pos,
                    )
                step_lg, _ = model.protein_phys(
                    base_lg, phys_all[pos : pos + 1], ev_all[pos : pos + 1],
                    rho_all[pos : pos + 1], ex_all[pos : pos + 1], p_ones_stem[pos : pos + 1],
                )
                logits = step_lg[0]
            else:
                logits = base_lg[0]
            token = (int(logits.argmax()) if temperature == 0
                     else int(torch.multinomial(torch.softmax(logits / temperature, -1), 1, generator=generator)))
            p_tokens[pos] = token
            p_done[pos] = True
            p_logits[pos] = logits
            p_prior_logits[pos] = base_lg[0]
            commit = torch.zeros_like(p_design)
            commit[pos] = True
            batch["protein_wrapper"].commit_rollout(p_rollout, commit, p_tokens)
        else:
            r_out = batch["rna_wrapper"].advance_rollout(r_rollout, rank)
            base_lg = r_out.logits[pos : pos + 1]
            if bool(r_env_ev[pos]):
                if static_r is not None:
                    phys_all, ev_all, rho_all, ex_all = static_r
                else:
                    p_vis_now = p_fixed | (p_done & p_design)
                    phys_all, ev_all, rho_all, ex_all = compute_rna_v4_candidate_physics(
                        r_poly_dev, p_poly_dev, lib,
                        rna_rank=batch["rna_rank"], protein_tokens=p_tokens,
                        protein_fixed=p_fixed, protein_design=p_design, protein_visible=p_vis_now,
                        protein_rank=batch["protein_rank"], protein_struct_logits=p_struct_lg,
                        protein_full_atoms=p_atoms_in, site_indices=r_pos,
                    )
                _, r_delta = model.rna_phys(
                    base_lg, phys_all[pos : pos + 1], ev_all[pos : pos + 1],
                    rho_all[pos : pos + 1], ex_all[pos : pos + 1], r_stem_exp[pos : pos + 1],
                )
                dyn_sc = model.rna_site_scale(
                    r_stem_exp[pos : pos + 1], n_rna_des,
                    rho=rho_all[pos : pos + 1], exact_frac=ex_all[pos : pos + 1],
                )
                logits = base_lg[0] + r_delta[0] * dyn_sc[0].to(r_delta.dtype)
            else:
                logits = base_lg[0]
            token = (int(logits.argmax()) if temperature == 0
                     else int(torch.multinomial(torch.softmax(logits / temperature, -1), 1, generator=generator)))
            r_tokens[pos] = token
            r_done[pos] = True
            r_logits[pos] = logits
            r_prior_logits[pos] = base_lg[0]
            commit = torch.zeros_like(r_design)
            commit[pos] = True
            batch["rna_wrapper"].commit_rollout(r_rollout, commit, r_tokens)

        trace.append({"rank": rank, "side": side, "position": pos, "token": token})

    return GenerationResult(p_tokens, r_tokens, p_logits, r_logits, trace,
                            p_prior_logits, r_prior_logits)
