"""PRMPNN-vNext Physical Field v2: Monopole + AMBER/ESP Dipoles + Cation-Pi.

Upgrades ``physical_field.py`` by separating long-range formal monopole charges
(Arg/Lys +1, Asp/Glu -1, OP1/OP2 -0.5) from short-range AMBER/ESP partial atomic
dipoles on RNA nucleobases (G O6/N7 = -0.58/-0.54 vs A N6 = +0.38; U O4 = -0.57
vs C N4 = +0.38) and protein mainchain/amide groups (N +0.28, O -0.50, Asn/Gln),
plus explicit Cation-Pi stacking (Arg/Lys +charge over heteroaromatic rings).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Mapping

import torch
import torch.nn.functional as F

from .chemistry import PROTEIN_ALPHABET
from .physical_field import (
    ENV_FEATURE_DIM,
    PROTEIN_BACKBONE_NAMES,
    RNA_ALPHABET,
    RNA_SAFE_NAMES,
    _select_medoids,
    encode_interface_env,
    protein_backbone_frames,
    rna_sugar_frames,
    virtual_cb,
)

CANDIDATE_PHYSICS_V2_DIM = 15


def compute_rna_stem_pairing_exposure(rna: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Compute [N_r] exposure factor in [0.25, 1.0] from safe sugar geometry ONLY.

    In canonical A-form RNA stems, opposing glycosidic base zones ``C1' + 2.6*e1``
    face each other within ~4.2-5.6 A (with ``|j - j'| >= 3``).  Damping cross-
    polymer perturbations on inward-paired stem nucleotides prevents phosphate-
    binding proteins from breaking intra-RNA Watson-Crick base pairs, while
    unpaired / flipped-out protein-recognized loop bases retain weight 1.0.
    """
    n_r = len(rna["coords"])
    device = rna["coords"].device
    dtype = rna["coords"].dtype
    if n_r < 4:
        return torch.ones(n_r, device=device, dtype=dtype)
    r_origin, r_frame, r_ok = rna_sugar_frames(rna)
    base_zone = r_origin + 2.6 * r_frame[:, :, 0]  # [N_r, 3]
    d_rr = torch.cdist(base_zone, base_zone)
    idx = torch.arange(n_r, device=device)
    non_local = ((idx[:, None] - idx[None, :]).abs() >= 3) & r_ok[:, None] & r_ok[None, :]
    d_rr = d_rr.masked_fill(~non_local, 99.0)
    min_pair_d = d_rr.amin(dim=-1)  # [N_r]
    # Anti-parallel glycosidic vectors (dot < -0.2) + close base_zones (< 5.8A) = canonical base pair!
    partner_j = d_rr.argmin(dim=-1)
    dot_e1 = (r_frame[:, :, 0] * r_frame[partner_j, :, 0]).sum(dim=-1)
    paired_score = torch.sigmoid((5.8 - min_pair_d) * 2.0) * torch.sigmoid((-dot_e1 - 0.1) * 4.0)
    paired_score = paired_score * non_local.any(dim=-1).float()
    return (1.0 - 0.72 * paired_score).clamp(0.28, 1.0)


@dataclass(frozen=True)
class ConformerLibraryV2:
    """Multi-conformer library carrying 5-channel physics (fq, esp_q, D, A, Ar)."""

    p_coords: torch.Tensor  # [20, M_p, S_p, 3]
    p_mask: torch.Tensor    # [20, S_p] bool
    p_props: torch.Tensor   # [20, S_p, 5] (formal_q, esp_q, donor, acceptor, aromatic)
    r_coords: torch.Tensor  # [4, M_r, S_r, 3]
    r_mask: torch.Tensor    # [4, S_r] bool
    r_props: torch.Tensor   # [4, S_r, 5] (formal_q, esp_q, donor, acceptor, aromatic)

    def to(self, device: torch.device | str) -> "ConformerLibraryV2":
        return ConformerLibraryV2(
            self.p_coords.to(device), self.p_mask.to(device), self.p_props.to(device),
            self.r_coords.to(device), self.r_mask.to(device), self.r_props.to(device),
        )


def protein_atom_physics_v2(aa: str, nm: str) -> tuple[float, float, float, float, float]:
    """Return (formal_q, esp_dipole_q, donor, acceptor, aromatic)."""
    fq, eq, d, a, ar = 0.0, 0.0, 0.0, 0.0, 0.0
    if nm == "N" and aa != "P":
        eq, d = 0.28, 1.0
    elif nm == "O":
        eq, a = -0.50, 1.0
    elif aa == "R":
        if nm in {"NH1", "NH2"}:
            fq, eq, d = 0.5, 0.55, 1.0
        elif nm == "NE":
            fq, eq, d = 0.25, 0.35, 1.0
    elif aa == "K" and nm == "NZ":
        fq, eq, d = 1.0, 0.85, 1.0
    elif aa == "H":
        if nm in {"CG", "ND1", "CD2", "CE1", "NE2"}:
            ar = 1.0
        if nm in {"ND1", "NE2"}:
            fq, eq, d, a = 0.20, 0.15, 1.0, 1.0
    elif aa == "D" and nm in {"OD1", "OD2"}:
        fq, eq, a = -0.5, -0.60, 1.0
    elif aa == "E" and nm in {"OE1", "OE2"}:
        fq, eq, a = -0.5, -0.60, 1.0
    elif aa == "N":
        if nm == "OD1":
            eq, a = -0.50, 1.0
        elif nm == "ND2":
            eq, d = 0.35, 1.0
    elif aa == "Q":
        if nm == "OE1":
            eq, a = -0.50, 1.0
        elif nm == "NE2":
            eq, d = 0.35, 1.0
    elif aa == "S" and nm == "OG":
        d, a = 1.0, 1.0
    elif aa == "T" and nm == "OG1":
        d, a = 1.0, 1.0
    elif aa == "Y":
        if nm in {"CG", "CD1", "CD2", "CE1", "CE2", "CZ"}:
            ar = 1.0
        elif nm == "OH":
            d, a = 1.0, 1.0
    elif aa == "F" and nm in {"CG", "CD1", "CD2", "CE1", "CE2", "CZ"}:
        ar = 1.0
    elif aa == "W":
        if nm not in PROTEIN_BACKBONE_NAMES and nm != "CB":
            ar = 1.0
        if nm == "NE1":
            eq, d = 0.25, 1.0
    elif aa == "C" and nm == "SG":
        eq, d = -0.15, 0.5
    elif aa == "M" and nm == "SD":
        eq, a = -0.20, 0.5
    return fq, eq, d, a, ar


def rna_atom_physics_v2(base: str, nm: str) -> tuple[float, float, float, float, float]:
    """Return (formal_q, esp_dipole_q, donor, acceptor, aromatic)."""
    if nm in {"OP1", "OP2", "OP3"}:
        return -0.5, -0.65, 0.0, 1.0, 0.0
    if nm == "P":
        return -0.2, 0.0, 0.0, 0.0, 0.0
    if nm == "O2'":
        return 0.0, -0.15, 1.0, 1.0, 0.0
    if nm in {"O4'", "O5'", "O3'"}:
        return 0.0, -0.35, 0.0, 0.7, 0.0
    if nm in RNA_SAFE_NAMES:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    fq, eq, d, a, ar = 0.0, 0.0, 0.0, 0.0, 1.0
    if base == "A":
        if nm == "N6":
            eq, d, ar = 0.38, 1.0, 0.0
        elif nm in {"N1", "N3", "N7"}:
            eq, a = -0.52, 1.0
    elif base == "C":
        if nm == "N4":
            eq, d, ar = 0.38, 1.0, 0.0
        elif nm == "O2":
            eq, a, ar = -0.56, 1.0, 0.0
        elif nm == "N3":
            eq, a = -0.56, 1.0
    elif base == "G":
        if nm == "N1":
            eq, d = 0.28, 1.0
        elif nm == "N2":
            eq, d, ar = 0.38, 1.0, 0.0
        elif nm == "O6":
            eq, a, ar = -0.58, 1.0, 0.0
        elif nm in {"N3", "N7"}:
            eq, a = -0.54, 1.0
    elif base == "U":
        if nm == "N3":
            eq, d = 0.30, 1.0
        elif nm in {"O2", "O4"}:
            eq, a, ar = -0.57, 1.0, 0.0
    return fq, eq, d, a, ar


def build_conformer_library_v2(
    fit_payloads: list[dict], m_protein: int = 8, m_rna: int = 3
) -> ConformerLibraryV2:
    aa_canon: dict[int, list[str]] = {}
    aa_obs: dict[int, list[torch.Tensor]] = defaultdict(list)
    rna_canon: dict[int, list[str]] = {}
    rna_obs: dict[int, list[torch.Tensor]] = defaultdict(list)

    for pay in fit_payloads:
        p_origin, p_frame, p_ok = protein_backbone_frames(pay["sample"]["protein"])
        for idx, (res, tok) in enumerate(zip(pay["atoms"]["protein"], pay["sample"]["p_seq"].tolist())):
            if not (0 <= tok < 20) or not bool(p_ok[idx]):
                continue
            lut = {nm: torch.as_tensor(xyz, dtype=torch.float32) for nm, xyz in zip(res["names"], res["xyz"])}
            sc = [nm for nm in res["names"] if nm not in PROTEIN_BACKBONE_NAMES and not nm.startswith("OXT")]
            if tok not in aa_canon and (len(sc) > 0 or PROTEIN_ALPHABET[tok] == "G"):
                aa_canon[tok] = sc
            canon = aa_canon.get(tok)
            if canon is None or not all(nm in lut for nm in canon):
                continue
            local = (torch.zeros((0, 3)) if len(canon) == 0
                     else (torch.stack([lut[nm] for nm in canon], 0) - p_origin[idx][None, :]) @ p_frame[idx])
            if len(aa_obs[tok]) < 400:
                aa_obs[tok].append(local)

        r_origin, r_frame, r_ok = rna_sugar_frames(pay["sample"]["rna"])
        for idx, (res, tok) in enumerate(zip(pay["atoms"]["rna"], pay["sample"]["r_seq"].tolist())):
            if not (0 <= tok < 4) or not bool(r_ok[idx]):
                continue
            lut = {nm: torch.as_tensor(xyz, dtype=torch.float32) for nm, xyz in zip(res["names"], res["xyz"])}
            bn = [nm for nm in res["names"] if nm not in RNA_SAFE_NAMES and nm != "OP3"]
            if tok not in rna_canon and len(bn) >= 8:
                rna_canon[tok] = bn
            canon = rna_canon.get(tok)
            if not canon or not all(nm in lut for nm in canon):
                continue
            local = (torch.stack([lut[nm] for nm in canon], 0) - r_origin[idx][None, :]) @ r_frame[idx]
            if len(rna_obs[tok]) < 400:
                rna_obs[tok].append(local)

    max_p = max((len(v) for v in aa_canon.values()), default=1)
    p_coords = torch.zeros((20, m_protein, max_p, 3))
    p_mask = torch.zeros((20, max_p), dtype=torch.bool)
    p_props = torch.zeros((20, max_p, 5))
    for tok in range(20):
        letter = PROTEIN_ALPHABET[tok]
        canon = aa_canon.get(tok, [])
        if len(canon) > 0 and aa_obs[tok]:
            p_coords[tok, :, :len(canon)] = _select_medoids(aa_obs[tok], m_protein)
            p_mask[tok, :len(canon)] = True
            for i, nm in enumerate(canon):
                p_props[tok, i] = torch.tensor(protein_atom_physics_v2(letter, nm))

    max_r = max((len(v) for v in rna_canon.values()), default=1)
    r_coords = torch.zeros((4, m_rna, max_r, 3))
    r_mask = torch.zeros((4, max_r), dtype=torch.bool)
    r_props = torch.zeros((4, max_r, 5))
    for tok in range(4):
        letter = RNA_ALPHABET[tok]
        canon = rna_canon.get(tok, [])
        if len(canon) > 0 and rna_obs[tok]:
            r_coords[tok, :, :len(canon)] = _select_medoids(rna_obs[tok], m_rna)
            r_mask[tok, :len(canon)] = True
            for i, nm in enumerate(canon):
                r_props[tok, i] = torch.tensor(rna_atom_physics_v2(letter, nm))

    return ConformerLibraryV2(p_coords, p_mask, p_props, r_coords, r_mask, r_props)


def _safe_polymer_cloud_v2(
    polymer: Mapping[str, torch.Tensor], kind: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return safe atoms (xyz [A,3], props [A,6] = (fq, eq, D, A, Ar, is_spec=0), owner [A])."""
    c, m = polymer["coords"], polymer["atom_mask"].bool()
    device = c.device
    if len(c) == 0:
        return c.new_zeros((0, 3)), c.new_zeros((0, 6)), torch.zeros((0,), dtype=torch.long, device=device)
    xyz_p, prop_p, own_p = [], [], []
    idx_all = torch.arange(len(c), device=device)
    if kind == "protein":
        specs = [
            (0, (0.0, 0.28, 1.0, 0.0, 0.0, 0.0)),   # N-H amide dipole +0.28
            (1, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),    # CA
            (2, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),    # C
            (3, (0.0, -0.50, 0.0, 1.0, 0.0, 0.0)),  # C=O carbonyl dipole -0.50
        ]
        for slot, ptuple in specs:
            ok = m[:, slot]
            if ok.any():
                pts = c[ok, slot]
                xyz_p.append(pts)
                prop_p.append(pts.new_tensor(ptuple).expand(len(pts), 6))
                own_p.append(idx_all[ok])
        cb, cb_ok = virtual_cb(polymer)
        if cb_ok.any():
            pts = cb[cb_ok]
            xyz_p.append(pts)
            prop_p.append(pts.new_tensor((0.0, 0.0, 0.0, 0.0, 0.0, 0.0)).expand(len(pts), 6))
            own_p.append(idx_all[cb_ok])
    else:
        specs = [
            (4, (-0.5, -0.65, 0.0, 1.0, 0.0, 0.0)),   # OP1
            (5, (-0.5, -0.65, 0.0, 1.0, 0.0, 0.0)),   # OP2
            (6, (-0.2, 0.0, 0.0, 0.0, 0.0, 0.0)),     # P
            (7, (0.0, -0.35, 0.0, 0.7, 0.0, 0.0)),    # O5'
            (8, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),      # C5'
            (9, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),      # C4'
            (10, (0.0, -0.35, 0.0, 0.7, 0.0, 0.0)),   # O4'
            (11, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),     # C3'
            (12, (0.0, -0.35, 0.0, 0.7, 0.0, 0.0)),   # O3'
            (13, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),     # C2'
            (14, (0.0, -0.15, 1.0, 1.0, 0.0, 0.0)),   # O2'
            (15, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),     # C1'
        ]
        for slot, ptuple in specs:
            ok = m[:, slot]
            if ok.any():
                pts = c[ok, slot]
                xyz_p.append(pts)
                prop_p.append(pts.new_tensor(ptuple).expand(len(pts), 6))
                own_p.append(idx_all[ok])
    if not xyz_p:
        return c.new_zeros((0, 3)), c.new_zeros((0, 6)), torch.zeros((0,), dtype=torch.long, device=device)
    return torch.cat(xyz_p, 0), torch.cat(prop_p, 0), torch.cat(own_p, 0)


def _partner_specific_cloud_v2(
    partner_poly: Mapping[str, torch.Tensor],
    partner_kind: str,
    lib: ConformerLibraryV2,
    partner_tokens: torch.Tensor,
    partner_fixed: torch.Tensor,
    partner_design: torch.Tensor,
    partner_visible: torch.Tensor,
    partner_rank: torch.Tensor,
    partner_full_atoms: list[dict] | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    device = partner_poly["coords"].device
    dtype = partner_poly["coords"].dtype
    if len(partner_poly["coords"]) == 0:
        return (torch.zeros((0, 3), device=device, dtype=dtype),
                torch.zeros((0, 6), device=device, dtype=dtype),
                torch.zeros((0,), dtype=torch.long, device=device))

    origin, frame, frame_ok = (protein_backbone_frames(partner_poly) if partner_kind == "protein"
                               else rna_sugar_frames(partner_poly))
    c_local = (lib.p_coords if partner_kind == "protein" else lib.r_coords).to(device=device, dtype=dtype)
    c_mask = (lib.p_mask if partner_kind == "protein" else lib.r_mask).to(device=device)
    c_props = (lib.p_props if partner_kind == "protein" else lib.r_props).to(device=device, dtype=dtype)
    vocab = 20 if partner_kind == "protein" else 4

    fixed_mask = partner_fixed.to(device=device, dtype=torch.bool) & ~partner_design.to(device=device, dtype=torch.bool)
    decoded_mask = partner_design.to(device=device, dtype=torch.bool) & partner_visible.to(device=device, dtype=torch.bool)

    xyz_parts, prop_parts, rank_parts = [], [], []
    if fixed_mask.any():
        if partner_full_atoms is not None:
            tok_cpu = partner_tokens.detach().cpu().long().tolist()
            fx_xyz, fx_prop = [], []
            for j in torch.where(fixed_mask)[0].detach().cpu().tolist():
                tok = tok_cpu[j]
                if not (0 <= tok < vocab):
                    continue
                letter = PROTEIN_ALPHABET[tok] if partner_kind == "protein" else RNA_ALPHABET[tok]
                for nm, coord in zip(partner_full_atoms[j]["names"], partner_full_atoms[j]["xyz"]):
                    if partner_kind == "protein" and (nm in PROTEIN_BACKBONE_NAMES or nm.startswith("OXT")):
                        continue
                    if partner_kind == "rna" and (nm in RNA_SAFE_NAMES or nm == "OP3"):
                        continue
                    fq, eq, d, a, ar = (protein_atom_physics_v2(letter, nm) if partner_kind == "protein"
                                        else rna_atom_physics_v2(letter, nm))
                    fx_xyz.append(torch.as_tensor(coord, dtype=dtype))
                    fx_prop.append((fq, eq, d, a, ar, 1.0))
            if fx_xyz:
                pts = torch.stack(fx_xyz).to(device=device, dtype=dtype)
                xyz_parts.append(pts)
                prop_parts.append(torch.tensor(fx_prop, device=device, dtype=dtype))
                rank_parts.append(torch.full((len(pts),), -1, device=device, dtype=torch.long))
        else:
            decoded_mask = decoded_mask | fixed_mask

    recon_mask = decoded_mask & frame_ok
    if recon_mask.any():
        r_idx = torch.where(recon_mask)[0]
        toks = partner_tokens[r_idx].long().clamp(0, vocab - 1)
        r_ranks = torch.where(fixed_mask[r_idx], torch.full_like(partner_rank[r_idx], -1), partner_rank[r_idx].long())
        if partner_kind == "rna":
            loc0 = c_local[toks, 0]
            msk0 = c_mask[toks]
            prp0 = c_props[toks]
            w0 = origin[r_idx, None, :] + torch.einsum("rij,rsj->rsi", frame[r_idx], loc0)
            pts = w0[msk0]
            xyz_parts.append(pts)
            prop_parts.append(torch.cat([prp0[msk0], torch.ones((len(pts), 1), device=device, dtype=dtype)], dim=-1))
            rank_parts.append(r_ranks[:, None].expand_as(msk0)[msk0])
        else:
            has_sc = c_mask[toks].any(dim=-1)
            if has_sc.any():
                r_idx, toks, r_ranks = r_idx[has_sc], toks[has_sc], r_ranks[has_sc]
                msk_f = c_mask[toks].float()
                mean_loc = (c_local[toks].mean(dim=1) * msk_f.unsqueeze(-1)).sum(dim=1) / msk_f.sum(-1, keepdim=True).clamp_min(1.0)
                bead_xyz = origin[r_idx] + torch.einsum("rij,rj->ri", frame[r_idx], mean_loc)
                prp_tok = c_props[toks] * msk_f.unsqueeze(-1)
                net_fq = prp_tok[:, :, 0].sum(-1)
                net_eq = prp_tok[:, :, 1].sum(-1).clamp(-0.8, 0.8)
                max_d = prp_tok[:, :, 2].amax(-1)
                max_a = prp_tok[:, :, 3].amax(-1)
                any_ar = prp_tok[:, :, 4].amax(-1)
                xyz_parts.append(bead_xyz)
                prop_parts.append(torch.stack([net_fq, net_eq, max_d, max_a, any_ar, torch.full_like(net_fq, 0.5)], dim=-1))
                rank_parts.append(r_ranks)

    if not xyz_parts:
        return (torch.zeros((0, 3), device=device, dtype=dtype),
                torch.zeros((0, 6), device=device, dtype=dtype),
                torch.zeros((0,), dtype=torch.long, device=device))
    return torch.cat(xyz_parts, 0), torch.cat(prop_parts, 0), torch.cat(rank_parts, 0)


def compute_causal_candidate_physics_v2(
    target_poly: Mapping[str, torch.Tensor],
    partner_poly: Mapping[str, torch.Tensor],
    target_side: str,
    lib: ConformerLibraryV2,
    *,
    target_rank: torch.Tensor,
    partner_tokens: torch.Tensor,
    partner_fixed: torch.Tensor,
    partner_design: torch.Tensor,
    partner_visible: torch.Tensor,
    partner_rank: torch.Tensor,
    partner_full_atoms: list[dict] | None = None,
    site_indices: torch.Tensor | None = None,
    max_partner_atoms_per_site: int = 48,
    max_self_atoms_per_site: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute [N_target, V, 15] monopole + ESP-dipole + Cation-Pi candidate physics."""
    device = target_poly["coords"].device
    dtype = target_poly["coords"].dtype
    n_target = len(target_poly["coords"])
    vocab = 20 if target_side == "protein" else 4
    other_side = "rna" if target_side == "protein" else "protein"

    feats = torch.zeros((n_target, vocab, CANDIDATE_PHYSICS_V2_DIM), device=device, dtype=dtype)
    has_ev = torch.zeros((n_target,), device=device, dtype=torch.bool)
    if n_target == 0 or len(partner_poly["coords"]) == 0:
        return feats, has_ev

    origin, frame, frame_ok = (protein_backbone_frames(target_poly) if target_side == "protein"
                               else rna_sugar_frames(target_poly))
    safe_xyz, safe_prop, _ = _safe_polymer_cloud_v2(partner_poly, other_side)
    if len(safe_xyz) == 0:
        return feats, has_ev

    spec_xyz, spec_prop, spec_rank = _partner_specific_cloud_v2(
        partner_poly, other_side, lib,
        partner_tokens=partner_tokens.to(device),
        partner_fixed=partner_fixed.to(device),
        partner_design=partner_design.to(device),
        partner_visible=partner_visible.to(device),
        partner_rank=partner_rank.to(device),
        partner_full_atoms=partner_full_atoms,
    )
    all_xyz = torch.cat([safe_xyz, spec_xyz], 0)
    all_prop = torch.cat([safe_prop, spec_prop], 0)  # [K_tot, 6]: fq, eq, D, A, Ar, is_spec
    all_rank = torch.cat([torch.full((len(safe_xyz),), -2, device=device, dtype=torch.long), spec_rank], 0)

    if target_side == "protein":
        reach_anchor, reach_ok = virtual_cb(target_poly)
        reach_cutoff = 7.8
    else:
        reach_anchor = origin + 2.6 * frame[:, :, 0]
        reach_ok = frame_ok
        # Tightened to 7.4A from glycosidic base center so phosphate-only contacts don't flip buried stem bases!
        reach_cutoff = 7.4

    if site_indices is not None:
        s_idx = site_indices.to(device=device, dtype=torch.long)
        sub_ok = (torch.cdist(reach_anchor[s_idx], safe_xyz).amin(-1) <= reach_cutoff) & frame_ok[s_idx] & reach_ok[s_idx]
        active_mask = torch.zeros(n_target, dtype=torch.bool, device=device)
        active_mask[s_idx] = sub_ok
        has_ev = active_mask
    else:
        active_mask = (torch.cdist(reach_anchor, safe_xyz).amin(-1) <= reach_cutoff) & frame_ok & reach_ok
        has_ev = active_mask.clone()
    if not active_mask.any():
        return feats, has_ev

    act_idx = torch.where(active_mask)[0]
    n_act = len(act_idx)
    act_origin, act_frame = origin[act_idx], frame[act_idx]
    act_trank = target_rank.to(device)[act_idx].long()

    d_act_all = torch.cdist(reach_anchor[act_idx], all_xyz)
    causal_ok = (all_rank[None, :] < 0) | (
        (all_rank[None, :] >= 0) & (act_trank[:, None] >= 0) & (all_rank[None, :] < act_trank[:, None])
    )
    eligible = causal_ok & (d_act_all <= 10.0)
    k_cap = min(max_partner_atoms_per_site, all_xyz.shape[0])
    near_d, near_i = torch.topk(d_act_all.masked_fill(~eligible, 999.0), k_cap, dim=-1, largest=False)
    near_v = near_d <= 10.0
    px, pp = all_xyz[near_i], all_prop[near_i]

    own_xyz, _, own_owner = _safe_polymer_cloud_v2(target_poly, target_side)
    d_own = torch.cdist(act_origin, own_xyz)
    own_elig = ((own_owner[None, :] - act_idx[:, None]).abs() > 1) & (d_own <= 8.0)
    k_self = min(max_self_atoms_per_site, max(1, own_xyz.shape[0]))
    own_d, own_i = torch.topk(d_own.masked_fill(~own_elig, 999.0), k_self, dim=-1, largest=False)
    own_v = own_d <= 8.0
    ox = own_xyz[own_i]

    c_local = (lib.p_coords if target_side == "protein" else lib.r_coords).to(device=device, dtype=dtype)
    c_mask = (lib.p_mask if target_side == "protein" else lib.r_mask).to(device=device)
    c_props = (lib.p_props if target_side == "protein" else lib.r_props).to(device=device, dtype=dtype)
    _, n_m, n_s, _ = c_local.shape
    atom_cnt = c_mask.float().sum(-1).clamp_min(1.0)  # [V]

    world = act_origin[:, None, None, None, :] + torch.einsum("aij,vmsj->avmsi", act_frame, c_local)
    d_self = torch.linalg.vector_norm(world.reshape(n_act, -1, 1, 3) - ox[:, None], dim=-1).reshape(n_act, vocab, n_m, n_s, k_self)
    d_self = d_self.masked_fill(~(c_mask[None, :, None, :, None] & own_v[:, None, None, None, :]), 99.0)
    self_clash = (F.relu(2.35 - d_self) ** 2).sum((-1, -2))

    d_pair = torch.linalg.vector_norm(world.reshape(n_act, -1, 1, 3) - px[:, None], dim=-1).reshape(n_act, vocab, n_m, n_s, k_cap)
    vp = c_mask[None, :, None, :, None] & near_v[:, None, None, None, :]
    ds = d_pair.masked_fill(~vp, 99.0)

    is_spec = pp[:, None, None, None, :, 5]
    w_safe = (is_spec < 0.1).float() * vp.float()
    w_hard = (is_spec > 0.9).float() * vp.float()
    w_soft = ((is_spec > 0.1) & (is_spec < 0.9)).float() * vp.float()
    w_any_spec = w_hard + w_soft
    w_hard_all = w_safe + w_hard

    ov = F.relu(2.45 - ds) ** 2
    clash_safe = (ov * w_safe).sum((-1, -2))
    clash_spec = (ov * w_hard).sum((-1, -2))

    # Formal monopole Coulomb (medium-range salt bridges & PO4 repulsion)
    fq_c = c_props[None, :, None, :, 0, None]
    fq_p = pp[:, None, None, None, :, 0]
    coulomb = (-fq_c * fq_p * torch.exp(-((ds - 3.6) / 1.65) ** 2) * (w_safe + w_any_spec)).sum((-1, -2))

    # Short-range AMBER/ESP dipole electrostatics (base O6/N7/O4 vs N6/N4 & mainchain N/O!)
    eq_c = c_props[None, :, None, :, 1, None]
    eq_p = pp[:, None, None, None, :, 1]
    esp_k = torch.exp(-((ds - 3.15) / 0.80) ** 2)
    esp_safe = (-eq_c * eq_p * esp_k * w_safe).sum((-1, -2))
    esp_spec = (-eq_c * eq_p * esp_k * w_hard + (-eq_c * eq_p * torch.exp(-((ds - 3.6) / 1.2) ** 2) * 0.4 * w_soft)).sum((-1, -2))

    # Cation-Pi stacking (formal +charge over aromatic ring at 3.75 A!)
    ar_c = c_props[None, :, None, :, 4, None]
    ar_p = pp[:, None, None, None, :, 4]
    cat_pi_pair = (fq_c.clamp(min=0.0) * ar_p + ar_c * fq_p.clamp(min=0.0)) * torch.exp(-((ds - 3.75) / 0.85) ** 2)
    cat_pi = (cat_pi_pair * (w_safe + w_any_spec)).sum((-1, -2)) / atom_cnt[None, :, None].sqrt()

    # Directional H-bond match & polar mismatch clash
    dc = c_props[None, :, None, :, 2, None]
    ac = c_props[None, :, None, :, 3, None]
    dp = pp[:, None, None, None, :, 2]
    ap = pp[:, None, None, None, :, 3]
    hb_h = (dc * ap + ac * dp) * torch.exp(-((ds - 2.95) / 0.55) ** 2)
    hb_s_soft = (dc * ap + ac * dp) * torch.exp(-((ds - 3.50) / 1.10) ** 2) * 0.5
    hb_safe = (hb_h * w_safe).sum((-1, -2))
    hb_spec = (hb_h * w_hard + hb_s_soft * w_soft).sum((-1, -2))
    hb_tot = hb_h * w_hard_all + hb_s_soft * w_soft

    mm = ((dc * dp + ac * ap) * torch.exp(-((ds - 2.85) / 0.50) ** 2) * (ds < 3.45).float() * w_hard_all).sum((-1, -2))

    cand_pol = ((dc + ac) > 0.4).float()
    part_np = ((dp + ap + pp[:, None, None, None, :, 1].abs()) < 0.12).float() * w_hard_all
    unsat = (cand_pol.squeeze(-1) * ((part_np * (ds < 3.7).float()).sum(-1) > 0.5).float() * (1.0 - (hb_tot.sum(-1) > 0.25).float())).sum(-1)

    ar_norm = c_props[:, :, 4].sum(-1).clamp_min(1.0)[None, :, None]
    pipi = ((ar_c * ar_p * torch.exp(-((ds - 3.6) / 0.75) ** 2) * (w_safe + w_any_spec)).sum((-1, -2)) / ar_norm)
    vdw = ((torch.exp(-((ds - 3.65) / 0.85) ** 2) * (w_safe + w_any_spec)).sum((-1, -2)) / atom_cnt[None, :, None].sqrt())

    utility = (
        1.2 * coulomb + 1.1 * (esp_safe + esp_spec) + 1.3 * (hb_safe + hb_spec)
        + 1.0 * cat_pi + 0.8 * pipi + 0.4 * vdw
        - 1.2 * mm - 0.5 * unsat - 4.0 * (clash_safe + clash_spec) - 3.0 * self_clash
    )
    bm = utility.argmax(-1)
    ag = torch.arange(n_act, device=device)[:, None].expand(n_act, vocab)
    vg = torch.arange(vocab, device=device)[None, :].expand(n_act, vocab)

    neg_pot = ((-pp[:, :, 0].clamp(max=0.0)) * torch.exp(-((near_d - 4.0) / 2.2) ** 2) * near_v.float()).sum(-1)
    formal_net_q = c_props[:, :, 0].sum(-1)  # [V]
    burial = (near_d <= 5.5).sum(-1).float().log1p()
    rel_size = (atom_cnt - atom_cnt.mean()) / atom_cnt.std().clamp_min(1.0)

    act_feats = torch.stack([
        -clash_safe[ag, vg, bm],
        -clash_spec[ag, vg, bm],
        coulomb[ag, vg, bm],
        esp_safe[ag, vg, bm],
        esp_spec[ag, vg, bm],
        cat_pi[ag, vg, bm],
        hb_safe[ag, vg, bm],
        hb_spec[ag, vg, bm],
        -mm[ag, vg, bm],
        -unsat[ag, vg, bm],
        pipi[ag, vg, bm],
        vdw[ag, vg, bm],
        (self_clash < 0.15).float().mean(-1),
        neg_pot[:, None] * formal_net_q[None, :],
        burial[:, None] * rel_size[None, :],
    ], dim=-1)

    feats[act_idx] = act_feats
    return feats, has_ev
