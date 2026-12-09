"""Leakage-free physical-geometric field & multi-rotamer candidate physics.

Implements the physical representation layer of PRMPNN-vNext:
1. Fit-Train-only multi-conformer rotamer / rigid-base library (M_p=8 medoids
   per amino acid, M_r=3 medoids per nucleotide), avoiding the conformer-
   averaging collapse of single-point mean templates.
2. Vectorized SE(3)-invariant site environment field ``encode_interface_env``
   using ALL 16 safe backbone / sugar-phosphate atoms (explicitly restoring
   RNA anionic OP1/OP2/P and 2'-OH O2'!) plus legally gated fixed-partner
   full-atom electrostatic / H-bond / aromatic fields.
3. Vectorized causal candidate physical interaction scorer features
   ``compute_causal_candidate_physics`` including:
   - self-backbone steric clash filtering across rotamers,
   - partner steric clash (<2.45 A),
   - Coulomb / salt-bridge attraction & like-charge repulsion,
   - directional H-bond donor-acceptor matching,
   - polar mismatch repulsion (donor-donor & acceptor-acceptor clash <3.2 A,
     essential for Arg->G vs A and Glu->C vs U base specificity!),
   - aromatic stacking & heavy-atom desolvation normalized by candidate size.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Mapping

import torch
import torch.nn.functional as F

from .chemistry import PROTEIN_ALPHABET

RNA_ALPHABET = "ACGU"
PROTEIN_BACKBONE_NAMES = {"N", "CA", "C", "O"}
RNA_SAFE_NAMES = {
    "P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "O2'", "C1'"
}

ENV_FEATURE_DIM = 48
CANDIDATE_PHYSICS_DIM = 12


@dataclass(frozen=True)
class ConformerLibrary:
    """Deterministic multi-rotamer / base conformer library built from fit-Train."""

    p_coords: torch.Tensor  # [20, M_p, S_p, 3] in protein (CA, C, N) local frame
    p_mask: torch.Tensor    # [20, S_p] bool
    p_props: torch.Tensor   # [20, S_p, 4] (charge, donor, acceptor, aromatic)
    r_coords: torch.Tensor  # [4, M_r, S_r, 3] in RNA (C1', O4', C2') sugar frame
    r_mask: torch.Tensor    # [4, S_r] bool
    r_props: torch.Tensor   # [4, S_r, 4] (charge, donor, acceptor, aromatic)

    def to(self, device: torch.device | str) -> "ConformerLibrary":
        return ConformerLibrary(
            self.p_coords.to(device), self.p_mask.to(device), self.p_props.to(device),
            self.r_coords.to(device), self.r_mask.to(device), self.r_props.to(device),
        )


def protein_atom_physics(aa_letter: str, atom_name: str) -> tuple[float, float, float, float]:
    """Return (charge, donor, acceptor, aromatic) for a protein heavy atom."""
    charge, donor, acceptor, aromatic = 0.0, 0.0, 0.0, 0.0
    if atom_name == "N" and aa_letter != "P":
        donor = 1.0
    elif atom_name == "O":
        acceptor = 1.0
    elif aa_letter == "R":
        if atom_name in {"NH1", "NH2"}:
            charge, donor = 0.5, 1.0
        elif atom_name == "NE":
            charge, donor = 0.25, 1.0
    elif aa_letter == "K" and atom_name == "NZ":
        charge, donor = 1.0, 1.0
    elif aa_letter == "H":
        if atom_name in {"CG", "ND1", "CD2", "CE1", "NE2"}:
            aromatic = 1.0
        if atom_name in {"ND1", "NE2"}:
            charge, donor, acceptor = 0.25, 1.0, 1.0
    elif aa_letter == "D" and atom_name in {"OD1", "OD2"}:
        charge, acceptor = -0.5, 1.0
    elif aa_letter == "E" and atom_name in {"OE1", "OE2"}:
        charge, acceptor = -0.5, 1.0
    elif aa_letter == "N":
        if atom_name == "OD1":
            acceptor = 1.0
        elif atom_name == "ND2":
            donor = 1.0
    elif aa_letter == "Q":
        if atom_name == "OE1":
            acceptor = 1.0
        elif atom_name == "NE2":
            donor = 1.0
    elif aa_letter == "S" and atom_name == "OG":
        donor, acceptor = 1.0, 1.0
    elif aa_letter == "T" and atom_name == "OG1":
        donor, acceptor = 1.0, 1.0
    elif aa_letter == "Y":
        if atom_name in {"CG", "CD1", "CD2", "CE1", "CE2", "CZ"}:
            aromatic = 1.0
        elif atom_name == "OH":
            donor, acceptor = 1.0, 1.0
    elif aa_letter == "F" and atom_name in {"CG", "CD1", "CD2", "CE1", "CE2", "CZ"}:
        aromatic = 1.0
    elif aa_letter == "W":
        if atom_name not in PROTEIN_BACKBONE_NAMES and atom_name != "CB":
            aromatic = 1.0
        if atom_name == "NE1":
            donor = 1.0
    elif aa_letter == "C" and atom_name == "SG":
        donor = 0.5
    elif aa_letter == "M" and atom_name == "SD":
        acceptor = 0.5
    return charge, donor, acceptor, aromatic


def rna_atom_physics(base_letter: str, atom_name: str) -> tuple[float, float, float, float]:
    """Return (charge, donor, acceptor, aromatic) for an RNA heavy atom."""
    if atom_name in {"OP1", "OP2", "OP3"}:
        return -0.5, 0.0, 1.0, 0.0
    if atom_name == "P":
        return -0.2, 0.0, 0.0, 0.0
    if atom_name == "O2'":
        return 0.0, 1.0, 1.0, 0.0
    if atom_name in {"O4'", "O5'", "O3'"}:
        return 0.0, 0.0, 0.7, 0.0
    if atom_name in RNA_SAFE_NAMES:
        return 0.0, 0.0, 0.0, 0.0
    charge, donor, acceptor, aromatic = 0.0, 0.0, 0.0, 1.0
    if base_letter == "A":
        if atom_name == "N6":
            donor, aromatic = 1.0, 0.0
        elif atom_name in {"N1", "N3", "N7"}:
            acceptor = 1.0
    elif base_letter == "C":
        if atom_name == "N4":
            donor, aromatic = 1.0, 0.0
        elif atom_name == "O2":
            acceptor, aromatic = 1.0, 0.0
        elif atom_name == "N3":
            acceptor = 1.0
    elif base_letter == "G":
        if atom_name in {"N1", "N2"}:
            donor = 1.0
            if atom_name == "N2":
                aromatic = 0.0
        elif atom_name == "O6":
            acceptor, aromatic = 1.0, 0.0
        elif atom_name in {"N3", "N7"}:
            acceptor = 1.0
    elif base_letter == "U":
        if atom_name == "N3":
            donor = 1.0
        elif atom_name in {"O2", "O4"}:
            acceptor, aromatic = 1.0, 0.0
    return charge, donor, acceptor, aromatic


def _safe_normalize(vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    norm = torch.linalg.vector_norm(vec, dim=-1, keepdim=True)
    ok = norm.squeeze(-1) > 1e-6
    return torch.where(ok.unsqueeze(-1), vec / norm.clamp_min(1e-6), torch.zeros_like(vec)), ok


def protein_backbone_frames(protein: Mapping[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build SE(3) frames [N_p, 3, 3] from safe backbone N(0), CA(1), C(2)."""
    c, m = protein["coords"], protein["atom_mask"].bool()
    origin = c[:, 1]
    e1, v1 = _safe_normalize(c[:, 2] - origin)
    raw2 = c[:, 0] - origin
    e2, v2 = _safe_normalize(raw2 - (raw2 * e1).sum(-1, keepdim=True) * e1)
    e3 = torch.linalg.cross(e1, e2, dim=-1)
    valid = m[:, 0] & m[:, 1] & m[:, 2] & v1 & v2
    frame = torch.stack([e1, e2, e3], dim=-1)
    frame = torch.where(valid[:, None, None], frame, torch.zeros_like(frame))
    return origin, frame, valid


def rna_sugar_frames(rna: Mapping[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build SE(3) frames [N_r, 3, 3] from safe sugar atoms O4'(10), C2'(13), C1'(15).

    Fallback to C4'(9), P(6), C1'(15) when O4' or C2' is missing so partial
    crystal riboses retain a valid frame.
    """
    c, m = rna["coords"], rna["atom_mask"].bool()
    origin = c[:, 15]
    sugar_ok = m[:, 15] & m[:, 10] & m[:, 13]
    e1_s, v1_s = _safe_normalize(origin - 0.5 * (c[:, 10] + c[:, 13]))
    lat_s = c[:, 13] - c[:, 10]
    e2_s, v2_s = _safe_normalize(lat_s - (lat_s * e1_s).sum(-1, keepdim=True) * e1_s)
    ok_s = sugar_ok & v1_s & v2_s

    fb_ok = m[:, 15] & m[:, 9] & m[:, 6]
    e1_f, v1_f = _safe_normalize(origin - c[:, 9])
    lat_f = c[:, 6] - origin
    e2_f, v2_f = _safe_normalize(lat_f - (lat_f * e1_f).sum(-1, keepdim=True) * e1_f)
    ok_f = fb_ok & v1_f & v2_f

    e1 = torch.where(ok_s[:, None], e1_s, e1_f)
    e2 = torch.where(ok_s[:, None], e2_s, e2_f)
    valid = ok_s | ok_f
    e3 = torch.linalg.cross(e1, e2, dim=-1)
    frame = torch.stack([e1, e2, e3], dim=-1)
    frame = torch.where(valid[:, None, None], frame, torch.zeros_like(frame))
    return origin, frame, valid


def virtual_cb(protein: Mapping[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    c, m = protein["coords"], protein["atom_mask"].bool()
    n, ca, co = c[:, 0], c[:, 1], c[:, 2]
    b = ca - n
    d = co - ca
    a = torch.linalg.cross(b, d, dim=-1)
    cb = -0.58273431 * a + 0.56802827 * b - 0.54067466 * d + ca
    return cb, m[:, 0] & m[:, 1] & m[:, 2]


def _select_medoids(local_conformers: list[torch.Tensor], n_medoids: int) -> torch.Tensor:
    stack = torch.stack(local_conformers, dim=0)
    if len(stack) <= n_medoids:
        pad = stack[-1:].expand(n_medoids - len(stack), -1, -1)
        return torch.cat([stack, pad], dim=0)
    flat = stack.reshape(len(stack), -1)
    dist = torch.cdist(flat, flat)
    chosen = [int(dist.mean(dim=1).argmin())]
    for _ in range(1, n_medoids):
        min_d = dist[:, chosen].min(dim=1).values
        chosen.append(int(min_d.argmax()))
    for _ in range(3):
        assign = dist[:, chosen].argmin(dim=1)
        new_chosen = []
        for k in range(n_medoids):
            members = torch.where(assign == k)[0]
            if len(members) == 0:
                new_chosen.append(chosen[k])
            else:
                sub = dist[members][:, members].mean(dim=1)
                new_chosen.append(int(members[sub.argmin()]))
        chosen = new_chosen
    return stack[chosen]


def build_conformer_library(
    fit_payloads: list[dict], m_protein: int = 8, m_rna: int = 3
) -> ConformerLibrary:
    """Extract multi-conformer rotamer/base templates ONLY from fit-Train payloads."""
    aa_canon_names: dict[int, list[str]] = {}
    aa_obs: dict[int, list[torch.Tensor]] = defaultdict(list)
    rna_canon_names: dict[int, list[str]] = {}
    rna_obs: dict[int, list[torch.Tensor]] = defaultdict(list)

    for pay in fit_payloads:
        p_bb = pay["sample"]["protein"]
        p_origin, p_frame, p_ok = protein_backbone_frames(p_bb)
        p_seq = pay["sample"]["p_seq"].tolist()
        for idx, (res, tok) in enumerate(zip(pay["atoms"]["protein"], p_seq)):
            if not (0 <= tok < 20) or not bool(p_ok[idx]):
                continue
            lut = {nm: torch.as_tensor(xyz, dtype=torch.float32)
                   for nm, xyz in zip(res["names"], res["xyz"])}
            sc_names = [nm for nm in res["names"]
                        if nm not in PROTEIN_BACKBONE_NAMES and not nm.startswith("OXT")]
            if tok not in aa_canon_names and (len(sc_names) > 0 or PROTEIN_ALPHABET[tok] == "G"):
                aa_canon_names[tok] = sc_names
            canon = aa_canon_names.get(tok)
            if canon is None or not all(nm in lut for nm in canon):
                continue
            if len(canon) == 0:
                local = torch.zeros((0, 3), dtype=torch.float32)
            else:
                pts = torch.stack([lut[nm] for nm in canon], dim=0)
                local = (pts - p_origin[idx][None, :]) @ p_frame[idx]
            if len(aa_obs[tok]) < 400:
                aa_obs[tok].append(local)

        r_bb = pay["sample"]["rna"]
        r_origin, r_frame, r_ok = rna_sugar_frames(r_bb)
        r_seq = pay["sample"]["r_seq"].tolist()
        for idx, (res, tok) in enumerate(zip(pay["atoms"]["rna"], r_seq)):
            if not (0 <= tok < 4) or not bool(r_ok[idx]):
                continue
            lut = {nm: torch.as_tensor(xyz, dtype=torch.float32)
                   for nm, xyz in zip(res["names"], res["xyz"])}
            base_names = [nm for nm in res["names"]
                          if nm not in RNA_SAFE_NAMES and nm != "OP3"]
            if tok not in rna_canon_names and len(base_names) >= 8:
                rna_canon_names[tok] = base_names
            canon = rna_canon_names.get(tok)
            if not canon or not all(nm in lut for nm in canon):
                continue
            pts = torch.stack([lut[nm] for nm in canon], dim=0)
            local = (pts - r_origin[idx][None, :]) @ r_frame[idx]
            if len(rna_obs[tok]) < 400:
                rna_obs[tok].append(local)

    max_p_atoms = max((len(v) for v in aa_canon_names.values()), default=1)
    p_coords = torch.zeros((20, m_protein, max_p_atoms, 3), dtype=torch.float32)
    p_mask = torch.zeros((20, max_p_atoms), dtype=torch.bool)
    p_props = torch.zeros((20, max_p_atoms, 4), dtype=torch.float32)
    for tok in range(20):
        letter = PROTEIN_ALPHABET[tok]
        canon = aa_canon_names.get(tok, [])
        s = len(canon)
        if s > 0 and aa_obs[tok]:
            medoids = _select_medoids(aa_obs[tok], m_protein)
            p_coords[tok, :, :s, :] = medoids
            p_mask[tok, :s] = True
            for a_i, nm in enumerate(canon):
                p_props[tok, a_i] = torch.tensor(protein_atom_physics(letter, nm))

    max_r_atoms = max((len(v) for v in rna_canon_names.values()), default=1)
    r_coords = torch.zeros((4, m_rna, max_r_atoms, 3), dtype=torch.float32)
    r_mask = torch.zeros((4, max_r_atoms), dtype=torch.bool)
    r_props = torch.zeros((4, max_r_atoms, 4), dtype=torch.float32)
    for tok in range(4):
        letter = RNA_ALPHABET[tok]
        canon = rna_canon_names.get(tok, [])
        s = len(canon)
        if s > 0 and rna_obs[tok]:
            medoids = _select_medoids(rna_obs[tok], m_rna)
            r_coords[tok, :, :s, :] = medoids
            r_mask[tok, :s] = True
            for a_i, nm in enumerate(canon):
                r_props[tok, a_i] = torch.tensor(rna_atom_physics(letter, nm))

    return ConformerLibrary(p_coords, p_mask, p_props, r_coords, r_mask, r_props)


def _group_field_features(
    origin: torch.Tensor,          # [N, 3]
    frame: torch.Tensor,           # [N, 3, 3]
    frame_ok: torch.Tensor,        # [N] bool
    group_xyz: torch.Tensor,       # [G, 3]
    centers: torch.Tensor,         # [B]
    width: float = 1.6,
    temp: float = 3.0,
) -> torch.Tensor:
    """Compute SE(3)-invariant [N, B + 3] RBF + local unit direction to a partner atom group."""
    n = len(origin)
    b = len(centers)
    if len(group_xyz) == 0 or n == 0:
        return origin.new_zeros((n, b + 3))
    diff = group_xyz[None, :, :] - origin[:, None, :]  # [N, G, 3]
    dist = torch.linalg.vector_norm(diff, dim=-1).clamp_min(1e-5)  # [N, G]
    in_range = dist <= 12.0
    if not in_range.any():
        return origin.new_zeros((n, b + 3))
    min_d = dist.masked_fill(~in_range, 99.0).amin(dim=-1)  # [N]
    has_any = (min_d < 12.0) & frame_ok
    rbf = torch.exp(-((min_d[:, None] - centers[None, :]) / width) ** 2) * has_any[:, None].float()

    w = torch.exp(-dist / temp) * in_range.float()
    w_sum = w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    unit = diff / dist.unsqueeze(-1)
    mean_world_dir = (w.unsqueeze(-1) * unit).sum(dim=1) / w_sum  # [N, 3]
    local_dir = torch.einsum("nij,ni->nj", frame, mean_world_dir) * has_any[:, None].float()
    return torch.cat([rbf, local_dir], dim=-1)


def _fixed_partner_specific_atoms(
    partner_atoms: list[dict] | None,
    partner_tokens: torch.Tensor | None,
    partner_fixed: torch.Tensor | None,
    partner_side: str,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract ONLY genuinely fixed partner sidechain/base heavy atoms + (q, D, A, Ar).

    Non-fixed or designed partner positions contribute ZERO atoms here, making
    native sidechain/base coordinate leakage structurally impossible.
    """
    if partner_atoms is None or partner_fixed is None or partner_tokens is None:
        return torch.zeros((0, 3), device=device, dtype=dtype), torch.zeros((0, 4), device=device, dtype=dtype)
    fixed_cpu = partner_fixed.detach().cpu().bool().tolist()
    tok_cpu = partner_tokens.detach().cpu().long().tolist()
    xyz_list, prop_list = [], []
    for idx, (is_fix, tok, rec) in enumerate(zip(fixed_cpu, tok_cpu, partner_atoms)):
        if not is_fix:
            continue
        if partner_side == "protein":
            if not (0 <= tok < 20):
                continue
            letter = PROTEIN_ALPHABET[tok]
            for nm, coord in zip(rec["names"], rec["xyz"]):
                if nm in PROTEIN_BACKBONE_NAMES or nm.startswith("OXT"):
                    continue
                xyz_list.append(torch.as_tensor(coord, dtype=dtype))
                prop_list.append(protein_atom_physics(letter, nm))
        else:
            if not (0 <= tok < 4):
                continue
            letter = RNA_ALPHABET[tok]
            for nm, coord in zip(rec["names"], rec["xyz"]):
                if nm in RNA_SAFE_NAMES or nm == "OP3":
                    continue
                xyz_list.append(torch.as_tensor(coord, dtype=dtype))
                prop_list.append(rna_atom_physics(letter, nm))
    if not xyz_list:
        return torch.zeros((0, 3), device=device, dtype=dtype), torch.zeros((0, 4), device=device, dtype=dtype)
    return (torch.stack(xyz_list).to(device=device, dtype=dtype),
            torch.tensor(prop_list, device=device, dtype=dtype))


def encode_interface_env(
    protein: Mapping[str, torch.Tensor],
    rna: Mapping[str, torch.Tensor],
    *,
    protein_fixed: torch.Tensor | None = None,
    rna_fixed: torch.Tensor | None = None,
    protein_tokens: torch.Tensor | None = None,
    rna_tokens: torch.Tensor | None = None,
    protein_full_atoms: list[dict] | None = None,
    rna_full_atoms: list[dict] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute SE(3)-invariant [N_p, 48] and [N_r, 48] interface environment fields.

    Returns (p_env [N_p, 48], r_env [N_r, 48], p_has_ev [N_p] bool, r_has_ev [N_r] bool).
    Uses ONLY safe backbone / sugar-phosphate atoms plus strictly fixed-partner atoms.
    """
    device = protein["coords"].device
    dtype = protein["coords"].dtype
    centers6 = torch.tensor([2.6, 3.6, 4.8, 6.2, 8.0, 10.2], device=device, dtype=dtype)
    centers3 = torch.tensor([2.9, 4.2, 6.0], device=device, dtype=dtype)

    p_origin, p_frame, p_ok = protein_backbone_frames(protein)
    r_origin, r_frame, r_ok = rna_sugar_frames(rna)
    pcb, pcb_ok = virtual_cb(protein)

    # Safe RNA functional atom clouds from [N_r, 16, 3]
    rc, rm = rna["coords"], rna["atom_mask"].bool()
    r_po4_pts = torch.cat([rc[:, 4][rm[:, 4]], rc[:, 5][rm[:, 5]], rc[:, 6][rm[:, 6]]], dim=0)  # OP1, OP2, P
    r_rib_pts = torch.cat([rc[:, 14][rm[:, 14]], rc[:, 10][rm[:, 10]], rc[:, 12][rm[:, 12]]], dim=0)  # O2', O4', O3'
    # Projected glycosidic base-ring steric zone (C1' + 2.6 * e1_sugar, 100% identity-neutral!)
    r_glyc_zone = (r_origin + 2.6 * r_frame[:, :, 0])[r_ok]
    r_all_safe = rc[rm]

    # Safe Protein functional atom clouds from [N_p, 16, 3]
    pc, pm = protein["coords"], protein["atom_mask"].bool()
    p_cb_pts = pcb[pcb_ok]
    p_n_pts = pc[:, 0][pm[:, 0]]
    p_o_pts = pc[:, 3][pm[:, 3]]
    p_all_safe = torch.cat([pc[pm], p_cb_pts], dim=0)

    # Protein safe environment: 3 * (6 + 3) = 27 + burial(3) + N/O min dist(2) + fixed_rna(16) = 48
    p_f1 = _group_field_features(pcb, p_frame, p_ok & pcb_ok, r_po4_pts, centers6)      # [N_p, 9]
    p_f2 = _group_field_features(pcb, p_frame, p_ok & pcb_ok, r_rib_pts, centers6)      # [N_p, 9]
    p_f3 = _group_field_features(pcb, p_frame, p_ok & pcb_ok, r_glyc_zone, centers6)    # [N_p, 9]

    if len(r_all_safe) > 0 and len(p_origin) > 0:
        d_ps = torch.cdist(pcb, r_all_safe)
        p_has_ev = (d_ps.amin(dim=-1) <= 11.0) & p_ok
        p_burial = torch.stack([
            (d_ps <= 4.5).sum(-1).float().log1p(),
            (d_ps <= 6.5).sum(-1).float().log1p(),
            (d_ps <= 9.5).sum(-1).float().log1p(),
        ], dim=-1) * p_has_ev[:, None].float()
        d_n = torch.cdist(pc[:, 0], r_all_safe).amin(dim=-1)
        d_o = torch.cdist(pc[:, 3], r_all_safe).amin(dim=-1)
        p_no = torch.stack([
            torch.exp(-((d_n - 2.95) / 0.7) ** 2) * pm[:, 0].float(),
            torch.exp(-((d_o - 2.95) / 0.7) ** 2) * pm[:, 3].float(),
        ], dim=-1) * p_has_ev[:, None].float()
    else:
        p_has_ev = torch.zeros(len(p_origin), dtype=torch.bool, device=device)
        p_burial = p_origin.new_zeros((len(p_origin), 3))
        p_no = p_origin.new_zeros((len(p_origin), 2))

    # Fixed RNA base donor / acceptor fields (9 + 6 + 1 = 16 dims, strictly 0 when RNA not fixed!)
    r_fix_xyz, r_fix_prop = _fixed_partner_specific_atoms(
        rna_full_atoms, rna_tokens, rna_fixed, "rna", device, dtype)
    r_don_xyz = r_fix_xyz[r_fix_prop[:, 1] > 0.5] if len(r_fix_xyz) else r_fix_xyz
    r_acc_xyz = r_fix_xyz[r_fix_prop[:, 2] > 0.5] if len(r_fix_xyz) else r_fix_xyz
    p_fix_don = _group_field_features(pcb, p_frame, p_ok & pcb_ok, r_don_xyz, centers3)   # [N_p, 6]
    p_fix_acc = _group_field_features(pcb, p_frame, p_ok & pcb_ok, r_acc_xyz, centers6)   # [N_p, 9]
    p_fix_flag = p_origin.new_full((len(p_origin), 1), 1.0 if len(r_fix_xyz) > 0 else 0.0) * p_has_ev[:, None].float()
    p_env = torch.cat([p_f1, p_f2, p_f3, p_burial, p_no, p_fix_don, p_fix_acc, p_fix_flag], dim=-1)
    p_env = p_env * p_has_ev[:, None].float()

    # RNA safe environment: 3 * (6 + 3) = 27 + burial(3) + OP/O2' contact(2) + fixed_prot(16) = 48
    r_base_zone = r_origin + 2.4 * r_frame[:, :, 0]
    r_f1 = _group_field_features(r_base_zone, r_frame, r_ok, p_cb_pts, centers6)   # [N_r, 9]
    r_f2 = _group_field_features(r_base_zone, r_frame, r_ok, p_n_pts, centers6)    # [N_r, 9]
    r_f3 = _group_field_features(r_base_zone, r_frame, r_ok, p_o_pts, centers6)    # [N_r, 9]

    if len(p_all_safe) > 0 and len(r_origin) > 0:
        d_rs = torch.cdist(r_origin, p_all_safe)
        r_has_ev = (d_rs.amin(dim=-1) <= 11.5) & r_ok
        r_burial = torch.stack([
            (d_rs <= 4.5).sum(-1).float().log1p(),
            (d_rs <= 6.5).sum(-1).float().log1p(),
            (d_rs <= 9.5).sum(-1).float().log1p(),
        ], dim=-1) * r_has_ev[:, None].float()
        d_op1 = torch.cdist(rc[:, 4], p_all_safe).amin(dim=-1)
        d_o2p = torch.cdist(rc[:, 14], p_all_safe).amin(dim=-1)
        r_rib_hb = torch.stack([
            torch.exp(-((d_op1 - 3.0) / 0.8) ** 2) * rm[:, 4].float(),
            torch.exp(-((d_o2p - 2.95) / 0.7) ** 2) * rm[:, 14].float(),
        ], dim=-1) * r_has_ev[:, None].float()
    else:
        r_has_ev = torch.zeros(len(r_origin), dtype=torch.bool, device=device)
        r_burial = r_origin.new_zeros((len(r_origin), 3))
        r_rib_hb = r_origin.new_zeros((len(r_origin), 2))

    # Fixed Protein cationic/donor vs anionic/acceptor fields (6 + 9 + 1 = 16 dims)
    p_fix_xyz, p_fix_prop = _fixed_partner_specific_atoms(
        protein_full_atoms, protein_tokens, protein_fixed, "protein", device, dtype)
    p_don_xyz = p_fix_xyz[(p_fix_prop[:, 1] > 0.5) | (p_fix_prop[:, 0] > 0.2)] if len(p_fix_xyz) else p_fix_xyz
    p_acc_xyz = p_fix_xyz[(p_fix_prop[:, 2] > 0.5) | (p_fix_prop[:, 0] < -0.2)] if len(p_fix_xyz) else p_fix_xyz
    r_fix_don = _group_field_features(r_base_zone, r_frame, r_ok, p_don_xyz, centers3)  # [N_r, 6]
    r_fix_acc = _group_field_features(r_base_zone, r_frame, r_ok, p_acc_xyz, centers6)  # [N_r, 9]
    r_fix_flag = r_origin.new_full((len(r_origin), 1), 1.0 if len(p_fix_xyz) > 0 else 0.0) * r_has_ev[:, None].float()
    r_env = torch.cat([r_f1, r_f2, r_f3, r_burial, r_rib_hb, r_fix_don, r_fix_acc, r_fix_flag], dim=-1)
    r_env = r_env * r_has_ev[:, None].float()

    return p_env, r_env, p_has_ev, r_has_ev


def _safe_polymer_atom_cloud(
    polymer: Mapping[str, torch.Tensor], kind: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return safe backbone/sugar-phosphate atoms (xyz [A,3], props [A,5], owner [A]).

    props columns: [charge, donor, acceptor, aromatic, is_specific=0.0].
    """
    c, m = polymer["coords"], polymer["atom_mask"].bool()
    device, dtype = c.device, c.dtype
    if len(c) == 0:
        return (c.new_zeros((0, 3)), c.new_zeros((0, 5)),
                torch.zeros((0,), dtype=torch.long, device=device))
    xyz_parts, prop_parts, own_parts = [], [], []
    idx_all = torch.arange(len(c), device=device)
    if kind == "protein":
        # Safe atoms: 0=N, 1=CA, 2=C, 3=O + virtual CB
        atom_specs = [
            (0, (0.0, 1.0, 0.0, 0.0, 0.0)),
            (1, (0.0, 0.0, 0.0, 0.0, 0.0)),
            (2, (0.0, 0.0, 0.0, 0.0, 0.0)),
            (3, (0.0, 0.0, 1.0, 0.0, 0.0)),
        ]
        for slot, ptuple in atom_specs:
            ok = m[:, slot]
            if ok.any():
                pts = c[ok, slot]
                xyz_parts.append(pts)
                prop_parts.append(pts.new_tensor(ptuple).expand(len(pts), 5))
                own_parts.append(idx_all[ok])
        cb, cb_ok = virtual_cb(polymer)
        if cb_ok.any():
            pts = cb[cb_ok]
            xyz_parts.append(pts)
            prop_parts.append(pts.new_tensor((0.0, 0.0, 0.0, 0.0, 0.0)).expand(len(pts), 5))
            own_parts.append(idx_all[cb_ok])
    else:
        # Safe RNA sugar-phosphate slots 4..15 in ATOM_INDEX
        rna_specs = [
            (4, (-0.5, 0.0, 1.0, 0.0, 0.0)),   # OP1
            (5, (-0.5, 0.0, 1.0, 0.0, 0.0)),   # OP2
            (6, (-0.2, 0.0, 0.0, 0.0, 0.0)),   # P
            (7, (0.0, 0.0, 0.7, 0.0, 0.0)),    # O5'
            (8, (0.0, 0.0, 0.0, 0.0, 0.0)),    # C5'
            (9, (0.0, 0.0, 0.0, 0.0, 0.0)),    # C4'
            (10, (0.0, 0.0, 0.7, 0.0, 0.0)),   # O4'
            (11, (0.0, 0.0, 0.0, 0.0, 0.0)),   # C3'
            (12, (0.0, 0.0, 0.7, 0.0, 0.0)),   # O3'
            (13, (0.0, 0.0, 0.0, 0.0, 0.0)),   # C2'
            (14, (0.0, 1.0, 1.0, 0.0, 0.0)),   # O2' (2'-OH donor + acceptor!)
            (15, (0.0, 0.0, 0.0, 0.0, 0.0)),   # C1'
        ]
        for slot, ptuple in rna_specs:
            ok = m[:, slot]
            if ok.any():
                pts = c[ok, slot]
                xyz_parts.append(pts)
                prop_parts.append(pts.new_tensor(ptuple).expand(len(pts), 5))
                own_parts.append(idx_all[ok])
    if not xyz_parts:
        return (c.new_zeros((0, 3)), c.new_zeros((0, 5)),
                torch.zeros((0,), dtype=torch.long, device=device))
    return torch.cat(xyz_parts, 0), torch.cat(prop_parts, 0), torch.cat(own_parts, 0)


def _partner_specific_atom_cloud(
    partner_poly: Mapping[str, torch.Tensor],
    partner_kind: str,
    lib: ConformerLibrary,
    partner_tokens: torch.Tensor,
    partner_fixed: torch.Tensor,
    partner_design: torch.Tensor,
    partner_visible: torch.Tensor,
    partner_rank: torch.Tensor,
    partner_full_atoms: list[dict] | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build partner sidechain/base heavy atoms with per-atom causal rank metadata.

    - Fixed residues (``partner_fixed & ~partner_design``): use real crystal heavy
      atoms when ``partner_full_atoms`` is provided, otherwise canonical conformer 0;
      assigned ``avail_rank = -1`` (always causally visible to any target rank >= 0).
    - Decoded design residues (``partner_design & partner_visible``): reconstruct 3D
      sidechain/base conformer 0 from ``partner_tokens`` on safe frames (never
      reading native coordinates!), assigned ``avail_rank = partner_rank[j]``, so a
      target site ``i`` sees these atoms iff ``avail_rank < target_rank[i]``!
    - Undecoded / hidden residues: emit ZERO specific atoms.
    """
    device = partner_poly["coords"].device
    dtype = partner_poly["coords"].dtype
    n_p = len(partner_poly["coords"])
    if n_p == 0:
        return (torch.zeros((0, 3), device=device, dtype=dtype),
                torch.zeros((0, 5), device=device, dtype=dtype),
                torch.zeros((0,), dtype=torch.long, device=device),
                torch.zeros((0,), dtype=torch.long, device=device))

    origin, frame, frame_ok = (protein_backbone_frames(partner_poly) if partner_kind == "protein"
                               else rna_sugar_frames(partner_poly))
    c_local = (lib.p_coords if partner_kind == "protein" else lib.r_coords).to(device=device, dtype=dtype)
    c_mask = (lib.p_mask if partner_kind == "protein" else lib.r_mask).to(device=device)
    c_props = (lib.p_props if partner_kind == "protein" else lib.r_props).to(device=device, dtype=dtype)
    vocab = 20 if partner_kind == "protein" else 4

    fixed_mask = partner_fixed.to(device=device, dtype=torch.bool) & ~partner_design.to(device=device, dtype=torch.bool)
    decoded_mask = partner_design.to(device=device, dtype=torch.bool) & partner_visible.to(device=device, dtype=torch.bool)

    xyz_parts, prop_parts, rank_parts, own_parts = [], [], [], []

    # 1. Fixed residues: real full atoms if available, else conformer-0 fallback
    if fixed_mask.any():
        if partner_full_atoms is not None:
            fix_indices = torch.where(fixed_mask)[0].detach().cpu().tolist()
            tok_cpu = partner_tokens.detach().cpu().long().tolist()
            fx_xyz, fx_prop, fx_own = [], [], []
            for j in fix_indices:
                tok = tok_cpu[j]
                if not (0 <= tok < vocab):
                    continue
                rec = partner_full_atoms[j]
                letter = PROTEIN_ALPHABET[tok] if partner_kind == "protein" else RNA_ALPHABET[tok]
                for nm, coord in zip(rec["names"], rec["xyz"]):
                    if partner_kind == "protein" and (nm in PROTEIN_BACKBONE_NAMES or nm.startswith("OXT")):
                        continue
                    if partner_kind == "rna" and (nm in RNA_SAFE_NAMES or nm == "OP3"):
                        continue
                    q, d, a, ar = (protein_atom_physics(letter, nm) if partner_kind == "protein"
                                   else rna_atom_physics(letter, nm))
                    fx_xyz.append(torch.as_tensor(coord, dtype=dtype))
                    fx_prop.append((q, d, a, ar, 1.0))
                    fx_own.append(j)
            if fx_xyz:
                pts = torch.stack(fx_xyz).to(device=device, dtype=dtype)
                xyz_parts.append(pts)
                prop_parts.append(torch.tensor(fx_prop, device=device, dtype=dtype))
                rank_parts.append(torch.full((len(pts),), -1, device=device, dtype=torch.long))
                own_parts.append(torch.tensor(fx_own, device=device, dtype=torch.long))
        else:
            decoded_mask = decoded_mask | fixed_mask

    # 2. Reconstructed conformers for decoded design residues:
    #    - RNA bases are planar rigid rings anchored on known (C1', O4', C2'), so
    #      conformer 0 reconstructs base edge atoms to ~0.4 A accuracy!
    #    - Protein sidechains have 3-4 rotatable chi angles; placing one arbitrary
    #      rotamer for a decoded (non-fixed) protein creates false clashes for RNA.
    #      Instead, decoded protein residues emit a single smooth functional bead at
    #      their sidechain centroid (mean over M conformers) carrying residue net
    #      charge / donor / acceptor / aromaticity!
    recon_mask = decoded_mask & frame_ok
    if recon_mask.any():
        r_idx = torch.where(recon_mask)[0]
        toks = partner_tokens[r_idx].long().clamp(0, vocab - 1)
        is_fix_r = fixed_mask[r_idx]
        r_ranks = torch.where(is_fix_r, torch.full_like(partner_rank[r_idx], -1), partner_rank[r_idx].long())
        if partner_kind == "rna":
            loc0 = c_local[toks, 0]  # [R, S, 3] rigid base ring
            msk0 = c_mask[toks]      # [R, S]
            prp0 = c_props[toks]     # [R, S, 4]
            w0 = origin[r_idx, None, :] + torch.einsum("rij,rsj->rsi", frame[r_idx], loc0)
            r_ranks_exp = r_ranks[:, None].expand_as(msk0)[msk0]
            r_own_exp = r_idx[:, None].expand_as(msk0)[msk0]
            pts = w0[msk0]
            prp = prp0[msk0]
            spec_col = torch.ones((len(pts), 1), device=device, dtype=dtype)
            xyz_parts.append(pts)
            prop_parts.append(torch.cat([prp, spec_col], dim=-1))
            rank_parts.append(r_ranks_exp)
            own_parts.append(r_own_exp)
        else:
            # Soft functional bead at conformer-averaged functional centroid (no false steric clash!)
            has_sc = c_mask[toks].any(dim=-1)
            if has_sc.any():
                r_idx = r_idx[has_sc]
                toks = toks[has_sc]
                r_ranks = r_ranks[has_sc]
                msk_f = c_mask[toks].float()  # [R, S]
                denom = msk_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
                mean_loc = (c_local[toks].mean(dim=1) * msk_f.unsqueeze(-1)).sum(dim=1) / denom  # [R, 3]
                bead_xyz = origin[r_idx] + torch.einsum("rij,rj->ri", frame[r_idx], mean_loc)
                # Aggregate functional properties: net charge, max donor, max acceptor, any aromatic
                prp_tok = c_props[toks] * msk_f.unsqueeze(-1)
                net_q = prp_tok[:, :, 0].sum(dim=-1)
                max_d = prp_tok[:, :, 1].amax(dim=-1)
                max_a = prp_tok[:, :, 2].amax(dim=-1)
                any_ar = prp_tok[:, :, 3].amax(dim=-1)
                # Mark is_specific = 0.5 so soft beads contribute smooth H-bond/charge without hard vdW clash!
                spec_soft = torch.full_like(net_q, 0.5)
                xyz_parts.append(bead_xyz)
                prop_parts.append(torch.stack([net_q, max_d, max_a, any_ar, spec_soft], dim=-1))
                rank_parts.append(r_ranks)
                own_parts.append(r_idx)

    if not xyz_parts:
        return (torch.zeros((0, 3), device=device, dtype=dtype),
                torch.zeros((0, 5), device=device, dtype=dtype),
                torch.zeros((0,), dtype=torch.long, device=device),
                torch.zeros((0,), dtype=torch.long, device=device))
    return (torch.cat(xyz_parts, 0), torch.cat(prop_parts, 0),
            torch.cat(rank_parts, 0), torch.cat(own_parts, 0))


def compute_causal_candidate_physics(
    target_poly: Mapping[str, torch.Tensor],
    partner_poly: Mapping[str, torch.Tensor],
    target_side: str,
    lib: ConformerLibrary,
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
    """Vectorized GPU computation of [N_target, V, 12] causal candidate physics.

    Strictly causal per target site ``i``: partner specific atoms from residue ``j``
    are masked ON iff ``avail_rank == -1`` (genuinely fixed) or
    ``0 <= avail_rank < target_rank[i]`` (decoded strictly before ``i``).
    """
    device = target_poly["coords"].device
    dtype = target_poly["coords"].dtype
    n_target = len(target_poly["coords"])
    vocab = 20 if target_side == "protein" else 4
    other_side = "rna" if target_side == "protein" else "protein"

    feats = torch.zeros((n_target, vocab, CANDIDATE_PHYSICS_DIM), device=device, dtype=dtype)
    has_ev = torch.zeros((n_target,), device=device, dtype=torch.bool)
    if n_target == 0 or len(partner_poly["coords"]) == 0:
        return feats, has_ev

    origin, frame, frame_ok = (protein_backbone_frames(target_poly) if target_side == "protein"
                               else rna_sugar_frames(target_poly))
    safe_p_xyz, safe_p_prop, _ = _safe_polymer_atom_cloud(partner_poly, other_side)
    if len(safe_p_xyz) == 0:
        return feats, has_ev

    spec_xyz, spec_prop, spec_rank, _ = _partner_specific_atom_cloud(
        partner_poly, other_side, lib,
        partner_tokens=partner_tokens.to(device),
        partner_fixed=partner_fixed.to(device),
        partner_design=partner_design.to(device),
        partner_visible=partner_visible.to(device),
        partner_rank=partner_rank.to(device),
        partner_full_atoms=partner_full_atoms,
    )

    all_p_xyz = torch.cat([safe_p_xyz, spec_xyz], dim=0)
    all_p_prop = torch.cat([safe_p_prop, spec_prop], dim=0)
    # Safe atoms have avail_rank = -2 (always visible, even when target_rank == -1 or 0!)
    safe_ranks = torch.full((len(safe_p_xyz),), -2, device=device, dtype=torch.long)
    all_p_rank = torch.cat([safe_ranks, spec_rank], dim=0)

    # Active interface eligibility is determined ONLY from safe partner atoms (zero leakage!)
    # Measure from sidechain/base reach anchor (CB* for protein, glycosidic base zone for RNA)
    # so non-touching outer-shell residues (>8A from functional tip) receive exact-zero delta!
    if target_side == "protein":
        reach_anchor, reach_ok = virtual_cb(target_poly)
        reach_cutoff = 7.8
    else:
        reach_anchor = origin + 2.4 * frame[:, :, 0]
        reach_ok = frame_ok
        reach_cutoff = 8.5
    d_origin_safe = torch.cdist(reach_anchor, safe_p_xyz)
    active_mask = (d_origin_safe.amin(dim=-1) <= reach_cutoff) & frame_ok & reach_ok
    if site_indices is not None:
        focus = torch.zeros_like(active_mask)
        focus[site_indices.to(device=device, dtype=torch.long)] = True
        active_mask = active_mask & focus
    if not active_mask.any():
        return feats, has_ev
    has_ev = active_mask
    act_idx = torch.where(active_mask)[0]
    n_act = len(act_idx)

    act_origin = origin[act_idx]  # [A, 3]
    act_frame = frame[act_idx]    # [A, 3, 3]
    act_trank = target_rank.to(device)[act_idx].long()  # [A]

    # Per-(active site i, partner atom k) causal legality + 10.5A spatial cutoff
    d_act_all = torch.cdist(act_origin, all_p_xyz)  # [A, K_tot]
    causal_ok = (all_p_rank[None, :] == -2) | (all_p_rank[None, :] == -1) | (
        (all_p_rank[None, :] >= 0) & (act_trank[:, None] >= 0) & (all_p_rank[None, :] < act_trank[:, None])
    )
    eligible = causal_ok & (d_act_all <= 10.5)
    k_cap = min(max_partner_atoms_per_site, all_p_xyz.shape[0])
    d_masked = d_act_all.masked_fill(~eligible, 999.0)
    near_d, near_idx = torch.topk(d_masked, k_cap, dim=-1, largest=False)  # [A, K]
    near_valid = near_d <= 10.5  # [A, K]

    px = all_p_xyz[near_idx]     # [A, K, 3]
    pp = all_p_prop[near_idx]    # [A, K, 5]: q, D, A, Ar, is_spec

    # Own-backbone safe atoms for self-clash rotamer filtering (exclude |owner - i| <= 1)
    own_xyz, _, own_owner = _safe_polymer_atom_cloud(target_poly, target_side)
    d_own_all = torch.cdist(act_origin, own_xyz)
    not_bonded = (own_owner[None, :] - act_idx[:, None]).abs() > 1
    own_elig = not_bonded & (d_own_all <= 8.0)
    k_self = min(max_self_atoms_per_site, max(1, own_xyz.shape[0]))
    own_d, own_idx = torch.topk(d_own_all.masked_fill(~own_elig, 999.0), k_self, dim=-1, largest=False)
    own_valid = own_d <= 8.0
    ox = own_xyz[own_idx]  # [A, K_s, 3]

    c_local = (lib.p_coords if target_side == "protein" else lib.r_coords).to(device=device, dtype=dtype)
    c_mask = (lib.p_mask if target_side == "protein" else lib.r_mask).to(device=device)
    c_props = (lib.p_props if target_side == "protein" else lib.r_props).to(device=device, dtype=dtype)
    _, n_m, n_s, _ = c_local.shape
    atom_counts = c_mask.float().sum(dim=-1).clamp_min(1.0)  # [V]

    # Transform all [V, M, S] candidate conformers into world coords at all A active sites: [A, V, M, S, 3]
    world = act_origin[:, None, None, None, :] + torch.einsum("aij,vmsj->avmsi", act_frame, c_local)

    # Self-backbone clash [A, V, M]
    diff_self = world.reshape(n_act, -1, 1, 3) - ox[:, None, :, :]  # [A, V*M*S, K_s, 3]
    dist_self = torch.linalg.vector_norm(diff_self, dim=-1).reshape(n_act, vocab, n_m, n_s, k_self)
    valid_self = c_mask[None, :, None, :, None] & own_valid[:, None, None, None, :]
    dist_self = dist_self.masked_fill(~valid_self, 99.0)
    self_clash = (F.relu(2.35 - dist_self) ** 2).sum(dim=(-1, -2))  # [A, V, M]

    # Partner pairwise distances [A, V, M, S, K]
    diff_pair = world.reshape(n_act, -1, 1, 3) - px[:, None, :, :]  # [A, V*M*S, K, 3]
    dist_pair = torch.linalg.vector_norm(diff_pair, dim=-1).reshape(n_act, vocab, n_m, n_s, k_cap)
    valid_pair = c_mask[None, :, None, :, None] & near_valid[:, None, None, None, :]
    d_safe = dist_pair.masked_fill(~valid_pair, 99.0)

    is_spec = pp[:, None, None, None, :, 4]  # [A, 1, 1, 1, K] in {0.0, 0.5, 1.0}
    is_safe_atom = (is_spec < 0.1).float() * valid_pair.float()
    is_hard_spec_atom = (is_spec > 0.9).float() * valid_pair.float()
    is_any_spec_atom = (is_spec > 0.1).float() * valid_pair.float()

    # 0 & 1: Steric clashes (< 2.45 A) ONLY against true hard coordinates (safe + fixed/rigid, NOT soft beads!)
    overlap = F.relu(2.45 - d_safe) ** 2
    clash_safe = (overlap * is_safe_atom).sum(dim=(-1, -2))       # [A, V, M]
    clash_spec = (overlap * is_hard_spec_atom).sum(dim=(-1, -2))  # [A, V, M]

    # 2 & 3: Electrostatic attraction / repulsion (-q_c * q_p * bump)
    q_c = c_props[None, :, None, :, 0, None]
    q_p = pp[:, None, None, None, :, 0]
    elec_pair = -q_c * q_p * torch.exp(-((d_safe - 3.6) / 1.6) ** 2)
    elec_safe = (elec_pair * is_safe_atom).sum(dim=(-1, -2))
    elec_spec = (elec_pair * is_any_spec_atom).sum(dim=(-1, -2))

    # 4 & 5: Directional H-bond donor-acceptor match (2.95 A for hard atoms, wider 3.5A for soft bead)
    d_c = c_props[None, :, None, :, 1, None]
    a_c = c_props[None, :, None, :, 2, None]
    d_p = pp[:, None, None, None, :, 1]
    a_p = pp[:, None, None, None, :, 2]
    is_soft_spec_atom = ((is_spec > 0.1) & (is_spec < 0.9)).float() * valid_pair.float()
    hb_hard = (d_c * a_p + a_c * d_p) * torch.exp(-((d_safe - 2.95) / 0.55) ** 2)
    hb_soft = (d_c * a_p + a_c * d_p) * torch.exp(-((d_safe - 3.50) / 1.10) ** 2) * 0.5
    hb_safe = (hb_hard * is_safe_atom).sum(dim=(-1, -2))
    hb_spec = (hb_hard * is_hard_spec_atom + hb_soft * is_soft_spec_atom).sum(dim=(-1, -2))
    hb_total_pair = hb_hard * (is_safe_atom + is_hard_spec_atom) + hb_soft * is_soft_spec_atom

    # 6: Polar mismatch clash (donor-donor & acceptor-acceptor < 3.25 A on hard coords: Arg vs A/C, Glu vs G/U!)
    mm_kern = torch.exp(-((d_safe - 2.85) / 0.50) ** 2) * (d_safe < 3.5).float()
    polar_mismatch = ((d_c * d_p + a_c * a_p) * mm_kern * (is_safe_atom + is_hard_spec_atom)).sum(dim=(-1, -2))

    # 7: Buried unsatisfied polar penalty (polar candidate atom near non-polar partner carbon without H-bond)
    cand_polar = ((d_c + a_c) > 0.4).float()  # [1, V, 1, S, 1]
    part_nonpolar = ((d_p + a_p + pp[:, None, None, None, :, 0].abs()) < 0.1).float() * (is_safe_atom + is_hard_spec_atom)
    near_nonpolar = (part_nonpolar * (d_safe < 3.7).float()).sum(dim=-1)  # [A, V, M, S]
    has_hbond = (hb_total_pair.sum(dim=-1) > 0.25).float()  # [A, V, M, S]
    unsat_polar = (cand_polar.squeeze(-1) * (near_nonpolar > 0.5).float() * (1.0 - has_hbond)).sum(dim=-1)

    # 8 & 9: Per-atom normalized aromatic stacking & vdW contact (prevents purine>pyrimidine size bias!)
    ar_c = c_props[None, :, None, :, 3, None]
    ar_p = pp[:, None, None, None, :, 3]
    ar_Count = c_props[:, :, 3].sum(dim=-1).clamp_min(1.0)[None, :, None]
    arom = ((ar_c * ar_p * torch.exp(-((d_safe - 3.6) / 0.75) ** 2) * valid_pair.float()).sum(dim=(-1, -2))
            / ar_Count)
    vdw = ((torch.exp(-((d_safe - 3.65) / 0.85) ** 2) * valid_pair.float()).sum(dim=(-1, -2))
           / atom_counts[None, :, None].sqrt())

    # Select best sterically feasible rotamer per (site, candidate)
    utility = (
        1.5 * (elec_safe + elec_spec)
        + 1.3 * (hb_safe + hb_spec)
        + 0.8 * arom
        + 0.5 * vdw
        - 1.2 * polar_mismatch
        - 0.6 * unsat_polar
        - 4.0 * (clash_safe + clash_spec)
        - 3.0 * self_clash
    )
    best_m = utility.argmax(dim=-1)  # [A, V]
    a_grid = torch.arange(n_act, device=device)[:, None].expand(n_act, vocab)
    v_grid = torch.arange(vocab, device=device)[None, :].expand(n_act, vocab)

    # Anchor anionic electrostatic potential x candidate formal charge
    neg_pot = ((-pp[:, :, 0].clamp(max=0.0)) * torch.exp(-((near_d - 4.0) / 2.2) ** 2) * near_valid.float()).sum(dim=-1)
    cand_net_q = c_props[:, :, 0].sum(dim=-1)  # [V]

    act_feats = torch.stack([
        -clash_safe[a_grid, v_grid, best_m],
        -clash_spec[a_grid, v_grid, best_m],
        elec_safe[a_grid, v_grid, best_m],
        elec_spec[a_grid, v_grid, best_m],
        hb_safe[a_grid, v_grid, best_m],
        hb_spec[a_grid, v_grid, best_m],
        -polar_mismatch[a_grid, v_grid, best_m],
        -unsat_polar[a_grid, v_grid, best_m],
        arom[a_grid, v_grid, best_m],
        vdw[a_grid, v_grid, best_m],
        (self_clash < 0.15).float().mean(dim=-1),
        neg_pot[:, None] * cand_net_q[None, :],
    ], dim=-1)

    feats[act_idx] = act_feats
    return feats, has_ev

