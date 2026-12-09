"""Rotamer-free Sidechain Launch-Cone Physical Field for RNA under strict ``safe_only``.

Why guessing discrete 3D sidechain rotamers from protein backbone fails for RNA:
Long sidechains (Arg, Lys, Glu, Gln) have up to 4 chi torsion angles (~2.5-3.5 A
tip uncertainty when crystal sidechains are withheld under ``safe_only``).
Evaluating a sharp 0.6 A H-bond Gaussian on guessed rotamer coordinates produces
severe false clashes and false misses.

Instead, under ``safe_only`` the EXACT zero-error observables on protein residue
``p`` are:
  1. Exact mainchain amide ``N_p`` (donor, +0.28e) and carbonyl ``O_p``
     (acceptor, -0.50e) -> evaluated with sharp 0.60 A atomic kernels against
     candidate RNA base atoms!
  2. Exact sidechain launch origin ``CB*_p`` and unit launch axis
     ``u_sc = normalize(CB*_p - CA_p)`` -> evaluated with smooth sidechain-reach
     cone kernels ``reach_rbf(d) * max(0, cos_theta)^2`` coupled to the causally
     legal partner amino-acid chemistry expectation ``E_{a ~ q_p}[Chem(a)]``
     (exact ``one_hot`` when fixed/decoded, ``softmax(structure_only_logits)``
     when undecoded — zero distribution shift across ``rna_only``, ``joint``,
     ``global``, and ``interface_region``!).
"""
from __future__ import annotations

import math
from typing import Any, Mapping

import torch
from torch import nn
import torch.nn.functional as F

from .chemistry import PROTEIN_ALPHABET
from .inference import GenerationResult
from .physical_field import (
    _group_field_features,
    protein_backbone_frames,
    rna_sugar_frames,
    virtual_cb,
)
from .physical_field_v2 import (
    ConformerLibraryV2,
    compute_rna_stem_pairing_exposure,
)

RNA_CONE_PHYS_DIM = 14
RNA_CONE_ENV_DIM = 56

# Per-amino-acid sidechain functional chemistry table [20, 6]:
# [pos_charge, neg_charge, sc_donor, sc_acceptor, sc_aromatic, sc_reach_length_norm]
_AA_SC_CHEM = {
    "A": (0.0, 0.0, 0.0, 0.0, 0.0, 0.15),
    "C": (0.0, 0.0, 0.4, 0.0, 0.0, 0.35),
    "D": (0.0, 1.0, 0.0, 1.0, 0.0, 0.50),
    "E": (0.0, 1.0, 0.0, 1.0, 0.0, 0.70),
    "F": (0.0, 0.0, 0.0, 0.0, 1.0, 0.75),
    "G": (0.0, 0.0, 0.0, 0.0, 0.0, 0.00),
    "H": (0.3, 0.0, 0.8, 0.8, 1.0, 0.65),
    "I": (0.0, 0.0, 0.0, 0.0, 0.0, 0.45),
    "K": (1.0, 0.0, 1.0, 0.0, 0.0, 0.90),
    "L": (0.0, 0.0, 0.0, 0.0, 0.0, 0.50),
    "M": (0.0, 0.0, 0.0, 0.3, 0.0, 0.65),
    "N": (0.0, 0.0, 1.0, 1.0, 0.0, 0.50),
    "P": (0.0, 0.0, 0.0, 0.0, 0.0, 0.25),
    "Q": (0.0, 0.0, 1.0, 1.0, 0.0, 0.70),
    "R": (1.0, 0.0, 1.0, 0.0, 0.0, 1.00),
    "S": (0.0, 0.0, 1.0, 1.0, 0.0, 0.30),
    "T": (0.0, 0.0, 1.0, 1.0, 0.0, 0.35),
    "V": (0.0, 0.0, 0.0, 0.0, 0.0, 0.35),
    "W": (0.0, 0.0, 0.7, 0.0, 1.0, 0.90),
    "Y": (0.0, 0.0, 0.8, 0.8, 1.0, 0.85),
}
AA_CONE_CHEM_TABLE = torch.tensor(
    [_AA_SC_CHEM[a] for a in PROTEIN_ALPHABET], dtype=torch.float32
)  # [20, 6]


def causal_protein_partner_chemistry(
    protein_tokens: torch.Tensor,
    protein_fixed: torch.Tensor,
    protein_design: torch.Tensor,
    protein_visible: torch.Tensor,
    protein_rank: torch.Tensor,
    protein_struct_logits: torch.Tensor,
    target_rna_ranks: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-(rna_site j, prot_site p) causal chemistry [N_r, N_p, 6] & known flag [N_r, N_p]."""
    device = protein_tokens.device
    dtype = protein_struct_logits.dtype
    chem_table = AA_CONE_CHEM_TABLE.to(device=device, dtype=dtype)  # [20, 6]

    p_fix = protein_fixed.bool() & ~protein_design.bool()
    p_dec = protein_design.bool() & protein_visible.bool()
    known_1hot = F.one_hot(protein_tokens.long().clamp(0, 19), 20).to(dtype)
    known_chem = known_1hot @ chem_table  # [N_p, 6]

    struct_probs = F.softmax(protein_struct_logits.detach().to(dtype), dim=-1)
    unknown_chem = struct_probs @ chem_table  # [N_p, 6]

    # Causal visibility matrix [N_r, N_p]
    r_rk = target_rna_ranks.long()[:, None]   # [N_r, 1]
    p_rk = protein_rank.long()[None, :]       # [1, N_p]
    is_legal = p_fix[None, :] | (
        p_dec[None, :] & (p_rk >= 0) & (r_rk >= 0) & (p_rk < r_rk)
    )
    chem_pair = torch.where(is_legal.unsqueeze(-1), known_chem[None, :, :], unknown_chem[None, :, :])
    return chem_pair, is_legal.to(dtype)


def encode_rna_cone_env(
    rna: Mapping[str, torch.Tensor],
    protein: Mapping[str, torch.Tensor],
    *,
    protein_fixed: torch.Tensor,
    protein_tokens: torch.Tensor,
    protein_struct_logits: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute [N_r, 56] SE(3)-invariant rotamer-free cone environment for RNA."""
    device = rna["coords"].device
    dtype = rna["coords"].dtype
    n_r = len(rna["coords"])
    n_p = len(protein["coords"])
    if n_r == 0 or n_p == 0:
        return rna["coords"].new_zeros((n_r, RNA_CONE_ENV_DIM)), torch.zeros(n_r, dtype=torch.bool, device=device)

    r_origin, r_frame, r_ok = rna_sugar_frames(rna)
    pcb, pcb_ok = virtual_cb(protein)
    pc, pm = protein["coords"], protein["atom_mask"].bool()
    ca = pc[:, 1]
    sc_vec = pcb - ca
    sc_dir = sc_vec / torch.linalg.vector_norm(sc_vec, dim=-1, keepdim=True).clamp_min(1e-5)  # [N_p, 3]

    e1, e2 = r_frame[:, :, 0], r_frame[:, :, 1]
    probe_wc = r_origin + 3.6 * e1 - 0.1 * e2
    probe_hg = r_origin + 2.8 * e1 + 1.8 * e2
    probe_mn = r_origin + 1.8 * e1 - 1.7 * e2
    probe_st = r_origin + 2.4 * e1

    p_n_pts = pc[:, 0][pm[:, 0]]
    p_o_pts = pc[:, 3][pm[:, 3]]
    p_cb_pts = pcb[pcb_ok]
    p_all_safe = torch.cat([pc[pm], p_cb_pts], dim=0)

    centers2 = torch.tensor([3.0, 4.5], device=device, dtype=dtype)
    centers3 = torch.tensor([3.4, 5.0, 6.8], device=device, dtype=dtype)
    f_wc_n = _group_field_features(probe_wc, r_frame, r_ok, p_n_pts, centers2)   # 5
    f_wc_o = _group_field_features(probe_wc, r_frame, r_ok, p_o_pts, centers2)   # 5
    f_hg_n = _group_field_features(probe_hg, r_frame, r_ok, p_n_pts, centers2)   # 5
    f_hg_o = _group_field_features(probe_hg, r_frame, r_ok, p_o_pts, centers2)   # 5
    f_mn_n = _group_field_features(probe_mn, r_frame, r_ok, p_n_pts, centers2)   # 5
    f_mn_o = _group_field_features(probe_mn, r_frame, r_ok, p_o_pts, centers2)   # 5
    f_st_cb = _group_field_features(probe_st, r_frame, r_ok, p_cb_pts, centers3) # 6 -> 36

    if len(p_all_safe) > 0:
        d_rs = torch.cdist(probe_st, p_all_safe)
        r_has_ev = (d_rs.amin(dim=-1) <= 9.2) & r_ok
        burial = torch.stack([
            (d_rs <= 4.2).sum(-1).float().log1p(),
            (d_rs <= 6.2).sum(-1).float().log1p(),
            (d_rs <= 8.5).sum(-1).float().log1p(),
        ], dim=-1) * r_has_ev[:, None].float()  # 3 -> 39
    else:
        r_has_ev = torch.zeros(n_r, dtype=torch.bool, device=device)
        burial = r_origin.new_zeros((n_r, 3))

    # Static step-0 partner chemistry (fixed -> one_hot, unfixed -> structure_only probs!)
    chem_table = AA_CONE_CHEM_TABLE.to(device=device, dtype=dtype)
    known_c = F.one_hot(protein_tokens.to(device).long().clamp(0, 19), 20).to(dtype) @ chem_table
    unk_c = F.softmax(protein_struct_logits.to(device=device, dtype=dtype).detach(), -1) @ chem_table
    p_fix_b = protein_fixed.to(device).bool()
    stat_chem = torch.where(p_fix_b[:, None], known_c, unk_c)  # [N_p, 6]

    # Cone-weighted chemical flux onto WC, Hoogsteen, and Minor probes: 3 probes x 5 chem = 15 + fix_frac(1) + stem_exp(1) = 17 -> 39+17=56!
    probe_fluxes = []
    for prb in (probe_wc, probe_hg, probe_mn):
        disp = prb[:, None, :] - pcb[None, :, :]  # [N_r, N_p, 3]
        dist = torch.linalg.vector_norm(disp, dim=-1).clamp_min(1e-5)  # [N_r, N_p]
        unit_disp = disp / dist.unsqueeze(-1)
        cos_launch = (unit_disp * sc_dir[None, :, :]).sum(-1).clamp(min=0.0)  # [N_r, N_p]
        # Reach envelope peaks around 4.8 A from CB* along CA->CB* launch cone!
        cone_w = (
            torch.exp(-((dist - 4.8) / 1.8) ** 2)
            * (0.25 + 0.75 * (cos_launch ** 2))
            * (dist <= 8.5).float()
            * pcb_ok[None, :].float()
        )  # [N_r, N_p]
        flux = cone_w @ stat_chem[:, :5]  # [N_r, 5]: pos_q, neg_q, donor, acc, arom
        probe_fluxes.append(flux)

    d_st_cb = torch.cdist(probe_st, pcb)
    near_p = (d_st_cb <= 8.5) & pcb_ok[None, :]
    fix_frac = ((near_p.float() * p_fix_b.float()[None, :]).sum(-1) / near_p.float().sum(-1).clamp_min(1.0))[:, None]
    stem_exp = compute_rna_stem_pairing_exposure(rna)[:, None]

    env = torch.cat([f_wc_n, f_wc_o, f_hg_n, f_hg_o, f_mn_n, f_mn_o, f_st_cb, burial, *probe_fluxes, fix_frac, stem_exp], dim=-1)
    return env * r_has_ev[:, None].float(), r_has_ev


def compute_rna_cone_candidate_physics(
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
    site_indices: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute [N_r, 4, 16] rotamer-free cone + exact-mainchain candidate physics for RNA."""
    device = rna["coords"].device
    dtype = rna["coords"].dtype
    n_r = len(rna["coords"])
    n_p = len(protein["coords"])
    feats = torch.zeros((n_r, 4, RNA_CONE_PHYS_DIM), device=device, dtype=dtype)
    has_ev = torch.zeros((n_r,), device=device, dtype=torch.bool)
    rho = torch.zeros((n_r,), device=device, dtype=dtype)
    if n_r == 0 or n_p == 0:
        return feats, has_ev, rho

    r_origin, r_frame, r_ok = rna_sugar_frames(rna)
    reach_anchor = r_origin + 2.6 * r_frame[:, :, 0]

    pc, pm = protein["coords"], protein["atom_mask"].bool()
    pcb, pcb_ok = virtual_cb(protein)
    ca = pc[:, 1]
    sc_dir = (pcb - ca) / torch.linalg.vector_norm(pcb - ca, dim=-1, keepdim=True).clamp_min(1e-5)

    # Exact safe mainchain atoms (0.0 A coordinate error!)
    mc_parts, mc_props = [], []
    for slot, ptuple in ((0, (0.28, 1.0, 0.0)), (1, (0.0, 0.0, 0.0)), (2, (0.0, 0.0, 0.0)), (3, (-0.50, 0.0, 1.0))):
        ok = pm[:, slot]
        if ok.any():
            pts = pc[ok, slot]
            mc_parts.append(pts)
            mc_props.append(pts.new_tensor(ptuple).expand(len(pts), 3))  # esp_q, D, A
    if pcb_ok.any():
        pts = pcb[pcb_ok]
        mc_parts.append(pts)
        mc_props.append(pts.new_tensor((0.0, 0.0, 0.0)).expand(len(pts), 3))
    if not mc_parts:
        return feats, has_ev, rho
    mc_xyz = torch.cat(mc_parts, 0)
    mc_prp = torch.cat(mc_props, 0)

    if site_indices is not None:
        s_idx = site_indices.to(device=device, dtype=torch.long)
        sub_ok = (torch.cdist(reach_anchor[s_idx], mc_xyz).amin(-1) <= 7.5) & r_ok[s_idx]
        active = torch.zeros(n_r, dtype=torch.bool, device=device)
        active[s_idx] = sub_ok
        has_ev = active
    else:
        active = (torch.cdist(reach_anchor, mc_xyz).amin(-1) <= 7.5) & r_ok
        has_ev = active.clone()
    if not active.any():
        return feats, has_ev, rho

    act_idx = torch.where(active)[0]
    n_act = len(act_idx)

    # 1. Exact mainchain physics on [A, 4, M_r, S_r] base conformers
    r_local = lib.r_coords.to(device=device, dtype=dtype)  # [4, M, S, 3]
    r_mask = lib.r_mask.to(device=device)                  # [4, S]
    r_props = lib.r_props.to(device=device, dtype=dtype)   # [4, S, 5]: fq, eq, D, A, Ar
    _, n_m, n_s, _ = r_local.shape
    atom_cnt = r_mask.float().sum(-1).clamp_min(1.0)       # [4]

    world = r_origin[act_idx, None, None, None, :] + torch.einsum("aij,vmsj->avmsi", r_frame[act_idx], r_local)

    d_mc_all = torch.cdist(reach_anchor[act_idx], mc_xyz)
    k_mc = min(36, mc_xyz.shape[0])
    mcd, mci = torch.topk(d_mc_all.masked_fill(d_mc_all > 9.0, 999.0), k_mc, dim=-1, largest=False)
    mcv = mcd <= 9.0
    mx, mp = mc_xyz[mci], mc_prp[mci]  # [A, K_mc, 3]

    dist_mc = torch.linalg.vector_norm(world.reshape(n_act, -1, 1, 3) - mx[:, None], dim=-1).reshape(n_act, 4, n_m, n_s, k_mc)
    v_mc = r_mask[None, :, None, :, None] & mcv[:, None, None, None, :]
    ds_mc = dist_mc.masked_fill(~v_mc, 99.0)

    mc_clash = (F.relu(2.45 - ds_mc) ** 2 * v_mc.float()).sum((-1, -2))  # [A, 4, M]
    eq_b = r_props[None, :, None, :, 1, None]
    dc_b = r_props[None, :, None, :, 2, None]
    ac_b = r_props[None, :, None, :, 3, None]
    ar_b = r_props[None, :, None, :, 4, None]

    mc_esp = (-eq_b * mp[:, None, None, None, :, 0] * torch.exp(-((ds_mc - 3.15) / 0.80) ** 2) * v_mc.float()).sum((-1, -2))
    mc_hb_don = (dc_b * mp[:, None, None, None, :, 2] * torch.exp(-((ds_mc - 2.95) / 0.55) ** 2) * v_mc.float()).sum((-1, -2))
    mc_hb_acc = (ac_b * mp[:, None, None, None, :, 1] * torch.exp(-((ds_mc - 2.95) / 0.55) ** 2) * v_mc.float()).sum((-1, -2))
    mc_mm = ((dc_b * mp[:, None, None, None, :, 1] + ac_b * mp[:, None, None, None, :, 2])
             * torch.exp(-((ds_mc - 2.85) / 0.50) ** 2) * (ds_mc < 3.45).float() * v_mc.float()).sum((-1, -2))

    # 2. Rotamer-free Launch-Cone Physics against nearby Protein CB* residues!
    chem_all, legal_all = causal_protein_partner_chemistry(
        protein_tokens.to(device), protein_fixed.to(device), protein_design.to(device),
        protein_visible.to(device), protein_rank.to(device),
        protein_struct_logits.to(device), rna_rank.to(device)[act_idx],
    )  # [A, N_p, 6], [A, N_p]

    d_res = torch.cdist(reach_anchor[act_idx], pcb)  # [A, N_p]
    elig_p = (d_res <= 9.0) & pcb_ok[None, :]
    w_rho = torch.exp(-d_res / 3.0) * elig_p.float()
    rho_act = (w_rho * legal_all).sum(-1) / w_rho.sum(-1).clamp_min(1e-5)
    rho[act_idx] = rho_act

    k_p = min(16, n_p)
    pd, pi = torch.topk(d_res.masked_fill(~elig_p, 999.0), k_p, dim=-1, largest=False)
    pv = pd <= 9.0  # [A, K_p]
    cb_k = pcb[pi]  # [A, K_p, 3]
    udir_k = sc_dir[pi]  # [A, K_p, 3]
    chem_k = torch.gather(chem_all, 1, pi.unsqueeze(-1).expand(-1, -1, 6))  # [A, K_p, 6]
    leg_k = torch.gather(legal_all, 1, pi)  # [A, K_p]
    # Weight known/decoded partner chemistry at 1.0, structure-only expected chemistry at 0.45
    conf_k = (0.45 + 0.55 * leg_k) * pv.float()  # [A, K_p]

    # Vector from CB*_k to each candidate base atom [A, 4, M, S, K_p, 3]
    disp_cb = world[:, :, :, :, None, :] - cb_k[:, None, None, None, :, :]
    dist_cb = torch.linalg.vector_norm(disp_cb, dim=-1).clamp_min(1e-5)  # [A, 4, M, S, K_p]
    unit_cb = disp_cb / dist_cb.unsqueeze(-1)
    cos_cone = (unit_cb * udir_k[:, None, None, None, :, :]).sum(-1).clamp(min=0.0)  # [A, 4, M, S, K_p]

    valid_cb = r_mask[None, :, None, :, None].float() * conf_k[:, None, None, None, :]
    # Reach probability envelope: sidechains of reach r_len reach 2.8 + 2.8*r_len A from CB*!
    r_reach_center = 3.0 + 2.6 * chem_k[:, None, None, None, :, 5]  # [A, 1, 1, 1, K_p]
    cone_reach = (
        torch.exp(-((dist_cb - r_reach_center) / 1.45) ** 2)
        * (0.20 + 0.80 * (cos_cone ** 2))
        * valid_cb
    )  # [A, 4, M, S, K_p]

    pos_q_p = chem_k[:, None, None, None, :, 0]
    neg_q_p = chem_k[:, None, None, None, :, 1]
    don_p = chem_k[:, None, None, None, :, 2]
    acc_p = chem_k[:, None, None, None, :, 3]
    aro_p = chem_k[:, None, None, None, :, 4]

    # Cone electrostatic dipole match: +q_p loves -eq_b (G O6/N7, U O4!), -q_p loves +eq_b (A N6, C N4!)
    cone_elec = (-(pos_q_p - neg_q_p) * eq_b * cone_reach).sum((-1, -2))  # [A, 4, M]
    # Cone H-bond donor -> base acceptor (Arg/Lys/Asn/Gln -> O6/N7/O4/O2)
    cone_p_don_b_acc = (don_p * ac_b * cone_reach).sum((-1, -2))
    # Cone H-bond acceptor -> base donor (Asp/Glu/Asn/Gln -> N6/N4/N1/N2)
    cone_p_acc_b_don = (acc_p * dc_b * cone_reach).sum((-1, -2))
    # Cone polar mismatch penalty (Arg/Lys donor clashing with A-N6 / C-N4 donor; Asp/Glu clashing with O6/O4!)
    cone_mismatch = ((don_p * dc_b + acc_p * ac_b) * cone_reach).sum((-1, -2))
    # Cone Cation-Pi & Pi-Pi stacking (normalized per ring atom so purine/pyrimidine balanced!)
    cone_cat_pi = ((pos_q_p * ar_b * cone_reach).sum((-1, -2)) / atom_cnt[None, :, None])
    cone_pipi = ((aro_p * ar_b * cone_reach).sum((-1, -2)) / atom_cnt[None, :, None])

    # Steric crowding at short CB* distance (< 3.4 A favors smaller pyrimidines over bulky purines)
    short_crowd = (torch.exp(-((dist_cb - 2.8) / 0.8) ** 2) * valid_cb).sum((-1, -2))

    util = (
        1.4 * (mc_hb_don + mc_hb_acc) + 1.2 * mc_esp - 4.0 * mc_clash - 1.2 * mc_mm
        + 1.3 * cone_elec + 1.2 * (cone_p_don_b_acc + cone_p_acc_b_don)
        + 0.9 * cone_cat_pi + 0.8 * cone_pipi - 1.0 * cone_mismatch - 1.5 * short_crowd
    )
    bm = util.argmax(dim=-1)  # [A, 4]
    ag = torch.arange(n_act, device=device)[:, None].expand(n_act, 4)
    vg = torch.arange(4, device=device)[None, :].expand(n_act, 4)

    burial = (mcd <= 5.5).sum(-1).float().log1p()
    rel_size = (atom_cnt - atom_cnt.mean()) / atom_cnt.std().clamp_min(1.0)

    # Pure identity-neutral physical channels (zero keto/purine GC-composition bias!)
    act_f = torch.stack([
        -mc_clash[ag, vg, bm],
        mc_esp[ag, vg, bm],
        mc_hb_don[ag, vg, bm],
        mc_hb_acc[ag, vg, bm],
        -mc_mm[ag, vg, bm],
        cone_elec[ag, vg, bm],
        cone_p_don_b_acc[ag, vg, bm],
        cone_p_acc_b_don[ag, vg, bm],
        -cone_mismatch[ag, vg, bm],
        cone_cat_pi[ag, vg, bm],
        cone_pipi[ag, vg, bm],
        -short_crowd[ag, vg, bm],
        burial[:, None] * rel_size[None, :],
        rho_act[:, None].expand(n_act, 4),
    ], dim=-1)  # 14 channels!

    feats[act_idx] = act_f
    return feats, has_ev, rho


class DeepPhysV31Adapter(nn.Module):
    """Strict-safe-only bilateral adapter: v3 Protein + Rotamer-Free Launch-Cone RNA."""

    architecture_tag = "deep_phys_bilateral_v31"

    def __init__(
        self,
        lib: ConformerLibraryV2,
        *,
        hidden_dim: int = 128,
        protein_bottleneck: int = 32,
        rna_bottleneck: int = 16,
        phys_hidden: int = 28,
        protein_h_ratio: float = 0.28,
        rna_h_ratio: float = 0.18,
        protein_logit_bound: float = 2.0,
        rna_logit_bound: float = 1.25,
    ) -> None:
        super().__init__()
        from .deep_phys_v3 import (
            LatentEnvAdapterV3,
            P_ENV_V3_DIM,
            SharedCandidatePhysicsHeadV3,
        )

        self.register_buffer("lib_p_coords", lib.p_coords.clone())
        self.register_buffer("lib_p_mask", lib.p_mask.clone())
        self.register_buffer("lib_p_props", lib.p_props.clone())
        self.register_buffer("lib_r_coords", lib.r_coords.clone())
        self.register_buffer("lib_r_mask", lib.r_mask.clone())
        self.register_buffer("lib_r_props", lib.r_props.clone())

        self.protein_env = LatentEnvAdapterV3(
            env_dim=P_ENV_V3_DIM,
            prox_indices=[0, 1, 2, 3, 9, 10, 11, 12, 18, 19, 20, 21],
            burial_index=28,
            hidden_dim=hidden_dim,
            bottleneck=protein_bottleneck,
            max_shift_ratio=protein_h_ratio,
        )
        self.rna_env = LatentEnvAdapterV3(
            env_dim=RNA_CONE_ENV_DIM,
            prox_indices=[0, 1, 5, 6, 10, 11, 15, 16, 20, 21, 25, 26, 30, 31, 32],
            burial_index=37,
            hidden_dim=hidden_dim,
            bottleneck=rna_bottleneck,
            max_shift_ratio=rna_h_ratio,
        )
        self.protein_phys = SharedCandidatePhysicsHeadV3(
            vocab_size=20, hidden=phys_hidden, logit_bound=protein_logit_bound,
            stem_shield_strength=0.40, shield_pivot=0.80,
        )
        self.rna_phys = SharedCandidatePhysicsHeadV3(
            vocab_size=4, phys_dim=RNA_CONE_PHYS_DIM, hidden=phys_hidden,
            logit_bound=rna_logit_bound, stem_shield_strength=0.72, shield_pivot=0.64,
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
        rho: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Linear small-sample guard for tiny <=12-nt patches + causal partner visibility rho!
        len_factor = min(1.0, max(0.18, float(n_rna_design) / 16.0))
        out = r_stem_exp * len_factor
        if rho is not None:
            out = out * (0.28 + 0.72 * rho.clamp(0.0, 1.0))
        return out


@torch.no_grad()
def generate_deep_phys_v31_autoregressive(
    model: DeepPhysV31Adapter,
    batch: Mapping[str, Any],
    *,
    protein_poly: Mapping[str, torch.Tensor],
    rna_poly: Mapping[str, torch.Tensor],
    temperature: float = 0.0,
    seed: int = 0,
) -> GenerationResult:
    """100% ``safe_only`` generation with v3 Protein + Rotamer-Free Cone RNA."""
    from .deep_phys_v3 import (
        compute_causal_candidate_physics_v3,
        encode_interface_env_v3,
    )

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

    p_poly_dev = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in protein_poly.items()}
    r_poly_dev = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in rna_poly.items()}
    lib = model.conformer_library()
    n_rna_des = int(r_design.sum())

    # Structure-only protein logits (all sequence hidden -> 100% leak-free!)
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

    p_env, _, p_env_ev, _ = encode_interface_env_v3(
        p_poly_dev, r_poly_dev, lib,
        protein_fixed=p_fixed, rna_fixed=r_fixed,
        protein_tokens=p_tokens, rna_tokens=r_tokens,
    )
    r_env, r_env_ev = encode_rna_cone_env(
        r_poly_dev, p_poly_dev,
        protein_fixed=p_fixed, protein_tokens=p_tokens, protein_struct_logits=p_struct_lg,
    )
    r_stem_exp = compute_rna_stem_pairing_exposure(r_poly_dev)
    r_env_scale = model.rna_site_scale(r_stem_exp, n_rna_des, rho=r_env[:, -2])

    dh_p = model.protein_env(batch["protein_context"].h[0], p_env, p_env_ev)
    dh_r = model.rna_env(batch["rna_context"].h[0], r_env, r_env_ev) * r_env_scale[:, None]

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
        static_p = compute_causal_candidate_physics_v3(
            p_poly_dev, r_poly_dev, "protein", lib,
            target_rank=batch["protein_rank"], partner_tokens=r_tokens,
            partner_fixed=r_fixed, partner_design=r_design, partner_visible=r_fixed,
            partner_rank=batch["rna_rank"],
        )
    static_r = None
    if r_design.any() and not p_design.any():
        static_r = compute_rna_cone_candidate_physics(
            r_poly_dev, p_poly_dev, lib,
            rna_rank=batch["rna_rank"], protein_tokens=p_tokens,
            protein_fixed=p_fixed, protein_design=p_design, protein_visible=p_fixed,
            protein_rank=batch["protein_rank"], protein_struct_logits=p_struct_lg,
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
                    phys_all, ev_all, rho_all = static_p
                else:
                    r_vis_now = r_fixed | (r_done & r_design)
                    phys_all, ev_all, rho_all = compute_causal_candidate_physics_v3(
                        p_poly_dev, r_poly_dev, "protein", lib,
                        target_rank=batch["protein_rank"], partner_tokens=r_tokens,
                        partner_fixed=r_fixed, partner_design=r_design, partner_visible=r_vis_now,
                        partner_rank=batch["rna_rank"], site_indices=p_pos,
                    )
                step_lg, _ = model.protein_phys(base_lg, phys_all[pos : pos + 1], ev_all[pos : pos + 1], rho_all[pos : pos + 1])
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
                    phys_all, ev_all, rho_all = static_r
                else:
                    p_vis_now = p_fixed | (p_done & p_design)
                    phys_all, ev_all, rho_all = compute_rna_cone_candidate_physics(
                        r_poly_dev, p_poly_dev, lib,
                        rna_rank=batch["rna_rank"], protein_tokens=p_tokens,
                        protein_fixed=p_fixed, protein_design=p_design, protein_visible=p_vis_now,
                        protein_rank=batch["protein_rank"], protein_struct_logits=p_struct_lg,
                        site_indices=r_pos,
                    )
                _, r_delta = model.rna_phys(base_lg, phys_all[pos : pos + 1], ev_all[pos : pos + 1], rho_all[pos : pos + 1])
                dyn_sc = model.rna_site_scale(r_stem_exp[pos : pos + 1], n_rna_des, rho=rho_all[pos : pos + 1])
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

