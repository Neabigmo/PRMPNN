"""PRMPNN-vNext v3: 100% Strict-Safe-Only Symmetric Bilateral Deep-Physical Coupling.

Guarantees absolute Tier-A input fairness against DirectDualPrior:
- NEVER reads native crystal sidechain or base coordinates (``pay["atoms"]``)
  at inference or evaluation time, even for fixed partners!  Inputs are
  strictly identical to DirectDualPrior: safe backbone/sugar-phosphate
  ``BackboneRecord`` coordinates + causally visible token identities + masks/ranks.
- Solves the RNA recognition bottleneck under ``safe_only`` via three advances:
  1. Leontis-Westhof 4-probe nucleobase frame field (Hoogsteen edge, Watson-Crick
     edge, Minor-groove/sugar edge, and +/-e3 pi-stacking faces).
  2. Induced-fit sterically-filtered rotamer ensemble for fixed/decoded Protein
     partners: eliminates rotamers clashing with own backbone or RNA sugar-
     phosphate and retains the top-2 pocket-reaching feasible conformers.
  3. Per-site local causal partner visibility fraction ``rho_i in [0, 1]``
     (replacing the buggy whole-chain ``any(fixed)`` flag on local masks) +
     short-chain adaptive trust scaling for tiny RNA oligos.
"""
from __future__ import annotations

import math
from typing import Any, Mapping

import torch
from torch import nn
import torch.nn.functional as F

from .inference import GenerationResult
from .physical_field import (
    _group_field_features,
    protein_backbone_frames,
    rna_sugar_frames,
    virtual_cb,
)
from .physical_field_v2 import (
    CANDIDATE_PHYSICS_V2_DIM,
    ConformerLibraryV2,
    _safe_polymer_cloud_v2,
    compute_rna_stem_pairing_exposure,
)

P_ENV_V3_DIM = 48
R_ENV_V3_DIM = 64


def _induced_fit_protein_partner_atoms(
    protein_poly: Mapping[str, torch.Tensor],
    rna_poly: Mapping[str, torch.Tensor],
    lib: ConformerLibraryV2,
    protein_tokens: torch.Tensor,
    active_protein_mask: torch.Tensor,
    protein_ranks_for_cloud: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reconstruct top-2 non-clashing, RNA-reaching rotamers for active protein sites.

    100% ``safe_only``: uses ONLY ``protein_poly["coords"]``, ``rna_poly["coords"]``,
    ``protein_tokens`` at active (fixed or decoded) positions, and the fit-Train
    ``ConformerLibraryV2`` buffers.  Never reads crystal sidechain coordinates!
    """
    device = protein_poly["coords"].device
    dtype = protein_poly["coords"].dtype
    empty = (
        torch.zeros((0, 3), device=device, dtype=dtype),
        torch.zeros((0, 6), device=device, dtype=dtype),
        torch.zeros((0,), device=device, dtype=torch.long),
    )
    if len(protein_poly["coords"]) == 0 or len(rna_poly["coords"]) == 0 or not active_protein_mask.any():
        return empty

    p_origin, p_frame, p_ok = protein_backbone_frames(protein_poly)
    pcb, pcb_ok = virtual_cb(protein_poly)
    r_safe_xyz, _, _ = _safe_polymer_cloud_v2(rna_poly, "rna")
    if len(r_safe_xyz) == 0:
        return empty

    # Only reconstruct sidechains for protein residues within 10.5 A of RNA!
    near_rna = (torch.cdist(pcb, r_safe_xyz).amin(dim=-1) <= 10.5) & p_ok & pcb_ok
    keep_p = active_protein_mask.to(device=device, dtype=torch.bool) & near_rna
    if not keep_p.any():
        return empty

    p_idx = torch.where(keep_p)[0]
    toks = protein_tokens.to(device)[p_idx].long().clamp(0, 19)
    c_local = lib.p_coords.to(device=device, dtype=dtype)  # [20, M, S, 3]
    c_mask = lib.p_mask.to(device=device)                  # [20, S]
    c_props = lib.p_props.to(device=device, dtype=dtype)   # [20, S, 5]

    has_sc = c_mask[toks].any(dim=-1)
    if not has_sc.any():
        return empty
    p_idx = p_idx[has_sc]
    toks = toks[has_sc]
    ranks_sel = protein_ranks_for_cloud.to(device)[p_idx].long()

    n_sel = len(p_idx)
    n_m, n_s = c_local.shape[1], c_local.shape[2]
    loc = c_local[toks]      # [P, M, S, 3]
    msk = c_mask[toks]       # [P, S]
    prp = c_props[toks]      # [P, S, 5]
    world = p_origin[p_idx, None, None, :] + torch.einsum("pij,pmsj->pmsi", p_frame[p_idx], loc)

    # Filter out rotamers clashing with own protein backbone (|owner - p| > 1) or RNA safe sugar-phosphate!
    own_xyz, _, own_owner = _safe_polymer_cloud_v2(protein_poly, "protein")
    d_own = torch.cdist(p_origin[p_idx], own_xyz)
    own_elig = ((own_owner[None, :] - p_idx[:, None]).abs() > 1) & (d_own <= 7.5)
    k_s = min(24, max(1, own_xyz.shape[0]))
    od, oi = torch.topk(d_own.masked_fill(~own_elig, 999.0), k_s, dim=-1, largest=False)
    ov = od <= 7.5
    d_self = torch.linalg.vector_norm(world.reshape(n_sel, -1, 1, 3) - own_xyz[oi][:, None], dim=-1).reshape(n_sel, n_m, n_s, k_s)
    d_self = d_self.masked_fill(~(msk[:, None, :, None] & ov[:, None, None, :]), 99.0)
    clash_self = (F.relu(2.35 - d_self) ** 2).sum(dim=(-1, -2))  # [P, M]

    d_rna_p = torch.cdist(p_origin[p_idx], r_safe_xyz)
    k_r = min(32, max(1, r_safe_xyz.shape[0]))
    rd, ri = torch.topk(d_rna_p, k_r, dim=-1, largest=False)
    rv = rd <= 11.0
    d_rs = torch.linalg.vector_norm(world.reshape(n_sel, -1, 1, 3) - r_safe_xyz[ri][:, None], dim=-1).reshape(n_sel, n_m, n_s, k_r)
    d_rs = d_rs.masked_fill(~(msk[:, None, :, None] & rv[:, None, None, :]), 99.0)
    clash_rna = (F.relu(2.35 - d_rs) ** 2).sum(dim=(-1, -2))     # [P, M]

    # Prefer non-clashing rotamers whose tip approaches the RNA groove (3.2-6.5 A)
    min_to_rna = d_rs.amin(dim=(-1, -2))  # [P, M]
    reach_bonus = torch.exp(-((min_to_rna - 4.2) / 2.2) ** 2)
    rot_score = reach_bonus - 4.0 * clash_self - 3.5 * clash_rna  # [P, M]

    # Select top-2 compatible rotamers weighted by softmax probabilities!
    top_k = min(2, n_m)
    top_sc, top_m = torch.topk(rot_score, top_k, dim=-1)  # [P, 2]
    top_w = F.softmax(top_sc * 2.0, dim=-1)               # [P, 2]

    p_grid = torch.arange(n_sel, device=device)[:, None].expand(n_sel, top_k)
    chosen_xyz = world[p_grid, top_m]  # [P, 2, S, 3]
    msk_exp = msk[:, None, :].expand(n_sel, top_k, n_s)
    prp_exp = prp[:, None, :, :].expand(n_sel, top_k, n_s, 5) * top_w[:, :, None, None]
    rnk_exp = ranks_sel[:, None, None].expand(n_sel, top_k, n_s)

    pts = chosen_xyz[msk_exp]
    # Mark is_spec = 0.85: induced-fit ensembles contribute full ESP/H-bond/Cation-Pi & mild soft clash
    spec_col = torch.full((len(pts), 1), 0.85, device=device, dtype=dtype)
    return pts, torch.cat([prp_exp[msk_exp], spec_col], dim=-1), rnk_exp[msk_exp]


def _reconstructed_rna_partner_atoms(
    rna_poly: Mapping[str, torch.Tensor],
    lib: ConformerLibraryV2,
    rna_tokens: torch.Tensor,
    active_rna_mask: torch.Tensor,
    rna_ranks_for_cloud: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reconstruct rigid planar RNA nucleobases on safe sugar frames (zero native base coords!)."""
    device = rna_poly["coords"].device
    dtype = rna_poly["coords"].dtype
    empty = (
        torch.zeros((0, 3), device=device, dtype=dtype),
        torch.zeros((0, 6), device=device, dtype=dtype),
        torch.zeros((0,), device=device, dtype=torch.long),
    )
    if len(rna_poly["coords"]) == 0 or not active_rna_mask.any():
        return empty
    r_origin, r_frame, r_ok = rna_sugar_frames(rna_poly)
    keep = active_rna_mask.to(device=device, dtype=torch.bool) & r_ok
    if not keep.any():
        return empty
    r_idx = torch.where(keep)[0]
    toks = rna_tokens.to(device)[r_idx].long().clamp(0, 3)
    c_local = lib.r_coords.to(device=device, dtype=dtype)
    c_mask = lib.r_mask.to(device=device)
    c_props = lib.r_props.to(device=device, dtype=dtype)

    loc0 = c_local[toks, 0]
    msk0 = c_mask[toks]
    prp0 = c_props[toks]
    w0 = r_origin[r_idx, None, :] + torch.einsum("rij,rsj->rsi", r_frame[r_idx], loc0)
    rnks = rna_ranks_for_cloud.to(device)[r_idx].long()[:, None].expand_as(msk0)
    pts = w0[msk0]
    return pts, torch.cat([prp0[msk0], torch.ones((len(pts), 1), device=device, dtype=dtype)], dim=-1), rnks[msk0]


def encode_interface_env_v3(
    protein: Mapping[str, torch.Tensor],
    rna: Mapping[str, torch.Tensor],
    lib: ConformerLibraryV2,
    *,
    protein_fixed: torch.Tensor,
    rna_fixed: torch.Tensor,
    protein_tokens: torch.Tensor,
    rna_tokens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """100% ``safe_only`` SE(3)-invariant environment with 4-probe Leontis-Westhof RNA edges."""
    device = protein["coords"].device
    dtype = protein["coords"].dtype
    centers6 = torch.tensor([2.6, 3.6, 4.8, 6.2, 8.0, 10.2], device=device, dtype=dtype)
    centers3 = torch.tensor([2.9, 4.2, 5.8], device=device, dtype=dtype)
    centers2 = torch.tensor([3.1, 4.8], device=device, dtype=dtype)

    p_origin, p_frame, p_ok = protein_backbone_frames(protein)
    r_origin, r_frame, r_ok = rna_sugar_frames(rna)
    pcb, pcb_ok = virtual_cb(protein)

    rc, rm = rna["coords"], rna["atom_mask"].bool()
    r_po4_pts = torch.cat([rc[:, 4][rm[:, 4]], rc[:, 5][rm[:, 5]], rc[:, 6][rm[:, 6]]], dim=0)
    r_rib_pts = torch.cat([rc[:, 14][rm[:, 14]], rc[:, 10][rm[:, 10]], rc[:, 12][rm[:, 12]]], dim=0)
    r_glyc_zone = (r_origin + 2.6 * r_frame[:, :, 0])[r_ok]
    r_all_safe = rc[rm]

    pc, pm = protein["coords"], protein["atom_mask"].bool()
    p_cb_pts = pcb[pcb_ok]
    p_n_pts = pc[:, 0][pm[:, 0]]
    p_o_pts = pc[:, 3][pm[:, 3]]
    p_all_safe = torch.cat([pc[pm], p_cb_pts], dim=0)

    # --- Protein Environment [N_p, 48] ---
    p_f1 = _group_field_features(pcb, p_frame, p_ok & pcb_ok, r_po4_pts, centers6)
    p_f2 = _group_field_features(pcb, p_frame, p_ok & pcb_ok, r_rib_pts, centers6)
    p_f3 = _group_field_features(pcb, p_frame, p_ok & pcb_ok, r_glyc_zone, centers6)

    if len(r_all_safe) > 0 and len(p_origin) > 0:
        d_ps = torch.cdist(pcb, r_all_safe)
        p_has_ev = (d_ps.amin(dim=-1) <= 10.5) & p_ok & pcb_ok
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

    # Fixed RNA reconstructed base field (strictly safe_only!)
    r_fix_xyz, r_fix_prop, _ = _reconstructed_rna_partner_atoms(
        rna, lib, rna_tokens, rna_fixed, torch.full((len(r_origin),), -1, device=device, dtype=torch.long)
    )
    r_don_xyz = r_fix_xyz[r_fix_prop[:, 2] > 0.5] if len(r_fix_xyz) else r_fix_xyz
    r_acc_xyz = r_fix_xyz[r_fix_prop[:, 3] > 0.5] if len(r_fix_xyz) else r_fix_xyz
    p_fix_don = _group_field_features(pcb, p_frame, p_ok & pcb_ok, r_don_xyz, centers3)
    p_fix_acc = _group_field_features(pcb, p_frame, p_ok & pcb_ok, r_acc_xyz, centers6)
    # Local fraction of nearby RNA nucleotides that are fixed!
    if len(r_origin) > 0 and len(p_origin) > 0:
        d_pr_c1 = torch.cdist(pcb, r_origin)
        near_r = d_pr_c1 <= 9.5
        p_local_fix_frac = (
            (near_r.float() * rna_fixed.to(device).float()[None, :]).sum(-1)
            / near_r.float().sum(-1).clamp_min(1.0)
        )[:, None] * p_has_ev[:, None].float()
    else:
        p_local_fix_frac = p_origin.new_zeros((len(p_origin), 1))
    p_env = torch.cat([p_f1, p_f2, p_f3, p_burial, p_no, p_fix_don, p_fix_acc, p_local_fix_frac], dim=-1)
    p_env = p_env * p_has_ev[:, None].float()

    # --- RNA 4-Probe Leontis-Westhof Environment [N_r, 64] ---
    e1, e2, e3 = r_frame[:, :, 0], r_frame[:, :, 1], r_frame[:, :, 2]
    probe_wc = r_origin + 3.6 * e1 - 0.1 * e2         # Watson-Crick edge
    probe_hoog = r_origin + 2.8 * e1 + 1.8 * e2       # Hoogsteen / C6-C4 edge
    probe_minor = r_origin + 1.8 * e1 - 1.7 * e2      # Minor-groove / N2-O2 edge
    probe_stack = r_origin + 2.4 * e1                  # Aromatic ring center

    # Safe backbone contacts to each specific base edge:
    # WC -> N(donor, 5), O(acc, 5); Hoog -> N(5), O(5); Minor -> N(5), O(5); Stack -> CB*(6) = 36 dims
    r_wc_n = _group_field_features(probe_wc, r_frame, r_ok, p_n_pts, centers2)       # 5
    r_wc_o = _group_field_features(probe_wc, r_frame, r_ok, p_o_pts, centers2)       # 5
    r_hg_n = _group_field_features(probe_hoog, r_frame, r_ok, p_n_pts, centers2)     # 5
    r_hg_o = _group_field_features(probe_hoog, r_frame, r_ok, p_o_pts, centers2)     # 5
    r_mn_n = _group_field_features(probe_minor, r_frame, r_ok, p_n_pts, centers2)    # 5
    r_mn_o = _group_field_features(probe_minor, r_frame, r_ok, p_o_pts, centers2)    # 5
    r_st_cb = _group_field_features(probe_stack, r_frame, r_ok, p_cb_pts, centers3)  # 6 -> sum = 36

    if len(p_all_safe) > 0 and len(r_origin) > 0:
        d_rs = torch.cdist(probe_stack, p_all_safe)
        r_has_ev = (d_rs.amin(dim=-1) <= 9.5) & r_ok
        r_burial = torch.stack([
            (d_rs <= 4.2).sum(-1).float().log1p(),
            (d_rs <= 6.2).sum(-1).float().log1p(),
            (d_rs <= 8.8).sum(-1).float().log1p(),
        ], dim=-1) * r_has_ev[:, None].float()
    else:
        r_has_ev = torch.zeros(len(r_origin), dtype=torch.bool, device=device)
        r_burial = r_origin.new_zeros((len(r_origin), 3))

    # Fixed Protein induced-fit sidechain fields to Hoogsteen / WC / Minor / Stack!
    p_fix_xyz, p_fix_prop, _ = _induced_fit_protein_partner_atoms(
        protein, rna, lib, protein_tokens, protein_fixed,
        torch.full((len(p_origin),), -1, device=device, dtype=torch.long),
    )
    if len(p_fix_xyz) > 0:
        p_don_pts = p_fix_xyz[(p_fix_prop[:, 2] > 0.3) | (p_fix_prop[:, 0] > 0.15)]
        p_acc_pts = p_fix_xyz[(p_fix_prop[:, 3] > 0.3) | (p_fix_prop[:, 0] < -0.15)]
        p_cat_ar = p_fix_xyz[(p_fix_prop[:, 4] > 0.3) | (p_fix_prop[:, 0] > 0.25)]
    else:
        p_don_pts = p_acc_pts = p_cat_ar = p_fix_xyz

    r_fx_wc_d = _group_field_features(probe_wc, r_frame, r_ok, p_don_pts, centers2)     # 5
    r_fx_wc_a = _group_field_features(probe_wc, r_frame, r_ok, p_acc_pts, centers2)     # 5
    r_fx_hg_d = _group_field_features(probe_hoog, r_frame, r_ok, p_don_pts, centers2)   # 5
    r_fx_hg_a = _group_field_features(probe_hoog, r_frame, r_ok, p_acc_pts, centers2)   # 5
    r_fx_st = _group_field_features(probe_stack, r_frame, r_ok, p_cat_ar, centers2)[: , :4]  # 4 -> 36+3+24 = 63

    if len(p_origin) > 0 and len(r_origin) > 0:
        d_rp_cb = torch.cdist(probe_stack, pcb)
        near_p = d_rp_cb <= 9.0
        r_local_fix_frac = (
            (near_p.float() * protein_fixed.to(device).float()[None, :]).sum(-1)
            / near_p.float().sum(-1).clamp_min(1.0)
        )[:, None] * r_has_ev[:, None].float()
    else:
        r_local_fix_frac = r_origin.new_zeros((len(r_origin), 1))

    r_env = torch.cat([
        r_wc_n, r_wc_o, r_hg_n, r_hg_o, r_mn_n, r_mn_o, r_st_cb,
        r_burial, r_fx_wc_d, r_fx_wc_a, r_fx_hg_d, r_fx_hg_a, r_fx_st, r_local_fix_frac,
    ], dim=-1)  # 64 dims!
    r_env = r_env * r_has_ev[:, None].float()
    return p_env, r_env, p_has_ev, r_has_ev


def compute_causal_candidate_physics_v3(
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
    site_indices: torch.Tensor | None = None,
    max_partner_atoms_per_site: int = 56,
    max_self_atoms_per_site: int = 32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """100% ``safe_only`` [N_target, V, 15] physics + per-site causal visibility ``rho`` [N_target].

    Uses induced-fit rotamer ensembles for fixed/decoded Protein partners and
    rigid sugar-frame base rings for fixed/decoded RNA partners — NEVER reading
    native crystal sidechain or base coordinates!
    """
    device = target_poly["coords"].device
    dtype = target_poly["coords"].dtype
    n_target = len(target_poly["coords"])
    vocab = 20 if target_side == "protein" else 4
    other_side = "rna" if target_side == "protein" else "protein"

    feats = torch.zeros((n_target, vocab, CANDIDATE_PHYSICS_V2_DIM), device=device, dtype=dtype)
    has_ev = torch.zeros((n_target,), device=device, dtype=torch.bool)
    rho = torch.zeros((n_target,), device=device, dtype=dtype)
    if n_target == 0 or len(partner_poly["coords"]) == 0:
        return feats, has_ev, rho

    origin, frame, frame_ok = (protein_backbone_frames(target_poly) if target_side == "protein"
                               else rna_sugar_frames(target_poly))
    safe_xyz, safe_prop, safe_owner = _safe_polymer_cloud_v2(partner_poly, other_side)
    if len(safe_xyz) == 0:
        return feats, has_ev, rho

    p_fix = partner_fixed.to(device=device, dtype=torch.bool) & ~partner_design.to(device=device, dtype=torch.bool)
    p_dec = partner_design.to(device=device, dtype=torch.bool) & partner_visible.to(device=device, dtype=torch.bool)
    p_active = p_fix | p_dec
    cloud_ranks = torch.where(p_fix, torch.full_like(partner_rank.to(device), -1), partner_rank.to(device).long())

    if other_side == "rna":
        spec_xyz, spec_prop, spec_rank = _reconstructed_rna_partner_atoms(
            partner_poly, lib, partner_tokens, p_active, cloud_ranks
        )
    else:
        spec_xyz, spec_prop, spec_rank = _induced_fit_protein_partner_atoms(
            partner_poly, target_poly, lib, partner_tokens, p_active, cloud_ranks
        )

    all_xyz = torch.cat([safe_xyz, spec_xyz], 0)
    all_prop = torch.cat([safe_prop, spec_prop], 0)
    all_rank = torch.cat([torch.full((len(safe_xyz),), -2, device=device, dtype=torch.long), spec_rank], 0)

    if target_side == "protein":
        reach_anchor, reach_ok = virtual_cb(target_poly)
        reach_cutoff = 7.8
        partner_res_anchor, _ = rna_sugar_frames(partner_poly)[:2]
        partner_res_anchor = partner_poly["coords"][:, 15]
    else:
        reach_anchor = origin + 2.6 * frame[:, :, 0]
        reach_ok = frame_ok
        reach_cutoff = 7.4
        partner_res_anchor, _ = virtual_cb(partner_poly)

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
        return feats, has_ev, rho

    act_idx = torch.where(active_mask)[0]
    n_act = len(act_idx)
    act_origin, act_frame = origin[act_idx], frame[act_idx]
    act_trank = target_rank.to(device)[act_idx].long()

    # Exact per-site local causal partner visibility fraction rho_i in [0, 1]!
    d_res = torch.cdist(reach_anchor[act_idx], partner_res_anchor)  # [A, N_partner]
    near_res = d_res <= 8.8
    w_res = torch.exp(-d_res / 3.0) * near_res.float()
    res_legal = p_fix[None, :] | (
        p_dec[None, :] & (cloud_ranks[None, :] >= 0) & (act_trank[:, None] >= 0) & (cloud_ranks[None, :] < act_trank[:, None])
    )
    rho_act = (w_res * res_legal.float()).sum(dim=-1) / w_res.sum(dim=-1).clamp_min(1e-5)
    rho[act_idx] = rho_act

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
    atom_cnt = c_mask.float().sum(-1).clamp_min(1.0)

    world = act_origin[:, None, None, None, :] + torch.einsum("aij,vmsj->avmsi", act_frame, c_local)
    d_self = torch.linalg.vector_norm(world.reshape(n_act, -1, 1, 3) - ox[:, None], dim=-1).reshape(n_act, vocab, n_m, n_s, k_self)
    d_self = d_self.masked_fill(~(c_mask[None, :, None, :, None] & own_v[:, None, None, None, :]), 99.0)
    self_clash = (F.relu(2.35 - d_self) ** 2).sum((-1, -2))

    d_pair = torch.linalg.vector_norm(world.reshape(n_act, -1, 1, 3) - px[:, None], dim=-1).reshape(n_act, vocab, n_m, n_s, k_cap)
    vp = c_mask[None, :, None, :, None] & near_v[:, None, None, None, :]
    ds = d_pair.masked_fill(~vp, 99.0)

    is_spec = pp[:, None, None, None, :, 5]
    w_safe = (is_spec < 0.1).float() * vp.float()
    w_spec = is_spec * vp.float()  # 1.0 for rigid RNA base, 0.85 * rotamer_prob for induced-fit protein!
    w_tot = w_safe + w_spec

    ov = F.relu(2.40 - ds) ** 2
    clash_safe = (ov * w_safe).sum((-1, -2))
    # Milder clash weight (0.4x) on reconstructed conformers since rotamers have ~0.5A uncertainty
    clash_spec = (ov * w_spec * (0.8 if target_side == "protein" else 0.35)).sum((-1, -2))

    fq_c = c_props[None, :, None, :, 0, None]
    fq_p = pp[:, None, None, None, :, 0]
    coulomb = (-fq_c * fq_p * torch.exp(-((ds - 3.6) / 1.65) ** 2) * w_tot).sum((-1, -2))

    eq_c = c_props[None, :, None, :, 1, None]
    eq_p = pp[:, None, None, None, :, 1]
    esp_k = torch.exp(-((ds - 3.20) / 0.85) ** 2)
    esp_safe = (-eq_c * eq_p * esp_k * w_safe).sum((-1, -2))
    esp_spec = (-eq_c * eq_p * esp_k * w_spec).sum((-1, -2))

    ar_c = c_props[None, :, None, :, 4, None]
    ar_p = pp[:, None, None, None, :, 4]
    cat_pi_pair = (fq_c.clamp(min=0.0) * ar_p + ar_c * fq_p.clamp(min=0.0)) * torch.exp(-((ds - 3.75) / 0.85) ** 2)
    cat_pi = (cat_pi_pair * w_tot).sum((-1, -2)) / atom_cnt[None, :, None].sqrt()

    dc = c_props[None, :, None, :, 2, None]
    ac = c_props[None, :, None, :, 3, None]
    dp = pp[:, None, None, None, :, 2]
    ap = pp[:, None, None, None, :, 3]
    hb_k = torch.exp(-((ds - 3.00) / 0.65) ** 2)
    hb_safe = ((dc * ap + ac * dp) * hb_k * w_safe).sum((-1, -2))
    hb_spec = ((dc * ap + ac * dp) * hb_k * w_spec).sum((-1, -2))
    hb_tot = (dc * ap + ac * dp) * hb_k * w_tot

    mm = ((dc * dp + ac * ap) * torch.exp(-((ds - 2.85) / 0.55) ** 2) * (ds < 3.5).float() * w_tot).sum((-1, -2))

    cand_pol = ((dc + ac) > 0.4).float()
    part_np = ((dp + ap + pp[:, None, None, None, :, 1].abs()) < 0.12).float() * w_safe
    unsat = (cand_pol.squeeze(-1) * ((part_np * (ds < 3.7).float()).sum(-1) > 0.5).float() * (1.0 - (hb_tot.sum(-1) > 0.22).float())).sum(-1)

    ar_norm = c_props[:, :, 4].sum(-1).clamp_min(1.0)[None, :, None]
    pipi = ((ar_c * ar_p * torch.exp(-((ds - 3.6) / 0.75) ** 2) * w_tot).sum((-1, -2)) / ar_norm)
    vdw = ((torch.exp(-((ds - 3.65) / 0.85) ** 2) * w_tot).sum((-1, -2)) / atom_cnt[None, :, None].sqrt())

    utility = (
        1.2 * coulomb + 1.15 * (esp_safe + esp_spec) + 1.35 * (hb_safe + hb_spec)
        + 1.0 * cat_pi + 0.8 * pipi + 0.4 * vdw
        - 1.15 * mm - 0.5 * unsat - 4.0 * (clash_safe + clash_spec) - 3.0 * self_clash
    )
    bm = utility.argmax(-1)
    ag = torch.arange(n_act, device=device)[:, None].expand(n_act, vocab)
    vg = torch.arange(vocab, device=device)[None, :].expand(n_act, vocab)

    neg_pot = ((-pp[:, :, 0].clamp(max=0.0)) * torch.exp(-((near_d - 4.0) / 2.2) ** 2) * near_v.float()).sum(-1)
    formal_net_q = c_props[:, :, 0].sum(-1)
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
    return feats, has_ev, rho


class LatentEnvAdapterV3(nn.Module):
    """Flexible-dim SE(3)-invariant latent structural adapter with proximity envelope."""

    def __init__(
        self,
        env_dim: int,
        prox_indices: list[int],
        burial_index: int,
        hidden_dim: int = 128,
        bottleneck: int = 32,
        h_proj_dim: int = 16,
        max_shift_ratio: float = 0.28,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.env_dim = int(env_dim)
        self.prox_indices = list(prox_indices)
        self.burial_index = int(burial_index)
        self.max_shift_ratio = float(max_shift_ratio)
        self.register_buffer("env_std", torch.ones(env_dim))
        self.h_proj = nn.Linear(hidden_dim, h_proj_dim)
        self.net = nn.Sequential(
            nn.Linear(env_dim + h_proj_dim, bottleneck),
            nn.SiLU(),
            nn.Linear(bottleneck, bottleneck),
            nn.SiLU(),
            nn.Linear(bottleneck, hidden_dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(
        self,
        h_struct: torch.Tensor,
        env_features: torch.Tensor,
        has_evidence: torch.Tensor,
    ) -> torch.Tensor:
        if len(h_struct) == 0:
            return torch.zeros_like(h_struct)
        norm_env = (env_features / self.env_std.clamp_min(0.05)).clamp(-6.0, 6.0)
        h_norm = F.layer_norm(h_struct.detach(), (self.hidden_dim,))
        raw = self.net(torch.cat([norm_env, self.h_proj(h_norm)], dim=-1))
        node_norm = h_struct.detach().norm(dim=-1, keepdim=True).clamp_min(1e-3)
        cap = self.max_shift_ratio * node_norm / math.sqrt(self.hidden_dim)
        prox = (
            env_features[:, self.prox_indices].amax(dim=-1, keepdim=True)
            + 0.4 * env_features[:, self.burial_index : self.burial_index + 1]
        ).clamp(0.0, 1.0)
        delta = cap * torch.tanh(raw / cap.clamp_min(1e-4))
        return delta * prox.to(delta.dtype) * has_evidence[:, None].to(delta.dtype)


class SharedCandidatePhysicsHeadV3(nn.Module):
    """Per-candidate Z-score physical scorer conditioned on local causal visibility ``rho``."""

    def __init__(
        self,
        vocab_size: int,
        phys_dim: int = CANDIDATE_PHYSICS_V2_DIM,
        hidden: int = 28,
        logit_bound: float = 2.0,
        stem_shield_strength: float = 0.55,
        shield_pivot: float = 0.72,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.phys_dim = int(phys_dim)
        self.logit_bound = float(logit_bound)
        self.stem_shield_strength = float(stem_shield_strength)
        self.shield_pivot = float(shield_pivot)
        self.register_buffer("phys_mean", torch.zeros(vocab_size, phys_dim))
        self.register_buffer("phys_std", torch.ones(vocab_size, phys_dim))
        # 15 centered + 5 abs [0,1,8,9,12] + 4 prior + 1 local rho = 25
        in_dim = phys_dim + 5 + 4 + 1
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(
        self,
        base_logits: torch.Tensor,
        phys_features: torch.Tensor,
        has_evidence: torch.Tensor,
        rho: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if len(base_logits) == 0:
            return base_logits, torch.zeros_like(base_logits)
        vocab = base_logits.shape[-1]
        norm_p = ((phys_features - self.phys_mean[None, :, :])
                  / self.phys_std[None, :, :].clamp_min(0.05)).clamp(-6.0, 6.0)
        centered_p = norm_p - norm_p.mean(dim=-2, keepdim=True)
        abs_p = norm_p[:, :, [0, 1, 8, 9, 12]]

        det = base_logits.detach()
        probs = F.softmax(det, dim=-1)
        logp = F.log_softmax(det, dim=-1)
        margin = (det - det.max(dim=-1, keepdim=True).values).clamp(min=-8.0)
        entropy = -(probs * logp).sum(dim=-1, keepdim=True).expand(-1, vocab) / math.log(max(vocab, 2))
        rho_feat = rho[:, None, None].expand(-1, vocab, 1).to(centered_p.dtype)

        prior_ctx = torch.stack([probs, logp.clamp(min=-8.0) / 4.0, margin / 4.0, entropy], dim=-1)
        x = torch.cat([centered_p, abs_p, prior_ctx, rho_feat], dim=-1)
        raw = self.net(x).squeeze(-1)
        raw = raw - raw.mean(dim=-1, keepdim=True)

        pmax = probs.max(dim=-1, keepdim=True).values
        span = max(1.0 - self.shield_pivot, 0.05)
        shield = (1.0 - self.stem_shield_strength * (F.relu(pmax - self.shield_pivot) / span).pow(2)).clamp(
            1.0 - self.stem_shield_strength, 1.0
        )
        delta = self.logit_bound * torch.tanh(raw / self.logit_bound) * shield
        delta = delta * has_evidence[:, None].to(delta.dtype)
        return base_logits + delta, delta


class DeepPhysV3Adapter(nn.Module):
    """Symmetric strict-safe-only bilateral adapter (zero native sidechain/base inputs)."""

    architecture_tag = "deep_phys_bilateral_v3"

    def __init__(
        self,
        lib: ConformerLibraryV2,
        *,
        hidden_dim: int = 128,
        protein_bottleneck: int = 32,
        rna_bottleneck: int = 16,
        phys_hidden: int = 28,
        protein_h_ratio: float = 0.28,
        rna_h_ratio: float = 0.16,
        protein_logit_bound: float = 2.0,
        rna_logit_bound: float = 1.15,
        rna_min_rho_scale: float = 0.35,
    ) -> None:
        super().__init__()
        self.rna_min_rho_scale = float(rna_min_rho_scale)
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
        # RNA 64-dim env: RBF bins sit at offsets 0,1, 5,6, 10,11, 15,16, 20,21, 25,26, 30,31,32; burial at 37
        self.rna_env = LatentEnvAdapterV3(
            env_dim=R_ENV_V3_DIM,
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
            vocab_size=4, hidden=phys_hidden, logit_bound=rna_logit_bound,
            stem_shield_strength=0.75, shield_pivot=0.62,
        )

    def conformer_library(self) -> ConformerLibraryV2:
        return ConformerLibraryV2(
            self.lib_p_coords, self.lib_p_mask, self.lib_p_props,
            self.lib_r_coords, self.lib_r_mask, self.lib_r_props,
        )

    def rna_site_scale(
        self,
        r_stem_exp: torch.Tensor,
        rho_or_fix_frac: torch.Tensor,
        n_rna_design: int,
    ) -> torch.Tensor:
        """Per-nucleotide adaptive trust scale combining stem shield, local partner rho, and length."""
        rho_factor = self.rna_min_rho_scale + (1.0 - self.rna_min_rho_scale) * rho_or_fix_frac.clamp(0.0, 1.0)
        len_factor = min(1.0, max(0.45, math.sqrt(max(n_rna_design, 1) / 14.0)))
        return r_stem_exp * rho_factor * len_factor


@torch.no_grad()
def generate_deep_phys_v3_autoregressive(
    model: DeepPhysV3Adapter,
    batch: Mapping[str, Any],
    *,
    protein_poly: Mapping[str, torch.Tensor],
    rna_poly: Mapping[str, torch.Tensor],
    temperature: float = 0.0,
    seed: int = 0,
) -> GenerationResult:
    """100% ``safe_only`` exact greedy/sampled generation (zero crystal sidechains/bases!)."""
    model.eval()
    p_tokens = batch["protein_target"].clone()
    r_tokens = batch["rna_target"].clone()
    p_design = batch["protein_design"].bool()
    r_design = batch["rna_design"].bool()
    # Sanitize all design positions to 0 immediately so native target tokens can NEVER leak!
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

    p_env, r_env, p_env_ev, r_env_ev = encode_interface_env_v3(
        p_poly_dev, r_poly_dev, lib,
        protein_fixed=p_fixed, rna_fixed=r_fixed,
        protein_tokens=p_tokens, rna_tokens=r_tokens,
    )
    r_stem_exp = compute_rna_stem_pairing_exposure(r_poly_dev)
    r_init_scale = model.rna_site_scale(r_stem_exp, r_env[:, -1], n_rna_des)

    dh_p = model.protein_env(batch["protein_context"].h[0], p_env, p_env_ev)
    dh_r = model.rna_env(batch["rna_context"].h[0], r_env, r_env_ev) * r_init_scale[:, None]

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
        static_r = compute_causal_candidate_physics_v3(
            r_poly_dev, p_poly_dev, "rna", lib,
            target_rank=batch["rna_rank"], partner_tokens=p_tokens,
            partner_fixed=p_fixed, partner_design=p_design, partner_visible=p_fixed,
            partner_rank=batch["protein_rank"],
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
                    phys_all, ev_all, rho_all = compute_causal_candidate_physics_v3(
                        r_poly_dev, p_poly_dev, "rna", lib,
                        target_rank=batch["rna_rank"], partner_tokens=p_tokens,
                        partner_fixed=p_fixed, partner_design=p_design, partner_visible=p_vis_now,
                        partner_rank=batch["protein_rank"], site_indices=r_pos,
                    )
                _, r_delta = model.rna_phys(base_lg, phys_all[pos : pos + 1], ev_all[pos : pos + 1], rho_all[pos : pos + 1])
                dyn_scale = model.rna_site_scale(r_stem_exp[pos : pos + 1], rho_all[pos : pos + 1], n_rna_des)
                logits = base_lg[0] + r_delta[0] * dyn_scale[0].to(r_delta.dtype)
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
