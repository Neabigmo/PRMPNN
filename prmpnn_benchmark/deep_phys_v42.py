"""PRMPNN DeepPhys v4.2: Rank-Causal WC Training Featurization + Soft Safe Gate.

Final-freeze candidate.  Inherits the frozen v4 Protein branch and the v4.1
architecture exactly (identical parameter layout), fixing two mechanism-level
defects discovered in post-hoc Val-205 analysis of v4.1:

1. **Rank-Causal WC/Wobble Training Featurization (zero train/inference mismatch)**:
   ``v4.1`` computed the causal WC pairing kernel ONCE per record using only the
   INITIAL visibility (fixed positions).  Under ``global`` masks every RNA
   position is designed, so the kernel almost never fired during training --
   while at inference it fires frequently on already-decoded stem partners,
   including WRONGLY decoded ones (uncalibrated error propagation).
   ``v4.2`` computes the kernel with exact per-position rank-causal visibility
   (``fixed[partner] | (design[partner] & rank[partner] < rank[j])``), which is
   precisely the visibility structure encountered at inference time, and
   corrupts the partner identity with probability ``corrupt_frac`` so the
   learned kernel weight is calibrated to imperfect partner decoding.

2. **Soft Safe-Mode Base-Contact Envelope (no hard zeros without exact atoms)**:
   ``v4.1`` applied a hard ``(d_mc <= 4.85)`` cutoff in ``safe_only`` mode.  In
   safe mode the protein sidechain termini are unobservable, so genuine
   base-contact sites routinely sit >4.85 A from every backbone atom and had
   their perturbations wrongly zeroed (Val-205 Tier-A joint alternating RNA
   repairs dropped 96 -> 69 while regressions ROSE 30 -> 39).  ``v4.2`` keeps
   the hard 4.65 A exact-atom gate in Tier-B (proven: 201/75 = 2.68:1), but
   uses continuous soft sigmoid envelopes in safe mode -- the honest
   representation when the truth is physically unobservable.

Everything else (parameter layout, head bounds, stem shields, causal rollout)
is byte-identical to v4.1 so the frozen v4 Protein branch loads unchanged.
"""
from __future__ import annotations

import math
from typing import Any, Mapping

import torch
from torch import nn
import torch.nn.functional as F

from .deep_phys_v4 import (
    compute_protein_v4_candidate_physics,
    compute_rna_v4_candidate_physics,
    encode_protein_v4_env,
    encode_rna_v4_env,
    extract_fixed_protein_atomic_field_v4,
)
from .deep_phys_v41 import (
    _WC_WOBBLE_MATRIX,
    DeepPhysV41Adapter,
    compute_causal_wc_wobble_compat_v41,
)
from .inference import GenerationResult
from .physical_field import rna_sugar_frames, virtual_cb
from .physical_field_v2 import (
    ConformerLibraryV2,
    compute_rna_stem_pairing_exposure,
)

R_PHYS_V42_DIM = 26  # identical layout to v4.1


def compute_causal_wc_wobble_compat_selfrank_v42(
    rna: Mapping[str, torch.Tensor],
    *,
    rna_tokens: torch.Tensor,
    rna_fixed: torch.Tensor,
    rna_design: torch.Tensor,
    rna_rank: torch.Tensor,
    corrupt_frac: float = 0.0,
    rng: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Training-time rank-causal WC/Wobble compatibility matching inference visibility.

    For each position ``j`` the legal partners are exactly those visible when
    ``j`` itself is decoded in free-running inference:
    ``fixed[partner] | (design[partner] & rank[partner] < rank[j])``.
    Partner identity is read from the (native / teacher-forced) tokens, then
    corrupted with probability ``corrupt_frac`` among the 3 incorrect bases so
    the learned kernel weight is calibrated to imperfect partner decoding.
    Returns ([N_r, 4] compat, [N_r] eff_conf).
    """
    n_r = len(rna["coords"])
    device = rna["coords"].device
    dtype = rna["coords"].dtype
    compat = torch.zeros((n_r, 4), device=device, dtype=dtype)
    vis_pair_conf = torch.zeros((n_r,), device=device, dtype=dtype)
    if n_r < 4:
        return compat, vis_pair_conf

    r_origin, r_frame, r_ok = rna_sugar_frames(rna)
    base_zone = r_origin + 2.6 * r_frame[:, :, 0]
    d_rr = torch.cdist(base_zone, base_zone)
    idx = torch.arange(n_r, device=device)
    non_local = ((idx[:, None] - idx[None, :]).abs() >= 3) & r_ok[:, None] & r_ok[None, :]
    d_rr = d_rr.masked_fill(~non_local, 99.0)

    min_d, partner_j = d_rr.min(dim=-1)  # [N_r]
    dot_e1 = (r_frame[:, :, 0] * r_frame[partner_j, :, 0]).sum(dim=-1)
    pair_geom_conf = (
        torch.sigmoid((5.7 - min_d) * 2.2)
        * torch.sigmoid((-dot_e1 - 0.12) * 4.0)
        * non_local.any(dim=-1).float()
    )

    r_fix = rna_fixed.bool().to(device) & (~rna_design.bool().to(device))
    r_des = rna_design.bool().to(device)
    rk = rna_rank.long().to(device)
    rk_partner = rk[partner_j]

    # EXACT inference-time visibility: partner fixed, or partner designed with earlier rank.
    partner_is_legal = r_fix[partner_j] | (
        r_des[partner_j] & (rk_partner >= 0) & (rk >= 0) & (rk_partner < rk)
    )
    eff_conf = pair_geom_conf * partner_is_legal.to(dtype)
    vis_pair_conf = eff_conf

    if bool((eff_conf > 1e-3).any()):
        wc_mat = _WC_WOBBLE_MATRIX.to(device=device, dtype=dtype)
        p_tok = rna_tokens.to(device).long().clamp(0, 3)[partner_j].clone()
        if corrupt_frac > 0.0:
            gen = rng if rng is not None else torch.Generator(device=device).manual_seed(0)
            active = eff_conf > 1e-3
            corrupt_draw = torch.rand((n_r,), device=device, generator=gen)
            wrong_offset = torch.randint(1, 4, (n_r,), device=device, generator=gen)
            corrupt_mask = active & (corrupt_draw < corrupt_frac)
            p_tok = torch.where(corrupt_mask, (p_tok + wrong_offset) % 4, p_tok)
        compat = wc_mat[p_tok] * eff_conf[:, None]
    return compat, vis_pair_conf


def compute_rna_base_contact_gate_v42(
    rna: Mapping[str, torch.Tensor],
    protein: Mapping[str, torch.Tensor],
    lib: ConformerLibraryV2,
    *,
    protein_tokens: torch.Tensor,
    protein_fixed: torch.Tensor,
    protein_design: torch.Tensor,
    protein_full_atoms: list[dict] | None = None,
    site_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """v4.2 base-contact gate: hard exact-atom cutoff in Tier-B, SOFT envelope in safe mode.

    Tier-B (exact fixed protein atoms observed): identical to v4.1 -- pure
    phosphate-contact sites (candidate base ring > 4.65 A from every exact
    protein atom) receive exact 0.0.
    Tier-A (safe_only): continuous soft envelopes only -- the truth is
    physically unobservable without sidechains, so the gate must express
    calibrated uncertainty instead of overconfident hard zeros.
    """
    n_r = len(rna["coords"])
    device = rna["coords"].device
    dtype = rna["coords"].dtype
    gate = torch.zeros((n_r,), device=device, dtype=dtype)
    if n_r == 0 or len(protein["coords"]) == 0:
        return gate

    r_origin, r_frame, r_ok = rna_sugar_frames(rna)
    pc, pm = protein["coords"], protein["atom_mask"].bool()
    pcb, pcb_ok = virtual_cb(protein)

    mc_pts_l = [pc[pm[:, s], s] for s in (0, 1, 2, 3) if pm[:, s].any()]
    if pcb_ok.any():
        mc_pts_l.append(pcb[pcb_ok])
    if not mc_pts_l:
        return gate
    mc_xyz = torch.cat(mc_pts_l, 0)

    if site_indices is not None:
        act_idx = site_indices.to(device=device, dtype=torch.long)
        act_idx = act_idx[r_ok[act_idx]]
    else:
        act_idx = torch.where(r_ok)[0]
    if len(act_idx) == 0:
        return gate

    r_local = lib.r_coords.to(device=device, dtype=dtype)  # [4, M, S, 3]
    r_mask = lib.r_mask.to(device=device)                  # [4, S]
    valid_flat = r_mask[:, None, :].expand_as(r_local[..., 0]).reshape(-1)
    local_valid = r_local.reshape(-1, 3)[valid_flat]       # [B_valid, 3]

    world_cand = r_origin[act_idx, None, :] + torch.einsum("aij,bj->abi", r_frame[act_idx], local_valid)
    n_act, n_b, _ = world_cand.shape

    # SOFT safe-mode mainchain envelope: no hard zero -- genuine contacts often
    # sit 4.8-7.5 A from backbone atoms because sidechain reach is unobserved.
    d_mc = torch.cdist(world_cand.reshape(-1, 3), mc_xyz).reshape(n_act, n_b, -1).amin(dim=(1, 2))
    g_mc = torch.sigmoid((5.05 - d_mc) * 1.9)

    ca = pc[:, 1]
    sc_dir = (pcb - ca) / torch.linalg.vector_norm(pcb - ca, dim=-1, keepdim=True).clamp_min(1e-5)
    base_center = world_cand.mean(dim=1)  # [A, 3]
    disp_cb = base_center[:, None, :] - pcb[None, :, :]  # [A, N_p, 3]
    dist_cb = torch.linalg.vector_norm(disp_cb, dim=-1).clamp_min(1e-5)
    cos_cone = ((disp_cb / dist_cb.unsqueeze(-1)) * sc_dir[None, :, :]).sum(-1)
    cone_hit = (
        torch.sigmoid((6.8 - dist_cb) * 1.6)
        * torch.sigmoid((cos_cone - 0.08) * 3.2)
        * pcb_ok[None, :].float()
    ).amax(dim=-1)
    g_safe = torch.maximum(g_mc, cone_hit)

    rich_p = extract_fixed_protein_atomic_field_v4(
        protein, protein_tokens, protein_fixed, protein_design, protein_full_atoms
    )
    if len(rich_p["sc_xyz"]) == 0:
        gate[act_idx] = g_safe
        return gate

    # Full-atom mode: exact distance to fixed protein sidechains + mainchain.
    sc_xyz = rich_p["sc_xyz"]
    d_sc = torch.cdist(world_cand.reshape(-1, 3), sc_xyz).reshape(n_act, n_b, -1).amin(dim=(1, 2))
    d_exact = torch.minimum(d_mc, d_sc)
    # Hard cutoff at 4.65 A retained ONLY where exact atoms justify certainty.
    g_exact = torch.sigmoid((4.15 - d_exact) * 4.5) * (d_exact <= 4.65).float()

    d_res = torch.cdist(base_center, pcb)
    near_res = (d_res <= 8.5) & pcb_ok[None, :]
    p_fix_leg = (protein_fixed.bool().to(device) & (~protein_design.bool().to(device))).float()
    near_cnt = near_res.float().sum(-1)
    ex_f = torch.where(
        near_cnt > 0,
        (near_res.float() * p_fix_leg[None, :]).sum(-1) / near_cnt.clamp_min(1.0),
        p_fix_leg.mean().expand_as(near_cnt),
    )

    gate[act_idx] = ex_f * g_exact + (1.0 - ex_f) * g_safe
    return gate


def compute_rna_v42_candidate_physics(
    rna: Mapping[str, torch.Tensor],
    protein: Mapping[str, torch.Tensor],
    lib: ConformerLibraryV2,
    *,
    rna_tokens: torch.Tensor,
    rna_fixed: torch.Tensor,
    rna_design: torch.Tensor,
    rna_visible: torch.Tensor,
    rna_rank: torch.Tensor,
    protein_tokens: torch.Tensor,
    protein_fixed: torch.Tensor,
    protein_design: torch.Tensor,
    protein_visible: torch.Tensor,
    protein_rank: torch.Tensor,
    protein_struct_logits: torch.Tensor,
    protein_full_atoms: list[dict] | None = None,
    site_indices: torch.Tensor | None = None,
    wc_mode: str = "causal_visible",
    corrupt_frac: float = 0.0,
    corrupt_rng: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """[N_r, 4, 26] physics with v4.2 soft gate; WC kernel in either visibility mode."""
    v4_feats, v4_ev, rho, exact_frac = compute_rna_v4_candidate_physics(
        rna, protein, lib,
        rna_rank=rna_rank, protein_tokens=protein_tokens,
        protein_fixed=protein_fixed, protein_design=protein_design,
        protein_visible=protein_visible, protein_rank=protein_rank,
        protein_struct_logits=protein_struct_logits,
        protein_full_atoms=protein_full_atoms, site_indices=site_indices,
    )
    g_base = compute_rna_base_contact_gate_v42(
        rna, protein, lib,
        protein_tokens=protein_tokens, protein_fixed=protein_fixed,
        protein_design=protein_design, protein_full_atoms=protein_full_atoms,
        site_indices=site_indices,
    )
    if wc_mode == "self_rank":
        wc_compat, _ = compute_causal_wc_wobble_compat_selfrank_v42(
            rna,
            rna_tokens=rna_tokens, rna_fixed=rna_fixed,
            rna_design=rna_design, rna_rank=rna_rank,
            corrupt_frac=corrupt_frac, rng=corrupt_rng,
        )
    else:
        wc_compat, _ = compute_causal_wc_wobble_compat_v41(
            rna,
            rna_tokens=rna_tokens, rna_fixed=rna_fixed,
            rna_design=rna_design, rna_visible=rna_visible, rna_rank=rna_rank,
        )
    has_ev = v4_ev & (g_base > 1e-3)
    extra = torch.stack([wc_compat, g_base[:, None].expand(-1, 4)], dim=-1)
    feats = torch.cat([v4_feats, extra], dim=-1) * has_ev[:, None, None].to(v4_feats.dtype)
    return feats, has_ev, rho, exact_frac, g_base


class DeepPhysV42Adapter(DeepPhysV41Adapter):
    """Final-freeze adapter: identical parameters to v4.1, fixed featurization + soft safe gate."""

    architecture_tag = "deep_phys_bilateral_v42"


@torch.no_grad()
def generate_deep_phys_v42_autoregressive(
    model: DeepPhysV42Adapter,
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
    """Autoregressive generation with soft safe gate + causal WC pairing (inference visibility)."""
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
    r_g_base_all = compute_rna_base_contact_gate_v42(
        r_poly_dev, p_poly_dev, lib,
        protein_tokens=p_tokens, protein_fixed=p_fixed, protein_design=p_design,
        protein_full_atoms=p_atoms_in,
    )
    r_env_ev = r_env_ev & (r_g_base_all > 1e-3)
    p_ones_stem = torch.ones(len(p_tokens), device=device, dtype=p_env.dtype)

    r_init_ex = (r_env[:, 56:].abs().sum(-1) > 1e-4).float() if p_atoms_in is not None else torch.zeros_like(r_stem_exp)
    r_env_sc = model.rna_site_scale(r_stem_exp, n_rna_des, rho=r_env[:, 54], exact_frac=r_init_ex, g_base=r_g_base_all)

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
    static_r_base = None
    if r_design.any() and not p_design.any():
        v4_f, v4_e, rho_s, ex_s = compute_rna_v4_candidate_physics(
            r_poly_dev, p_poly_dev, lib,
            rna_rank=batch["rna_rank"], protein_tokens=p_tokens,
            protein_fixed=p_fixed, protein_design=p_design, protein_visible=p_fixed,
            protein_rank=batch["protein_rank"], protein_struct_logits=p_struct_lg,
            protein_full_atoms=p_atoms_in,
        )
        static_r_base = (v4_f, v4_e, rho_s, ex_s, r_g_base_all)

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
                r_vis_now = r_fixed | (r_done & r_design)
                if static_r_base is not None:
                    v4_f, v4_e, rho_all, ex_all, gb_all = static_r_base
                    wc_c, _ = compute_causal_wc_wobble_compat_v41(
                        r_poly_dev, rna_tokens=r_tokens, rna_fixed=r_fixed,
                        rna_design=r_design, rna_visible=r_vis_now, rna_rank=batch["rna_rank"],
                    )
                    ev_all = v4_e & (gb_all > 1e-3)
                    extra_c = torch.stack([wc_c, gb_all[:, None].expand(-1, 4)], dim=-1)
                    phys_all = torch.cat([v4_f, extra_c], dim=-1) * ev_all[:, None, None].to(v4_f.dtype)
                else:
                    p_vis_now = p_fixed | (p_done & p_design)
                    phys_all, ev_all, rho_all, ex_all, gb_all = compute_rna_v42_candidate_physics(
                        r_poly_dev, p_poly_dev, lib,
                        rna_tokens=r_tokens, rna_fixed=r_fixed, rna_design=r_design,
                        rna_visible=r_vis_now, rna_rank=batch["rna_rank"],
                        protein_tokens=p_tokens, protein_fixed=p_fixed, protein_design=p_design,
                        protein_visible=p_vis_now, protein_rank=batch["protein_rank"],
                        protein_struct_logits=p_struct_lg, protein_full_atoms=p_atoms_in,
                        site_indices=r_pos,
                    )
                _, r_delta = model.rna_phys(
                    base_lg, phys_all[pos : pos + 1], ev_all[pos : pos + 1],
                    rho_all[pos : pos + 1], ex_all[pos : pos + 1], r_stem_exp[pos : pos + 1],
                )
                dyn_sc = model.rna_site_scale(
                    r_stem_exp[pos : pos + 1], n_rna_des,
                    rho=rho_all[pos : pos + 1], exact_frac=ex_all[pos : pos + 1],
                    g_base=gb_all[pos : pos + 1],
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
