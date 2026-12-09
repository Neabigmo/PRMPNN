"""Multi-dimensional scientific exploration suite on Test-205 for frozen PRMPNN v4.2.

Zero training or hyperparameter selection: evaluates the frozen champion
checkpoint (``deep_phys_v42_full249_train_only_20261202.pt``) alongside Frozen
Priors and Same-Dataset Retrained NA-MPNN / LigandMPNN across 6 orthogonal
scientific axes:

1. Component & Physics-Channel Ablation (Env-only, Phys-only, w/o WC pairing,
   w/o Base-Contact Gate, Full v4.2; Tier-A & Tier-B on Test-205).
2. Biophysical Mechanism & Electrostatic / Secondary-Structure Anatomy
   (20-AA chemical group flux, D/E -> K/R charge-hallucination cure matrix,
   RNA sugar-phosphate vs dsRNA stem vs ssRNA <=4A base-readout stratification,
   and intra-RNA canonical WC/Wobble base-pair preservation rate).
3. 3D Backbone Coordinate Noise Stress Test (sigma = 0.0, 0.2, 0.5, 1.0, 1.5 A
   isotropic Gaussian perturbation simulating AF3/Boltz/RFdiffusion scaffolds).
4. Temperature Sampling Diversity & Top-K Wet-Lab Library Pareto Frontier
   (T = 0.0, 0.1, 0.2, 0.3, 0.5, K = 8 samples across all 73 Test cluster reps).
5. Zero-Shot Complex Binding Specificity / Native-vs-Decoy Discrimination
   (AUROC & win-rate against composition-matched shuffled decoys, charge-swapped
   decoys, and partner-blind prior decoys).
6. Authentic 3D Structural Case-Study Extraction (top Test-205 bilateral repair
   complexes with 3D CA/C1'/P traces, H-bond/salt-bridge contacts & sequences).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import copy
import csv
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml


PROTEIN_AA = "ACDEFGHIKLMNPQRSTVWY"
RNA_NT = "ACGU"
POS_IDX = {PROTEIN_AA.index(c) for c in "KRH"}
NEG_IDX = {PROTEIN_AA.index(c) for c in "DE"}
POL_IDX = {PROTEIN_AA.index(c) for c in "NQST"}
ARO_IDX = {PROTEIN_AA.index(c) for c in "FYW"}

WC_PAIRS = {(0, 3), (3, 0), (1, 2), (2, 1)}
WOBBLE_PAIRS = {(2, 3), (3, 2)}


def _aa_group(idx: int) -> str:
    if idx in POS_IDX:
        return "Pos (K/R/H)"
    if idx in NEG_IDX:
        return "Neg (D/E)"
    if idx in POL_IDX:
        return "Polar (N/Q/S/T)"
    if idx in ARO_IDX:
        return "Aromatic (F/Y/W)"
    return "Hydrophobic"


def _auroc_from_margins(margins: list[float]) -> float:
    """Pairwise ranking AUROC where margin = LL(native) - LL(decoy), plus tie=0.5."""
    if not margins:
        return 0.5
    arr = np.asarray(margins, dtype=np.float64)
    return float(np.mean((arr > 0).astype(np.float64) + 0.5 * (arr == 0).astype(np.float64)))


def _standard_auroc(pos_scores: list[float], neg_scores: list[float]) -> float:
    if not pos_scores or not neg_scores:
        return 0.5
    p = np.asarray(pos_scores, dtype=np.float64)[:, None]
    n = np.asarray(neg_scores, dtype=np.float64)[None, :]
    return float(np.mean((p > n).astype(np.float64) + 0.5 * (p == n).astype(np.float64)))


@torch.no_grad()
def _generate_v42_ablated(
    model,
    batch: dict,
    *,
    protein_poly: dict,
    rna_poly: dict,
    protein_full_atoms=None,
    rna_full_atoms=None,
    allow_partner_full_atoms: bool = True,
    ablation: str = "full",
    temperature: float = 0.0,
    seed: int = 0,
):
    """Run DeepPhysV42Adapter with clean surgical ablations (zero weight mutation)."""
    from prmpnn_benchmark.deep_phys_v4 import (
        compute_protein_v4_candidate_physics,
        compute_rna_v4_candidate_physics,
        encode_protein_v4_env,
        encode_rna_v4_env,
    )
    from prmpnn_benchmark.deep_phys_v41 import compute_causal_wc_wobble_compat_v41
    from prmpnn_benchmark.deep_phys_v42 import (
        compute_rna_base_contact_gate_v42,
        compute_rna_v42_candidate_physics,
    )
    from prmpnn_benchmark.inference import GenerationResult
    from prmpnn_benchmark.physical_field_v2 import compute_rna_stem_pairing_exposure

    model.eval()
    use_env = ablation != "phys_only"
    use_phys = ablation != "env_only"
    zero_wc = ablation == "no_wc_kernel"
    force_open_gate = ablation == "no_base_gate"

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
    if force_open_gate:
        r_g_base_all = torch.where(r_env_ev, torch.ones_like(r_g_base_all), torch.zeros_like(r_g_base_all))
    r_env_ev = r_env_ev & (r_g_base_all > 1e-3)
    p_ones_stem = torch.ones(len(p_tokens), device=device, dtype=p_env.dtype)

    r_init_ex = (r_env[:, 56:].abs().sum(-1) > 1e-4).float() if p_atoms_in is not None else torch.zeros_like(r_stem_exp)
    r_env_sc = model.rna_site_scale(r_stem_exp, n_rna_des, rho=r_env[:, 54], exact_frac=r_init_ex, g_base=r_g_base_all)

    if use_env:
        dh_p = model.protein_env(batch["protein_context"].h[0], p_env, p_env_ev)
        dh_r = model.rna_env(batch["rna_context"].h[0], r_env, r_env_ev) * r_env_sc[:, None]
    else:
        dh_p = torch.zeros_like(batch["protein_context"].h[0])
        dh_r = torch.zeros_like(batch["rna_context"].h[0])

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
    total = int(p_design.sum() + r_design.sum())

    static_p = None
    if use_phys and p_design.any() and not r_design.any():
        static_p = compute_protein_v4_candidate_physics(
            p_poly_dev, r_poly_dev, lib,
            protein_rank=batch["protein_rank"], rna_tokens=r_tokens,
            rna_fixed=r_fixed, rna_design=r_design, rna_visible=r_fixed,
            rna_rank=batch["rna_rank"], rna_full_atoms=r_atoms_in,
        )
    static_r_base = None
    if use_phys and r_design.any() and not p_design.any():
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
            if use_phys and bool(p_env_ev[pos]):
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
            token = (
                int(logits.argmax())
                if temperature == 0.0
                else int(torch.multinomial(torch.softmax(logits / temperature, -1), 1, generator=generator))
            )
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
            if use_phys and bool(r_env_ev[pos]):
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
                if force_open_gate:
                    gb_all = torch.ones_like(gb_all)
                    ev_all = torch.ones_like(ev_all, dtype=torch.bool)
                    phys_all[:, :, -1] = 1.0
                if zero_wc:
                    phys_all[:, :, -2] = 0.0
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
            token = (
                int(logits.argmax())
                if temperature == 0.0
                else int(torch.multinomial(torch.softmax(logits / temperature, -1), 1, generator=generator))
            )
            r_tokens[pos] = token
            r_done[pos] = True
            r_logits[pos] = logits
            r_prior_logits[pos] = base_lg[0]
            commit = torch.zeros_like(r_design)
            commit[pos] = True
            batch["rna_wrapper"].commit_rollout(r_rollout, commit, r_tokens)

    return GenerationResult(p_tokens, r_tokens, p_logits, r_logits, [], p_prior_logits, r_prior_logits)


@torch.no_grad()
def _score_candidate_sequence_v42(
    model,
    batch: dict,
    cand_p: torch.Tensor,
    cand_r: torch.Tensor,
    *,
    protein_poly: dict,
    rna_poly: dict,
    protein_full_atoms=None,
    rna_full_atoms=None,
    allow_partner_full_atoms: bool = True,
) -> tuple[float, float]:
    """Compute exact causal autoregressive log-likelihood of (cand_p, cand_r) under Prior vs PRMPNN v4.2."""
    from prmpnn_benchmark.deep_phys_v4 import (
        compute_protein_v4_candidate_physics,
        encode_protein_v4_env,
        encode_rna_v4_env,
    )
    from prmpnn_benchmark.deep_phys_v42 import (
        compute_rna_base_contact_gate_v42,
        compute_rna_v42_candidate_physics,
    )
    from prmpnn_benchmark.physical_field_v2 import compute_rna_stem_pairing_exposure

    p_design = batch["protein_design"].bool()
    r_design = batch["rna_design"].bool()
    device = p_design.device
    p_tokens = cand_p.clone().to(device)
    r_tokens = cand_r.clone().to(device)
    p_tokens[p_design] = 0
    r_tokens[r_design] = 0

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

    # Unshifted prior rollout vs adapted rollout both conditioned on exact candidate prefix!
    p_roll_prior = batch["protein_wrapper"].start_rollout(
        batch["protein_context"], p_tokens.clone(), p_prior_base, batch["protein_rank"], design_mask=p_design
    )
    r_roll_prior = batch["rna_wrapper"].start_rollout(
        batch["rna_context"], r_tokens.clone(), r_prior_base, batch["rna_rank"], design_mask=r_design
    )
    p_roll_ad = batch["protein_wrapper"].start_rollout(
        batch["protein_context"], p_tokens.clone(), p_prior_base, batch["protein_rank"], design_mask=p_design, delta_h_struct=dh_p
    )
    r_roll_ad = batch["rna_wrapper"].start_rollout(
        batch["rna_context"], r_tokens.clone(), r_prior_base, batch["rna_rank"], design_mask=r_design, delta_h_struct=dh_r
    )

    p_done, r_done = ~p_design, ~r_design
    total = int(p_design.sum() + r_design.sum())
    ll_prior = 0.0
    ll_adapt = 0.0
    n_tok = max(total, 1)

    for rank in range(total):
        p_pos = torch.where(batch["protein_rank"] == rank)[0]
        r_pos = torch.where(batch["rna_rank"] == rank)[0]
        if len(p_pos):
            pos = int(p_pos[0])
            pr_lg = batch["protein_wrapper"].advance_rollout(p_roll_prior, rank).logits[pos]
            base_lg = batch["protein_wrapper"].advance_rollout(p_roll_ad, rank).logits[pos : pos + 1]
            if bool(p_env_ev[pos]):
                r_vis_now = r_fixed | (r_done & r_design)
                phys_all, ev_all, rho_all, ex_all = compute_protein_v4_candidate_physics(
                    p_poly_dev, r_poly_dev, lib,
                    protein_rank=batch["protein_rank"], rna_tokens=r_tokens,
                    rna_fixed=r_fixed, rna_design=r_design, rna_visible=r_vis_now,
                    rna_rank=batch["rna_rank"], rna_full_atoms=r_atoms_in, site_indices=p_pos,
                )
                ad_lg, _ = model.protein_phys(
                    base_lg, phys_all[pos : pos + 1], ev_all[pos : pos + 1],
                    rho_all[pos : pos + 1], ex_all[pos : pos + 1], p_ones_stem[pos : pos + 1],
                )
                ad_lg = ad_lg[0]
            else:
                ad_lg = base_lg[0]
            tgt = int(cand_p[pos].item())
            ll_prior += float(F.log_softmax(pr_lg, dim=-1)[tgt].item())
            ll_adapt += float(F.log_softmax(ad_lg, dim=-1)[tgt].item())
            p_tokens[pos] = tgt
            p_done[pos] = True
            commit = torch.zeros_like(p_design)
            commit[pos] = True
            batch["protein_wrapper"].commit_rollout(p_roll_prior, commit, p_tokens)
            batch["protein_wrapper"].commit_rollout(p_roll_ad, commit, p_tokens)
        else:
            pos = int(r_pos[0])
            pr_lg = batch["rna_wrapper"].advance_rollout(r_roll_prior, rank).logits[pos]
            base_lg = batch["rna_wrapper"].advance_rollout(r_roll_ad, rank).logits[pos : pos + 1]
            if bool(r_env_ev[pos]):
                r_vis_now = r_fixed | (r_done & r_design)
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
                ad_lg = base_lg[0] + r_delta[0] * dyn_sc[0].to(r_delta.dtype)
            else:
                ad_lg = base_lg[0]
            tgt = int(cand_r[pos].item())
            ll_prior += float(F.log_softmax(pr_lg, dim=-1)[tgt].item())
            ll_adapt += float(F.log_softmax(ad_lg, dim=-1)[tgt].item())
            r_tokens[pos] = tgt
            r_done[pos] = True
            commit = torch.zeros_like(r_design)
            commit[pos] = True
            batch["rna_wrapper"].commit_rollout(r_roll_prior, commit, r_tokens)
            batch["rna_wrapper"].commit_rollout(r_roll_ad, commit, r_tokens)

    return ll_prior / n_tok, ll_adapt / n_tok


def _detect_stem_pairs(rna_poly: dict, rna_sugar_frames) -> list[tuple[int, int]]:
    """Detect non-local antiparallel stem partner pairs (j < k) from safe sugar geometry."""
    n_r = len(rna_poly["coords"])
    if n_r < 4:
        return []
    r_origin, r_frame, r_ok = rna_sugar_frames(rna_poly)
    base_zone = r_origin + 2.6 * r_frame[:, :, 0]
    d_rr = torch.cdist(base_zone, base_zone)
    idx = torch.arange(n_r, device=base_zone.device)
    non_local = ((idx[:, None] - idx[None, :]).abs() >= 3) & r_ok[:, None] & r_ok[None, :]
    d_rr = d_rr.masked_fill(~non_local, 99.0)
    min_d, partner = d_rr.min(dim=-1)
    pairs = []
    for j in range(n_r):
        k = int(partner[j].item())
        if j < k and int(partner[k].item()) == j and float(min_d[j].item()) <= 5.2:
            dot_e1 = float((r_frame[j, :, 0] * r_frame[k, :, 0]).sum().item())
            if dot_e1 < -0.15:
                pairs.append((j, k))
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="artifacts/audit/deep_phys_v42_full249_train_only_20261202.pt")
    parser.add_argument("--na-ckpt", default="baselines/na_mpnn/run_seed0/best.pt")
    parser.add_argument("--count", type=int, default=0)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--merge-inputs", default="")
    parser.add_argument("--output", default="artifacts/eval/final_test/multidim_explorations_test205.json")
    args = parser.parse_args()

    t0 = time.time()
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [
        str(root / "scripts"),
        str(root),
    ]

    from eval_deep_phys_modes import _cluster_bootstrap_ci

    comp_map: dict[str, str] = {}
    with (root / "data/split/component_manifest.csv").open(newline="") as h:
        for r in csv.DictReader(h):
            comp_map[r["complex_id"]] = r["component_id"]

    if args.merge_inputs:
        ablation_deltas = defaultdict(dict)
        noise_acc = defaultdict(dict)
        temp_records = defaultdict(list)
        group_order = ["Pos (K/R/H)", "Neg (D/E)", "Polar (N/Q/S/T)", "Aromatic (F/Y/W)", "Hydrophobic"]
        aa_group_counts = defaultdict(lambda: defaultdict(int))
        aa_20_counts = defaultdict(lambda: [0] * 20)
        conf_prior_5x5 = np.zeros((5, 5), dtype=np.int64)
        conf_prmpnn_5x5 = np.zeros((5, 5), dtype=np.int64)
        de_hallucination_fate = defaultdict(int)
        rna_micro_stats = defaultdict(lambda: defaultdict(lambda: {"ok": 0, "tot": 0}))
        wc_pair_stats = defaultdict(lambda: {"wc": 0, "wobble": 0, "mismatch": 0, "tot": 0})
        specificity_scores = {
            mode: defaultdict(list) for mode in ("tierA_safe", "tierB_full")
        }
        case_candidates = []
        tot_c = 0
        for p_str in [x.strip() for x in args.merge_inputs.split(",") if x.strip()]:
            part = json.loads((root / p_str).read_text())
            raw = part["raw_shard"]
            tot_c += int(part["n_complexes"])
            for k, d in raw["ablation_deltas"].items():
                ablation_deltas[k].update(d)
            for k, d in raw["noise_acc"].items():
                noise_acc[k].update(d)
            for k, l in raw["temp_records"].items():
                temp_records[k].extend(l)
            for m, gd in raw["aa_group_counts"].items():
                for g, c in gd.items():
                    aa_group_counts[m][g] += int(c)
            for m, arr in raw["aa_20_counts"].items():
                aa_20_counts[m] = [a + int(b) for a, b in zip(aa_20_counts[m], arr)]
            conf_prior_5x5 += np.asarray(raw["conf_prior_5x5"], dtype=np.int64)
            conf_prmpnn_5x5 += np.asarray(raw["conf_prmpnn_5x5"], dtype=np.int64)
            for g, c in raw["de_hallucination_fate"].items():
                de_hallucination_fate[g] += int(c)
            for z, md in raw["rna_micro_stats"].items():
                for m, st in md.items():
                    rna_micro_stats[z][m]["ok"] += int(st["ok"])
                    rna_micro_stats[z][m]["tot"] += int(st["tot"])
            for m, st in raw["wc_pair_stats"].items():
                for fk in ("wc", "wobble", "mismatch", "tot"):
                    wc_pair_stats[m][fk] += int(st[fk])
            for mode in ("tierA_safe", "tierB_full"):
                for sk, sl in raw["specificity_scores"][mode].items():
                    specificity_scores[mode][sk].extend(sl)
            case_candidates.extend(raw["case_candidates"])

        ablation_summary = {
            k: {"clusters": _cluster_bootstrap_ci(dmap, comp_map)[2],
                "iface5A_delta_pp": round(_cluster_bootstrap_ci(dmap, comp_map)[0], 3),
                "ci95": [round(x, 3) for x in _cluster_bootstrap_ci(dmap, comp_map)[1]]}
            for k, dmap in sorted(ablation_deltas.items())
        }
        noise_summary = {
            k: {"clusters": _cluster_bootstrap_ci(dmap, comp_map)[2],
                "iface5A_acc_macro": round(_cluster_bootstrap_ci(dmap, comp_map)[0], 3),
                "ci95": [round(x, 3) for x in _cluster_bootstrap_ci(dmap, comp_map)[1]]}
            for k, dmap in sorted(noise_acc.items())
        }
        temp_summary = {
            k: {
                "n_clusters": len(rlist),
                "prior_mean_acc": round(float(np.mean([x["prior_mean"] for x in rlist])), 3),
                "prior_top8_acc": round(float(np.mean([x["prior_top8"] for x in rlist])), 3),
                "prior_diversity_pct": round(float(np.mean([x["prior_div"] for x in rlist])), 3),
                "prmpnn_mean_acc": round(float(np.mean([x["prmpnn_mean"] for x in rlist])), 3),
                "prmpnn_top8_acc": round(float(np.mean([x["prmpnn_top8"] for x in rlist])), 3),
                "prmpnn_diversity_pct": round(float(np.mean([x["prmpnn_div"] for x in rlist])), 3),
            }
            for k, rlist in sorted(temp_records.items())
        }
        rna_micro_summary = {
            z: {m: {"n_sites": st["tot"], "acc_pct": round(100.0 * st["ok"] / max(st["tot"], 1), 3)} for m, st in md.items()}
            for z, md in rna_micro_stats.items()
        }
        wc_summary = {
            m: {
                "n_pairs": st["tot"],
                "wc_pct": round(100.0 * st["wc"] / max(st["tot"], 1), 3),
                "wobble_pct": round(100.0 * st["wobble"] / max(st["tot"], 1), 3),
                "canonical_total_pct": round(100.0 * (st["wc"] + st["wobble"]) / max(st["tot"], 1), 3),
                "mismatch_pct": round(100.0 * st["mismatch"] / max(st["tot"], 1), 3),
            }
            for m, st in wc_pair_stats.items()
        }
        spec_summary = {}
        for sp_key, sp in specificity_scores.items():
            spec_summary[sp_key] = {
                "n_complexes": len(sp["native_prior"]),
                "charge_swap_decoy": {
                    "prior_pairwise_win_rate": round(100.0 * _auroc_from_margins(sp["margin_charge_prior"]), 2),
                    "prmpnn_pairwise_win_rate": round(100.0 * _auroc_from_margins(sp["margin_charge_adapt"]), 2),
                    "prior_global_auroc": round(100.0 * _standard_auroc(sp["native_prior"], sp["charge_swap_prior"]), 2),
                    "prmpnn_global_auroc": round(100.0 * _standard_auroc(sp["native_adapt"], sp["charge_swap_adapt"]), 2),
                    "mean_ll_margin_prior": round(float(np.mean(sp["margin_charge_prior"])), 4),
                    "mean_ll_margin_prmpnn": round(float(np.mean(sp["margin_charge_adapt"])), 4),
                },
                "shuffled_composition_decoy": {
                    "prior_pairwise_win_rate": round(100.0 * _auroc_from_margins(sp["margin_shuf_prior"]), 2),
                    "prmpnn_pairwise_win_rate": round(100.0 * _auroc_from_margins(sp["margin_shuf_adapt"]), 2),
                    "prior_global_auroc": round(100.0 * _standard_auroc(sp["native_prior"], sp["shuffled_prior"]), 2),
                    "prmpnn_global_auroc": round(100.0 * _standard_auroc(sp["native_adapt"], sp["shuffled_adapt"]), 2),
                    "mean_ll_margin_prior": round(float(np.mean(sp["margin_shuf_prior"])), 4),
                    "mean_ll_margin_prmpnn": round(float(np.mean(sp["margin_shuf_adapt"])), 4),
                },
                "partner_blind_hallucinated_decoy": {
                    "prior_pairwise_win_rate": round(100.0 * _auroc_from_margins(sp["margin_halluc_prior"]), 2),
                    "prmpnn_pairwise_win_rate": round(100.0 * _auroc_from_margins(sp["margin_halluc_adapt"]), 2),
                    "prior_global_auroc": round(100.0 * _standard_auroc(sp["native_prior"], sp["halluc_prior"]), 2),
                    "prmpnn_global_auroc": round(100.0 * _standard_auroc(sp["native_adapt"], sp["halluc_adapt"]), 2),
                    "mean_ll_margin_prior": round(float(np.mean(sp["margin_halluc_prior"])), 4),
                    "mean_ll_margin_prmpnn": round(float(np.mean(sp["margin_halluc_adapt"])), 4),
                },
            }
        case_candidates.sort(key=lambda x: -(x["tierB_p_delta_pp"] + 1.5 * x["tierB_r_delta_pp"]))
        out_p = root / args.output
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps({
            "split": "test",
            "n_complexes": tot_c,
            "ablation_summary": ablation_summary,
            "biophysical_anatomy": {
                "protein_aa_group_counts": {k: dict(v) for k, v in aa_group_counts.items()},
                "protein_aa_20_counts": dict(aa_20_counts),
                "protein_group_order": group_order,
                "conf_prior_5x5": conf_prior_5x5.tolist(),
                "conf_prmpnn_5x5": conf_prmpnn_5x5.tolist(),
                "de_hallucination_fate_on_native_pos": dict(de_hallucination_fate),
                "rna_micro_zone_recovery": rna_micro_summary,
                "rna_stem_basepair_integrity": wc_summary,
            },
            "coordinate_noise_robustness": noise_summary,
            "temperature_diversity_pareto": temp_summary,
            "zeroshot_specificity_discrimination": spec_summary,
            "top_bilateral_case_studies": case_candidates[:6],
        }, indent=2))
        print(json.dumps({"MERGED_EXPLORATIONS": str(out_p), "n_complexes": tot_c}), flush=True)
        return
    from eval_external_baselines_test205_freerunning import _na_mpnn_freerunning_greedy
    from train_prmpnn import _install_pri_root, _load_jsonl, _prepare

    from prmpnn_benchmark.audit import interface_contact_pairs_from_payload, interface_masks_from_payload
    from prmpnn_benchmark.data import backbone_from_payload, load_payload
    from prmpnn_benchmark.deep_phys_v42 import DeepPhysV42Adapter, generate_deep_phys_v42_autoregressive
    from prmpnn_benchmark.geometry import build_safe_graph
    from prmpnn_benchmark.inference import generate_autoregressive
    from prmpnn_benchmark.physical_field import RNA_SAFE_NAMES, rna_sugar_frames
    from prmpnn_benchmark.physical_field_v2 import ConformerLibraryV2
    from prmpnn_benchmark.prior import FrozenMPNNWrapper
    from prmpnn_benchmark.tasks import (
        UndefinedEvaluationTask,
        make_design_masks,
        make_global_decode_ranks,
        make_hierarchical_decode_ranks,
        make_paired_hierarchical_decode_ranks,
        stable_seed,
    )
    from prmpnn_benchmark.v3 import graph_shells, neighbor_adjacency

    config = yaml.safe_load((root / "configs/benchmark_normalized_geometry_v1.yaml").read_text())
    config["model"]["protein_contact_geometry"] = False
    config["geometry"]["atom_policy"] = "safe_only"
    _install_pri_root(config)
    from pri import priors

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    # Load frozen priors FIRST before adding third_party/NA-MPNN to sys.path!
    pp, rp = priors.load(str(device))

    for mod_clash in ("na_data_utils", "na_model_utils", "cifutils", "pdbutils", "obutils", "geometry"):
        sys.modules.pop(mod_clash, None)
    sys.path.insert(0, str(root / "third_party/NA-MPNN"))
    import cifutils, na_data_utils, na_model_utils, pdbutils
    na_data_utils.cifutils, na_data_utils.pdbutils = cifutils, pdbutils
    from train_na_mpnn import CanonicalDataset, _BENCH_TO_NA, _NA_TO_BENCH

    class DirectPrior:
        def __call__(self, **inputs):
            return {
                "protein_logits": inputs["protein_prior_logits"],
                "rna_logits": inputs["rna_prior_logits"],
            }

    comp_map: dict[str, str] = {}
    with (root / "data/split/component_manifest.csv").open(newline="") as h:
        for r in csv.DictReader(h):
            comp_map[r["complex_id"]] = r["component_id"]

    ck = torch.load(root / args.checkpoint, map_location="cpu", weights_only=False)
    sd = ck["model"]
    lib = ConformerLibraryV2(
        sd["lib_p_coords"], sd["lib_p_mask"], sd["lib_p_props"],
        sd["lib_r_coords"], sd["lib_r_mask"], sd["lib_r_props"],
    )
    model = DeepPhysV42Adapter(lib).to(device)
    model.load_state_dict(sd)
    model.eval()

    # Also load Same-Data Retrained NA-MPNN for noise robustness & biophysical anatomy comparisons!
    na_source = CanonicalDataset(na_data_utils)
    na_d = na_source.dataset
    na_ck = torch.load(root / args.na_ckpt, map_location=device, weights_only=False)
    na_model = na_model_utils.ProteinMPNN(
        node_features=128, edge_features=128, hidden_dim=128,
        num_encoder_layers=3, num_decoder_layers=3, k_neighbors=32,
        dropout=0.1, atom_dict=na_d.atom_dict, restype_to_int=na_d.restype_to_int,
        polytype_to_int=na_d.polytype_to_int, protein_augment_eps=0.0,
        dna_augment_eps=0.0, rna_augment_eps=0.0, decode_protein_first=0,
        na_ref_atom="C1'", include_pred_na_N=1, device=device,
        vocab=33, num_letters=33,
    ).to(device)
    na_model.load_state_dict(na_ck["model_state_dict"])
    na_model.eval()
    rna_na_cols = torch.tensor(
        [na_d.restype_to_int["A"], na_d.restype_to_int["C"],
         na_d.restype_to_int["G"], na_d.restype_to_int["U"]],
        dtype=torch.long, device=device,
    )

    all_eval_rows = _load_jsonl(root / "baselines/common/test.jsonl")
    if args.count > 0:
        all_eval_rows = all_eval_rows[: args.count]

    # Select 1 representative per Test cluster globally BEFORE sharding (all 73 Test clusters!)
    seen_clusters: set[str] = set()
    cluster_rep_cids: set[str] = set()
    for r in all_eval_rows:
        c = comp_map.get(r["complex_id"], r["complex_id"])
        if c not in seen_clusters:
            seen_clusters.add(c)
            cluster_rep_cids.add(r["complex_id"])

    eval_rows = all_eval_rows[args.shard_id :: args.num_shards]

    modules = {
        "load_payload": load_payload,
        "backbone_from_payload": backbone_from_payload,
        "make_design_masks": make_design_masks,
        "make_global_decode_ranks": make_global_decode_ranks,
        "make_hierarchical_decode_ranks": make_hierarchical_decode_ranks,
        "make_paired_hierarchical_decode_ranks": make_paired_hierarchical_decode_ranks,
        "build_safe_graph": build_safe_graph,
        "FrozenMPNNWrapper": FrozenMPNNWrapper,
        "interface_masks_from_payload": interface_masks_from_payload,
        "interface_contact_pairs_from_payload": interface_contact_pairs_from_payload,
        "graph_shells": graph_shells,
        "neighbor_adjacency": neighbor_adjacency,
        "UndefinedEvaluationTask": UndefinedEvaluationTask,
        "stable_seed": stable_seed,
    }

    # Accumulators
    ablation_variants = ("env_only", "phys_only", "no_wc_kernel", "no_base_gate", "full")
    ablation_deltas: dict[str, dict[str, float]] = defaultdict(dict)

    aa_group_counts = {
        m: defaultdict(int)
        for m in ("Native", "Frozen ProteinMPNN", "Same-Data NA-MPNN", "PRMPNN v4.2 (Tier-A)", "PRMPNN v4.2 (Tier-B)")
    }
    aa_20_counts = {
        m: [0] * 20
        for m in ("Native", "Frozen ProteinMPNN", "Same-Data NA-MPNN", "PRMPNN v4.2 (Tier-A)", "PRMPNN v4.2 (Tier-B)")
    }
    # 5x5 chemical-group confusion for Frozen Prior vs PRMPNN v4.2 on interface residues
    group_order = ["Pos (K/R/H)", "Neg (D/E)", "Polar (N/Q/S/T)", "Aromatic (F/Y/W)", "Hydrophobic"]
    g2i = {g: i for i, g in enumerate(group_order)}
    conf_prior_5x5 = np.zeros((5, 5), dtype=np.int64)
    conf_prmpnn_5x5 = np.zeros((5, 5), dtype=np.int64)
    de_hallucination_fate = defaultdict(int)  # Where Prior wrongly predicted D/E at native Pos(K/R/H), what did PRMPNN predict?

    rna_micro_stats = {
        zone: {m: {"ok": 0, "tot": 0} for m in ("Frozen RNA-MPNN", "Same-Data NA-MPNN", "PRMPNN v4.2 (Tier-A)", "PRMPNN v4.2 (Tier-B)")}
        for zone in ("phosphate_only_contact", "paired_dsRNA_stem_iface", "unpaired_ssRNA_base_hotspot")
    }
    wc_pair_stats = {
        m: {"wc": 0, "wobble": 0, "mismatch": 0, "tot": 0}
        for m in ("Native", "Frozen RNA-MPNN", "Same-Data NA-MPNN", "PRMPNN v4.2 (Tier-A)", "PRMPNN v4.2 (Tier-B)")
    }

    noise_sigmas = (0.0, 0.2, 0.5, 1.0, 1.5)
    noise_acc: dict[str, dict[str, float]] = defaultdict(dict)

    temps = (0.0, 0.1, 0.2, 0.3, 0.5)
    temp_records: dict[str, list[dict]] = defaultdict(list)

    specificity_scores = {
        mode: {
            "native_prior": [], "native_adapt": [],
            "charge_swap_prior": [], "charge_swap_adapt": [],
            "shuffled_prior": [], "shuffled_adapt": [],
            "halluc_prior": [], "halluc_adapt": [],
            "margin_charge_prior": [], "margin_charge_adapt": [],
            "margin_shuf_prior": [], "margin_shuf_adapt": [],
            "margin_halluc_prior": [], "margin_halluc_adapt": [],
        }
        for mode in ("tierA_safe", "tierB_full")
    }

    case_candidates: list[dict] = []
    seed_main = 20261190

    for c_idx, row in enumerate(eval_rows, 1):
        cid = row["complex_id"]
        base_cache: dict = {}
        payload = load_payload(row["payload_path"])
        p_poly = payload["sample"]["protein"]
        r_poly = payload["sample"]["rna"]

        # Precompute RNA micro-zones: phosphate-only (>4.2A), stem-paired, unpaired base-readout (<=4.0A)
        p_pts_l = [
            torch.as_tensor(res["xyz"], dtype=torch.float32).reshape(-1, 3)
            for res in payload["atoms"]["protein"] if len(res["xyz"]) > 0
        ]
        p_xyz_all = torch.cat(p_pts_l, 0) if p_pts_l else torch.zeros((0, 3))
        n_r_tot = len(payload["atoms"]["rna"])
        d_base_min = np.full(n_r_tot, 99.0, dtype=np.float32)
        if len(p_xyz_all) > 0:
            for r_j, r_res in enumerate(payload["atoms"]["rna"]):
                r_xyz = torch.as_tensor(r_res["xyz"], dtype=torch.float32).reshape(-1, 3)
                b_idx = [k for k, nm in enumerate(r_res["names"]) if nm not in RNA_SAFE_NAMES and nm != "OP3"]
                if b_idx:
                    d_base_min[r_j] = float(torch.cdist(r_xyz[b_idx], p_xyz_all).min().item())

        stem_pairs = _detect_stem_pairs(r_poly, rna_sugar_frames)
        in_stem = np.zeros(n_r_tot, dtype=bool)
        for j_s, k_s in stem_pairs:
            in_stem[j_s] = True
            in_stem[k_s] = True

        na_loaded = na_source.load(row)
        na_feat_clean = na_model_utils.featurize(
            [na_loaded], na_d.polytype_to_int, na_d.restype_to_int, na_d.atom_dict, device
        )

        # ---- 1. Component Ablations + Biophysical Anatomy + Specificity on interface_region ----
        for task_type, partner_cond, decode_pol in (
            ("joint", "partial_partner", "joint_random"),
            ("protein_only", "known_partner", "protein_first"),
            ("rna_only", "known_partner", "rna_first"),
        ):
            plan_seed = stable_seed("deep-phys-eval", seed_main, cid, task_type, "interface_region", decode_pol)
            try:
                batch = _prepare(
                    row, task_type, "interface_region", partner_cond, decode_pol,
                    plan_seed, config, pp, rp, device, modules, base_cache=base_cache,
                )
            except UndefinedEvaluationTask:
                continue

            p_im, r_im = base_cache["interface_masks"]
            p_im = p_im.reshape(-1).to(device)
            r_im = r_im.reshape(-1).to(device)
            p_des = batch["protein_design"].bool()
            r_des = batch["rna_design"].bool()
            p_if = p_des & p_im
            r_if = r_des & r_im

            prior_res = generate_autoregressive(DirectPrior(), batch, temperature=0.0)

            for tier_tag, allow_f in (("tierA", False), ("tierB", True)):
                for ab in ablation_variants:
                    res_ab = _generate_v42_ablated(
                        model, batch,
                        protein_poly=p_poly, rna_poly=r_poly,
                        protein_full_atoms=payload["atoms"]["protein"],
                        rna_full_atoms=payload["atoms"]["rna"],
                        allow_partner_full_atoms=allow_f,
                        ablation=ab, temperature=0.0,
                    )
                    if p_if.any() and task_type in ("joint", "protein_only"):
                        d_p = 100.0 * float(
                            (res_ab.protein_sequence[p_if] == batch["protein_target"][p_if]).float().mean()
                            - (prior_res.protein_sequence[p_if] == batch["protein_target"][p_if]).float().mean()
                        )
                        ablation_deltas[f"{tier_tag}|{task_type}/protein|{ab}"][cid] = d_p
                    if r_if.any() and task_type in ("joint", "rna_only"):
                        d_r = 100.0 * float(
                            (res_ab.rna_sequence[r_if] == batch["rna_target"][r_if]).float().mean()
                            - (prior_res.rna_sequence[r_if] == batch["rna_target"][r_if]).float().mean()
                        )
                        ablation_deltas[f"{tier_tag}|{task_type}/rna|{ab}"][cid] = d_r

            # Detailed Biophysical Anatomy, Case Extraction & Specificity on joint interface_region!
            if task_type == "joint":
                res_a = generate_deep_phys_v42_autoregressive(
                    model, batch, protein_poly=p_poly, rna_poly=r_poly,
                    protein_full_atoms=payload["atoms"]["protein"],
                    rna_full_atoms=payload["atoms"]["rna"],
                    allow_partner_full_atoms=False, temperature=0.0,
                )
                res_b = generate_deep_phys_v42_autoregressive(
                    model, batch, protein_poly=p_poly, rna_poly=r_poly,
                    protein_full_atoms=payload["atoms"]["protein"],
                    rna_full_atoms=payload["atoms"]["rna"],
                    allow_partner_full_atoms=True, temperature=0.0,
                )
                na_p, na_r = _na_mpnn_freerunning_greedy(
                    na_model, na_feat_clean,
                    len(batch["protein_target"]), len(batch["rna_target"]),
                    p_des, r_des, batch["protein_rank"], batch["rna_rank"],
                    _BENCH_TO_NA, _NA_TO_BENCH, rna_na_cols,
                )

                # Protein AA composition & 5x5 chemical-group confusion on 5A interface
                if p_if.any():
                    nat_p = batch["protein_target"][p_if].detach().cpu().tolist()
                    pri_p = prior_res.protein_sequence[p_if].detach().cpu().tolist()
                    nam_p = na_p[p_if].detach().cpu().tolist()
                    v42a_p = res_a.protein_sequence[p_if].detach().cpu().tolist()
                    v42b_p = res_b.protein_sequence[p_if].detach().cpu().tolist()
                    for seq_l, m_name in (
                        (nat_p, "Native"),
                        (pri_p, "Frozen ProteinMPNN"),
                        (nam_p, "Same-Data NA-MPNN"),
                        (v42a_p, "PRMPNN v4.2 (Tier-A)"),
                        (v42b_p, "PRMPNN v4.2 (Tier-B)"),
                    ):
                        for tok in seq_l:
                            aa_group_counts[m_name][_aa_group(tok)] += 1
                            aa_20_counts[m_name][tok] += 1
                    for t_true, t_pr, t_ad in zip(nat_p, pri_p, v42a_p):
                        gt_g = g2i[_aa_group(t_true)]
                        pr_g = g2i[_aa_group(t_pr)]
                        ad_g = g2i[_aa_group(t_ad)]
                        conf_prior_5x5[gt_g, pr_g] += 1
                        conf_prmpnn_5x5[gt_g, ad_g] += 1
                        if t_true in POS_IDX and t_pr in NEG_IDX:
                            de_hallucination_fate[_aa_group(t_ad)] += 1

                # RNA micro-environment stratification & stem WC/Wobble preservation
                if r_if.any():
                    r_if_idx = torch.where(r_if)[0].detach().cpu().tolist()
                    t_r_cpu = batch["rna_target"].detach().cpu().tolist()
                    seqs_r = {
                        "Frozen RNA-MPNN": prior_res.rna_sequence.detach().cpu().tolist(),
                        "Same-Data NA-MPNN": na_r.detach().cpu().tolist(),
                        "PRMPNN v4.2 (Tier-A)": res_a.rna_sequence.detach().cpu().tolist(),
                        "PRMPNN v4.2 (Tier-B)": res_b.rna_sequence.detach().cpu().tolist(),
                    }
                    for j_pos in r_if_idx:
                        if d_base_min[j_pos] > 4.2:
                            z_list = ["phosphate_only_contact"]
                        else:
                            z_list = []
                        if in_stem[j_pos]:
                            z_list.append("paired_dsRNA_stem_iface")
                        elif d_base_min[j_pos] <= 4.0:
                            z_list.append("unpaired_ssRNA_base_hotspot")
                        for z_name in z_list:
                            for m_name, s_pred in seqs_r.items():
                                rna_micro_stats[z_name][m_name]["tot"] += 1
                                if s_pred[j_pos] == t_r_cpu[j_pos]:
                                    rna_micro_stats[z_name][m_name]["ok"] += 1

                    # Stem pair canonical rate where >=1 partner is designed
                    r_des_cpu = r_des.detach().cpu().tolist()
                    all_r_seqs = {"Native": t_r_cpu, **seqs_r}
                    for j_s, k_s in stem_pairs:
                        if r_des_cpu[j_s] or r_des_cpu[k_s]:
                            for m_name, s_pred in all_r_seqs.items():
                                pair = (s_pred[j_s], s_pred[k_s])
                                wc_pair_stats[m_name]["tot"] += 1
                                if pair in WC_PAIRS:
                                    wc_pair_stats[m_name]["wc"] += 1
                                elif pair in WOBBLE_PAIRS:
                                    wc_pair_stats[m_name]["wobble"] += 1
                                else:
                                    wc_pair_stats[m_name]["mismatch"] += 1

                # Exp 5: Zero-Shot Native-vs-Decoy Binding Specificity Discrimination (73 cluster reps)!
                if cid in cluster_rep_cids and int(p_if.sum()) >= 4 and int(r_if.sum()) >= 2:
                    nat_p_t = batch["protein_target"].clone()
                    nat_r_t = batch["rna_target"].clone()

                    # Decoy 1: Charge-inverted interface protein (K/R <-> D/E) + purine/pyrimidine flip (A<->C, G<->U)
                    swap_map_p = list(range(20))
                    swap_map_p[PROTEIN_AA.index("K")] = PROTEIN_AA.index("E")
                    swap_map_p[PROTEIN_AA.index("R")] = PROTEIN_AA.index("D")
                    swap_map_p[PROTEIN_AA.index("D")] = PROTEIN_AA.index("R")
                    swap_map_p[PROTEIN_AA.index("E")] = PROTEIN_AA.index("K")
                    swap_t = torch.tensor(swap_map_p, device=device, dtype=torch.long)
                    dec_charge_p = nat_p_t.clone()
                    dec_charge_p[p_des] = swap_t[nat_p_t[p_des]]
                    dec_charge_r = nat_r_t.clone()
                    dec_charge_r[r_des] = (nat_r_t[r_des] + 1) % 4

                    # Decoy 2: Composition-preserving shuffled interface sequence
                    rng_d = np.random.default_rng(stable_seed("decoy-shuf", cid))
                    dec_shuf_p = nat_p_t.clone()
                    p_d_idx = torch.where(p_des)[0]
                    perm_p = rng_d.permutation(len(p_d_idx))
                    dec_shuf_p[p_d_idx] = nat_p_t[p_d_idx[torch.as_tensor(perm_p, device=device)]]
                    dec_shuf_r = nat_r_t.clone()
                    r_d_idx = torch.where(r_des)[0]
                    perm_r = rng_d.permutation(len(r_d_idx))
                    dec_shuf_r[r_d_idx] = nat_r_t[r_d_idx[torch.as_tensor(perm_r, device=device)]]

                    # Decoy 3: Partner-blind prior hallucinated sequence
                    dec_hal_p = prior_res.protein_sequence.clone()
                    dec_hal_r = prior_res.rna_sequence.clone()

                    for sp_key, allow_f in (("tierA_safe", False), ("tierB_full", True)):
                        ll_nat_pr, ll_nat_ad = _score_candidate_sequence_v42(
                            model, batch, nat_p_t, nat_r_t,
                            protein_poly=p_poly, rna_poly=r_poly,
                            protein_full_atoms=payload["atoms"]["protein"],
                            rna_full_atoms=payload["atoms"]["rna"],
                            allow_partner_full_atoms=allow_f,
                        )
                        ll_ch_pr, ll_ch_ad = _score_candidate_sequence_v42(
                            model, batch, dec_charge_p, dec_charge_r,
                            protein_poly=p_poly, rna_poly=r_poly,
                            protein_full_atoms=payload["atoms"]["protein"],
                            rna_full_atoms=payload["atoms"]["rna"],
                            allow_partner_full_atoms=allow_f,
                        )
                        ll_sh_pr, ll_sh_ad = _score_candidate_sequence_v42(
                            model, batch, dec_shuf_p, dec_shuf_r,
                            protein_poly=p_poly, rna_poly=r_poly,
                            protein_full_atoms=payload["atoms"]["protein"],
                            rna_full_atoms=payload["atoms"]["rna"],
                            allow_partner_full_atoms=allow_f,
                        )
                        ll_ha_pr, ll_ha_ad = _score_candidate_sequence_v42(
                            model, batch, dec_hal_p, dec_hal_r,
                            protein_poly=p_poly, rna_poly=r_poly,
                            protein_full_atoms=payload["atoms"]["protein"],
                            rna_full_atoms=payload["atoms"]["rna"],
                            allow_partner_full_atoms=allow_f,
                        )
                        sp = specificity_scores[sp_key]
                        sp["native_prior"].append(ll_nat_pr)
                        sp["native_adapt"].append(ll_nat_ad)
                        sp["charge_swap_prior"].append(ll_ch_pr)
                        sp["charge_swap_adapt"].append(ll_ch_ad)
                        sp["shuffled_prior"].append(ll_sh_pr)
                        sp["shuffled_adapt"].append(ll_sh_ad)
                        sp["halluc_prior"].append(ll_ha_pr)
                        sp["halluc_adapt"].append(ll_ha_ad)
                        sp["margin_charge_prior"].append(ll_nat_pr - ll_ch_pr)
                        sp["margin_charge_adapt"].append(ll_nat_ad - ll_ch_ad)
                        sp["margin_shuf_prior"].append(ll_nat_pr - ll_sh_pr)
                        sp["margin_shuf_adapt"].append(ll_nat_ad - ll_sh_ad)
                        sp["margin_halluc_prior"].append(ll_nat_pr - ll_ha_pr)
                        sp["margin_halluc_adapt"].append(ll_nat_ad - ll_ha_ad)

                # Exp 6: Candidate case-study record
                if int(p_if.sum()) >= 8 and int(r_if.sum()) >= 5:
                    dp_b = 100.0 * float(
                        (res_b.protein_sequence[p_if] == batch["protein_target"][p_if]).float().mean()
                        - (prior_res.protein_sequence[p_if] == batch["protein_target"][p_if]).float().mean()
                    )
                    dr_b = 100.0 * float(
                        (res_b.rna_sequence[r_if] == batch["rna_target"][r_if]).float().mean()
                        - (prior_res.rna_sequence[r_if] == batch["rna_target"][r_if]).float().mean()
                    )
                    dp_a = 100.0 * float(
                        (res_a.protein_sequence[p_if] == batch["protein_target"][p_if]).float().mean()
                        - (prior_res.protein_sequence[p_if] == batch["protein_target"][p_if]).float().mean()
                    )
                    dr_a = 100.0 * float(
                        (res_a.rna_sequence[r_if] == batch["rna_target"][r_if]).float().mean()
                        - (prior_res.rna_sequence[r_if] == batch["rna_target"][r_if]).float().mean()
                    )
                    if dp_b > 10.0 and dr_b > 10.0:
                        p_idx_l = torch.where(p_if)[0].detach().cpu().tolist()
                        r_idx_l = torch.where(r_if)[0].detach().cpu().tolist()
                        ca_xyz = p_poly["coords"][:, 1].detach().cpu().numpy().round(3).tolist()
                        c1_xyz = r_poly["coords"][:, 15].detach().cpu().numpy().round(3).tolist()
                        p_phos_xyz = r_poly["coords"][:, 0].detach().cpu().numpy().round(3).tolist()
                        case_candidates.append({
                            "complex_id": cid,
                            "component": comp_map.get(cid, cid),
                            "n_p_iface": len(p_idx_l),
                            "n_r_iface": len(r_idx_l),
                            "tierB_p_delta_pp": round(dp_b, 2),
                            "tierB_r_delta_pp": round(dr_b, 2),
                            "tierA_p_delta_pp": round(dp_a, 2),
                            "tierA_r_delta_pp": round(dr_a, 2),
                            "p_iface_indices": p_idx_l,
                            "r_iface_indices": r_idx_l,
                            "p_native": "".join(PROTEIN_AA[i] for i in batch["protein_target"][p_if].detach().cpu().tolist()),
                            "p_prior": "".join(PROTEIN_AA[i] for i in prior_res.protein_sequence[p_if].detach().cpu().tolist()),
                            "p_nampnn": "".join(PROTEIN_AA[i] for i in na_p[p_if].detach().cpu().tolist()),
                            "p_v42_tierA": "".join(PROTEIN_AA[i] for i in res_a.protein_sequence[p_if].detach().cpu().tolist()),
                            "p_v42_tierB": "".join(PROTEIN_AA[i] for i in res_b.protein_sequence[p_if].detach().cpu().tolist()),
                            "r_native": "".join(RNA_NT[i] for i in batch["rna_target"][r_if].detach().cpu().tolist()),
                            "r_prior": "".join(RNA_NT[i] for i in prior_res.rna_sequence[r_if].detach().cpu().tolist()),
                            "r_nampnn": "".join(RNA_NT[i] for i in na_r[r_if].detach().cpu().tolist()),
                            "r_v42_tierA": "".join(RNA_NT[i] for i in res_a.rna_sequence[r_if].detach().cpu().tolist()),
                            "r_v42_tierB": "".join(RNA_NT[i] for i in res_b.rna_sequence[r_if].detach().cpu().tolist()),
                            "ca_xyz": ca_xyz,
                            "c1_xyz": c1_xyz,
                            "p_phos_xyz": p_phos_xyz,
                        })

                # ---- Exp 3: 3D Backbone Coordinate Noise Stress Test (Tier-A safe_only, 73 cluster reps) ----
                if cid in cluster_rep_cids and (p_if.any() or r_if.any()):
                    p_wrapper_n = batch["protein_wrapper"]
                    r_wrapper_n = batch["rna_wrapper"]
                    for sig in noise_sigmas:
                        if sig == 0.0:
                            pr_n = prior_res
                            ad_n = res_a
                            nap_n, nar_n = na_p, na_r
                        else:
                            g_noise = torch.Generator().manual_seed(stable_seed("coord-noise", cid, int(sig * 100)))
                            p_poly_n = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in p_poly.items()}
                            r_poly_n = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in r_poly.items()}
                            p_noise = torch.randn(p_poly_n["coords"].shape, generator=g_noise) * sig
                            r_noise = torch.randn(r_poly_n["coords"].shape, generator=g_noise) * sig
                            p_poly_n["coords"] = p_poly_n["coords"] + p_noise * p_poly_n["atom_mask"].unsqueeze(-1).float()
                            r_poly_n["coords"] = r_poly_n["coords"] + r_noise * r_poly_n["atom_mask"].unsqueeze(-1).float()

                            # Re-encode Frozen Priors on the exact perturbed coordinates (unique structure_id avoids cache)!
                            pay_n = {"complete": True, "sample": dict(payload["sample"], protein=p_poly_n, rna=r_poly_n)}
                            p_bb_n = backbone_from_payload(pay_n, "protein").to(device)
                            r_bb_n = backbone_from_payload(pay_n, "rna").to(device)
                            p_ctx_n = p_wrapper_n.encode(p_bb_n, f"{cid}_noise_{sig}")
                            r_ctx_n = r_wrapper_n.encode(r_bb_n, f"{cid}_noise_{sig}")
                            batch_n = dict(batch)
                            batch_n["protein_context"] = p_ctx_n
                            batch_n["rna_context"] = r_ctx_n

                            # Recompute prior_logits on noisy coordinates for DirectPrior!
                            p_fix_n = ~p_des
                            r_fix_n = ~r_des
                            p_tok0 = batch["protein_target"].clone()
                            p_tok0[p_des] = 0
                            r_tok0 = batch["rna_target"].clone()
                            r_tok0[r_des] = 0
                            p_rl_0 = p_wrapper_n.start_rollout(p_ctx_n, p_tok0.clone(), p_fix_n, batch["protein_rank"], design_mask=p_des)
                            r_rl_0 = r_wrapper_n.start_rollout(r_ctx_n, r_tok0.clone(), r_fix_n, batch["rna_rank"], design_mask=r_des)
                            tot_n = int(p_des.sum() + r_des.sum())
                            p_seq_pr = p_tok0.clone()
                            r_seq_pr = r_tok0.clone()
                            for rk_i in range(tot_n):
                                pp_i = torch.where(batch["protein_rank"] == rk_i)[0]
                                rr_i = torch.where(batch["rna_rank"] == rk_i)[0]
                                if len(pp_i):
                                    pi = int(pp_i[0])
                                    lg_i = p_wrapper_n.advance_rollout(p_rl_0, rk_i).logits[pi]
                                    p_seq_pr[pi] = int(lg_i.argmax())
                                    cm = torch.zeros_like(p_des); cm[pi] = True
                                    p_wrapper_n.commit_rollout(p_rl_0, cm, p_seq_pr)
                                else:
                                    ri = int(rr_i[0])
                                    lg_i = r_wrapper_n.advance_rollout(r_rl_0, rk_i).logits[ri]
                                    r_seq_pr[ri] = int(lg_i.argmax())
                                    cm = torch.zeros_like(r_des); cm[ri] = True
                                    r_wrapper_n.commit_rollout(r_rl_0, cm, r_seq_pr)

                            class _ResProxy:
                                pass
                            pr_n = _ResProxy()
                            pr_n.protein_sequence = p_seq_pr
                            pr_n.rna_sequence = r_seq_pr

                            ad_n = generate_deep_phys_v42_autoregressive(
                                model, batch_n, protein_poly=p_poly_n, rna_poly=r_poly_n,
                                allow_partner_full_atoms=False, temperature=0.0,
                            )

                            # Perturb NA-MPNN input X by the same sigma!
                            na_feat_n = dict(na_feat_clean)
                            g_na = torch.Generator(device=device).manual_seed(stable_seed("coord-noise-na", cid, int(sig * 100)))
                            x_noise = torch.randn(na_feat_clean["X"].shape, device=device, generator=g_na) * sig
                            na_feat_n["X"] = na_feat_clean["X"] + x_noise * na_feat_clean["X_m"].unsqueeze(-1).float()
                            nap_n, nar_n = _na_mpnn_freerunning_greedy(
                                na_model, na_feat_n,
                                len(batch["protein_target"]), len(batch["rna_target"]),
                                p_des, r_des, batch["protein_rank"], batch["rna_rank"],
                                _BENCH_TO_NA, _NA_TO_BENCH, rna_na_cols,
                            )

                        if p_if.any():
                            noise_acc[f"sigma_{sig}|prior|protein"][cid] = 100.0 * float((pr_n.protein_sequence[p_if] == batch["protein_target"][p_if]).float().mean())
                            noise_acc[f"sigma_{sig}|nampnn|protein"][cid] = 100.0 * float((nap_n[p_if] == batch["protein_target"][p_if]).float().mean())
                            noise_acc[f"sigma_{sig}|prmpnn_v42|protein"][cid] = 100.0 * float((ad_n.protein_sequence[p_if] == batch["protein_target"][p_if]).float().mean())
                        if r_if.any():
                            noise_acc[f"sigma_{sig}|prior|rna"][cid] = 100.0 * float((pr_n.rna_sequence[r_if] == batch["rna_target"][r_if]).float().mean())
                            noise_acc[f"sigma_{sig}|nampnn|rna"][cid] = 100.0 * float((nar_n[r_if] == batch["rna_target"][r_if]).float().mean())
                            noise_acc[f"sigma_{sig}|prmpnn_v42|rna"][cid] = 100.0 * float((ad_n.rna_sequence[r_if] == batch["rna_target"][r_if]).float().mean())

                # ---- Exp 4: Temperature Diversity & Top-8 Library Coverage (73 cluster reps) ----
                if cid in cluster_rep_cids and (p_if.any() or r_if.any()):
                    for temp in temps:
                        n_samp = 1 if temp == 0.0 else 8
                        pr_p_seqs, pr_r_seqs = [], []
                        ad_p_seqs, ad_r_seqs = [], []
                        for k_s in range(n_samp):
                            s_k = seed_main + 1000 * k_s
                            pr_k = generate_autoregressive(DirectPrior(), batch, temperature=temp, seed=s_k)
                            ad_k = generate_deep_phys_v42_autoregressive(
                                model, batch, protein_poly=p_poly, rna_poly=r_poly,
                                protein_full_atoms=payload["atoms"]["protein"],
                                rna_full_atoms=payload["atoms"]["rna"],
                                allow_partner_full_atoms=True, temperature=temp, seed=s_k,
                            )
                            pr_p_seqs.append(pr_k.protein_sequence)
                            pr_r_seqs.append(pr_k.rna_sequence)
                            ad_p_seqs.append(ad_k.protein_sequence)
                            ad_r_seqs.append(ad_k.rna_sequence)

                        def _div_and_rec(seqs: list[torch.Tensor], tgt: torch.Tensor, msk: torch.Tensor):
                            accs = [100.0 * float((s[msk] == tgt[msk]).float().mean()) for s in seqs]
                            if len(seqs) <= 1:
                                div = 0.0
                            else:
                                pairs_h = []
                                for a_i in range(len(seqs)):
                                    for b_i in range(a_i + 1, len(seqs)):
                                        pairs_h.append(100.0 * float((seqs[a_i][msk] != seqs[b_i][msk]).float().mean()))
                                div = float(np.mean(pairs_h))
                            return float(np.mean(accs)), float(np.max(accs)), div

                        if p_if.any():
                            pm_pr, ptop_pr, pdiv_pr = _div_and_rec(pr_p_seqs, batch["protein_target"], p_if)
                            pm_ad, ptop_ad, pdiv_ad = _div_and_rec(ad_p_seqs, batch["protein_target"], p_if)
                            temp_records[f"T={temp}|protein"].append({
                                "cid": cid,
                                "prior_mean": pm_pr, "prior_top8": ptop_pr, "prior_div": pdiv_pr,
                                "prmpnn_mean": pm_ad, "prmpnn_top8": ptop_ad, "prmpnn_div": pdiv_ad,
                            })
                        if r_if.any():
                            rm_pr, rtop_pr, rdiv_pr = _div_and_rec(pr_r_seqs, batch["rna_target"], r_if)
                            rm_ad, rtop_ad, rdiv_ad = _div_and_rec(ad_r_seqs, batch["rna_target"], r_if)
                            temp_records[f"T={temp}|rna"].append({
                                "cid": cid,
                                "prior_mean": rm_pr, "prior_top8": rtop_pr, "prior_div": rdiv_pr,
                                "prmpnn_mean": rm_ad, "prmpnn_top8": rtop_ad, "prmpnn_div": rdiv_ad,
                            })

        if c_idx % 5 == 0 or c_idx == len(eval_rows):
            print(json.dumps({"shard": args.shard_id, "explore_done": c_idx, "total": len(eval_rows), "elapsed_sec": round(time.time() - t0, 1)}), flush=True)

    # Summarize all 6 exploration axes
    ablation_summary = {}
    for k, dmap in sorted(ablation_deltas.items()):
        mean_v, ci_v, n_c = _cluster_bootstrap_ci(dmap, comp_map)
        ablation_summary[k] = {"clusters": n_c, "iface5A_delta_pp": round(mean_v, 3), "ci95": [round(x, 3) for x in ci_v]}

    noise_summary = {}
    for k, dmap in sorted(noise_acc.items()):
        mean_v, ci_v, n_c = _cluster_bootstrap_ci(dmap, comp_map)
        noise_summary[k] = {"clusters": n_c, "iface5A_acc_macro": round(mean_v, 3), "ci95": [round(x, 3) for x in ci_v]}

    temp_summary = {}
    for k, rlist in sorted(temp_records.items()):
        temp_summary[k] = {
            "n_clusters": len(rlist),
            "prior_mean_acc": round(float(np.mean([x["prior_mean"] for x in rlist])), 3),
            "prior_top8_acc": round(float(np.mean([x["prior_top8"] for x in rlist])), 3),
            "prior_diversity_pct": round(float(np.mean([x["prior_div"] for x in rlist])), 3),
            "prmpnn_mean_acc": round(float(np.mean([x["prmpnn_mean"] for x in rlist])), 3),
            "prmpnn_top8_acc": round(float(np.mean([x["prmpnn_top8"] for x in rlist])), 3),
            "prmpnn_diversity_pct": round(float(np.mean([x["prmpnn_div"] for x in rlist])), 3),
        }

    rna_micro_summary = {}
    for z_name, mdict in rna_micro_stats.items():
        rna_micro_summary[z_name] = {
            m_name: {
                "n_sites": st["tot"],
                "acc_pct": round(100.0 * st["ok"] / max(st["tot"], 1), 3),
            }
            for m_name, st in mdict.items()
        }

    wc_summary = {}
    for m_name, st in wc_pair_stats.items():
        tot = max(st["tot"], 1)
        wc_summary[m_name] = {
            "n_pairs": st["tot"],
            "wc_pct": round(100.0 * st["wc"] / tot, 3),
            "wobble_pct": round(100.0 * st["wobble"] / tot, 3),
            "canonical_total_pct": round(100.0 * (st["wc"] + st["wobble"]) / tot, 3),
            "mismatch_pct": round(100.0 * st["mismatch"] / tot, 3),
        }

    spec_summary = {}
    for sp_key, sp in specificity_scores.items():
        spec_summary[sp_key] = {
            "n_complexes": len(sp["native_prior"]),
            "charge_swap_decoy": {
                "prior_pairwise_win_rate": round(100.0 * _auroc_from_margins(sp["margin_charge_prior"]), 2),
                "prmpnn_pairwise_win_rate": round(100.0 * _auroc_from_margins(sp["margin_charge_adapt"]), 2),
                "prior_global_auroc": round(100.0 * _standard_auroc(sp["native_prior"], sp["charge_swap_prior"]), 2),
                "prmpnn_global_auroc": round(100.0 * _standard_auroc(sp["native_adapt"], sp["charge_swap_adapt"]), 2),
                "mean_ll_margin_prior": round(float(np.mean(sp["margin_charge_prior"])) if sp["margin_charge_prior"] else 0.0, 4),
                "mean_ll_margin_prmpnn": round(float(np.mean(sp["margin_charge_adapt"])) if sp["margin_charge_adapt"] else 0.0, 4),
            },
            "shuffled_composition_decoy": {
                "prior_pairwise_win_rate": round(100.0 * _auroc_from_margins(sp["margin_shuf_prior"]), 2),
                "prmpnn_pairwise_win_rate": round(100.0 * _auroc_from_margins(sp["margin_shuf_adapt"]), 2),
                "prior_global_auroc": round(100.0 * _standard_auroc(sp["native_prior"], sp["shuffled_prior"]), 2),
                "prmpnn_global_auroc": round(100.0 * _standard_auroc(sp["native_adapt"], sp["shuffled_adapt"]), 2),
                "mean_ll_margin_prior": round(float(np.mean(sp["margin_shuf_prior"])) if sp["margin_shuf_prior"] else 0.0, 4),
                "mean_ll_margin_prmpnn": round(float(np.mean(sp["margin_shuf_adapt"])) if sp["margin_shuf_adapt"] else 0.0, 4),
            },
            "partner_blind_hallucinated_decoy": {
                "prior_pairwise_win_rate": round(100.0 * _auroc_from_margins(sp["margin_halluc_prior"]), 2),
                "prmpnn_pairwise_win_rate": round(100.0 * _auroc_from_margins(sp["margin_halluc_adapt"]), 2),
                "prior_global_auroc": round(100.0 * _standard_auroc(sp["native_prior"], sp["halluc_prior"]), 2),
                "prmpnn_global_auroc": round(100.0 * _standard_auroc(sp["native_adapt"], sp["halluc_adapt"]), 2),
                "mean_ll_margin_prior": round(float(np.mean(sp["margin_halluc_prior"])) if sp["margin_halluc_prior"] else 0.0, 4),
                "mean_ll_margin_prmpnn": round(float(np.mean(sp["margin_halluc_adapt"])) if sp["margin_halluc_adapt"] else 0.0, 4),
            },
        }

    case_candidates.sort(key=lambda x: -(x["tierB_p_delta_pp"] + 1.5 * x["tierB_r_delta_pp"]))
    top_cases = case_candidates[:5]

    out_data = {
        "split": "test",
        "n_complexes": len(eval_rows),
        "elapsed_sec": round(time.time() - t0, 2),
        "ablation_summary": ablation_summary,
        "biophysical_anatomy": {
            "protein_aa_group_counts": {k: dict(v) for k, v in aa_group_counts.items()},
            "protein_aa_20_counts": aa_20_counts,
            "protein_group_order": group_order,
            "conf_prior_5x5": conf_prior_5x5.tolist(),
            "conf_prmpnn_5x5": conf_prmpnn_5x5.tolist(),
            "de_hallucination_fate_on_native_pos": dict(de_hallucination_fate),
            "rna_micro_zone_recovery": rna_micro_summary,
            "rna_stem_basepair_integrity": wc_summary,
        },
        "coordinate_noise_robustness": noise_summary,
        "temperature_diversity_pareto": temp_summary,
        "zeroshot_specificity_discrimination": spec_summary,
        "top_bilateral_case_studies": top_cases,
        "raw_shard": (
            {
                "ablation_deltas": dict(ablation_deltas),
                "noise_acc": dict(noise_acc),
                "temp_records": dict(temp_records),
                "aa_group_counts": {k: dict(v) for k, v in aa_group_counts.items()},
                "aa_20_counts": aa_20_counts,
                "conf_prior_5x5": conf_prior_5x5.tolist(),
                "conf_prmpnn_5x5": conf_prmpnn_5x5.tolist(),
                "de_hallucination_fate": dict(de_hallucination_fate),
                "rna_micro_stats": {z: dict(md) for z, md in rna_micro_stats.items()},
                "wc_pair_stats": wc_pair_stats,
                "specificity_scores": specificity_scores,
                "case_candidates": case_candidates,
            }
            if args.num_shards > 1
            else {}
        ),
    }
    out_p = root / args.output
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_data, indent=2))
    print(json.dumps({"DONE_EXPLORATIONS": str(out_p), "elapsed_sec": round(time.time() - t0, 1)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
