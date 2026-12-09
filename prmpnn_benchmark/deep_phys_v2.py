"""PRMPNN-vNext v2: Latent Env Coupling + ESP/Cation-Pi Physics + Stem Protection."""
from __future__ import annotations

import math
from typing import Any, Mapping

import torch
from torch import nn
import torch.nn.functional as F

from .deep_phys_adapter import LatentEnvAdapter
from .inference import GenerationResult
from .physical_field import ENV_FEATURE_DIM, encode_interface_env
from .physical_field_v2 import (
    CANDIDATE_PHYSICS_V2_DIM,
    ConformerLibraryV2,
    compute_causal_candidate_physics_v2,
    compute_rna_stem_pairing_exposure,
)


class SharedCandidatePhysicsHeadV2(nn.Module):
    """Weight-shared ESP + Cation-Pi candidate scorer with stem/core confidence shield."""

    def __init__(
        self,
        vocab_size: int,
        phys_dim: int = CANDIDATE_PHYSICS_V2_DIM,
        hidden: int = 24,
        logit_bound: float = 2.0,
        stem_shield_strength: float = 0.60,
        shield_pivot: float = 0.75,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.phys_dim = int(phys_dim)
        self.logit_bound = float(logit_bound)
        self.stem_shield_strength = float(stem_shield_strength)
        self.shield_pivot = float(shield_pivot)
        # Per-candidate (V, C) Z-score normalizers eliminate intrinsic atom-count bias (e.g. G 5 H-bonds vs U 3)!
        self.register_buffer("phys_mean", torch.zeros(vocab_size, phys_dim))
        self.register_buffer("phys_std", torch.ones(vocab_size, phys_dim))
        # 15 site-centered Z-scores + 5 per-cand Z-scores [0,1,8,9,12] + 4 prior + 1 spec = 25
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

        has_spec = (phys_features[:, :, [1, 4, 7]].abs().amax(dim=(-1, -2), keepdim=True) > 1e-5).float()
        has_spec = has_spec.expand(-1, vocab, 1)

        prior_ctx = torch.stack([probs, logp.clamp(min=-8.0) / 4.0, margin / 4.0, entropy], dim=-1)
        x = torch.cat([centered_p, abs_p, prior_ctx, has_spec], dim=-1)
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


class DeepPhysV2Adapter(nn.Module):
    """PRMPNN-vNext v2 bilateral adapter with ESP dipoles, Cation-Pi, and stem shield."""

    architecture_tag = "deep_phys_bilateral_v2"

    def __init__(
        self,
        lib: ConformerLibraryV2,
        *,
        hidden_dim: int = 128,
        env_bottleneck: int = 32,
        rna_env_bottleneck: int | None = None,
        phys_hidden: int = 24,
        protein_h_ratio: float = 0.28,
        rna_h_ratio: float = 0.14,
        protein_logit_bound: float = 2.0,
        rna_logit_bound: float = 1.0,
        rna_shield_pivot: float = 0.68,
        rna_unfixed_partner_scale: float = 1.0,
        use_env_shift: bool = True,
        use_phys_head: bool = True,
    ) -> None:
        super().__init__()
        self.use_env_shift = bool(use_env_shift)
        self.use_phys_head = bool(use_phys_head)
        self.rna_env_bottleneck = int(env_bottleneck if rna_env_bottleneck is None else rna_env_bottleneck)
        self.rna_unfixed_partner_scale = float(rna_unfixed_partner_scale)

        self.register_buffer("lib_p_coords", lib.p_coords.clone())
        self.register_buffer("lib_p_mask", lib.p_mask.clone())
        self.register_buffer("lib_p_props", lib.p_props.clone())
        self.register_buffer("lib_r_coords", lib.r_coords.clone())
        self.register_buffer("lib_r_mask", lib.r_mask.clone())
        self.register_buffer("lib_r_props", lib.r_props.clone())

        self.protein_env = LatentEnvAdapter(
            hidden_dim=hidden_dim, bottleneck=env_bottleneck, max_shift_ratio=protein_h_ratio
        )
        self.rna_env = LatentEnvAdapter(
            hidden_dim=hidden_dim, bottleneck=self.rna_env_bottleneck, max_shift_ratio=rna_h_ratio
        )
        self.protein_phys = SharedCandidatePhysicsHeadV2(
            vocab_size=20, hidden=phys_hidden, logit_bound=protein_logit_bound,
            stem_shield_strength=0.40, shield_pivot=0.80,
        )
        self.rna_phys = SharedCandidatePhysicsHeadV2(
            vocab_size=4, hidden=phys_hidden, logit_bound=rna_logit_bound,
            stem_shield_strength=0.82, shield_pivot=rna_shield_pivot,
        )

    def conformer_library(self) -> ConformerLibraryV2:
        return ConformerLibraryV2(
            self.lib_p_coords, self.lib_p_mask, self.lib_p_props,
            self.lib_r_coords, self.lib_r_mask, self.lib_r_props,
        )

    @torch.no_grad()
    def set_normalizers(
        self,
        *,
        p_env_std: torch.Tensor,
        r_env_std: torch.Tensor,
        p_phys_mean: torch.Tensor,
        p_phys_std: torch.Tensor,
        r_phys_mean: torch.Tensor,
        r_phys_std: torch.Tensor,
    ) -> None:
        self.protein_env.env_std.copy_(p_env_std.to(self.protein_env.env_std))
        self.rna_env.env_std.copy_(r_env_std.to(self.rna_env.env_std))
        self.protein_phys.phys_mean.copy_(p_phys_mean.to(self.protein_phys.phys_mean))
        self.protein_phys.phys_std.copy_(p_phys_std.to(self.protein_phys.phys_std))
        self.rna_phys.phys_mean.copy_(r_phys_mean.to(self.rna_phys.phys_mean))
        self.rna_phys.phys_std.copy_(r_phys_std.to(self.rna_phys.phys_std))

    def compute_env_shifts(
        self,
        p_h_struct: torch.Tensor,
        r_h_struct: torch.Tensor,
        p_env: torch.Tensor,
        r_env: torch.Tensor,
        p_env_ev: torch.Tensor,
        r_env_ev: torch.Tensor,
        r_stem_exposure: torch.Tensor | None = None,
        protein_partner_is_fixed: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.use_env_shift:
            return torch.zeros_like(p_h_struct), torch.zeros_like(r_h_struct)
        dh_p = self.protein_env(p_h_struct, p_env, p_env_ev)
        dh_r = self.rna_env(r_h_struct, r_env, r_env_ev)
        if r_stem_exposure is not None and len(dh_r):
            dh_r = dh_r * r_stem_exposure[:, None].to(dh_r.dtype)
        if not protein_partner_is_fixed and len(dh_r):
            dh_r = dh_r * self.rna_unfixed_partner_scale
        return dh_p, dh_r


@torch.no_grad()
def generate_deep_phys_v2_autoregressive(
    model: DeepPhysV2Adapter,
    batch: Mapping[str, Any],
    *,
    protein_poly: Mapping[str, torch.Tensor],
    rna_poly: Mapping[str, torch.Tensor],
    protein_full_atoms: list[dict] | None = None,
    rna_full_atoms: list[dict] | None = None,
    temperature: float = 0.0,
    seed: int = 0,
) -> GenerationResult:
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

    p_env, r_env, p_env_ev, r_env_ev = encode_interface_env(
        p_poly_dev, r_poly_dev,
        protein_fixed=p_fixed, rna_fixed=r_fixed,
        protein_tokens=p_tokens, rna_tokens=r_tokens,
        protein_full_atoms=protein_full_atoms if bool(p_fixed.any()) else None,
        rna_full_atoms=rna_full_atoms if bool(r_fixed.any()) else None,
    )
    r_stem_exp = compute_rna_stem_pairing_exposure(r_poly_dev)
    p_partner_fixed_flag = bool(p_fixed.any())
    dh_p, dh_r = model.compute_env_shifts(
        batch["protein_context"].h[0], batch["rna_context"].h[0],
        p_env, r_env, p_env_ev, r_env_ev,
        r_stem_exposure=r_stem_exp,
        protein_partner_is_fixed=p_partner_fixed_flag,
    )

    p_rollout = batch["protein_wrapper"].start_rollout(
        batch["protein_context"], p_tokens, p_prior_base,
        batch["protein_rank"], design_mask=p_design,
        delta_h_struct=dh_p if model.use_env_shift else None,
    )
    r_rollout = batch["rna_wrapper"].start_rollout(
        batch["rna_context"], r_tokens, r_prior_base,
        batch["rna_rank"], design_mask=r_design,
        delta_h_struct=dh_r if model.use_env_shift else None,
    )

    p_logits = torch.full((len(p_tokens), 20), torch.nan, device=device)
    r_logits = torch.full((len(r_tokens), 4), torch.nan, device=device)
    p_prior_logits = torch.full_like(p_logits, torch.nan)
    r_prior_logits = torch.full_like(r_logits, torch.nan)

    p_done, r_done = ~p_design, ~r_design
    lib = model.conformer_library()
    generator = torch.Generator(device=device).manual_seed(seed)
    trace: list[dict[str, Any]] = []
    total = int(p_design.sum() + r_design.sum())

    static_p_phys = None
    if model.use_phys_head and p_design.any() and not r_design.any():
        static_p_phys = compute_causal_candidate_physics_v2(
            p_poly_dev, r_poly_dev, "protein", lib,
            target_rank=batch["protein_rank"], partner_tokens=r_tokens,
            partner_fixed=r_fixed, partner_design=r_design, partner_visible=r_fixed,
            partner_rank=batch["rna_rank"],
            partner_full_atoms=rna_full_atoms if bool(r_fixed.any()) else None,
        )
    static_r_phys = None
    if model.use_phys_head and r_design.any() and not p_design.any():
        static_r_phys = compute_causal_candidate_physics_v2(
            r_poly_dev, p_poly_dev, "rna", lib,
            target_rank=batch["rna_rank"], partner_tokens=p_tokens,
            partner_fixed=p_fixed, partner_design=p_design, partner_visible=p_fixed,
            partner_rank=batch["protein_rank"],
            partner_full_atoms=protein_full_atoms if bool(p_fixed.any()) else None,
        )

    for rank in range(total):
        p_pos = torch.where(batch["protein_rank"] == rank)[0]
        r_pos = torch.where(batch["rna_rank"] == rank)[0]
        side = "protein" if len(p_pos) else "rna"
        pos = int((p_pos if len(p_pos) else r_pos)[0])

        if side == "protein":
            p_out = batch["protein_wrapper"].advance_rollout(p_rollout, rank)
            base_lg = p_out.logits[pos:pos + 1]
            if model.use_phys_head and bool(p_env_ev[pos]):
                if static_p_phys is not None:
                    phys_all, ev_all = static_p_phys
                else:
                    r_vis_now = r_fixed | (r_done & r_design)
                    phys_all, ev_all = compute_causal_candidate_physics_v2(
                        p_poly_dev, r_poly_dev, "protein", lib,
                        target_rank=batch["protein_rank"], partner_tokens=r_tokens,
                        partner_fixed=r_fixed, partner_design=r_design, partner_visible=r_vis_now,
                        partner_rank=batch["rna_rank"],
                        partner_full_atoms=rna_full_atoms if bool(r_fixed.any()) else None,
                        site_indices=p_pos,
                    )
                step_lg, _ = model.protein_phys(base_lg, phys_all[pos:pos + 1], ev_all[pos:pos + 1])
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
            base_lg = r_out.logits[pos:pos + 1]
            if model.use_phys_head and bool(r_env_ev[pos]):
                if static_r_phys is not None:
                    phys_all, ev_all = static_r_phys
                else:
                    p_vis_now = p_fixed | (p_done & p_design)
                    phys_all, ev_all = compute_causal_candidate_physics_v2(
                        r_poly_dev, p_poly_dev, "rna", lib,
                        target_rank=batch["rna_rank"], partner_tokens=p_tokens,
                        partner_fixed=p_fixed, partner_design=p_design, partner_visible=p_vis_now,
                        partner_rank=batch["protein_rank"],
                        partner_full_atoms=protein_full_atoms if bool(p_fixed.any()) else None,
                        site_indices=r_pos,
                    )
                step_lg, r_delta = model.rna_phys(base_lg, phys_all[pos:pos + 1], ev_all[pos:pos + 1])
                r_scale = float(r_stem_exp[pos]) * (1.0 if p_partner_fixed_flag else model.rna_unfixed_partner_scale)
                logits = base_lg[0] + r_delta[0] * r_scale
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
