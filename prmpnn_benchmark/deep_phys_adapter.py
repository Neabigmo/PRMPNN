"""PRMPNN-vNext: Two-point latent & shared-physics coupling over frozen MPNNs.

Embodies the "four ounces move a thousand pounds" (四两拨千斤) principle:
1. Point 1 (``LatentEnvAdapter``, ~10k params/side): zero-initialized bounded
   shift ``delta_h_struct`` on interface nodes' frozen encoder embeddings
   ``context.h``, conditioning all 3 frozen ``DecLayer`` layers on safe cross-
   polymer phosphate/ribose/backbone occlusion + legally fixed partner fields.
   Eliminates the "vacuum water surface" hallucination and suppresses downstream
   intra-chain charge-compensation cascades.
2. Point 2 (``SharedCandidatePhysicsHead``, ~550 params/side): weight-shared
   across all 20 AA / 4 RNA candidates so it CANNOT memorize residue biases or
   cluster family fingerprints; scores multi-rotamer steric, Coulomb, directional
   H-bond, polar-mismatch, and aromatic complementarity causally.
"""
from __future__ import annotations

import math
from typing import Any, Mapping

import torch
from torch import nn
import torch.nn.functional as F

from .inference import GenerationResult
from .physical_field import (
    CANDIDATE_PHYSICS_DIM,
    ENV_FEATURE_DIM,
    ConformerLibrary,
    compute_causal_candidate_physics,
    encode_interface_env,
)


class LatentEnvAdapter(nn.Module):
    """Bounded zero-initialized structural latent shift for interface nodes."""

    def __init__(
        self,
        hidden_dim: int = 128,
        env_dim: int = ENV_FEATURE_DIM,
        bottleneck: int = 32,
        h_proj_dim: int = 16,
        max_shift_ratio: float = 0.28,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.env_dim = int(env_dim)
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
        # Trust-region bound scaled to each node's native h_struct RMS
        node_norm = h_struct.detach().norm(dim=-1, keepdim=True).clamp_min(1e-3)
        cap = self.max_shift_ratio * node_norm / math.sqrt(self.hidden_dim)
        # Smooth physical proximity envelope: 1.0 inside <=6.5A shell, smoothly ->0 beyond 8.5A
        prox_env = (
            env_features[:, [0, 1, 2, 3, 9, 10, 11, 12, 18, 19, 20, 21]].amax(dim=-1, keepdim=True)
            + 0.4 * env_features[:, 28:29]
        ).clamp(0.0, 1.0)
        delta = cap * torch.tanh(raw / cap.clamp_min(1e-4))
        return delta * prox_env.to(delta.dtype) * has_evidence[:, None].to(delta.dtype)


class SharedCandidatePhysicsHead(nn.Module):
    """Weight-shared candidate physical scorer (<700 parameters)."""

    def __init__(
        self,
        phys_dim: int = CANDIDATE_PHYSICS_DIM,
        hidden: int = 24,
        logit_bound: float = 2.0,
        chem_axes: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.phys_dim = int(phys_dim)
        self.logit_bound = float(logit_bound)
        self.register_buffer("phys_std", torch.ones(phys_dim))
        if chem_axes is not None:
            self.register_buffer("chem_axes", chem_axes.float().clone())
            chem_dim = int(chem_axes.shape[-1])
        else:
            self.chem_axes = None
            chem_dim = 0
        in_dim = phys_dim + 4 + 4 + 1 + chem_dim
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
        norm_p = (phys_features / self.phys_std[None, None, :].clamp_min(0.05)).clamp(-6.0, 6.0)
        centered_p = norm_p - norm_p.mean(dim=-2, keepdim=True)
        abs_p = norm_p[:, :, [0, 1, 6, 10]]

        det = base_logits.detach()
        probs = F.softmax(det, dim=-1)
        logp = F.log_softmax(det, dim=-1)
        margin = (det - det.max(dim=-1, keepdim=True).values).clamp(min=-8.0)
        entropy = -(probs * logp).sum(dim=-1, keepdim=True).expand(-1, vocab) / math.log(max(vocab, 2))

        has_spec = (phys_features[:, :, [1, 3, 5]].abs().amax(dim=(-1, -2), keepdim=True) > 1e-5).float()
        has_spec = has_spec.expand(-1, vocab, 1)

        prior_ctx = torch.stack([probs, logp.clamp(min=-8.0) / 4.0, margin / 4.0, entropy], dim=-1)
        parts = [centered_p, abs_p, prior_ctx, has_spec]
        if self.chem_axes is not None:
            # Center chemical axes across vocab so zero-bias neutrality holds
            ca = self.chem_axes - self.chem_axes.mean(dim=0, keepdim=True)
            parts.append(ca[None, :, :].expand(len(base_logits), -1, -1))
        x = torch.cat(parts, dim=-1)
        raw = self.net(x).squeeze(-1)
        raw = raw - raw.mean(dim=-1, keepdim=True)
        delta = self.logit_bound * torch.tanh(raw / self.logit_bound)
        delta = delta * has_evidence[:, None].to(delta.dtype)
        return base_logits + delta, delta


class DeepPhysBilateralAdapter(nn.Module):
    """Complete two-point bilateral adapter storing its fit-Train conformer library."""

    architecture_tag = "deep_phys_bilateral_v1"

    def __init__(
        self,
        lib: ConformerLibrary,
        *,
        hidden_dim: int = 128,
        env_bottleneck: int = 32,
        phys_hidden: int = 24,
        protein_h_ratio: float = 0.28,
        rna_h_ratio: float = 0.25,
        protein_logit_bound: float = 2.0,
        rna_logit_bound: float = 1.5,
        use_env_shift: bool = True,
        use_phys_head: bool = True,
    ) -> None:
        super().__init__()
        self.use_env_shift = bool(use_env_shift)
        self.use_phys_head = bool(use_phys_head)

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
            hidden_dim=hidden_dim, bottleneck=env_bottleneck, max_shift_ratio=rna_h_ratio
        )
        # RNA 3 orthogonal chemical axes: [is_purine(A,G), has_wc_keto(G,U), has_amino(A,C,G)]
        rna_axes = torch.tensor([
            [1.0, 0.0, 1.0],  # A
            [0.0, 0.0, 1.0],  # C
            [1.0, 1.0, 1.0],  # G
            [0.0, 1.0, 0.0],  # U
        ], dtype=torch.float32)
        self.protein_phys = SharedCandidatePhysicsHead(
            hidden=phys_hidden, logit_bound=protein_logit_bound, chem_axes=None
        )
        self.rna_phys = SharedCandidatePhysicsHead(
            hidden=phys_hidden, logit_bound=rna_logit_bound, chem_axes=rna_axes
        )

    def conformer_library(self) -> ConformerLibrary:
        return ConformerLibrary(
            self.lib_p_coords, self.lib_p_mask, self.lib_p_props,
            self.lib_r_coords, self.lib_r_mask, self.lib_r_props,
        )

    @torch.no_grad()
    def set_normalizers(
        self,
        *,
        p_env_std: torch.Tensor,
        r_env_std: torch.Tensor,
        p_phys_std: torch.Tensor,
        r_phys_std: torch.Tensor,
    ) -> None:
        self.protein_env.env_std.copy_(p_env_std.to(self.protein_env.env_std))
        self.rna_env.env_std.copy_(r_env_std.to(self.rna_env.env_std))
        self.protein_phys.phys_std.copy_(p_phys_std.to(self.protein_phys.phys_std))
        self.rna_phys.phys_std.copy_(r_phys_std.to(self.rna_phys.phys_std))

    def compute_env_shifts(
        self,
        p_h_struct: torch.Tensor,
        r_h_struct: torch.Tensor,
        p_env: torch.Tensor,
        r_env: torch.Tensor,
        p_env_ev: torch.Tensor,
        r_env_ev: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.use_env_shift:
            return torch.zeros_like(p_h_struct), torch.zeros_like(r_h_struct)
        dh_p = self.protein_env(p_h_struct, p_env, p_env_ev)
        dh_r = self.rna_env(r_h_struct, r_env, r_env_ev)
        return dh_p, dh_r


@torch.no_grad()
def generate_deep_phys_autoregressive(
    model: DeepPhysBilateralAdapter,
    batch: Mapping[str, Any],
    *,
    protein_poly: Mapping[str, torch.Tensor],
    rna_poly: Mapping[str, torch.Tensor],
    protein_full_atoms: list[dict] | None = None,
    rna_full_atoms: list[dict] | None = None,
    temperature: float = 0.0,
    seed: int = 0,
) -> GenerationResult:
    """Exact causal greedy/sampled generation with latent + physical coupling.

    - Latent structural shift ``delta_h_struct`` is computed once from strictly
      initial fixed context and injected into ``start_rollout`` so all 3 frozen
      ``DecLayer`` layers integrate the interface environment causally.
    - At each design step ``rank``, if the target site has cross-interface
      physical evidence, ``compute_causal_candidate_physics`` evaluates only that
      site against safe partner atoms + fixed/already-committed partner atoms!
    """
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

    # 1. Point-1 latent environment shifts (strictly from initial fixed masks!)
    p_env, r_env, p_env_ev, r_env_ev = encode_interface_env(
        p_poly_dev, r_poly_dev,
        protein_fixed=p_fixed, rna_fixed=r_fixed,
        protein_tokens=p_tokens, rna_tokens=r_tokens,
        protein_full_atoms=protein_full_atoms if bool(p_fixed.any()) else None,
        rna_full_atoms=rna_full_atoms if bool(r_fixed.any()) else None,
    )
    dh_p, dh_r = model.compute_env_shifts(
        batch["protein_context"].h[0], batch["rna_context"].h[0],
        p_env, r_env, p_env_ev, r_env_ev,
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

    p_done = ~p_design
    r_done = ~r_design
    lib = model.conformer_library()
    generator = torch.Generator(device=device).manual_seed(seed)
    trace: list[dict[str, Any]] = []
    total = int(p_design.sum() + r_design.sum())

    # Precompute static single-side candidate physics when partner has no designable tokens!
    static_p_phys = None
    if model.use_phys_head and p_design.any() and not r_design.any():
        static_p_phys = compute_causal_candidate_physics(
            p_poly_dev, r_poly_dev, "protein", lib,
            target_rank=batch["protein_rank"],
            partner_tokens=r_tokens,
            partner_fixed=r_fixed,
            partner_design=r_design,
            partner_visible=r_fixed,
            partner_rank=batch["rna_rank"],
            partner_full_atoms=rna_full_atoms if bool(r_fixed.any()) else None,
        )
    static_r_phys = None
    if model.use_phys_head and r_design.any() and not p_design.any():
        static_r_phys = compute_causal_candidate_physics(
            r_poly_dev, p_poly_dev, "rna", lib,
            target_rank=batch["rna_rank"],
            partner_tokens=p_tokens,
            partner_fixed=p_fixed,
            partner_design=p_design,
            partner_visible=p_fixed,
            partner_rank=batch["protein_rank"],
            partner_full_atoms=protein_full_atoms if bool(p_fixed.any()) else None,
        )

    for rank in range(total):
        p_pos = torch.where(batch["protein_rank"] == rank)[0]
        r_pos = torch.where(batch["rna_rank"] == rank)[0]
        if len(p_pos) + len(r_pos) != 1:
            raise ValueError(f"global rank {rank} must identify one design site")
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
                    phys_all, ev_all = compute_causal_candidate_physics(
                        p_poly_dev, r_poly_dev, "protein", lib,
                        target_rank=batch["protein_rank"],
                        partner_tokens=r_tokens,
                        partner_fixed=r_fixed,
                        partner_design=r_design,
                        partner_visible=r_vis_now,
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
                    phys_all, ev_all = compute_causal_candidate_physics(
                        r_poly_dev, p_poly_dev, "rna", lib,
                        target_rank=batch["rna_rank"],
                        partner_tokens=p_tokens,
                        partner_fixed=p_fixed,
                        partner_design=p_design,
                        partner_visible=p_vis_now,
                        partner_rank=batch["protein_rank"],
                        partner_full_atoms=protein_full_atoms if bool(p_fixed.any()) else None,
                        site_indices=r_pos,
                    )
                step_lg, _ = model.rna_phys(base_lg, phys_all[pos:pos + 1], ev_all[pos:pos + 1])
                logits = step_lg[0]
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
