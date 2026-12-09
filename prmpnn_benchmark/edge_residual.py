"""Pure edge-message residual adapter for PRMPNN.

Design contract (the "pure" v1):
- Frozen ProteinMPNN / RNA-MPNN priors supply all single-side knowledge.
- For each target site, each safe cross-polymer edge contributes one learned
  message built from: edge geometry, the target's current prior state, the
  partner's identity *only when causally visible* (fixed, or partner decode
  rank earlier than the target rank), and the partner's identity-neutral
  structural encoding.
- Messages are distance-weighted pooled per target and projected to a
  vocabulary residual added to the frozen prior logits.  The output layer is
  zero-initialised, so the model is exactly the prior at initialisation.
- There is no gate, no pair energy table, no candidate geometry, no
  memory/global path.  "Should this site change" and "to which element" are
  the same residual decision.
- A target with no admissible cross edge receives an exact-zero residual.

Causality: partner token identity enters an edge message iff
    partner_fixed[j] | partner_visible[j] | (rank_j >= 0 & rank_j < rank_i)
where ``partner_visible`` is the deployment-provided mask (fixed + committed
generated tokens in free-running decoding; task-level visibility in
teacher-forced preparation).  Future native partner tokens never enter.
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from .geometry import CrossGraph


def _prior_features(logits: torch.Tensor) -> torch.Tensor:
    """Compact description of what the frozen prior currently believes."""
    probs = torch.softmax(logits, -1)
    log_probs = torch.log_softmax(logits, -1)
    entropy = -(probs * log_probs).sum(-1, keepdim=True)
    top2 = probs.topk(min(2, probs.shape[-1]), dim=-1).values
    margin = top2[..., :1] - top2[..., -1:]
    return torch.cat([probs, entropy, margin], dim=-1)


def _edge_visibility(partner_fixed: torch.Tensor,
                     partner_visible: torch.Tensor,
                     partner_rank: torch.Tensor,
                     target_rank: torch.Tensor,
                     partner_index: torch.Tensor,
                     target_index: torch.Tensor) -> torch.Tensor:
    """Causal identity visibility for each edge, [E] bool."""
    if not partner_index.numel():
        return partner_index.new_zeros((0,), dtype=torch.bool)
    pj, ti = partner_index, target_index
    rank_causal = (partner_rank[pj] >= 0) & (partner_rank[pj] < target_rank[ti])
    return partner_fixed[pj] | partner_visible[pj] | rank_causal


class DirectionalEdgeResidual(nn.Module):
    """One direction (e.g. RNA -> Protein).  Independent parameters."""

    def __init__(self, target_dim: int, partner_dim: int, target_vocab: int,
                 partner_vocab: int, edge_dim: int, hidden_dim: int,
                 distance_temperature: float, correction_radius: float,
                 max_correction_logit: float) -> None:
        super().__init__()
        self.correction_radius = float(correction_radius)
        self.max_correction_logit = float(max_correction_logit)
        self.distance_temperature = float(distance_temperature)
        self.partner_vocab = int(partner_vocab)
        # prior features: partner_vocab-free, target_vocab probs + entropy + margin
        self.target_prior_dim = target_vocab + 2
        edge_in = (edge_dim + self.target_prior_dim + target_dim
                   + partner_dim + partner_vocab + 3)
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_in, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU())
        self.target_embed = nn.Linear(target_dim + self.target_prior_dim,
                                      hidden_dim)
        self.out = nn.Linear(2 * hidden_dim, target_vocab)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, target_logits: torch.Tensor,
                target_decode: torch.Tensor, partner_struct: torch.Tensor,
                partner_tokens: torch.Tensor, partner_fixed: torch.Tensor,
                partner_visible: torch.Tensor, partner_rank: torch.Tensor,
                target_rank: torch.Tensor, target_index: torch.Tensor,
                partner_index: torch.Tensor, edge_features: torch.Tensor,
                distances: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (delta [N, vocab], evidence [N] bool)."""
        n_target = len(target_logits)
        if not target_index.numel():
            return (torch.zeros_like(target_logits),
                    torch.zeros(n_target, dtype=torch.bool,
                                device=target_logits.device))
        ti, pj = target_index, partner_index
        visible = _edge_visibility(partner_fixed, partner_visible,
                                   partner_rank, target_rank, pj, ti)
        # Geometry is always usable; ``visible`` gates only partner identity.
        in_radius = distances <= self.correction_radius
        active = in_radius

        partner_onehot = F.one_hot(
            partner_tokens[pj].clamp(0, self.partner_vocab - 1),
            self.partner_vocab).to(target_logits.dtype)
        partner_onehot = partner_onehot * visible[:, None].to(partner_onehot.dtype)
        flags = torch.stack([
            visible.to(target_logits.dtype),
            ((partner_rank[pj] >= 0) & ~partner_fixed[pj]).to(target_logits.dtype),
            in_radius.to(target_logits.dtype)], dim=-1)

        message = self.edge_mlp(torch.cat([
            edge_features,
            _prior_features(target_logits)[ti],
            target_decode[ti],
            partner_struct[pj],
            partner_onehot,
            flags], dim=-1))

        weight = torch.exp(-distances.clamp_min(0.0) / self.distance_temperature)
        weight = weight * active.to(weight.dtype)
        pooled = target_logits.new_zeros((n_target, message.shape[-1]))
        pooled.index_add_(0, ti, message * weight[:, None])
        norm = target_logits.new_zeros(n_target)
        norm.index_add_(0, ti, weight)
        pooled = pooled / norm[:, None].clamp_min(1e-8)

        context = torch.cat([
            pooled,
            self.target_embed(torch.cat([
                target_decode,
                _prior_features(target_logits)], dim=-1))], dim=-1)
        raw = self.out(context)
        delta = self.max_correction_logit * torch.tanh(
            raw / self.max_correction_logit)
        evidence = norm > 0
        delta = delta * evidence[:, None].to(delta.dtype)
        return delta, evidence


class EdgeResidualAdapter(nn.Module):
    """Two independent directional residuals on top of frozen priors."""

    requires_design_masks = True
    requires_fixed_partner_masks = True

    architecture_tag = "edge_residual_v1"

    def __init__(self, protein_dim: int, rna_dim: int, edge_dim: int,
                 hidden_dim: int = 128, distance_temperature: float = 4.0,
                 protein_correction_radius_angstrom: float = 8.0,
                 rna_correction_radius_angstrom: float = 12.0,
                 protein_max_correction_logit: float = 2.0,
                 rna_max_correction_logit: float = 1.5) -> None:
        super().__init__()
        self.protein_head = DirectionalEdgeResidual(
            protein_dim, rna_dim, 20, 4, edge_dim, hidden_dim,
            distance_temperature, protein_correction_radius_angstrom,
            protein_max_correction_logit)
        self.rna_head = DirectionalEdgeResidual(
            rna_dim, protein_dim, 4, 20, edge_dim, hidden_dim,
            distance_temperature, rna_correction_radius_angstrom,
            rna_max_correction_logit)

    def forward(self, protein_prior_logits: torch.Tensor,
                rna_prior_logits: torch.Tensor,
                protein_decode: torch.Tensor, rna_decode: torch.Tensor,
                protein_struct: torch.Tensor, rna_struct: torch.Tensor,
                protein_tokens: torch.Tensor, rna_tokens: torch.Tensor,
                protein_visible: torch.Tensor, rna_visible: torch.Tensor,
                protein_rank: torch.Tensor, rna_rank: torch.Tensor,
                graph: CrossGraph,
                protein_fixed: torch.Tensor | None = None,
                rna_fixed: torch.Tensor | None = None,
                protein_design: torch.Tensor | None = None,
                rna_design: torch.Tensor | None = None,
                **unused) -> dict[str, torch.Tensor]:
        p_fixed = (protein_visible.bool() if protein_fixed is None
                   else protein_fixed.bool())
        r_fixed = (rna_visible.bool() if rna_fixed is None
                   else rna_fixed.bool())
        pi, ri = graph.edge_index
        p_delta, p_evidence = self.protein_head(
            protein_prior_logits, protein_decode, rna_struct, rna_tokens,
            r_fixed, rna_visible.bool(), rna_rank, protein_rank,
            pi, ri, graph.edge_features, graph.distances)
        r_delta, r_evidence = self.rna_head(
            rna_prior_logits, rna_decode, protein_struct, protein_tokens,
            p_fixed, protein_visible.bool(), protein_rank, rna_rank,
            ri, pi, graph.edge_features, graph.distances)
        return {
            "protein_logits": protein_prior_logits + p_delta,
            "rna_logits": rna_prior_logits + r_delta,
            "protein_delta": p_delta,
            "rna_delta": r_delta,
            "protein_evidence_mask": p_evidence,
            "rna_evidence_mask": r_evidence,
        }

    def trainable_parameter_groups(self) -> dict[str, list[nn.Parameter]]:
        groups = {"protein": list(self.protein_head.parameters()),
                  "rna": list(self.rna_head.parameters())}
        if set(map(id, groups["protein"])) & set(map(id, groups["rna"])):
            raise RuntimeError("directional parameter groups overlap")
        return groups
