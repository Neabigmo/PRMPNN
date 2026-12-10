"""Low-capacity, causal cross-polymer correction of frozen prior logits."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .edge_residual import EdgeResidualAdapter, _edge_visibility
from .geometry import RBF_BINS


class CompactDirectionalHead(nn.Module):
    def __init__(self, target_vocab: int, partner_vocab: int,
                 correction_radius: float, max_correction_logit: float) -> None:
        super().__init__()
        self.correction_radius = correction_radius
        self.max_correction_logit = max_correction_logit
        self.partner_vocab = partner_vocab
        # Geometry: four radial bins, six frame coordinates, edge weight.
        self.geometry = nn.Linear(target_vocab + 11, target_vocab)
        # Identity cannot dominate geometry at initialization.
        self.identity = nn.Linear(partner_vocab * 5, target_vocab, bias=False)
        nn.init.zeros_(self.geometry.weight)
        nn.init.zeros_(self.geometry.bias)
        nn.init.zeros_(self.identity.weight)

    def forward(self, target_logits: torch.Tensor,
                target_decode: torch.Tensor, partner_struct: torch.Tensor,
                partner_tokens: torch.Tensor, partner_fixed: torch.Tensor,
                partner_visible: torch.Tensor, partner_rank: torch.Tensor,
                target_rank: torch.Tensor, target_index: torch.Tensor,
                partner_index: torch.Tensor, edge_features: torch.Tensor,
                distances: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n = len(target_logits)
        if not len(target_index):
            return torch.zeros_like(target_logits), torch.zeros(
                n, dtype=torch.bool, device=target_logits.device)
        ti, pj = target_index, partner_index
        active = distances <= self.correction_radius
        weight = torch.exp(-distances.clamp_min(0) / 4.0) * active
        norm = weight.new_zeros(n)
        norm.index_add_(0, ti, weight)
        evidence = norm > 0

        radial = torch.exp(-0.5 * ((distances[:, None] -
                        distances.new_tensor([3.0, 5.0, 7.0, 9.0])) / 2.0).square())
        spatial = torch.cat(
            [radial, (edge_features[:, 4 * RBF_BINS:4 * RBF_BINS + 6] / 10.0)
             .clamp(-2, 2)], -1)

        def pool(values: torch.Tensor) -> torch.Tensor:
            out = values.new_zeros((n, values.shape[-1]))
            out.index_add_(0, ti, weight[:, None] * values)
            return out / norm[:, None].clamp_min(1e-8)

        geometry = torch.cat([F.log_softmax(target_logits, -1).clamp_min(-12) / 3,
                              pool(spatial), norm.log1p()[:, None]], -1)
        visible = _edge_visibility(partner_fixed, partner_visible, partner_rank,
                                   target_rank, pj, ti)
        onehot = F.one_hot(partner_tokens[pj].clamp(0, self.partner_vocab - 1),
                           self.partner_vocab).to(target_logits.dtype)
        identity = (onehot[:, :, None] *
                    torch.cat([torch.ones_like(radial[:, :1]), radial], -1)[:, None])
        identity = pool((identity * visible[:, None, None]).flatten(1))
        raw = self.geometry(geometry) + self.identity(identity)
        delta = self.max_correction_logit * torch.tanh(raw / self.max_correction_logit)
        return delta * evidence[:, None], evidence


class CompactEdgeAdapter(EdgeResidualAdapter):
    architecture_tag = "compact_edge_v1"

    def __init__(self, protein_dim: int, rna_dim: int, edge_dim: int,
                 hidden_dim: int = 128, distance_temperature: float = 4.0,
                 protein_correction_radius_angstrom: float = 12.0,
                 rna_correction_radius_angstrom: float = 12.0,
                 protein_max_correction_logit: float = 2.0,
                 rna_max_correction_logit: float = 1.5) -> None:
        super().__init__(protein_dim, rna_dim, edge_dim, hidden_dim,
                         distance_temperature, protein_correction_radius_angstrom,
                         rna_correction_radius_angstrom,
                         protein_max_correction_logit, rna_max_correction_logit)
        self.protein_head = CompactDirectionalHead(
            20, 4, protein_correction_radius_angstrom, protein_max_correction_logit)
        self.rna_head = CompactDirectionalHead(
            4, 20, rna_correction_radius_angstrom, rna_max_correction_logit)
