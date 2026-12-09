"""Deploy a Train-fitted low-dimensional geometric probe as a causal residual."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .edge_residual import EdgeResidualAdapter
from .geometry import RBF_BINS


class NormalizedGeometryHead(nn.Module):
    def __init__(self, vocab: int, radius: float, bound: float) -> None:
        super().__init__()
        self.correction_radius = float(radius)
        self.max_correction_logit = float(bound)
        self.register_buffer("mean", torch.zeros(vocab + 11))
        self.register_buffer("std", torch.ones(vocab + 11))
        self.probe = nn.Linear(vocab + 11, vocab)
        nn.init.zeros_(self.probe.weight)
        nn.init.zeros_(self.probe.bias)

    def load_probe(self, checkpoint: dict) -> None:
        if checkpoint["id_features"]:
            raise ValueError("geometry-only checkpoint required")
        if self.max_correction_logit != checkpoint["bound"]:
            raise ValueError("probe correction bound differs from deployed model")
        with torch.no_grad():
            self.mean.copy_(checkpoint["mean"])
            self.std.copy_(checkpoint["std"])
            self.probe.weight.copy_(checkpoint["weight"])
            self.probe.bias.copy_(checkpoint["bias"])

    def forward(self, target_logits: torch.Tensor,
                target_decode: torch.Tensor, partner_struct: torch.Tensor,
                partner_tokens: torch.Tensor, partner_fixed: torch.Tensor,
                partner_visible: torch.Tensor, partner_rank: torch.Tensor,
                target_rank: torch.Tensor, target_index: torch.Tensor,
                partner_index: torch.Tensor, edge_features: torch.Tensor,
                distances: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features, evidence = self.encode_features(
            target_logits, target_index, edge_features, distances)
        normalized = ((features - self.mean) / self.std).clamp(-6, 6)
        raw = self.probe(normalized)
        delta = self.max_correction_logit * torch.tanh(
            raw / self.max_correction_logit)
        return delta * evidence[:, None], evidence

    def encode_features(self, target_logits: torch.Tensor,
                        target_index: torch.Tensor, edge_features: torch.Tensor,
                        distances: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n = len(target_logits)
        if not target_index.numel():
            return (target_logits.new_zeros((n, self.mean.numel())),
                    torch.zeros(n, device=target_logits.device, dtype=torch.bool))
        active = distances <= self.correction_radius
        weights = torch.exp(-distances / 4.0) * active.to(distances.dtype)
        norm = weights.new_zeros(n)
        norm.index_add_(0, target_index, weights)
        radial = torch.exp(-0.5 * ((distances[:, None] -
                           distances.new_tensor([3., 5., 7., 9.])) / 2.0).square())
        spatial = torch.cat([
            radial, (edge_features[:, 4 * RBF_BINS:4 * RBF_BINS + 6] / 10.0)
            .clamp(-2, 2)], -1)
        pooled = spatial.new_zeros((n, spatial.shape[-1]))
        pooled.index_add_(0, target_index, weights[:, None] * spatial)
        pooled = pooled / norm[:, None].clamp_min(1e-8)
        features = torch.cat([F.log_softmax(target_logits, -1),
                              pooled, norm[:, None].log1p()], -1)
        return features, norm > 0


class NormalizedGeometryAdapter(EdgeResidualAdapter):
    architecture_tag = "normalized_geometry_v1"

    def __init__(self, protein_dim: int, rna_dim: int, edge_dim: int,
                 hidden_dim: int = 128, distance_temperature: float = 4.0,
                 protein_correction_radius_angstrom: float = 8.0,
                 rna_correction_radius_angstrom: float = 12.0,
                 protein_max_correction_logit: float = 2.0,
                 rna_max_correction_logit: float = 1.5) -> None:
        super().__init__(protein_dim, rna_dim, edge_dim, hidden_dim,
                         distance_temperature, protein_correction_radius_angstrom,
                         rna_correction_radius_angstrom,
                         protein_max_correction_logit, rna_max_correction_logit)
        self.protein_head = NormalizedGeometryHead(
            20, protein_correction_radius_angstrom, protein_max_correction_logit)
        self.rna_head = NormalizedGeometryHead(
            4, rna_correction_radius_angstrom, rna_max_correction_logit)
