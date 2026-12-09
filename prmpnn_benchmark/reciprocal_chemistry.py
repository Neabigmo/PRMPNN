"""Shared candidate chemistry as a reciprocal cross-polymer logit potential."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .chemistry import candidate_chemistry
from .compact_edge import CompactEdgeAdapter
from .edge_residual import _edge_visibility


class ReciprocalChemistryAdapter(CompactEdgeAdapter):
    architecture_tag = "reciprocal_chem_v1"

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
        self.pair_kernel = nn.Parameter(torch.zeros(8, 8, 4))
        self.register_buffer("protein_chemistry", candidate_chemistry("protein"))
        self.register_buffer("rna_chemistry", candidate_chemistry("rna"))

    def trainable_parameter_groups(self) -> dict[str, list[nn.Parameter]]:
        groups = super().trainable_parameter_groups()
        groups["shared_pair"] = [self.pair_kernel]
        return groups

    def forward(self, protein_prior_logits: torch.Tensor,
                rna_prior_logits: torch.Tensor,
                protein_decode: torch.Tensor, rna_decode: torch.Tensor,
                protein_struct: torch.Tensor, rna_struct: torch.Tensor,
                protein_tokens: torch.Tensor, rna_tokens: torch.Tensor,
                protein_visible: torch.Tensor, rna_visible: torch.Tensor,
                protein_rank: torch.Tensor, rna_rank: torch.Tensor,
                graph, protein_fixed: torch.Tensor | None = None,
                rna_fixed: torch.Tensor | None = None,
                protein_design: torch.Tensor | None = None,
                rna_design: torch.Tensor | None = None,
                **unused) -> dict[str, torch.Tensor]:
        out = super().forward(
            protein_prior_logits, rna_prior_logits, protein_decode, rna_decode,
            protein_struct, rna_struct, protein_tokens, rna_tokens,
            protein_visible, rna_visible, protein_rank, rna_rank, graph,
            protein_fixed=protein_fixed, rna_fixed=rna_fixed,
            protein_design=protein_design, rna_design=rna_design)
        pi, ri = graph.edge_index
        if not pi.numel():
            return out
        p_fixed = protein_visible.bool() if protein_fixed is None else protein_fixed.bool()
        r_fixed = rna_visible.bool() if rna_fixed is None else rna_fixed.bool()
        p_known = _edge_visibility(p_fixed, protein_visible.bool(),
                                   protein_rank, rna_rank, pi, ri)
        r_known = _edge_visibility(r_fixed, rna_visible.bool(),
                                   rna_rank, protein_rank, ri, pi)
        d = graph.distances
        radial = torch.exp(-0.5 * ((d[:, None] -
                       d.new_tensor([3., 5., 7., 9.])) / 2.0).square())
        pair = torch.einsum("pa,abc,rb,ec->epr",
                            self.protein_chemistry, self.pair_kernel,
                            self.rna_chemistry, radial)
        p_identity = F.one_hot(protein_tokens[pi].clamp(0, 19), 20).to(pair.dtype)
        r_identity = F.one_hot(rna_tokens[ri].clamp(0, 3), 4).to(pair.dtype)

        def pool(values: torch.Tensor, index: torch.Tensor, n: int,
                 limit: float) -> torch.Tensor:
            weight = torch.exp(-d.clamp_min(0) / 4.0) * (d <= limit)
            agg = values.new_zeros((n, values.shape[-1]))
            agg.index_add_(0, index, weight[:, None] * values)
            norm = weight.new_zeros(n)
            norm.index_add_(0, index, weight)
            return agg / norm[:, None].clamp_min(1e-8)

        p_pair = pool(torch.einsum("epr,er->ep",
                                  pair, r_identity * r_known[:, None]), pi,
                      len(protein_prior_logits), self.protein_head.correction_radius)
        r_pair = pool(torch.einsum("epr,ep->er",
                                  pair, p_identity * p_known[:, None]), ri,
                      len(rna_prior_logits), self.rna_head.correction_radius)
        for side, correction, prior, head in (
                ("protein", p_pair, protein_prior_logits, self.protein_head),
                ("rna", r_pair, rna_prior_logits, self.rna_head)):
            bound = head.max_correction_logit
            delta = bound * torch.tanh((out[f"{side}_delta"] + correction) / bound)
            out[f"{side}_delta"] = delta * out[f"{side}_evidence_mask"][:, None]
            out[f"{side}_logits"] = prior + out[f"{side}_delta"]
        return out
