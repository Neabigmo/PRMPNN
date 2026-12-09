"""Fresh bilateral candidate-pair correction for frozen single-polymer priors.

Only the identity-neutral safe graph and causally visible partner tokens enter
this model. A future design token is replaced by a structure-only proposal,
never by its native sequence or native identity-dependent coordinates.
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from .chemistry import candidate_chemistry
from .geometry import PAIR_CANDIDATE_GEOMETRY_DIM


class BilateralPairV1(nn.Module):
    requires_design_masks = True
    requires_fixed_partner_masks = True
    requires_structure_only_proposals = True

    def __init__(self, hidden: int = 48, protein_bound: float = 2.,
                 rna_bound: float = 1.5, site_readout: bool = False) -> None:
        super().__init__()
        self.protein_bound = float(protein_bound)
        self.rna_bound = float(rna_bound)
        self.site_readout = bool(site_readout)
        self.register_buffer("protein_candidates", candidate_chemistry("protein"))
        # A/C/G/U one-hot retains base identity: the old generic donor/acceptor
        # counts were identical for all four bases.
        self.register_buffer("rna_candidates", torch.eye(4))
        self.pair_network = nn.Sequential(
            nn.Linear(8 + 4 + PAIR_CANDIDATE_GEOMETRY_DIM + 8, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.pair_network[-1].weight)
        nn.init.zeros_(self.pair_network[-1].bias)
        if self.site_readout:
            # Residual nonlinear readout over the per-site edge ensemble:
            # [sum, max, min] of weighted messages plus the weight mass, so the
            # site can react to evidence count and conflict, not just the sum.
            self.protein_readout = nn.Sequential(
                nn.Linear(3 * 20 + 1, hidden), nn.SiLU(), nn.Linear(hidden, 20))
            self.rna_readout = nn.Sequential(
                nn.Linear(3 * 4 + 1, hidden), nn.SiLU(), nn.Linear(hidden, 4))
            for net in (self.protein_readout, self.rna_readout):
                nn.init.zeros_(net[-1].weight)
                nn.init.zeros_(net[-1].bias)

    @staticmethod
    def _readout_delta(message, index, weight, normalizer, n_sites, readout):
        wmsg = message * weight[:, None]
        summed = message.new_zeros(n_sites, message.shape[-1])
        summed.index_add_(0, index, wmsg)
        hi = message.new_full((n_sites, message.shape[-1]), -50.)
        hi.index_reduce_(0, index, wmsg, "amax", include_self=False)
        lo = message.new_full((n_sites, message.shape[-1]), 50.)
        lo.index_reduce_(0, index, wmsg, "amin", include_self=False)
        feat = torch.cat((summed, hi.clamp(-50., 50.), lo.clamp(-50., 50.),
                          normalizer[:, None]), -1)
        raw = summed / normalizer[:, None].clamp_min(1e-8)
        delta = torch.where((normalizer > 0)[:, None],
                            raw + readout(feat), raw)
        return delta

    @staticmethod
    def _partner_distribution(tokens: torch.Tensor,
                              visible: torch.Tensor,
                              fixed: torch.Tensor,
                              design: torch.Tensor,
                              ranks: torch.Tensor,
                              target_ranks: torch.Tensor,
                              structure_only: torch.Tensor,
                              vocab: int) -> torch.Tensor:
        legal = (fixed | (design & visible & (ranks < target_ranks)))
        proposal = F.softmax(structure_only.detach(), -1)
        known = F.one_hot(tokens.long().clamp(0, vocab - 1), vocab).to(proposal.dtype)
        return torch.where(legal[:, None], known, proposal)

    def forward(self, *, protein_prior_logits: torch.Tensor,
                rna_prior_logits: torch.Tensor,
                protein_structure_only_logits: torch.Tensor,
                rna_structure_only_logits: torch.Tensor,
                protein_tokens: torch.Tensor, rna_tokens: torch.Tensor,
                protein_visible: torch.Tensor, rna_visible: torch.Tensor,
                protein_fixed: torch.Tensor, rna_fixed: torch.Tensor,
                protein_design: torch.Tensor, rna_design: torch.Tensor,
                protein_rank: torch.Tensor, rna_rank: torch.Tensor,
                graph, ablate_partner_identity: bool = False,
                ablate_pair_geometry: bool = False, **unused) -> dict:
        pi, ri = graph.edge_index
        p_delta = torch.zeros_like(protein_prior_logits)
        r_delta = torch.zeros_like(rna_prior_logits)
        if len(pi):
            pair_geometry = graph.pair_candidate_geometry
            if (pair_geometry is None or pair_geometry.shape
                    != (len(pi), 20, 4, PAIR_CANDIDATE_GEOMETRY_DIM)):
                raise ValueError(
                    "safe candidate-pair geometry is required, got "
                    f"{None if pair_geometry is None else tuple(pair_geometry.shape)} "
                    f"for {len(pi)} edges")
            if ablate_pair_geometry:
                pair_geometry = torch.zeros_like(pair_geometry)
            pchem = self.protein_candidates.to(pair_geometry)
            rchem = self.rna_candidates.to(pair_geometry)
            n = len(pi)
            distance = graph.distances[:, None, None, None]
            radial = torch.exp(-0.5 * ((
                distance - graph.distances.new_tensor([3., 5., 7., 9., 11., 13., 15., 17.]))
                / 2.5).square())
            edge = torch.cat((
                pchem[None, :, None, :].expand(n, -1, 4, -1),
                rchem[None, None, :, :].expand(n, 20, -1, -1),
                pair_geometry,
                radial.expand(-1, 20, 4, -1),
            ), -1)
            pair_score = self.pair_network(edge).squeeze(-1)
            # The same compatibility table supplies both directions, but the
            # partner distributions obey different target-side decode ranks.
            r_partner = self._partner_distribution(
                rna_tokens[ri], rna_visible[ri], rna_fixed[ri],
                rna_design[ri], rna_rank[ri], protein_rank[pi],
                rna_structure_only_logits[ri], 4)
            p_partner = self._partner_distribution(
                protein_tokens[pi], protein_visible[pi], protein_fixed[pi],
                protein_design[pi], protein_rank[pi], rna_rank[ri],
                protein_structure_only_logits[pi], 20)
            if ablate_partner_identity:
                r_partner = F.softmax(rna_structure_only_logits[ri].detach(), -1)
                p_partner = F.softmax(protein_structure_only_logits[pi].detach(), -1)
            weight = torch.exp(-graph.distances / 4.)
            p_message = (pair_score * r_partner[:, None, :]).sum(-1)
            r_message = (pair_score * p_partner[:, :, None]).sum(-2)
            p_normalizer = weight.new_zeros(graph.n_protein)
            r_normalizer = weight.new_zeros(graph.n_rna)
            p_normalizer.index_add_(0, pi, weight)
            r_normalizer.index_add_(0, ri, weight)
            if self.site_readout:
                p_delta = self._readout_delta(
                    p_message, pi, weight, p_normalizer,
                    graph.n_protein, self.protein_readout)
                r_delta = self._readout_delta(
                    r_message, ri, weight, r_normalizer,
                    graph.n_rna, self.rna_readout)
            else:
                p_delta.index_add_(0, pi, p_message * weight[:, None])
                r_delta.index_add_(0, ri, r_message * weight[:, None])
                p_delta = p_delta / p_normalizer[:, None].clamp_min(1e-8)
                r_delta = r_delta / r_normalizer[:, None].clamp_min(1e-8)
            p_delta = p_delta - p_delta.mean(-1, keepdim=True)
            r_delta = r_delta - r_delta.mean(-1, keepdim=True)
            p_delta = self.protein_bound * torch.tanh(p_delta / self.protein_bound)
            r_delta = self.rna_bound * torch.tanh(r_delta / self.rna_bound)
        return {
            "protein_logits": protein_prior_logits + p_delta,
            "rna_logits": rna_prior_logits + r_delta,
            "protein_delta": p_delta, "rna_delta": r_delta,
            "pair_score": pair_score if len(pi) else None,
        }
