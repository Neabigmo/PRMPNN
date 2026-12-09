"""Minimal PRMPNN: one fixed candidate representation and two independent heads.

The representation is deterministic and has no trainable parameters.  It
combines frozen-prior states, safe atomic geometry, candidate templates,
candidate chemistry, and the causally visible partner distribution.  Protein
and RNA then use separate small MLPs to predict vocabulary residuals.

There is deliberately no trainable shared trunk, gate, memory, attention,
priority predictor, or learned pair table in this formal path.
"""
from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F

from .chemistry import candidate_chemistry
from .geometry import (
    CANDIDATE_GEOMETRY_DIM, PAIR_CANDIDATE_GEOMETRY_DIM, CrossGraph)
from .v3 import SideState


def _fixed_norm(value: torch.Tensor) -> torch.Tensor:
    return F.layer_norm(value, (value.shape[-1],))


def _candidate_prior_features(logits: torch.Tensor) -> torch.Tensor:
    logits = logits.detach()
    log_probability = torch.log_softmax(logits, -1)
    probability = log_probability.exp()
    vocab = logits.shape[-1]
    expanded = logits[:, None, :].expand(-1, vocab, -1)
    eye = torch.eye(vocab, dtype=torch.bool, device=logits.device)[None]
    best_other = expanded.masked_fill(eye, float("-inf")).max(-1).values
    margin = logits - best_other
    return torch.stack([log_probability, probability, margin], -1)


class FixedComplexRepresentation(nn.Module):
    """Build side-specific candidate views from one fixed complex graph."""

    def __init__(self, protein_dim: int, rna_dim: int, edge_dim: int,
                 distance_temperature: float = 4.0,
                 protein_radius: float = 8.0,
                 rna_radius: float = 12.0,
                 use_target_prior_features: bool = True) -> None:
        super().__init__()
        self.protein_dim = int(protein_dim)
        self.rna_dim = int(rna_dim)
        self.edge_dim = int(edge_dim)
        self.distance_temperature = float(distance_temperature)
        self.protein_radius = float(protein_radius)
        self.rna_radius = float(rna_radius)
        self.use_target_prior_features = bool(use_target_prior_features)
        self.register_buffer("protein_chemistry", candidate_chemistry("protein"))
        self.register_buffer("rna_chemistry", candidate_chemistry("rna"))

    def output_dim(self, target: str) -> int:
        if target == "protein":
            target_dim, partner_dim = self.protein_dim, self.rna_dim
            target_chem = int(self.protein_chemistry.shape[-1])
            partner_chem = int(self.rna_chemistry.shape[-1])
            partner_vocab = 4
        elif target == "rna":
            target_dim, partner_dim = self.rna_dim, self.protein_dim
            target_chem = int(self.rna_chemistry.shape[-1])
            partner_chem = int(self.protein_chemistry.shape[-1])
            partner_vocab = 20
        else:
            raise ValueError(f"unknown target side: {target}")
        return (2 * target_dim + 2 * partner_dim + self.edge_dim
                + partner_vocab + partner_chem + 3 + target_chem
                + target_chem * partner_chem + CANDIDATE_GEOMETRY_DIM)

    def pair_output_dim(self) -> int:
        p = int(self.protein_chemistry.shape[-1])
        r = int(self.rna_chemistry.shape[-1])
        # The pair scorer must see the *causally visible* partner state.  The
        # old pair view contained geometry/chemistry only; consequently its
        # 20x4 compatibility tensor was invariant to partner sequence and the
        # later marginalization over partner probabilities was mathematically
        # inert.  Keep both directional partner distributions as explicit
        # per-edge features.  The two prediction heads remain disjoint; this
        # only repairs the information path into each independent head.
        return (self.edge_dim + p + r + p * r + 2 * CANDIDATE_GEOMETRY_DIM
                + 20 + 4)

    def context_dim(self, target: str) -> int:
        if target == "protein":
            target_dim, partner_dim = self.protein_dim, self.rna_dim
            partner_vocab = 4
            partner_chem = int(self.rna_chemistry.shape[-1])
        elif target == "rna":
            target_dim, partner_dim = self.rna_dim, self.protein_dim
            partner_vocab = 20
            partner_chem = int(self.protein_chemistry.shape[-1])
        else:
            raise ValueError(f"unknown target side: {target}")
        return 2 * target_dim + 2 * partner_dim + self.edge_dim + partner_vocab + partner_chem + 1

    def pair_view(self, protein: SideState, rna: SideState,
                  graph: CrossGraph,
                  protein_head_partner_mode: str = "soft",
                  rna_head_partner_mode: str = "soft") -> dict[str, torch.Tensor]:
        """Build explicit [edge, amino-acid, base] physical pair features."""
        if graph.protein_candidate_geometry is None or graph.rna_candidate_geometry is None:
            raise RuntimeError("candidate-local geometry is required")
        if not graph.edge_index.numel():
            empty = protein.logits.new_zeros(
                (0, 20, 4, self.pair_output_dim()))
            pc_dim = int(self.protein_chemistry.shape[-1]) + 3
            rc_dim = int(self.rna_chemistry.shape[-1]) + 3
            return {
                "pair": empty,
                "protein_distribution": protein.logits.new_zeros((0, 20)),
                "rna_distribution": rna.logits.new_zeros((0, 4)),
                "protein_context": protein.logits.new_zeros(
                    (0, self.context_dim("protein"))),
                "rna_context": rna.logits.new_zeros(
                    (0, self.context_dim("rna"))),
                "protein_node_candidate": protein.logits.new_zeros(
                    (len(protein.logits), 20, pc_dim)),
                "rna_node_candidate": rna.logits.new_zeros(
                    (len(rna.logits), 4, rc_dim)),
                "protein_edge_candidate": protein.logits.new_zeros(
                    (0, 20, pc_dim + CANDIDATE_GEOMETRY_DIM)),
                "rna_edge_candidate": rna.logits.new_zeros(
                    (0, 4, rc_dim + CANDIDATE_GEOMETRY_DIM)),
            }
        pi, ri = graph.edge_index
        rna_distribution = self.visible_distribution(
            rna, ri, protein.decode_rank, pi, 4,
            protein_head_partner_mode)
        protein_distribution = self.visible_distribution(
            protein, pi, rna.decode_rank, ri, 20,
            rna_head_partner_mode)
        dtype, device = graph.edge_features.dtype, graph.edge_features.device
        pc = self.protein_chemistry.to(device=device, dtype=dtype)
        rc = self.rna_chemistry.to(device=device, dtype=dtype)
        outer = (pc[:, None, :, None] * rc[None, :, None, :]).reshape(20, 4, -1)
        e = len(pi)
        pair = torch.cat([
            graph.edge_features[:, None, None, :].expand(-1, 20, 4, -1),
            pc[None, :, None, :].expand(e, -1, 4, -1),
            rc[None, None, :, :].expand(e, 20, -1, -1),
            outer[None].expand(e, -1, -1, -1),
            graph.protein_candidate_geometry[:, :, None, :].expand(-1, -1, 4, -1),
            graph.rna_candidate_geometry[:, None, :, :].expand(-1, 20, -1, -1),
            # These channels are part of the trained checkpoint contract.
            # The pair MLP can form nonlinear interactions between candidate
            # chemistry/geometry and the causally visible partner state before
            # the table is centred.  Replacing them with zeros preserved tensor
            # shapes but silently changed feature semantics and invalidated
            # every existing checkpoint.  Keep only causally visible/frozen
            # distributions here; the later marginalisation remains the
            # explicit directional readout of E(a,b | context).
            protein_distribution[:, None, None, :].expand(e, 20, 4, -1),
            rna_distribution[:, None, None, :].expand(e, 20, 4, -1),
        ], -1)

        def causal_decode(side: SideState, index: torch.Tensor,
                          other_rank: torch.Tensor) -> torch.Tensor:
            visible = side.fixed[index] | (
                (side.decode_rank[index] >= 0)
                & (side.decode_rank[index] < other_rank))
            if side.structure_only_h_decode is None:
                raise RuntimeError("structure-only decoder state is required")
            return torch.where(visible[:, None], side.h_decode[index],
                               side.structure_only_h_decode[index])

        r_decode = causal_decode(rna, ri, protein.decode_rank[pi])
        p_decode = causal_decode(protein, pi, rna.decode_rank[ri])
        expected_rna_chem = rna_distribution @ rc
        expected_protein_chem = protein_distribution @ pc
        distance = (graph.distances / 12.0).clamp(0.0, 2.0)[:, None]
        protein_context = torch.cat([
            _fixed_norm(protein.h_decode[pi]), _fixed_norm(protein.h_struct[pi]),
            _fixed_norm(r_decode), _fixed_norm(rna.h_struct[ri]),
            graph.edge_features, rna_distribution, expected_rna_chem, distance,
        ], -1)
        rna_context = torch.cat([
            _fixed_norm(rna.h_decode[ri]), _fixed_norm(rna.h_struct[ri]),
            _fixed_norm(p_decode), _fixed_norm(protein.h_struct[pi]),
            graph.edge_features, protein_distribution, expected_protein_chem,
            distance,
        ], -1)
        protein_prior_features = _candidate_prior_features(protein.logits)
        rna_prior_features = _candidate_prior_features(rna.logits)
        if not self.use_target_prior_features:
            # The frozen single-side prior remains the base distribution, but
            # its target-side log-prob/margin features must not be a shortcut
            # for the interface head.  Preserve tensor shapes for checkpoint
            # compatibility while zeroing only this feature channel.
            protein_prior_features = torch.zeros_like(protein_prior_features)
            rna_prior_features = torch.zeros_like(rna_prior_features)
        protein_node_candidate = torch.cat([
            pc[None].expand(len(protein.logits), -1, -1),
            protein_prior_features,
        ], -1)
        rna_node_candidate = torch.cat([
            rc[None].expand(len(rna.logits), -1, -1),
            rna_prior_features,
        ], -1)
        protein_edge_candidate = torch.cat([
            protein_node_candidate[pi], graph.protein_candidate_geometry,
        ], -1)
        rna_edge_candidate = torch.cat([
            rna_node_candidate[ri], graph.rna_candidate_geometry,
        ], -1)
        return {
            "pair": pair,
            "protein_distribution": protein_distribution,
            "rna_distribution": rna_distribution,
            "protein_context": protein_context,
            "rna_context": rna_context,
            "protein_node_candidate": protein_node_candidate,
            "rna_node_candidate": rna_node_candidate,
            "protein_edge_candidate": protein_edge_candidate,
            "rna_edge_candidate": rna_edge_candidate,
        }

    @staticmethod
    def visible_distribution(partner: SideState, partner_index: torch.Tensor,
                             target_rank: torch.Tensor,
                             target_index: torch.Tensor,
                             vocab: int,
                             generated_mode: str = "soft") -> torch.Tensor:
        if generated_mode not in {"soft", "one_hot"}:
            raise ValueError(f"unsupported generated partner mode: {generated_mode}")
        partner_rank = partner.decode_rank[partner_index]
        fixed = partner.fixed[partner_index]
        generated = (~fixed) & (
            (partner_rank >= 0) & (partner_rank < target_rank[target_index]))
        visible = fixed | generated
        if partner.structure_only_logits is None:
            raise RuntimeError("structure-only partner proposal is required")
        visible_token = F.one_hot(
            partner.tokens[partner_index].long(), vocab).to(partner.logits.dtype)
        if generated_mode == "one_hot":
            generated_probability = visible_token
        else:
            generated_probability = torch.softmax(
                partner.logits[partner_index].detach(), -1)
        hidden_proposal = torch.softmax(
            partner.structure_only_logits[partner_index].detach(), -1)
        return torch.where(
            fixed[:, None], visible_token,
            torch.where(generated[:, None], generated_probability,
                        hidden_proposal))

    @staticmethod
    def _edge_weights(index: torch.Tensor, distances: torch.Tensor,
                      active: torch.Tensor, size: int,
                      temperature: float) -> tuple[torch.Tensor, torch.Tensor]:
        raw = torch.exp(-distances.clamp_min(0.0) / temperature)
        raw = raw * active.to(raw.dtype)
        denominator = raw.new_zeros(size)
        denominator.index_add_(0, index, raw)
        weight = raw / denominator[index].clamp_min(torch.finfo(raw.dtype).eps)
        return weight, denominator > 0

    def candidate_view(self, target: SideState, partner: SideState,
                       target_index: torch.Tensor, partner_index: torch.Tensor,
                       graph: CrossGraph, candidate_geometry: torch.Tensor,
                       target_kind: str,
                       generated_partner_mode: str = "soft",
                       ) -> tuple[torch.Tensor, torch.Tensor,
                                                  torch.Tensor, torch.Tensor]:
        if target_kind == "protein":
            target_vocab, partner_vocab = 20, 4
            target_chemistry, partner_chemistry = (
                self.protein_chemistry, self.rna_chemistry)
            radius = self.protein_radius
        elif target_kind == "rna":
            target_vocab, partner_vocab = 4, 20
            target_chemistry, partner_chemistry = (
                self.rna_chemistry, self.protein_chemistry)
            radius = self.rna_radius
        else:
            raise ValueError(f"unknown target kind: {target_kind}")
        edge_count = len(target_index)
        if candidate_geometry.shape != (
                edge_count, target_vocab, CANDIDATE_GEOMETRY_DIM):
            raise ValueError("candidate geometry shape mismatch")
        distribution = self.visible_distribution(
            partner, partner_index, target.decode_rank, target_index,
            partner_vocab, generated_partner_mode)
        partner_rank = partner.decode_rank[partner_index]
        target_rank = target.decode_rank[target_index]
        partner_visible = partner.fixed[partner_index] | (
            (partner_rank >= 0) & (partner_rank < target_rank))
        if partner.structure_only_h_decode is None:
            raise RuntimeError("structure-only partner decoder state is required")
        partner_decode = torch.where(
            partner_visible[:, None], partner.h_decode[partner_index],
            partner.structure_only_h_decode[partner_index])

        dtype, device = target.logits.dtype, target.logits.device
        target_chemistry = target_chemistry.to(device=device, dtype=dtype)
        partner_chemistry = partner_chemistry.to(device=device, dtype=dtype)
        expected_partner_chemistry = distribution @ partner_chemistry
        chemistry_outer = (
            target_chemistry[None, :, :, None]
            * expected_partner_chemistry[:, None, None, :]).reshape(
                edge_count, target_vocab, -1)
        common = torch.cat([
            _fixed_norm(target.h_decode[target_index]),
            _fixed_norm(target.h_struct[target_index]),
            _fixed_norm(partner_decode),
            _fixed_norm(partner.h_struct[partner_index]),
            graph.edge_features,
            distribution,
            expected_partner_chemistry,
        ], -1)
        candidate = torch.cat([
            common[:, None, :].expand(-1, target_vocab, -1),
            _candidate_prior_features(target.logits[target_index]),
            target_chemistry[None].expand(edge_count, -1, -1),
            chemistry_outer,
            candidate_geometry,
        ], -1)
        active = graph.distances <= radius
        weight, evidence = self._edge_weights(
            target_index, graph.distances, active, len(target.logits),
            self.distance_temperature)
        # Preserve every candidate-partner edge until after compatibility is
        # scored.  Pooling this tensor here used to erase contact hotspots and
        # partner assignment before the only trainable operation.
        return candidate, weight, evidence, distribution

    def forward(self, protein: SideState, rna: SideState,
                graph: CrossGraph,
                protein_head_partner_mode: str = "soft",
                rna_head_partner_mode: str = "soft") -> dict[str, torch.Tensor]:
        if graph.protein_candidate_geometry is None or graph.rna_candidate_geometry is None:
            raise RuntimeError("candidate-local geometry is required")
        pair_features = self.pair_view(
            protein, rna, graph, protein_head_partner_mode,
            rna_head_partner_mode)
        if graph.edge_index.numel():
            protein_index, rna_index = graph.edge_index
            protein_view, protein_weight, protein_evidence, rna_distribution = self.candidate_view(
                protein, rna, protein_index, rna_index, graph,
                graph.protein_candidate_geometry, "protein",
                protein_head_partner_mode)
            rna_view, rna_weight, rna_evidence, protein_distribution = self.candidate_view(
                rna, protein, rna_index, protein_index, graph,
                graph.rna_candidate_geometry, "rna",
                rna_head_partner_mode)
        else:
            protein_view = protein.logits.new_zeros(
                (0, 20, self.output_dim("protein")))
            rna_view = rna.logits.new_zeros(
                (0, 4, self.output_dim("rna")))
            protein_weight = protein.logits.new_zeros(0)
            rna_weight = rna.logits.new_zeros(0)
            protein_evidence = torch.zeros(
                len(protein.logits), dtype=torch.bool, device=protein.logits.device)
            rna_evidence = torch.zeros(
                len(rna.logits), dtype=torch.bool, device=rna.logits.device)
            protein_distribution = protein.logits.new_zeros((0, 20))
            rna_distribution = rna.logits.new_zeros((0, 4))
        return {
            "protein": protein_view, "rna": rna_view,
            "protein_weight": protein_weight, "rna_weight": rna_weight,
            "protein_evidence": protein_evidence,
            "rna_evidence": rna_evidence,
            "protein_distribution": protein_distribution,
            "rna_distribution": rna_distribution,
            "pair": pair_features["pair"],
            "protein_context": pair_features["protein_context"],
            "rna_context": pair_features["rna_context"],
            "protein_node_candidate": pair_features["protein_node_candidate"],
            "rna_node_candidate": pair_features["rna_node_candidate"],
            "protein_edge_candidate": pair_features["protein_edge_candidate"],
            "rna_edge_candidate": pair_features["rna_edge_candidate"],
        }


class IndependentPredictionHead(nn.Module):
    """The only trainable component for one polymer direction."""

    def __init__(self, input_dim: int, hidden_dim: int,
                 aggregation: str, pair_dim: int | None = None) -> None:
        super().__init__()
        if aggregation not in {"consensus_hotspot", "coherent_mass"}:
            raise ValueError(f"unsupported aggregation: {aggregation}")
        self.aggregation = aggregation
        # Explicit conditional compatibility: candidate-independent complex
        # context cannot create a residue/base preference by itself.  It must
        # interact with candidate-relative evidence through the product below.
        self.context = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.SiLU())
        self.candidate = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.Tanh())
        self.output = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        self.pair_compatibility = None
        if pair_dim is not None:
            self.pair_compatibility = nn.Sequential(
                nn.Linear(pair_dim, hidden_dim), nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
                nn.Linear(hidden_dim, 1))
            nn.init.zeros_(self.pair_compatibility[-1].weight)
            nn.init.zeros_(self.pair_compatibility[-1].bias)

    def forward(self, candidate_view: torch.Tensor, target_index: torch.Tensor,
                edge_weight: torch.Tensor, evidence: torch.Tensor,
                target_size: int,
                pair_view: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        if not len(candidate_view):
            zero = candidate_view.new_zeros((target_size, candidate_view.shape[1]))
            pair_zero = (candidate_view.new_zeros((0, candidate_view.shape[1], 4))
                         if pair_view is None else
                         pair_view.new_zeros(pair_view.shape[:-1]))
            return {"node_score": zero,
                    "edge_score": candidate_view.new_zeros(
                        (0, candidate_view.shape[1])),
                    "pair_score": pair_zero}
        # Compatibility is evaluated per physical edge.  Aggregate scores,
        # not representations: the weighted term captures neighborhood
        # consensus and the max term preserves a single decisive hotspot.
        context = candidate_view.mean(dim=1)
        candidate_relative = candidate_view - context[:, None, :]
        context_hidden = self.context(context)[:, None, :]
        candidate_hidden = self.candidate(candidate_relative)
        edge_score = self.output(context_hidden * candidate_hidden).squeeze(-1)
        mean_score = edge_score.new_zeros((target_size, edge_score.shape[-1]))
        mean_score.index_add_(0, target_index, edge_score * edge_weight[:, None])
        max_score = edge_score.new_full(mean_score.shape, float("-inf"))
        max_score.scatter_reduce_(
            0, target_index[:, None].expand_as(edge_score), edge_score,
            reduce="amax", include_self=True)
        max_score = torch.where(evidence[:, None], max_score,
                                torch.zeros_like(max_score))
        if self.aggregation == "coherent_mass":
            summed = edge_score.new_zeros(mean_score.shape)
            summed.index_add_(0, target_index, edge_score)
            count = edge_score.new_zeros(target_size)
            count.index_add_(0, target_index, torch.ones_like(edge_weight))
            coherent = summed / count.clamp_min(1.0).sqrt()[:, None]
            residual = 0.75 * coherent + 0.25 * max_score
        else:
            residual = 0.5 * mean_score + 0.5 * max_score
        residual = residual - residual.mean(-1, keepdim=True)
        residual = torch.where(evidence[:, None], residual,
                               torch.zeros_like(residual))
        if pair_view is None:
            pair_score = candidate_view.new_zeros((len(candidate_view),
                                                   candidate_view.shape[1], 1))
        elif self.pair_compatibility is None:
            raise RuntimeError("pair_view was supplied without pair compatibility head")
        else:
            pair_score = self.pair_compatibility(pair_view).squeeze(-1)
            pair_score = pair_score - pair_score.mean((1, 2), keepdim=True)
        return {"node_score": residual, "edge_score": edge_score,
                "pair_score": pair_score}


class IndependentErrorDetector(nn.Module):
    """Predict whether the frozen prior is wrong, without proposing a token.

    The detector consumes the same fixed candidate/partner evidence as the
    corrector, but candidate identity is pooled out before its decision.  It
    therefore answers only *where to intervene*.  Protein and RNA instantiate
    separate detectors and never share parameters.
    """

    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, candidate_view: torch.Tensor,
                target_index: torch.Tensor, edge_weight: torch.Tensor,
                evidence: torch.Tensor, target_size: int) -> torch.Tensor:
        if not len(candidate_view):
            return candidate_view.new_full((target_size,), -20.0)
        edge_context = candidate_view.mean(dim=1)
        pooled = edge_context.new_zeros((target_size, edge_context.shape[-1]))
        pooled.index_add_(0, target_index, edge_context * edge_weight[:, None])
        logits = self.network(pooled).squeeze(-1)
        return torch.where(evidence, logits, logits.new_full(logits.shape, -20.0))


class DirectionalInteractionHead(nn.Module):
    """Independent conditional-unary, pair and many-body predictor for one side.

    Every correction term is conditioned on cross-polymer context.  Candidate
    prior features are used to calibrate whether a frozen-prior decision is
    safely overridable, not as a standalone sequence predictor.
    """

    def __init__(self, pair_dim: int, context_dim: int, candidate_dim: int,
                 vocab: int, hidden_dim: int,
                 gate_policy: str = "probability",
                 max_correction_logit: float = 0.75,
                 risk_threshold: float = 0.5,
                 protein_contact_table: bool = False,
                 protein_contact_geometry: bool = False) -> None:
        super().__init__()
        if gate_policy not in {"direct", "probability", "selective"}:
            raise ValueError(f"unsupported repair gate policy: {gate_policy}")
        self.vocab = int(vocab)
        self.gate_policy = gate_policy
        if not 0.0 <= risk_threshold <= 1.0:
            raise ValueError("risk_threshold must be in [0, 1]")
        self.risk_threshold = float(risk_threshold)
        if max_correction_logit <= 0.0:
            raise ValueError("max_correction_logit must be positive")
        # This head is a residual corrector, not a second unconstrained
        # sequence model.  A declared trust region keeps delta training and
        # deployment on the same logit scale.
        self.max_correction_logit = float(max_correction_logit)
        self.pair = nn.Sequential(
            nn.Linear(pair_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, 1))
        if protein_contact_table:
            if vocab != 20:
                raise ValueError("contact table is only defined for the protein direction")
            self.contact_table = nn.Parameter(torch.zeros(4, 20, 4))
        else:
            self.register_parameter("contact_table", None)
        self.pair_geometry = None
        if protein_contact_geometry:
            if vocab != 20:
                raise ValueError("pair geometry is only defined for the protein direction")
            self.pair_geometry = nn.Sequential(
                nn.Linear(PAIR_CANDIDATE_GEOMETRY_DIM, hidden_dim),
                nn.SiLU(), nn.Linear(hidden_dim, 1))
            nn.init.zeros_(self.pair_geometry[-1].weight)
            nn.init.zeros_(self.pair_geometry[-1].bias)
        self.context = nn.Sequential(
            nn.Linear(context_dim, hidden_dim), nn.SiLU())
        self.candidate = nn.Sequential(
            nn.Linear(candidate_dim, hidden_dim), nn.Tanh())
        self.conditional_output = nn.Linear(hidden_dim, 1)
        self.neighborhood = nn.Sequential(
            nn.Linear(context_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU())
        self.node_candidate = nn.Sequential(
            nn.Linear(candidate_dim - CANDIDATE_GEOMETRY_DIM, hidden_dim),
            nn.Tanh())
        self.many_body_output = nn.Linear(hidden_dim, 1)
        # Learn whether contact multiplicity and neighbourhood coherence
        # should amplify or attenuate a directional correction.  Both gains
        # start at zero, so migrating a retained checkpoint is exactly
        # output-preserving; unlike the rejected fixed sqrt-degree multiplier,
        # each polymer learns its own bounded law from evidence.
        self.degree_gain = nn.Parameter(torch.zeros(()))
        self.coherence_gain = nn.Parameter(torch.zeros(()))
        # Eligibility cannot be inferred from edge context alone.  It must
        # see both the cross-complex neighbourhood and the target-side
        # candidate/prior state (probability, margin, chemistry and structural
        # representation already present in ``node_candidate``).  Keeping the
        # branches explicit also makes the gate side-specific without sharing
        # Protein/RNA scales or vocabularies.
        node_candidate_dim = candidate_dim - CANDIDATE_GEOMETRY_DIM
        self.gate = nn.ModuleDict({
            "context": nn.Sequential(
                nn.Linear(context_dim, hidden_dim), nn.SiLU()),
            "candidate": nn.Sequential(
                nn.Linear(node_candidate_dim, hidden_dim), nn.SiLU()),
            "output": nn.Linear(2 * hidden_dim, 1),
        })
        for layer in (self.pair[-1], self.conditional_output,
                      self.many_body_output, self.gate["output"]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    @staticmethod
    def _center(value: torch.Tensor) -> torch.Tensor:
        return value - value.mean(-1, keepdim=True)

    def forward(self, pair_view: torch.Tensor, context: torch.Tensor,
                edge_candidate: torch.Tensor,
                node_candidate: torch.Tensor,
                target_prior_logits: torch.Tensor,
                target_index: torch.Tensor, edge_weight: torch.Tensor,
                active: torch.Tensor, target_size: int,
                partner_distribution: torch.Tensor,
                target_kind: str,
                edge_distances: torch.Tensor | None = None,
                pair_candidate_geometry: torch.Tensor | None = None
                ) -> dict[str, torch.Tensor]:
        if not len(target_index):
            zero = node_candidate.new_zeros((target_size, self.vocab))
            return {"delta": zero, "raw_delta": zero,
                    "gate_logits": node_candidate.new_zeros(target_size),
                    "effective_gate": node_candidate.new_zeros(target_size),
                    "pair_node": zero,
                    "pair_delta": zero,
                    "auxiliary_delta": zero,
                    "pair_energy": pair_view.new_zeros(pair_view.shape[:-1])}

        pair_input = pair_view
        if target_kind == "protein":
            # A compatibility table E(a,b | geometry, chemistry) must be
            # independent of the currently selected RNA identity; the latter
            # selects a column only in the explicit marginalisation below.
            # Feeding the same Protein/RNA distributions into the table and
            # then marginalising by them a second time created a degenerate
            # shortcut.  Same-history audits showed a large RNA-distribution
            # intervention (0.081 RMS) collapsing to 3.5e-6 at Protein pair
            # energy and 1.0e-4 at pair delta.  Keep the fixed-width checkpoint
            # representation but neutralise its final 20+4 distribution
            # channels for the Protein table.  RNA retains its independently
            # validated expression; the two directional laws need not use
            # identical conditioning semantics.
            pair_input = pair_view.clone()
            pair_input[..., -24:] = 0.0
        energy = self.pair(pair_input).squeeze(-1)
        # The pair term is strictly non-additive; conditional unary and
        # many-body terms below carry legitimate context-modulated preferences.
        energy = (energy - energy.mean(1, keepdim=True)
                  - energy.mean(2, keepdim=True)
                  + energy.mean((1, 2), keepdim=True))
        if self.contact_table is not None:
            if target_kind != "protein" or edge_distances is None:
                raise ValueError("protein contact table requires safe edge distances")
            if edge_distances.shape != (len(target_index),):
                raise ValueError("edge distance shape mismatch")
            centers = edge_distances.new_tensor((3.0, 6.0, 9.0, 12.0))
            radial = torch.softmax(
                -((edge_distances[:, None] - centers) / 3.0).square(), dim=-1)
            table = self.contact_table
            table = (table - table.mean(1, keepdim=True)
                     - table.mean(2, keepdim=True)
                     + table.mean((1, 2), keepdim=True))
            energy = energy + torch.einsum("ed,dab->eab", radial, table)
        if self.pair_geometry is not None:
            if pair_candidate_geometry is None or pair_candidate_geometry.shape != (
                    len(target_index), 20, 4, PAIR_CANDIDATE_GEOMETRY_DIM):
                raise ValueError("pair-specific safe geometry is required")
            geometry_energy = self.pair_geometry(pair_candidate_geometry).squeeze(-1)
            energy = energy + (
                geometry_energy - geometry_energy.mean(1, keepdim=True)
                - geometry_energy.mean(2, keepdim=True)
                + geometry_energy.mean((1, 2), keepdim=True))
        if target_kind == "protein":
            pair_edge = torch.einsum("eab,eb->ea", energy,
                                     partner_distribution)
        elif target_kind == "rna":
            pair_edge = torch.einsum("eab,ea->eb", energy,
                                     partner_distribution)
        else:
            raise ValueError(f"unknown target kind: {target_kind}")

        active_float = active.to(edge_weight.dtype)
        degree = edge_weight.new_zeros(target_size)
        degree.index_add_(0, target_index, active_float)
        concentration = edge_weight.new_zeros(target_size)
        concentration.index_add_(
            0, target_index, edge_weight.square() * active_float)
        degree_feature = (torch.log1p(degree) / math.log(16.0)).clamp(0.0, 1.0)
        # For normalized positive weights, sum(w^2) is one for a single
        # dominant contact and decreases for a coherent multi-edge patch.
        coherence_feature = (1.0 - concentration).clamp(0.0, 1.0)
        aggregation_factor = torch.exp(
            0.5 * torch.tanh(self.degree_gain) * degree_feature
            + 0.5 * torch.tanh(self.coherence_gain) * coherence_feature)

        # The compatibility table is the primary directional signal.  Keep
        # it as a separate node-level categorical message instead of mixing
        # it with the old candidate/unary shortcut before supervision.
        pair_edge = self._center(pair_edge)
        pair_edge = pair_edge * active[:, None].to(pair_edge.dtype)
        pair_node = pair_edge.new_zeros((target_size, self.vocab))
        pair_node.index_add_(0, target_index,
                             pair_edge * edge_weight[:, None])
        pair_node = self._center(pair_node) * aggregation_factor[:, None]

        conditional_edge = self.conditional_output(
            self.context(context)[:, None, :]
            * self.candidate(edge_candidate)).squeeze(-1)
        conditional_edge = self._center(conditional_edge)
        edge_score = pair_edge + conditional_edge
        edge_score = edge_score * active[:, None].to(edge_score.dtype)
        local = edge_score.new_zeros((target_size, self.vocab))
        local.index_add_(0, target_index, edge_score * edge_weight[:, None])
        local = local * aggregation_factor[:, None]

        neighborhood_edge = self.neighborhood(context)
        neighborhood = neighborhood_edge.new_zeros(
            (target_size, neighborhood_edge.shape[-1]))
        neighborhood.index_add_(
            0, target_index,
            neighborhood_edge * edge_weight[:, None]
            * active[:, None].to(neighborhood_edge.dtype))
        neighborhood = neighborhood * aggregation_factor[:, None]
        many_body = self.many_body_output(
            neighborhood[:, None, :] * self.node_candidate(node_candidate)
        ).squeeze(-1)
        many_body = self._center(many_body)
        # Unary/many-body features remain available for geometry refinement,
        # but are deliberately auxiliary.  This prevents target-prior
        # shortcuts from dominating the partner-conditioned categorical path.
        auxiliary_node = self._center(
            local - pair_node + many_body)
        # ``candidate_delta`` is the one residual field used by every stage:
        # delta fitting, candidate auditing, gate labels, counterfactuals and
        # deployment.  The previous implementation trained ``raw_delta``
        # (pair + 0.25*auxiliary, bounded) but audited/deployed
        # ``pair_delta + auxiliary_delta`` (unbounded).  That silently made a
        # decreasing training loss unrelated to the actual top-1 decision.
        # Compose the full field first, then apply one trust-region bound.
        preactivation_delta = self._center(pair_node + auxiliary_node)
        candidate_delta = self.max_correction_logit * torch.tanh(
            preactivation_delta / self.max_correction_logit)
        candidate_delta = self._center(candidate_delta)
        raw_delta = candidate_delta
        # Keep the categorical compatibility signal separately observable, but
        # define the auxiliary part as the exact residual decomposition of the
        # bounded candidate field.  Thus pair + auxiliary reconstructs the
        # candidate without creating a second, unbounded correction path.
        pair_delta = self.max_correction_logit * torch.tanh(
            pair_node / self.max_correction_logit)
        pair_delta = self._center(pair_delta)
        auxiliary_delta = self._center(candidate_delta - pair_delta)

        gate_context = context.new_zeros((target_size, context.shape[-1]))
        gate_context.index_add_(
            0, target_index,
            context * edge_weight[:, None]
            * active[:, None].to(context.dtype))
        # Normalized edge weights deliberately remove degree from the
        # categorical correction, but that made the eligibility detector
        # unable to distinguish one remote cross-edge from a dense close
        # interface neighbourhood.  Preserve the fixed input width while
        # dedicating the final two gate-only channels to explicit geometric
        # sufficiency statistics: log active-neighbour count and minimum
        # normalized cross distance.  The correction heads still consume the
        # untouched context tensor above.
        active_float = active.to(context.dtype)
        neighbor_count = context.new_zeros(target_size)
        neighbor_count.index_add_(0, target_index, active_float)
        min_distance = context.new_full((target_size,), float("inf"))
        min_distance.scatter_reduce_(
            0, target_index, context[:, -1], reduce="amin", include_self=True)
        min_distance = torch.where(
            torch.isfinite(min_distance), min_distance,
            torch.zeros_like(min_distance))
        gate_context = gate_context.clone()
        gate_context[:, -2] = torch.log1p(neighbor_count) / math.log(16.0)
        gate_context[:, -1] = min_distance
        gate_context_feature = self.gate["context"](gate_context)
        # Acceptance depends on the *direction of the proposed categorical
        # change*, not merely on whether any candidate has a large feature.
        # The former vocabulary max discarded which classes the corrector was
        # boosting versus suppressing, making helpful-correction labels almost
        # unlearnable (RNA AUPRC stayed near 0.08).  Contrast the candidate
        # features selected by positive and negative residual directions.  It
        # preserves the existing parameter shapes while exposing the exact
        # intervention that the atomic gate will accept or reject.
        gate_candidate_values = self.gate["candidate"](node_candidate)
        boost_weight = torch.softmax(candidate_delta, dim=-1)
        suppress_weight = torch.softmax(-candidate_delta, dim=-1)
        gate_candidate_feature = (
            (boost_weight[..., None] * gate_candidate_values).sum(dim=1)
            - (suppress_weight[..., None] * gate_candidate_values).sum(dim=1))
        # Atomic acceptance is a decision about an explicit intervention.
        # Expose its deterministic decision geometry directly instead of
        # asking a small gate to reconstruct it from a pooled hidden vector:
        # whether top-1 changes, prior/candidate confidence margins, and the
        # correction magnitude.  Reuse four existing hidden channels so old
        # candidate checkpoints remain shape-compatible.
        prior_top2 = target_prior_logits.topk(2, dim=-1).values
        candidate_logits = target_prior_logits + candidate_delta
        candidate_top2 = candidate_logits.topk(2, dim=-1).values
        action_features = torch.stack([
            (target_prior_logits.argmax(-1)
             != candidate_logits.argmax(-1)).to(candidate_logits.dtype),
            torch.tanh((prior_top2[:, 0] - prior_top2[:, 1]) / 2.0),
            torch.tanh((candidate_top2[:, 0] - candidate_top2[:, 1]) / 2.0),
            torch.sqrt(candidate_delta.square().mean(-1) + 1e-8)
            / self.max_correction_logit,
        ], -1)
        gate_candidate_feature = gate_candidate_feature.clone()
        if target_kind == "rna":
            # RNA action utility is transition-specific: A->G and U->C may
            # have identical confidence/magnitude statistics but opposite
            # interface compatibility.  The former scalar gate compressed
            # away both categorical endpoints and consequently memorised
            # balanced training actions while Val AUPRC collapsed.  Reserve
            # eight shape-compatible channels for the explicit 4-state prior
            # and proposed identities.  Protein retains its independent
            # 20-class representation and unchanged gate contract.
            prior_identity = F.one_hot(
                target_prior_logits.argmax(-1), num_classes=4).to(
                    gate_candidate_feature.dtype)
            candidate_identity = F.one_hot(
                candidate_logits.argmax(-1), num_classes=4).to(
                    gate_candidate_feature.dtype)
            gate_candidate_feature[:, -12:-8] = prior_identity
            gate_candidate_feature[:, -8:-4] = candidate_identity
        gate_candidate_feature[:, -4:] = action_features
        if target_kind == "rna":
            # RNA transition utility is conditional on the local interface:
            # the same proposed base change can be helpful in one chemical
            # environment and harmful in another.  The former final linear
            # layer received context and action in two disjoint blocks, so it
            # could only learn context_score + action_score and had no term
            # capable of representing their interaction.  Preserve the input
            # width but expose a multiplicative environment-action channel.
            gate_input = torch.cat([
                gate_context_feature,
                gate_context_feature * gate_candidate_feature], -1)
        else:
            gate_input = torch.cat([
                gate_context_feature, gate_candidate_feature], -1)
        gate_logits = self.gate["output"](gate_input).squeeze(-1)
        # Exact prior identity at initialization while allowing the gate to
        # learn an explicit repair confidence instead of hiding it in scale.
        effective_gate = torch.sigmoid(gate_logits)
        if self.gate_policy == "selective":
            # The gate is supervised as P(frozen prior is wrong).  Treat it
            # as an actual repair decision at deployment: predicted-correct
            # prior sites must remain exact prior identity instead of receiving
            # a small but cumulatively destructive residual.
            # A zero-initialized gate has probability exactly 0.5 and must be
            # closed. Otherwise the first delta update is deployed everywhere
            # before the gate has learned any selectivity.
            effective_gate = effective_gate * (effective_gate > self.risk_threshold).to(
                effective_gate.dtype)
        # The gate is supervised against the effect of applying the complete
        # ``candidate_delta``.  Deployment must therefore accept or reject
        # that same intervention atomically.  Leaving ``pair_delta`` always on
        # made helpful-correction labels semantically impossible to learn:
        # a closed gate could still regress through the pair path, while an
        # open gate did not reproduce the candidate used to create its label.
        delta = effective_gate[:, None] * candidate_delta
        return {"delta": delta, "raw_delta": raw_delta,
                "candidate_delta": candidate_delta,
                "pair_node": pair_node,
                "pair_delta": pair_delta,
                "auxiliary_delta": auxiliary_delta,
                "gate_logits": gate_logits, "pair_energy": energy,
                "effective_gate": effective_gate,
                "conditional_edge": conditional_edge,
                "many_body": many_body}


class MinimalBilateralCore(nn.Module):
    def __init__(self, protein_dim: int, rna_dim: int, edge_dim: int,
                 hidden_dim: int = 64, distance_temperature: float = 4.0,
                 protein_radius: float = 8.0, rna_radius: float = 12.0,
                 interface_block_fraction_protein: float = 0.15,
                 interface_block_fraction_rna: float = 0.50,
                 protein_head_partner_mode: str = "soft",
                 rna_head_partner_mode: str = "soft",
                 protein_gate_policy: str = "probability",
                 rna_gate_policy: str = "probability",
                 use_target_prior_features: bool = True,
                 protein_max_correction_logit: float = 0.75,
                 rna_max_correction_logit: float = 0.75,
                 protein_risk_threshold: float = 0.5,
                 rna_risk_threshold: float = 0.5,
                 protein_correction_scale: float = 1.0,
                 rna_correction_scale: float = 1.0,
                 risk_temperature: float = 0.05,
                 max_learned_correction_scale: float = 4.0,
                 protein_contact_table: bool = False,
                 protein_contact_geometry: bool = False) -> None:
        super().__init__()
        self.interface_block_fraction_protein = float(interface_block_fraction_protein)
        self.interface_block_fraction_rna = float(interface_block_fraction_rna)
        self.protein_head_partner_mode = str(protein_head_partner_mode)
        self.rna_head_partner_mode = str(rna_head_partner_mode)
        self.protein_contact_table = bool(protein_contact_table)
        self.protein_contact_geometry = bool(protein_contact_geometry)
        if protein_gate_policy not in {"direct", "probability", "selective"}:
            raise ValueError(f"unsupported protein gate policy: {protein_gate_policy}")
        if rna_gate_policy not in {"direct", "probability", "selective"}:
            raise ValueError(f"unsupported RNA gate policy: {rna_gate_policy}")
        self.protein_gate_policy = str(protein_gate_policy)
        self.rna_gate_policy = str(rna_gate_policy)
        self.representation = FixedComplexRepresentation(
            protein_dim, rna_dim, edge_dim, distance_temperature,
            protein_radius, rna_radius, use_target_prior_features)
        # One prediction path per side.  The representation is shared only as
        # a deterministic vocabulary; no trainable parameter is shared.  The
        # aggregation laws are deliberately side-specific because a protein
        # hotspot and a short coherent RNA contact patch are not equivalent.
        # The explicit directional compatibility heads are the primary
        # predictors.  A previous refactor left these heads defined above but
        # never instantiated: the formal model still used the legacy
        # candidate-mean MLP and relegated the 20x4 interaction tensor to a
        # tiny auxiliary residual.  Each side now owns its complete pair,
        # conditional-unary, many-body and gate path; no trainable parameter
        # is shared across polymer directions.
        protein_candidate_dim = int(self.representation.protein_chemistry.shape[-1]) + 3 + CANDIDATE_GEOMETRY_DIM
        rna_candidate_dim = int(self.representation.rna_chemistry.shape[-1]) + 3 + CANDIDATE_GEOMETRY_DIM
        self.protein_head = DirectionalInteractionHead(
            self.representation.pair_output_dim(),
            self.representation.context_dim("protein"),
            protein_candidate_dim, 20, hidden_dim,
            protein_gate_policy, protein_max_correction_logit,
            protein_risk_threshold, protein_contact_table,
            protein_contact_geometry)
        self.rna_head = DirectionalInteractionHead(
            self.representation.pair_output_dim(),
            self.representation.context_dim("rna"),
            rna_candidate_dim, 4, hidden_dim,
            rna_gate_policy, rna_max_correction_logit,
            rna_risk_threshold)
        self.protein_max_correction_logit = float(protein_max_correction_logit)
        self.rna_max_correction_logit = float(rna_max_correction_logit)
        for name, value in (("protein_risk_threshold", protein_risk_threshold),
                            ("rna_risk_threshold", rna_risk_threshold)):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if protein_correction_scale < 0.0 or rna_correction_scale < 0.0:
            raise ValueError("correction scales must be non-negative")
        if max_learned_correction_scale <= 0.0:
            raise ValueError("max_learned_correction_scale must be positive")
        if risk_temperature <= 0.0:
            raise ValueError("risk_temperature must be positive")
        self.protein_risk_threshold = float(protein_risk_threshold)
        self.rna_risk_threshold = float(rna_risk_threshold)
        self.max_learned_correction_scale = float(max_learned_correction_scale)
        # The scales are independent trainable trust-region multipliers.  A
        # fixed 1.0 multiplier made the two vocabularies share an accidental
        # correction budget even though their prior margins and error rates
        # are different.  The exponential parameterization keeps each scale
        # positive while the deployment clamp prevents an unstable runaway.
        self.protein_correction_scale_logit = nn.Parameter(torch.tensor(
            self._encode_correction_scale(float(protein_correction_scale))))
        self.rna_correction_scale_logit = nn.Parameter(torch.tensor(
            self._encode_correction_scale(float(rna_correction_scale))))
        self.risk_temperature = float(risk_temperature)
        self.directional_stage = {"protein": "all", "rna": "all"}

    def _encode_correction_scale(self, value: float) -> float:
        """Map a physical scale into the smooth bounded parameter space."""
        if value <= 0.0:
            raise ValueError("correction scale must be positive")
        ratio = min(value / self.max_learned_correction_scale, 1.0 - 1.0e-7)
        return math.log(ratio) - math.log1p(-ratio)

    def _correction_scale(self, side: str) -> torch.Tensor:
        parameter = (self.protein_correction_scale_logit
                     if side == "protein" else self.rna_correction_scale_logit)
        return self.max_learned_correction_scale * torch.sigmoid(parameter)

    def set_correction_scale_(self, side: str, value: float) -> None:
        parameter = (self.protein_correction_scale_logit
                     if side == "protein" else self.rna_correction_scale_logit)
        with torch.no_grad():
            parameter.fill_(self._encode_correction_scale(float(value)))

    def _deploy_gate(self, risk: torch.Tensor, side: str) -> torch.Tensor:
        """Convert calibrated error risk into the deployed residual weight.

        ``risk`` is already a sigmoid probability.  Applying another sigmoid
        to ``(risk-threshold)/temperature`` silently changed the configured
        probability gate into a sharp, mostly-closed gate.  Keep the soft
        probability semantics for the default policy and reserve thresholding
        for the explicit selective policy.
        """
        policy = (self.protein_gate_policy if side == "protein"
                  else self.rna_gate_policy)
        threshold = (self.protein_risk_threshold if side == "protein"
                     else self.rna_risk_threshold)
        # Delta fitting must learn the candidate correction itself, before
        # the frozen deployment gate is allowed to suppress it.  With the
        # selective policy, a freshly calibrated gate commonly starts below
        # the deployment threshold (risk ~= 0.5, threshold 0.6); reusing that
        # hard decision here makes the correction path identically zero and
        # removes its gradient.  The gate is still used by normal inference
        # and by the subsequent gate-calibration stage.
        if self.directional_stage.get(side) == "delta":
            return torch.ones_like(risk)
        # In direct categorical deployment the side-specific value head is
        # itself the intervention policy.  Its loss jointly learns to repair
        # prior-wrong interface sites, preserve prior-correct sites, and stay
        # at exact prior identity outside the interface.  Applying a second
        # binary classifier here would change the function between delta
        # training and validation and discard the class-wise action values.
        if policy == "direct":
            return torch.ones_like(risk)
        if policy == "probability":
            return risk
        # Eligibility is a deployment decision, not a second amplitude knob.
        # A sharp sigmoid still applies substantial correction below the
        # threshold (e.g. risk 0.46 -> weight 0.31 at T=0.05), which caused
        # the observed off-interface damage to grow with training.  Gate
        # stages are trained separately; during frozen-gate delta fitting and
        # inference a rejected node must receive exact prior identity.
        return (risk > threshold).to(risk.dtype)

    @staticmethod
    def _aggregate_pair_to_nodes(pair_score: torch.Tensor,
                                  partner_distribution: torch.Tensor,
                                  target_index: torch.Tensor,
                                  edge_weight: torch.Tensor,
                                  evidence: torch.Tensor,
                                  target_size: int,
                                  target_kind: str) -> torch.Tensor:
        """Project non-separable edge compatibility into sequence logits.

        Pair scores used to stop at the auxiliary ``pair_score`` output.  The
        residual sequence heads therefore had no gradient path from the
        explicit 20x4 interface compatibility module.  This projection keeps
        the full pair tensor until after compatibility is evaluated, then
        marginalizes only over the currently visible partner distribution for
        the requested direction.
        """
        if not pair_score.numel():
            vocab = 20 if target_kind == "protein" else 4
            return pair_score.new_zeros((target_size, vocab))
        if target_kind == "protein":
            edge_score = torch.einsum(
                "eab,eb->ea", pair_score, partner_distribution)
        elif target_kind == "rna":
            edge_score = torch.einsum(
                "eab,ea->eb", pair_score, partner_distribution)
        else:
            raise ValueError(f"unknown target kind: {target_kind}")
        edge_score = edge_score - edge_score.mean(-1, keepdim=True)
        edge_score = edge_score * evidence[target_index, None].to(edge_score.dtype)
        node_score = edge_score.new_zeros((target_size, edge_score.shape[-1]))
        node_score.index_add_(0, target_index, edge_score * edge_weight[:, None])
        return node_score

    def trainable_parameter_groups(self) -> dict[str, list[nn.Parameter]]:
        protein = list(self.protein_head.parameters()) + [self.protein_correction_scale_logit]
        rna = list(self.rna_head.parameters()) + [self.rna_correction_scale_logit]
        if set(map(id, protein)) & set(map(id, rna)):
            raise RuntimeError("directional parameter groups overlap")
        return {"protein": protein, "rna": rna}

    def set_directional_stage(self, side: str, stage: str) -> None:
        if side not in {"protein", "rna"}:
            raise ValueError(f"unknown direction: {side}")
        if stage not in {"all", "gate", "delta"}:
            raise ValueError("unknown two-stage mode")
        self.directional_stage[side] = stage
        target = self.protein_head if side == "protein" else self.rna_head
        scale = (self.protein_correction_scale_logit
                 if side == "protein" else self.rna_correction_scale_logit)
        other = self.rna_head if side == "protein" else self.protein_head
        # A directional stage owns exactly one prediction partition.  Leaving
        # the opposite head trainable does not merely waste autograd work: its
        # gradients accumulate because the selected-side optimizer neither
        # clears nor steps them.  That violated the claimed no-cross-gradient
        # contract and contributed to the long-run memory growth seen in the
        # refinement run.  Optimizer construction does not require the
        # inactive partition to have ``requires_grad=True``; its own stage
        # re-enables it when selected.
        for parameter in other.parameters():
            parameter.requires_grad_(False)
        other_scale = (self.rna_correction_scale_logit
                       if side == "protein"
                       else self.protein_correction_scale_logit)
        other_scale.requires_grad_(False)
        for name, parameter in target.named_parameters():
            is_gate = name.startswith("gate.")
            parameter.requires_grad_(stage == "all" or
                                     (stage == "gate" and is_gate) or
                                     (stage == "delta" and not is_gate))
        scale.requires_grad_(stage in {"all", "delta"})

    def set_joint_delta_stage(self) -> None:
        self.directional_stage = {"protein": "delta", "rna": "delta"}
        for head in (self.protein_head, self.rna_head):
            for name, parameter in head.named_parameters():
                parameter.requires_grad_(not name.startswith("gate."))
        self.protein_correction_scale_logit.requires_grad_(True)
        self.rna_correction_scale_logit.requires_grad_(True)

    def set_joint_gate_stage(self) -> None:
        self.directional_stage = {"protein": "gate", "rna": "gate"}
        for head in (self.protein_head, self.rna_head):
            for name, parameter in head.named_parameters():
                parameter.requires_grad_(name.startswith("gate."))
        # Gate calibration must not silently rescale the two independently
        # trained correction fields.  Otherwise the stage labelled "gate"
        # changes deployment amplitude while claiming to fit only error risk.
        self.protein_correction_scale_logit.requires_grad_(False)
        self.rna_correction_scale_logit.requires_grad_(False)

    def forward(self, protein: SideState, rna: SideState,
                graph: CrossGraph) -> dict[str, torch.Tensor]:
        fixed = self.representation(
            protein, rna, graph, self.protein_head_partner_mode,
            self.rna_head_partner_mode)
        pi, ri = graph.edge_index
        protein_head = self.protein_head(
            fixed["pair"], fixed["protein_context"],
            fixed["protein_edge_candidate"], fixed["protein_node_candidate"],
            protein.logits,
            pi, fixed["protein_weight"], fixed["protein_weight"] > 0,
            len(protein.logits), fixed["rna_distribution"], "protein",
            graph.distances, graph.pair_candidate_geometry)
        rna_head = self.rna_head(
            fixed["pair"], fixed["rna_context"],
            fixed["rna_edge_candidate"], fixed["rna_node_candidate"],
            rna.logits,
            ri, fixed["rna_weight"], fixed["rna_weight"] > 0,
            len(rna.logits), fixed["protein_distribution"], "rna")
        protein_pair_node = self._aggregate_pair_to_nodes(
            # A Protein candidate marginalizes over the visible RNA
            # distribution (the returned ``rna_distribution`` has width 4).
            protein_head["pair_energy"], fixed["rna_distribution"], pi,
            fixed["protein_weight"], fixed["protein_evidence"],
            len(protein.logits), "protein")
        rna_pair_node = self._aggregate_pair_to_nodes(
            # Conversely, an RNA candidate marginalizes over visible Protein
            # identities (width 20), never over its own base distribution.
            rna_head["pair_energy"], fixed["protein_distribution"], ri,
            fixed["rna_weight"], fixed["rna_evidence"],
            len(rna.logits), "rna")
        protein_raw = protein_head["raw_delta"]
        rna_raw = rna_head["raw_delta"]
        protein_scale = self._correction_scale("protein")
        rna_scale = self._correction_scale("rna")
        # Expose pair/auxiliary diagnostics on the same scale as the actual
        # candidate.  Otherwise the audit compared an unscaled candidate to
        # a scaled deployed residual whenever the two polymer trust regions
        # differed.
        protein_pair_primary = protein_scale * protein_head["pair_delta"]
        rna_pair_primary = rna_scale * rna_head["pair_delta"]
        protein_auxiliary = protein_scale * protein_head["auxiliary_delta"]
        rna_auxiliary = rna_scale * rna_head["auxiliary_delta"]
        protein_gate = protein_head["gate_logits"]
        rna_gate = rna_head["gate_logits"]
        protein_risk = torch.sigmoid(protein_gate)
        rna_risk = torch.sigmoid(rna_gate)
        # Candidate/oracle metrics see the complete directional correction;
        # deployment keeps the pair-primary path ungated and gates only the
        # auxiliary refinement.  This makes training, diagnostics and the
        # actual decoder distinguishable rather than hiding the pair signal
        # behind a generic 0.5 gate.
        # Candidate and raw fields are intentionally identical.  Keeping this
        # alias explicit prevents future training code from accidentally
        # selecting a pre-bound or differently scaled correction.
        protein_candidate_delta = protein_pair_primary + protein_auxiliary
        rna_candidate_delta = rna_pair_primary + rna_auxiliary
        protein_decision = self._deploy_gate(protein_risk, "protein")
        rna_decision = self._deploy_gate(rna_risk, "rna")
        # The gate is a true intervention selector: it must gate the whole
        # candidate field, including the pair-primary component.  Leaving the
        # pair term permanently open made gate calibration mathematically
        # unable to prevent pair-induced regressions, while its labels were
        # computed for the complete candidate.
        protein_delta = protein_decision[:, None] * protein_candidate_delta
        rna_delta = rna_decision[:, None] * rna_candidate_delta
        protein_evidence = fixed["protein_evidence"]
        rna_evidence = fixed["rna_evidence"]
        # No third shared learner: the joint candidate score is the additive
        # agreement of the two independent directional compatibility heads.
        pair_protein = protein_head["pair_energy"]
        pair_rna = rna_head["pair_energy"]
        joint_pair = pair_protein + pair_rna
        edge_count = graph.edge_index.shape[1]
        p_priority = protein.logits.new_full(
            (len(protein.logits),), float("-inf"))
        r_priority = rna.logits.new_full((len(rna.logits),), float("-inf"))
        if graph.edge_index.numel():
            pi, ri = graph.edge_index
            p_priority.scatter_reduce_(0, pi, -graph.distances, reduce="amax",
                                       include_self=True)
            r_priority.scatter_reduce_(0, ri, -graph.distances, reduce="amax",
                                       include_self=True)
        p_priority = torch.where(torch.isfinite(p_priority), p_priority,
                                 torch.zeros_like(p_priority))
        r_priority = torch.where(torch.isfinite(r_priority), r_priority,
                                 torch.zeros_like(r_priority))
        return {
            "protein_logits": protein.logits + protein_delta,
            "rna_logits": rna.logits + rna_delta,
            "protein_candidate_logits": protein.logits + protein_candidate_delta,
            "rna_candidate_logits": rna.logits + rna_candidate_delta,
            "protein_candidate_delta": protein_candidate_delta,
            "rna_candidate_delta": rna_candidate_delta,
            "protein_pair_primary_delta": protein_pair_primary,
            "rna_pair_primary_delta": rna_pair_primary,
            "protein_auxiliary_delta": protein_auxiliary,
            "rna_auxiliary_delta": rna_auxiliary,
            "protein_delta": protein_delta, "rna_delta": rna_delta,
            "protein_raw_delta": protein_raw, "rna_raw_delta": rna_raw,
            "protein_pair_node_score": protein_pair_node,
            "rna_pair_node_score": rna_pair_node,
            "protein_repair_gate_logits": protein_gate,
            "rna_repair_gate_logits": rna_gate,
            "protein_effective_repair_gate": protein_decision,
            "rna_effective_repair_gate": rna_decision,
            "protein_error_probability": protein_risk,
            "rna_error_probability": rna_risk,
            "protein_correction_scale": protein_scale,
            "rna_correction_scale": rna_scale,
            "protein_evidence_mask": protein_evidence,
            "rna_evidence_mask": rna_evidence,
            "protein_partner_distribution": fixed["rna_distribution"],
            "rna_partner_distribution": fixed["protein_distribution"],
            "protein_pair_active_edge": fixed["protein_weight"] > 0,
            "rna_pair_active_edge": fixed["rna_weight"] > 0,
            "protein_priority_logits": p_priority,
            "rna_priority_logits": r_priority,
            "pair_edge_index": graph.edge_index,
            "contact_logits": -graph.distances,
            "pair_logits": joint_pair, "pair_logits_rna": pair_rna,
            "j_raw": joint_pair, "j_aggregate": joint_pair,
            "j_protein_raw": pair_protein, "j_rna_raw": pair_rna,
            "j_protein_aggregate": pair_protein, "j_rna_aggregate": pair_rna,
            "j_protein_deployed": pair_protein, "j_rna_deployed": pair_rna,
        }


class MinimalBilateralAdapter(nn.Module):
    supports_interface_masks = False
    requires_design_masks = False
    requires_structure_only_proposals = True
    requires_fixed_partner_masks = True
    pair_view_schema = "visible_partner_distributions_v1"
    correction_scale_transform = "bounded_sigmoid_v2"
    aggregation_schema = "learned_bounded_degree_coherence_v1"

    def __init__(self, protein_dim: int, rna_dim: int, edge_dim: int,
                 hidden_dim: int = 64, distance_temperature: float = 4.0,
                 protein_radius: float = 8.0, rna_radius: float = 12.0,
                 interface_block_fraction_protein: float = 0.15,
                 interface_block_fraction_rna: float = 0.50,
                 protein_head_partner_mode: str = "soft",
                 rna_head_partner_mode: str = "soft",
                 protein_gate_policy: str = "probability",
                 rna_gate_policy: str = "probability",
                 use_target_prior_features: bool = True,
                 protein_max_correction_logit: float = 0.75,
                 rna_max_correction_logit: float = 0.75,
                 protein_risk_threshold: float = 0.5,
                 rna_risk_threshold: float = 0.5,
                 protein_correction_scale: float = 1.0,
                 rna_correction_scale: float = 1.0,
                 risk_temperature: float = 0.05,
                 max_learned_correction_scale: float = 4.0,
                 protein_contact_table: bool = False,
                 protein_contact_geometry: bool = False) -> None:
        super().__init__()
        self.core = MinimalBilateralCore(
            protein_dim, rna_dim, edge_dim, hidden_dim, distance_temperature,
            protein_radius, rna_radius, interface_block_fraction_protein,
            interface_block_fraction_rna, protein_head_partner_mode,
            rna_head_partner_mode, protein_gate_policy, rna_gate_policy,
            use_target_prior_features, protein_max_correction_logit,
            rna_max_correction_logit, protein_risk_threshold,
            rna_risk_threshold, protein_correction_scale,
            rna_correction_scale, risk_temperature,
            max_learned_correction_scale, protein_contact_table,
            protein_contact_geometry)

    def trainable_parameter_groups(self) -> dict[str, list[nn.Parameter]]:
        return self.core.trainable_parameter_groups()

    def checkpoint_contract(self) -> dict[str, object]:
        """Return non-tensor behavior required to reproduce this model."""
        return {
            "adapter": "minimal_bilateral",
            "pair_view_schema": self.pair_view_schema,
            "correction_scale_transform": self.correction_scale_transform,
            "aggregation_schema": self.aggregation_schema,
            "protein_contact_table": self.core.protein_contact_table,
            "protein_contact_geometry": self.core.protein_contact_geometry,
            "directional_stage": dict(self.core.directional_stage),
            "protein_gate_policy": self.core.protein_gate_policy,
            "rna_gate_policy": self.core.rna_gate_policy,
        }

    def compatible_state_dict(
            self, state_dict: dict[str, torch.Tensor],
            saved_contract: dict[str, object] | None = None,
            ) -> dict[str, torch.Tensor]:
        """Migrate legacy hard-clipped scales without changing their value.

        Legacy checkpoints stored ``log(physical_scale)`` and used
        ``exp().clamp(max=M)``, whose gradient is permanently zero at the cap.
        V2 stores the logit of ``physical_scale/M`` and uses ``M*sigmoid``.
        Renamed keys make the transform unambiguous and prevent accidental
        double migration.
        """
        migrated = dict(state_dict)
        saved_transform = ((saved_contract or {}).get(
            "correction_scale_transform", "hard_clip_v1"))
        if saved_transform not in {"hard_clip_v1",
                                   self.correction_scale_transform}:
            raise RuntimeError(
                f"unsupported correction-scale transform: {saved_transform!r}")
        if saved_transform == "hard_clip_v1":
            for side in ("protein", "rna"):
                old_key = f"core.{side}_log_correction_scale"
                new_key = f"core.{side}_correction_scale_logit"
                if new_key in migrated:
                    raise RuntimeError("ambiguous correction-scale checkpoint keys")
                if old_key not in migrated:
                    raise RuntimeError(f"legacy checkpoint is missing {old_key}")
                old = migrated.pop(old_key)
                physical = old.exp().clamp(
                    min=torch.finfo(old.dtype).eps,
                    max=self.core.max_learned_correction_scale * (1.0 - 1.0e-7))
                ratio = physical / self.core.max_learned_correction_scale
                migrated[new_key] = torch.log(ratio) - torch.log1p(-ratio)
        # New aggregation gains are strict zero-residual additions.  Filling
        # only these declared keys makes legacy migration output-identical and
        # keeps every unrelated missing key a hard loading error.
        current = self.state_dict()
        if (self.core.protein_contact_table
                and not (saved_contract or {}).get("protein_contact_table", False)):
            key = "core.protein_head.contact_table"
            migrated.setdefault(key, torch.zeros_like(current[key]))
        if (self.core.protein_contact_geometry
                and not (saved_contract or {}).get("protein_contact_geometry", False)):
            for key in current:
                if key.startswith("core.protein_head.pair_geometry."):
                    migrated.setdefault(key, current[key].clone())
        for key in current:
            if key.endswith(".degree_gain") or key.endswith(".coherence_gain"):
                migrated.setdefault(key, torch.zeros_like(current[key]))
        return migrated

    def set_directional_stage(self, side: str, stage: str) -> None:
        self.core.set_directional_stage(side, stage)

    def set_joint_delta_stage(self) -> None:
        self.core.set_joint_delta_stage()

    def set_joint_gate_stage(self) -> None:
        self.core.set_joint_gate_stage()

    def forward(self, protein_prior_logits: torch.Tensor,
                rna_prior_logits: torch.Tensor,
                protein_decode: torch.Tensor, rna_decode: torch.Tensor,
                protein_struct: torch.Tensor, rna_struct: torch.Tensor,
                protein_tokens: torch.Tensor, rna_tokens: torch.Tensor,
                protein_visible: torch.Tensor, rna_visible: torch.Tensor,
                protein_rank: torch.Tensor, rna_rank: torch.Tensor,
                graph: CrossGraph, protein_interface=None, rna_interface=None,
                protein_fixed=None, rna_fixed=None,
                protein_structure_only_logits=None,
                rna_structure_only_logits=None,
                protein_structure_only_decode=None,
                rna_structure_only_decode=None, **_: object) -> dict[str, torch.Tensor]:
        def state(struct, decode, logits, tokens, visible, rank,
                  fixed, structure_only_logits, structure_only_decode):
            probability = torch.softmax(logits, -1)
            entropy = -(probability * torch.log_softmax(logits, -1)).sum(
                -1, keepdim=True)
            return SideState(
                struct, decode, logits, entropy, tokens,
                (visible if fixed is None else fixed).bool(),
                rank.long(), structure_only_logits, structure_only_decode)

        return self.core(
            state(protein_struct, protein_decode, protein_prior_logits,
                  protein_tokens, protein_visible, protein_rank, protein_fixed,
                  protein_structure_only_logits, protein_structure_only_decode),
            state(rna_struct, rna_decode, rna_prior_logits,
                  rna_tokens, rna_visible, rna_rank, rna_fixed,
                  rna_structure_only_logits, rna_structure_only_decode),
            graph)
