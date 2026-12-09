"""Clean bilateral PRMPNN residual.

The sequence correction is one directional compatibility table on each safe
protein--RNA edge.  Protein and RNA use independent parameter sets, output
heads, gates, chemistry projections, and learned interface-priority heads;
there is no trainable shared prediction trunk or global/local/memory shortcut.
Consequently a residue with no active cross edge is exactly the frozen
single-side prior.
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from .geometry import CANDIDATE_GEOMETRY_DIM, CrossGraph
from .v3 import SideState
from .chemistry import candidate_chemistry


def _center_partner_axis(table: torch.Tensor, axis: int) -> torch.Tensor:
    """Remove partner-independent unary energy from a directional table."""
    return table - table.mean(axis, keepdim=True)


def _scatter(values: torch.Tensor, index: torch.Tensor, size: int) -> torch.Tensor:
    output = values.new_zeros((size, values.shape[-1]))
    if index.numel():
        output.index_add_(0, index, values)
    return output


def _normalized_edge_weights(distances: torch.Tensor, index: torch.Tensor,
                             size: int, temperature: float,
                             active: torch.Tensor | None = None) -> torch.Tensor:
    if not index.numel():
        return distances.new_zeros((0,))
    weight = torch.exp(-distances.clamp_min(0.0) / temperature)
    if active is not None:
        weight = weight * active.to(weight.dtype)
    denominator = weight.new_zeros(size)
    denominator.index_add_(0, index, weight)
    return weight / denominator[index].clamp_min(torch.finfo(weight.dtype).eps)


def _neighborhood_edge_weights(distances: torch.Tensor, index: torch.Tensor,
                               size: int, temperature: float,
                               active: torch.Tensor | None = None) -> torch.Tensor:
    """Preserve coherent multi-contact support without linear degree growth."""
    if not index.numel():
        return distances.new_zeros((0,))
    weight = torch.exp(-distances.clamp_min(0.0) / temperature)
    if active is not None:
        weight = weight * active.to(weight.dtype)
    mass = weight.new_zeros(size)
    mass.index_add_(0, index, weight)
    return weight / mass[index].clamp_min(
        torch.finfo(weight.dtype).eps).sqrt()


def _candidate_attention_pool(values: torch.Tensor, attention: torch.Tensor,
                              index: torch.Tensor, size: int) -> torch.Tensor:
    """Candidate-specific attention over all cross-partner neighbours.

    Each output candidate gets its own neighbour distribution.  This avoids
    collapsing a heterogeneous protein neighbourhood before asking which RNA
    base it supports.  ``log1p(degree)`` retains evidence that several
    coherent contacts are stronger than one contact without linear degree
    growth.
    """
    if not index.numel():
        return values.new_zeros((size, values.shape[-1]))
    vocab = values.shape[-1]
    expanded = index[:, None].expand(-1, vocab)
    maxima = attention.new_full((size, vocab), float("-inf"))
    maxima.scatter_reduce_(0, expanded, attention, reduce="amax",
                           include_self=True)
    weights = torch.exp(attention - maxima[index])
    denominator = attention.new_zeros((size, vocab))
    denominator.index_add_(0, index, weights)
    weights = weights / denominator[index].clamp_min(
        torch.finfo(weights.dtype).eps)
    pooled = values.new_zeros((size, vocab))
    pooled.index_add_(0, index, values * weights)
    degree = values.new_zeros(size)
    degree.index_add_(0, index, torch.ones_like(index, dtype=values.dtype))
    return pooled * torch.log1p(degree).clamp_min(1.0)[:, None]


class DirectionalEdgeHead(nn.Module):
    """One polymer-specific edge encoder and compatibility head."""

    def __init__(self, target_dim: int, partner_dim: int, edge_dim: int,
                 hidden_dim: int, target_vocab: int, partner_vocab: int,
                 partner_axis: int, candidate_conditional: bool = False) -> None:
        super().__init__()
        self.target_vocab = int(target_vocab)
        self.partner_vocab = int(partner_vocab)
        self.partner_axis = int(partner_axis)
        self.candidate_conditional = bool(candidate_conditional)
        target_kind = "protein" if target_vocab == 20 else "rna"
        partner_kind = "protein" if partner_vocab == 20 else "rna"
        self.register_buffer("target_chemistry", candidate_chemistry(target_kind))
        self.register_buffer("partner_chemistry", candidate_chemistry(partner_kind))
        self.target_decode_norm = nn.LayerNorm(target_dim, elementwise_affine=False)
        self.target_struct_norm = nn.LayerNorm(target_dim, elementwise_affine=False)
        self.partner_struct_norm = nn.LayerNorm(partner_dim, elementwise_affine=False)
        self.partner_decode_norm = nn.LayerNorm(partner_dim, elementwise_affine=False)
        def make_encoder() -> nn.Sequential:
            return nn.Sequential(
            nn.Linear(target_dim * 2 + partner_dim * 2 + edge_dim + 12, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            )
        # Gate calibration and compatibility learning must not move the same
        # representation underneath one another.
        self.table_encoder = make_encoder()
        self.gate_encoder = make_encoder()
        structural_width = target_dim * 2 + partner_dim * 2 + edge_dim + 2
        self.structural_encoder = (nn.Sequential(
            nn.Linear(structural_width, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        ) if self.candidate_conditional else None)
        self.structural_scorer = (nn.Sequential(
            nn.Linear(hidden_dim + 3 + int(self.target_chemistry.shape[-1])
                      + CANDIDATE_GEOMETRY_DIM,
                      hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        ) if self.candidate_conditional else None)
        self.candidate_attention = (nn.Sequential(
            nn.Linear(hidden_dim + 3 + int(self.target_chemistry.shape[-1])
                      + CANDIDATE_GEOMETRY_DIM,
                      hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        ) if self.candidate_conditional else None)
        self.table = (None if self.candidate_conditional else
                      nn.Linear(hidden_dim, target_vocab * partner_vocab))
        # RNA replacement selection needs candidate-level information.  The
        # old head saw only entropy/top-two margin summaries and therefore
        # could localize an error without knowing whether A/C/G/U should win.
        # Score every target/partner candidate pair with its own frozen-prior
        # evidence and chemistry, while keeping this head wholly independent
        # from the Protein direction.
        candidate_width = hidden_dim + 3 + 2 + 3 * int(
            self.target_chemistry.shape[-1]) + CANDIDATE_GEOMETRY_DIM
        self.candidate_scorer = (nn.Sequential(
            nn.Linear(candidate_width, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        ) if self.candidate_conditional else None)
        # Candidate chemistry is an explicit fixed input to each independent
        # directional head.  The projection is zero-initialized, so adding it
        # cannot perturb the frozen-prior identity at initialization.
        chemistry_dim = 3 * int(self.target_chemistry.shape[-1])
        self.chemistry_table = (None if self.candidate_conditional else
                                nn.Linear(chemistry_dim, 1, bias=False))
        self.repair_gate = nn.Linear(hidden_dim, 1)
        self.priority_head = nn.Linear(hidden_dim, 1)
        # Exact identity initialization.  The first updates learn only the
        # decision head; the encoder starts receiving gradients immediately
        # after the table leaves zero.
        if self.table is not None:
            nn.init.zeros_(self.table.weight)
            nn.init.zeros_(self.table.bias)
        if self.candidate_scorer is not None:
            nn.init.zeros_(self.candidate_scorer[-1].weight)
            nn.init.zeros_(self.candidate_scorer[-1].bias)
        if self.structural_scorer is not None:
            nn.init.zeros_(self.structural_scorer[-1].weight)
            nn.init.zeros_(self.structural_scorer[-1].bias)
        if self.candidate_attention is not None:
            nn.init.zeros_(self.candidate_attention[-1].weight)
            nn.init.zeros_(self.candidate_attention[-1].bias)
        if self.chemistry_table is not None:
            nn.init.zeros_(self.chemistry_table.weight)
        nn.init.zeros_(self.repair_gate.weight)
        nn.init.constant_(self.repair_gate.bias, -1.0)
        nn.init.zeros_(self.priority_head.weight)
        nn.init.zeros_(self.priority_head.bias)

    @staticmethod
    def _prior_features(logits: torch.Tensor) -> torch.Tensor:
        probability = torch.softmax(logits, -1)
        entropy = -(probability * torch.log_softmax(logits, -1)).sum(-1)
        entropy = entropy / torch.log(logits.new_tensor(float(logits.shape[-1])))
        top = probability.topk(min(2, logits.shape[-1]), -1).values
        margin = top[:, 0] - top[:, 1] if logits.shape[-1] > 1 else top[:, 0]
        return torch.stack([entropy, margin], -1)

    @staticmethod
    def _distribution_features(distribution: torch.Tensor) -> torch.Tensor:
        """Entropy and top-two margin of a causal partner proposal."""
        probability = distribution.clamp_min(1.0e-8)
        entropy = -(probability * probability.log()).sum(-1)
        entropy = entropy / torch.log(distribution.new_tensor(float(distribution.shape[-1])))
        top = probability.topk(min(2, distribution.shape[-1]), -1).values
        margin = top[:, 0] - top[:, 1] if distribution.shape[-1] > 1 else top[:, 0]
        return torch.stack([entropy, margin], -1)

    def _candidate_chemistry_features(self, dtype: torch.dtype,
                                      device: torch.device) -> torch.Tensor:
        target = self.target_chemistry.to(device=device, dtype=dtype)
        partner = self.partner_chemistry.to(device=device, dtype=dtype)
        pair_target = target[:, None, :].expand(-1, self.partner_vocab, -1)
        pair_partner = partner[None, :, :].expand(self.target_vocab, -1, -1)
        return torch.cat([pair_target, pair_partner, pair_target * pair_partner], -1)

    def _partner_chemistry_summary(self, distribution: torch.Tensor) -> torch.Tensor:
        chemistry = self.partner_chemistry.to(
            device=distribution.device, dtype=distribution.dtype)
        return distribution @ chemistry

    def forward(self, target: SideState, partner: SideState,
                target_index: torch.Tensor, partner_index: torch.Tensor,
                edge_features: torch.Tensor,
                partner_distribution: torch.Tensor,
                candidate_geometry: torch.Tensor | None = None) -> torch.Tensor:
        partner_rank = partner.decode_rank[partner_index]
        target_rank = target.decode_rank[target_index]
        partner_visible = partner.fixed[partner_index] | (
            (partner_rank >= 0) & (partner_rank < target_rank))
        if partner.structure_only_h_decode is None:
            raise RuntimeError(
                "causal partner decoder proposal is missing; refusing to use "
                "teacher-forced future sequence context")
        partner_decode = torch.where(
            partner_visible[:, None], partner.h_decode[partner_index],
            partner.structure_only_h_decode[partner_index])
        context = torch.cat([
            self.target_decode_norm(target.h_decode[target_index]),
            self.target_struct_norm(target.h_struct[target_index]),
            self.partner_struct_norm(partner.h_struct[partner_index]),
            self.partner_decode_norm(partner_decode),
            edge_features,
            self._prior_features(target.logits[target_index]),
            self._distribution_features(partner_distribution),
            self._partner_chemistry_summary(partner_distribution),
        ], -1)
        table_hidden = self.table_encoder(context)
        gate_hidden = self.gate_encoder(context)
        structural_unary = table_hidden.new_zeros(
            (len(target_index), self.target_vocab))
        candidate_attention = table_hidden.new_zeros(
            (len(target_index), self.target_vocab))
        if self.candidate_scorer is None:
            raw = self.table(table_hidden).reshape(
                -1, self.target_vocab, self.partner_vocab)
            chemistry = self.chemistry_table(
                self._candidate_chemistry_features(raw.dtype, raw.device)
            ).squeeze(-1).unsqueeze(0).expand(len(target_index), -1, -1)
            raw = raw + chemistry
        else:
            edge_count = len(target_index)
            if candidate_geometry is None:
                candidate_geometry = target.logits.new_zeros(
                    (edge_count, self.target_vocab, CANDIDATE_GEOMETRY_DIM))
            if candidate_geometry.shape != (
                    edge_count, self.target_vocab, CANDIDATE_GEOMETRY_DIM):
                raise ValueError("candidate geometry shape mismatch")
            target_logits = target.logits[target_index].detach()
            target_log_probability = torch.log_softmax(target_logits, -1)
            target_probability = target_log_probability.exp()
            # Candidate-specific margin against the best competing base.
            expanded = target_logits[:, None, :].expand(-1, self.target_vocab, -1)
            eye = torch.eye(self.target_vocab, dtype=torch.bool,
                            device=target_logits.device)[None]
            best_other = expanded.masked_fill(eye, float("-inf")).max(-1).values
            target_margin = target_logits - best_other
            target_evidence = torch.stack(
                [target_log_probability, target_probability, target_margin], -1)
            partner_probability = partner_distribution.detach().clamp_min(1.0e-8)
            partner_evidence = torch.stack(
                [partner_probability, partner_probability.log()], -1)
            target_chemistry = self.target_chemistry.to(
                device=target_logits.device, dtype=target_logits.dtype)
            partner_chemistry = self.partner_chemistry.to(
                device=target_logits.device, dtype=target_logits.dtype)
            target_chemistry = target_chemistry[None, :, None, :].expand(
                edge_count, -1, self.partner_vocab, -1)
            partner_chemistry = partner_chemistry[None, None, :, :].expand(
                edge_count, self.target_vocab, -1, -1)
            candidate_features = torch.cat([
                table_hidden[:, None, None, :].expand(
                    -1, self.target_vocab, self.partner_vocab, -1),
                target_evidence[:, :, None, :].expand(
                    -1, -1, self.partner_vocab, -1),
                partner_evidence[:, None, :, :].expand(
                    -1, self.target_vocab, -1, -1),
                target_chemistry,
                partner_chemistry,
                target_chemistry * partner_chemistry,
                candidate_geometry[:, :, None, :].expand(
                    -1, -1, self.partner_vocab, -1),
            ], -1)
            raw = self.candidate_scorer(candidate_features).squeeze(-1)
            # This path captures legitimate partner-structure constraints
            # that do not depend on a particular partner residue identity.
            # It deliberately uses the sequence-free partner decoder state.
            structural_context = torch.cat([
                self.target_decode_norm(target.h_decode[target_index]),
                self.target_struct_norm(target.h_struct[target_index]),
                self.partner_struct_norm(partner.h_struct[partner_index]),
                self.partner_decode_norm(
                    partner.structure_only_h_decode[partner_index]),
                edge_features,
                self._prior_features(target.logits[target_index]),
            ], -1)
            structural_hidden = self.structural_encoder(structural_context)
            target_chem = self.target_chemistry.to(
                device=target_logits.device, dtype=target_logits.dtype)
            structural_features = torch.cat([
                structural_hidden[:, None, :].expand(-1, self.target_vocab, -1),
                target_evidence,
                target_chem[None, :, :].expand(edge_count, -1, -1),
                candidate_geometry,
            ], -1)
            structural_unary = self.structural_scorer(
                structural_features).squeeze(-1)
            structural_unary = structural_unary - structural_unary.mean(
                -1, keepdim=True)
            candidate_attention = self.candidate_attention(
                structural_features).squeeze(-1)
        return (_center_partner_axis(raw, self.partner_axis), structural_unary,
                self.repair_gate(gate_hidden).squeeze(-1),
                self.priority_head(gate_hidden).squeeze(-1),
                candidate_attention)

    def set_stage(self, stage: str) -> None:
        if stage not in {"all", "gate", "delta"}:
            raise ValueError(f"unknown directional stage: {stage}")
        for parameter in self.gate_encoder.parameters():
            parameter.requires_grad_(stage in {"all", "gate"})
        for parameter in self.repair_gate.parameters():
            parameter.requires_grad_(stage in {"all", "gate"})
        for parameter in self.table_encoder.parameters():
            parameter.requires_grad_(stage in {"all", "delta"})
        if self.table is not None:
            for parameter in self.table.parameters():
                parameter.requires_grad_(stage in {"all", "delta"})
        if self.candidate_scorer is not None:
            for parameter in self.candidate_scorer.parameters():
                parameter.requires_grad_(stage in {"all", "delta"})
        if self.structural_encoder is not None:
            for parameter in self.structural_encoder.parameters():
                parameter.requires_grad_(stage in {"all", "delta"})
        if self.structural_scorer is not None:
            for parameter in self.structural_scorer.parameters():
                parameter.requires_grad_(stage in {"all", "delta"})
        if self.candidate_attention is not None:
            for parameter in self.candidate_attention.parameters():
                parameter.requires_grad_(stage in {"all", "delta"})
        if self.chemistry_table is not None:
            for parameter in self.chemistry_table.parameters():
                parameter.requires_grad_(stage in {"all", "delta"})
        # Decode priority is a separate decision from compatibility and gate
        # calibration.  Directional gate/delta stages must not silently move
        # the generation order underneath the validation problem.
        for parameter in self.priority_head.parameters():
            parameter.requires_grad_(stage == "all")


class CleanBilateralCore(nn.Module):
    """Two independent directional heads over one fixed safe cross graph."""

    def __init__(self, protein_dim: int, rna_dim: int, edge_dim: int,
                 hidden_dim: int = 160, distance_temperature: float = 4.0,
                 protein_correction_radius_angstrom: float = 8.0,
                 rna_correction_radius_angstrom: float = 9.0,
                 protein_prior_margin_threshold: float = 0.485,
                 rna_prior_margin_threshold: float = 0.542,
                 prior_margin_gate_temperature: float = 0.05,
                 prior_margin_gate_floor: float = 0.25,
                 interface_block_fraction_protein: float = 0.15,
                 interface_block_fraction_rna: float = 0.50,
                 protein_correction_multiplier: float = 1.0,
                 rna_correction_multiplier: float = 1.0,
                 rna_candidate_neighborhood: bool = False,
                 rna_direct_reranker: bool = False,
                 protein_candidate_neighborhood: bool = False,
                 protein_direct_reranker: bool = False) -> None:
        super().__init__()
        if distance_temperature <= 0:
            raise ValueError("distance_temperature must be positive")
        if min(protein_correction_radius_angstrom,
               rna_correction_radius_angstrom) <= 0:
            raise ValueError("directional correction radii must be positive")
        if prior_margin_gate_temperature <= 0:
            raise ValueError("prior_margin_gate_temperature must be positive")
        if not 0.0 <= prior_margin_gate_floor < 1.0:
            raise ValueError("prior_margin_gate_floor must be in [0, 1)")
        self.distance_temperature = float(distance_temperature)
        self.protein_correction_radius_angstrom = float(
            protein_correction_radius_angstrom)
        self.rna_correction_radius_angstrom = float(
            rna_correction_radius_angstrom)
        self.protein_prior_margin_threshold = float(protein_prior_margin_threshold)
        self.rna_prior_margin_threshold = float(rna_prior_margin_threshold)
        self.prior_margin_gate_temperature = float(prior_margin_gate_temperature)
        self.prior_margin_gate_floor = float(prior_margin_gate_floor)
        self.interface_block_fraction_protein = float(interface_block_fraction_protein)
        self.interface_block_fraction_rna = float(interface_block_fraction_rna)
        self.protein_correction_multiplier = float(protein_correction_multiplier)
        self.rna_correction_multiplier = float(rna_correction_multiplier)
        self.rna_candidate_neighborhood = bool(rna_candidate_neighborhood)
        self.rna_direct_reranker = bool(rna_direct_reranker)
        self.protein_candidate_neighborhood = bool(protein_candidate_neighborhood)
        self.protein_direct_reranker = bool(protein_direct_reranker)
        if self.rna_direct_reranker and not self.rna_candidate_neighborhood:
            raise ValueError("rna_direct_reranker requires rna_candidate_neighborhood")
        if self.protein_direct_reranker and not self.protein_candidate_neighborhood:
            raise ValueError("protein_direct_reranker requires protein_candidate_neighborhood")
        self.protein_from_rna = DirectionalEdgeHead(
            protein_dim, rna_dim, edge_dim, hidden_dim, 20, 4, -1,
            candidate_conditional=self.protein_candidate_neighborhood)
        self.rna_from_protein = DirectionalEdgeHead(
            rna_dim, protein_dim, edge_dim, hidden_dim, 4, 20, -1,
            candidate_conditional=self.rna_candidate_neighborhood)

    def _confidence_gate(self, logits: torch.Tensor, threshold: float) -> torch.Tensor:
        """Permit corrections near a frozen prior decision boundary.

        Thresholds are calibrated on Train only.  Detaching makes this a
        trust region around the frozen expert rather than a second trainable
        shortcut.
        """
        probability = torch.softmax(logits.detach(), -1)
        top = probability.topk(min(2, logits.shape[-1]), -1).values
        margin = top[:, 0] - top[:, 1] if logits.shape[-1] > 1 else top[:, 0]
        confidence = torch.sigmoid(
            (threshold - margin) / self.prior_margin_gate_temperature)
        return self.prior_margin_gate_floor + (
            1.0 - self.prior_margin_gate_floor) * confidence

    @staticmethod
    def _visible_distribution(partner: SideState, partner_index: torch.Tensor,
                              target_rank: torch.Tensor, target_index: torch.Tensor,
                              vocab: int) -> torch.Tensor:
        rank = partner.decode_rank[partner_index]
        visible = partner.fixed[partner_index] | (
            (rank >= 0) & (rank < target_rank[target_index]))
        native = F.one_hot(partner.tokens[partner_index].long(), vocab).to(
            partner.logits.dtype)
        structure_only = partner.structure_only_logits
        if structure_only is None:
            raise RuntimeError(
                "causal partner proposal is missing; refusing to use "
                "teacher-forced partner logits as a future proposal")
        proposal = torch.softmax(structure_only[partner_index].detach(), -1)
        return torch.where(visible[:, None], native, proposal)

    def forward(self, protein: SideState, rna: SideState, graph: CrossGraph,
                protein_interface: torch.Tensor | None = None,
                rna_interface: torch.Tensor | None = None,
                use_memory: bool = True,
                protein_design: torch.Tensor | None = None,
                rna_design: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        del protein_interface, rna_interface, use_memory, protein_design, rna_design
        n_protein, n_rna = len(protein.logits), len(rna.logits)
        if graph.edge_index.numel():
            pi, ri = graph.edge_index
            r_distribution = self._visible_distribution(
                rna, ri, protein.decode_rank, pi, 4)
            p_distribution = self._visible_distribution(
                protein, pi, rna.decode_rank, ri, 20)
            p_candidate_geometry = graph.protein_candidate_geometry
            r_candidate_geometry = graph.rna_candidate_geometry
            if p_candidate_geometry is None:
                p_candidate_geometry = protein.logits.new_zeros(
                    (len(pi), 20, CANDIDATE_GEOMETRY_DIM))
            if r_candidate_geometry is None:
                r_candidate_geometry = rna.logits.new_zeros(
                    (len(ri), 4, CANDIDATE_GEOMETRY_DIM))
            p_table, p_structural_edge, p_edge_gate_logit, p_edge_priority_logit, p_attention = self.protein_from_rna(
                protein, rna, pi, ri, graph.edge_features, r_distribution,
                p_candidate_geometry)
            # DirectionalEdgeHead returns [E,4,20] for RNA; transpose to the
            # common exported [E,20,4] convention without sharing parameters.
            r_table_native, r_structural_edge, r_edge_gate_logit, r_edge_priority_logit, r_attention = self.rna_from_protein(
                rna, protein, ri, pi, graph.edge_features, p_distribution,
                r_candidate_geometry)
            r_table = r_table_native.transpose(1, 2)
            p_active_edge = (
                graph.distances <= self.protein_correction_radius_angstrom)
            r_active_edge = (
                graph.distances <= self.rna_correction_radius_angstrom)
            p_weight = _normalized_edge_weights(
                graph.distances.to(p_table.dtype), pi, n_protein,
                self.distance_temperature, p_active_edge)
            r_weight = _normalized_edge_weights(
                graph.distances.to(r_table.dtype), ri, n_rna,
                self.distance_temperature, r_active_edge)
            r_neighborhood_weight = _neighborhood_edge_weights(
                graph.distances.to(r_table.dtype), ri, n_rna,
                self.distance_temperature, r_active_edge)
            p_edge_delta = torch.einsum("eab,eb->ea", p_table, r_distribution)
            r_edge_delta = torch.einsum("eab,ea->eb", r_table, p_distribution)
            p_gate_logit = _scatter(
                p_edge_gate_logit[:, None] * p_weight[:, None], pi, n_protein).squeeze(-1)
            r_gate_logit = _scatter(
                r_edge_gate_logit[:, None] * r_weight[:, None], ri, n_rna).squeeze(-1)
            p_priority = _scatter(
                p_edge_priority_logit[:, None] * p_weight[:, None], pi, n_protein).squeeze(-1)
            r_priority = _scatter(
                r_edge_priority_logit[:, None] * r_weight[:, None], ri, n_rna).squeeze(-1)
            p_gate = self._confidence_gate(
                protein.logits, self.protein_prior_margin_threshold)
            r_gate = self._confidence_gate(
                rna.logits, self.rna_prior_margin_threshold)
            p_gate = p_gate * torch.sigmoid(p_gate_logit)
            r_gate = r_gate * torch.sigmoid(r_gate_logit)
            p_deployed_weight = p_weight * p_gate[pi]
            r_deployed_weight = r_weight * r_gate[ri]
            if self.protein_direct_reranker:
                p_edge_candidate = p_edge_delta + p_structural_edge
                p_delta = _candidate_attention_pool(
                    p_edge_candidate, p_attention, pi, n_protein)
                p_delta = p_delta - p_delta.mean(-1, keepdim=True)
                p_structural_delta = torch.zeros_like(p_delta)
            else:
                p_delta = _scatter(
                    p_edge_delta * p_deployed_weight[:, None], pi, n_protein)
                p_structural_delta = torch.zeros_like(p_delta)
            r_conditional_delta = _scatter(
                r_edge_delta * r_deployed_weight[:, None], ri, n_rna)
            r_structural_delta = _scatter(
                r_structural_edge * r_neighborhood_weight[:, None], ri, n_rna)
            r_structural_delta = r_structural_delta * r_gate[:, None]
            if self.rna_direct_reranker:
                # Candidate selection is the deployed operation.  Do not
                # multiply it by an error-localisation gate: the previous
                # staged model learned where the prior was wrong but the gate
                # suppressed the score needed to change its top-1 decision.
                r_edge_candidate = r_edge_delta + r_structural_edge
                r_delta = _candidate_attention_pool(
                    r_edge_candidate, r_attention, ri, n_rna)
                r_delta = r_delta - r_delta.mean(-1, keepdim=True)
                r_conditional_delta = r_delta
                r_structural_delta = torch.zeros_like(r_delta)
            else:
                r_delta = r_conditional_delta + r_structural_delta
            p_deployed = p_table * p_deployed_weight[:, None, None]
            r_deployed = r_table * r_deployed_weight[:, None, None]
            p_delta = p_delta * self.protein_correction_multiplier
            r_delta = r_delta * self.rna_correction_multiplier
            r_conditional_delta = (r_conditional_delta
                                   * self.rna_correction_multiplier)
            r_structural_delta = (r_structural_delta
                                  * self.rna_correction_multiplier)
            p_deployed = p_deployed * self.protein_correction_multiplier
            r_deployed = r_deployed * self.rna_correction_multiplier
            p_evidence = torch.bincount(
                pi[p_active_edge], minlength=n_protein) > 0
            r_evidence = torch.bincount(
                ri[r_active_edge], minlength=n_rna) > 0
        else:
            pi = graph.edge_index.new_zeros((0,))
            ri = graph.edge_index.new_zeros((0,))
            p_table = protein.logits.new_zeros((0, 20, 4))
            r_table = rna.logits.new_zeros((0, 20, 4))
            p_deployed, r_deployed = p_table, r_table
            p_delta = torch.zeros_like(protein.logits)
            p_structural_delta = torch.zeros_like(protein.logits)
            r_delta = torch.zeros_like(rna.logits)
            r_conditional_delta = torch.zeros_like(rna.logits)
            r_structural_delta = torch.zeros_like(rna.logits)
            p_evidence = torch.zeros(n_protein, dtype=torch.bool, device=protein.logits.device)
            r_evidence = torch.zeros(n_rna, dtype=torch.bool, device=rna.logits.device)
            p_distribution = protein.logits.new_zeros((0, 20))
            r_distribution = rna.logits.new_zeros((0, 4))
            p_gate = protein.logits.new_zeros((n_protein,))
            r_gate = rna.logits.new_zeros((n_rna,))
            p_gate_logit = protein.logits.new_full((n_protein,), -20.0)
            r_gate_logit = rna.logits.new_full((n_rna,), -20.0)
            p_priority = protein.logits.new_zeros((n_protein,))
            r_priority = rna.logits.new_zeros((n_rna,))

        # Priority is a learned, direction-specific node score.  The graph
        # distance remains an input feature and is used only for candidate
        # edge construction, never as the predicted interface order.
        # Keep zero for nodes without a candidate edge.  Priority BCE is
        # evaluated on all design candidates; an artificial -1e4 sentinel
        # would turn a normal interface positive into a huge invalid loss.
        zeros_p = torch.zeros_like(p_delta)
        zeros_r = torch.zeros_like(r_delta)
        return {
            "protein_logits": protein.logits + p_delta,
            "rna_logits": rna.logits + r_delta,
            "protein_delta": p_delta,
            "rna_delta": r_delta,
            "protein_delta_pair": p_delta,
            "rna_delta_pair": r_conditional_delta,
            "protein_delta_conditional": p_delta,
            "rna_delta_conditional": r_conditional_delta,
            "protein_delta_global": zeros_p,
            "rna_delta_global": zeros_r,
            "protein_delta_local": zeros_p,
            "rna_delta_local": r_structural_delta,
            "protein_delta_memory": zeros_p,
            "rna_delta_memory": zeros_r,
            "protein_evidence_mask": p_evidence,
            "rna_evidence_mask": r_evidence,
            "protein_prior_margin_gate": p_gate,
            "rna_prior_margin_gate": r_gate,
            "protein_repair_gate_logits": p_gate_logit,
            "rna_repair_gate_logits": r_gate_logit,
            "j_raw": p_table,
            "j_aggregate": p_deployed,
            "j_protein_raw": p_table,
            "j_rna_raw": r_table,
            "j_protein_aggregate": p_deployed,
            "j_rna_aggregate": r_deployed,
            "j_protein_deployed": p_deployed,
            "j_rna_deployed": r_deployed,
            "pair_edge_index": graph.edge_index,
            "contact_logits": -graph.distances,
            "protein_partner_distribution": p_distribution,
            "rna_partner_distribution": r_distribution,
            "protein_priority_logits": p_priority,
            "rna_priority_logits": r_priority,
            "interface_memory": protein.logits.new_zeros((1, 1)),
        }

    def trainable_parameter_groups(self) -> dict[str, list[nn.Parameter]]:
        protein = list(self.protein_from_rna.parameters())
        rna = list(self.rna_from_protein.parameters())
        if set(map(id, protein)) & set(map(id, rna)):
            raise RuntimeError("directional parameter groups overlap")
        return {"protein": protein, "rna": rna}

    def set_directional_stage(self, side: str, stage: str) -> None:
        head = self.protein_from_rna if side == "protein" else self.rna_from_protein
        head.set_stage(stage)


class CleanBilateralAdapter(nn.Module):
    """Adapter interface shared with the benchmark training/evaluation code."""

    supports_interface_masks = True
    requires_design_masks = True
    requires_structure_only_proposals = True

    def __init__(self, protein_dim: int, rna_dim: int, edge_dim: int,
                 hidden_dim: int = 160, distance_temperature: float = 4.0,
                 protein_correction_radius_angstrom: float = 8.0,
                 rna_correction_radius_angstrom: float = 9.0,
                 protein_prior_margin_threshold: float = 0.485,
                 rna_prior_margin_threshold: float = 0.542,
                 prior_margin_gate_temperature: float = 0.05,
                 prior_margin_gate_floor: float = 0.25,
                 interface_block_fraction_protein: float = 0.15,
                 interface_block_fraction_rna: float = 0.50,
                 protein_correction_multiplier: float = 1.0,
                 rna_correction_multiplier: float = 1.0,
                 rna_candidate_neighborhood: bool = False,
                 rna_direct_reranker: bool = False,
                 protein_candidate_neighborhood: bool = False,
                 protein_direct_reranker: bool = False) -> None:
        super().__init__()
        self.core = CleanBilateralCore(
            protein_dim, rna_dim, edge_dim, hidden_dim, distance_temperature,
            protein_correction_radius_angstrom,
            rna_correction_radius_angstrom,
            protein_prior_margin_threshold,
            rna_prior_margin_threshold,
            prior_margin_gate_temperature,
            prior_margin_gate_floor,
            interface_block_fraction_protein, interface_block_fraction_rna,
            protein_correction_multiplier, rna_correction_multiplier,
            rna_candidate_neighborhood, rna_direct_reranker,
            protein_candidate_neighborhood, protein_direct_reranker)

    def trainable_parameter_groups(self) -> dict[str, list[nn.Parameter]]:
        return self.core.trainable_parameter_groups()

    def set_directional_stage(self, side: str, stage: str) -> None:
        self.core.set_directional_stage(side, stage)

    def forward(self, protein_prior_logits: torch.Tensor,
                rna_prior_logits: torch.Tensor,
                protein_decode: torch.Tensor, rna_decode: torch.Tensor,
                protein_struct: torch.Tensor, rna_struct: torch.Tensor,
                protein_tokens: torch.Tensor, rna_tokens: torch.Tensor,
                protein_visible: torch.Tensor, rna_visible: torch.Tensor,
                protein_rank: torch.Tensor, rna_rank: torch.Tensor,
                graph: CrossGraph, protein_interface: torch.Tensor | None = None,
                rna_interface: torch.Tensor | None = None,
                use_memory: bool = True,
                protein_design: torch.Tensor | None = None,
                rna_design: torch.Tensor | None = None,
                protein_structure_only_logits: torch.Tensor | None = None,
                rna_structure_only_logits: torch.Tensor | None = None,
                protein_structure_only_decode: torch.Tensor | None = None,
                rna_structure_only_decode: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        def state(struct, decode, logits, tokens, fixed, rank, structure_only,
                  structure_only_decode):
            probability = torch.softmax(logits, -1)
            entropy = -(probability * torch.log_softmax(logits, -1)).sum(-1, keepdim=True)
            return SideState(struct, decode, logits, entropy, tokens,
                             fixed.bool(), rank.long(), structure_only,
                             structure_only_decode)

        output = self.core(
            state(protein_struct, protein_decode, protein_prior_logits,
                  protein_tokens, protein_visible, protein_rank,
                  protein_structure_only_logits, protein_structure_only_decode),
            state(rna_struct, rna_decode, rna_prior_logits,
                  rna_tokens, rna_visible, rna_rank,
                  rna_structure_only_logits, rna_structure_only_decode),
            graph, protein_interface, rna_interface, use_memory,
            protein_design, rna_design)
        output["pair_logits"] = output["j_protein_raw"]
        output["pair_logits_rna"] = output["j_rna_raw"]
        return output
