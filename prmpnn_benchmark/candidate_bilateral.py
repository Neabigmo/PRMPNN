"""PRMPNN-v9: independent candidate-level interface interaction heads.

The v9 adapter has one explicit path per designed polymer:

    safe cross-edge context
      -> target/partner candidate-pair energy
      -> causal partner-distribution marginalisation
      -> candidate-specific structural energy
      -> target-side edge aggregation
      -> vocabulary residual

Protein and RNA have no trainable parameters in common.  The cross-graph and
candidate chemistry tensors are fixed facts; only each directional head is
learned.  There is no separate gate that can erase a learned correction after
the candidate scorer has made a decision.  Causal partner decoder states are
still selected per edge, so future native partner tokens cannot enter the
interaction path.
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from .chemistry import candidate_chemistry
from .geometry import CANDIDATE_GEOMETRY_DIM, CrossGraph
from .v3 import SideState


def _scatter(values: torch.Tensor, index: torch.Tensor, size: int) -> torch.Tensor:
    out = values.new_zeros((size, values.shape[-1]))
    if index.numel():
        out.index_add_(0, index, values)
    return out


def _edge_weights(distances: torch.Tensor, index: torch.Tensor, size: int,
                  temperature: float, active: torch.Tensor) -> torch.Tensor:
    if not index.numel():
        return distances.new_zeros((0,))
    raw = torch.exp(-distances.clamp_min(0.0) / temperature)
    raw = raw * active.to(raw.dtype)
    denom = distances.new_zeros(size)
    denom.index_add_(0, index, raw)
    return raw / denom[index].clamp_min(torch.finfo(raw.dtype).eps)


def _candidate_pool(values: torch.Tensor, attention: torch.Tensor,
                    index: torch.Tensor, size: int) -> torch.Tensor:
    """Candidate-specific softmax aggregation over edges incident to a site."""
    if not index.numel():
        return values.new_zeros((size, values.shape[-1]))
    vocab = values.shape[-1]
    expanded = index[:, None].expand(-1, vocab)
    maxima = attention.new_full((size, vocab), float("-inf"))
    maxima.scatter_reduce_(0, expanded, attention, reduce="amax",
                           include_self=True)
    finite = torch.isfinite(maxima[index])
    shifted = torch.where(finite, attention - maxima[index],
                          torch.full_like(attention, float("-inf")))
    weights = torch.exp(shifted)
    denom = attention.new_zeros((size, vocab))
    denom.index_add_(0, index, weights)
    weights = weights / denom[index].clamp_min(torch.finfo(weights.dtype).eps)
    pooled = values.new_zeros((size, vocab))
    pooled.index_add_(0, index, values * weights)
    return pooled


def _prior_features(logits: torch.Tensor) -> torch.Tensor:
    probability = torch.softmax(logits.detach(), -1)
    log_probability = torch.log_softmax(logits.detach(), -1)
    entropy = -(probability * log_probability).sum(-1)
    entropy = entropy / torch.log(logits.new_tensor(float(logits.shape[-1])))
    top = probability.topk(min(2, logits.shape[-1]), -1).values
    margin = top[:, 0] - top[:, 1] if logits.shape[-1] > 1 else top[:, 0]
    return torch.stack([entropy, margin], -1)


def _distribution_features(distribution: torch.Tensor) -> torch.Tensor:
    probability = distribution.detach().clamp_min(1.0e-8)
    entropy = -(probability * probability.log()).sum(-1)
    entropy = entropy / torch.log(
        distribution.new_tensor(float(distribution.shape[-1])))
    top = probability.topk(min(2, distribution.shape[-1]), -1).values
    margin = top[:, 0] - top[:, 1] if distribution.shape[-1] > 1 else top[:, 0]
    return torch.stack([entropy, margin], -1)


class CandidateInteractionHead(nn.Module):
    """One independent target-polymer candidate interaction scorer."""

    def __init__(self, target_dim: int, partner_dim: int, edge_dim: int,
                 hidden_dim: int, target_vocab: int, partner_vocab: int,
                 distance_temperature: float) -> None:
        super().__init__()
        self.target_vocab = int(target_vocab)
        self.partner_vocab = int(partner_vocab)
        self.distance_temperature = float(distance_temperature)
        target_kind = "protein" if target_vocab == 20 else "rna"
        partner_kind = "protein" if partner_vocab == 20 else "rna"
        self.register_buffer("target_chemistry", candidate_chemistry(target_kind))
        self.register_buffer("partner_chemistry", candidate_chemistry(partner_kind))
        target_chem_dim = int(self.target_chemistry.shape[-1])
        partner_chem_dim = int(self.partner_chemistry.shape[-1])

        self.target_decode_norm = nn.LayerNorm(target_dim, elementwise_affine=False)
        self.target_struct_norm = nn.LayerNorm(target_dim, elementwise_affine=False)
        self.partner_struct_norm = nn.LayerNorm(partner_dim, elementwise_affine=False)
        self.partner_decode_norm = nn.LayerNorm(partner_dim, elementwise_affine=False)

        context_dim = (target_dim * 2 + partner_dim * 2 + edge_dim
                       + 2 + 2 + partner_chem_dim)
        self.context_encoder = nn.Sequential(
            nn.Linear(context_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU())

        pair_dim = (hidden_dim + 3 + 2 + target_chem_dim + partner_chem_dim
                    + target_chem_dim * partner_chem_dim
                    + CANDIDATE_GEOMETRY_DIM)
        self.pair_energy = nn.Sequential(
            nn.Linear(pair_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, 1))

        structural_dim = hidden_dim + 3 + target_chem_dim + CANDIDATE_GEOMETRY_DIM
        self.structural_energy = nn.Sequential(
            nn.Linear(structural_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, 1))
        self.edge_attention = nn.Sequential(
            nn.Linear(structural_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, 1))

        # Exact prior identity at initialization.  The encoders are still
        # trainable, but their first nonzero signal is an auditable candidate
        # energy rather than a hidden global output shortcut.
        for module in (self.pair_energy, self.structural_energy,
                       self.edge_attention):
            nn.init.zeros_(module[-1].weight)
            nn.init.zeros_(module[-1].bias)

    def _candidate_evidence(self, logits: torch.Tensor) -> torch.Tensor:
        logits = logits.detach()
        log_probability = torch.log_softmax(logits, -1)
        probability = log_probability.exp()
        expanded = logits[:, None, :].expand(-1, self.target_vocab, -1)
        eye = torch.eye(self.target_vocab, dtype=torch.bool,
                        device=logits.device)[None]
        best_other = expanded.masked_fill(eye, float("-inf")).max(-1).values
        margin = logits - best_other
        return torch.stack([log_probability, probability, margin], -1)

    def _pair_chemistry(self, dtype: torch.dtype,
                        device: torch.device) -> tuple[torch.Tensor, ...]:
        target = self.target_chemistry.to(device=device, dtype=dtype)
        partner = self.partner_chemistry.to(device=device, dtype=dtype)
        target_pair = target[:, None, :].expand(-1, self.partner_vocab, -1)
        partner_pair = partner[None, :, :].expand(self.target_vocab, -1, -1)
        outer = (target_pair[:, :, :, None]
                 * partner_pair[:, :, None, :]).reshape(
                     self.target_vocab, self.partner_vocab, -1)
        return target, partner, target_pair, partner_pair, outer

    def forward(self, target: SideState, partner: SideState,
                target_index: torch.Tensor, partner_index: torch.Tensor,
                edge_features: torch.Tensor,
                partner_distribution: torch.Tensor,
                candidate_geometry: torch.Tensor) -> tuple[torch.Tensor, ...]:
        target_rank = target.decode_rank[target_index]
        partner_rank = partner.decode_rank[partner_index]
        visible = partner.fixed[partner_index] | (
            (partner_rank >= 0) & (partner_rank < target_rank))
        if partner.structure_only_h_decode is None:
            raise RuntimeError("causal structure-only partner decoder is required")
        partner_decode = torch.where(
            visible[:, None], partner.h_decode[partner_index],
            partner.structure_only_h_decode[partner_index])

        context = torch.cat([
            self.target_decode_norm(target.h_decode[target_index]),
            self.target_struct_norm(target.h_struct[target_index]),
            self.partner_struct_norm(partner.h_struct[partner_index]),
            self.partner_decode_norm(partner_decode), edge_features,
            _prior_features(target.logits[target_index]),
            _distribution_features(partner_distribution),
            partner_distribution.detach() @ self.partner_chemistry.to(
                device=partner_distribution.device,
                dtype=partner_distribution.dtype),
        ], -1)
        hidden = self.context_encoder(context)
        target_evidence = self._candidate_evidence(target.logits[target_index])
        partner_probability = partner_distribution.detach().clamp_min(1.0e-8)
        partner_evidence = torch.stack([
            partner_probability, partner_probability.log()], -1)
        target_chem, partner_chem, target_pair, partner_pair, outer = (
            self._pair_chemistry(target.logits.dtype, target.logits.device))
        pair_input = torch.cat([
            hidden[:, None, None, :].expand(-1, self.target_vocab,
                                             self.partner_vocab, -1),
            target_evidence[:, :, None, :].expand(
                -1, -1, self.partner_vocab, -1),
            partner_evidence[:, None, :, :].expand(
                -1, self.target_vocab, -1, -1),
            target_pair[None].expand(len(target_index), -1, -1, -1),
            partner_pair[None].expand(len(target_index), -1, -1, -1),
            outer[None].expand(len(target_index), -1, -1, -1),
            candidate_geometry[:, :, None, :].expand(
                -1, -1, self.partner_vocab, -1),
        ], -1)
        pair_energy = self.pair_energy(pair_input).squeeze(-1)
        # Remove a target unary term from the pair interaction.  The output
        # decision must depend on partner evidence, not duplicate the frozen
        # target prior through a free unary head.
        pair_energy = pair_energy - pair_energy.mean(-1, keepdim=True)
        pair_target_score = torch.logsumexp(
            pair_energy + partner_probability.log()[:, None, :], -1)

        structural_input = torch.cat([
            hidden[:, None, :].expand(-1, self.target_vocab, -1),
            target_evidence,
            target_chem.to(hidden.dtype)[None].expand(
                len(target_index), -1, -1),
            candidate_geometry,
        ], -1)
        structural_score = self.structural_energy(
            structural_input).squeeze(-1)
        structural_score = structural_score - structural_score.mean(-1, keepdim=True)
        candidate_score = pair_target_score + structural_score
        attention = self.edge_attention(structural_input).squeeze(-1)
        return (pair_energy, candidate_score, attention,
                target.logits.new_zeros((len(target_index),)),
                target.logits.new_zeros((len(target_index),)))

    def set_stage(self, stage: str) -> None:
        if stage not in {"all", "gate", "delta"}:
            raise ValueError(f"unknown directional stage: {stage}")
        # v9 has no destructive gate stage.  Both named directional stages
        # train the same candidate energy path; the explicit distinction is
        # retained so old orchestration cannot silently disable correction.
        enabled = stage in {"all", "gate", "delta"}
        for parameter in self.parameters():
            parameter.requires_grad_(enabled)


class CandidateBilateralCore(nn.Module):
    """Two independent candidate-energy heads over a fixed CrossGraph."""

    def __init__(self, protein_dim: int, rna_dim: int, edge_dim: int,
                 hidden_dim: int = 192, distance_temperature: float = 4.0,
                 protein_correction_radius_angstrom: float = 8.0,
                 rna_correction_radius_angstrom: float = 12.0,
                 interface_block_fraction_protein: float = 0.15,
                 interface_block_fraction_rna: float = 0.50,
                 **_: object) -> None:
        super().__init__()
        self.distance_temperature = float(distance_temperature)
        self.protein_correction_radius_angstrom = float(
            protein_correction_radius_angstrom)
        self.rna_correction_radius_angstrom = float(
            rna_correction_radius_angstrom)
        self.interface_block_fraction_protein = float(
            interface_block_fraction_protein)
        self.interface_block_fraction_rna = float(interface_block_fraction_rna)
        self.protein_from_rna = CandidateInteractionHead(
            protein_dim, rna_dim, edge_dim, hidden_dim, 20, 4,
            distance_temperature)
        self.rna_from_protein = CandidateInteractionHead(
            rna_dim, protein_dim, edge_dim, hidden_dim, 4, 20,
            distance_temperature)

    @staticmethod
    def _visible_distribution(partner: SideState, partner_index: torch.Tensor,
                              target_rank: torch.Tensor,
                              target_index: torch.Tensor,
                              vocab: int) -> torch.Tensor:
        partner_rank = partner.decode_rank[partner_index]
        visible = partner.fixed[partner_index] | (
            (partner_rank >= 0) & (partner_rank < target_rank[target_index]))
        if partner.structure_only_logits is None:
            raise RuntimeError("causal structure-only partner logits are required")
        native = F.one_hot(partner.tokens[partner_index].long(), vocab).to(
            partner.logits.dtype)
        proposal = torch.softmax(
            partner.structure_only_logits[partner_index].detach(), -1)
        return torch.where(visible[:, None], native, proposal)

    def _side_delta(self, values: torch.Tensor, attention: torch.Tensor,
                    index: torch.Tensor, size: int, active: torch.Tensor,
                    distances: torch.Tensor) -> torch.Tensor:
        log_weight = torch.log(
            torch.exp(-distances.clamp_min(0.0) / self.distance_temperature)
            * active.to(values.dtype)).clamp_min(torch.finfo(values.dtype).tiny)
        # A zero active edge must remain absent, not become a tiny positive
        # edge after the log transform.
        log_weight = torch.where(active, log_weight,
                                 torch.full_like(log_weight, float("-inf")))
        return _candidate_pool(values, attention + log_weight[:, None], index, size)

    def forward(self, protein: SideState, rna: SideState, graph: CrossGraph,
                **_: object) -> dict[str, torch.Tensor]:
        np_, nr = len(protein.logits), len(rna.logits)
        if not graph.edge_index.numel():
            p_delta = protein.logits.new_zeros((np_, 20))
            r_delta = rna.logits.new_zeros((nr, 4))
            empty_p = protein.logits.new_zeros((0, 20, 4))
            empty_r = rna.logits.new_zeros((0, 20, 4))
            # p_dist is the RNA proposal used by the Protein head; r_dist is
            # the Protein proposal used by the RNA head.
            p_dist = protein.logits.new_zeros((0, 4))
            r_dist = rna.logits.new_zeros((0, 20))
            p_evidence = torch.zeros(np_, dtype=torch.bool,
                                     device=protein.logits.device)
            r_evidence = torch.zeros(nr, dtype=torch.bool,
                                     device=rna.logits.device)
            p_priority = protein.logits.new_zeros(np_)
            r_priority = rna.logits.new_zeros(nr)
            return self._output(protein, rna, graph, p_delta, r_delta,
                                empty_p, empty_r, empty_p, empty_r,
                                p_dist, r_dist, p_evidence, r_evidence,
                                p_priority, r_priority)

        pi, ri = graph.edge_index
        # p_dist is the RNA distribution seen by the Protein head; r_dist is
        # the Protein distribution seen by the RNA head.  Keep these names
        # aligned with the output side rather than with the source tensor.
        p_dist = self._visible_distribution(
            rna, ri, protein.decode_rank, pi, 4)
        r_dist = self._visible_distribution(
            protein, pi, rna.decode_rank, ri, 20)
        p_geo = graph.protein_candidate_geometry
        r_geo = graph.rna_candidate_geometry
        if p_geo is None or r_geo is None:
            raise RuntimeError("v9 requires candidate-local geometry for both sides")
        p_table, p_score, p_attention, _, _ = self.protein_from_rna(
            protein, rna, pi, ri, graph.edge_features, p_dist, p_geo)
        r_table_native, r_score, r_attention, _, _ = self.rna_from_protein(
            rna, protein, ri, pi, graph.edge_features, r_dist, r_geo)
        r_table = r_table_native.transpose(1, 2)
        p_active = graph.distances <= self.protein_correction_radius_angstrom
        r_active = graph.distances <= self.rna_correction_radius_angstrom
        p_delta = self._side_delta(p_score, p_attention, pi, np_, p_active,
                                   graph.distances)
        r_delta = self._side_delta(r_score, r_attention, ri, nr, r_active,
                                   graph.distances)
        p_delta = p_delta - p_delta.mean(-1, keepdim=True)
        r_delta = r_delta - r_delta.mean(-1, keepdim=True)
        p_evidence = torch.bincount(pi[p_active], minlength=np_) > 0
        r_evidence = torch.bincount(ri[r_active], minlength=nr) > 0
        p_support = _scatter(
            torch.exp(-graph.distances[:, None] / self.distance_temperature)
            * p_active[:, None].to(graph.edge_features.dtype), pi, np_).squeeze(-1)
        r_support = _scatter(
            torch.exp(-graph.distances[:, None] / self.distance_temperature)
            * r_active[:, None].to(graph.edge_features.dtype), ri, nr).squeeze(-1)
        return self._output(
            protein, rna, graph, p_delta, r_delta, p_table, r_table,
            p_table, r_table, p_dist, r_dist, p_evidence, r_evidence,
            p_support, r_support)

    @staticmethod
    def _output(protein: SideState, rna: SideState, graph: CrossGraph,
                p_delta: torch.Tensor, r_delta: torch.Tensor,
                p_table: torch.Tensor, r_table: torch.Tensor,
                p_deployed: torch.Tensor, r_deployed: torch.Tensor,
                p_dist: torch.Tensor, r_dist: torch.Tensor,
                p_evidence: torch.Tensor, r_evidence: torch.Tensor,
                p_priority: torch.Tensor, r_priority: torch.Tensor) -> dict[str, torch.Tensor]:
        p_gate = protein.logits.new_ones(len(protein.logits))
        r_gate = rna.logits.new_ones(len(rna.logits))
        zeros_p = torch.zeros_like(p_delta)
        zeros_r = torch.zeros_like(r_delta)
        return {
            "protein_logits": protein.logits + p_delta,
            "rna_logits": rna.logits + r_delta,
            "protein_delta": p_delta, "rna_delta": r_delta,
            "protein_delta_pair": p_delta, "rna_delta_pair": r_delta,
            "protein_delta_conditional": p_delta,
            "rna_delta_conditional": r_delta,
            "protein_delta_global": zeros_p, "rna_delta_global": zeros_r,
            "protein_delta_local": zeros_p, "rna_delta_local": zeros_r,
            "protein_delta_memory": zeros_p, "rna_delta_memory": zeros_r,
            "protein_evidence_mask": p_evidence,
            "rna_evidence_mask": r_evidence,
            "protein_prior_margin_gate": p_gate,
            "rna_prior_margin_gate": r_gate,
            "protein_repair_gate_logits": torch.zeros_like(p_priority),
            "rna_repair_gate_logits": torch.zeros_like(r_priority),
            "j_raw": p_table, "j_aggregate": p_deployed,
            "j_protein_raw": p_table, "j_rna_raw": r_table,
            "j_protein_aggregate": p_deployed,
            "j_rna_aggregate": r_deployed,
            "j_protein_deployed": p_deployed,
            "j_rna_deployed": r_deployed,
            "pair_edge_index": graph.edge_index,
            "contact_logits": -graph.distances,
            # Preserve the repository contract: the key names identify the
            # polymer whose distribution is supplied, not the target head.
            "protein_partner_distribution": r_dist,
            "rna_partner_distribution": p_dist,
            "protein_priority_logits": p_priority,
            "rna_priority_logits": r_priority,
            "interface_memory": protein.logits.new_zeros((1, 1)),
        }

    def trainable_parameter_groups(self) -> dict[str, list[nn.Parameter]]:
        protein = list(self.protein_from_rna.parameters())
        rna = list(self.rna_from_protein.parameters())
        if set(map(id, protein)) & set(map(id, rna)):
            raise RuntimeError("v9 directional parameter groups overlap")
        return {"protein": protein, "rna": rna}

    def set_directional_stage(self, side: str, stage: str) -> None:
        head = self.protein_from_rna if side == "protein" else self.rna_from_protein
        head.set_stage(stage)


class CandidateBilateralAdapter(nn.Module):
    """Adapter wrapper for the v9 independent candidate interaction core."""

    supports_interface_masks = True
    requires_design_masks = True
    requires_structure_only_proposals = True

    def __init__(self, protein_dim: int, rna_dim: int, edge_dim: int,
                 hidden_dim: int = 192, distance_temperature: float = 4.0,
                 protein_correction_radius_angstrom: float = 8.0,
                 rna_correction_radius_angstrom: float = 12.0,
                 interface_block_fraction_protein: float = 0.15,
                 interface_block_fraction_rna: float = 0.50,
                 **kwargs: object) -> None:
        super().__init__()
        self.core = CandidateBilateralCore(
            protein_dim, rna_dim, edge_dim, hidden_dim,
            distance_temperature, protein_correction_radius_angstrom,
            rna_correction_radius_angstrom, interface_block_fraction_protein,
            interface_block_fraction_rna, **kwargs)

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
                graph: CrossGraph, protein_structure_only_logits=None,
                rna_structure_only_logits=None,
                protein_structure_only_decode=None,
                rna_structure_only_decode=None, **kwargs: object) -> dict[str, torch.Tensor]:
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
            graph, **kwargs)
        output["pair_logits"] = output["j_protein_raw"]
        output["pair_logits_rna"] = output["j_rna_raw"]
        return output
