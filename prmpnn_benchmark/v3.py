"""PRMPNN-v3: explicit pair factors and interface-first hierarchical decoding.

This module contains no dataset-specific labels.  Native contacts may supervise
``contact_logits`` and ``J_raw`` in the loss, but never select model input edges.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Any

import torch
from torch import nn
import torch.nn.functional as F

from .chemistry import candidate_chemistry
from .geometry import CrossGraph


def double_center(pair: torch.Tensor) -> torch.Tensor:
    return pair - pair.mean(-1, keepdim=True) - pair.mean(-2, keepdim=True) + pair.mean((-2, -1), keepdim=True)


@dataclass(frozen=True)
class SideState:
    """Auditable output of one frozen, vocabulary-specific prior wrapper."""
    h_struct: torch.Tensor
    h_decode: torch.Tensor
    logits: torch.Tensor
    uncertainty: torch.Tensor
    tokens: torch.Tensor
    fixed: torch.Tensor
    decode_rank: torch.Tensor
    # A proposal that was computed with the entire side's sequence hidden.
    # It is used only for partner positions that are not yet visible.  Keeping
    # it separate from ``logits`` prevents a teacher-forced partner prediction
    # from being reused as if it were a causal deployment proposal.
    structure_only_logits: torch.Tensor | None = None
    # Decoder representation computed with the same sequence-free contract as
    # structure_only_logits.  Directional heads may use the ordinary decoder
    # state for fixed/generated partner sites and this state for future sites.
    structure_only_h_decode: torch.Tensor | None = None

    @classmethod
    def from_prior_output(cls, output: Any, tokens: torch.Tensor,
                          fixed: torch.Tensor, decode_rank: torch.Tensor) -> "SideState":
        probability = F.softmax(output.logits, -1)
        entropy = -(probability * F.log_softmax(output.logits, -1)).sum(-1, keepdim=True)
        return cls(output.h_struct, output.h_decode, output.logits, entropy,
                   tokens, fixed.bool(), decode_rank.long())


@dataclass(frozen=True)
class PairOutput:
    j_raw: torch.Tensor
    j_aggregate: torch.Tensor
    j_protein_raw: torch.Tensor
    j_rna_raw: torch.Tensor
    j_protein_aggregate: torch.Tensor
    j_rna_aggregate: torch.Tensor
    contact_logits: torch.Tensor
    edge_index: torch.Tensor
    protein_delta: torch.Tensor
    rna_delta: torch.Tensor
    conditional_protein_delta: torch.Tensor
    conditional_rna_delta: torch.Tensor
    # The exact causal partner distributions used to form the sequence
    # messages.  Exposing them makes conditioned pair supervision match the
    # deployment path instead of supervising a different raw-table objective.
    protein_partner_distribution: torch.Tensor
    rna_partner_distribution: torch.Tensor


class FixedFeatureProjection(nn.Module):
    """Deterministic, non-trainable feature projection.

    Chemistry and geometry are shared facts.  They may be represented in a
    common hidden width, but they must not become a hidden trainable shortcut
    that can absorb one side's sequence labels.  The projection is registered
    as a buffer so it is included in checkpoints without entering an
    optimizer or receiving gradients.
    """

    def __init__(self, input_dim: int, output_dim: int, phase: float = 0.0) -> None:
        super().__init__()
        self.input_features = int(input_dim)
        self.out_features = int(output_dim)
        rows = torch.arange(output_dim, dtype=torch.float64)[:, None] + 1.0
        cols = torch.arange(input_dim, dtype=torch.float64)[None, :] + 1.0
        weight = torch.sin(rows * cols * 0.37 + float(phase))
        weight = weight + 0.5 * torch.cos(rows + cols * 0.23 + float(phase))
        weight = weight / weight.square().sum(-1, keepdim=True).sqrt().clamp_min(1e-12)
        self.register_buffer("weight", weight.to(torch.float32))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return values @ self.weight.to(device=values.device, dtype=values.dtype).T


class FixedFeatureEmbedding(nn.Module):
    """Deterministic token embedding used by the shared interface memory."""

    def __init__(self, num_embeddings: int, embedding_dim: int, phase: float = 0.0) -> None:
        super().__init__()
        rows = torch.arange(num_embeddings, dtype=torch.float64)[:, None] + 1.0
        cols = torch.arange(embedding_dim, dtype=torch.float64)[None, :] + 1.0
        weight = torch.sin(rows * cols * 0.19 + float(phase))
        weight = weight + 0.5 * torch.cos(rows * 0.31 + cols * 0.11 + float(phase))
        weight = weight / weight.square().sum(-1, keepdim=True).sqrt().clamp_min(1e-12)
        self.register_buffer("weight", weight.to(torch.float32))

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        return F.embedding(indices.long(), self.weight.to(device=indices.device))


class ExplicitPairFactor(nn.Module):
    """Predict unscaled 20x4 compatibility and separately aggregate messages."""
    def __init__(self, protein_dim: int, rna_dim: int, edge_dim: int,
                 hidden_dim: int = 192, chemistry_dim: int = 32,
                 pair_message_scale: float = 1.0) -> None:
        super().__init__()
        if pair_message_scale <= 0.0:
            raise ValueError("pair_message_scale must be positive")
        self.pair_message_scale = float(pair_message_scale)
        # Diagnostic/training option: when enabled, the pair module is forced
        # to learn sequence-dependent J messages rather than an edge-context
        # target-only shortcut.  The default remains unchanged for old runs.
        self.disable_unary_messages = False
        # These norms are called from both directional edge trunks.  Trainable
        # affine terms would therefore give the Protein and RNA optimizers a
        # shared gradient path even though their parameter lists are split.
        # Keep normalization deterministic and put all learnable direction
        # specific capacity in the independent trunks below.
        self.protein_input_norm = nn.LayerNorm(protein_dim, elementwise_affine=False)
        self.rna_input_norm = nn.LayerNorm(rna_dim, elementwise_affine=False)
        self.p_chem = FixedFeatureProjection(8, chemistry_dim, phase=0.0)
        self.r_chem = FixedFeatureProjection(8, chemistry_dim, phase=0.73)
        self.context_protein = nn.Sequential(
            nn.Linear(protein_dim + rna_dim + edge_dim + 2, hidden_dim),
            nn.GELU(), nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim), nn.GELU())
        self.context_rna = nn.Sequential(
            nn.Linear(protein_dim + rna_dim + edge_dim + 2, hidden_dim),
            nn.GELU(), nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim), nn.GELU())
        # Contact confidence is an identity-neutral geometry fact.  A shared
        # trainable head here became an easy target-only shortcut and also
        # coupled the two directional objectives.  Keep the public attribute
        # for diagnostics/API compatibility, but make it parameter-free.
        self.contact_head = nn.Identity()
        self.contact_temperature = 4.0
        # A plain linear map over [context, aa_chem, base_chem] is additive in
        # the two candidate types.  Double-centering would remove that entire
        # signal, leaving J_raw with an effectively zero learning gradient.
        # The explicit product block is the smallest bilinear interaction that
        # survives centering while keeping the factor fully 20x4.
        self.pair_head = nn.Linear(hidden_dim + 3 * chemistry_dim, 1)
        # Geometry/candidate features are shared, but the conditional laws are
        # not: P(amino-acid | RNA) and P(base | protein) get independent heads.
        # A single symmetric head previously reached its protein and RNA optima
        # at different checkpoints and forced destructive gradient compromise.
        self.rna_pair_head = nn.Linear(hidden_dim + 3 * chemistry_dim, 1)
        # A direct, directional interaction path.  The legacy J table is
        # geometry-conditioned and only sees partner distributions after its
        # candidate aggregation.  These heads receive a bilinear product of
        # edge context and the *centered visible partner distribution*, so the
        # path is exactly zero for a future/uniform partner and nonzero only
        # when causal partner information is available.  Protein and RNA have
        # separate maps and output vocabularies.
        self.partner_to_protein = nn.Linear(4, hidden_dim, bias=False)
        self.partner_to_rna = nn.Linear(20, hidden_dim, bias=False)
        self.conditional_protein = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 20))
        self.conditional_rna = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 4))
        self.p_unary = nn.Linear(hidden_dim, 20)
        self.r_unary = nn.Linear(hidden_dim, 4)
        nn.init.zeros_(self.pair_head.weight); nn.init.zeros_(self.pair_head.bias)
        nn.init.zeros_(self.rna_pair_head.weight); nn.init.zeros_(self.rna_pair_head.bias)
        nn.init.zeros_(self.conditional_protein[-1].weight)
        nn.init.zeros_(self.conditional_protein[-1].bias)
        nn.init.zeros_(self.conditional_rna[-1].weight)
        nn.init.zeros_(self.conditional_rna[-1].bias)
        nn.init.zeros_(self.p_unary.weight); nn.init.zeros_(self.p_unary.bias)
        nn.init.zeros_(self.r_unary.weight); nn.init.zeros_(self.r_unary.bias)

    @staticmethod
    def _visible_distribution(state: SideState, indices: torch.Tensor,
                              target_rank: torch.Tensor, target_indices: torch.Tensor) -> torch.Tensor:
        rank = state.decode_rank[indices]
        visible = state.fixed[indices] | ((rank >= 0) & (rank < target_rank[target_indices]))
        hard = F.one_hot(state.tokens[indices].long(), state.logits.shape[-1]).to(state.logits.dtype)
        proposal = F.softmax(state.logits[indices].detach(), -1)
        # Every non-visible residue is future/hidden for this target.  Do not
        # expose its native token.  The frozen prior logits are already
        # produced by its causal structure-only path, so they are a valid
        # proposal for a hidden residue and retain structural information.
        # Replacing them with a uniform distribution makes the centered J
        # expectation vanish and silently disables the pair signal.
        return torch.where(visible[:, None], hard, proposal)

    @staticmethod
    def _scatter(message: torch.Tensor, index: torch.Tensor, size: int) -> torch.Tensor:
        out = message.new_zeros((size, message.shape[-1]))
        if index.numel():
            out.index_add_(0, index, message)
        return out

    def forward(self, protein: SideState, rna: SideState, graph: CrossGraph) -> PairOutput:
        graph = graph.to(protein.logits.device)
        if not graph.edge_index.numel():
            empty = protein.logits.new_zeros((0, 20, 4))
            return PairOutput(empty, empty, empty, empty, empty, empty,
                              protein.logits.new_zeros(0), graph.edge_index,
                              torch.zeros_like(protein.logits), torch.zeros_like(rna.logits),
                              torch.zeros_like(protein.logits), torch.zeros_like(rna.logits),
                              protein.logits.new_zeros((0, 20)),
                              rna.logits.new_zeros((0, 4)))
        pi, ri = graph.edge_index
        # Build the exact target-specific causal partner proposals before the
        # edge trunks.  The old implementation fed `state.uncertainty` from
        # the complete partner prior into both trunks, which leaked future
        # prior logits even though the token proposal itself was masked.
        r_proposal = self._visible_distribution(rna, ri, protein.decode_rank, pi)
        p_proposal = self._visible_distribution(protein, pi, rna.decode_rank, ri)
        r_uncertainty = -(r_proposal * r_proposal.clamp_min(1e-12).log()).sum(
            -1, keepdim=True)
        p_uncertainty = -(p_proposal * p_proposal.clamp_min(1e-12).log()).sum(
            -1, keepdim=True)
        # A directional trunk gets the target-side prior uncertainty and the
        # causal uncertainty of its visible partner only.  Future partners are
        # uniform, so this value is invariant to native/future prior logits.
        edge_input_p = torch.cat([
            self.protein_input_norm(protein.h_struct[pi]),
            self.rna_input_norm(rna.h_struct[ri]), graph.edge_features,
            protein.uncertainty[pi], r_uncertainty], -1)
        edge_input_r = torch.cat([
            self.protein_input_norm(protein.h_struct[pi]),
            self.rna_input_norm(rna.h_struct[ri]), graph.edge_features,
            p_uncertainty, rna.uncertainty[ri]], -1)
        edge_context_p = self.context_protein(edge_input_p)
        edge_context_r = self.context_rna(edge_input_r)
        pc = self.p_chem(candidate_chemistry("protein", device=edge_context_p.device,
                                             dtype=edge_context_p.dtype))
        rc = self.r_chem(candidate_chemistry("rna", device=edge_context_p.device,
                                             dtype=edge_context_p.dtype))
        expanded_p = torch.cat([
            edge_context_p[:, None, None].expand(-1, 20, 4, -1),
            pc[None, :, None].expand(len(pi), -1, 4, -1),
            rc[None, None, :].expand(len(pi), 20, -1, -1),
            (pc[None, :, None] * rc[None, None, :]).expand(len(pi), 20, 4, -1)], -1)
        expanded_r = torch.cat([
            edge_context_r[:, None, None].expand(-1, 20, 4, -1),
            pc[None, :, None].expand(len(pi), -1, 4, -1),
            rc[None, None, :].expand(len(pi), 20, -1, -1),
            (pc[None, :, None] * rc[None, None, :]).expand(len(pi), 20, 4, -1)], -1)
        j_protein = double_center(self.pair_head(expanded_p).squeeze(-1))
        j_rna = double_center(self.rna_pair_head(expanded_r).squeeze(-1))
        # Never average the two directional laws.  Protein prediction uses
        # J^P(a|b), RNA prediction uses J^R(b|a); the legacy names remain
        # aliases for the protein direction only.
        j_raw = j_protein
        # This is a fixed safe-geometry score, not a learned contact label
        # predictor.  It is used only for deterministic edge normalization.
        contact_logits = -graph.distances.to(j_raw.dtype) / self.contact_temperature
        p_degree = torch.bincount(pi, minlength=len(protein.logits)).clamp_min(1).to(j_protein.dtype)
        r_degree = torch.bincount(ri, minlength=len(rna.logits)).clamp_min(1).to(j_rna.dtype)
        edge_weight = torch.sigmoid(contact_logits) / (p_degree[pi] * r_degree[ri]).sqrt()
        scale = edge_weight[:, None, None] * self.pair_message_scale
        j_protein_aggregate = j_protein * scale
        j_rna_aggregate = j_rna * scale
        j_aggregate = j_protein_aggregate
        p_centered = r_proposal - (1.0 / 4.0)
        r_centered = p_proposal - (1.0 / 20.0)
        p_condition = edge_context_p * self.partner_to_protein(p_centered)
        r_condition = edge_context_r * self.partner_to_rna(r_centered)
        p_conditional_edge = self.conditional_protein(p_condition) * scale[:, 0]
        r_conditional_edge = self.conditional_rna(r_condition) * scale[:, 0]
        p_unary = (torch.zeros_like(self.p_unary(edge_context_p))
                   if self.disable_unary_messages else self.p_unary(edge_context_p))
        r_unary = (torch.zeros_like(self.r_unary(edge_context_r))
                   if self.disable_unary_messages else self.r_unary(edge_context_r))
        p_message = (torch.einsum("eab,eb->ea", j_protein_aggregate, r_proposal)
                     + p_conditional_edge + p_unary)
        r_message = (torch.einsum("eab,ea->eb", j_rna_aggregate, p_proposal)
                     + r_conditional_edge + r_unary)
        conditional_protein_delta = self._scatter(
            p_conditional_edge, pi, len(protein.logits))
        conditional_rna_delta = self._scatter(
            r_conditional_edge, ri, len(rna.logits))
        return PairOutput(j_raw, j_aggregate, j_protein, j_rna,
                          j_protein_aggregate, j_rna_aggregate,
                          contact_logits, graph.edge_index,
                          self._scatter(p_message, pi, len(protein.logits)),
                          self._scatter(r_message, ri, len(rna.logits)),
                          conditional_protein_delta, conditional_rna_delta,
                          p_proposal, r_proposal)


class InterfaceConstraintMemory(nn.Module):
    """Sparse summary that carries selected interface constraints to shells."""
    def __init__(self, protein_dim: int, rna_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        # The memory is a shared, fixed information record.  Only the final
        # side-specific readouts are trainable.  In particular, token/structure
        # encoders cannot absorb Protein or RNA labels and leak that signal
        # across the two optimization directions.
        self.p_token = FixedFeatureEmbedding(20, hidden_dim, phase=0.11)
        self.r_token = FixedFeatureEmbedding(4, hidden_dim, phase=0.47)
        self.p_struct_norm = nn.LayerNorm(protein_dim, elementwise_affine=False)
        self.r_struct_norm = nn.LayerNorm(rna_dim, elementwise_affine=False)
        self.p_decode_norm = nn.LayerNorm(protein_dim, elementwise_affine=False)
        self.r_decode_norm = nn.LayerNorm(rna_dim, elementwise_affine=False)
        self.p_node = FixedFeatureProjection(protein_dim, hidden_dim, phase=0.19)
        self.r_node = FixedFeatureProjection(rna_dim, hidden_dim, phase=0.53)
        self.p_target = FixedFeatureProjection(protein_dim, hidden_dim, phase=0.71)
        self.r_target = FixedFeatureProjection(rna_dim, hidden_dim, phase=0.97)
        self.summary = FixedFeatureProjection(3 * hidden_dim + 1, hidden_dim, phase=1.13)
        self.p_read = nn.Linear(hidden_dim, 20)
        self.r_read = nn.Linear(hidden_dim, 4)
        nn.init.zeros_(self.p_read.weight); nn.init.zeros_(self.p_read.bias)
        nn.init.zeros_(self.r_read.weight); nn.init.zeros_(self.r_read.bias)

    @staticmethod
    def _causal_pool(values: torch.Tensor, source: SideState,
                     interface: torch.Tensor, target_rank: torch.Tensor) -> torch.Tensor:
        selector = interface.to(values.device, dtype=values.dtype)
        selected = selector > 0
        if not selected.any():
            return values.new_zeros((len(target_rank), values.shape[-1]))
        rank = source.decode_rank[selected]
        visible = source.fixed[selected][None] | ((rank[None] >= 0)
                                                  & (rank[None] < target_rank[:, None]))
        weights = visible.to(values.dtype) * selector[selected][None]
        denominator = weights.sum(1, keepdim=True)
        pooled = (weights @ values[selected]) / denominator.clamp_min(
            torch.finfo(values.dtype).eps)
        return torch.where(denominator > 0, pooled, torch.zeros_like(pooled))

    @staticmethod
    def _structure_pool(values: torch.Tensor, interface: torch.Tensor,
                        target_count: int) -> torch.Tensor:
        weights = interface.to(values.device, dtype=values.dtype)
        denominator = weights.sum()
        if not bool(denominator > 0):
            return values.new_zeros((target_count, values.shape[-1]))
        summary = (weights[:, None] * values).sum(0) / denominator
        return summary[None].expand(target_count, -1)

    @staticmethod
    def _causal_compatibility(pair: PairOutput, protein: SideState,
                              rna: SideState, protein_interface: torch.Tensor,
                              rna_interface: torch.Tensor,
                              target_rank: torch.Tensor, direction: str) -> torch.Tensor:
        if not pair.edge_index.numel():
            return protein.logits.new_zeros((len(target_rank), 1))
        pi, ri = pair.edge_index
        p_rank, r_rank = protein.decode_rank[pi], rna.decode_rank[ri]
        p_visible = protein.fixed[pi][None] | (
            (p_rank[None] >= 0) & (p_rank[None] < target_rank[:, None]))
        r_visible = rna.fixed[ri][None] | (
            (r_rank[None] >= 0) & (r_rank[None] < target_rank[:, None]))
        interface_weight = (
            protein_interface.to(pair.j_protein_raw.dtype)[pi]
            * rna_interface.to(pair.j_protein_raw.dtype)[ri])
        weights = (p_visible & r_visible).to(pair.j_protein_raw.dtype) * interface_weight[None]
        edge = torch.arange(len(pi), device=pi.device)
        if direction not in {"protein", "rna"}:
            raise ValueError("memory compatibility direction must be protein or rna")
        directional_j = (pair.j_protein_raw if direction == "protein"
                         else pair.j_rna_raw)
        realized = directional_j[edge, protein.tokens[pi].long(),
                                 rna.tokens[ri].long()]
        denominator = weights.sum(1, keepdim=True)
        value = (weights * realized[None]).sum(1, keepdim=True)
        return torch.where(
            denominator > 0,
            value / denominator.clamp_min(torch.finfo(value.dtype).eps),
            torch.zeros_like(value))

    def forward(self, protein: SideState, rna: SideState, pair: PairOutput,
                protein_interface: torch.Tensor, rna_interface: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Keep absolute interface geometry features available to memory. A
        # per-node LayerNorm would erase a uniform structural shift, which is
        # meaningful for the memory summary even though the pair trunk is
        # independently normalized.
        # Preserve absolute geometry in this record.  The pair trunk has its
        # own side-specific normalization; normalizing a one-node memory input
        # would erase a uniform structural shift before the fixed projection.
        p_structure = self.p_node(protein.h_struct)
        r_structure = self.r_node(rna.h_struct)
        p_sequence = self.p_token(protein.tokens)
        r_sequence = self.r_token(rna.tokens)
        def read(target_rank: torch.Tensor, target_state: torch.Tensor,
                 target_projection: nn.Linear,
                 head: nn.Linear) -> tuple[torch.Tensor, torch.Tensor]:
            # Geometry is known from the start; sequence identity is causal.
            p = self._structure_pool(p_structure, protein_interface, len(target_rank))
            p = p + self._causal_pool(p_sequence, protein, protein_interface, target_rank)
            r = self._structure_pool(r_structure, rna_interface, len(target_rank))
            r = r + self._causal_pool(r_sequence, rna, rna_interface, target_rank)
            c = self._causal_compatibility(
                pair, protein, rna, protein_interface, rna_interface, target_rank,
                "protein" if target_projection is self.p_target else "rna")
            # A pooled interface constraint is not itself a residue-specific
            # correction. Condition it on the target residue representation so
            # the same interface can impose different constraints at each site.
            target = target_projection(
                self.p_decode_norm(target_state) if target_projection is self.p_target
                else self.r_decode_norm(target_state))
            memory = self.summary(torch.cat([p, r, target, c], -1))
            return head(memory), memory

        p_delta, p_memory = read(protein.decode_rank, protein.h_decode,
                                 self.p_target, self.p_read)
        r_delta, r_memory = read(rna.decode_rank, rna.h_decode,
                                 self.r_target, self.r_read)
        memory = torch.cat([p_memory, r_memory], 0).mean(0, keepdim=True)
        return p_delta, r_delta, memory


class PRMPNNv3(nn.Module):
    def __init__(self, protein_dim: int, rna_dim: int, edge_dim: int,
                 hidden_dim: int = 192, memory_dim: int = 128,
                 interface_block_fraction_protein: float = 0.15,
                 interface_block_fraction_rna: float = 0.15,
                 local_edge_pooling: str = "mean",
                 local_edge_temperature: float = 4.0,
                 disable_pair_messages: bool = False,
                 pair_message_scale: float = 1.0,
                 compatibility_only: bool = False,
                 protein_topk: int = 5, rna_topk: int = 3,
                 protein_correction_multiplier: float = 1.0,
                 rna_correction_multiplier: float = 1.0) -> None:
        super().__init__()
        if not 0.0 < interface_block_fraction_protein <= 1.0:
            raise ValueError("protein interface block fraction must be in (0, 1]")
        if not 0.0 < interface_block_fraction_rna <= 1.0:
            raise ValueError("RNA interface block fraction must be in (0, 1]")
        if local_edge_pooling not in {"mean", "distance_weighted"}:
            raise ValueError("local_edge_pooling must be mean or distance_weighted")
        if local_edge_temperature <= 0.0:
            raise ValueError("local_edge_temperature must be positive")
        # Calibrated once from Train-only interface occupancy and frozen for
        # Val/Test.  This is a protocol hyperparameter, never a native label
        # injected into the model input.
        self.interface_block_fraction_protein = float(interface_block_fraction_protein)
        self.interface_block_fraction_rna = float(interface_block_fraction_rna)
        self.local_edge_pooling = str(local_edge_pooling)
        self.local_edge_temperature = float(local_edge_temperature)
        self.disable_pair_messages = bool(disable_pair_messages)
        self.pair_message_scale = float(pair_message_scale)
        if protein_correction_multiplier <= 0.0 or rna_correction_multiplier <= 0.0:
            raise ValueError("side correction multipliers must be positive")
        # Protein and RNA share an information interface but not a logit
        # geometry: 20-way amino-acid and 4-way nucleotide priors have
        # different margins and entropy scales.  Keep the output calibration
        # explicitly side-specific instead of forcing a false symmetry.
        self.protein_correction_multiplier = float(protein_correction_multiplier)
        self.rna_correction_multiplier = float(rna_correction_multiplier)
        if not 1 <= protein_topk <= 20 or not 1 <= rna_topk <= 4:
            raise ValueError("top-k sizes exceed polymer vocabularies")
        self.compatibility_only = bool(compatibility_only)
        self.protein_topk = int(protein_topk)
        self.rna_topk = int(rna_topk)
        self.pair_factor = ExplicitPairFactor(
            protein_dim, rna_dim, edge_dim, hidden_dim,
            pair_message_scale=self.pair_message_scale)
        self.interface_memory = InterfaceConstraintMemory(protein_dim, rna_dim, memory_dim)
        # Structural features are used in both target-direction branches as
        # partner context.  Fixed affine-free normalization prevents hidden
        # cross-direction trainable parameters while preserving scale control.
        self.protein_struct_norm = nn.LayerNorm(protein_dim, elementwise_affine=False)
        self.rna_struct_norm = nn.LayerNorm(rna_dim, elementwise_affine=False)
        self.protein_decode_norm = nn.LayerNorm(protein_dim, elementwise_affine=False)
        self.rna_decode_norm = nn.LayerNorm(rna_dim, elementwise_affine=False)
        # The pair factor is intentionally local and geometry-gated.  It is a
        # poor sole carrier for a partner sequence prior: on sparse contact
        # graphs its aggregate can be ~1e-4 even when the pair loss is finite.
        # Add the same causal partner-composition signal used by the audited
        # MLP control as a separate, zero-initialized residual.  This preserves
        # exact frozen-prior identity at initialization while giving training a
        # direct path from visible/earlier partner identities to each target
        # residue. Hidden partner tokens are represented only by the frozen
        # prior distribution plus an explicit hidden bin.
        self.global_protein = nn.Sequential(
            nn.Linear(protein_dim + rna_dim + 5, memory_dim), nn.GELU(),
            nn.Linear(memory_dim, 20))
        self.global_rna = nn.Sequential(
            nn.Linear(rna_dim + protein_dim + 21, memory_dim), nn.GELU(),
            nn.Linear(memory_dim, 4))
        nn.init.zeros_(self.global_protein[-1].weight)
        nn.init.zeros_(self.global_protein[-1].bias)
        nn.init.zeros_(self.global_rna[-1].weight)
        nn.init.zeros_(self.global_rna[-1].bias)
        # A global composition summary cannot bind a partner residue to the
        # target residue it contacts.  This causal edge-local residual keeps
        # that association explicit while still using only G_safe geometry and
        # fixed/earlier partner-token distributions.
        self.local_protein = nn.Sequential(
            nn.Linear(protein_dim + rna_dim + edge_dim + 4, memory_dim), nn.GELU(),
            nn.Linear(memory_dim, 20))
        self.local_rna = nn.Sequential(
            nn.Linear(rna_dim + protein_dim + edge_dim + 20, memory_dim), nn.GELU(),
            nn.Linear(memory_dim, 4))
        nn.init.zeros_(self.local_protein[-1].weight)
        nn.init.zeros_(self.local_protein[-1].bias)
        nn.init.zeros_(self.local_rna[-1].weight)
        nn.init.zeros_(self.local_rna[-1].bias)
        # Protein (20 classes) and RNA (4 classes) have fundamentally
        # different prior entropy and decision-margin scales. Separate
        # calibrators modulate residual magnitude per site from normalized
        # entropy and top-two probability margin; weights are not shared.
        def calibrator() -> nn.Sequential:
            return nn.Sequential(nn.Linear(2, 16), nn.GELU(), nn.Linear(16, 1))
        self.protein_residual_calibrator = calibrator()
        self.rna_residual_calibrator = calibrator()
        nn.init.zeros_(self.protein_residual_calibrator[-1].weight)
        nn.init.zeros_(self.protein_residual_calibrator[-1].bias)
        nn.init.zeros_(self.rna_residual_calibrator[-1].weight)
        nn.init.zeros_(self.rna_residual_calibrator[-1].bias)
        def cross_gate() -> nn.Sequential:
            # [max contact confidence, normalized degree, nearest distance,
            # mean absolute partner-dependent message].  The fourth feature
            # is essential: geometry alone cannot decide whether a partner
            # sequence is compatible with this target site.
            return nn.Sequential(nn.Linear(4, 16), nn.GELU(), nn.Linear(16, 1))
        self.protein_cross_gate = cross_gate()
        self.rna_cross_gate = cross_gate()
        nn.init.zeros_(self.protein_cross_gate[-1].weight)
        # Pair heads start at exact zero, so this does not break the identity
        # initialization.  A neutral 0.5 gate prevents an already learned
        # interaction from being silently reduced by an arbitrary prior.
        nn.init.constant_(self.protein_cross_gate[-1].bias, 0.0)
        nn.init.zeros_(self.rna_cross_gate[-1].weight)
        nn.init.constant_(self.rna_cross_gate[-1].bias, 0.0)
        # Interface ranking must see the cross-molecule geometry that defines
        # the candidate interface.  A target-only structural head can only
        # guess from the local fold and makes the soft memory effectively
        # label-independent noise.  The three appended features below are
        # derived from G_safe only: normalized candidate degree, mean close
        # edge weight, and normalized nearest safe-atom distance.
        priority_hidden = max(32, memory_dim // 2)
        self.interface_priority_p = nn.Sequential(
            nn.Linear(protein_dim + 3, priority_hidden), nn.GELU(),
            nn.Linear(priority_hidden, 1))
        self.interface_priority_r = nn.Sequential(
            nn.Linear(rna_dim + 3, priority_hidden), nn.GELU(),
            nn.Linear(priority_hidden, 1))

    @staticmethod
    def _safe_geometry_priority_features(graph: CrossGraph) -> tuple[torch.Tensor, torch.Tensor]:
        """Summarize candidate-edge geometry without native contact labels."""
        device = graph.edge_index.device
        dtype = graph.distances.dtype
        p_features = torch.zeros((graph.n_protein, 3), device=device, dtype=dtype)
        r_features = torch.zeros((graph.n_rna, 3), device=device, dtype=dtype)
        if not graph.edge_index.numel():
            return p_features, r_features
        pi, ri = graph.edge_index
        distance = graph.distances.to(device=device, dtype=dtype).clamp_min(0.0)
        close = torch.exp(-distance / 4.0)
        p_count = torch.bincount(pi, minlength=graph.n_protein).to(dtype).clamp_max(32.0)
        r_count = torch.bincount(ri, minlength=graph.n_rna).to(dtype).clamp_max(32.0)
        p_close = torch.zeros(graph.n_protein, device=device, dtype=dtype)
        r_close = torch.zeros(graph.n_rna, device=device, dtype=dtype)
        p_close.index_add_(0, pi, close)
        r_close.index_add_(0, ri, close)
        p_min = torch.full((graph.n_protein,), float("inf"), device=device, dtype=dtype)
        r_min = torch.full((graph.n_rna,), float("inf"), device=device, dtype=dtype)
        p_min.scatter_reduce_(0, pi, distance, reduce="amin", include_self=True)
        r_min.scatter_reduce_(0, ri, distance, reduce="amin", include_self=True)
        p_near = ((12.0 - p_min).clamp(0.0, 12.0) / 12.0).nan_to_num(0.0)
        r_near = ((12.0 - r_min).clamp(0.0, 12.0) / 12.0).nan_to_num(0.0)
        p_features[:, 0] = torch.log1p(p_count) / torch.log(torch.tensor(33.0, device=device, dtype=dtype))
        r_features[:, 0] = torch.log1p(r_count) / torch.log(torch.tensor(33.0, device=device, dtype=dtype))
        p_features[:, 1] = p_close / p_count.clamp_min(1.0)
        r_features[:, 1] = r_close / r_count.clamp_min(1.0)
        p_features[:, 2] = p_near
        r_features[:, 2] = r_near
        return p_features, r_features

    @staticmethod
    def _predicted_interface(priority: torch.Tensor, design: torch.Tensor | None,
                             fixed: torch.Tensor, fraction: float = 0.15) -> torch.Tensor:
        """Select a label-free interface block for teacher-forced paths."""
        candidates = (~fixed if design is None else design.bool())
        selected = torch.zeros_like(candidates, dtype=torch.bool)
        indices = torch.where(candidates)[0]
        if len(indices):
            count = max(1, int(len(indices) * fraction))
            selected[indices[torch.topk(priority[indices], min(count, len(indices))).indices]] = True
        return selected

    @staticmethod
    def _soft_interface(priority: torch.Tensor, design: torch.Tensor | None,
                         fixed: torch.Tensor, fraction: float = 0.15) -> torch.Tensor:
        """Differentiable priority pooling for teacher-forced paths.

        The weights are normalized only across design candidates and remain
        causal inside ``InterfaceConstraintMemory._causal_pool``.  No native
        interface label enters this selector.
        """
        candidates = (~fixed if design is None else design.bool())
        weights = torch.zeros_like(priority)
        indices = torch.where(candidates)[0]
        if len(indices):
            # Fraction controls block membership, not vector magnitude.  The
            # selected block is normalized to one so train-time soft pooling
            # and inference-time hard pooling have the same scale.
            count = max(1, int(len(indices) * fraction))
            selected = indices[torch.topk(
                priority[indices], min(count, len(indices))).indices]
            weights[selected] = torch.softmax(priority[selected], dim=0)
        return weights

    @staticmethod
    def _causal_composition(target_rank: torch.Tensor, partner: SideState,
                            vocab: int) -> torch.Tensor:
        """Return per-target partner composition with an explicit hidden bin."""
        partner_rank = partner.decode_rank.long()
        visible = partner.fixed.bool()[None] | (
            (partner_rank[None] >= 0) &
            (partner_rank[None] < target_rank.long()[:, None]))
        hard = F.one_hot(partner.tokens.long(), vocab).to(partner.logits.dtype)
        # The future branch is structure-only, not uniform.  The frozen prior
        # logits are produced from the causal structure/visible-token state;
        # using them preserves the information available at this decode rank
        # without exposing the future native token.
        proposal = F.softmax(partner.logits.detach(), -1)
        distribution = torch.where(visible[..., None], hard[None], proposal[None])
        hidden_bin = (~visible).to(distribution.dtype).mean(1, keepdim=True)
        return torch.cat([distribution.mean(1), hidden_bin], -1)

    @staticmethod
    def _scatter_mean(values: torch.Tensor, index: torch.Tensor, size: int) -> torch.Tensor:
        output = values.new_zeros((size, values.shape[-1]))
        if not index.numel():
            return output
        output.index_add_(0, index, values)
        count = torch.bincount(index, minlength=size).to(values.dtype).clamp_min(1.0)
        return output / count[:, None]

    @staticmethod
    def _scatter_weighted_mean(values: torch.Tensor, index: torch.Tensor,
                               weights: torch.Tensor, size: int) -> torch.Tensor:
        output = values.new_zeros((size, values.shape[-1]))
        denominator = values.new_zeros((size, 1))
        if not index.numel():
            return output
        weights = weights.to(values.dtype).clamp_min(0.0)
        output.index_add_(0, index, values * weights[:, None])
        denominator.index_add_(0, index, weights[:, None])
        return output / denominator.clamp_min(torch.finfo(values.dtype).eps)

    def _pool_local_edges(self, values: torch.Tensor, index: torch.Tensor,
                          distances: torch.Tensor, size: int) -> torch.Tensor:
        if self.local_edge_pooling == "mean":
            return self._scatter_mean(values, index, size)
        # Use only G_safe distance. Close candidate edges receive more weight
        # before aggregation, so 5--12 A shell edges do not dilute the local
        # interface signal through an unweighted mean.
        weights = torch.exp(-distances.to(values.dtype).clamp_min(0.0)
                            / self.local_edge_temperature)
        return self._scatter_weighted_mean(values, index, weights, size)

    @staticmethod
    def _cross_evidence(pair: PairOutput, graph: CrossGraph,
                        module: nn.Module, side: str, size: int) -> torch.Tensor:
        """Return a learned acceptance gate from cross-graph evidence only."""
        gate = pair.contact_logits.new_zeros((size, 1))
        if not graph.edge_index.numel():
            return gate
        index = graph.edge_index[0 if side == "protein" else 1]
        contact = torch.sigmoid(pair.contact_logits).to(gate.dtype)
        count = torch.bincount(index, minlength=size).to(gate.dtype).clamp_max(32.0)
        nearest = torch.full((size,), 12.0, device=gate.device, dtype=gate.dtype)
        nearest.scatter_reduce_(0, index,
                                graph.distances.to(device=gate.device,
                                                    dtype=gate.dtype),
                                reduce="amin", include_self=True)
        message = (pair.protein_delta if side == "protein" else pair.rna_delta)
        message_strength = message.abs().mean(-1)
        features = torch.stack([contact.new_zeros(size),
                                torch.log1p(count) / torch.log(contact.new_tensor(33.0)),
                                ((12.0 - nearest).clamp(0.0, 12.0) / 12.0),
                                message_strength], -1)
        # Max contact confidence is more informative than a mean diluted by
        # many 12 A candidate edges.
        features[:, 0].scatter_reduce_(0, index, contact, reduce="amax", include_self=True)
        present = (count > 0).to(gate.dtype).unsqueeze(-1)
        return torch.sigmoid(module(features)) * present

    def forward(self, protein: SideState, rna: SideState, graph: CrossGraph,
                protein_interface: torch.Tensor | None = None,
                rna_interface: torch.Tensor | None = None,
                use_memory: bool = True,
                protein_design: torch.Tensor | None = None,
                rna_design: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        pair = self.pair_factor(protein, rna, graph)
        if self.disable_pair_messages:
            p_pair = torch.zeros_like(protein.logits)
            r_pair = torch.zeros_like(rna.logits)
        else:
            p_pair, r_pair = pair.protein_delta, pair.rna_delta
        protein_partner_struct = self.rna_struct_norm(rna.h_struct).mean(0, keepdim=True).expand(
            len(protein.h_decode), -1)
        rna_partner_struct = self.protein_struct_norm(protein.h_struct).mean(0, keepdim=True).expand(
            len(rna.h_decode), -1)
        protein_composition = self._causal_composition(protein.decode_rank, rna, 4)
        rna_composition = self._causal_composition(rna.decode_rank, protein, 20)
        # A chain-wide mean is a poor interface representation: a long distal
        # partner can dominate a target residue with one close contact.  Use
        # only identity-neutral safe-graph neighbors for the target-local
        # summary.  The global mean remains a deterministic fallback for
        # isolated residues so the tensor is never underspecified.
        if graph.edge_index.numel():
            pi, ri = graph.edge_index
            p_weights = torch.exp(-graph.distances.to(protein.h_struct.dtype).clamp_min(0.0)
                                  / self.local_edge_temperature)
            r_weights = p_weights
            p_local_struct = self._scatter_weighted_mean(
                self.rna_struct_norm(rna.h_struct[ri]), pi, p_weights,
                len(protein.h_struct))
            r_local_struct = self._scatter_weighted_mean(
                self.protein_struct_norm(protein.h_struct[pi]), ri, r_weights,
                len(rna.h_struct))
            p_has = torch.bincount(pi, minlength=len(protein.h_struct)) > 0
            r_has = torch.bincount(ri, minlength=len(rna.h_struct)) > 0
            protein_partner_struct = torch.where(
                p_has[:, None], p_local_struct, protein_partner_struct)
            rna_partner_struct = torch.where(
                r_has[:, None], r_local_struct, rna_partner_struct)
            r_edge_proposal = self.pair_factor._visible_distribution(
                rna, ri, protein.decode_rank, pi)
            p_edge_proposal = self.pair_factor._visible_distribution(
                protein, pi, rna.decode_rank, ri)
            p_edge_hidden = (~(
                rna.fixed[ri] | ((rna.decode_rank[ri] >= 0) &
                                 (rna.decode_rank[ri] < protein.decode_rank[pi]))
            )).to(r_edge_proposal.dtype)[:, None]
            r_edge_hidden = (~(
                protein.fixed[pi] | ((protein.decode_rank[pi] >= 0) &
                                     (protein.decode_rank[pi] < rna.decode_rank[ri]))
            )).to(p_edge_proposal.dtype)[:, None]
            p_local_composition = self._scatter_mean(
                torch.cat([r_edge_proposal, p_edge_hidden], -1), pi,
                len(protein.h_struct))
            r_local_composition = self._scatter_mean(
                torch.cat([p_edge_proposal, r_edge_hidden], -1), ri,
                len(rna.h_struct))
            protein_composition = torch.where(
                p_has[:, None], p_local_composition, protein_composition)
            rna_composition = torch.where(
                r_has[:, None], r_local_composition, rna_composition)
        p_global_input = torch.cat([self.protein_decode_norm(protein.h_decode), protein_partner_struct,
                                    protein_composition], -1)
        r_global_input = torch.cat([self.rna_decode_norm(rna.h_decode), rna_partner_struct,
                                    rna_composition], -1)
        p_global = self.global_protein(p_global_input)
        r_global = self.global_rna(r_global_input)
        p_local = torch.zeros_like(protein.logits)
        r_local = torch.zeros_like(rna.logits)
        if graph.edge_index.numel():
            pi, ri = graph.edge_index
            r_edge_proposal = self.pair_factor._visible_distribution(
                rna, ri, protein.decode_rank, pi)
            p_edge_proposal = self.pair_factor._visible_distribution(
                protein, pi, rna.decode_rank, ri)
            p_local_input = torch.cat([
                self.protein_struct_norm(protein.h_struct[pi]),
                self.rna_struct_norm(rna.h_struct[ri]), graph.edge_features,
                r_edge_proposal], -1)
            r_local_input = torch.cat([
                self.rna_struct_norm(rna.h_struct[ri]),
                self.protein_struct_norm(protein.h_struct[pi]), graph.edge_features,
                p_edge_proposal], -1)
            p_local = self._pool_local_edges(self.local_protein(p_local_input), pi,
                                             graph.distances, len(protein.logits))
            r_local = self._pool_local_edges(self.local_rna(r_local_input), ri,
                                             graph.distances, len(rna.logits))
        p_geom, r_geom = self._safe_geometry_priority_features(graph)
        p_priority = self.interface_priority_p(torch.cat([protein.h_struct, p_geom], -1)).squeeze(-1)
        r_priority = self.interface_priority_r(torch.cat([rna.h_struct, r_geom], -1)).squeeze(-1)
        if protein_interface is None:
            protein_interface = self._soft_interface(
                p_priority, protein_design, protein.fixed,
                self.interface_block_fraction_protein)
        if rna_interface is None:
            rna_interface = self._soft_interface(
                r_priority, rna_design, rna.fixed,
                self.interface_block_fraction_rna)
        p_memory = torch.zeros_like(protein.logits)
        r_memory = torch.zeros_like(rna.logits)
        # Direct cross-edge evidence and interface-memory propagation are
        # different mechanisms.  A distal node may have no direct edge but
        # must still receive a decoded interface constraint.
        has_interface = bool(protein_interface is not None and rna_interface is not None
                             and protein_interface.any() and rna_interface.any())
        p_memory_gate = protein.logits.new_full((len(protein.logits), 1),
                                                1.0 if has_interface else 0.0)
        r_memory_gate = rna.logits.new_full((len(rna.logits), 1),
                                            1.0 if has_interface else 0.0)
        memory = protein.logits.new_zeros((1, self.interface_memory.p_node.out_features))
        if use_memory and protein_interface is not None and rna_interface is not None:
            p_memory, r_memory, memory = self.interface_memory(
                protein, rna, pair, protein_interface, rna_interface)
        p_delta = p_pair + p_global + p_local + p_memory
        r_delta = r_pair + r_global + r_local + r_memory
        def calibration(logits: torch.Tensor, module: nn.Module) -> torch.Tensor:
            probability = torch.softmax(logits, -1)
            entropy = -(probability * torch.log_softmax(logits, -1)).sum(-1)
            entropy = entropy / torch.log(logits.new_tensor(float(logits.shape[-1])))
            top = probability.topk(2, dim=-1).values
            margin = top[:, 0] - top[:, 1]
            # Zero-initialized final layers give scale exactly one.
            return 2.0 * torch.sigmoid(module(torch.stack([entropy, margin], -1)))
        p_scale = calibration(protein.logits, self.protein_residual_calibrator)
        r_scale = calibration(rna.logits, self.rna_residual_calibrator)
        p_gate = self._cross_evidence(pair, graph, self.protein_cross_gate,
                                      "protein", len(protein.logits))
        r_gate = self._cross_evidence(pair, graph, self.rna_cross_gate,
                                      "rna", len(rna.logits))
        p_factor = p_scale * p_gate
        r_factor = r_scale * r_gate
        p_memory_factor = p_scale * p_memory_gate
        r_memory_factor = r_scale * r_memory_gate
        p_delta_pair = p_pair * p_factor
        p_delta_global = p_global * p_factor
        p_delta_local = p_local * p_factor
        p_delta_memory = p_memory * p_memory_factor
        r_delta_pair = r_pair * r_factor
        r_delta_global = r_global * r_factor
        r_delta_local = r_local * r_factor
        r_delta_memory = r_memory * r_memory_factor
        p_delta_conditional = (pair.conditional_protein_delta * p_factor
                               * self.protein_correction_multiplier)
        r_delta_conditional = (pair.conditional_rna_delta * r_factor
                               * self.rna_correction_multiplier)
        if self.compatibility_only:
            # Compatibility-only means only the partner-dependent path is
            # active; it must not mean that the frozen prior hard-forbids every
            # token outside top-k.  Hard top-k made the native token
            # mathematically unrecoverable whenever it was absent from the
            # prior shortlist.  Candidate restriction belongs to decoding,
            # never to the differentiable logits.
            p_delta_global = torch.zeros_like(p_delta_global)
            p_delta_local = torch.zeros_like(p_delta_local)
            p_delta_memory = torch.zeros_like(p_delta_memory)
            r_delta_global = torch.zeros_like(r_delta_global)
            r_delta_local = torch.zeros_like(r_delta_local)
            r_delta_memory = torch.zeros_like(r_delta_memory)
        # Scale each named contribution itself.  Previously only the summed
        # delta was scaled, so the exported path tensors did not sum to the
        # deployed correction (and RNA pair supervision silently missed its
        # configured multiplier).
        p_delta_pair = p_delta_pair * self.protein_correction_multiplier
        p_delta_global = p_delta_global * self.protein_correction_multiplier
        p_delta_local = p_delta_local * self.protein_correction_multiplier
        p_delta_memory = p_delta_memory * self.protein_correction_multiplier
        r_delta_pair = r_delta_pair * self.rna_correction_multiplier
        r_delta_global = r_delta_global * self.rna_correction_multiplier
        r_delta_local = r_delta_local * self.rna_correction_multiplier
        r_delta_memory = r_delta_memory * self.rna_correction_multiplier
        p_delta = p_delta_pair + p_delta_global + p_delta_local + p_delta_memory
        r_delta = r_delta_pair + r_delta_global + r_delta_local + r_delta_memory
        if graph.edge_index.numel():
            pi, ri = graph.edge_index
            p_degree = torch.bincount(pi, minlength=len(protein.logits)).clamp_min(1).to(
                pair.j_protein_raw.dtype)
            r_degree = torch.bincount(ri, minlength=len(rna.logits)).clamp_min(1).to(
                pair.j_rna_raw.dtype)
            edge_scale = (torch.sigmoid(pair.contact_logits)
                          / (p_degree[pi] * r_degree[ri]).sqrt()
                          * self.pair_factor.pair_message_scale)
            j_protein_deployed = (pair.j_protein_raw * edge_scale[:, None, None]
                                  * p_factor[pi, None]
                                  * self.protein_correction_multiplier)
            j_rna_deployed = (pair.j_rna_raw * edge_scale[:, None, None]
                              * r_factor[ri, None]
                              * self.rna_correction_multiplier)
        else:
            j_protein_deployed = pair.j_protein_raw
            j_rna_deployed = pair.j_rna_raw
        return {"protein_logits": protein.logits + p_delta, "rna_logits": rna.logits + r_delta,
                "protein_delta": p_delta, "rna_delta": r_delta,
                # Keep the additive paths explicit for post-hoc influence
                # audits.  These are diagnostics only; their sum is exactly
                # the deployed correction above.
                "protein_delta_pair": p_delta_pair, "rna_delta_pair": r_delta_pair,
                "protein_delta_conditional": p_delta_conditional,
                "rna_delta_conditional": r_delta_conditional,
                "protein_delta_global": p_delta_global, "rna_delta_global": r_delta_global,
                "protein_delta_local": p_delta_local, "rna_delta_local": r_delta_local,
                "protein_delta_memory": p_delta_memory, "rna_delta_memory": r_delta_memory,
                "protein_residual_scale": p_scale, "rna_residual_scale": r_scale,
                "protein_cross_gate": p_gate, "rna_cross_gate": r_gate,
                "protein_memory_gate": p_memory_gate, "rna_memory_gate": r_memory_gate,
                "j_raw": pair.j_raw, "j_aggregate": pair.j_aggregate,
                "j_protein_raw": pair.j_protein_raw,
                "j_rna_raw": pair.j_rna_raw,
                "j_protein_aggregate": pair.j_protein_aggregate,
                "j_rna_aggregate": pair.j_rna_aggregate,
                "j_protein_deployed": j_protein_deployed,
                "j_rna_deployed": j_rna_deployed,
                "pair_edge_index": pair.edge_index, "contact_logits": pair.contact_logits,
                "protein_partner_distribution": pair.protein_partner_distribution,
                "rna_partner_distribution": pair.rna_partner_distribution,
                "protein_priority_logits": p_priority,
                "rna_priority_logits": r_priority,
                "interface_memory": memory}

    def trainable_parameter_groups(self) -> dict[str, list[nn.Parameter]]:
        """Return disjoint Protein/RNA optimization partitions.

        The two sides share only fixed feature records.  A partition audit is
        intentionally strict: if a future trainable shared parameter is added
        without an explicit ownership decision, training fails instead of
        silently reintroducing cross-side gradient interference.
        """
        prefixes = {
            "protein": (
                "pair_factor.protein_input_norm.",
                "pair_factor.context_protein.",
                "pair_factor.pair_head.",
                "pair_factor.partner_to_protein.",
                "pair_factor.conditional_protein.",
                "pair_factor.p_unary.",
                "protein_struct_norm.", "protein_decode_norm.",
                "global_protein.", "local_protein.",
                "protein_residual_calibrator.", "protein_cross_gate.",
                "interface_priority_p.", "interface_memory.p_read.",
            ),
            "rna": (
                "pair_factor.rna_input_norm.",
                "pair_factor.context_rna.",
                "pair_factor.rna_pair_head.",
                "pair_factor.partner_to_rna.",
                "pair_factor.conditional_rna.",
                "pair_factor.r_unary.",
                "rna_struct_norm.", "rna_decode_norm.",
                "global_rna.", "local_rna.",
                "rna_residual_calibrator.", "rna_cross_gate.",
                "interface_priority_r.", "interface_memory.r_read.",
            ),
        }
        groups: dict[str, list[nn.Parameter]] = {"protein": [], "rna": []}
        owners: dict[int, str] = {}
        unowned: list[str] = []
        for name, parameter in self.named_parameters():
            if not parameter.requires_grad:
                continue
            matches = [side for side, side_prefixes in prefixes.items()
                       if any(name.startswith(prefix) for prefix in side_prefixes)]
            if len(matches) != 1:
                unowned.append(name)
                continue
            side = matches[0]
            identity = id(parameter)
            if identity in owners:
                raise RuntimeError(f"parameter assigned twice: {name}")
            owners[identity] = side
            groups[side].append(parameter)
        if unowned:
            raise RuntimeError(
                "trainable PRMPNN parameters lack an independent side owner: "
                + ", ".join(unowned))
        if not groups["protein"] or not groups["rna"]:
            raise RuntimeError("both independent PRMPNN parameter groups are required")
        if set(map(id, groups["protein"])) & set(map(id, groups["rna"])):
            raise RuntimeError("Protein and RNA optimizer partitions overlap")
        return groups


class PRMPNNv3Adapter(nn.Module):
    """Convert the existing audited tensor batch into explicit v3 side states."""
    supports_interface_masks = True
    requires_design_masks = True

    def __init__(self, protein_dim: int, rna_dim: int, edge_dim: int,
                 hidden_dim: int = 192, memory_dim: int = 128,
                 interface_block_fraction_protein: float = 0.15,
                 interface_block_fraction_rna: float = 0.15,
                 local_edge_pooling: str = "mean",
                 local_edge_temperature: float = 4.0,
                 disable_pair_messages: bool = False,
                 pair_message_scale: float = 1.0,
                 compatibility_only: bool = False,
                 protein_topk: int = 5, rna_topk: int = 3,
                 protein_correction_multiplier: float = 1.0,
                 rna_correction_multiplier: float = 1.0) -> None:
        super().__init__()
        self.core = PRMPNNv3(
            protein_dim, rna_dim, edge_dim, hidden_dim, memory_dim,
            interface_block_fraction_protein, interface_block_fraction_rna,
            local_edge_pooling, local_edge_temperature, disable_pair_messages,
            pair_message_scale, compatibility_only, protein_topk, rna_topk,
            protein_correction_multiplier, rna_correction_multiplier)

    def trainable_parameter_groups(self) -> dict[str, list[nn.Parameter]]:
        return self.core.trainable_parameter_groups()

    def forward(self, protein_prior_logits: torch.Tensor, rna_prior_logits: torch.Tensor,
                protein_decode: torch.Tensor, rna_decode: torch.Tensor,
                protein_struct: torch.Tensor, rna_struct: torch.Tensor,
                protein_tokens: torch.Tensor, rna_tokens: torch.Tensor,
                protein_visible: torch.Tensor, rna_visible: torch.Tensor,
                protein_rank: torch.Tensor, rna_rank: torch.Tensor,
                graph: CrossGraph, protein_interface: torch.Tensor | None = None,
                rna_interface: torch.Tensor | None = None,
                use_memory: bool = True,
                protein_design: torch.Tensor | None = None,
                rna_design: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        def state(struct, decode, logits, tokens, fixed, rank):
            probability = F.softmax(logits, -1)
            uncertainty = -(probability * F.log_softmax(logits, -1)).sum(-1, keepdim=True)
            return SideState(struct, decode, logits, uncertainty, tokens, fixed.bool(), rank.long())
        p = state(protein_struct, protein_decode, protein_prior_logits,
                  protein_tokens, protein_visible, protein_rank)
        r = state(rna_struct, rna_decode, rna_prior_logits,
                  rna_tokens, rna_visible, rna_rank)
        output = self.core(p, r, graph, protein_interface, rna_interface,
                           use_memory=use_memory, protein_design=protein_design,
                           rna_design=rna_design)
        # Generic pair consumers must see the protein-conditional head.  The
        # v3 losses and inference use both explicit directional tensors.
        output["pair_logits"] = output["j_protein_raw"]
        output["pair_logits_rna"] = output["j_rna_raw"]
        return output


def graph_shells(n: int, adjacency: torch.Tensor, interface: torch.Tensor,
                 max_shell: int = 3) -> torch.Tensor:
    """Assign graph-distance shells: 0=interface, 1..K, K+1=distal."""
    interface = interface.bool()
    shell = torch.full((n,), max_shell + 1, dtype=torch.long, device=interface.device)
    shell[interface] = 0
    frontier = interface.clone()
    for distance in range(1, max_shell + 1):
        if adjacency.numel():
            src, dst = adjacency.to(interface.device)
            reached = torch.zeros_like(frontier)
            reached[dst[frontier[src]]] = True
            reached[src[frontier[dst]]] = True
        else:
            reached = torch.zeros_like(frontier)
        reached &= shell == max_shell + 1
        shell[reached] = distance
        frontier = reached
    return shell


def safe_cross_interface_masks(graph: CrossGraph, threshold: float
                               ) -> tuple[torch.Tensor, torch.Tensor]:
    """Identity-neutral interface seeds derived only from the safe cross graph."""
    if threshold <= 0:
        raise ValueError("interface threshold must be positive")
    p = torch.zeros(graph.n_protein, dtype=torch.bool, device=graph.edge_index.device)
    r = torch.zeros(graph.n_rna, dtype=torch.bool, device=graph.edge_index.device)
    if not graph.edge_index.numel():
        return p, r
    keep = graph.distances <= threshold
    if not keep.any():
        keep[torch.argmin(graph.distances)] = True
    p[graph.edge_index[0, keep]] = True
    r[graph.edge_index[1, keep]] = True
    return p, r


def physical_distance_to_interface(coords: torch.Tensor,
                                   interface: torch.Tensor,
                                   atom_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Minimum Euclidean anchor distance to an interface residue.

    Graph shells remain the generation topology; this companion measurement
    records their physical meaning without redefining the protocol.
    """
    coords = torch.as_tensor(coords)
    if coords.ndim == 3:
        finite = torch.isfinite(coords).all(-1)
        if atom_mask is None:
            valid = finite
        else:
            valid_mask = torch.as_tensor(atom_mask, dtype=torch.bool, device=coords.device)
            if valid_mask.shape != coords.shape[:2]:
                raise ValueError("atom_mask must have shape [N,A] for [N,A,3] coordinates")
            valid = finite & valid_mask
        has_valid = valid.any(-1)
        first = valid.float().argmax(-1)
        anchor = coords[torch.arange(len(coords), device=coords.device), first].clone()
        anchor[~has_valid] = float("nan")
    elif coords.ndim == 2 and coords.shape[-1] == 3:
        anchor = coords
    else:
        raise ValueError("coordinates must have shape [N,3] or [N,A,3]")
    interface = torch.as_tensor(interface, dtype=torch.bool, device=anchor.device)
    if interface.shape != (len(anchor),):
        raise ValueError("interface mask shape mismatch")
    if not interface.any():
        return anchor.new_full((len(anchor),), float("nan"))
    return torch.cdist(anchor.float(), anchor[interface].float()).min(-1).values


def shell_distance_statistics(shell: torch.Tensor, distance: torch.Tensor) -> list[dict[str, float | int]]:
    """Summarize node count and physical distance for every graph shell."""
    rows = []
    for value in sorted(torch.unique(shell).tolist()):
        selected = (shell == int(value)) & torch.isfinite(distance)
        values = distance[selected].float()
        rows.append({"shell": int(value), "count": int((shell == int(value)).sum()),
                     "finite_count": int(selected.sum()),
                     "distance_min": float(values.min()) if len(values) else float("nan"),
                     "distance_mean": float(values.mean()) if len(values) else float("nan"),
                     "distance_max": float(values.max()) if len(values) else float("nan")})
    return rows


def neighbor_adjacency(neighbor_index: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Convert an MPNN neighbor table to a deduplicated undirected edge list."""
    index = neighbor_index[0] if neighbor_index.ndim == 3 else neighbor_index
    n, width = index.shape
    src = torch.arange(n, device=index.device)[:, None].expand(n, width).reshape(-1)
    dst = index.reshape(-1)
    keep = src != dst
    if valid_mask is not None:
        valid = valid_mask[0] if valid_mask.ndim == 2 else valid_mask
        keep &= valid[src].bool() & valid[dst].bool()
    edges = torch.stack([torch.minimum(src[keep], dst[keep]),
                         torch.maximum(src[keep], dst[keep])])
    return torch.unique(edges, dim=1) if edges.numel() else edges


@dataclass(frozen=True)
class InterfaceCandidate:
    protein_tokens: torch.Tensor
    rna_tokens: torch.Tensor
    score: float


def beam_search_interface(protein_logits: torch.Tensor, rna_logits: torch.Tensor,
                          protein_sites: torch.Tensor, rna_sites: torch.Tensor,
                          pair_edge_index: torch.Tensor, j_raw: torch.Tensor,
                          *, beam_size: int = 8, candidates_per_site: int = 4,
                          pair_weight: float = 1.0) -> list[InterfaceCandidate]:
    """Joint combinatorial search over the merged protein/RNA interface block."""
    if beam_size < 1 or candidates_per_site < 1:
        raise ValueError("beam_size and candidates_per_site must be positive")
    p_sites = [int(x) for x in torch.where(protein_sites.bool())[0]]
    r_sites = [int(x) for x in torch.where(rna_sites.bool())[0]]
    queue = [("p", i) for i in p_sites] + [("r", i) for i in r_sites]
    p0 = torch.full((len(protein_logits),), -1, dtype=torch.long, device=protein_logits.device)
    r0 = torch.full((len(rna_logits),), -1, dtype=torch.long, device=rna_logits.device)
    beams: list[tuple[float, torch.Tensor, torch.Tensor]] = [(0.0, p0, r0)]
    edge_lookup = {(int(p), int(r)): e for e, (p, r) in enumerate(pair_edge_index.T.tolist())}
    for side, site in queue:
        logits = protein_logits[site] if side == "p" else rna_logits[site]
        values, tokens = torch.topk(F.log_softmax(logits, -1), min(candidates_per_site, len(logits)))
        expanded = []
        for old_score, pt, rt in beams:
            for unary, token in zip(values.tolist(), tokens.tolist()):
                pn, rn = pt.clone(), rt.clone()
                (pn if side == "p" else rn)[site] = token
                interaction = 0.0
                for (p, r), edge in edge_lookup.items():
                    # Add only factors completed by this assignment.  Previously
                    # completed factors are already included in old_score.
                    if pn[p] >= 0 and rn[r] >= 0 and ((side == "p" and p == site)
                                                     or (side == "r" and r == site)):
                        interaction += float(j_raw[edge, pn[p], rn[r]])
                expanded.append((old_score + float(unary) + pair_weight * interaction, pn, rn))
        beams = sorted(expanded, key=lambda item: item[0], reverse=True)[:beam_size]
    normalizer = max(1, len(queue))
    return [InterfaceCandidate(p, r, score / normalizer) for score, p, r in beams]

