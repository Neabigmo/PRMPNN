from __future__ import annotations

from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from .geometry import CrossGraph


class DirectDualPrior(nn.Module):
    def forward(self, protein_prior_logits: torch.Tensor, rna_prior_logits: torch.Tensor,
                **_: Any) -> dict[str, torch.Tensor]:
        return {"protein_logits": protein_prior_logits, "rna_logits": rna_prior_logits,
                "protein_delta": torch.zeros_like(protein_prior_logits),
                "rna_delta": torch.zeros_like(rna_prior_logits)}


class _Direction(nn.Module):
    def __init__(self, target_dim: int, partner_dim: int, partner_vocab: int,
                 output_vocab: int, edge_dim: int, adapter_dim: int,
                 gate_uses_message: bool = False, gate_init_bias: float = -4.0) -> None:
        super().__init__()
        self.partner_vocab = partner_vocab
        self.target = nn.Linear(target_dim, adapter_dim)
        self.partner = nn.Linear(partner_dim, adapter_dim)
        self.global_partner = nn.Linear(partner_dim, adapter_dim)
        self.global_adapter = nn.Sequential(
            nn.Linear(target_dim + partner_dim + partner_vocab + 1, adapter_dim), nn.GELU())
        self.global_output = nn.Linear(adapter_dim, output_vocab)
        # The sparse graph path is an enhancement to the global prior path,
        # not a second randomly competing output head.  Starting this map at
        # zero keeps the initial function equal to the MLP-like global branch;
        # once the global output head has learned a signal, gradients can
        # progressively activate graph information through this residual.
        self.graph_residual = nn.Linear(adapter_dim, adapter_dim)
        self.token = nn.Embedding(partner_vocab + 1, adapter_dim // 2)
        self.edge = nn.Sequential(nn.Linear(edge_dim, adapter_dim), nn.GELU())
        self.message = nn.Sequential(
            nn.Linear(adapter_dim * 3 + adapter_dim // 2 + 1, adapter_dim), nn.GELU(),
            nn.Linear(adapter_dim, adapter_dim), nn.GELU())
        self.update = nn.Sequential(nn.Linear(adapter_dim * 3, adapter_dim), nn.GELU())
        self.gate_uses_message = gate_uses_message
        self.gate = nn.Linear(adapter_dim * (3 if gate_uses_message else 2), 1)
        nn.init.zeros_(self.global_output.weight)
        nn.init.zeros_(self.global_output.bias)
        nn.init.zeros_(self.graph_residual.weight)
        nn.init.zeros_(self.graph_residual.bias)
        nn.init.constant_(self.gate.bias, gate_init_bias)

    def forward(self, target_decode: torch.Tensor, partner_struct: torch.Tensor,
                partner_tokens: torch.Tensor, partner_visible: torch.Tensor,
                target_rank: torch.Tensor, partner_rank: torch.Tensor,
                edge_index: torch.Tensor, edge_features: torch.Tensor,
                has_edge: torch.Tensor) -> torch.Tensor:
        target_state = self.target(target_decode)
        aggregate = target_state.new_zeros((len(target_state), self.message[-2].out_features))
        count = target_state.new_zeros((len(target_state), 1))
        if edge_index.numel():
            ti, pi = edge_index
            # ``partner_visible`` contains only fixed tokens. A decoded partner
            # token becomes visible only when its global decode rank is strictly
            # earlier than the target rank; future/native tokens stay hidden.
            visible = partner_visible[pi].bool()
            partner_rank_at_edge = partner_rank[pi].long()
            visible = visible | ((partner_rank_at_edge >= 0)
                                 & (partner_rank_at_edge < target_rank[ti].long()))
            safe_tokens = torch.where(visible, partner_tokens[pi],
                                      torch.full_like(partner_tokens[pi], self.partner_vocab))
            message = self.message(torch.cat([
                target_state[ti], self.partner(partner_struct[pi]), self.edge(edge_features),
                self.token(safe_tokens), visible[:, None].to(target_state.dtype)], dim=-1))
            aggregate.index_add_(0, ti, message)
            count.index_add_(0, ti, torch.ones((len(ti), 1), device=count.device, dtype=count.dtype))
        aggregate = aggregate / count.clamp_min(1.0)
        global_partner = self.global_partner(partner_struct.mean(0, keepdim=True))
        global_partner = global_partner.expand(len(target_state), -1)
        updated = self.update(torch.cat([target_state, aggregate, global_partner], dim=-1))
        gate_input = (torch.cat([target_state, aggregate, global_partner], dim=-1)
                      if self.gate_uses_message else torch.cat([target_state, global_partner], dim=-1))
        graph_context = updated * torch.sigmoid(self.gate(gate_input))
        global_visible = partner_visible.bool()[None] | ((partner_rank[None] >= 0)
                                                         & (partner_rank[None] < target_rank[:, None]))
        global_safe = torch.where(global_visible, partner_tokens[None],
                                  torch.full_like(partner_tokens[None], self.partner_vocab))
        global_composition = torch.nn.functional.one_hot(
            global_safe, self.partner_vocab + 1).float().mean(1)
        global_input = torch.cat([target_decode, partner_struct.mean(0, keepdim=True).expand(
            len(target_state), -1), global_composition], dim=-1)
        global_hidden = self.global_adapter(global_input)
        global_hidden = global_hidden + self.graph_residual(graph_context)
        delta = self.global_output(global_hidden)
        # Residues without a local edge still receive global, identity-neutral
        # partner structure context; do not hard-zero their corrections.
        return delta


class SparseBidirectionalAdapter(nn.Module):
    def __init__(self, protein_hidden_dim: int, rna_hidden_dim: int, edge_dim: int,
                 adapter_dim: int = 128, gate_uses_message: bool = False,
                 gate_init_bias: float = -4.0) -> None:
        super().__init__()
        if adapter_dim < 4 or adapter_dim % 2:
            raise ValueError("adapter_dim must be even and >= 4")
        self.protein_direction = _Direction(protein_hidden_dim, rna_hidden_dim, 4, 20,
                                            edge_dim, adapter_dim, gate_uses_message,
                                            gate_init_bias)
        self.rna_direction = _Direction(rna_hidden_dim, protein_hidden_dim, 20, 4,
                                        edge_dim, adapter_dim, gate_uses_message,
                                        gate_init_bias)

    def forward(self, protein_prior_logits: torch.Tensor, rna_prior_logits: torch.Tensor,
                protein_decode: torch.Tensor, rna_decode: torch.Tensor,
                protein_struct: torch.Tensor, rna_struct: torch.Tensor,
                protein_tokens: torch.Tensor, rna_tokens: torch.Tensor,
                protein_visible: torch.Tensor, rna_visible: torch.Tensor,
                protein_rank: torch.Tensor, rna_rank: torch.Tensor,
                graph: CrossGraph) -> dict[str, torch.Tensor]:
        graph = graph.to(protein_prior_logits.device)
        edge = graph.edge_index
        p_delta = self.protein_direction(
            protein_decode, rna_struct, rna_tokens, rna_visible,
            protein_rank, rna_rank,
            edge, graph.edge_features, graph.p_has_edge)
        r_delta = self.rna_direction(
            rna_decode, protein_struct, protein_tokens, protein_visible,
            rna_rank, protein_rank,
            edge[[1, 0]], graph.edge_features, graph.r_has_edge)
        return {"protein_logits": protein_prior_logits + p_delta,
                "rna_logits": rna_prior_logits + r_delta,
                "protein_delta": p_delta, "rna_delta": r_delta}


def _double_center_pair(matrix: torch.Tensor) -> torch.Tensor:
    """Remove unary row/column effects from an explicit 20x4 pair factor."""
    return (matrix - matrix.mean(-1, keepdim=True) - matrix.mean(-2, keepdim=True)
            + matrix.mean((-2, -1), keepdim=True))


class PairwiseDualPriorAdapter(nn.Module):
    """Sparse dual-prior adapter with an explicit amino-acid/base factor.

    Every cross edge produces a centered ``J_ij(a, b)`` table.  A fixed or
    already decoded partner contributes a one-hot distribution; a hidden
    partner contributes its detached single-side prior distribution.  This
    is the missing probability-transfer path in the v1 adapter.
    """

    def __init__(self, protein_hidden_dim: int, rna_hidden_dim: int, edge_dim: int,
                 adapter_dim: int = 128, candidate_dim: int = 8,
                 radius: float = 12.0, hidden_partner_mode: str = "soft_prior",
                 pair_factor_mode: str = "low_rank") -> None:
        super().__init__()
        if adapter_dim < 4 or candidate_dim < 1 or radius <= 0:
            raise ValueError("invalid pairwise adapter dimensions/radius")
        if hidden_partner_mode not in {"soft_prior", "uniform"}:
            raise ValueError("hidden_partner_mode must be soft_prior or uniform")
        if pair_factor_mode not in {"low_rank", "full_rank"}:
            raise ValueError("pair_factor_mode must be low_rank or full_rank")
        self.radius = float(radius)
        self.hidden_partner_mode = hidden_partner_mode
        self.pair_factor_mode = pair_factor_mode
        self.edge_encoder = nn.Sequential(
            nn.Linear(protein_hidden_dim + rna_hidden_dim + edge_dim, adapter_dim),
            nn.GELU(), nn.LayerNorm(adapter_dim),
            nn.Linear(adapter_dim, adapter_dim), nn.GELU())
        self.contact_head = nn.Linear(adapter_dim, 1)
        self.protein_candidates = nn.Parameter(torch.randn(20, candidate_dim) * 0.1)
        self.rna_candidates = nn.Parameter(torch.randn(4, candidate_dim) * 0.1)
        if pair_factor_mode == "low_rank":
            self.pair_coeff = nn.Linear(adapter_dim, candidate_dim * candidate_dim)
            self.pair_head = None
        else:
            # Direct 20x4 factors remove the multiplicative scale bottleneck of
            # candidate_a^T C(e) candidate_b.  Zero initialization preserves
            # exact prior identity, while gradients reach every pair entry at
            # step 1 instead of first passing through two small candidate maps.
            self.pair_coeff = None
            self.pair_head = nn.Linear(adapter_dim, 20 * 4)
        # Exact prior identity at initialization while retaining non-zero
        # candidate embeddings, so the pair branch receives gradients at step 1.
        if self.pair_coeff is not None:
            nn.init.zeros_(self.pair_coeff.weight)
            nn.init.zeros_(self.pair_coeff.bias)
        else:
            nn.init.zeros_(self.pair_head.weight)
            nn.init.zeros_(self.pair_head.bias)
        nn.init.zeros_(self.contact_head.weight)
        nn.init.zeros_(self.contact_head.bias)

    @staticmethod
    def _aggregate(messages: torch.Tensor, indices: torch.Tensor, n: int) -> torch.Tensor:
        output = messages.new_zeros((n, messages.shape[-1]))
        if len(indices):
            output.index_add_(0, indices, messages)
        return output

    def _partner_distribution(self, prior_logits: torch.Tensor, tokens: torch.Tensor,
                              fixed_visible: torch.Tensor, partner_rank: torch.Tensor,
                              target_rank: torch.Tensor, partner_index: torch.Tensor,
                              target_index: torch.Tensor, vocab: int) -> torch.Tensor:
        visible = fixed_visible[partner_index].bool()
        rank = partner_rank[partner_index].long()
        visible = visible | ((rank >= 0) & (rank < target_rank[target_index].long()))
        hard = F.one_hot(tokens[partner_index].long(), vocab).to(prior_logits.dtype)
        if self.hidden_partner_mode == "soft_prior":
            hidden = F.softmax(prior_logits[partner_index].detach(), dim=-1)
        else:
            hidden = torch.full_like(hard, 1.0 / vocab)
        return torch.where(visible[:, None], hard, hidden)

    def forward(self, protein_prior_logits: torch.Tensor, rna_prior_logits: torch.Tensor,
                protein_decode: torch.Tensor, rna_decode: torch.Tensor,
                protein_struct: torch.Tensor, rna_struct: torch.Tensor,
                protein_tokens: torch.Tensor, rna_tokens: torch.Tensor,
                protein_visible: torch.Tensor, rna_visible: torch.Tensor,
                protein_rank: torch.Tensor, rna_rank: torch.Tensor,
                graph: CrossGraph) -> dict[str, torch.Tensor]:
        del protein_struct, rna_struct  # decoder states carry the candidate-conditioned context
        graph = graph.to(protein_prior_logits.device)
        edge_index = graph.edge_index
        if not edge_index.numel():
            empty_pair = protein_prior_logits.new_zeros((0, 20, 4))
            return {"protein_logits": protein_prior_logits,
                    "rna_logits": rna_prior_logits,
                    "protein_delta": torch.zeros_like(protein_prior_logits),
                    "rna_delta": torch.zeros_like(rna_prior_logits),
                    "pair_logits": empty_pair, "pair_edge_index": edge_index,
                    "contact_logits": protein_prior_logits.new_zeros(0),
                    "protein_partner_distribution": protein_prior_logits.new_zeros((0, 20)),
                    "rna_partner_distribution": rna_prior_logits.new_zeros((0, 4))}
        pi, ri = edge_index
        encoded = self.edge_encoder(torch.cat(
            [protein_decode[pi], rna_decode[ri], graph.edge_features], dim=-1))
        cutoff = (1.0 - (graph.distances / self.radius).clamp(0, 1).square()).square()
        contact_logits = self.contact_head(encoded).squeeze(-1)
        p_degree = torch.bincount(pi, minlength=len(protein_prior_logits)).float().clamp_min(1)
        r_degree = torch.bincount(ri, minlength=len(rna_prior_logits)).float().clamp_min(1)
        degree_scale = (p_degree[pi] * r_degree[ri]).sqrt()
        weight = torch.sigmoid(contact_logits) * cutoff / degree_scale
        if self.pair_factor_mode == "full_rank":
            pair = self.pair_head(encoded).reshape(-1, 20, 4)
        else:
            coeff = self.pair_coeff(encoded).reshape(
                -1, self.protein_candidates.shape[1], self.rna_candidates.shape[1])
            pair = torch.einsum("ad,edk,bk->eab", self.protein_candidates, coeff,
                                self.rna_candidates)
        pair = _double_center_pair(pair) * weight[:, None, None]

        r_distribution = self._partner_distribution(
            rna_prior_logits, rna_tokens, rna_visible, rna_rank,
            protein_rank, ri, pi, 4)
        p_distribution = self._partner_distribution(
            protein_prior_logits, protein_tokens, protein_visible, protein_rank,
            rna_rank, pi, ri, 20)
        p_messages = torch.einsum("eab,eb->ea", pair, r_distribution)
        r_messages = torch.einsum("eab,ea->eb", pair, p_distribution)
        p_delta = self._aggregate(p_messages, pi, len(protein_prior_logits))
        r_delta = self._aggregate(r_messages, ri, len(rna_prior_logits))
        return {"protein_logits": protein_prior_logits + p_delta,
                "rna_logits": rna_prior_logits + r_delta,
                "protein_delta": p_delta, "rna_delta": r_delta,
                "pair_logits": pair, "pair_edge_index": edge_index,
                "contact_logits": contact_logits,
                "protein_partner_distribution": p_distribution,
                "rna_partner_distribution": r_distribution}


class MLPBaseline(nn.Module):
    """No-edge baseline with the same causally visible partner information.

    Partner structure is globally pooled.  Partner sequence is represented by
    a target-specific mean one-hot composition with an extra hidden-token bin;
    therefore future partner identities remain unavailable while the baseline
    still receives the information allowed by each benchmark condition.
    """
    def __init__(self, protein_hidden_dim: int, rna_hidden_dim: int,
                 adapter_dim: int = 128) -> None:
        super().__init__()
        self.p = nn.Sequential(nn.Linear(protein_hidden_dim + rna_hidden_dim + 5, adapter_dim),
                               nn.GELU(), nn.Linear(adapter_dim, 20))
        self.r = nn.Sequential(nn.Linear(rna_hidden_dim + protein_hidden_dim + 21, adapter_dim),
                               nn.GELU(), nn.Linear(adapter_dim, 4))
        nn.init.zeros_(self.p[-1].weight); nn.init.zeros_(self.p[-1].bias)
        nn.init.zeros_(self.r[-1].weight); nn.init.zeros_(self.r[-1].bias)

    def forward(self, protein_prior_logits: torch.Tensor, rna_prior_logits: torch.Tensor,
                protein_decode: torch.Tensor, rna_decode: torch.Tensor,
                protein_struct: torch.Tensor, rna_struct: torch.Tensor,
                protein_tokens: torch.Tensor, rna_tokens: torch.Tensor,
                protein_visible: torch.Tensor, rna_visible: torch.Tensor,
                protein_rank: torch.Tensor, rna_rank: torch.Tensor, **_: Any) -> dict[str, torch.Tensor]:
        def composition(target_rank, partner_rank, fixed, tokens, vocab):
            visible = fixed[None].bool() | ((partner_rank[None] >= 0)
                                            & (partner_rank[None] < target_rank[:, None]))
            safe = torch.where(visible, tokens[None], torch.full_like(tokens[None], vocab))
            return torch.nn.functional.one_hot(safe, vocab + 1).float().mean(1)

        p_partner = rna_struct.mean(0, keepdim=True).expand(len(protein_decode), -1)
        r_partner = protein_struct.mean(0, keepdim=True).expand(len(rna_decode), -1)
        p_comp = composition(protein_rank, rna_rank, rna_visible, rna_tokens, 4)
        r_comp = composition(rna_rank, protein_rank, protein_visible, protein_tokens, 20)
        pd = self.p(torch.cat([protein_decode, p_partner, p_comp], -1))
        rd = self.r(torch.cat([rna_decode, r_partner, r_comp], -1))
        return {"protein_logits": protein_prior_logits + pd, "rna_logits": rna_prior_logits + rd,
                "protein_delta": pd, "rna_delta": rd}

