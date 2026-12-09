"""Adapted candidate-neighbor contraction from PottsMPNN etab_utils.py.
MIT Copyright (c) 2022 Justas Dauparas; (c) 2026 Foster Birnbaum, Amy E. Keating.
Upstream: positional_potts_energy. Adaptations: rectangular alphabets,
edge-only representation, no diagonal/self table, no B=1 assumption, no
in-place mutation. This function is used by PRIF's exact local conditionals.
"""
import torch


def neighbor_candidate_values(pair_tables: torch.Tensor, neighbor_tokens: torch.Tensor) -> torch.Tensor:
    """[E,A,B] x [E] -> [E,A], without summing over distinct target nodes."""
    if pair_tables.ndim != 3 or neighbor_tokens.shape != pair_tables.shape[:1]:
        raise ValueError('Expected [E,A,B] tables and [E] neighbor tokens')
    indices = neighbor_tokens[:, None, None].expand(-1, pair_tables.shape[1], 1)
    return torch.gather(pair_tables, -1, indices).squeeze(-1)
