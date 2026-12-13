import torch

from prmpnn.chemistry import RNA_SLOTS


def assert_backbone_only(structure):
    for polymer, slots in ((structure.protein, range(4)), (structure.rna, RNA_SLOTS)):
        allowed = torch.zeros(16, dtype=torch.bool, device=polymer.coords.device)
        allowed[list(slots)] = True
        if polymer.atom_mask[..., ~allowed].any() or torch.count_nonzero(polymer.coords[..., ~allowed, :]):
            raise ValueError(f"non-backbone values in model input: {polymer.kind}")


def assert_causal_visibility(task, visible, rank):
    for mask, ranks, seen in zip(task.design, task.ranks, visible):
        if not torch.equal(seen, ~mask | (mask & (ranks < rank))):
            raise ValueError(f"invalid visible tokens at global rank {rank}")
