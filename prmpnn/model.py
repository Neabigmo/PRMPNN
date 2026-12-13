from dataclasses import dataclass

import torch
from torch import nn

from .conformers import ConformerLibrary
from .modules import Adapter
from .physics import features, make_fields


@dataclass(frozen=True)
class ModelOptions:
    site_steps: int = 2
    rounds: int = 2
    damping: float = 0.65


class PRMPNN(nn.Module):
    """Bilateral protein-RNA inverse-folding adapter with unified Dueling physics heads."""

    def __init__(self, conformers: ConformerLibrary, options: ModelOptions = ModelOptions()):
        super().__init__()
        self.options = options
        self.adapters = nn.ModuleList([
            Adapter(shift=0.28, logit_cap=2.00, rna=False),
            Adapter(shift=0.16, logit_cap=1.45, rna=True),
        ])
        for name, tensor in vars(conformers).items():
            self.register_buffer(name, tensor)

    @property
    def conformers(self) -> ConformerLibrary:
        return ConformerLibrary(*(
            getattr(self, name)
            for name in ("p_coords", "p_mask", "p_props", "r_coords", "r_mask", "r_props")
        ))

    def fields(self, structure):
        return make_fields(structure, self.conformers)

    def terms(self, fields, side: int, ids: torch.Tensor, h: torch.Tensor,
              logits: torch.Tensor, belief: tuple[torch.Tensor, torch.Tensor], *,
              candidate_only: bool = False):
        field, partner = fields[side], fields[1 - side]
        chunk_size = 16 if side == 1 else 12
        out = []
        for chunk in ids.split(chunk_size):
            if not chunk.numel():
                continue
            data = features(field, partner, belief[side], belief[1 - side], chunk)
            out.append(self.adapters[side](
                data, field.conformer_ok[chunk], h[chunk], logits[chunk],
                belief[side][chunk], field.gate[chunk], field.geometry[chunk],
                field.exposed[chunk], candidate_only=candidate_only,
            ))
        if not out:
            return (None if candidate_only else h.new_zeros((0, h.shape[-1])),
                    logits.new_zeros((0, logits.shape[-1])))
        if candidate_only:
            return None, torch.cat([dl for _, dl in out])
        return tuple(torch.cat(parts) for parts in zip(*out))

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
