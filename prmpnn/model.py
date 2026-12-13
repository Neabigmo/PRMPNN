from dataclasses import dataclass

import torch
from torch import nn

from .conformers import ConformerLibrary
from .modules import Adapter
from .physics import features, make_fields


@dataclass(frozen=True)
class ModelOptions:
    shared: bool = True
    site_steps: int = 1
    rounds: int = 0
    refine_sweeps: int = 0
    damping: float = .65


class PRMPNN(nn.Module):
    def __init__(self, conformers, options=ModelOptions()):
        super().__init__()
        self.options = options
        self.adapters = nn.ModuleList([Adapter(options.shared), Adapter(options.shared, shift=.16, logit_cap=1.45, rna=True)])
        for name, tensor in vars(conformers).items():
            self.register_buffer(name, tensor)

    @property
    def conformers(self):
        return ConformerLibrary(*(getattr(self, name) for name in ("p_coords", "p_mask", "p_props", "r_coords", "r_mask", "r_props")))

    def fields(self, structure):
        return make_fields(structure, self.conformers)

    def terms(self, fields, side, ids, h, logits, belief, *, candidate_only=False):
        field, partner = fields[side], fields[1 - side]
        # Limit the dense interaction tensor before pruning. Protein and RNA
        # have different template counts and atom counts.
        chunk_size = 16 if side == 1 else 12
        out = []
        for chunk in ids.split(chunk_size):
            if not chunk.numel():
                continue
            data = features(field,partner,belief[side],belief[1-side],chunk)
            out.append(self.adapters[side](data,field.conformer_ok[chunk],h[chunk],logits[chunk],
                                           belief[side][chunk],field.gate[chunk],field.geometry[chunk],
                                           field.exposed[chunk],candidate_only=candidate_only))
        if not out:
            return None if candidate_only else h.new_zeros((0,h.shape[-1])), logits.new_zeros((0,logits.shape[-1]))
        if candidate_only:
            return None, torch.cat([dl for _,dl in out])
        return tuple(torch.cat(parts) for parts in zip(*out))

    def parameter_count(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
