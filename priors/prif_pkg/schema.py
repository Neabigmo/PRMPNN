"""Explicit vocabularies and sequence-free geometry boundary."""
from __future__ import annotations
from dataclasses import dataclass
import torch
from .runtime import tensor_digest, digest

AA = 'ACDEFGHIKLMNPQRSTVWY'
RNA = 'ACGU'
ATOMS = ('N','CA','C','O','OP1','OP2','P',"O5'","C5'","C4'","O4'","C3'","O3'","C2'","O2'","C1'")
ATOM_INDEX = {a:i for i,a in enumerate(ATOMS)}


def encode_sequence(sequence: str, alphabet: str) -> torch.Tensor:
    bad = sorted(set(sequence)-set(alphabet))
    if bad:
        raise ValueError(f'Unsupported sequence letters {bad}; expected {alphabet}. No implicit remapping.')
    return torch.tensor([alphabet.index(a) for a in sequence], dtype=torch.long)


def decode_sequence(tokens: torch.Tensor, alphabet: str) -> str:
    return ''.join(alphabet[int(i)] for i in tokens.detach().cpu())


@dataclass
class Backbone:
    coords: torch.Tensor      # [N,16,3]; masked coordinates are sanitized to zero
    atom_mask: torch.Tensor   # [N,16]
    residue_idx: torch.Tensor # [N], insertion/gap handling established by parser
    chain_labels: torch.Tensor
    kind: str

    def validate(self):
        n = self.coords.shape[0]
        if self.kind not in ('protein', 'rna') or n < 1:
            raise ValueError('Each molecule must contain at least one residue and have a known kind')
        if self.coords.shape != (n,len(ATOMS),3) or self.atom_mask.shape != (n,len(ATOMS)):
            raise ValueError('Expected coordinates [N,16,3] and atom mask [N,16]')
        if self.residue_idx.shape != (n,) or self.chain_labels.shape != (n,):
            raise ValueError('Residue/chain metadata must have N elements')
        if self.atom_mask.dtype != torch.bool:
            raise ValueError('atom_mask must be bool')
        if not torch.isfinite(self.coords[self.atom_mask]).all():
            raise ValueError('Non-finite observed atom coordinates')
        # C2' is useful for the RNA frame and virtual base anchor but is not
        # mandatory: V3 masks those derived features when it is absent.
        required = [0,1,2,3] if self.kind == 'protein' else [9,10,15]
        if not self.atom_mask[:, required].all():
            raise ValueError(f'{self.kind}: missing mandatory backbone/frame atoms; record is not silently removed')
        self.coords = torch.where(self.atom_mask.unsqueeze(-1), self.coords, torch.zeros_like(self.coords))
        return self

    @property
    def n(self):
        return self.coords.shape[0]

    def to(self, device):
        return Backbone(self.coords.to(device), self.atom_mask.to(device),
                        self.residue_idx.to(device), self.chain_labels.to(device), self.kind)

    def fingerprint(self):
        return digest({'kind': self.kind, 'coords': tensor_digest(self.coords),
                       'mask': tensor_digest(self.atom_mask), 'indices': tensor_digest(self.residue_idx),
                       'chains': tensor_digest(self.chain_labels)})

    def state(self):
        return {k:getattr(self,k) for k in ('coords','atom_mask','residue_idx','chain_labels','kind')}


@dataclass
class Complex:
    id: str
    protein: Backbone
    rna: Backbone
    p_seq: torch.Tensor
    r_seq: torch.Tensor
    metadata: dict

    def validate(self):
        self.protein.validate()
        self.rna.validate()
        for seq, n, alphabet in [(self.p_seq,self.protein.n,AA),(self.r_seq,self.rna.n,RNA)]:
            if seq.shape != (n,) or seq.dtype != torch.long or (seq < 0).any() or (seq >= len(alphabet)).any():
                raise ValueError('Canonical sequence tensor does not align to its backbone')
        return self

    def state(self):
        return {'id':self.id, 'protein':self.protein.state(), 'rna':self.rna.state(),
                'p_seq':self.p_seq, 'r_seq':self.r_seq, 'metadata':self.metadata}

    @classmethod
    def from_state(cls, state):
        return cls(state['id'], Backbone(**state['protein']), Backbone(**state['rna']),
                   state['p_seq'],state['r_seq'],state['metadata']).validate()
