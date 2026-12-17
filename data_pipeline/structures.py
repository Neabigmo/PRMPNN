from dataclasses import dataclass
from pathlib import Path

import torch

from prmpnn.chemistry import RNA_SLOTS


@dataclass
class Backbone:
    coords: torch.Tensor
    atom_mask: torch.Tensor
    residue_idx: torch.Tensor
    chain_labels: torch.Tensor
    kind: str

    @property
    def n(self):
        return len(self.coords)

    def to(self, device):
        return Backbone(self.coords.to(device), self.atom_mask.to(device),
                        self.residue_idx.to(device), self.chain_labels.to(device), self.kind)

    def validate(self):
        if self.residue_idx.shape != (self.n,) or self.chain_labels.shape != (self.n,):
            raise ValueError("residue metadata shape mismatch")
        return self

    def as_mapping(self):
        return {"coords": self.coords, "atom_mask": self.atom_mask}


@dataclass
class Structure:
    id: str
    protein: Backbone
    rna: Backbone
    targets: tuple[torch.Tensor, torch.Tensor]
    interface: tuple[torch.Tensor, torch.Tensor]

    def to(self, device):
        return Structure(self.id, self.protein.to(device), self.rna.to(device),
                         tuple(x.to(device) for x in self.targets),
                         tuple(x.to(device) for x in self.interface))


def backbone(raw, kind):
    coords = raw["coords"].float()
    mask = raw["atom_mask"].bool()
    allowed = torch.zeros(16, dtype=torch.bool, device=mask.device)
    allowed[list(range(4) if kind == "protein" else RNA_SLOTS)] = True
    if coords.ndim != 3 or coords.shape[1:] != (16, 3) or mask.shape != coords.shape[:2]:
        raise ValueError(f"unsupported {kind} coordinate schema")
    visible = mask & allowed
    if not torch.isfinite(coords[visible]).all():
        raise ValueError(f"nonfinite {kind} backbone coordinates")
    return Backbone(torch.where(visible[..., None], coords, 0), visible,
                    raw["residue_idx"].long(), raw["chain_labels"].long(), kind)


def from_payload(payload):
    if not payload.get("complete"):
        raise ValueError("incomplete canonical complex")
    sample = payload["sample"]
    labels = payload["labels"]
    return Structure(sample["id"], backbone(sample["protein"], "protein"), backbone(sample["rna"], "rna"),
                     (sample["p_seq"].long().clone(), sample["r_seq"].long().clone()),
                     (labels["protein_interface"].bool().clone(), labels["rna_interface"].bool().clone()))


def read_complex(path: Path):
    structure = from_payload(torch.load(path, map_location="cpu", weights_only=False))
    if Path(path).stem != structure.id:
        raise ValueError("Complex file ID differs from requested ID")
    for chain, target, mask in zip((structure.protein, structure.rna),structure.targets,structure.interface):
        chain.validate()
        if target.shape != (chain.n,) or mask.shape != target.shape:
            raise ValueError("Mismatched residue labels")
    return structure
