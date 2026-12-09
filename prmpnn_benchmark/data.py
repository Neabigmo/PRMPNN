from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import torch


@dataclass
class BackboneRecord:
    coords: torch.Tensor
    atom_mask: torch.Tensor
    residue_idx: torch.Tensor
    chain_labels: torch.Tensor
    kind: str

    def validate(self) -> "BackboneRecord":
        n = len(self.coords)
        if self.kind not in {"protein", "rna"}:
            raise ValueError("invalid polymer kind")
        if self.coords.shape != (n, 16, 3) or self.atom_mask.shape != (n, 16):
            raise ValueError("expected [N,16,3] coordinates and [N,16] mask")
        if self.residue_idx.shape != (n,) or self.chain_labels.shape != (n,):
            raise ValueError("residue metadata shape mismatch")
        if self.atom_mask.dtype != torch.bool:
            raise ValueError("atom_mask must be boolean")
        if not torch.isfinite(self.coords[self.atom_mask]).all():
            raise ValueError("non-finite observed coordinate")
        self.coords = torch.where(self.atom_mask[..., None], self.coords,
                                  torch.zeros_like(self.coords))
        return self

    @property
    def n(self) -> int:
        return len(self.coords)

    def to(self, device: torch.device | str) -> "BackboneRecord":
        return BackboneRecord(self.coords.to(device), self.atom_mask.to(device),
                              self.residue_idx.to(device), self.chain_labels.to(device), self.kind)


def load_payload(path: str | Path) -> dict:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or not payload.get("complete", False):
        raise ValueError(f"incomplete or invalid canonical payload: {path}")
    sample = payload.get("sample")
    if not isinstance(sample, dict):
        raise ValueError("payload lacks sample dictionary")
    required = {"id", "p_seq", "r_seq", "protein", "rna"}
    if not required.issubset(sample):
        raise ValueError(f"payload sample lacks {sorted(required - set(sample))}")
    return payload


def backbone_from_payload(payload: Mapping, side: str) -> BackboneRecord:
    if side not in {"protein", "rna"}:
        raise ValueError("side must be protein or rna")
    raw = payload["sample"][side]
    return BackboneRecord(coords=raw["coords"].float(), atom_mask=raw["atom_mask"].bool(),
                          residue_idx=raw["residue_idx"].long(),
                          chain_labels=raw["chain_labels"].long(), kind=side).validate()


def payload_paths(dataset_root: str | Path, split: str) -> list[Path]:
    if split not in {"train", "val", "test"}:
        raise ValueError("invalid split")
    paths = sorted((Path(dataset_root) / split).glob("*.pt"))
    if not paths:
        raise FileNotFoundError(f"no payloads for split {split}")
    return paths

