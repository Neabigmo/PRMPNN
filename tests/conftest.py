from __future__ import annotations

import torch
import pytest


ATOM_COUNT = 16


def _polymer(n: int, offset: float, kind: str) -> dict:
    coords = torch.zeros(n, ATOM_COUNT, 3, dtype=torch.float32)
    mask = torch.zeros(n, ATOM_COUNT, dtype=torch.bool)
    for i in range(n):
        x = offset + 3.0 * i
        if kind == "protein":
            atoms = {0: (x - 1.0, 0.1, 0.0), 1: (x, 0.0, 0.0),
                     2: (x + 1.0, 0.2, 0.0), 3: (x + 1.4, 0.5, 0.0)}
        else:
            atoms = {6: (x - 1.0, 4.0, 0.0), 9: (x + 0.7, 4.0, 0.2),
                     10: (x + 0.5, 4.7, 0.0), 13: (x + 0.2, 3.5, 0.3),
                     15: (x, 4.0, 0.0)}
        for idx, xyz in atoms.items():
            coords[i, idx] = torch.tensor(xyz)
            mask[i, idx] = True
    return {
        "coords": coords,
        "atom_mask": mask,
        "residue_idx": torch.arange(n),
        "chain_labels": torch.zeros(n, dtype=torch.long),
    }


@pytest.fixture
def synthetic_complex() -> tuple[dict, dict]:
    return _polymer(4, 0.0, "protein"), _polymer(3, 0.5, "rna")

