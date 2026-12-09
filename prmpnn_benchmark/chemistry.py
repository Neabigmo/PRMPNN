"""Identity-independent candidate chemistry used by PRMPNN-v3.

The descriptors describe *candidate types*, never the native identity at a
design site.  They are intentionally small and deterministic so they can be
audited independently from the structural featurizer.
"""
from __future__ import annotations

import torch


# charge, donor, acceptor, aromatic, hydrophobic, volume, polar, flexible.
# Keep descriptors keyed by residue name and materialize them in the exact
# vocabulary order used by the frozen ProteinMPNN wrapper.  A positional
# literal previously drifted to a different alphabet and silently assigned,
# for example, glycine chemistry to phenylalanine.
PROTEIN_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
_AA_BY_NAME = {
    "A": [0,0,0,0,1,0.31,0,1], "C": [0,1,0,0,0,0.55,1,1],
    "D": [-1,0,1,0,0,0.54,1,1], "E": [-1,0,1,0,0,0.62,1,1],
    "F": [0,0,0,1,1,0.89,0,0], "G": [0,0,0,0,0,0.05,0,1],
    "H": [0,1,1,1,0,0.78,1,0], "I": [0,0,0,0,1,0.66,0,1],
    "K": [1,1,0,0,0,0.82,1,1], "L": [0,0,0,0,1,0.66,0,1],
    "M": [0,0,0,0,1,0.70,0,1], "N": [0,1,1,0,0,0.48,1,1],
    "P": [0,0,0,0,1,0.42,0,0], "Q": [0,1,1,0,0,0.68,1,1],
    "R": [1,1,0,0,0,0.76,1,1], "S": [0,1,1,0,0,0.38,1,1],
    "T": [0,1,1,0,0,0.51,1,1], "V": [0,0,0,0,1,0.52,0,1],
    "W": [0,1,1,1,1,1.00,0,0], "Y": [0,1,1,1,0,0.91,1,0],
}
_AA = torch.tensor([_AA_BY_NAME[name] for name in PROTEIN_ALPHABET],
                   dtype=torch.float32)

# donor, acceptor, purine, pyrimidine, aromatic, volume, amino, keto
_RNA = torch.tensor([
    [1,1,1,0,1,1.00,1,0],  # A
    [1,1,0,1,1,0.78,1,1],  # C
    [1,1,1,0,1,1.00,1,1],  # G
    [1,1,0,1,1,0.78,0,1],  # U
], dtype=torch.float32)


def candidate_chemistry(kind: str, *, device: torch.device | str | None = None,
                        dtype: torch.dtype | None = None) -> torch.Tensor:
    """Return canonical candidate descriptors for protein or RNA vocabularies."""
    if kind == "protein":
        table = _AA
    elif kind == "rna":
        table = _RNA
    else:
        raise ValueError(f"unsupported polymer kind: {kind}")
    return table.to(device=device, dtype=dtype or table.dtype).clone()

