from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

import torch

from .chemistry import (
    PROTEIN_ALPHABET, RNA_ALPHABET,
    protein_atom_physics, rna_atom_physics,
)
from .frames import protein_backbone_frames, rna_sugar_frames


# Fixed heavy-atom names: an incomplete first observation must not define the library.
SIDECHAIN = {
    "A": "CB", "C": "CB SG", "D": "CB CG OD1 OD2", "E": "CB CG CD OE1 OE2",
    "F": "CB CG CD1 CD2 CE1 CE2 CZ", "G": "", "H": "CB CG ND1 CD2 CE1 NE2",
    "I": "CB CG1 CG2 CD1", "K": "CB CG CD CE NZ", "L": "CB CG CD1 CD2",
    "M": "CB CG SD CE", "N": "CB CG OD1 ND2", "P": "CB CG CD",
    "Q": "CB CG CD OE1 NE2", "R": "CB CG CD NE CZ NH1 NH2", "S": "CB OG",
    "T": "CB OG1 CG2", "V": "CB CG1 CG2", "W": "CB CG CD1 CD2 NE1 CE2 CE3 CZ2 CZ3 CH2",
    "Y": "CB CG CD1 CD2 CE1 CE2 CZ OH",
}
BASE = {
    "A": "N9 C8 N7 C5 C6 N6 N1 C2 N3 C4", "C": "N1 C2 O2 N3 C4 N4 C5 C6",
    "G": "N9 C8 N7 C5 C6 O6 N1 C2 N2 N3 C4", "U": "N1 C2 O2 N3 C4 O4 C5 C6",
}


@dataclass(frozen=True)
class ConformerLibrary:
    """Multi-conformer library carrying 5-channel physics (fq, esp_q, D, A, Ar)."""

    p_coords: torch.Tensor  # [20, M_p, S_p, 3]
    p_mask: torch.Tensor    # [20, S_p] bool
    p_props: torch.Tensor   # [20, S_p, 5] (formal_q, esp_q, donor, acceptor, aromatic)
    r_coords: torch.Tensor  # [4, M_r, S_r, 3]
    r_mask: torch.Tensor    # [4, S_r] bool
    r_props: torch.Tensor   # [4, S_r, 5] (formal_q, esp_q, donor, acceptor, aromatic)

    def to(self, device: torch.device | str) -> "ConformerLibrary":
        return ConformerLibrary(
            self.p_coords.to(device), self.p_mask.to(device), self.p_props.to(device),
            self.r_coords.to(device), self.r_mask.to(device), self.r_props.to(device),
        )


def _select_medoids(local_conformers: list[torch.Tensor], n_medoids: int) -> torch.Tensor:
    stack = torch.stack(local_conformers, dim=0)
    if len(stack) <= n_medoids:
        pad = stack[-1:].expand(n_medoids - len(stack), -1, -1)
        return torch.cat([stack, pad], dim=0)
    flat = stack.reshape(len(stack), -1)
    dist = torch.cdist(flat, flat)
    chosen = [int(dist.mean(dim=1).argmin())]
    for _ in range(1, n_medoids):
        min_d = dist[:, chosen].min(dim=1).values
        chosen.append(int(min_d.argmax()))
    for _ in range(3):
        assign = dist[:, chosen].argmin(dim=1)
        new_chosen = []
        for k in range(n_medoids):
            members = torch.where(assign == k)[0]
            if len(members) == 0:
                new_chosen.append(chosen[k])
            else:
                sub = dist[members][:, members].mean(dim=1)
                new_chosen.append(int(members[sub.argmin()]))
        chosen = new_chosen
    return stack[chosen]


def build_conformer_library(
    fit_payloads: Iterable[dict], m_protein: int = 8, m_rna: int = 3
) -> ConformerLibrary:
    aa_canon = {i: SIDECHAIN[letter].split() for i, letter in enumerate(PROTEIN_ALPHABET)}
    aa_obs: dict[int, list[torch.Tensor]] = defaultdict(list)
    rna_canon = {i: BASE[letter].split() for i, letter in enumerate(RNA_ALPHABET)}
    rna_obs: dict[int, list[torch.Tensor]] = defaultdict(list)

    for pay in fit_payloads:
        p_origin, p_frame, p_ok = protein_backbone_frames(pay["sample"]["protein"])
        for idx, (res, tok) in enumerate(zip(pay["atoms"]["protein"], pay["sample"]["p_seq"].tolist())):
            if not (0 <= tok < 20) or not bool(p_ok[idx]) or len(aa_obs[tok]) >= 400:
                continue
            lut = {nm: torch.as_tensor(xyz, dtype=torch.float32) for nm, xyz in zip(res["names"], res["xyz"])}
            canon = aa_canon[tok]
            if not all(nm in lut and torch.isfinite(lut[nm]).all() for nm in canon):
                continue
            local = (torch.zeros((0, 3)) if len(canon) == 0
                     else (torch.stack([lut[nm] for nm in canon], 0) - p_origin[idx][None, :]) @ p_frame[idx])
            aa_obs[tok].append(local)

        r_origin, r_frame, r_ok = rna_sugar_frames(pay["sample"]["rna"])
        for idx, (res, tok) in enumerate(zip(pay["atoms"]["rna"], pay["sample"]["r_seq"].tolist())):
            if not (0 <= tok < 4) or not bool(r_ok[idx]) or len(rna_obs[tok]) >= 400:
                continue
            lut = {nm: torch.as_tensor(xyz, dtype=torch.float32) for nm, xyz in zip(res["names"], res["xyz"])}
            canon = rna_canon[tok]
            if not all(nm in lut and torch.isfinite(lut[nm]).all() for nm in canon):
                continue
            local = (torch.stack([lut[nm] for nm in canon], 0) - r_origin[idx][None, :]) @ r_frame[idx]
            rna_obs[tok].append(local)

    missing = [letter for alphabet, obs in ((PROTEIN_ALPHABET, aa_obs), (RNA_ALPHABET, rna_obs))
               for i, letter in enumerate(alphabet) if not obs[i]]
    if missing:
        raise ValueError(f"No complete template observations: {missing}")
    max_p = max((len(v) for v in aa_canon.values()), default=1)
    p_coords = torch.zeros((20, m_protein, max_p, 3))
    p_mask = torch.zeros((20, max_p), dtype=torch.bool)
    p_props = torch.zeros((20, max_p, 5))
    for tok in range(20):
        letter = PROTEIN_ALPHABET[tok]
        canon = aa_canon.get(tok, [])
        if len(canon) > 0 and aa_obs[tok]:
            p_coords[tok, :, :len(canon)] = _select_medoids(aa_obs[tok], m_protein)
            p_mask[tok, :len(canon)] = True
            for i, nm in enumerate(canon):
                p_props[tok, i] = torch.tensor(protein_atom_physics(letter, nm))

    max_r = max((len(v) for v in rna_canon.values()), default=1)
    r_coords = torch.zeros((4, m_rna, max_r, 3))
    r_mask = torch.zeros((4, max_r), dtype=torch.bool)
    r_props = torch.zeros((4, max_r, 5))
    for tok in range(4):
        letter = RNA_ALPHABET[tok]
        canon = rna_canon.get(tok, [])
        if len(canon) > 0 and rna_obs[tok]:
            r_coords[tok, :, :len(canon)] = _select_medoids(rna_obs[tok], m_rna)
            r_mask[tok, :len(canon)] = True
            for i, nm in enumerate(canon):
                r_props[tok, i] = torch.tensor(rna_atom_physics(letter, nm))

    return ConformerLibrary(p_coords, p_mask, p_props, r_coords, r_mask, r_props)


