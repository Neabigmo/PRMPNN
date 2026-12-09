from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping

import torch

from .chemistry import candidate_chemistry, PROTEIN_ALPHABET


ATOM_INDEX = {name: i for i, name in enumerate(
    ("N", "CA", "C", "O", "OP1", "OP2", "P", "O5'", "C5'", "C4'",
     "O4'", "C3'", "O3'", "C2'", "O2'", "C1'"))}
RBF_BINS = 16
FULL_RBF_BINS = 8
FULL_ATOM_GROUPS = 4
SAFE_FEATURE_DIM = 4 * RBF_BINS + 3 + 3 + 9 + 6 + 1
FULL_FEATURE_DIM = 2 * FULL_ATOM_GROUPS * (FULL_RBF_BINS + 1)
FEATURE_DIM = SAFE_FEATURE_DIM + FULL_FEATURE_DIM
CANDIDATE_GEOMETRY_DIM = 6
# v2: the amin-compressed single nearest scalar destroyed cross-candidate
# discriminability (82% of rows could not separate the 20 amino acids).
# The 4x4 typed pseudo-atom distance matrix is now exposed directly:
# 16 typed distances x 3 radial bumps + nearest + valid = 50 channels.
PAIR_CANDIDATE_GEOMETRY_DIM = 50


@dataclass(frozen=True)
class CrossGraph:
    edge_index: torch.Tensor
    edge_features: torch.Tensor
    distances: torch.Tensor
    p_has_edge: torch.Tensor
    r_has_edge: torch.Tensor
    n_protein: int
    n_rna: int
    feature_dim: int = FEATURE_DIM
    # Deterministic identity-neutral candidate contact probes.  Shapes are
    # [edge, protein_vocab, CANDIDATE_GEOMETRY_DIM] and
    # [edge, rna_vocab, CANDIDATE_GEOMETRY_DIM].
    protein_candidate_geometry: torch.Tensor | None = None
    rna_candidate_geometry: torch.Tensor | None = None
    pair_candidate_geometry: torch.Tensor | None = None

    def subset(self, keep: torch.Tensor) -> "CrossGraph":
        keep = keep.bool()
        edge_index = self.edge_index[:, keep]
        p_has = torch.zeros(self.n_protein, dtype=torch.bool, device=edge_index.device)
        r_has = torch.zeros(self.n_rna, dtype=torch.bool, device=edge_index.device)
        if edge_index.numel():
            p_has[edge_index[0]] = True
            r_has[edge_index[1]] = True
        return replace(self, edge_index=edge_index,
                       edge_features=self.edge_features[keep], distances=self.distances[keep],
                       p_has_edge=p_has, r_has_edge=r_has,
                       protein_candidate_geometry=(
                           None if self.protein_candidate_geometry is None else
                           self.protein_candidate_geometry[keep]),
                       rna_candidate_geometry=(
                           None if self.rna_candidate_geometry is None else
                           self.rna_candidate_geometry[keep]),
                       pair_candidate_geometry=(
                           None if self.pair_candidate_geometry is None else
                           self.pair_candidate_geometry[keep]))

    def to(self, device: torch.device | str) -> "CrossGraph":
        return replace(self, edge_index=self.edge_index.to(device),
                       edge_features=self.edge_features.to(device),
                       distances=self.distances.to(device),
                       p_has_edge=self.p_has_edge.to(device), r_has_edge=self.r_has_edge.to(device),
                       protein_candidate_geometry=(
                           None if self.protein_candidate_geometry is None else
                           self.protein_candidate_geometry.to(device)),
                       rna_candidate_geometry=(
                           None if self.rna_candidate_geometry is None else
                           self.rna_candidate_geometry.to(device)),
                       pair_candidate_geometry=(
                           None if self.pair_candidate_geometry is None else
                           self.pair_candidate_geometry.to(device)))


def rigid_transform(polymer: Mapping[str, torch.Tensor], rotation: torch.Tensor,
                    translation: torch.Tensor) -> dict:
    out = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in polymer.items()}
    out["coords"] = polymer["coords"] @ rotation.T + translation
    return out


def _normalize(vector: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    norm = torch.linalg.vector_norm(vector, dim=-1, keepdim=True)
    valid = norm.squeeze(-1) > 1e-7
    return torch.where(valid.unsqueeze(-1), vector / norm.clamp_min(1e-7), torch.zeros_like(vector)), valid


def _frames(polymer: Mapping[str, torch.Tensor], kind: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    c, m = polymer["coords"], polymer["atom_mask"]
    if kind == "protein":
        origin, xpoint, ypoint = c[:, 1], c[:, 2], c[:, 0]
        valid_atoms = m[:, 1] & m[:, 2] & m[:, 0]
    else:
        origin, xpoint, ypoint = c[:, 15], c[:, 9], c[:, 6]
        valid_atoms = m[:, 15] & m[:, 9] & m[:, 6]
    e1, v1 = _normalize(xpoint - origin)
    residual = ypoint - origin - ((ypoint - origin) * e1).sum(-1, keepdim=True) * e1
    e2, v2 = _normalize(residual)
    e3 = torch.linalg.cross(e1, e2, dim=-1)
    valid = valid_atoms & v1 & v2
    frame = torch.stack([e1, e2, e3], dim=-1)
    frame = torch.where(valid[:, None, None], frame, torch.zeros_like(frame))
    return origin, frame, valid


def _virtual_cb(polymer: Mapping[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    c, m = polymer["coords"], polymer["atom_mask"]
    n, ca, co = c[:, 0], c[:, 1], c[:, 2]
    b = ca - n
    d = co - ca
    a = torch.linalg.cross(b, d, dim=-1)
    cb = -0.58273431 * a + 0.56802827 * b - 0.54067466 * d + ca
    return cb, m[:, 0] & m[:, 1] & m[:, 2]


def _pair_distance(a: torch.Tensor, am: torch.Tensor, b: torch.Tensor,
                   bm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    d = torch.cdist(a, b)
    valid = am[:, None] & bm[None, :]
    return torch.where(valid, d, torch.full_like(d, torch.inf)), valid


def _rbf(values: torch.Tensor, bins: int = RBF_BINS) -> torch.Tensor:
    centers = torch.linspace(2.0, 20.0, bins, device=values.device, dtype=values.dtype)
    safe = torch.where(torch.isfinite(values), values, torch.zeros_like(values))
    return torch.exp(-((safe.unsqueeze(-1) - centers) / ((20.0 - 2.0) / bins)) ** 2)


def _full_atom_groups(records: list[dict], dtype: torch.dtype,
                      device: torch.device) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Pad canonical full atoms into C/N/O/other element groups per residue."""
    grouped: list[list[torch.Tensor]] = [[] for _ in range(FULL_ATOM_GROUPS)]
    per_residue: list[list[torch.Tensor]] = []
    for record in records:
        xyz = torch.as_tensor(record["xyz"], dtype=dtype, device=device)
        element = torch.as_tensor(record["element"], device=device).long()
        residue_groups = []
        for group in range(FULL_ATOM_GROUPS):
            selected = element == group if group < 3 else element >= 3
            residue_groups.append(xyz[selected])
            grouped[group].append(xyz[selected])
        per_residue.append(residue_groups)
    output = []
    for group in range(FULL_ATOM_GROUPS):
        width = max(1, max((len(per_residue[i][group]) for i in range(len(records))), default=0))
        coords = torch.zeros((len(records), width, 3), dtype=dtype, device=device)
        mask = torch.zeros((len(records), width), dtype=torch.bool, device=device)
        for index in range(len(records)):
            atoms = per_residue[index][group]
            if len(atoms):
                coords[index, :len(atoms)] = atoms
                mask[index, :len(atoms)] = True
        output.append((coords, mask))
    return output


def _safe_to_full_features(safe_coords: torch.Tensor, safe_mask: torch.Tensor,
                           full_records: list[dict], safe_index: torch.Tensor,
                           full_index: torch.Tensor, full_allowed: torch.Tensor) -> torch.Tensor:
    groups = _full_atom_groups(full_records, safe_coords.dtype, safe_coords.device)
    distances, validity = [], []
    safe = safe_coords[safe_index]
    safe_ok = safe_mask[safe_index]
    allowed = full_allowed[full_index].bool()
    for full_coords, full_mask in groups:
        partner = full_coords[full_index]
        partner_ok = full_mask[full_index]
        valid = safe_ok[:, :, None] & partner_ok[:, None, :] & allowed[:, None, None]
        distance = torch.linalg.vector_norm(safe[:, :, None] - partner[:, None, :], dim=-1)
        minimum = torch.where(valid, distance, torch.full_like(distance, torch.inf)).flatten(1).amin(1)
        ok = torch.isfinite(minimum)
        distances.append(minimum)
        validity.append(ok)
    d = torch.stack(distances, dim=1)
    valid = torch.stack(validity, dim=1)
    return torch.cat([_rbf(d, FULL_RBF_BINS).reshape(len(d), -1)
                      * valid.repeat_interleave(FULL_RBF_BINS, 1), valid.float()], dim=1)


# v5 template redesign - measured templates, zero guessed geometry.
# History: v1/v2 pseudo-atoms sat all candidates in the same x in [1.0, 2.5] A
# blob (82-100% of edge rows could not distinguish candidates, whatever the
# featurization).  v3/v4 placed slots along a guessed side-chain axis; direct
# measurement against raw CIFs showed BOTH guessed axes were wrong (protein
# e3 sign flipped, RNA wrong in all three components), which is why geomv3
# trained fit_loss but collapsed the RNA directions.
# v5 tables below are MEASURED mean functional-atom positions in each frame
# (40 raw assemblies, 36-54 observations per residue).  Slot 0 is the anchor
# (protein Cb / RNA glycosidic N), slots 1-3 are characteristic functional
# atoms (charged tips, ring centroids, H-bonding termini).  Positions remain
# identity-neutral deterministic constructions per candidate type - never
# the native atoms at a design site - so the safety contract is unchanged.
# Table entries are keyed by residue name and materialized in the frozen
# wrapper's alphabet order (a positional literal previously drifted
# alphabets; never repeat that).

_PROTEIN_TEMPLATE_COORDS = {
    #   slot0 (Cb anchor)      slot1 (functional tip)   slot2              slot3
    "A": [(-0.53, -0.75, -1.21), (-0.53, -0.75, -1.21), (-0.53, -0.75, -1.21), (-0.53, -0.75, -1.21)],
    "C": [(-0.51, -0.75, -1.23), (-0.85, -1.08, -1.81), (-0.51, -0.75, -1.23), (-0.51, -0.75, -1.23)],
    "D": [(-0.53, -0.76, -1.22), (-0.86, -1.97, -1.39), (-0.76, -1.63, -1.34), (-0.53, -0.76, -1.22)],
    "E": [(-0.53, -0.77, -1.21), (-1.20, -2.08, -1.95), (-1.12, -1.89, -1.81), (-0.90, -1.40, -1.45)],
    "F": [(-0.51, -0.76, -1.23), (-1.54, -2.93, -1.55), (-0.87, -1.52, -1.35), (-1.04, -1.88, -1.40)],
    "G": [( 0.00,  0.00,  0.00), (-0.18, -0.25, -0.40), (-0.10, -0.15, -0.25), (-0.05, -0.08, -0.12)],
    "H": [(-0.52, -0.78, -1.20), (-1.42, -2.04, -2.00), (-0.90, -1.28, -1.49), (-1.09, -1.68, -1.88)],
    "I": [(-0.52, -0.79, -1.22), (-1.97, -1.33, -2.29), (-0.46, -1.76, -1.28), (-1.45, -0.76, -1.51)],
    "K": [(-0.52, -0.76, -1.22), (-2.12, -2.92, -2.27), (-1.71, -2.42, -2.13), (-0.93, -1.36, -1.29)],
    "L": [(-0.52, -0.76, -1.22), (-1.82, -1.96, -1.39), (-1.42, -1.47, -1.26), (-0.52, -0.76, -1.22)],
    "M": [(-0.53, -0.77, -1.21), (-2.19, -2.61, -1.61), (-1.79, -2.20, -1.73), (-1.20, -1.38, -1.29)],
    "N": [(-0.51, -0.76, -1.22), (-1.67, -1.53, -1.34), (-1.33, -1.30, -1.28), (-0.51, -0.76, -1.22)],
    "P": [(-0.56, -0.61, -1.28), (-1.32,  1.61, -1.19), (-1.36,  0.33, -1.80), (-0.56, -0.61, -1.28)],
    "Q": [(-0.52, -0.76, -1.22), (-1.81, -2.15, -2.15), (-1.59, -1.91, -1.91), (-1.08, -1.32, -1.33)],
    "R": [(-0.52, -0.76, -1.22), (-2.46, -3.05, -3.37), (-2.32, -2.85, -3.10), (-1.26, -1.30, -1.33)],
    "S": [(-0.52, -0.78, -1.21), (-0.63, -1.00, -1.67), (-0.52, -0.78, -1.21), (-0.52, -0.78, -1.21)],
    "T": [(-0.51, -0.78, -1.22), (-0.88, -0.76, -1.67), (-0.79, -1.32, -1.45), (-0.51, -0.78, -1.22)],
    "V": [(-0.52, -0.78, -1.22), (-0.44, -1.35, -1.58), (-1.07, -1.06, -1.48), (-0.52, -0.78, -1.22)],
    "W": [(-0.51, -0.77, -1.22), (-0.70, -2.24, -2.79), (-0.79, -1.12, -1.67), (-1.34, -1.46, -2.18)],
    "Y": [(-0.51, -0.76, -1.22), (-3.20, -2.93, -1.46), (-2.56, -2.40, -1.40), (-1.23, -1.34, -1.29)],
}

# RNA frame: origin C1', x toward C4', y in the P-side plane.  Slots measured
# the same way: slot0 = glycosidic N (N9/N1), slots 1-3 = characteristic base
# atoms (Hoogsteen edge, ring core, Watson-Crick / minor-groove groups).
# Note the measured G N2 at y<0: the minor-groove amine sits on the opposite
# side, which no guessed symmetric template could have produced.
_RNA_TEMPLATE_COORDS = {
    "A": [(-0.35,  0.94, -0.25), (-0.11,  2.02, -0.47), (-1.92,  2.01, -0.73), (-3.63,  3.22, -1.25)],
    "C": [(-0.81,  0.94, -0.46), (-0.30,  1.96, -0.73), (-3.14,  3.48, -1.72), (-1.03,  2.82, -1.15)],
    "G": [(-0.86,  1.01, -0.34), (-0.72,  2.13, -0.36), (-3.63,  2.45, -1.34), (-4.23, -0.43, -1.39)],
    "U": [(-0.83,  1.13, -0.20), (-0.37,  2.35, -0.16), (-3.16,  4.15, -0.74), (-1.10,  3.40, -0.34)],
}
_RNA_ALPHABET = "ACGU"


def _candidate_templates(kind: str, dtype: torch.dtype,
                         device: torch.device) -> torch.Tensor:
    """Return fixed measured probe templates in each residue frame.

    These are contact probes assembled from measured mean functional-atom
    positions per candidate type (see _PROTEIN_TEMPLATE_COORDS).  They are
    deterministic, identical for every complex, and never derived from the
    native atoms at a design site, so the safety contract is unchanged; only
    the safe backbone/sugar-phosphate frame and the partner safe atoms enter
    the resulting distances.
    """
    if kind == "protein":
        rows = [_PROTEIN_TEMPLATE_COORDS[name] for name in PROTEIN_ALPHABET]
    else:
        rows = [_RNA_TEMPLATE_COORDS[name] for name in _RNA_ALPHABET]
    return torch.tensor(rows, dtype=dtype, device=device)


def _candidate_contact_features(target: Mapping[str, torch.Tensor],
                               partner: Mapping[str, torch.Tensor],
                               target_kind: str, target_index: torch.Tensor,
                               partner_index: torch.Tensor) -> torch.Tensor:
    """Compute candidate-specific safe-atom distance probes for each edge."""
    origin, frame, frame_ok = _frames(target, target_kind)
    templates = _candidate_templates(target_kind, target["coords"].dtype,
                                     target["coords"].device)
    pseudo = origin[:, None, None, :] + torch.einsum(
        "nij,vkj->nvki", frame, templates)
    pseudo = pseudo[target_index]
    partner_xyz = partner["coords"][partner_index]
    partner_mask = partner["atom_mask"][partner_index].bool()
    # Only the identity-neutral anchors used by G_safe may enter these
    # candidate probes.  In particular, never let a native RNA base atom or
    # protein side-chain atom leak through the generic payload tensor.
    allowed = torch.zeros(partner_mask.shape[-1], dtype=torch.bool,
                          device=partner_mask.device)
    if target_kind == "protein":
        # Protein target sees RNA sugar-phosphate anchors.
        allowed[[6, 9, 15]] = True
    else:
        # RNA target sees protein backbone anchors.
        allowed[[0, 1, 2, 3]] = True
    partner_mask = partner_mask & allowed[None, :]
    distance = torch.linalg.vector_norm(
        pseudo[:, :, :, None, :] - partner_xyz[:, None, None, :, :], dim=-1)
    valid = frame_ok[target_index][:, None, None, None] & partner_mask[:, None, None, :]
    minimum = torch.where(valid, distance, torch.full_like(distance, torch.inf)).amin(-1)
    valid_any = torch.isfinite(minimum)
    centers = torch.tensor([2.0, 4.0, 6.0, 8.0], dtype=minimum.dtype,
                           device=minimum.device)
    safe = torch.where(valid_any, minimum, torch.zeros_like(minimum))
    radial = torch.exp(-((safe.unsqueeze(-1) - centers) / 1.5) ** 2)
    radial = radial * valid_any.unsqueeze(-1).to(radial.dtype)
    valid_fraction = valid_any.to(radial.dtype).mean(-1, keepdim=True)
    mean_distance = (safe / 12.0).clamp(0.0, 1.0).mean(-1, keepdim=True)
    return torch.cat([radial.mean(-2), valid_fraction, mean_distance], -1)


def _pair_candidate_contact_features(
        protein: Mapping[str, torch.Tensor], rna: Mapping[str, torch.Tensor],
        pi: torch.Tensor, ri: torch.Tensor) -> torch.Tensor:
    """Candidate-pair probes from safe frames and fixed identity-neutral templates."""
    p_origin, p_frame, p_valid = _frames(protein, "protein")
    r_origin, r_frame, r_valid = _frames(rna, "rna")
    p_template = _candidate_templates(
        "protein", p_origin.dtype, p_origin.device)
    r_template = _candidate_templates(
        "rna", r_origin.dtype, r_origin.device)
    p_pseudo = p_origin[pi, None, None, :] + torch.einsum(
        "eij,vkj->evki", p_frame[pi], p_template)
    r_pseudo = r_origin[ri, None, None, :] + torch.einsum(
        "eij,vkj->evki", r_frame[ri], r_template)
    distance = torch.linalg.vector_norm(
        p_pseudo[:, :, None, :, None, :]
        - r_pseudo[:, None, :, None, :, :], dim=-1)
    nearest = distance.amin(dim=(-1, -2))
    valid = (p_valid[pi] & r_valid[ri])[:, None, None, None]
    # Expose the full typed 4x4 pseudo-atom distance structure instead of the
    # amin-collapsed scalar.  Template indices carry fixed chemical meaning, so
    # each pairwise distance is a typed contact channel.
    flat = distance.flatten(start_dim=3)  # [E,20,4,16]
    centers = flat.new_tensor((3.0, 5.0, 7.5))
    bumps = torch.exp(-((flat[..., None] - centers) / 2.0).square())
    bumps = bumps.flatten(start_dim=3)  # [E,20,4,48]
    return torch.cat([
        bumps * valid,
        (nearest[..., None] / 12.0).clamp(0.0, 2.0) * valid,
        valid.expand(-1, 20, 4, 1).to(nearest.dtype),
    ], -1)


def build_safe_graph(protein: Mapping[str, torch.Tensor], rna: Mapping[str, torch.Tensor],
                     protein_design: torch.Tensor, rna_design: torch.Tensor,
                     protein_visible: torch.Tensor | None = None,
                     rna_visible: torch.Tensor | None = None,
                     atom_policy: str = "safe_only", radius: float = 12.0,
                     max_neighbors: int = 16,
                     protein_full_atoms: list[dict] | None = None,
                     rna_full_atoms: list[dict] | None = None,
                     include_pair_candidate_geometry: bool = False) -> CrossGraph:
    """Build the protocol G_safe graph from identity-neutral atoms only.

    The current canonical payload stores the allowed backbone/sugar-phosphate
    atoms in ``coords``. Full atom dictionaries are intentionally not consumed
    here; a richer fixed-partner condition must use a separately audited path.
    """
    if atom_policy not in {"safe_only", "fixed_partner_full"}:
        raise ValueError("unsupported atom policy")
    if radius <= 0 or max_neighbors < 1:
        raise ValueError("radius and max_neighbors must be positive")
    np_, nr = len(protein["coords"]), len(rna["coords"])
    if protein_design.shape != (np_,) or rna_design.shape != (nr,):
        raise ValueError("design mask shape mismatch")
    p_origin, p_frame, p_frame_ok = _frames(protein, "protein")
    r_origin, r_frame, r_frame_ok = _frames(rna, "rna")
    pcb, pcb_ok = _virtual_cb(protein)
    pca, pca_ok = protein["coords"][:, 1], protein["atom_mask"][:, 1]
    rc1, rc1_ok = rna["coords"][:, 15], rna["atom_mask"][:, 15]
    rp, rp_ok = rna["coords"][:, 6], rna["atom_mask"][:, 6]
    rc4, rc4_ok = rna["coords"][:, 9], rna["atom_mask"][:, 9]
    d1, v1 = _pair_distance(pcb, pcb_ok, rc1, rc1_ok)
    d2, v2 = _pair_distance(pca, pca_ok, rc1, rc1_ok)
    d3, v3 = _pair_distance(pcb, pcb_ok, rp, rp_ok)
    d4, v4 = _pair_distance(pca, pca_ok, rc4, rc4_ok)
    stack = torch.stack([d1, d2, d3, d4])
    candidate_distance = stack.amin(0)
    candidates = torch.isfinite(candidate_distance) & (candidate_distance <= radius)
    keep: set[tuple[int, int]] = set()
    for i in range(np_):
        js = torch.where(candidates[i])[0]
        if len(js):
            order = torch.argsort(candidate_distance[i, js], stable=True)[:max_neighbors]
            keep.update((i, int(j)) for j in js[order])
    for j in range(nr):
        ii = torch.where(candidates[:, j])[0]
        if len(ii):
            order = torch.argsort(candidate_distance[ii, j], stable=True)[:max_neighbors]
            keep.update((int(i), j) for i in ii[order])
    pairs = sorted(keep)
    if not pairs:
        empty_index = torch.zeros((2, 0), dtype=torch.long)
        return CrossGraph(empty_index, torch.zeros((0, FEATURE_DIM)), torch.zeros(0),
                          torch.zeros(np_, dtype=torch.bool), torch.zeros(nr, dtype=torch.bool), np_, nr,
                          FEATURE_DIM,
                          torch.zeros((0, 20, CANDIDATE_GEOMETRY_DIM)),
                          torch.zeros((0, 4, CANDIDATE_GEOMETRY_DIM)),
                          (torch.zeros((0, 20, 4, PAIR_CANDIDATE_GEOMETRY_DIM))
                           if include_pair_candidate_geometry else None))
    edge_index = torch.tensor(pairs, dtype=torch.long).T.contiguous()
    pi, ri = edge_index
    four_d = torch.stack([d1[pi, ri], d2[pi, ri], d3[pi, ri], d4[pi, ri]], dim=1)
    four_v = torch.stack([v1[pi, ri], v2[pi, ri], v3[pi, ri], v4[pi, ri]], dim=1)
    rbf = _rbf(four_d).reshape(len(pairs), -1) * four_v.repeat_interleave(RBF_BINS, 1)
    disp = r_origin[ri] - p_origin[pi]
    d_p = torch.einsum("eji,ej->ei", p_frame[pi], disp)
    d_r = torch.einsum("eji,ej->ei", r_frame[ri], -disp)
    q = torch.matmul(p_frame[pi].transpose(1, 2), r_frame[ri]).reshape(len(pairs), 9)
    frame_ok = p_frame_ok[pi] & r_frame_ok[ri]
    d_p = torch.where(p_frame_ok[pi, None], d_p, torch.zeros_like(d_p))
    d_r = torch.where(r_frame_ok[ri, None], d_r, torch.zeros_like(d_r))
    q = torch.where(frame_ok[:, None], q, torch.zeros_like(q))
    masks = torch.cat([four_v.float(), p_frame_ok[pi, None].float(), r_frame_ok[ri, None].float()], 1)
    policy = torch.zeros((len(pairs), 1), device=rbf.device, dtype=rbf.dtype)
    if atom_policy == "fixed_partner_full":
        if protein_full_atoms is None or rna_full_atoms is None:
            raise ValueError("fixed_partner_full requires canonical full-atom records")
        p_allowed = (torch.zeros(np_, dtype=torch.bool) if protein_visible is None
                     else torch.as_tensor(protein_visible, dtype=torch.bool).cpu())
        r_allowed = (torch.zeros(nr, dtype=torch.bool) if rna_visible is None
                     else torch.as_tensor(rna_visible, dtype=torch.bool).cpu())
        p_safe_coords = torch.cat([protein["coords"], pcb[:, None]], dim=1)
        p_safe_mask = torch.cat([protein["atom_mask"], pcb_ok[:, None]], dim=1)
        r_safe_coords, r_safe_mask = rna["coords"], rna["atom_mask"]
        p_to_r_full = _safe_to_full_features(
            p_safe_coords, p_safe_mask, rna_full_atoms, pi, ri, r_allowed)
        r_to_p_full = _safe_to_full_features(
            r_safe_coords, r_safe_mask, protein_full_atoms, ri, pi, p_allowed)
        full_features = torch.cat([p_to_r_full, r_to_p_full], dim=1)
        policy.fill_(1.0)
    else:
        full_features = rbf.new_zeros((len(pairs), FULL_FEATURE_DIM))
    features = torch.cat([rbf, d_p, d_r, q, masks, policy, full_features], 1)
    protein_candidate_geometry = _candidate_contact_features(
        protein, rna, "protein", pi, ri)
    rna_candidate_geometry = _candidate_contact_features(
        rna, protein, "rna", ri, pi)
    pair_candidate_geometry = (
        _pair_candidate_contact_features(protein, rna, pi, ri)
        if include_pair_candidate_geometry else None)
    p_has, r_has = torch.zeros(np_, dtype=torch.bool), torch.zeros(nr, dtype=torch.bool)
    p_has[pi], r_has[ri] = True, True
    return CrossGraph(edge_index, features, candidate_distance[pi, ri], p_has, r_has, np_, nr,
                      FEATURE_DIM, protein_candidate_geometry, rna_candidate_geometry,
                      pair_candidate_geometry)
