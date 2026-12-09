"""Candidate RNA base atoms against genuinely fixed protein partner atoms.

Templates must be selected from Train components only. No native atoms of
the residue being designed are used when constructing a decision feature.
"""
from __future__ import annotations

from collections.abc import Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from .chemistry import PROTEIN_ALPHABET


RNA_BASE_ATOMS = {
    0: {"donor": ("N6",), "acceptor": ("N1",)},
    1: {"donor": ("N4",), "acceptor": ("N3", "O2")},
    2: {"donor": ("N1", "N2"), "acceptor": ("O6",)},
    3: {"donor": ("N3",), "acceptor": ("O2", "O4")},
}
_SUGAR_ANCHORS = ("C1'", "O4'", "C2'")


def _frame(c1: torch.Tensor, o4: torch.Tensor,
           c2: torch.Tensor) -> torch.Tensor:
    """Local frame from identity-neutral atoms shared by all RNA bases."""
    e1 = torch.nn.functional.normalize(c1 - (o4 + c2) / 2, dim=-1)
    lateral = c2 - o4
    e2 = torch.nn.functional.normalize(
        lateral - (lateral * e1).sum(-1, keepdim=True) * e1, dim=-1)
    e3 = torch.linalg.cross(e1, e2, dim=-1)
    return torch.stack((e1, e2, e3), dim=-1)


def _train_template(record: Mapping) -> tuple[torch.Tensor, torch.Tensor]:
    """Express one Train residue's base atoms in a sugar-only local frame."""
    names = record["names"]
    xyz = torch.as_tensor(record["xyz"], dtype=torch.float32)
    by_name = {name: xyz[i] for i, name in enumerate(names)}
    if not all(name in by_name for name in _SUGAR_ANCHORS):
        raise ValueError("RNA exemplar has missing sugar anchors")
    base = int(record["token"])
    if base not in RNA_BASE_ATOMS:
        raise ValueError("RNA exemplar token is not A/C/G/U")
    important = RNA_BASE_ATOMS[base]
    selected = important["donor"] + important["acceptor"]
    if not all(name in by_name for name in selected):
        raise ValueError("RNA exemplar has missing donor/acceptor atoms")
    origin = by_name["C1'"]
    frame = _frame(origin, by_name["O4'"], by_name["C2'"])
    positions = torch.stack([by_name[name] for name in selected])
    category = torch.tensor([0] * len(important["donor"]) +
                            [1] * len(important["acceptor"]))
    return (positions - origin) @ frame, category


def train_templates(records: list[Mapping]) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """Select the first complete exemplar per base, using only fit Train data."""
    templates = {}
    for record in records:
        base = int(record["token"])
        if base in templates or not record.get("valid", False):
            continue
        try:
            templates[base] = _train_template(record)
        except ValueError:
            continue
    if set(templates) != {0, 1, 2, 3}:
        raise ValueError(f"missing fit-Train RNA template types: {set(templates)}")
    return templates


def _protein_atom_roles(record: Mapping, device: torch.device) -> torch.Tensor:
    """Donor, acceptor and other roles for atoms of a fixed Protein residue."""
    token = int(record["token"])
    name = PROTEIN_ALPHABET[token] if 0 <= token < 20 else "X"
    element = torch.as_tensor(record["element"], device=device)
    donor = element == 1
    acceptor = element == 2
    for index, atom in enumerate(record["names"]):
        # Protein hydroxyls are both donors and acceptors. Histidine
        # ring nitrogens can serve as acceptors without protonation data.
        if (name, atom) in {("S", "OG"), ("T", "OG1"), ("Y", "OH")}:
            donor[index] = True
        if name == "H" and atom in {"ND1", "NE2"}:
            acceptor[index] = True
        if name == "P" and atom == "N":
            donor[index] = False
    return torch.stack((donor, acceptor, ~(donor | acceptor)), dim=-1)


def fixed_protein_contact_features(
        rna: Mapping[str, torch.Tensor], protein_atoms: list[Mapping],
        graph, protein_fixed: torch.Tensor,
        templates: dict[int, tuple[torch.Tensor, torch.Tensor]],
        partner_atom_policy: str = "element",
        couple_partner_identity: bool = False) -> torch.Tensor:
    """Return candidate atom features, optionally coupled to Protein identity.

    Caller must supply the actual immutable protein design mask: full atoms
    of a designed protein are forbidden even if its native coordinates exist.
    When coupled, [site, base, 24 contact channels, 20 amino acids] retains
    which *specific partner residue* supplied each atomic contact.
    """
    device = graph.distances.device
    nr = len(rna["coords"])
    pi, ri = graph.edge_index
    out_shape = (nr, 4, 24, 20) if couple_partner_identity else (nr, 4, 24)
    out = graph.distances.new_zeros(out_shape)
    if not pi.numel():
        return out
    if len(protein_atoms) != graph.n_protein:
        raise ValueError("protein full-atom record count differs from graph")
    if partner_atom_policy not in {"element", "roles"}:
        raise ValueError("unknown partner atom policy")
    fixed = protein_fixed.to(device=device, dtype=torch.bool)
    keep = fixed[pi]
    if not keep.any():
        return out
    pi, ri, distance = pi[keep], ri[keep], graph.distances[keep]
    sample = rna["coords"].to(device)
    available = rna["atom_mask"].to(device)
    anchor_ok = available[ri][:, [15, 10, 13]].all(-1)
    if not anchor_ok.any():
        return out
    pi, ri, distance = pi[anchor_ok], ri[anchor_ok], distance[anchor_ok]
    sugar = sample[ri]
    origin = sugar[:, 15]
    frame = _frame(origin, sugar[:, 10], sugar[:, 13])
    e = len(pi)
    max_base = max(len(item[0]) for item in templates.values())
    local = origin.new_zeros((4, max_base, 3))
    base_kind = torch.full((4, max_base), -1, device=device, dtype=torch.long)
    for base in range(4):
        coords, categories = templates[base]
        local[base, :len(coords)] = coords.to(device)
        base_kind[base, :len(coords)] = categories.to(device)
    candidate_xyz = origin[:, None, None] + torch.einsum(
        "eij,akj->eaki", frame, local)
    max_partner = max(len(protein_atoms[int(index)]["xyz"]) for index in pi.unique())
    partner_xyz = origin.new_zeros((e, max_partner, 3))
    partner_role = torch.zeros((e, max_partner, 3),
                               device=device, dtype=torch.bool)
    for row, index in enumerate(pi.tolist()):
        record = protein_atoms[index]
        xyz = torch.as_tensor(record["xyz"], device=device, dtype=origin.dtype)
        element = torch.as_tensor(record["element"], device=device)
        partner_xyz[row, :len(xyz)] = xyz
        # Actual atom coordinates and residue identity are legal only
        # because protein_fixed is true on these edges.
        if partner_atom_policy == "roles":
            partner_role[row, :len(xyz)] = _protein_atom_roles(record, device)
        else:
            categories = torch.where(
                element == 1, 0, torch.where(element == 2, 1, 2))
            partner_role[row, torch.arange(len(xyz), device=device),
                         categories] = True
    d = torch.linalg.vector_norm(
        candidate_xyz[:, :, :, None] - partner_xyz[:, None, None, :],
        dim=-1)
    fields = []
    centers = distance.new_tensor([2.5, 4., 5.5, 7.])
    for candidate_kind in (0, 1):
        for atom_kind in (0, 1, 2):
            valid = ((base_kind[None, :, :, None] == candidate_kind) &
                     partner_role[:, None, None, :, atom_kind])
            near = d.masked_fill(~valid, torch.inf).amin(dim=(-1, -2))
            safe = torch.where(torch.isfinite(near), near, 100.)
            fields.append(torch.exp(-((safe[:, :, None] - centers) / 1.5).square()))
    edge = torch.cat(fields, -1)
    weight = torch.exp(-distance / 4.)
    norm = weight.new_zeros(nr)
    norm.index_add_(0, ri, weight)
    if couple_partner_identity:
        partner_token = torch.tensor([
            int(protein_atoms[index]["token"]) for index in pi.tolist()
        ], device=device)
        canonical = (partner_token >= 0) & (partner_token < 20)
        identity = (F.one_hot(partner_token.clamp(0, 19), 20) *
                    canonical[:, None]).to(edge.dtype)
        out.index_add_(0, ri, weight[:, None, None, None] *
                       edge[:, :, :, None] * identity[:, None, None, :])
        return out / norm[:, None, None, None].clamp_min(1e-8)
    out.index_add_(0, ri, weight[:, None, None] * edge)
    return out / norm[:, None, None].clamp_min(1e-8)


def fixed_protein_identity_context(
        protein_tokens: torch.Tensor, graph,
        protein_fixed: torch.Tensor) -> torch.Tensor:
    """Pool amino-acid identity and distance only for fixed Protein residues."""
    pi, ri = graph.edge_index
    out = graph.distances.new_zeros((graph.n_rna, 20, 4))
    if not len(pi):
        return out.flatten(1)
    fixed = protein_fixed.to(device=pi.device, dtype=torch.bool)[pi]
    distance = graph.distances
    radial = torch.exp(-0.5 * ((
        distance[:, None] - distance.new_tensor([3., 5., 7., 9.])) / 2.).square())
    weight = torch.exp(-distance / 4.) * fixed.to(distance.dtype)
    identity = F.one_hot(protein_tokens.to(pi.device)[pi].clamp(0, 19), 20)
    out.index_add_(0, ri, identity[:, :, None] * radial[:, None] *
                   weight[:, None, None])
    norm = weight.new_zeros(graph.n_rna)
    norm.index_add_(0, ri, weight)
    return (out / norm[:, None, None].clamp_min(1e-8)).flatten(1)


class KnownProteinCandidateHead(nn.Module):
    """A candidate-query residual; the final projection starts at the prior."""

    def __init__(self, bound: float = 1.0, hidden: int = 64) -> None:
        super().__init__()
        self.bound = float(bound)
        self.register_buffer("contact_mean", torch.zeros(4, 24))
        self.register_buffer("contact_std", torch.ones(4, 24))
        self.register_buffer("identity_mean", torch.zeros(80))
        self.register_buffer("identity_std", torch.ones(80))
        self.network = nn.Sequential(
            nn.Linear(4 + 1 + 24 + 80 + 4, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1))
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, prior: torch.Tensor, contact: torch.Tensor,
                identity: torch.Tensor, evidence: torch.Tensor,
                *, ablate_identity: bool = False,
                ablate_contact: bool = False) -> torch.Tensor:
        if prior.shape[-1] != 4 or contact.shape != (len(prior), 4, 24):
            raise ValueError("RNA candidate features must have shape [site,4,24]")
        if identity.shape != (len(prior), 80):
            raise ValueError("fixed Protein identity context must have shape [site,80]")
        p = F.log_softmax(prior, dim=-1).clamp_min(-12) / 3.
        c = ((contact - self.contact_mean) /
             self.contact_std).clamp(-6, 6)
        i = ((identity - self.identity_mean) /
             self.identity_std).clamp(-6, 6)
        if ablate_contact:
            c = torch.zeros_like(c)
        if ablate_identity:
            i = torch.zeros_like(i)
        x = torch.cat((
            p[:, None].expand(-1, 4, -1),
            p[:, :, None],
            c,
            i[:, None].expand(-1, 4, -1),
            torch.eye(4, device=prior.device,
                      dtype=prior.dtype)[None].expand(len(prior), -1, -1),
        ), dim=-1)
        raw = self.network(x).squeeze(-1)
        delta = self.bound * torch.tanh(raw / self.bound)
        return prior + delta * evidence[:, None].to(prior.dtype)


class PairedProteinCandidateHead(nn.Module):
    """RNA candidate scores retain atom-contact and Protein-ID correspondence."""

    def __init__(self, bound: float = 1., hidden: int = 64) -> None:
        super().__init__()
        self.bound = float(bound)
        self.register_buffer("contact_mean", torch.zeros(4, 24, 20))
        self.register_buffer("contact_std", torch.ones(4, 24, 20))
        self.network = nn.Sequential(
            nn.Linear(4 + 1 + 24 * 20 + 4, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1))
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, prior: torch.Tensor, contact: torch.Tensor,
                identity: torch.Tensor, evidence: torch.Tensor,
                *, ablate_identity: bool = False,
                ablate_contact: bool = False) -> torch.Tensor:
        if prior.shape[-1] != 4 or contact.shape != (len(prior), 4, 24, 20):
            raise ValueError("paired contact features must have shape [site,4,24,20]")
        if identity.shape != (len(prior), 80):
            raise ValueError("fixed Protein identity context must have shape [site,80]")
        p = F.log_softmax(prior, dim=-1).clamp_min(-12) / 3.
        if ablate_identity:
            # Preserve each atomic contact while erasing the partner AA label.
            contact = contact.sum(-1, keepdim=True).expand_as(contact) / 20.
        if ablate_contact:
            contact = torch.zeros_like(contact)
        c = ((contact - self.contact_mean) /
             self.contact_std).clamp(-6, 6).flatten(2)
        x = torch.cat((
            p[:, None].expand(-1, 4, -1),
            p[:, :, None],
            c,
            torch.eye(4, device=prior.device,
                      dtype=prior.dtype)[None].expand(len(prior), -1, -1),
        ), dim=-1)
        delta = self.bound * torch.tanh(
            self.network(x).squeeze(-1) / self.bound)
        return prior + delta * evidence[:, None].to(prior.dtype)
