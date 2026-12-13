from dataclasses import dataclass
import hashlib

import torch

from prmpnn.frames import virtual_cb


@dataclass
class Task:
    design: tuple[torch.Tensor, torch.Tensor]
    ranks: tuple[torch.Tensor, torch.Tensor]
    order: list[tuple[int, int]]


def seed_for(*items):
    raw = "|".join(map(str, items)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "little") % (2**63 - 1)


def benchmark_seed(seed: int, complex_id: str, task_name: str, scope: str, policy: str) -> int:
    salt = bytes.fromhex("646565702d706879732d6576616c").decode("ascii")
    return seed_for(salt, seed, complex_id, task_name, scope, policy)


def interface_proxy(structure, threshold=5., radius=12., neighbors=32):
    p, r = structure.protein, structure.rna
    cb, cb_ok = virtual_cb(p.as_mapping())
    ca, ca_ok = p.coords[:, 1], p.atom_mask[:, 1]
    distances = []
    for xyz, valid, slot in ((cb,cb_ok,15),(ca,ca_ok,15),(cb,cb_ok,6),(ca,ca_ok,9)):
        value = torch.cdist(xyz, r.coords[:, slot], compute_mode="donot_use_mm_for_euclid_dist")
        distances.append(value.masked_fill(~(valid[:, None] & r.atom_mask[:, slot]), float("inf")))
    dist = torch.stack(distances).amin(0)
    p_idx = dist.argsort(dim=1, stable=True)[:, :neighbors]
    r_idx = dist.argsort(dim=0, stable=True)[:neighbors]
    keep = torch.zeros_like(dist, dtype=torch.bool)
    keep.scatter_(1,p_idx,True)
    keep.scatter_(0,r_idx,True)
    dist = dist.masked_fill(~keep | (dist > radius), float("inf"))
    close = dist <= threshold
    if not close.any() and dist.isfinite().any():
        close.flatten()[dist.argmin()] = True
    return close.any(1), close.any(0)


def task_for(structure, scope, task, policy, seed, interface_cutoff=5.0):
    polymers = structure.protein, structure.rna
    masks = (interface_proxy(structure, interface_cutoff) if scope == "interface_region" else
             tuple(torch.ones(p.n, dtype=torch.bool, device=p.coords.device) for p in polymers))
    design = tuple(m if task in ("joint",f"{p.kind}_only") else torch.zeros_like(m)
                   for p,m in zip(polymers,masks))
    if any(task in ("joint",f"{p.kind}_only") and not m.any() for p,m in zip(polymers,design)):
        return None
    p,r = ([(side,i) for i in torch.where(mask)[0].tolist()] for side,mask in enumerate(design))
    if policy == "joint_random":
        pool = r + p
        order = [pool[i] for i in torch.randperm(len(pool), generator=torch.Generator().manual_seed(seed ^ 0x5A17)).tolist()]
    elif policy == "alternating":
        order = [item for i in range(max(len(p), len(r))) for group in (p, r) for item in group[i:i+1]]
    elif policy == "rna_first":
        order = r + p
    elif policy == "protein_first":
        order = p + r
    else:
        raise ValueError(f"unknown decode policy: {policy}")
    ranks = tuple(torch.full_like(mask, -1, dtype=torch.long) for mask in design)
    for side in (0, 1):
        at_side = [(rank, i) for rank, (s, i) in enumerate(order) if s == side]
        if at_side:
            rank, index = zip(*at_side)
            ranks[side][list(index)] = torch.as_tensor(rank, device=ranks[side].device)
    return Task(design, ranks, order)
