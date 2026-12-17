from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F

from .chemistry import PROTEIN_ALPHABET
from .frames import protein_backbone_frames, rna_sugar_frames, virtual_cb

FEATURE_COUNT = 24
GEOMETRY_COUNT = 31
POSE_COUNT = 23
ACTIVE_GATE = .05
# Architecture constants, not tuneable hyperparameters: they shape tensor
# layouts the trained weights depend on. The keys of the same name in
# configs/default.json are descriptive; train.py refuses inconsistent values.
PARTNER_CATEGORIES = 4


def _norm(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)


def _distance(a, b):
    center = a.mean(dim=-2, keepdim=True)
    return torch.cdist(a - center, b - center)


def _nearest(a, b, valid, count):
    d = _distance(a, b)
    d = d.masked_fill(~valid, float("inf"))
    return d.topk(min(count, b.shape[0]), largest=False, sorted=True)


def _backbone(polymer):
    if polymer.kind == "protein":
        coords, mask = polymer.coords[:, :4], polymer.atom_mask[:, :4]
        cb, valid = virtual_cb(polymer.as_mapping())
        coords = torch.cat([coords, cb[:, None]], dim=1)
        mask = torch.cat([mask, valid[:, None]], dim=1)
        species = [(0,.28,1,0,0), (0,0,0,0,0), (0,0,0,0,0), (0,-.50,0,1,0), (0,0,0,0,0)]
    else:
        coords, mask = polymer.coords[:, 4:], polymer.atom_mask[:, 4:]
        species = [
            (-.5,-.65,0,1,0), (-.5,-.65,0,1,0), (-.2,0,0,0,0), (0,-.35,0,.7,0),
            (0,0,0,0,0), (0,0,0,0,0), (0,-.35,0,.7,0), (0,0,0,0,0),
            (0,-.35,0,.7,0), (0,0,0,0,0), (0,-.15,1,1,0), (0,0,0,0,0),
        ]
    return coords, mask, coords.new_tensor(species)


@dataclass
class PolymerField:
    origin: torch.Tensor
    axes: torch.Tensor
    valid: torch.Tensor
    coords: torch.Tensor
    mask: torch.Tensor
    props: torch.Tensor
    local: torch.Tensor
    atom_mask: torch.Tensor
    atom_props: torch.Tensor
    conformer_ok: torch.Tensor
    opposing: torch.Tensor
    gate: torch.Tensor
    pair: torch.Tensor | None
    pair_weight: torch.Tensor | None
    exposed: torch.Tensor
    geometry: torch.Tensor
    outward: torch.Tensor
    ring_center: torch.Tensor
    ring_normal: torch.Tensor
    ring_valid: torch.Tensor
    is_rna: bool
    partner_blind: bool = False


    def atom_positions(self, ids):
        return self.origin[ids, None, None, None, :] + torch.einsum("...ij,vmaj->...vmai", self.axes[ids], self.local)

    def directions(self, ids):
        return torch.einsum("...ij,vmaj->...vmai", self.axes[ids], self.outward)

    def centers(self, ids):
        return self.origin[ids, None, None, :] + torch.einsum("...ij,vmj->...vmi", self.axes[ids], self.ring_center)

    def normals(self, ids):
        return torch.einsum("...ij,vmj->...vmi", self.axes[ids], self.ring_normal)


def _pairing(polymer, origin, axes, valid):
    zone = origin + 2.6 * axes[:, :, 0]
    chain = polymer.chain_labels
    idx = polymer.residue_idx
    eligible = ((chain[:, None] != chain) | ((idx[:, None] - idx).abs() >= 3)) & valid[:, None] & valid
    distances, neighbors = _nearest(zone, zone, eligible, 1)
    neighbor = neighbors[:, 0]
    dot = (axes[:, :, 0] * axes[neighbor, :, 0]).sum(-1)
    weight = torch.sigmoid(2.2 * (5.7 - distances[:, 0])) * torch.sigmoid(4.0 * (-dot - .12))
    return neighbor, weight


def _allowed_conformers(origin, axes, local, atom_mask, own, other, k, indices, clash_cutoff: float = 2.35):
    result = []
    for part in indices.split(32):
        own_valid = own[1].any(-1).expand(len(part), -1).clone()
        own_valid[torch.arange(len(part), device=part.device), part] = False
        nd, ni = _nearest(origin[part], own[2], own_valid, k)
        od, oi = _nearest(origin[part], other[2], other[1].any(-1).expand(len(part), -1), k)
        neighbors = torch.cat((own[0][ni], other[0][oi]), dim=1) if own[0].shape[1] == other[0].shape[1] else None
        if neighbors is None:
            neighbors = torch.cat((own[0][ni].flatten(1, 2), other[0][oi].flatten(1, 2)), dim=1)
        else:
            neighbors = neighbors.flatten(1, 2)
        mask = torch.cat(((own[1][ni] & nd.isfinite()[..., None]).flatten(1),
                          (other[1][oi] & od.isfinite()[..., None]).flatten(1)), dim=1)
        xyz = origin[part, None, None, None, :] + torch.einsum("nij,vmaj->nvmai", axes[part], local)
        flat = xyz.flatten(1, 3)
        dist = _distance(flat, neighbors)
        overlap = ((dist < clash_cutoff) & mask[:, None]).any(-1).view_as(xyz[..., 0])
        result.append(~(overlap & atom_mask[None, :, None, :]).any(-1))
    return torch.cat(result)


def _template_geometry(local, mask, props, is_rna):
    ar = (props[..., 4] > 0) & mask
    if not is_rna:
        # Arginine's charged terminal nitrogens define the guanidinium plane.
        arg = PROTEIN_ALPHABET.index("R")
        ar[arg] |= (props[arg, :, 0] > 0) & mask[arg]
    ring = ar[:, None, :, None]
    center = (local * ring).sum(-2) / ring.sum(-2).clamp_min(1)
    offsets = local - center[..., None, :]
    covariance = (offsets * ring).transpose(-1, -2) @ (offsets * ring)
    normal = torch.linalg.eigh(covariance).eigenvectors[..., 0]
    valid = ar.sum(-1) >= 3
    normal = normal * valid[:, None, None]
    if is_rna:
        outward = _norm(offsets)
    else:
        distance = torch.cdist(local, local)
        blocked = (~mask[:, None, None, :]) | torch.eye(mask.shape[1], device=local.device, dtype=torch.bool)
        near = distance.masked_fill(blocked, float("inf")).argmin(-1)
        parent = local.gather(-2, near[..., None].expand(-1,-1,-1,3))
        parent = torch.where((mask.sum(-1)>1)[:,None,None,None],parent,0.)
        outward = _norm(local - parent)
    return outward, center, normal, valid


def _envelope(distance, inner, outer):
    return ((outer - distance) / (outer - inner)).clamp(0, 1).square()


@torch.no_grad()
def make_fields(structure, library, neighbors=12, clash_cutoff: float | tuple[float, float] = 2.35):
    polymers = (structure.protein, structure.rna)
    frames = (protein_backbone_frames(polymers[0].as_mapping()), rna_sugar_frames(polymers[1].as_mapping()))
    backbone = [_backbone(p) for p in polymers]
    templates = ((library.p_coords, library.p_mask, library.p_props),
                 (library.r_coords, library.r_mask, library.r_props))
    probes = (backbone[0][0][:,4], frames[1][0] + 2.6 * frames[1][1][:,:,0])
    fields = []
    for side, polymer in enumerate(polymers):
        origin, axes, valid = frames[side]
        local, atom_mask, atom_props = templates[side]
        xyz, mask, props = backbone[side]
        ox, om, _ = backbone[1 - side]
        probe = probes[side]
        count = min(neighbors,len(ox))
        blocks = []
        for part in probe.split(128):
            distance = _distance(part,ox.flatten(0,1)).view(len(part),*om.shape)
            distance = distance.masked_fill(~om,float("inf")).amin(-1)
            blocks.append(distance.topk(count,largest=False,sorted=True))
        d = torch.cat([part.values for part in blocks])
        index = torch.cat([part.indices for part in blocks])
        points, known = ox[index], om[index] & d.isfinite()[..., None]
        closest = d[:,0]
        gate = _envelope(closest, 3., 6.) if side == 1 else _envelope(closest,4.2,9.5)
        if side == 1:
            ray = _norm(points[:,:,4] - points[:,:,1])
            direction = probe[:,None] - points[:,:,4]
            axial = (direction * ray).sum(-1)
            lateral = (direction - axial[...,None] * ray).norm(dim=-1)
            cone = _envelope(axial, 2., 5.5) * _envelope(lateral, 1.15, 3.5)
            cone *= (axial >= 0) & known[:,:,4]
            gate = torch.maximum(gate, cone.amax(-1))
        gate = gate * valid
        live = torch.where(gate > ACTIVE_GATE)[0]
        conf_ok = valid[:,None,None].expand(-1,local.shape[0],local.shape[1]).clone()
        side_cut = clash_cutoff[side] if isinstance(clash_cutoff, tuple) else clash_cutoff
        if live.numel():
            conf_ok[live] = _allowed_conformers(origin, axes, local, atom_mask,
                (xyz, mask, origin), (ox, om, frames[1 - side][0]), neighbors, live, clash_cutoff=side_cut)
        pair, weight = _pairing(polymer, origin, axes, valid) if side == 1 else (None, None)
        exposed = 1 - .72 * weight if side == 1 else torch.ones_like(gate)
        orient = (_norm(probes[1-side][index] - probe[:,None]) * axes[:,:,0][:,None]).sum(-1)
        if side == 0:
            groups = ((points[:,:,0:3],known[:,:,0:3]),
                      (points[:,:,[10,6,11]],known[:,:,[10,6,11]]),
                      (probes[1][index][:,:,None],
                       frames[1][2][index][:,:,None] & d.isfinite()[:,:,None]))
            emission = _norm(probe-origin)
        else:
            groups = ((points[:,:,[0,3]],known[:,:,[0,3]]),
                      (points[:,:,4:5],known[:,:,4:5]))
            emission = axes[:,:,0]
        vectors=[]
        for group,present in groups:
            diff=group-probe[:,None,None]
            dist=diff.norm(dim=-1)
            weights=torch.exp(-dist/5)*present
            unit=_norm(diff)
            local_direction=torch.einsum("nkaj,nji->nkai",unit,axes)
            axial=(unit*emission[:,None,None]).sum(-1,keepdim=True)
            direction=((torch.cat((local_direction,axial),-1)*weights[...,None]).sum((1,2)) /
                       weights.sum((1,2))[:,None].clamp_min(1e-6))
            centers=dist.new_tensor([3.,4.2,5.6,7.2,9.])
            radial=(torch.exp(-((dist[...,None]-centers)/1.1).square())*present[...,None]).amax((1,2))
            vectors.append(torch.cat((radial,direction),-1))
        if side==1:
            vectors.append(probe.new_zeros((len(probe),9)))
        d_atoms=(points-probe[:,None,None]).norm(dim=-1)
        radii=probe.new_tensor([4.5,6.5,9.])
        burial=((d_atoms[...,None]<=radii)&known[...,None]).sum((1,2)).float().log1p()
        geometry=torch.cat((*vectors,burial,exposed[:,None]),-1)
        primary, center, normal, ring_valid = _template_geometry(local, atom_mask, atom_props, side == 1)
        fields.append(PolymerField(origin, axes, valid, xyz, mask, props, local, atom_mask,
                                   atom_props, conf_ok, index, gate, pair, weight, exposed, geometry,
                                   primary, center, normal, ring_valid, side == 1))
    return tuple(fields)


def _probe(field, ids, xyz, other_xyz, other_props, other_weights, other_outward, other_normal, *, backbone=False):
    directions = other_xyz[:, None, None, None, :, :] - xyz[..., None, :]
    distance = directions.norm(dim=-1)
    direction = _norm(directions)
    near = torch.exp(-((distance - 3.15) / .75).square()) * other_weights[:,None,None,None,:]
    soft = torch.exp(-distance / 4) * other_weights[:,None,None,None,:]
    mask = field.atom_mask[None,:,None,:,None]
    near *= mask
    soft *= mask
    q, eq, donor, acceptor, aromatic = field.atom_props[None,:,None].unbind(-1)
    oq, oeq, od, oa, oar = other_props[:,None,None].unbind(-1)
    out = field.directions(ids)[...,None,:]
    facing = (direction * out).sum(-1).clamp_min(0)
    accept_angle = (-direction * other_outward[:,None,None,None]).sum(-1).clamp_min(0)
    facing *= .35 + .65 * accept_angle if backbone else accept_angle
    if field.is_rna:
        dot = (direction * field.normals(ids)[...,None,None,:]).sum(-1)
    else:
        dot = (direction * other_normal[:,None,None,None]).sum(-1)
    facing *= (1 - dot.square()).clamp(0,1)
    def total(x):
        return x.sum(dim=(-1,-2))
    def product(left,right):
        return left.unsqueeze(-1) * right.unsqueeze(-2)
    hd = near * facing * product(donor, oa)
    ha = near * facing * product(acceptor, od)
    atom_count = field.atom_mask.sum(-1).clamp_min(1)[None,:,None]
    aromatic_count = (field.atom_props[...,4]>0).sum(-1).clamp_min(1)[None,:,None]
    return [
        total(soft) if field.is_rna else total(soft) / atom_count.sqrt(),
        total(F.relu(2.35-distance).square() * mask * other_weights[:,None,None,None,:]),
        total(soft * product(q,oq) / distance.clamp_min(1)),
        total(near * product(eq,oeq)), total(hd), total(ha),
        total(near * (product(donor,od) + product(acceptor,oa))),
        total(soft * product(aromatic,oar)) / (1 if field.is_rna else aromatic_count),
        F.softplus(5 * ((2.2 * (hd + ha).sum(-1)).tanh().sum(-1) - 1.05)) / 5
        if field.is_rna else xyz.new_zeros(xyz.shape[:3]),
    ]


def _stacking(field, partner, ids, k, prob, category, conformer):
    center = field.centers(ids)
    normal = field.normals(ids)
    other_c = (partner.origin[k][...,None,None,:] + torch.einsum("bkij,bkcvj->bkcvi",partner.axes[k],partner.ring_center[category])).flatten(1,3)
    other_n = torch.einsum("bkij,bkcvj->bkcvi",partner.axes[k],partner.ring_normal[category]).flatten(1,3)
    other_mask = partner.ring_valid[category][...,None]
    weights = (prob * other_mask).flatten(1)
    delta = other_c[:,None,None] - center[...,None,:]
    axial = (delta * normal[...,None,:]).sum(-1)
    lateral = (delta - axial[...,None] * normal[...,None,:]).norm(dim=-1)
    alignment = (normal[...,None,:] * other_n[:,None,None]).sum(-1).square()
    score = alignment * torch.exp(-((axial.abs() - 3.45) / .6).square() - (lateral / 2.15).square())
    return (score * weights[:,None,None]).sum(-1) * field.ring_valid[None,:,None]


@torch.no_grad()
def features(field, partner, q, partner_q, ids):
    """Calculate candidate features without retaining geometry activations."""
    if field.partner_blind:
        # Retain the constant task gate. All-zero rows disable both heads.
        blind = field.origin.new_zeros((len(ids), *field.local.shape[:2], FEATURE_COUNT))
        blind[..., 20] = 1.0
        return blind
    k = field.opposing[ids]
    xyz = field.atom_positions(ids)
    bk = partner.coords[k]
    bprops = partner.props.repeat(k.shape[1],1)[None].expand(len(ids),-1,-1)
    parents = [2,2,3,4,5,6,5,7,7,8,9,6] if partner.is_rna else [1,0,1,2,1]
    backbone_out = _norm(bk-bk[:,:,parents])
    backbone_out *= partner.mask[k][:,:,parents,None]
    backbone = _probe(field, ids, xyz, bk.flatten(1,2), bprops, partner.mask[k].flatten(1),
                      backbone_out.flatten(1,2), torch.zeros_like(backbone_out.flatten(1,2)),backbone=True)
    lookup = partner_q[k] if partner_q.ndim==2 else partner_q[torch.arange(len(ids),device=ids.device)[:,None],k]
    mass, category = lookup.topk(PARTNER_CATEGORIES,dim=-1)
    mass = mass / mass.sum(-1,keepdim=True)
    hood = k[...,None]
    supported = partner.conformer_ok[hood,category]
    conformer = torch.arange(partner.local.shape[1],device=ids.device)
    axes = partner.axes[k]
    rot = partner.origin[k][...,None,None,None,:] + torch.einsum("bkij,bkcvaj->bkcvai",axes,partner.local[category])
    prob = mass[...,None] * supported / supported.sum(-1,keepdim=True).clamp_min(1)
    weights = (prob[...,None] * partner.atom_mask[category][...,None,:]).flatten(1)
    active = weights > 1e-3
    width = max(1, int(active.sum(-1).amax()))
    take = active.to(torch.int8).topk(width, sorted=False).indices
    def pack(array):
        return array.gather(1,take[...,None].expand(-1,-1,array.shape[-1]))
    props = partner.atom_props[category][...,None,:,:].expand(*rot.shape[:-1],5).flatten(1,4)
    normals = torch.einsum("bkij,bkcvj->bkcvi",axes,partner.ring_normal[category])[...,None,:].expand_as(rot).flatten(1,4)
    expected = _probe(field, ids, xyz, pack(rot.flatten(1,4)), pack(props),
                      weights.gather(1,take) * active.gather(1,take),
                      pack(torch.einsum("bkij,bkcvaj->bkcvai",axes,partner.outward[category]).flatten(1,4)), pack(normals))
    entropy = -(lookup * lookup.clamp_min(1e-8).log()).sum(-1).mean(-1)
    certainty = 1 - entropy / math.log(partner_q.shape[-1])
    shape = xyz.shape[:3]
    expand = lambda v: v[:,None,None].expand(shape)
    pair_conf = xyz.new_zeros(len(ids))
    wc = xyz.new_zeros(shape)
    if field.pair is not None:
        pair_conf = field.pair_weight[ids]
        matrix = xyz.new_tensor([[-1,-1,-1,1],[-1,-1,1,-1],[-1,1,-1,.35],[1,-1,.35,-1]])
        pair_q = q[field.pair[ids]] if q.ndim==2 else q[torch.arange(len(ids),device=ids.device),field.pair[ids]]
        pair_certain = 1 + (pair_q * pair_q.clamp_min(1e-8).log()).sum(-1) / math.log(4)
        wc = (pair_q @ matrix.T)[...,None].expand(shape) * (pair_conf * pair_certain)[:,None,None]
    stacked = _stacking(field,partner,ids,k,prob,category,conformer)
    if not field.is_rna:
        count = field.atom_mask.sum(-1).float()
        relative = (count-count.mean()) / count.std().clamp_min(1)
        # Replace two protein-only dead/redundant channels and append the
        # burial-volume channel while keeping the RNA feature layout intact.
        feasible = field.conformer_ok[ids].float().mean(-1)
        backbone[-1] = feasible[...,None].expand(shape)
        cb = field.coords[ids,4]
        dist = (bk[:,:,:3]-cb[:,None,None]).norm(dim=-1)
        potential = (torch.exp(-((dist-4.)/2.4).square())*partner.mask[k][:,:,:3] *
                     (-partner.props[:3,0]).clamp_min(0)).sum((1,2))
        charge = xyz.new_tensor([{"K":1,"R":1,"H":.4,"D":-1,"E":-1}.get(aa,0) for aa in PROTEIN_ALPHABET])
        expected[-1] = (potential[:,None,None]*charge[None,:,None]).expand(shape)
        burial_volume = (field.geometry[ids,27,None,None]*relative[None,:,None]).expand(shape)
    if not field.is_rna:
        wc = burial_volume
    return torch.stack(backbone + expected + [stacked,expand(certainty),expand(field.gate[ids]),wc,
                           expand(pair_conf),expand(field.geometry[ids,5])],dim=-1)


@torch.no_grad()
def pose_features(field: PolymerField, partner: PolymerField, ids: torch.Tensor):
    """Exact SE(3)-invariant pairwise frame pose features between query sites and K opposing partner sites."""
    k = field.opposing[ids]
    orig_i = field.origin[ids]
    axes_i = field.axes[ids]
    orig_k = partner.origin[k]
    axes_k = partner.axes[k]
    diff = orig_k - orig_i[:, None, :]
    dist = diff.norm(dim=-1)
    valid = field.valid[ids][:, None] & partner.valid[k] & (dist < 16.0)
    unit = _norm(diff)
    dir_in_i = torch.einsum("nkj,nji->nki", unit, axes_i)
    dir_in_k = torch.einsum("nkj,nkji->nki", -unit, axes_k)
    rel_rot = torch.einsum("nji,nkjm->nkim", axes_i, axes_k).flatten(-2, -1)
    centers = dist.new_tensor([2.8, 3.8, 4.8, 6.0, 7.2, 8.6, 10.2, 12.0])
    rbf = torch.exp(-((dist[..., None] - centers) / 1.15).square())
    pose = torch.cat((rbf, dir_in_i, dir_in_k, rel_rot), dim=-1) * valid[..., None]
    return pose, valid
