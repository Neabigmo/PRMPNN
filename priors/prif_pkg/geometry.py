"""Sparse sequence-neutral interface geometry. No labels enter this module."""
from __future__ import annotations
from dataclasses import dataclass, asdict
import numpy as np
import torch
from torch.nn import functional as F
from scipy.spatial import cKDTree
from .schema import Backbone,ATOM_INDEX
from .vendor.mpnn import virtual_cb


@dataclass(frozen=True)
class GeometryConfig:
    radius: float = 16.0
    top_k: int = 12
    rbf_bins: int = 16
    rbf_max: float = 24.0
    distance_chunk: int = 4096
    rna_virtual_anchor: bool = False
    rna_group_channels: bool = False
    rna_local_geometry: bool = False
    feature_version: str = 'v3_rna_geometry_1'

    def validate(self):
        if self.radius <= 0 or self.top_k < 1 or self.rbf_bins < 2 or self.rbf_max <= 0 or self.distance_chunk < 1:
            raise ValueError('Invalid geometry configuration')
        return self

    @property
    def feature_dim(self):
        pairs=5*(9 if self.rna_virtual_anchor else 8)
        grouped=3*(self.rbf_bins+2) if self.rna_group_channels else 0
        local=6 if self.rna_local_geometry else 0
        return pairs*self.rbf_bins+pairs+6+9+2+2+grouped+local


@dataclass
class InterfaceGraph:
    p: torch.Tensor
    r: torch.Tensor
    features: torch.Tensor
    distance: torch.Tensor
    n_p: int
    n_r: int

    def to(self, device):
        return InterfaceGraph(self.p.to(device),self.r.to(device),self.features.to(device),
                              self.distance.to(device),self.n_p,self.n_r)

    def state(self):
        return {k:getattr(self,k) for k in ('p','r','features','distance','n_p','n_r')}

    @property
    def edges(self):
        return self.p.numel()


def frame(origin, first, second):
    x_raw = first-origin
    y_raw = second-origin
    x = F.normalize(x_raw, dim=-1, eps=1e-8)
    y_orth = y_raw-(y_raw*x).sum(-1,keepdim=True)*x
    y = F.normalize(y_orth, dim=-1, eps=1e-8)
    z = torch.cross(x,y,dim=-1)
    valid = (x_raw.norm(dim=-1)>1e-6) & (y_orth.norm(dim=-1)>1e-6)
    R = torch.stack([x,y,z],dim=-1)  # columns; row-vector global @ R -> local
    return R*valid[:,None,None], valid


def virtual_na_base_anchor(o4prime,c1prime,c2prime):
    """Sequence-neutral NA-MPNN virtual base-attachment direction anchor."""
    b=c1prime-o4prime
    c=c2prime-c1prime
    a=torch.cross(b,c,dim=-1)
    return -0.56967352*a+0.51055973*b-0.53122153*c+c1prime


def backbone_anchors(b: Backbone,include_na_virtual=False):
    x, m = b.coords, b.atom_mask
    if b.kind == 'protein':
        anchors = torch.cat([x[:,:4],virtual_cb(x[:,:4])[:,None]],dim=1)
        mask = torch.cat([m[:,:4],m[:,:3].all(-1,keepdim=True)],dim=1)
        basis, valid = frame(x[:,1],x[:,2],x[:,0])
        center = x[:,1]
    else:
        ids = [6,4,5,15,9,10,14,12]  # P,OP1,OP2,C1',C4',O4',O2',O3'
        anchors, mask = x[:,ids],m[:,ids]
        if include_na_virtual:
            needed=[ATOM_INDEX["O4'"],ATOM_INDEX["C1'"],ATOM_INDEX["C2'"]]
            nna=virtual_na_base_anchor(x[:,needed[0]],x[:,needed[1]],x[:,needed[2]])
            nna_mask=m[:,needed].all(-1)
            anchors=torch.cat([anchors,nna[:,None]],1)
            mask=torch.cat([mask,nna_mask[:,None]],1)
        basis, valid = frame(x[:,15],x[:,10],x[:,13])
        valid=valid&m[:,[15,10,13]].all(-1)
        basis=basis*valid[:,None,None]
        center = x[:,15]
    return anchors, mask, basis, valid, center


def _rbf(distances,cfg):
    centers=torch.linspace(0.,cfg.rbf_max,cfg.rbf_bins,device=distances.device,dtype=distances.dtype)
    width=cfg.rbf_max/(cfg.rbf_bins-1)
    return torch.exp(-((distances[...,None]-centers)/width)**2)


def _rna_anchor_groups(rna: Backbone):
    x,m=rna.coords,rna.atom_mask
    names=(("P","OP1","OP2"),("C1'","C2'","C3'","C4'","O2'","O3'","O4'"))
    groups=[]
    for group in names:
        ids=[ATOM_INDEX[name] for name in group]
        groups.append((x[:,ids],m[:,ids]))
    ids=[ATOM_INDEX["O4'"],ATOM_INDEX["C1'"],ATOM_INDEX["C2'"]]
    nna=virtual_na_base_anchor(x[:,ids[0]],x[:,ids[1]],x[:,ids[2]])
    groups.append((nna[:,None],m[:,ids].all(-1,keepdim=True)))
    return groups


def _masked_group_features(pa,pm,rna_groups,p,r,cfg):
    out=[]
    for coords,mask in rna_groups:
        valid=pm[p,:,None]&mask[r,None,:]
        d=(pa[p,:,None]-coords[r,None,:]).norm(dim=-1)
        safe=torch.where(valid,d,torch.full_like(d,float('inf')))
        minimum=safe.flatten(1).min(-1).values
        available=valid.flatten(1).any(-1)
        minimum=torch.where(available,minimum,torch.zeros_like(minimum))
        out.extend([_rbf(minimum,cfg)*available[:,None],
                    (minimum/cfg.rbf_max).clamp(max=2)[:,None],available[:,None].float()])
    return torch.cat(out,-1)


def _dihedral(a,b,c,d):
    b0=b-a;b1=c-b;b2=d-c
    b1n=F.normalize(b1,dim=-1,eps=1e-8)
    v=b0-(b0*b1n).sum(-1,keepdim=True)*b1n
    w=b2-(b2*b1n).sum(-1,keepdim=True)*b1n
    angle=torch.atan2((torch.cross(b1n,v,dim=-1)*w).sum(-1),(v*w).sum(-1))
    valid=(b1.norm(dim=-1)>1e-6)&(v.norm(dim=-1)>1e-6)&(w.norm(dim=-1)>1e-6)
    return angle,valid


def rna_local_geometry(rna: Backbone):
    """Two sequence-neutral pseudo-torsions as sin/cos plus validity masks."""
    x,m=rna.coords,rna.atom_mask;n=rna.n
    P=x[:,ATOM_INDEX['P']];C4=x[:,ATOM_INDEX["C4'"]];C1=x[:,ATOM_INDEX["C1'"]]
    ids=[ATOM_INDEX["O4'"],ATOM_INDEX["C1'"],ATOM_INDEX["C2'"]]
    nna=virtual_na_base_anchor(x[:,ids[0]],x[:,ids[1]],x[:,ids[2]])
    nna_ok=m[:,ids].all(-1)
    eta=x.new_zeros(n);eta_ok=torch.zeros(n,dtype=torch.bool,device=x.device)
    if n>2:
        contiguous=((rna.chain_labels[:-2]==rna.chain_labels[1:-1])&
                    (rna.chain_labels[1:-1]==rna.chain_labels[2:])&
                    (rna.residue_idx[1:-1]-rna.residue_idx[:-2]==1)&
                    (rna.residue_idx[2:]-rna.residue_idx[1:-1]==1))
        ok=contiguous&m[:-2,ATOM_INDEX["C4'"]]&m[1:-1,ATOM_INDEX['P']]&m[1:-1,ATOM_INDEX["C4'"]]&m[2:,ATOM_INDEX['P']]
        eta_value,eta_geometry=_dihedral(C4[:-2],P[1:-1],C4[1:-1],P[2:])
        eta[1:-1]=eta_value;eta_ok[1:-1]=ok&eta_geometry
    base_ok=m[:,ATOM_INDEX['P']]&m[:,ATOM_INDEX["C4'"]]&m[:,ATOM_INDEX["C1'"]]&nna_ok
    base,base_geometry=_dihedral(P,C4,C1,nna)
    base_ok=base_ok&base_geometry
    return torch.stack([eta.sin()*eta_ok,eta.cos()*eta_ok,eta_ok.float(),
                        base.sin()*base_ok,base.cos()*base_ok,base_ok.float()],-1)


def _knn_union(pc: torch.Tensor, rc: torch.Tensor, cfg: GeometryConfig):
    """Union of per-endpoint top-k radius neighbors, stored once per pair.

    Each endpoint contributes at most k proposals. Union degree can exceed k;
    falsely claiming a per-node hard cap would be incorrect. CPU KD trees avoid
    constructing the full Np x Nr matrix. Deterministic distance/index tie-break.
    """
    p = pc.detach().double().cpu().numpy()
    r = rc.detach().double().cpu().numpy()
    pairs = set()
    for src, dst, reverse in [(p,r,False),(r,p,True)]:
        tree = cKDTree(dst)
        distances, inds = tree.query(src, k=min(cfg.top_k,len(dst)), distance_upper_bound=cfg.radius, workers=1)
        if distances.ndim == 1:
            distances, inds = distances[:,None],inds[:,None]
        for i in range(len(src)):
            for d,j in sorted(zip(distances[i],inds[i]), key=lambda v:(v[0],v[1])):
                if np.isfinite(d) and j<len(dst) and d<=cfg.radius:
                    pairs.add((int(j),i) if reverse else (i,int(j)))
    pairs = sorted(pairs)
    if not pairs:
        return torch.empty(0,dtype=torch.long,device=pc.device),torch.empty(0,dtype=torch.long,device=pc.device)
    t = torch.tensor(pairs,dtype=torch.long,device=pc.device)
    return t[:,0],t[:,1]


def build_graph(protein: Backbone, rna: Backbone, cfg: GeometryConfig) -> InterfaceGraph:
    cfg.validate()
    if protein.coords.device != rna.coords.device:
        raise ValueError('Both backbones must be on the same device')
    pa, pm, pf, pv, pc = backbone_anchors(protein)
    ra, rm, rf, rv, rc = backbone_anchors(rna,cfg.rna_virtual_anchor)
    groups=_rna_anchor_groups(rna) if cfg.rna_group_channels else None
    local_r=rna_local_geometry(rna) if cfg.rna_local_geometry else None
    ip, ir = _knn_union(pc,rc,cfg)
    E = ip.numel()
    if E == 0:
        return InterfaceGraph(ip,ir,pc.new_zeros((0,cfg.feature_dim)),pc.new_zeros(0),protein.n,rna.n)
    degp = torch.bincount(ip,minlength=protein.n).float()
    degr = torch.bincount(ir,minlength=rna.n).float()
    features, distances = [],[]
    for start in range(0,E,cfg.distance_chunk):
        p,r = ip[start:start+cfg.distance_chunk], ir[start:start+cfg.distance_chunk]
        pair_mask = pm[p,:,None]&rm[r,None,:]
        D = (pa[p,:,None]-ra[r,None,:]).norm(dim=-1)
        rbf = _rbf(D,cfg)*pair_mask[...,None]
        displacement = rc[r]-pc[p]
        dist = displacement.norm(dim=-1)
        direction = F.normalize(displacement,dim=-1,eps=1e-8)
        pdir = torch.einsum('ei,eij->ej',direction,pf[p])
        rdir = torch.einsum('ei,eij->ej',-direction,rf[r])
        rotation = pf[p].transpose(-1,-2)@rf[r]
        parts=[rbf.flatten(1),pair_mask.flatten(1).float(),pdir,rdir,rotation.flatten(1),
               pv[p,None].float(),rv[r,None].float(),
               torch.log1p(degp[p,None]),torch.log1p(degr[r,None])]
        if groups is not None: parts.append(_masked_group_features(pa,pm,groups,p,r,cfg))
        if local_r is not None: parts.append(local_r[r])
        f=torch.cat(parts,dim=-1)
        features.append(f)
        distances.append(dist)
    out = InterfaceGraph(ip,ir,torch.cat(features),torch.cat(distances),protein.n,rna.n)
    if out.features.shape[1] != cfg.feature_dim or not torch.isfinite(out.features).all():
        raise ValueError('Invalid geometric feature tensor')
    return out
