"""Geometry-only features -> unary corrections + shared AA/base factors."""
from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import nn
from .geometry import InterfaceGraph
from .factors import FactorTables, double_center
from .chemistry import protein_descriptors,rna_descriptors
from .vendor.set_transformer import SAB


@dataclass
class AdapterConfig:
    protein_hidden: int = 128
    rna_hidden: int = 128
    hidden: int = 96
    candidate_dim: int = 8  # embedding dimension, NOT matrix rank (centered J rank <=3)
    local_context: str = 'mean' # none, mean, set
    use_hidden: bool = True
    chemistry: bool = True
    radius: float = 16.0
    use_geometry: bool = True
    use_coupling: bool = True
    contact_aux_classes: int = 0
    independent_residual_gates: bool = False


def grouped_sum(x, index, n):
    return x.new_zeros((n,x.shape[-1])).index_add(0,index,x)


def grouped_mean(x,index,n):
    degree = torch.bincount(index,minlength=n).to(x.dtype).clamp_min(1)
    return grouped_sum(x,index,n)/degree[:,None]


class InterfaceAdapter(nn.Module):
    def __init__(self, feature_dim: int, config: AdapterConfig):
        super().__init__()
        self.config = config
        d = config.hidden
        if config.local_context not in ('none','mean','set'):
            raise ValueError('Unknown local_context mode')
        if config.radius <= 0 or d < 4 or config.candidate_dim < 1:
            raise ValueError('Invalid adapter dimensions/radius')
        self.hp = nn.Sequential(nn.LayerNorm(config.protein_hidden),nn.Linear(config.protein_hidden,d)) if config.use_hidden else None
        self.hr = nn.Sequential(nn.LayerNorm(config.rna_hidden),nn.Linear(config.rna_hidden,d)) if config.use_hidden else None
        self.edge = nn.Sequential(nn.Linear(feature_dim+(2*d if config.use_hidden else 0),d),nn.SiLU(),nn.LayerNorm(d),nn.Linear(d,d),nn.SiLU())
        if config.local_context == 'mean':
            self.context = nn.Sequential(nn.Linear(3*d,d),nn.SiLU(),nn.Linear(d,d))
        elif config.local_context == 'set':
            self.context = SAB(d,d,4,ln=True)
        else:
            self.context = None
        self.gate = nn.Linear(d,1)
        # These gates scale the FINAL unary correction, not normalized edge
        # features. Zero logits => 2*sigmoid(0)=1 (neutral warm start).
        self.protein_gate = nn.Linear(d,1) if config.independent_residual_gates else None
        self.rna_gate = nn.Linear(d,1) if config.independent_residual_gates else None
        for layer in (self.protein_gate,self.rna_gate):
            if layer is not None:
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)
        self.unary_p = nn.Sequential(nn.Linear(d+1,d),nn.SiLU(),nn.Linear(d,20))
        self.unary_r = nn.Sequential(nn.Linear(d+1,d),nn.SiLU(),nn.Linear(d,4))
        cd = config.candidate_dim
        self.a_embed = nn.Parameter(torch.randn(20,cd)*0.1) if config.use_coupling else None
        self.b_embed = nn.Parameter(torch.randn(4,cd)*0.1) if config.use_coupling else None
        self.register_buffer('p_chem',protein_descriptors())
        self.register_buffer('r_chem',rna_descriptors())
        if config.chemistry and not config.use_coupling:
            raise ValueError('chemistry requires use_coupling=True; it only parameterizes J')
        self.chem_p = nn.Linear(self.p_chem.shape[1],cd,bias=False) if config.chemistry else None
        self.chem_r = nn.Linear(self.r_chem.shape[1],cd,bias=False) if config.chemistry else None
        # A late-enabled chemistry branch MUST preserve learned J on step zero.
        for layer in (self.chem_p,self.chem_r):
            if layer is not None:
                nn.init.zeros_(layer.weight)
        self.pair_coeff = nn.Linear(d,cd*cd) if config.use_coupling else None
        if config.contact_aux_classes not in (0,3):
            raise ValueError('contact_aux_classes must be 0 or 3')
        self.contact_head = nn.Linear(d,config.contact_aux_classes) if config.contact_aux_classes else None
        # Only final linear layers zeroed. Never zero both bilinear embeddings.
        for layer in (self.unary_p[-1],self.unary_r[-1],self.pair_coeff):
            if layer is None:
                continue
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def _set_context(self,x,index):
        if not index.numel():
            # Keep all optional SAB parameters in autograd, including no-edge DDP batches.
            return x+sum(p.sum()*0 for p in self.context.parameters())
        # Group equal-size neighborhoods; no padded tokens reach upstream SAB.
        sorted_edges = torch.argsort(index,stable=True)
        _,counts = torch.unique_consecutive(index[sorted_edges],return_counts=True)
        starts = torch.cat([counts.new_zeros(1),counts.cumsum(0)[:-1]])
        out = torch.zeros_like(x)
        for count in counts.unique().tolist():
            group_starts = starts[counts==count]
            ids = sorted_edges[group_starts[:,None]+torch.arange(count,device=x.device)]
            y = self.context(x[ids])
            out = out.index_copy(0,ids.flatten(),y.reshape(-1,x.shape[-1]))
        return out

    def forward(self, graph: InterfaceGraph, hp: torch.Tensor, hr: torch.Tensor):
        c = self.config
        x = [graph.features]
        if c.use_hidden:
            if hp.shape != (graph.n_p,c.protein_hidden) or hr.shape != (graph.n_r,c.rna_hidden):
                raise ValueError('Frozen hidden-state dimensions disagree with adapter config')
            x.extend([self.hp(hp)[graph.p],self.hr(hr)[graph.r]])
        e = self.edge(torch.cat(x,dim=-1))
        if c.local_context == 'mean':
            cp = grouped_mean(e,graph.p,graph.n_p)
            cr = grouped_mean(e,graph.r,graph.n_r)
            e = e+self.context(torch.cat([e,cp[graph.p],cr[graph.r]],dim=-1))
        elif c.local_context == 'set':
            e = e+0.5*(self._set_context(e,graph.p)+self._set_context(e,graph.r))
        # Smooth cutoff and symmetric degree scale. One gate per physical edge.
        dp = torch.bincount(graph.p,minlength=graph.n_p).float()
        dr = torch.bincount(graph.r,minlength=graph.n_r).float()
        cutoff = (1-(graph.distance/c.radius).clamp(0,1)**2)**2
        degree_scale=(dp[graph.p]*dr[graph.r]).clamp_min(1).sqrt()
        weight = torch.sigmoid(self.gate(e).squeeze(-1).float())*cutoff/degree_scale
        # Preserve the existing geometry aggregation in both directions.
        # Previous code gated edge weights and then divided by their sum;
        # that normalization canceled the claimed residual attenuation.
        gp = grouped_sum(e*weight[:,None],graph.p,graph.n_p)
        gr = grouped_sum(e*weight[:,None],graph.r,graph.n_r)
        sp = grouped_sum(weight[:,None],graph.p,graph.n_p)
        sr = grouped_sum(weight[:,None],graph.r,graph.n_r)
        up = self.unary_p(torch.cat([gp/sp.clamp_min(1e-8),torch.log1p(sp)],-1)).float()
        ur = self.unary_r(torch.cat([gr/sr.clamp_min(1e-8),torch.log1p(sr)],-1)).float()
        if c.independent_residual_gates:
            # Per-edge outputs are pooled to a per-target scalar AFTER the
            # unary head. Neutral at zero initialization; can genuinely close.
            pbeta=grouped_sum((weight*(2*torch.sigmoid(self.protein_gate(e).squeeze(-1).float())))[:,None],
                              graph.p,graph.n_p)/sp.clamp_min(1e-8)
            rbeta=grouped_sum((weight*(2*torch.sigmoid(self.rna_gate(e).squeeze(-1).float())))[:,None],
                              graph.r,graph.n_r)/sr.clamp_min(1e-8)
            up=up*pbeta
            ur=ur*rbeta
        # A zero-degree node must have EXACTLY zero correction, including biases.
        up = (up-up.mean(-1,keepdim=True))*(dp>0)[:,None]*float(c.use_geometry)
        ur = (ur-ur.mean(-1,keepdim=True))*(dr>0)[:,None]*float(c.use_geometry)
        if c.use_coupling:
            a = self.a_embed+(self.chem_p(self.p_chem) if self.chem_p is not None else 0)
            b = self.b_embed+(self.chem_r(self.r_chem) if self.chem_r is not None else 0)
            coeff = self.pair_coeff(e).reshape(-1,c.candidate_dim,c.candidate_dim)
            j = double_center(torch.einsum('ad,edk,bk->eab',a,coeff,b))*weight[:,None,None]
        else:
            j=e.new_zeros((e.shape[0],20,4))
        contact_logits = self.contact_head(e).float() if self.contact_head is not None else None
        return FactorTables(up,ur,j,graph.p,graph.r,contact_logits)

    def parameter_count(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def parameter_report(self):
        """Report instantiated trainable parameters; disabled branches do not exist."""
        groups={'shared':('hp','hr','edge','context','gate','protein_gate','rna_gate'),
                'unary':('unary_p','unary_r'),
                'coupling':('a_embed','b_embed','pair_coeff','chem_p','chem_r'),
                'contact_aux':('contact_head',)}
        report={}
        for group,prefixes in groups.items():
            report[group]=sum(p.numel() for name,p in self.named_parameters()
                              if p.requires_grad and any(name==q or name.startswith(q+'.') for q in prefixes))
        report['effective_trainable']=sum(report.values())
        return report
