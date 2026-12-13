import math

import torch
from torch import nn
import torch.nn.functional as F

from .physics import FEATURE_COUNT, GEOMETRY_COUNT


def center(x):
    return x - x.mean(-2, keepdim=True)


def zero(layer):
    nn.init.zeros_(layer.weight)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


class ConformerPool(nn.Module):
    def __init__(self, peak=False):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(FEATURE_COUNT, 24), nn.SiLU(), nn.Linear(24, 1))
        self.peak = peak
        self.temperature = nn.Parameter(torch.zeros(()))

    def forward(self, features, valid):
        scores = self.score(features).squeeze(-1) / (F.softplus(self.temperature) + .2)
        probs = scores.masked_fill(~valid, -1e4).softmax(-1) * valid
        pooled = (probs[..., None] * features).sum(-2)
        if self.peak:
            peak = features.masked_fill(~valid[...,None],-6.).amax(-2)
            pooled = .5*(pooled + peak*valid.any(-1)[...,None])
        return pooled


class Adapter(nn.Module):
    def __init__(self, shared=True, hidden=128, shift=.28, logit_cap=2.0, *, rna=False):
        super().__init__()
        self.rna = rna
        self.pool = ConformerPool(peak=not rna)
        self.register_buffer("geom_scale",torch.ones(1,GEOMETRY_COUNT))
        self.register_buffer("feat_scale", torch.ones(1, FEATURE_COUNT))
        width = 24 if shared else 20
        self.trunk = nn.Sequential(nn.Linear(2 * FEATURE_COUNT + 4 + (GEOMETRY_COUNT if shared else 0), width), nn.SiLU(),
                                   nn.Linear(width, 32), nn.SiLU())
        self.geometry_trunk = None if shared else nn.Sequential(nn.Linear(GEOMETRY_COUNT, 20), nn.SiLU(),
                                                                nn.Linear(20, 64), nn.SiLU())
        self.node = nn.Linear(hidden, 16) 
        self.node_head = zero(nn.Linear(80, hidden))
        self.logit_head = zero(nn.Linear(32, 1, bias=False))
        self.shift, self.logit_cap = shift, logit_cap
        self.pivot, self.strength = (.66,.72) if rna else (.80,.45)

    @torch.no_grad()
    def fit_scale(self, rms):
        if rms.shape != self.feat_scale.shape or not torch.isfinite(rms).all():
            raise ValueError("invalid candidate-shared feature scale")
        self.feat_scale.copy_(rms.clamp_min(.05))

    def forward(self, features, valid, h, logits, belief, gate, geometry=None, exposed=None, *, candidate_only=False):
        if geometry is not None:
            geometry = (geometry/self.geom_scale).clamp(-6,6)
        normalized = (features / self.feat_scale).clamp(-6, 6)
        pooled = self.pool(normalized, valid)
        probability = logits.detach().softmax(-1)
        logp = logits.detach().log_softmax(-1)
        margin = (logits.detach() - logits.detach().amax(-1, keepdim=True)).clamp(-8, 0)
        entropy = -(probability * logp).sum(-1, keepdim=True) / math.log(logits.shape[-1])
        context = torch.stack([belief, logp.clamp(-8, 0) / 4, margin / 4,
                               entropy.expand_as(probability)], dim=-1)
        inputs = torch.cat([pooled, center(pooled), context], dim=-1)
        if self.geometry_trunk is None:
            if geometry is None:
                geometry = h.new_zeros((len(h),GEOMETRY_COUNT))
            inputs = torch.cat((inputs,geometry[:,None].expand(-1,inputs.shape[1],-1)),dim=-1)
        encoded = self.trunk(inputs)
        raw = self.logit_head(center(encoded)).squeeze(-1)
        logits_update = self.logit_cap * torch.tanh(raw / self.logit_cap)
        logits_update = logits_update - logits_update.mean(-1, keepdim=True)
        p_max = probability.amax(dim=-1)
        shield = (1 - self.strength * ((p_max - self.pivot) / (1 - self.pivot)).relu().square())
        protection = shield.clamp(1 - self.strength, 1.) * gate
        if exposed is not None:
            protection = protection * exposed
        active = features.abs().amax(dim=(-1, -2, -3)) > 0
        logits_update = logits_update * (protection * active)[:,None]
        if candidate_only:
            return None, logits_update
        if self.geometry_trunk is None:
            weighted = (encoded * belief[...,None]).sum(-2)
            embedded = self.node(F.layer_norm(h.detach(), (h.shape[-1],)))
            node_input = torch.cat((weighted,encoded.mean(-2),embedded),dim=-1)
        else:
            node_input = self.geometry_trunk(geometry)
            node_input = torch.cat((node_input,self.node(F.layer_norm(h.detach(),(h.shape[-1],)))),-1)
        node_update = self.node_head(node_input)
        cap = (self.shift * h.detach().norm(dim=-1, keepdim=True) / math.sqrt(h.shape[-1])).clamp_min(1e-5)
        node_update = cap * torch.tanh(node_update / cap) * (protection if self.rna else gate)[:,None]
        return node_update * active[:,None], logits_update
