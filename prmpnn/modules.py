import math

import torch
from torch import nn
import torch.nn.functional as F

from .physics import FEATURE_COUNT, GEOMETRY_COUNT


def center(x: torch.Tensor) -> torch.Tensor:
    return x - x.mean(-2, keepdim=True)


def zero(layer: nn.Linear) -> nn.Linear:
    nn.init.zeros_(layer.weight)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


class ConformerPool(nn.Module):
    """Temperature-scaled attention pooling across collision-free candidate conformers."""

    def __init__(self, peak: bool = False):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(FEATURE_COUNT, 24), nn.SiLU(), nn.Linear(24, 1))
        self.peak = peak
        self.temperature = nn.Parameter(torch.zeros(()))

    def forward(self, features: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        scores = self.score(features).squeeze(-1) / (F.softplus(self.temperature) + 0.2)
        probs = scores.masked_fill(~valid, -1e4).softmax(-1) * valid
        pooled = (probs[..., None] * features).sum(-2)
        if self.peak:
            peak = features.masked_fill(~valid[..., None], -6.0).amax(-2)
            pooled = 0.5 * (pooled + peak * valid.any(-1)[..., None])
        return pooled


class Adapter(nn.Module):
    """Unified conformer-physics encoder with Dueling node-state and candidate-logit heads."""

    def __init__(self, hidden: int = 128, shift: float = 0.28, logit_cap: float = 2.0, *, rna: bool = False):
        super().__init__()
        self.rna = rna
        self.pool = ConformerPool(peak=not rna)
        self.register_buffer("geom_scale", torch.ones(1, GEOMETRY_COUNT))
        self.register_buffer("feat_scale", torch.ones(1, FEATURE_COUNT))
        in_dim = 2 * FEATURE_COUNT + 4 + GEOMETRY_COUNT
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, 24), nn.SiLU(),
            nn.Linear(24, 32), nn.SiLU(),
        )
        self.node = nn.Linear(hidden, 16)
        self.node_head = zero(nn.Linear(80, hidden))
        self.logit_head = zero(nn.Linear(32, 1, bias=False))
        self.shift, self.logit_cap = shift, logit_cap
        self.pivot, self.strength = (0.66, 0.72) if rna else (0.80, 0.45)

    @torch.no_grad()
    def fit_scale(self, rms: torch.Tensor) -> None:
        if rms.shape != self.feat_scale.shape or not torch.isfinite(rms).all():
            raise ValueError("invalid candidate-shared feature scale")
        self.feat_scale.copy_(rms.clamp_min(0.05))

    def forward(self, features: torch.Tensor, valid: torch.Tensor, h: torch.Tensor,
                logits: torch.Tensor, belief: torch.Tensor, gate: torch.Tensor,
                geometry: torch.Tensor | None = None, exposed: torch.Tensor | None = None, *,
                candidate_only: bool = False):
        if geometry is None:
            geometry = h.new_zeros((len(h), GEOMETRY_COUNT))
        else:
            geometry = (geometry / self.geom_scale).clamp(-6.0, 6.0)
        normalized = (features / self.feat_scale).clamp(-6.0, 6.0)
        pooled = self.pool(normalized, valid)

        probability = logits.detach().softmax(-1)
        logp = logits.detach().log_softmax(-1)
        margin = (logits.detach() - logits.detach().amax(-1, keepdim=True)).clamp(-8.0, 0.0)
        entropy = -(probability * logp).sum(-1, keepdim=True) / math.log(logits.shape[-1])
        context = torch.stack([
            belief, logp.clamp(-8.0, 0.0) / 4.0, margin / 4.0, entropy.expand_as(probability)
        ], dim=-1)

        geom_expanded = geometry[:, None].expand(-1, pooled.shape[1], -1)
        inputs = torch.cat([pooled, center(pooled), context, geom_expanded], dim=-1)
        encoded = self.trunk(inputs)

        raw = self.logit_head(center(encoded)).squeeze(-1)
        logits_update = self.logit_cap * torch.tanh(raw / self.logit_cap)
        logits_update = logits_update - logits_update.mean(-1, keepdim=True)

        p_max = probability.amax(dim=-1)
        shield = 1.0 - self.strength * ((p_max - self.pivot) / (1.0 - self.pivot)).relu().square()
        protection = shield.clamp(1.0 - self.strength, 1.0) * gate
        if exposed is not None:
            protection = protection * exposed
        active = features.abs().amax(dim=(-1, -2, -3)) > 0
        logits_update = logits_update * (protection * active)[:, None]
        if candidate_only:
            return None, logits_update

        weighted = (encoded * belief[..., None]).sum(-2)
        embedded = self.node(F.layer_norm(h.detach(), (h.shape[-1],)))
        node_input = torch.cat((weighted, encoded.mean(-2), embedded), dim=-1)
        node_update = self.node_head(node_input)
        cap = (self.shift * h.detach().norm(dim=-1, keepdim=True) / math.sqrt(h.shape[-1])).clamp_min(1e-5)
        node_update = cap * torch.tanh(node_update / cap) * (protection if self.rna else gate)[:, None]
        return node_update * active[:, None], logits_update
