import math

import torch
from torch import nn
import torch.nn.functional as F

from .physics import FEATURE_COUNT, GEOMETRY_COUNT, POSE_COUNT


def center(x: torch.Tensor) -> torch.Tensor:
    return x - x.mean(-2, keepdim=True)


def zero(layer: nn.Linear) -> nn.Linear:
    nn.init.zeros_(layer.weight)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


class ConformerPool(nn.Module):
    """Temperature-scaled attention pooling across collision-free candidate conformers."""

    def __init__(self, peak: bool = False, width: int = 24):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(FEATURE_COUNT, width), nn.SiLU(), nn.Linear(width, 1))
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


class CrossPoseAttention(nn.Module):
    """Multi-head SE(3)-invariant cross-chain pose attention over frozen partner embeddings and soft beliefs."""

    def __init__(self, hidden: int = 128, partner_vocab: int = 4, d_model: int = 64, heads: int = 4):
        super().__init__()
        self.heads = heads
        self.head_dim = d_model // heads
        self.q_proj = nn.Linear(hidden, d_model)
        kv_in = hidden + POSE_COUNT + partner_vocab
        self.kv_net = nn.Sequential(
            nn.Linear(kv_in, 2 * d_model),
            nn.SiLU(),
            nn.Linear(2 * d_model, 2 * d_model),
        )
        self.pose_bias = nn.Sequential(nn.Linear(POSE_COUNT, 32), nn.SiLU(), nn.Linear(32, heads))
        self.out_proj = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU())

    def forward(self, h_self: torch.Tensor, h_partner: torch.Tensor,
                partner_belief: torch.Tensor, pose: torch.Tensor, pose_valid: torch.Tensor) -> torch.Tensor:
        n, k_len, _ = pose.shape
        q = self.q_proj(F.layer_norm(h_self, (h_self.shape[-1],))).view(n, self.heads, 1, self.head_dim)
        hp_norm = F.layer_norm(h_partner, (h_partner.shape[-1],))
        kv_inp = torch.cat((hp_norm, pose, partner_belief), dim=-1)
        k_vec, v_vec = self.kv_net(kv_inp).chunk(2, dim=-1)
        k_vec = k_vec.view(n, k_len, self.heads, self.head_dim).permute(0, 2, 1, 3)
        v_vec = v_vec.view(n, k_len, self.heads, self.head_dim).permute(0, 2, 1, 3)

        bias = self.pose_bias(pose).permute(0, 2, 1).unsqueeze(2)
        scores = (q * k_vec).sum(-1, keepdim=False).unsqueeze(2) / math.sqrt(self.head_dim) + bias
        scores = scores.squeeze(2).masked_fill(~pose_valid[:, None, :], -1e4)
        attn = scores.softmax(dim=-1) * pose_valid[:, None, :]
        ctx = (attn.unsqueeze(-1) * v_vec).sum(dim=2).reshape(n, -1)
        # With every key masked the context vector is exactly zero, but the biased
        # output projection would still emit a non-zero constant. A fully masked
        # query must mean "no cross-chain context", identical to the explicit
        # zero-vector branch used when no partner context exists at all.
        out = self.out_proj(ctx)
        return out * pose_valid.any(-1).to(out.dtype)[:, None]


class CandidateCompetition(nn.Module):
    """Across-candidate self-attention comparing competing amino acids or nucleobases at the same site."""

    def __init__(self, d_model: int = 64, heads: int = 4):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, heads, batch_first=True)
        self.ffn = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.SiLU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        if not getattr(self, "attention_enabled", True):
            # Attention-only ablation switch: bypassing the whole module would also
            # remove the residual feed-forward sublayer, so module-level knockouts
            # cannot attribute differences to candidate competition specifically.
            attn_out = torch.zeros_like(attn_out)
        x = x + attn_out
        return x + self.ffn(x)


class Adapter(nn.Module):
    """Unified conformer-physics encoder with optional SE(3) cross-pose attention and Dueling heads."""

    def __init__(self, hidden: int = 128, shift: float = 0.28, logit_cap: float = 2.0, *,
                 rna: bool = False, pose_attention: bool = False):
        super().__init__()
        self.rna = rna
        self.pose_attention = pose_attention
        self.register_buffer("geom_scale", torch.ones(1, GEOMETRY_COUNT))
        self.register_buffer("feat_scale", torch.ones(1, FEATURE_COUNT))
        in_dim = 2 * FEATURE_COUNT + 4 + GEOMETRY_COUNT
        self.shift, self.logit_cap = shift, logit_cap
        self.pivot, self.strength = (0.66, 0.72) if rna else (0.80, 0.45)

        if not pose_attention:
            self.pool = ConformerPool(peak=not rna, width=24)
            self.trunk = nn.Sequential(
                nn.Linear(in_dim, 24), nn.SiLU(),
                nn.Linear(24, 32), nn.SiLU(),
            )
            self.node = nn.Linear(hidden, 16)
            self.node_head = zero(nn.Linear(80, hidden))
            self.logit_head = zero(nn.Linear(32, 1, bias=False))
        else:
            partner_vocab = 20 if rna else 4
            d_model = 64
            self.pool = ConformerPool(peak=not rna, width=48)
            self.cross_pose = CrossPoseAttention(hidden=hidden, partner_vocab=partner_vocab, d_model=d_model, heads=4)
            self.trunk = nn.Sequential(
                nn.Linear(in_dim + d_model, 96), nn.SiLU(),
                nn.Linear(96, d_model), nn.SiLU(),
            )
            self.competition = CandidateCompetition(d_model=d_model, heads=4)
            self.node = nn.Linear(hidden, 32)
            self.node_head = zero(nn.Linear(3 * d_model + 32, hidden))
            self.logit_proj = nn.Linear(d_model, 32, bias=False)
            self.logit_head = zero(nn.Linear(32, 1, bias=False))

    @torch.no_grad()
    def fit_scale(self, rms: torch.Tensor) -> None:
        if rms.shape != self.feat_scale.shape or not torch.isfinite(rms).all():
            raise ValueError("invalid candidate-shared feature scale")
        self.feat_scale.copy_(rms.clamp_min(0.05))

    def forward(self, features: torch.Tensor, valid: torch.Tensor, h: torch.Tensor,
                logits: torch.Tensor, belief: torch.Tensor, gate: torch.Tensor,
                geometry: torch.Tensor | None = None, exposed: torch.Tensor | None = None, *,
                partner_ctx: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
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
        if not self.pose_attention:
            inputs = torch.cat([pooled, center(pooled), context, geom_expanded], dim=-1)
            encoded = self.trunk(inputs)
            raw = self.logit_head(center(encoded)).squeeze(-1)
        else:
            if partner_ctx is not None:
                h_partner, partner_belief, pose, pose_valid = partner_ctx
                cross_ctx = self.cross_pose(h.detach(), h_partner.detach(), partner_belief.detach(), pose, pose_valid)
            else:
                cross_ctx = h.new_zeros((len(h), 64))
            cross_expanded = cross_ctx[:, None].expand(-1, pooled.shape[1], -1)
            inputs = torch.cat([pooled, center(pooled), context, geom_expanded, cross_expanded], dim=-1)
            encoded = self.competition(self.trunk(inputs))
            centered_proj = F.silu(self.logit_proj(center(encoded)))
            raw = self.logit_head(center(centered_proj)).squeeze(-1)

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
        if not self.pose_attention:
            node_input = torch.cat((weighted, encoded.mean(-2), embedded), dim=-1)
        else:
            node_input = torch.cat((weighted, encoded.mean(-2), cross_ctx, embedded), dim=-1)
        node_update = self.node_head(node_input)
        cap = (self.shift * h.detach().norm(dim=-1, keepdim=True) / math.sqrt(h.shape[-1])).clamp_min(1e-5)
        node_update = cap * torch.tanh(node_update / cap) * (protection if self.rna else gate)[:, None]
        return node_update * active[:, None], logits_update
