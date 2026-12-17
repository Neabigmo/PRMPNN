from dataclasses import dataclass

import torch
from torch import nn

from .conformers import ConformerLibrary
from .modules import Adapter
from .physics import features, make_fields, pose_features


@dataclass(frozen=True)
class ModelOptions:
    site_steps: int = 2
    rounds: int = 2
    damping: float = 0.65
    pose_attention: bool = False
    soft_sterics: bool = False
    p_pose_attention: bool | None = None
    r_pose_attention: bool | None = None
    p_soft_sterics: bool | None = None
    r_soft_sterics: bool | None = None
    p_pivot: float = 0.80
    p_strength: float = 0.45
    r_pivot: float = 0.66
    r_strength: float = 0.72
    p_shift: float = 0.28
    r_shift: float = 0.16
    p_logit_cap: float = 2.00
    r_logit_cap: float = 1.45

    @classmethod
    def from_config(cls, cfg: dict, **overrides) -> "ModelOptions":
        p_cfg, r_cfg = cfg["protein"], cfg["rna"]
        kw = dict(
            site_steps=int(cfg.get("site_steps", 2)),
            rounds=int(cfg.get("rounds", 2)),
            damping=float(cfg.get("damping", 0.65)),
            pose_attention=bool(cfg.get("pose_attention", False)),
            soft_sterics=bool(cfg.get("soft_sterics", False)),
            p_pose_attention=cfg.get("p_pose_attention"),
            r_pose_attention=cfg.get("r_pose_attention"),
            p_soft_sterics=cfg.get("p_soft_sterics"),
            r_soft_sterics=cfg.get("r_soft_sterics"),
            p_pivot=float(p_cfg.get("confidence_pivot", .80)),
            p_strength=float(p_cfg.get("confidence_shield", .45)),
            r_pivot=float(r_cfg.get("confidence_pivot", .66)),
            r_strength=float(r_cfg.get("confidence_shield", .72)),
            p_shift=float(p_cfg.get("node_shift_ratio", 0.28)),
            r_shift=float(r_cfg.get("node_shift_ratio", 0.16)),
            p_logit_cap=float(p_cfg.get("logit_bound", 2.00)),
            r_logit_cap=float(r_cfg.get("logit_bound", 1.45)),
        )
        kw.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**kw)


class PRMPNN(nn.Module):
    """Bilateral protein-RNA inverse-folding adapter with unified Dueling physics and optional pose attention.

    Options are mandatory: bare Python defaults used to construct a compact symmetric
    variant that differs from the formal asymmetric configuration, so the same class
    name described two different architectures depending on the entry point. Every
    construction site must now state its configuration explicitly."""

    def __init__(self, conformers: ConformerLibrary, options: ModelOptions):
        super().__init__()
        self.options = options
        p_pose = options.pose_attention if options.p_pose_attention is None else options.p_pose_attention
        r_pose = options.pose_attention if options.r_pose_attention is None else options.r_pose_attention
        self.adapters = nn.ModuleList([
            Adapter(shift=options.p_shift, logit_cap=options.p_logit_cap, rna=False, pose_attention=p_pose),
            Adapter(shift=options.r_shift, logit_cap=options.r_logit_cap, rna=True, pose_attention=r_pose),
        ])
        for adapter, pivot, strength in zip(self.adapters, (options.p_pivot, options.r_pivot),
                                            (options.p_strength, options.r_strength)):
            if not 0 <= pivot < 1 or not 0 <= strength <= 1:
                raise ValueError("Invalid confidence settings")
            adapter.pivot, adapter.strength = pivot, strength
        for name, tensor in vars(conformers).items():
            self.register_buffer(name, tensor)

    @property
    def conformers(self) -> ConformerLibrary:
        return ConformerLibrary(*(
            getattr(self, name)
            for name in ("p_coords", "p_mask", "p_props", "r_coords", "r_mask", "r_props")
        ))

    def fields(self, structure):
        p_soft = self.options.soft_sterics if self.options.p_soft_sterics is None else self.options.p_soft_sterics
        r_soft = self.options.soft_sterics if self.options.r_soft_sterics is None else self.options.r_soft_sterics
        cutoffs = (2.12 if p_soft else 2.35, 2.12 if r_soft else 2.35)
        return make_fields(structure, self.conformers, clash_cutoff=cutoffs)

    def partner_context(self, side: int, field, partner, ids: torch.Tensor,
                        partner_h: torch.Tensor | None, partner_q: torch.Tensor):
        if field.partner_blind or not self.adapters[side].pose_attention or partner_h is None:
            return None
        k = field.opposing[ids]
        pose, pose_valid = pose_features(field, partner, ids)
        bel = partner_q[k] if partner_q.ndim == 2 else partner_q[torch.arange(len(ids), device=ids.device)[:, None], k]
        return partner_h[k], bel, pose, pose_valid

    def terms(self, fields, side: int, ids: torch.Tensor, h: torch.Tensor,
              logits: torch.Tensor, belief: tuple[torch.Tensor, torch.Tensor], *,
              partner_h: torch.Tensor | None = None, candidate_only: bool = False):
        field, partner = fields[side], fields[1 - side]
        chunk_size = 16 if side == 1 else 12
        out = []
        for chunk in ids.split(chunk_size):
            if not chunk.numel():
                continue
            data = features(field, partner, belief[side], belief[1 - side], chunk)
            p_ctx = self.partner_context(side, field, partner, chunk, partner_h, belief[1 - side])
            out.append(self.adapters[side](
                data, field.conformer_ok[chunk], h[chunk], logits[chunk],
                belief[side][chunk], field.gate[chunk], field.geometry[chunk],
                field.exposed[chunk], partner_ctx=p_ctx, candidate_only=candidate_only,
            ))
        if not out:
            return (None if candidate_only else h.new_zeros((0, h.shape[-1])),
                    logits.new_zeros((0, logits.shape[-1])))
        if candidate_only:
            return None, torch.cat([dl for _, dl in out])
        return tuple(torch.cat(parts) for parts in zip(*out))

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
