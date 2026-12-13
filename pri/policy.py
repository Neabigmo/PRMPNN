"""Task-aware inference using validated fixed-only prior conditioning."""
import torch

from .conditional_prior import masked_logits
from .eval import PRESETS, obs_tokens
from .partner_model import P_UNK, R_UNK


class TaskPolicy:
    """Val-selected policy; do not claim unbiased Test gains from Val scores."""

    def __init__(self, anchor_models, protein_prior, rna_prior, device='cuda:0'):
        if not anchor_models:
            raise ValueError('At least one trained fold checkpoint is required')
        self.models = [model.to(device).eval() for model in anchor_models]
        self.priors = protein_prior, rna_prior
        self.device = device

    @torch.no_grad()
    def predict(self, payload, complex_backbone, task, p_design, r_design,
                p_visible_tokens, r_visible_tokens):
        if task not in PRESETS:
            raise ValueError(task)
        device = self.device
        pd, rd = p_design.to(device).bool(), r_design.to(device).bool()
        pn = p_visible_tokens.to(device).long()
        rn = r_visible_tokens.to(device).long()
        if pd.shape != (payload['protein_length'],) or rd.shape != (payload['rna_length'],):
            raise ValueError('Design mask shape does not match structure')
        if pn.shape != pd.shape or rn.shape != rd.shape:
            raise ValueError('Visible-token shape does not match structure')
        if ((pn[~pd] < 0) | (pn[~pd] >= 20)).any() or (
                (rn[~rd] < 0) | (rn[~rd] >= 4)).any():
            raise ValueError('Invalid visible identity')
        p_obs = obs_tokens(pn, pd, P_UNK)
        r_obs = obs_tokens(rn, rd, R_UNK)
        logits = {}
        if task.startswith('full_'):
            p_sum = r_sum = None
            for model in self.models:
                out = model(
                    payload['protein_base'].to(device),
                    payload['rna_base'].to(device),
                    payload['protein_hidden'].to(device),
                    payload['rna_hidden'].to(device),
                    p_obs, r_obs,
                    payload['ei_r2p'].to(device), payload['eg_r2p'].to(device),
                    payload['ei_p2r'].to(device), payload['eg_p2r'].to(device),
                    payload['ei_pp'].to(device), payload['ei_rr'].to(device))
                p_logit, r_logit = out['protein_logits'], out['rna_logits']
                p_sum = p_logit if p_sum is None else p_sum + p_logit
                r_sum = r_logit if r_sum is None else r_sum + r_logit
            logits['protein'] = p_sum / len(self.models)
            logits['rna'] = r_sum / len(self.models)
        else:
            # Only fixed sites may enter the frozen prior decoder. The supplied
            # native labels at design sites are never read, even on CPU.
            sid = payload['sample_id']
            if pd.any():
                ctx = self.priors[0].encode(complex_backbone.protein, sid)
                logits['protein'] = masked_logits(self.priors[0], ctx, ~pd, pn)
            if rd.any():
                ctx = self.priors[1].encode(complex_backbone.rna, sid)
                logits['rna'] = masked_logits(self.priors[1], ctx, ~rd, rn)
        return logits
