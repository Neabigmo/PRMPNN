"""Stage 7: preset visibility + evaluation (oneshot + autoregressive decode).

Presets define DESIGN (hidden, scored) sites; context sites are observable.
oneshot: all design sites predicted in one forward (all UNK).
autoregressive: decode in fixed order; each step fills the argmax prediction
back into obs before predicting the next site - legal because predictions,
not natives, are fed back.
"""
import hashlib

import torch

from .partner_model import P_UNK, R_UNK

PRESETS = ('full_protein', 'full_rna', 'full_both',
           'scattered_half_protein_only', 'scattered_half_rna_only',
           'scattered_half_both', 'contiguous_tenth_both')


def stable_seed(sample_id, spec, seed=0):
    data = f'{seed}|{sample_id}|{spec}'.encode('utf-8')
    return int.from_bytes(hashlib.sha256(data).digest()[:8], 'little') % (2**63 - 1)


def preset_masks(spec, n_p, n_r, seed=0):
    g = torch.Generator().manual_seed(seed)
    z = torch.zeros
    if spec == 'full_protein':
        return torch.ones(n_p, dtype=torch.bool), z(n_r, dtype=torch.bool)
    if spec == 'full_rna':
        return z(n_p, dtype=torch.bool), torch.ones(n_r, dtype=torch.bool)
    if spec == 'full_both':
        return torch.ones(n_p, dtype=torch.bool), torch.ones(n_r, dtype=torch.bool)
    if spec.startswith('scattered_half'):
        pd = torch.rand(n_p, generator=g) < 0.5
        rd = torch.rand(n_r, generator=g) < 0.5
        if spec.endswith('protein_only'):
            return pd, z(n_r, dtype=torch.bool)
        if spec.endswith('rna_only'):
            return z(n_p, dtype=torch.bool), rd
        return pd, rd
    if spec == 'contiguous_tenth_both':
        lp = max(1, n_p // 10); sp = int(torch.randint(n_p - lp + 1, (1,), generator=g))
        lr = max(1, n_r // 10); sr = int(torch.randint(n_r - lr + 1, (1,), generator=g))
        pd, rd = torch.zeros(n_p, dtype=torch.bool), torch.zeros(n_r, dtype=torch.bool)
        pd[sp:sp+lp] = True; rd[sr:sr+lr] = True
        return pd, rd
    raise ValueError(spec)


def obs_tokens(native, design_mask, unk):
    return torch.where(~design_mask, native, torch.full_like(native, unk))


def _forward(model, payload, p_obs, r_obs, device):
    return model(payload['protein_base'].to(device), payload['rna_base'].to(device),
                 payload['protein_hidden'].to(device), payload['rna_hidden'].to(device),
                 p_obs, r_obs,
                 payload['ei_r2p'].to(device), payload['eg_r2p'].to(device),
                 payload['ei_p2r'].to(device), payload['eg_p2r'].to(device),
                 payload['ei_pp'].to(device), payload['ei_rr'].to(device))


def run_eval(model, payload, spec, device='cuda:0', seed=0, decode='oneshot'):
    pd, rd = preset_masks(spec, payload['protein_length'], payload['rna_length'], seed)
    pd, rd = pd.to(device), rd.to(device)
    p_obs = obs_tokens(payload['protein_native'].to(device), pd, P_UNK)
    r_obs = obs_tokens(payload['rna_native'].to(device), rd, R_UNK)
    with torch.no_grad():
        if decode == 'oneshot':
            out = _forward(model, payload, p_obs, r_obs, device)
            p_logits, r_logits = out['protein_logits'].cpu(), out['rna_logits'].cpu()
        elif decode == 'autoregressive':
            p_logits = payload['protein_base'].to(device).clone()
            r_logits = payload['rna_base'].to(device).clone()
            # decode order: use payload orders if present else sequential
            p_order = payload.get('protein_order')
            p_order = p_order[0].to(device) if p_order is not None else torch.arange(pd.numel(), device=device)
            r_order = payload.get('rna_order')
            r_order = r_order[0].to(device) if r_order is not None else torch.arange(rd.numel(), device=device)
            pl_queue = p_order[pd[p_order]] if pd.any() else p_order[:0]
            rl_queue = r_order[rd[r_order]] if rd.any() else r_order[:0]
            # interleave: decode each side fully in its own order, both queues
            steps = max(len(pl_queue), len(rl_queue))
            for s in range(steps):
                out = _forward(model, payload, p_obs, r_obs, device)
                if s < len(pl_queue):
                    i = pl_queue[s]
                    tok = out['protein_logits'][i].argmax()
                    p_obs[i] = tok; p_logits[i] = out['protein_logits'][i]
                if s < len(rl_queue):
                    j = rl_queue[s]
                    tok = out['rna_logits'][j].argmax()
                    r_obs[j] = tok; r_logits[j] = out['rna_logits'][j]
            p_logits, r_logits = p_logits.cpu(), r_logits.cpu()
        else:
            raise ValueError(decode)
    res = {}
    for side, dm, logits, base, native in (
            ('protein', pd.cpu(), p_logits, payload['protein_base'], payload['protein_native']),
            ('rna', rd.cpu(), r_logits, payload['rna_base'], payload['rna_native'])):
        if int(dm.sum()) == 0:
            continue
        res[side] = {'recovery': float((logits[dm].argmax(-1) == native[dm]).float().mean()),
                     'prior': float((base[dm].argmax(-1) == native[dm]).float().mean()),
                     'n': int(dm.sum())}
    return res
