"""Stage 4: PartnerPrior in-pipeline training (3-fold crossfit, bilateral masks).

Loss mirrors the historical normalized-CE ratio:
  loss = .5 * (CE_p/CE_p_prior + CE_r/CE_r_prior)
PartnerPrior sees obs tokens (visible->id, hidden->UNK); targets are the
full natives on design-eligible sites. Fixed 6-epoch protocol, no early stop.
"""
import json, random
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from .partner_model import PartnerPrior, P_UNK, R_UNK
from .paths import FOLDS_JSON, WORK

EPOCHS, BATCH, LR, SEED = 6, 32, 3e-4, 0


def folds():
    return json.loads(FOLDS_JSON.read_text())['folds']


def sample_vis(rng, n):
    """Bilateral visibility: 40% full, 30% half-random, 30% none."""
    u = rng.random()
    if u < 0.4:
        return torch.ones(n, dtype=torch.bool)
    if u < 0.7:
        return torch.rand(n) < 0.5
    return torch.zeros(n, dtype=torch.bool)


def _loss(out_logits, native, base_logits):
    ce = F.cross_entropy(out_logits, native, reduction='mean')
    cb = F.cross_entropy(base_logits.float(), native, reduction='mean')
    return ce / cb.clamp_min(1e-8)


def train_fold(payloads, fit_ids, device, out_dir, epochs=EPOCHS, lr=LR, seed=SEED):
    torch.manual_seed(seed); np.random.seed(seed)
    rng = random.Random(seed)
    model = PartnerPrior().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    data = [payloads[s] for s in fit_ids]
    hist = []
    for epoch in range(1, epochs + 1):
        model.train()
        order = list(range(len(data))); rng.shuffle(order)
        losses = []
        for i in order:
            x = data[i]
            pv = sample_vis(rng, x['protein_length']).to(device)
            rv = sample_vis(rng, x['rna_length']).to(device)
            p_obs = torch.where(pv, x['protein_native'].to(device), torch.full_like(pv, P_UNK, dtype=torch.long))
            r_obs = torch.where(rv, x['rna_native'].to(device), torch.full_like(rv, R_UNK, dtype=torch.long))
            opt.zero_grad(set_to_none=True)
            out = model(x['protein_base'].to(device), x['rna_base'].to(device),
                        x['protein_hidden'].to(device), x['rna_hidden'].to(device),
                        p_obs, r_obs,
                        x['ei_r2p'].to(device), x['eg_r2p'].to(device),
                        x['ei_p2r'].to(device), x['eg_p2r'].to(device),
                        x['ei_pp'].to(device), x['ei_rr'].to(device))
            loss = .5 * (_loss(out['protein_logits'], x['protein_native'].to(device), x['protein_base'].to(device))
                       + _loss(out['rna_logits'], x['rna_native'].to(device), x['rna_base'].to(device)))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach().cpu()))
        hist.append({'epoch': epoch, 'loss': float(np.mean(losses))})
        print(json.dumps(hist[-1]), flush=True)
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({'epoch': epochs, 'model': model.state_dict()}, out_dir / 'best.pt')
    (out_dir / 'history.json').write_text(json.dumps(hist, indent=2))
    return model
