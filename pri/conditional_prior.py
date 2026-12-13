"""Greedy frozen-prior decoding: fixed natives first, then predicted tokens."""
import torch
import torch.nn.functional as F

# priors registers the archived, frozen MPNN implementation on sys.path.
from . import priors as _prior_paths
from prif_pkg.priors.mpnn import cat_neighbors_nodes, gather_nodes, sparse_causal_mask


@torch.no_grad()
def masked_logits(prior, ctx, fixed, values):
    """One-pass prior logits conditioned only on fixed/visible site identities.

    The decoder receives zero sequence messages from all hidden sites, so no
    previous hidden native token (or arbitrary placeholder) reaches the model.
    """
    n, device = ctx.n, ctx.device
    fixed = fixed.to(device=device, dtype=torch.bool)
    values = values.to(device=device, dtype=torch.long)
    if fixed.shape != (n,) or values.shape != (n,):
        raise ValueError('Invalid fixed mask or token shape')
    if ((values[fixed] < 0) | (values[fixed] >= prior.alphabet_size)).any():
        raise ValueError('Invalid visible token')
    safe = torch.where(fixed, values, torch.zeros_like(values))
    h, e, idx, mask = ctx.h, ctx.e, ctx.idx, ctx.mask
    hs = prior.model.W_s(prior.token_ids[safe])[None]
    h_es = cat_neighbors_nodes(hs, e, idx)
    h_ex = cat_neighbors_nodes(torch.zeros_like(h), e, idx)
    h_exv = cat_neighbors_nodes(h, h_ex, idx)
    known_neighbor = gather_nodes(fixed[None, :, None].to(h.dtype), idx)
    backward = mask[:, :, None, None] * known_neighbor
    forward = mask[:, :, None, None] * (1 - known_neighbor)
    for layer in prior.model.decoder_layers:
        h = layer(h, backward * cat_neighbors_nodes(h, h_es, idx) +
                  forward * h_exv, mask)
    return F.log_softmax(
        prior.model.W_out(h).index_select(-1, prior.token_ids).float(),
        -1)[0]


@torch.no_grad()
def greedy_decode(prior, ctx, fixed, values):
    """Return canonical per-position logits and generated canonical tokens.

    `values` is sanitized at every designed site before use. Fixed positions
    are decoded first so every design site may see all task-visible tokens.
    """
    device = ctx.device
    n = ctx.n
    fixed = fixed.to(device=device, dtype=torch.bool)
    values = values.to(device=device, dtype=torch.long)
    if fixed.shape != (n,) or values.shape != (n,):
        raise ValueError('Invalid fixed mask or token shape')
    if ((values[fixed] < 0) | (values[fixed] >= prior.alphabet_size)).any():
        raise ValueError('Invalid visible token')
    safe_values = torch.where(fixed, values, torch.zeros_like(values))
    old_order = ctx.order[0]
    order = torch.cat((old_order[fixed[old_order]],
                       old_order[~fixed[old_order]]))[None]
    h, e, idx, mask = ctx.h, ctx.e, ctx.idx, ctx.mask
    bw = sparse_causal_mask(order, idx)
    fw = 1 - bw
    hs = torch.zeros_like(h)
    stack = [h] + [torch.zeros_like(h) for _ in prior.model.decoder_layers]
    exv = cat_neighbors_nodes(
        h, cat_neighbors_nodes(torch.zeros_like(hs), e, idx), idx) * fw
    result = torch.zeros(n, dtype=torch.long, device=device)
    logits = torch.zeros(n, prior.alphabet_size, device=device)
    for t in order[0].tolist():
        it = idx[:, t:t + 1]
        es = cat_neighbors_nodes(hs, e[:, t:t + 1], it)
        for level, layer in enumerate(prior.model.decoder_layers):
            msg = (bw[:, t:t + 1] *
                   cat_neighbors_nodes(stack[level], es, it) +
                   exv[:, t:t + 1])
            stack[level + 1][:, t:t + 1] = layer(
                stack[level][:, t:t + 1], msg, mask[:, t:t + 1])
        raw = prior.model.W_out(stack[-1][:, t]).index_select(
            -1, prior.token_ids).float()
        logits[t] = F.log_softmax(raw, -1)[0]
        chosen = safe_values[t] if fixed[t] else raw[0].argmax()
        result[t] = chosen
        hs[:, t] = prior.model.W_s(prior.token_ids[chosen])
    return logits, result
