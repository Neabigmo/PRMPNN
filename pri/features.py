"""Stage 2+3: per-record feature payload (cache-consuming).

Uses verified in-record caches: hp/hr (fp16 hidden), p_order/r_order,
and builds fresh: unconditional base logits, selected interface edges
(stored (protein,rna), model flips p2r), own-side kNN edges.
"""
import torch
from . import priors as _priors
from .geometry import build_edges, attach_selected, own_edges


def build_payload(rec, priors=None, device='cuda:0', need_base=True):
    from .structures import sample_state, atom_records
    pr = priors if priors is not None else (_priors.load(device) if need_base else None)
    s = rec['sample']
    recs = atom_records(rec)
    ei, ed, eg = build_edges(recs['protein'], recs['rna'])
    payload = {'sample_id': s['id'], 'edge_index': ei, 'edge_distance': ed, 'edge_geometry': eg}
    attach_selected(payload)
    payload.update({
        'protein_hidden': rec['hp'].float(), 'rna_hidden': rec['hr'].float(),
        'protein_order': rec['p_order'], 'rna_order': rec['r_order'],
        'protein_native': s['p_seq'].long(), 'rna_native': s['r_seq'].long(),
        'protein_length': int(s['p_seq'].shape[0]), 'rna_length': int(s['r_seq'].shape[0]),
        'ei_r2p': payload['_selected_edge_index_r2p'], 'eg_r2p': payload['_selected_geometry_r2p'],
        'ei_p2r': payload['_selected_edge_index_p2r'], 'eg_p2r': payload['_selected_geometry_p2r'],
        'ei_pp': own_edges(s['protein']['coords'], 1, k=8, radius=16.0),
        'ei_rr': own_edges(s['rna']['coords'], 9, k=8, radius=16.0),
    })
    if need_base:
        from prif_pkg.schema import Complex
        cx = Complex.from_state(sample_state(rec))
        pctx = pr[0].encode(cx.protein, cx.id); rctx = pr[1].encode(cx.rna, cx.id)
        payload['protein_base'] = _priors._uncond_logits(pr[0], pctx)
        payload['rna_base'] = _priors._uncond_logits(pr[1], rctx)
    return payload
