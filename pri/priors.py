"""Stage 2: frozen priors. hidden/base/order reproduce historical bitwise."""
import sys
import torch
from .paths import PRIORS, PRI

for p in (str(PRI/'priors'),):
    if p not in sys.path: sys.path.insert(0, p)

_CONFIG = {
 'protein': {'checkpoint': str(PRIORS/'protein/v_48_020.pt'),
             'checkpoint_alphabet': 'ACDEFGHIKLMNPQRSTVWYX', 'num_edges': 48,
             'source_file': str(PRIORS/'protein/vendor_mpnn.py')},
 'rna': {'checkpoint': str(PRIORS/'rna/best.pt'),
         'config': str(PRIORS/'rna/configs/na_mpnn_fixbb.json'),
         'training_root': str(PRIORS/'rna/training_code'),
         'official_root': str(PRIORS/'rna/training_code/third_party_na_mpnn')},
 'scoring': {'seed': 20261018, 'order_mode': 'random_fixed',
             'candidate_batch': 32, 'score_mode': 'full_sequence_delta'},
}

def load(device='cuda:0'):
    import prif_pkg  # package dir containing prif modules
    sys.path.insert(0, str(PRIORS))
    from prif_pkg.priors.load import load_priors
    return load_priors(_CONFIG, device=device)

def _uncond_logits(prior, ctx):
    """Structure-only logits: decoder with zero sequence context.

    Same computation as ProteinMPNN.unconditional_probs — backward mask
    forced to zero so no token ever conditions the output. NEVER use
    teacher-forced log_probs as a prediction base (native-context leakage).
    """
    import torch.nn.functional as F
    from prif_pkg.priors.mpnn import cat_neighbors_nodes, gather_nodes
    h, e, idx, mask = ctx.h, ctx.e, ctx.idx, ctx.mask
    h_ex = cat_neighbors_nodes(torch.zeros_like(h), e, idx)
    h_exv = cat_neighbors_nodes(h, h_ex, idx)
    fw = mask[:, :, None, None]
    for layer in prior.model.decoder_layers:
        h = layer(h, fw * h_exv, mask)
    z = F.log_softmax(prior.model.W_out(h).index_select(-1, prior.token_ids).float(), -1)
    return z[0].cpu()


def encode(sample_state, priors=None, device='cuda:0'):
    from prif_pkg.schema import Complex
    pp, rp = priors or load(device)
    cx = Complex.from_state(sample_state)
    pctx = pp.encode(cx.protein, cx.id); rctx = rp.encode(cx.rna, cx.id)
    return {'protein_hidden': pctx.h[0].half().float().cpu(),
            'rna_hidden': rctx.h[0].half().float().cpu(),
            'protein_base': _uncond_logits(pp, pctx),
            'rna_base': _uncond_logits(rp, rctx),
            'protein_order': pctx.order.cpu(), 'rna_order': rctx.order.cpu()}
