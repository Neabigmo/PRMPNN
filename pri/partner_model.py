"""PartnerPrior: masked bilateral interface conditional model (fresh impl).

logits_s[i] = base_s[i] + Delta_s(i)

Inputs per direction:
  target hidden h_s (frozen prior encoder)
  own-side tokens t_s with UNK on hidden sites (own kNN edges, k=8)
  partner tokens t_~s with UNK on hidden sites (interface edges)
  edge geometry (G2 114-dim -> encoded)

Visibility is an input (BERT-style): training samples random bilateral
masks; inference fixes V to the preset. Hidden tokens use the UNK row.

Protein UNK id = 20, RNA UNK id = 4.
"""
import torch
from torch import nn
import torch.nn.functional as F

GEO_DIM = 114
HID = 128
TOK = 32
EDGE = 64
MSG = 128

P_UNK, R_UNK = 20, 4


def _mlp(din, dout):
    return nn.Sequential(nn.Linear(din, MSG), nn.GELU(), nn.Linear(MSG, dout))


class _Dir(nn.Module):
    """One direction: target logits = base + gated residual."""

    def __init__(self, partner_vocab, out_vocab):
        super().__init__()
        self.partner_tok = nn.Embedding(partner_vocab + 1, TOK)
        self.own_tok = nn.Embedding(out_vocab + 1, TOK)
        self.edge_enc = nn.Sequential(nn.Linear(GEO_DIM, EDGE), nn.GELU())
        self.cross_msg = _mlp(HID * 2 + EDGE + TOK, MSG)
        self.own_msg = _mlp(HID + TOK, MSG)
        self.mix = _mlp(MSG * 2, MSG)
        self.norm = nn.LayerNorm(MSG)
        self.out = nn.Linear(MSG, out_vocab)
        self.gate = nn.Linear(HID, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        nn.init.constant_(self.gate.bias, -4.0)

    def forward(self, th, ph, own_obs, partner_obs, ei_cross, g_cross, ei_own):
        n = th.shape[0]
        if ei_cross.numel():
            ti, pi = ei_cross
            tok = self.partner_tok(partner_obs[pi]).to(th.dtype)
            m = self.cross_msg(torch.cat([th[ti], ph[pi], self.edge_enc(g_cross), tok], -1))
            cm = th.new_zeros(n, MSG)
            cnt = th.new_zeros(n, 1)
            cm.index_add_(0, ti, m); cnt.index_add_(0, ti, m.new_ones(len(ti), 1))
            cm = cm / cnt.clamp_min(1)
        else:
            cm = th.new_zeros(n, MSG)
        if ei_own.numel():
            oi, oj = ei_own
            om = self.own_msg(torch.cat([th[oi], self.own_tok(own_obs[oj]).to(th.dtype)], -1))
            oc = th.new_zeros(n, MSG)
            ocnt = th.new_zeros(n, 1)
            oc.index_add_(0, oi, om); ocnt.index_add_(0, oi, om.new_ones(len(oi), 1))
            oc = oc / ocnt.clamp_min(1)
        else:
            oc = th.new_zeros(n, MSG)
        agg = self.norm(self.mix(torch.cat([cm, oc], -1)))
        delta = self.out(agg) * torch.sigmoid(self.gate(th))
        return delta


class PartnerPrior(nn.Module):
    """Bilateral masked conditional model."""

    def __init__(self):
        super().__init__()
        self.r2p = _Dir(partner_vocab=4, out_vocab=20)
        self.p2r = _Dir(partner_vocab=20, out_vocab=4)

    def forward(self, p_base, r_base, ph, rh, p_obs, r_obs,
                e_r2p, g_r2p, e_p2r, g_p2r, e_pp=None, e_rr=None):
        e_pp = p_obs.new_zeros(2, 0) if e_pp is None else e_pp
        e_rr = r_obs.new_zeros(2, 0) if e_rr is None else e_rr
        dp = self.r2p(ph, rh, p_obs, r_obs, e_r2p, g_r2p, e_pp)
        dr = self.p2r(rh, ph, r_obs, p_obs, e_p2r[[1, 0]], g_p2r, e_rr)
        return {'protein_logits': p_base + dp, 'rna_logits': r_base + dr,
                'protein_delta': dp, 'rna_delta': dr}
