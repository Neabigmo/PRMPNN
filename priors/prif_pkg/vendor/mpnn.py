"""ProteinMPNN core, copied/adapted from dauparas/ProteinMPNN.

MIT, Copyright (c) 2022 Justas Dauparas. See licenses/ProteinMPNN.txt.
Source commit 8907e6671bfbfc92303b5f79c4b5e6ce47cdef57,
protein_mpnn_utils.py: gather helpers, EncLayer, DecLayer,
PositionWiseFeedForward, PositionalEncodings, ProteinFeatures, ProteinMPNN.
Upstream also acknowledges jingraham/neurips19-graph-protein-design.
Changes: remove data/CLI/CA-only code; compact the 25 RBF channels into an
ordered tuple; gather selected atom neighbors before distance computation;
retain dense reference distances as a parity-test option. Parameter names
and channel order are preserved. Sampling/cached scoring live in priors/mpnn.py.
"""
import torch
from torch import nn
from torch.nn import functional as F


def gather_edges(edges, neighbor_idx):
    neighbors = neighbor_idx.unsqueeze(-1).expand(-1, -1, -1, edges.size(-1))
    return torch.gather(edges, 2, neighbors)


def gather_nodes(nodes, neighbor_idx):
    neighbors_flat = neighbor_idx.reshape((neighbor_idx.shape[0], -1))
    neighbors_flat = neighbors_flat.unsqueeze(-1).expand(-1, -1, nodes.size(2))
    neighbor_features = torch.gather(nodes, 1, neighbors_flat)
    return neighbor_features.view(list(neighbor_idx.shape)[:3] + [-1])


def cat_neighbors_nodes(h_nodes, h_neighbors, E_idx):
    return torch.cat([h_neighbors, gather_nodes(h_nodes, E_idx)], -1)


class PositionWiseFeedForward(nn.Module):
    def __init__(self, num_hidden, num_ff):
        super().__init__()
        self.W_in = nn.Linear(num_hidden, num_ff, bias=True)
        self.W_out = nn.Linear(num_ff, num_hidden, bias=True)
        self.act = nn.GELU()

    def forward(self, h_V):
        return self.W_out(self.act(self.W_in(h_V)))


class EncLayer(nn.Module):
    def __init__(self, num_hidden, num_in, dropout=0.1, num_heads=None, scale=30):
        super().__init__()
        self.num_hidden, self.num_in, self.scale = num_hidden, num_in, scale
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(num_hidden)
        self.norm2 = nn.LayerNorm(num_hidden)
        self.norm3 = nn.LayerNorm(num_hidden)
        self.W1 = nn.Linear(num_hidden + num_in, num_hidden, bias=True)
        self.W2 = nn.Linear(num_hidden, num_hidden, bias=True)
        self.W3 = nn.Linear(num_hidden, num_hidden, bias=True)
        self.W11 = nn.Linear(num_hidden + num_in, num_hidden, bias=True)
        self.W12 = nn.Linear(num_hidden, num_hidden, bias=True)
        self.W13 = nn.Linear(num_hidden, num_hidden, bias=True)
        self.act = nn.GELU()
        self.dense = PositionWiseFeedForward(num_hidden, num_hidden * 4)

    def forward(self, h_V, h_E, E_idx, mask_V=None, mask_attend=None):
        h_EV = cat_neighbors_nodes(h_V, h_E, E_idx)
        h_V_expand = h_V.unsqueeze(-2).expand(-1, -1, h_EV.size(-2), -1)
        h_EV = torch.cat([h_V_expand, h_EV], -1)
        h_message = self.W3(self.act(self.W2(self.act(self.W1(h_EV)))))
        if mask_attend is not None:
            h_message = mask_attend.unsqueeze(-1) * h_message
        dh = torch.sum(h_message, -2) / self.scale
        h_V = self.norm1(h_V + self.dropout1(dh))
        h_V = self.norm2(h_V + self.dropout2(self.dense(h_V)))
        if mask_V is not None:
            h_V = mask_V.unsqueeze(-1) * h_V
        h_EV = cat_neighbors_nodes(h_V, h_E, E_idx)
        h_V_expand = h_V.unsqueeze(-2).expand(-1, -1, h_EV.size(-2), -1)
        h_EV = torch.cat([h_V_expand, h_EV], -1)
        h_message = self.W13(self.act(self.W12(self.act(self.W11(h_EV)))))
        return h_V, self.norm3(h_E + self.dropout3(h_message))


class DecLayer(nn.Module):
    def __init__(self, num_hidden, num_in, dropout=0.1, num_heads=None, scale=30):
        super().__init__()
        self.num_hidden, self.num_in, self.scale = num_hidden, num_in, scale
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(num_hidden)
        self.norm2 = nn.LayerNorm(num_hidden)
        self.W1 = nn.Linear(num_hidden + num_in, num_hidden, bias=True)
        self.W2 = nn.Linear(num_hidden, num_hidden, bias=True)
        self.W3 = nn.Linear(num_hidden, num_hidden, bias=True)
        self.act = nn.GELU()
        self.dense = PositionWiseFeedForward(num_hidden, num_hidden * 4)

    def forward(self, h_V, h_E, mask_V=None, mask_attend=None):
        h_V_expand = h_V.unsqueeze(-2).expand(-1, -1, h_E.size(-2), -1)
        h_EV = torch.cat([h_V_expand, h_E], -1)
        h_message = self.W3(self.act(self.W2(self.act(self.W1(h_EV)))))
        if mask_attend is not None:
            h_message = mask_attend.unsqueeze(-1) * h_message
        dh = torch.sum(h_message, -2) / self.scale
        h_V = self.norm1(h_V + self.dropout1(dh))
        h_V = self.norm2(h_V + self.dropout2(self.dense(h_V)))
        return h_V if mask_V is None else mask_V.unsqueeze(-1) * h_V


class PositionalEncodings(nn.Module):
    def __init__(self, num_embeddings, max_relative_feature=32):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.max_relative_feature = max_relative_feature
        self.linear = nn.Linear(2 * max_relative_feature + 2, num_embeddings)

    def forward(self, offset, mask):
        d = torch.clip(offset + self.max_relative_feature, 0, 2*self.max_relative_feature)*mask
        d = d + (1-mask)*(2*self.max_relative_feature+1)
        return self.linear(F.one_hot(d.long(), 2*self.max_relative_feature+2).float())


def virtual_cb(X):
    b = X[..., 1, :] - X[..., 0, :]
    c = X[..., 2, :] - X[..., 1, :]
    a = torch.cross(b, c, dim=-1)
    return -0.58273431*a + 0.56802827*b - 0.54067466*c + X[..., 1, :]


class ProteinFeatures(nn.Module):
    def __init__(self, edge_features, node_features, num_positional_embeddings=16,
                 num_rbf=16, top_k=30, augment_eps=0., **kwargs):
        super().__init__()
        self.top_k, self.augment_eps, self.num_rbf = top_k, augment_eps, num_rbf
        self.edge_features, self.node_features = edge_features, node_features
        self.embeddings = PositionalEncodings(num_positional_embeddings)
        self.edge_embedding = nn.Linear(num_positional_embeddings+num_rbf*25, edge_features, bias=False)
        self.norm_edges = nn.LayerNorm(edge_features)
        self.sparse_rbf = True

    def _dist(self, X, mask, eps=1e-6):
        mask_2D = mask.unsqueeze(1) * mask.unsqueeze(2)
        D = mask_2D * torch.sqrt(((X.unsqueeze(1)-X.unsqueeze(2))**2).sum(3)+eps)
        D_max = D.max(-1, keepdim=True).values
        return torch.topk(D + (1.-mask_2D)*D_max, min(self.top_k, X.shape[1]),
                          dim=-1, largest=False)

    def _rbf(self, D):
        mu = torch.linspace(2., 22., self.num_rbf, device=D.device)
        return torch.exp(-((D.unsqueeze(-1)-mu)/(20./self.num_rbf))**2)

    def _get_rbf(self, A, B, E_idx):
        if self.sparse_rbf:
            dist = torch.sqrt(((A.unsqueeze(2)-gather_nodes(B, E_idx))**2).sum(-1)+1e-6)
        else:
            dense = torch.sqrt(((A[:, :, None]-B[:, None])**2).sum(-1)+1e-6)
            dist = gather_edges(dense.unsqueeze(-1), E_idx).squeeze(-1)
        return self._rbf(dist)

    def forward(self, X, mask, residue_idx, chain_labels):
        if self.augment_eps > 0:
            X = X + self.augment_eps * torch.randn_like(X)
        N, Ca, C, O = X.unbind(2)
        Cb = virtual_cb(X)
        D_neighbors, E_idx = self._dist(Ca, mask)
        pairs = [(N,N),(C,C),(O,O),(Cb,Cb),(Ca,N),(Ca,C),(Ca,O),(Ca,Cb),
                 (N,C),(N,O),(N,Cb),(Cb,C),(Cb,O),(O,C),(N,Ca),(C,Ca),
                 (O,Ca),(Cb,Ca),(C,N),(O,N),(Cb,N),(C,Cb),(O,Cb),(C,O)]
        rbfs = [self._rbf(D_neighbors)] + [self._get_rbf(A,B,E_idx) for A,B in pairs]
        # Sparse positional calculation, mathematically the same as dense gather.
        offset = residue_idx.unsqueeze(-1)-gather_nodes(residue_idx.unsqueeze(-1), E_idx).squeeze(-1)
        chains = (chain_labels.unsqueeze(-1)==gather_nodes(chain_labels.unsqueeze(-1), E_idx).squeeze(-1)).long()
        E = torch.cat([self.embeddings(offset.long(), chains), *rbfs], -1)
        return self.norm_edges(self.edge_embedding(E)), E_idx


class ProteinMPNN(nn.Module):
    def __init__(self, num_letters=21, node_features=128, edge_features=128,
                 hidden_dim=128, num_encoder_layers=3, num_decoder_layers=3,
                 vocab=21, k_neighbors=48, augment_eps=0., dropout=0., ca_only=False):
        super().__init__()
        if ca_only:
            raise ValueError('This vendored checkpoint-compatible core supports full-backbone weights only.')
        self.hidden_dim = hidden_dim
        self.features = ProteinFeatures(node_features, edge_features, top_k=k_neighbors, augment_eps=augment_eps)
        self.W_e = nn.Linear(edge_features, hidden_dim, bias=True)
        self.W_s = nn.Embedding(vocab, hidden_dim)
        self.encoder_layers = nn.ModuleList([EncLayer(hidden_dim, hidden_dim*2, dropout) for _ in range(num_encoder_layers)])
        self.decoder_layers = nn.ModuleList([DecLayer(hidden_dim, hidden_dim*3, dropout) for _ in range(num_decoder_layers)])
        self.W_out = nn.Linear(hidden_dim, num_letters, bias=True)
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def encode(self, X, mask, residue_idx, chain_labels):
        E, idx = self.features(X, mask, residue_idx, chain_labels)
        h = torch.zeros((*E.shape[:2], E.shape[-1]), device=E.device)
        e = self.W_e(E)
        attend = gather_nodes(mask.unsqueeze(-1), idx).squeeze(-1)*mask.unsqueeze(-1)
        for layer in self.encoder_layers:
            h, e = layer(h, e, idx, mask, attend)
        return h, e, idx

    def forward(self, X, S, mask, chain_M, residue_idx, chain_encoding_all,
                randn, use_input_decoding_order=False, decoding_order=None):
        # Unoptimized reference decoder retained for parity tests.
        h, e, idx = self.encode(X, mask, residue_idx, chain_encoding_all)
        hs = self.W_s(S)
        h_es = cat_neighbors_nodes(hs, e, idx)
        h_exv = cat_neighbors_nodes(h, cat_neighbors_nodes(torch.zeros_like(hs), e, idx), idx)
        if not use_input_decoding_order:
            decoding_order = torch.argsort((chain_M*mask+0.0001)*torch.abs(randn))
        L = S.shape[1]
        perm = F.one_hot(decoding_order, num_classes=L).float()
        order_mask = torch.einsum('ij,biq,bjp->bqp', 1-torch.triu(torch.ones(L,L,device=X.device)), perm, perm)
        back = torch.gather(order_mask, 2, idx).unsqueeze(-1)
        bw = mask[:, :, None, None]*back
        fw = mask[:, :, None, None]*(1-back)
        for layer in self.decoder_layers:
            h = layer(h, bw*cat_neighbors_nodes(h, h_es, idx)+fw*h_exv, mask)
        return F.log_softmax(self.W_out(h), dim=-1)
