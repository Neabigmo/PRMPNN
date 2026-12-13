"""Stage 3: interface edges - anchors, candidates, G2 features, direction pick."""
import numpy as np
import torch
CANDIDATE_RADIUS, CANDIDATE_K = 16.0, 32
SEL_RADIUS, R2P_K, P2R_K = 14.979730606, 8, 12

def _g():
    from .vendor_g2 import geometry as g
    return g

def build_edges(protein_records, rna_records):
    from scipy.spatial import cKDTree
    g = _g(); rng = np.random.default_rng(0)
    pv = [g._protein_anchors(r, rng, 0.0) for r in protein_records]
    rv = [g._rna_anchors(r, rng, 0.0) for r in rna_records]
    pxyz, pown, rxyz, rown = [], [], [], []
    for i, v in enumerate(pv):
        for x, ok in zip(v[0], v[1]):
            if ok: pxyz.append(x); pown.append(i)
    for j, v in enumerate(rv):
        for x, ok in zip(v[0], v[1]):
            if ok: rxyz.append(x); rown.append(j)
    if not pxyz or not rxyz:
        return torch.zeros(2,0,dtype=torch.long), torch.zeros(0), torch.zeros(0,114)
    pxyz = np.asarray(pxyz); rxyz = np.asarray(rxyz)
    nbrs = cKDTree(pxyz).query_ball_tree(cKDTree(rxyz), CANDIDATE_RADIUS)
    dist = {}
    for ai, js in enumerate(nbrs):
        for aj, d in zip(js, np.linalg.norm(rxyz[js]-pxyz[ai], axis=1)):
            p = (pown[ai], rown[aj])
            if p not in dist or d < dist[p]: dist[p] = float(d)
    byp, byr = {}, {}
    for (i,j), d in dist.items():
        byp.setdefault(i,[]).append((d,i,j)); byr.setdefault(j,[]).append((d,i,j))
    keep = set()
    for grp in byp.values(): keep.update((i,j) for _,i,j in sorted(grp)[:CANDIDATE_K])
    for grp in byr.values(): keep.update((i,j) for _,i,j in sorted(grp)[:CANDIDATE_K])
    pairs = sorted(keep); feats = []
    for i, j in pairs:
        pa,pm,pf,pok,pref,prich,prichok = pv[i]
        ra,rm,rf,rok,rref,rrich,rrichok = rv[j]
        feats.append(g._one_feature(pa,pm,pf,pok,ra,rm,rf,rok,pref,rref,16,'G2',prich,prichok,rrich,rrichok))
    ei = torch.tensor(pairs, dtype=torch.long).T.contiguous()
    ed = torch.tensor([dist[x] for x in pairs], dtype=torch.float32)
    eg = torch.from_numpy(np.stack(feats).astype(np.float32))
    return ei, ed, eg

def attach_selected(payload):
    ei, ed, eg = payload['edge_index'], payload['edge_distance'], payload['edge_geometry']
    order = np.argsort(ed.numpy()); ei_np = ei.numpy()
    # historical convention: both directions stored as (protein, rna).
    # r2p: top-8 rna partners per protein target (group index0).
    # p2r: top-12 protein partners per rna target (group index1);
    #      the model flips to (rna_target, protein_partner) internally.
    for direction, tgt_idx, k in (('r2p', 0, R2P_K), ('p2r', 1, P2R_K)):
        tgt = ei_np[tgt_idx]
        chosen = {}
        for e in order:
            if ed[e] > SEL_RADIUS: break
            t = int(tgt[e])
            lst = chosen.setdefault(t, [])
            if len(lst) < k: lst.append(int(e))
        sel = sorted({e for es in chosen.values() for e in es})
        payload[f'_selected_edge_index_{direction}'] = ei[:, sel]
        payload[f'_selected_geometry_{direction}'] = eg[sel]
    return payload


def own_edges(coords, atom_idx, k=8, radius=16.0):
    """Same-side spatial kNN edges from backbone anchor coords.

    atom_idx: anchor atom slot (1=CA for protein, 9=C4' for RNA).
    Returns [2,E] long (target, neighbor), self-loops excluded.
    """
    from scipy.spatial import cKDTree
    import torch as _t
    xyz = coords[:, atom_idx, :].numpy()
    tree = cKDTree(xyz)
    pairs = tree.query_pairs(radius, output_type='ndarray')
    if len(pairs) == 0:
        return _t.zeros(2, 0, dtype=_t.long)
    d = np.linalg.norm(xyz[pairs[:, 0]] - xyz[pairs[:, 1]], axis=1)
    order = np.argsort(d)
    pairs, d = pairs[order], d[order]
    cnt = {}
    keep = []
    for (a, b), _ in zip(pairs, d):
        ca, cb = cnt.get(int(a), 0), cnt.get(int(b), 0)
        if ca < k and cb < k:
            keep.append((int(a), int(b)))
            cnt[int(a)] = ca + 1
            cnt[int(b)] = cb + 1
    ei = _t.tensor(keep, dtype=_t.long).T.contiguous()
    return _t.cat([ei, ei.flip(0)], 1)  # both directions
