"""Exact singleton and cross-pair pseudolikelihood, not generative NLL."""
from __future__ import annotations
from dataclasses import dataclass
import torch
from torch.nn import functional as F
from .factors import FactorTables


@dataclass
class LossConfig:
    pair_weight: float = 0.1
    regularization: float = 1e-4
    label_smoothing: float = 0.0
    max_protein_sites: int = 0 # 0 = all
    max_rna_sites: int = 0
    max_pairs: int = 64
    protein_weight: float = 1.0
    rna_weight: float = 1.0
    interface_only: bool = False
    singleton_scope: str = 'all' # all | gold_interface
    pair_scope: str = 'gold_contacts' # gold_contacts | graph
    near_interface_aux_weight: float = 0.0
    contact_aux_weight: float = 0.0
    min_gold_residue_graph_coverage: float = 0.0
    min_gold_contact_graph_coverage: float = 0.0


def _select(candidates,limit,generator=None):
    if limit>0 and len(candidates)>limit:
        perm=torch.randperm(len(candidates),generator=generator,device='cpu')[:limit].to(candidates.device)
        return candidates[perm]
    return candidates


def conditional_logits(tables: FactorTables, ps,rs,p_prior,r_prior):
    p,r=tables.local(ps,rs)
    return p+p_prior,r+r_prior


def paired_logits(tables,ps,rs,p_prior,r_prior,edges,local=None):
    return (tables.pair(ps,rs,edges,local)
            +p_prior[tables.p[edges],:,None]+r_prior[tables.r[edges],None,:])


def gold_edge_ids(tables, gold_contact_pairs):
    """Return graph edge IDs matching heavy-atom contact labels; never fall back."""
    if gold_contact_pairs is None or gold_contact_pairs.numel()==0 or tables.p.numel()==0:
        return tables.p.new_empty(0)
    keys=tables.p.to(torch.int64)*int(tables.ur.shape[0])+tables.r.to(torch.int64)
    gold=gold_contact_pairs[:,0].to(torch.int64)*int(tables.ur.shape[0])+gold_contact_pairs[:,1].to(torch.int64)
    return torch.nonzero(torch.isin(keys,gold),as_tuple=False).flatten()


def gold_edge_types(tables, gold_contact_pairs, gold_contact_types):
    """Match each graph edge to its aligned gold contact type without fallback."""
    if (gold_contact_pairs is None or gold_contact_types is None or
            gold_contact_pairs.numel()==0 or tables.p.numel()==0):
        return tables.p.new_empty(0),tables.p.new_empty(0)
    if len(gold_contact_pairs) != len(gold_contact_types):
        raise ValueError('gold_contact_types must align with gold_contact_pairs')
    width=int(tables.ur.shape[0])
    graph_keys=tables.p.to(torch.int64)*width+tables.r.to(torch.int64)
    gold_keys=gold_contact_pairs[:,0].to(torch.int64)*width+gold_contact_pairs[:,1].to(torch.int64)
    # searchsorted is deterministic and avoids an E x G comparison matrix.
    order=torch.argsort(gold_keys)
    sorted_keys=gold_keys[order]
    where=torch.searchsorted(sorted_keys,graph_keys)
    valid=where < len(sorted_keys)
    valid &= sorted_keys[where.clamp_max(max(len(sorted_keys)-1,0))] == graph_keys
    edge_ids=torch.nonzero(valid,as_tuple=False).flatten()
    labels=gold_contact_types[order[where[edge_ids]]].long()
    return edge_ids,labels


def _require_score_coverage(mask, indices, side, scope, sample_id, cache_protocol):
    """Fail before an unscored zero placeholder can enter a loss."""
    if mask is None:
        return
    mask=mask.bool()
    missing=indices[~mask[indices]] if len(indices) else indices
    if len(missing):
        protocol=(cache_protocol or {}).get('scores',cache_protocol or {})
        raise ValueError(
            f'Invalid prior score coverage: sample={sample_id or "<unknown>"} '
            f'side={side} scope={scope} missing_positions={len(missing)} '
            f'cache_protocol={protocol}')


def objective(tables,ps,rs,p_prior,r_prior,cfg:LossConfig,generator=None,
              gold_interface_p=None,gold_interface_r=None,gold_contact_pairs=None,
              gold_contact_types=None,
              p_score_mask=None,r_score_mask=None,sample_id=None,cache_protocol=None):
    p_local,r_local=tables.local(ps,rs)
    p_logits,r_logits=p_prior+p_local,r_prior+r_local
    scope='gold_interface' if cfg.interface_only else cfg.singleton_scope
    graph_p=tables.p.unique(); graph_r=tables.r.unique()
    gold_p=tables.p.new_empty(0) if gold_interface_p is None else gold_interface_p
    gold_r=tables.r.new_empty(0) if gold_interface_r is None else gold_interface_r
    p_gold_covered=gold_p[torch.isin(gold_p,graph_p)]
    r_gold_covered=gold_r[torch.isin(gold_r,graph_r)]
    p_gold_coverage=1. if not len(gold_p) else len(p_gold_covered)/len(gold_p)
    r_gold_coverage=1. if not len(gold_r) else len(r_gold_covered)/len(gold_r)
    if scope == 'gold_interface':
        # Only positions with actual adapter input contribute to adapter training.
        p_ids=p_gold_covered
        r_ids=r_gold_covered
    elif scope == 'all':
        p_ids=torch.arange(len(ps),device=ps.device)
        r_ids=torch.arange(len(rs),device=rs.device)
    else:
        raise ValueError(f'Unknown singleton_scope: {scope}')
    p_ids=_select(p_ids,cfg.max_protein_sites,generator)
    r_ids=_select(r_ids,cfg.max_rna_sites,generator)
    _require_score_coverage(p_score_mask,p_ids,'protein',scope,sample_id,cache_protocol)
    _require_score_coverage(r_score_mask,r_ids,'rna',scope,sample_id,cache_protocol)
    zero=(tables.up.sum()+tables.ur.sum()+tables.j.sum()+
          (tables.contact_logits.sum() if tables.contact_logits is not None else 0))*0
    p_ce=F.cross_entropy(p_logits[p_ids],ps[p_ids],label_smoothing=cfg.label_smoothing) if len(p_ids) else zero
    r_ce=F.cross_entropy(r_logits[r_ids],rs[r_ids],label_smoothing=cfg.label_smoothing) if len(r_ids) else zero
    if min(p_gold_coverage,r_gold_coverage) < cfg.min_gold_residue_graph_coverage:
        raise ValueError(f'Gold-interface graph coverage below threshold: sample={sample_id or "<unknown>"} '
                         f'protein={p_gold_coverage:.6f} rna={r_gold_coverage:.6f} '
                         f'min={cfg.min_gold_residue_graph_coverage:.6f}')
    near_p=graph_p[~torch.isin(graph_p,gold_p)]
    near_r=graph_r[~torch.isin(graph_r,gold_r)]
    if cfg.near_interface_aux_weight:
        _require_score_coverage(p_score_mask,near_p,'protein','near_interface_aux',sample_id,cache_protocol)
        _require_score_coverage(r_score_mask,near_r,'rna','near_interface_aux',sample_id,cache_protocol)
    near_p_ce=F.cross_entropy(p_logits[near_p],ps[near_p],label_smoothing=cfg.label_smoothing) if len(near_p) else zero
    near_r_ce=F.cross_entropy(r_logits[near_r],rs[near_r],label_smoothing=cfg.label_smoothing) if len(near_r) else zero
    if cfg.pair_scope == 'gold_contacts':
        candidate_edges=gold_edge_ids(tables,gold_contact_pairs)
    elif cfg.pair_scope == 'graph':
        candidate_edges=torch.arange(tables.p.numel(),device=ps.device)
    else:
        raise ValueError(f'Unknown pair_scope: {cfg.pair_scope}')
    gold_pair_total=0 if gold_contact_pairs is None else len(gold_contact_pairs)
    gold_pair_coverage=1. if not gold_pair_total else len(gold_edge_ids(tables,gold_contact_pairs))/gold_pair_total
    if cfg.pair_scope == 'gold_contacts' and gold_pair_coverage < cfg.min_gold_contact_graph_coverage:
        raise ValueError(f'Gold-contact graph coverage below threshold: sample={sample_id or "<unknown>"} '
                         f'coverage={gold_pair_coverage:.6f} min={cfg.min_gold_contact_graph_coverage:.6f}')
    edges=_select(candidate_edges,cfg.max_pairs,generator)
    if len(edges) and cfg.pair_weight:
        _require_score_coverage(p_score_mask,tables.p[edges],'protein',f'pair:{cfg.pair_scope}',sample_id,cache_protocol)
        _require_score_coverage(r_score_mask,tables.r[edges],'rna',f'pair:{cfg.pair_scope}',sample_id,cache_protocol)
        scores=paired_logits(tables,ps,rs,p_prior,r_prior,edges,(p_local,r_local))
        targets=ps[tables.p[edges]]*4+rs[tables.r[edges]]
        pair_ce=F.cross_entropy(scores.flatten(1),targets,label_smoothing=cfg.label_smoothing)
    else:
        pair_ce=zero
    contact_edge_ids,contact_targets=gold_edge_types(
        tables,gold_contact_pairs,gold_contact_types)
    if cfg.contact_aux_weight:
        if tables.contact_logits is None:
            raise ValueError('contact_aux_weight requires adapter.contact_aux_classes=3')
        if gold_contact_pairs is not None and gold_contact_pairs.numel() and not len(contact_targets):
            raise ValueError('contact auxiliary labels are absent; rebuild V3 cache with gold_contact_types')
        if len(contact_targets) and (int(contact_targets.min()) < 0 or int(contact_targets.max()) > 2):
            raise ValueError('gold contact type must be in [0,2]')
        contact_ce=(F.cross_entropy(tables.contact_logits[contact_edge_ids],contact_targets)
                    if len(contact_edge_ids) else zero)
    else:
        contact_ce=zero
    reg=tables.regularization()
    # p_ce/r_ce are means within each complex and side, so chain length cannot
    # silently dominate the configured protein/RNA weights.
    loss=(cfg.protein_weight*p_ce+cfg.rna_weight*r_ce+cfg.pair_weight*pair_ce+
          cfg.near_interface_aux_weight*(near_p_ce+near_r_ce)+cfg.regularization*reg)
    loss=loss+cfg.contact_aux_weight*contact_ce
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite loss; stop instead of silently skipping the sample')
    return loss,{'p_ce':float(p_ce.detach()),'r_ce':float(r_ce.detach()),
                 'pair_ce':float(pair_ce.detach()),'regularization':float(reg.detach()),
                 'near_p_ce':float(near_p_ce.detach()),'near_r_ce':float(near_r_ce.detach()),
                 'contact_ce':float(contact_ce.detach()),'contact_sites':len(contact_edge_ids),
                 'p_sites':len(p_ids),'r_sites':len(r_ids),'pair_sites':len(edges),
                 'gold_pairs_in_graph':len(candidate_edges),
                 'gold_pairs_total':gold_pair_total,'gold_contact_graph_coverage':gold_pair_coverage,
                 'p_total':len(ps),'r_total':len(rs),'p_graph_endpoints':len(graph_p),'r_graph_endpoints':len(graph_r),
                 'p_gold_intersect_graph':int(torch.isin(gold_p,graph_p).sum()),
                 'r_gold_intersect_graph':int(torch.isin(gold_r,graph_r).sum()),
                 'p_gold_total':len(gold_p),'r_gold_total':len(gold_r),
                 'p_gold_graph_coverage':p_gold_coverage,'r_gold_graph_coverage':r_gold_coverage,
                 'protein_correction_rms':float(tables.up.detach().float().square().mean().sqrt()),
                 'rna_correction_rms':float(tables.ur.detach().float().square().mean().sqrt()),
                 'pair_correction_rms':float(tables.j.detach().float().square().mean().sqrt()) if tables.j.numel() else 0.}
