"""Labelled-context pseudolikelihood metrics, separated from free generation."""
from __future__ import annotations
import math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .cache import device_item
from .objectives import conditional_logits,paired_logits,gold_edge_ids
from .runtime import atomic_json,atomic_torch,safe_load,digest,tensor_digest,implementation_hash,exclusive_lock,StopFlag


def token_metrics(logits,targets,indices=None,available=True,reason=None,coverage=None):
    if not available:
        return {'count':0,'nll':None,'recovery':None,'nll_sum':0.,'correct':0,
                'available':False,'reason':reason,'score_coverage':coverage}
    if indices is not None:
        logits,targets=logits[indices],targets[indices]
    n=len(targets)
    if n==0:
        return {'count':0,'nll':None,'recovery':None,'nll_sum':0.,'correct':0,
                'available':True,'reason':None,'score_coverage':coverage}
    loss=F.cross_entropy(logits.float(),targets,reduction='none')
    correct=int((logits.argmax(-1)==targets).sum())
    return {'count':n,'nll':float(loss.mean()),'recovery':correct/n,
            'nll_sum':float(loss.double().sum()),'correct':correct,
            'available':True,'reason':None,'score_coverage':coverage}


def summarize_records(records):
    summary={}
    keys=('protein','rna','protein_interface','rna_interface','pair_gold_contact','pair_near_graph','pair_all_graph')
    for key in keys:
        selected=[r[key] for r in records if r[key]['count']]
        count=sum(r['count'] for r in selected)
        summary[key]={'count':count,'complexes':len(selected),
                      'token_weighted_nll':sum(r['nll_sum'] for r in selected)/count if count else None,
                      'token_weighted_recovery':sum(r['correct'] for r in selected)/count if count else None,
                      'complex_macro_nll':float(np.mean([r['nll'] for r in selected])) if selected else None,
                      'complex_macro_recovery':float(np.mean([r['recovery'] for r in selected])) if selected else None}
        entries=[r[key] for r in records]
        summary[key]['available_complexes']=sum(bool(x.get('available',True)) for x in entries)
        summary[key]['unavailable_complexes']=sum(not bool(x.get('available',True)) for x in entries)
    vals=[summary[k]['complex_macro_nll'] for k in ('protein_interface','rna_interface')]
    if any(v is None for v in vals):
        vals=[summary[k]['complex_macro_nll'] for k in ('protein','rna')]
    # Retained for reporting compatibility only. Training selection uses the
    # explicit per-side deltas assembled below, never this average.
    summary['selection_nll']=float(np.mean(vals)) if all(v is not None for v in vals) else None
    return summary


@torch.no_grad()
def _evaluate_impl(adapter,dataset,device='cpu',out_dir=None,save_predictions=False,max_complexes=0,resume=False,stop_flag=None):
    adapter.eval()
    score_modes=dataset.index['protocol'].get('scores',{})
    if score_modes.get('protein')!=score_modes.get('rna'):
        raise ValueError('Mixed protein/RNA prior score modes are not valid for joint evaluation')
    records,baseline=[] ,[]
    ids=range(min(len(dataset),max_complexes)) if max_complexes>0 else range(len(dataset))
    out=Path(out_dir) if out_dir else None
    identity=digest({'model':{k:tensor_digest(v) for k,v in adapter.state_dict().items()},
                     'dataset':dataset.fingerprint,'limit':max_complexes,'save_predictions':save_predictions,
                     'implementation':implementation_hash()})
    if resume:
        if out is None:
            raise ValueError('Evaluation resume requires out_dir')
        saved=safe_load(out/'evaluation_state.pt')
        if saved['identity']!=identity:
            raise ValueError('Evaluation resume identity mismatch')
        records,baseline=saved['records'],saved['baseline']
        if [r['id'] for r in records]!=dataset.ids[:len(records)]:
            raise ValueError('Evaluation resume record ordering mismatch')
    for ix in list(ids)[len(records):]:
        item=dataset[ix]
        x=device_item(item,device)
        t=adapter(x['graph'],x['hp'],x['hr'])
        local=t.local(x['ps'],x['rs'])
        p,r=local[0]+x['p_scores'],local[1]+x['r_scores']
        edges=torch.arange(t.p.numel(),device=device)
        target=x['ps'][t.p]*4+x['rs'][t.r]
        meta=item['sample']['metadata']
        # Real atom-contact labels are evaluation-only and independent of graph radius.
        pi=torch.tensor(meta.get('gold_interface_p',[]),dtype=torch.long,device=device)
        ri=torch.tensor(meta.get('gold_interface_r',[]),dtype=torch.long,device=device)
        gold_edges=gold_edge_ids(t,x['gold_contact_pairs'])
        gold_mask=torch.zeros(len(edges),dtype=torch.bool,device=device)
        gold_mask[gold_edges]=True
        near_edges=edges[~gold_mask]
        def pair_metric(edge_ids,with_adapter):
            endpoint_ok=x['p_score_mask'][t.p[edge_ids]] & x['r_score_mask'][t.r[edge_ids]]
            coverage=1. if not len(edge_ids) else float(endpoint_ok.float().mean())
            if not bool(endpoint_ok.all()):
                return token_metrics(p.new_empty((0,80)),target.new_empty(0),available=False,
                    reason='prior score coverage incomplete for requested edge scope',coverage=coverage)
            if with_adapter:
                logits=torch.cat([paired_logits(t,x['ps'],x['rs'],x['p_scores'],x['r_scores'],part,local).flatten(1)
                                  for part in edge_ids.split(2048)]) if len(edge_ids) else p.new_empty((0,80))
            else:
                logits=(x['p_scores'][t.p[edge_ids],:,None]+x['r_scores'][t.r[edge_ids],None,:]).flatten(1)
            return token_metrics(logits,target[edge_ids],coverage=coverage)
        gold_total=len(x['gold_contact_pairs'])
        graph_gold_coverage=1. if not gold_total else len(gold_edges)/gold_total
        for store,pp,rr,with_adapter in [(records,p,r,True),(baseline,x['p_scores'],x['r_scores'],False)]:
            p_interface_ok=bool(x['p_score_mask'][pi].all()) if len(pi) else True
            r_interface_ok=bool(x['r_score_mask'][ri].all()) if len(ri) else True
            if not p_interface_ok or not r_interface_ok:
                raise ValueError(f'Gold-interface score coverage incomplete for sample {item["sample"]["id"]}')
            store.append({'id':item['sample']['id'],'group':meta.get('group','unassigned'),
                          'protein':token_metrics(pp,x['ps'],torch.nonzero(x['p_score_mask']).flatten()),
                          'rna':token_metrics(rr,x['rs'],torch.nonzero(x['r_score_mask']).flatten()),
                          'protein_interface':token_metrics(pp,x['ps'],pi),'rna_interface':token_metrics(rr,x['rs'],ri),
                          'pair_gold_contact':pair_metric(gold_edges,with_adapter),
                          'pair_near_graph':pair_metric(near_edges,with_adapter),
                          'pair_all_graph':pair_metric(edges,with_adapter),
                          'gold_contact_pairs_total':gold_total,
                          'gold_contact_pairs_in_graph':len(gold_edges),
                          'gold_contact_graph_coverage':graph_gold_coverage,
                          'cache_score_site_scope':score_modes.get('site_scope','unknown')})
        if out:
            out.mkdir(parents=True,exist_ok=True)
            atomic_json(out/'progress.json',{'completed':len(records),'total':len(ids),'last_id':item['sample']['id'],
                                            'mode':'native_context_pseudolikelihood'})
            atomic_json(out/'per_complex.partial.json',records)
            if save_predictions:
                atomic_torch(out/'predictions'/(item['identity']+'.pt'),
                             {'id':item['sample']['id'],'protein_logits':p.cpu(),'rna_logits':r.cpu(),
                              'protein_targets':x['ps'].cpu(),'rna_targets':x['rs'].cpu(),
                              'context':'all other sequence positions native; NOT free generation'})
            atomic_torch(out/'evaluation_state.pt',{'identity':identity,'records':records,'baseline':baseline})
            if stop_flag is not None and stop_flag.requested:
                raise KeyboardInterrupt('Evaluation progress saved; rerun evaluate --resume')
    model_summary=summarize_records(records); prior_summary=summarize_records(baseline)
    side_deltas={}
    for side,key in [('protein','protein_interface'),('rna','rna_interface')]:
        mv=model_summary[key]['complex_macro_nll']; pv=prior_summary[key]['complex_macro_nll']
        side_deltas[side]=None if mv is None or pv is None else float(mv-pv)
    full=score_modes.get('protein')=='full_sequence_delta'
    metric_mode='full_score_conditional_nll' if full else 'teacher_forced_ar_token_nll'
    definition=('single/pair candidates enumerated from fixed-order full-sequence score deltas' if full else
                'native-sequence teacher-forced fixed-order AR token log-odds; not a global candidate energy')
    result={'mode':metric_mode,'nll_definition':definition,
            'split':dataset.split,'dataset_fingerprint':dataset.fingerprint,'model':model_summary,
            'prior':prior_summary,'side_interface_delta_nll':side_deltas,
            'selection_protocol':'side_interface_delta_v1',
            'score_coverage':{'site_scope':score_modes.get('site_scope','unknown'),
                              'unavailable_metrics_are_not_aggregated':True},
            'by_group':{},'per_complex':records,'baseline_per_complex':baseline}
    groups=sorted({r['group'] for r in records})
    for group in groups:
        result['by_group'][group]=summarize_records([r for r in records if r['group']==group])
    if out:
        atomic_json(out/'metrics.json',result)
    return result


def paired_bootstrap(records,baseline,key='rna_interface',replicates=2000,seed=0):
    """Complex-level paired bootstrap; no independence assumption over edges."""
    ref={x['id']:x for x in baseline}
    diffs=np.asarray([r[key]['nll']-ref[r['id']][key]['nll'] for r in records
                      if r[key]['count'] and ref[r['id']][key]['count']])
    if not len(diffs):
        return {'n':0,'mean_delta':None,'interval95':None}
    rng=np.random.default_rng(seed)
    estimates=np.asarray([rng.choice(diffs,len(diffs),replace=True).mean() for _ in range(replicates)])
    return {'n':len(diffs),'mean_delta':float(diffs.mean()),
            'interval95':[float(v) for v in np.quantile(estimates,[.025,.975])],
            'definition':'model NLL minus prior NLL; negative is better'}


def evaluate(adapter,dataset,device='cpu',out_dir=None,save_predictions=False,max_complexes=0,resume=False):
    if out_dir is None:
        return _evaluate_impl(adapter,dataset,device,None,save_predictions,max_complexes,resume)
    with exclusive_lock(Path(out_dir)/'evaluate.lock'),StopFlag() as flag:
        return _evaluate_impl(adapter,dataset,device,out_dir,save_predictions,max_complexes,resume,flag)
