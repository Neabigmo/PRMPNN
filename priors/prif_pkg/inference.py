"""Unified constrained sequence design: proposals, reranking, exact local updates.

The Gibbs transition is exact for exp(F/T), using full AR prior rescoring.
A finite run from reranked proposals is NOT claimed to be an equilibrium sample.
Update sites are chosen independently of sequence state. Greedy mode is clearly
labelled optimization, not MCMC. Unknown native identities never initialize free
positions; only a fixed-position value can enter the request.
"""
from __future__ import annotations
from dataclasses import dataclass,asdict
from pathlib import Path
import math
import torch
from .schema import Complex,AA,RNA,decode_sequence
from .geometry import GeometryConfig,build_graph
from .factors import FactorTables
from .runtime import atomic_json,atomic_torch,safe_load,digest,tensor_digest,EventLog,exclusive_lock,StopFlag


@dataclass
class DesignConfig:
    candidates_per_prior: int = 8
    outputs: int = 4
    updates: int = 20
    pair_probability: float = 0.5
    strategy: str = 'refine' # independent, rerank, refine
    factor_mode: str = 'full' # prior, geometry, full (inference ablation only)
    mode: str = 'gibbs' # gibbs or greedy
    temperature: float = 1.0
    proposal_temperature: float = 1.0
    seed: int = 0

    def validate(self):
        if self.candidates_per_prior<1 or not 1<=self.outputs<=self.candidates_per_prior**2:
            raise ValueError('Output count must be between 1 and K^2')
        if self.strategy not in ('independent','rerank','refine') or self.factor_mode not in ('prior','geometry','full'):
            raise ValueError('Invalid inference strategy/factor_mode')
        if self.strategy!='refine' and self.updates!=0:
            raise ValueError('independent/rerank strategies require updates=0')
        if self.strategy=='independent' and self.outputs>self.candidates_per_prior:
            raise ValueError('Independent pairing requires outputs <= candidates_per_prior')
        if self.updates<0 or not 0<=self.pair_probability<1:
            raise ValueError('updates >= 0 and 0 <= pair_probability < 1 (single-site moves keep reachability) required')
        if self.mode not in ('gibbs','greedy') or self.temperature<=0 or self.proposal_temperature<=0:
            raise ValueError('Invalid decoder mode/temperature')
        return self


@dataclass
class Constraints:
    p_fixed: torch.Tensor
    r_fixed: torch.Tensor
    p_values: torch.Tensor
    r_values: torch.Tensor

    def sanitized(self):
        for fixed,values,A in [(self.p_fixed,self.p_values,20),(self.r_fixed,self.r_values,4)]:
            if fixed.dtype!=torch.bool or values.dtype!=torch.long or fixed.shape!=values.shape:
                raise ValueError('Fixed masks and values must be aligned bool/long tensors')
            if ((values[fixed]<0)|(values[fixed]>=A)).any():
                raise ValueError('Invalid fixed token')
        return Constraints(self.p_fixed,self.r_fixed,torch.where(self.p_fixed,self.p_values,0),
                           torch.where(self.r_fixed,self.r_values,0))

    def to(self,device):
        return Constraints(*(getattr(self,k).to(device) for k in ('p_fixed','r_fixed','p_values','r_values')))

    def state(self):
        return {k:getattr(self,k).cpu() for k in ('p_fixed','r_fixed','p_values','r_values')}

    def fingerprint(self):
        c=self.sanitized()
        return digest({k:tensor_digest(v) for k,v in c.state().items()})


def make_constraints(sample:Complex,task:str,graph=None,spec:dict|None=None):
    """local requires explicit design_indices. Indexing is zero-based model order."""
    pf=torch.ones(sample.protein.n,dtype=torch.bool)
    rf=torch.ones(sample.rna.n,dtype=torch.bool)
    if task=='joint':
        pf[:]=False;rf[:]=False
    elif task=='protein':
        pf[:]=False
    elif task=='rna':
        rf[:]=False
    elif task=='interface':
        if graph is None:
            raise ValueError('interface task requires backbone-defined graph')
        pf[graph.p.unique().cpu()]=False
        rf[graph.r.unique().cpu()]=False
    elif task!='local':
        raise ValueError('Task must be joint/protein/rna/interface/local')
    if spec:
        from .schema import encode_sequence
        for name,mask,alphabet in [('protein',pf,AA),('rna',rf,RNA)]:
            entry=spec.get(name,{})
            if 'design_indices' in entry:
                inds=entry['design_indices']
                if any(not isinstance(i,int) or not 0<=i<len(mask) for i in inds):
                    raise ValueError(f'{name}: invalid design index')
                mask[:]=True
                mask[inds]=False
            if 'fixed_indices' in entry:
                if any(not isinstance(i,int) or not 0<=i<len(mask) for i in entry['fixed_indices']):
                    raise ValueError('Invalid fixed index')
                mask[entry['fixed_indices']]=True
    elif task=='local':
        raise ValueError('local task needs a constraint JSON with design_indices')
    pvalues=sample.p_seq.clone();rvalues=sample.r_seq.clone()
    if spec:
        from .schema import encode_sequence
        for name,alphabet,values in [('protein',AA,pvalues),('rna',RNA,rvalues)]:
            s=spec.get(name,{}).get('fixed_sequence')
            if s is not None:
                replacement=encode_sequence(s,alphabet)
                if replacement.shape!=values.shape:
                    raise ValueError('fixed_sequence length does not match backbone')
                values[:]=replacement
    return Constraints(pf,rf,pvalues,rvalues).sanitized()


class JointScorer:
    def __init__(self,priors,contexts,tables:FactorTables):
        self.p_prior,self.r_prior=priors
        self.pc,self.rc=contexts
        self.tables=tables

    @torch.no_grad()
    def score(self,ps,rs):
        if ps.ndim==1:
            ps,rs=ps[None],rs[None]
        return self.p_prior.score(self.pc,ps)+self.r_prior.score(self.rc,rs)+self.tables.score(ps,rs).double()

    @torch.no_grad()
    def site(self,ps,rs,kind,index):
        seq,prior,ctx=(ps,self.p_prior,self.pc) if kind=='p' else (rs,self.r_prior,self.rc)
        candidates=seq[None].repeat(prior.alphabet_size,1)
        candidates[:,index]=torch.arange(prior.alphabet_size,device=seq.device)
        values=prior.score(ctx,candidates)
        local=self.tables.local(ps,rs)[0 if kind=='p' else 1][index]
        # Constants depending only on the other molecule/positions cancel.
        return values+local.double()

    @torch.no_grad()
    def pair(self,ps,rs,edge):
        i,j=int(self.tables.p[edge]),int(self.tables.r[edge])
        pv=ps[None].repeat(20,1);rv=rs[None].repeat(4,1)
        pv[:,i]=torch.arange(20,device=ps.device)
        rv[:,j]=torch.arange(4,device=rs.device)
        pscore=self.p_prior.score(self.pc,pv)
        rscore=self.r_prior.score(self.rc,rv)
        correction=self.tables.pair(ps,rs,torch.tensor([edge],device=ps.device))[0]
        return pscore[:,None]+rscore[None,:]+correction.double()


def _choice(logits,cfg,generator):
    flat=logits.flatten()
    if not torch.isfinite(flat).all():
        raise FloatingPointError('Nonfinite candidate score')
    if cfg.mode=='greedy':
        return int(flat.argmax())
    return int(torch.multinomial(torch.softmax((flat-flat.max())/cfg.temperature,dim=-1),1,generator=generator))


@torch.no_grad()
def design(sample,adapter,priors,geometry_cfg,request:Constraints,cfg:DesignConfig,out_dir,
           adapter_identity:str,resume=False,stop_after_updates=None):
    cfg.validate()
    adapter.eval()
    device=priors[0].device
    if priors[1].device!=device:
        raise ValueError('Design currently requires both priors on the same device')
    req=request.sanitized().to(device)
    if len(req.p_fixed)!=sample.protein.n or len(req.r_fixed)!=sample.rna.n:
        raise ValueError('Constraint lengths mismatch')
    pc=priors[0].encode(sample.protein,sample.id)
    rc=priors[1].encode(sample.rna,sample.id)
    graph=build_graph(sample.protein,sample.rna,geometry_cfg).to(device)
    tables=adapter(graph,pc.h[0],rc.h[0]).detached()
    if cfg.factor_mode=='prior':
        tables=FactorTables(torch.zeros_like(tables.up),torch.zeros_like(tables.ur),torch.zeros_like(tables.j),tables.p,tables.r)
    elif cfg.factor_mode=='geometry':
        tables=FactorTables(tables.up,tables.ur,torch.zeros_like(tables.j),tables.p,tables.r)
    scorer=JointScorer(priors,(pc,rc),tables)
    root=Path(out_dir)
    root.mkdir(parents=True,exist_ok=True)
    identity=digest({'adapter':adapter_identity,'p_prior':priors[0].fingerprint,'r_prior':priors[1].fingerprint,
                     'protein_backbone':sample.protein.fingerprint(),'rna_backbone':sample.rna.fingerprint(),
                     'constraints':req.fingerprint(),'config':asdict(cfg),'geometry':asdict(geometry_cfg)})
    state_path=root/'decode_state.pt'
    generator=torch.Generator(device=device).manual_seed(cfg.seed)
    eligible_edges=torch.where((~req.p_fixed[graph.p])&(~req.r_fixed[graph.r]))[0]
    p_free=torch.where(~req.p_fixed)[0]
    r_free=torch.where(~req.r_fixed)[0]
    total_free=len(p_free)+len(r_free)
    with exclusive_lock(root/'decode.lock'),EventLog(root/'logs') as log,StopFlag() as flag:
        def commit(state):
            state['rng']=generator.get_state().cpu()
            state['identity']=identity
            atomic_torch(state_path,state)
            atomic_json(root/'progress.json',{'particle':state['particle'],'update':state['update'],
                                             'completed_updates':state['completed_updates'],
                                             'outputs':cfg.outputs,'updates_per_output':cfg.updates,'identity':identity})
        if resume:
            state=safe_load(state_path)
            if state['identity']!=identity:
                raise ValueError('Decode resume mismatch: geometry/prior/weights/constraints/config changed')
            generator.set_state(state['rng'])
        else:
            if state_path.exists():
                raise FileExistsError('Decode state exists; use --resume or a new output directory')
            p=priors[0].sample(pc,cfg.candidates_per_prior,req.p_fixed,req.p_values,cfg.proposal_temperature,generator)
            r=priors[1].sample(rc,cfg.candidates_per_prior,req.r_fixed,req.r_values,cfg.proposal_temperature,generator)
            kp,kr=p.shape[0],r.shape[0]
            if cfg.strategy=='independent':
                # No learned selection: pair proposals by index in draw order.
                ps,rs=p,r
                scores=priors[0].score(pc,p)+priors[1].score(rc,r)+tables.score(ps,rs).double()
                keep=torch.arange(cfg.outputs,device=device)
                proposal_count=kp
            else:
                ps=p.repeat_interleave(kr,dim=0)
                rs=r.repeat(kp,1)
                # Score priors only K+K times; add all K^2 factor combinations.
                qp=priors[0].score(pc,p).repeat_interleave(kr)
                qr=priors[1].score(rc,r).repeat(kp)
                scores=qp+qr+tables.score(ps,rs).double()
                keep=torch.argsort(scores,descending=True,stable=True)[:cfg.outputs]
                proposal_count=kp*kr
            state={'particle':0,'update':0,'completed_updates':0,'ps':ps[keep].cpu(),'rs':rs[keep].cpu(),
                   'best_ps':ps[keep].cpu(),'best_rs':rs[keep].cpu(),'best_scores':scores[keep].cpu(),
                   'initial_scores':scores[keep].cpu(),'finished':False,'constraints':req.state()}
            commit(state)
            log.emit('proposals_selected',proposals=proposal_count,outputs=cfg.outputs,strategy=cfg.strategy,
                     original_prior_evaluations=kp+kr,identity=identity)
        while state['particle']<cfg.outputs:
            n=state['particle']
            ps=state['ps'][n].to(device);rs=state['rs'][n].to(device)
            while state['update']<cfg.updates and total_free:
                tic=__import__('time').monotonic()
                use_pair=len(eligible_edges)>0 and float(torch.rand((),device=device,generator=generator))<cfg.pair_probability
                if use_pair:
                    edge=int(eligible_edges[int(torch.randint(len(eligible_edges),(1,),device=device,generator=generator))])
                    choice=_choice(scorer.pair(ps,rs,edge),cfg,generator)
                    i,j=int(graph.p[edge]),int(graph.r[edge])
                    ps[i],rs[j]=choice//4,choice%4
                    move={'kind':'pair','protein_index':i,'rna_index':j}
                else:
                    v=int(torch.randint(total_free,(1,),device=device,generator=generator))
                    if v<len(p_free):
                        i=int(p_free[v]);ps[i]=_choice(scorer.site(ps,rs,'p',i),cfg,generator)
                        move={'kind':'protein','index':i}
                    else:
                        j=int(r_free[v-len(p_free)]);rs[j]=_choice(scorer.site(ps,rs,'r',j),cfg,generator)
                        move={'kind':'rna','index':j}
                if not torch.equal(ps[req.p_fixed],req.p_values[req.p_fixed]) or not torch.equal(rs[req.r_fixed],req.r_values[req.r_fixed]):
                    raise AssertionError('A decoder update modified a fixed position')
                score=float(scorer.score(ps,rs)[0])
                state['ps'][n]=ps.cpu();state['rs'][n]=rs.cpu()
                if score>float(state['best_scores'][n]):
                    state['best_scores'][n]=score
                    state['best_ps'][n]=ps.cpu();state['best_rs'][n]=rs.cpu()
                state['update']+=1;state['completed_updates']+=1
                commit(state)
                log.emit('decode_update',particle=n,update=state['update'],step=state['completed_updates'],
                         score=score,best_score=float(state['best_scores'][n]),move=move,
                         seconds=__import__('time').monotonic()-tic)
                if flag.requested or (stop_after_updates is not None and state['completed_updates']>=stop_after_updates):
                    log.emit('decode_stopped_safely',completed_updates=state['completed_updates'])
                    return {'status':'interrupted','state_path':str(state_path)}
            state['particle']+=1;state['update']=0
            commit(state)
        state['finished']=True
        commit(state)
        result=[]
        # Best-of-trajectory outputs are OPTIMIZATION results, not equilibrium samples.
        for i in range(cfg.outputs):
            ps,rs=state['best_ps'][i],state['best_rs'][i]
            result.append({'design_id':i,'protein':decode_sequence(ps,AA),'rna':decode_sequence(rs,RNA),
                           'score':float(state['best_scores'][i]),'initial_score':float(state['initial_scores'][i]),
                           'prior_protein_score':float(priors[0].score(pc,ps.to(device))[0]),
                           'prior_rna_score':float(priors[1].score(rc,rs.to(device))[0]),
                           'unary_score':float(tables.up[torch.arange(len(ps),device=device),ps.to(device)].sum()+tables.ur[torch.arange(len(rs),device=device),rs.to(device)].sum()),
                           'coupling_score':float(tables.j[torch.arange(len(tables.p),device=device),ps.to(device)[tables.p],rs.to(device)[tables.r]].sum()),
                           'protein_free_recovery':float((ps[~request.p_fixed]==sample.p_seq[~request.p_fixed]).float().mean()) if (~request.p_fixed).any() else None,
                           'rna_free_recovery':float((rs[~request.r_fixed]==sample.r_seq[~request.r_fixed]).float().mean()) if (~request.r_fixed).any() else None})
        from .runtime import _replace
        fasta=''.join(f'>{sample.id}|design={d["design_id"]}|protein\n{d["protein"]}\n>{sample.id}|design={d["design_id"]}|rna\n{d["rna"]}\n' for d in result)
        _replace(root/'designs.fasta',lambda f:f.write(fasta.encode()))
        distances=[]
        for i in range(cfg.outputs):
            for j in range(i):
                p=(state['best_ps'][i][~request.p_fixed]!=state['best_ps'][j][~request.p_fixed]).sum()
                r=(state['best_rs'][i][~request.r_fixed]!=state['best_rs'][j][~request.r_fixed]).sum()
                distances.append(float(p+r)/max(1,total_free))
        output={'status':'complete','sample_id':sample.id,'identity':identity,'config':asdict(cfg),
                'output_semantics':'best-of-trajectory constrained designs; not equilibrium samples or affinity estimates',
                'mean_pairwise_free_hamming':sum(distances)/len(distances) if distances else 0.,
                'designs':result,'residue_map':sample.metadata.get('residue_map',{}),
                'structural_validation':'not performed; use an independent predictor/experiment'}
        atomic_json(root/'designs.json',output)
        log.emit('design_complete',outputs=len(result),completed_updates=state['completed_updates'])
        return output
