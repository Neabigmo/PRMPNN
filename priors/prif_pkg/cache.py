"""Restartable frozen-prior caches, keyed by geometry, vocab, order and weights."""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
import os
import multiprocessing as mp
import time
import shutil
import torch
from torch.utils.data import Dataset
from .data import load_existing_dataset,parse_record
from .geometry import GeometryConfig,build_graph,InterfaceGraph
from .schema import Complex
from .runtime import atomic_json,atomic_torch,safe_load,digest,file_sha256,exclusive_lock,EventLog,StopFlag

CACHE_VERSION=7
CACHE_CODE_FILES=['schema.py','geometry.py','data.py','priors/mpnn.py','vendor/mpnn.py']


def protocol(priors,geom,score_site_scope='all'):
    from . import __version__
    from .runtime import implementation_hash
    return {'version':CACHE_VERSION,'code_version':__version__,
            'implementation':implementation_hash(CACHE_CODE_FILES),
            'prior_p':priors[0].protocol,'prior_r':priors[1].protocol,
            'geometry':asdict(geom),'label_protocol':'heavy_atom_gold_contacts_v1; all_other_native_positions_observed',
            'scores':{'protein':priors[0].score_mode,'rna':priors[1].score_mode,'site_scope':score_site_scope}}


def _parse_job(record):
    return parse_record(record).state()


def _prepare_phase(record):
    """Classify parser memory risk without opening the structure itself."""
    size_mb=os.path.getsize(record['resolved_path'])/(1024*1024)
    residues=int(record.get('total_protein_length',0))+int(record.get('total_rna_length',0))
    if size_mb<=5 and residues<=2500:
        return 'small',size_mb,residues
    if size_mb<=20 and residues<=4500:
        return 'medium',size_mb,residues
    return 'large',size_mb,residues


def prepare(config,priors,split_names=('train','val'),shard=0,num_shards=1,workers=0,phase_names=None):
    if not 0<=shard<num_shards:
        raise ValueError('Invalid shard index')
    d=config['data']
    records,splits,manifest_fp=load_existing_dataset(
        d['records'], d['splits'], d.get('raw_root'),
        d.get('chain_id_namespace', 'auth_asym_id'),
        required_splits=split_names,
    )
    geom=GeometryConfig(**config['geometry']).validate()
    score_site_scope=config.get('cache',{}).get('score_site_scope','all')
    if score_site_scope not in ('all','graph_and_gold','gold_only'):
        raise ValueError('cache.score_site_scope must be all, graph_and_gold, or gold_only')
    prot=protocol(priors,geom,score_site_scope)
    proto_fp=digest(prot)
    root=Path(d['cache_dir'])/proto_fp[:16]
    root.mkdir(parents=True,exist_ok=True)
    index_path=root/'index.json'
    # Existing split membership is read-only. Only explicitly requested splits'
    # structure bytes are hashed/read; preparing train/val never opens test data.
    ids=[i for s in split_names for i in splits[s]]
    skeleton={'protocol':prot,'protocol_hash':proto_fp,'manifest_fingerprint':manifest_fp,
              'splits':splits,'source_records_sha256':file_sha256(d['records']),
              'source_splits_sha256':file_sha256(d['splits'])}
    def build_identity(key):
        raw_sha=file_sha256(records[key]['resolved_path'])
        current=digest({
            'id':key, 'record':records[key],
            'raw_sha256':raw_sha,
            'protocol':proto_fp,
        })
        # Caches may be resumed on another operating system.  Older v7
        # identities included the machine-specific resolved path even though
        # the source manifest and structure bytes were identical.  Compute the
        # exact historical Windows-style identity as a narrowly-scoped
        # migration proof; the manifest hash and raw-byte hash remain checked.
        legacy_record=dict(records[key])
        source_path=legacy_record.get('tensor_path',legacy_record.get('file_path'))
        legacy=None
        if source_path:
            legacy_record['resolved_path']=str(source_path)
            legacy=digest({'id':key,'record':legacy_record,
                           'raw_sha256':raw_sha,'protocol':proto_fp})
        return key,current,legacy
    hash_workers=min(16,os.cpu_count() or 1,len(ids))
    print(f'Hashing {len(ids)} raw inputs with {hash_workers} threads',flush=True)
    with ThreadPoolExecutor(max_workers=hash_workers) as hash_pool:
        identity_rows=list(hash_pool.map(build_identity,ids))
    identities={key:current for key,current,_ in identity_rows}
    legacy_identities={key:legacy for key,_,legacy in identity_rows}
    with exclusive_lock(root/'index.lock',wait_seconds=60):
        if index_path.exists():
            old=safe_json(index_path)
            if any(old.get(k)!=v for k,v in skeleton.items()):
                raise ValueError('Cache manifest/protocol changed; use a new cache_dir')
            old_ids=old['identities']
            for key,value in identities.items():
                if key in old_ids and old_ids[key]!=value:
                    if old_ids[key]!=legacy_identities.get(key):
                        raise ValueError(f'Raw input changed for {key}; use a new cache_dir')
            # Preserve the established artifact names for verified portable
            # migrations; new split members still use the current identity.
            identities={**identities,**old_ids}
        atomic_json(index_path,{**skeleton,'identities':identities})
    ids=ids[shard::num_shards]
    available=len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else (os.cpu_count() or 1)
    budget=max(1,int(available*config['runtime'].get('cpu_fraction',.7))//num_shards)
    workers=max(0,min(budget-1,workers if workers>=0 else budget-1))
    torch.set_num_threads(max(1,budget-workers))
    pending=[i for i in ids if not (root/(identities[i]+'.pt')).is_file()]
    # Finish cheap inputs first and reduce concurrency only where each parsed
    # structure can consume substantial RAM. The CLI worker count is the cap.
    phase_caps={'small':workers,'medium':min(workers,8),'large':min(workers,3)}
    if phase_names is None:
        selected_phases=tuple(phase_caps)
    else:
        selected_phases=tuple(phase_names)
        if not selected_phases or len(set(selected_phases))!=len(selected_phases) or any(p not in phase_caps for p in selected_phases):
            raise ValueError('phase_names must be a non-empty unique subset of small,medium,large')
    phases={name:[] for name in phase_caps}
    for key in pending:
        name,size_mb,residues=_prepare_phase(records[key])
        phases[name].append((key,size_mb,residues))
    for values in phases.values():
        values.sort(key=lambda item:(item[1],item[2],item[0]))
    phases={name:phases[name] for name in selected_phases}
    selected_pending=sum(len(values) for values in phases.values())
    with EventLog(root/f'prepare_logs_shard{shard}') as log,StopFlag() as stop_flag:
        log.emit('prepare_start',total=len(ids),remaining=selected_pending,shard=shard,num_shards=num_shards,
                 phases=list(selected_phases),
                 protocol_hash=proto_fp,manifest_fingerprint=manifest_fp)
        completed=0
        try:
            for phase,items in phases.items():
                phase_workers=phase_caps[phase]
                log.emit('prepare_phase_start',phase=phase,total=len(items),workers=phase_workers)
                print(f'Preparing {phase} phase: {len(items)} inputs, {phase_workers} parser workers',flush=True)
                # Windows ``spawn`` imports this module (and therefore the full
                # PyTorch/CUDA DLL set) once per process.  With many parser
                # workers that exhausts commit/page-file space before useful
                # work begins.  Parsing independent structures is thread-safe
                # and its heavy gemmi/numpy/scipy kernels release the GIL, so a
                # thread pool preserves concurrency without N copies of torch.
                if not phase_workers:
                    executor=None
                elif os.name=='nt':
                    executor=ThreadPoolExecutor(max_workers=phase_workers)
                else:
                    executor=ProcessPoolExecutor(max_workers=phase_workers,mp_context=mp.get_context('spawn'))
                futures={}
                try:
                    for k,(key,_,_) in enumerate(items):
                        if executor:
                            # At most one result per parser may wait while the
                            # single GPU consumes the current sample.
                            for t in range(k,min(len(items),k+phase_workers)):
                                if t not in futures:
                                    futures[t]=executor.submit(_parse_job,records[items[t][0]])
                            state=futures.pop(k).result()
                            sample=Complex.from_state(state)
                        else:
                            sample=parse_record(records[key])
                        log.emit('sample_start',sample_id=key,phase=phase,
                                 protein_length=len(sample.p_seq),rna_length=len(sample.r_seq))
                        cache_one(sample,priors,geom,root,identities[key],proto_fp,log,
                                  sites_per_block=int(config.get('cache',{}).get('sites_per_block',4)),stop_flag=stop_flag,
                                  score_site_scope=score_site_scope)
                        completed+=1
                        log.emit('sample_complete',sample_id=key,completed=completed,
                                 remaining=selected_pending-completed,phase=phase,
                                 path=str(root/(identities[key]+'.pt')))
                finally:
                    if executor:
                        executor.shutdown(wait=True,cancel_futures=True)
                log.emit('prepare_phase_complete',phase=phase,completed=len(items))
        except BaseException as exc:
            log.emit('prepare_error',error_type=type(exc).__name__,message=str(exc))
            raise
        log.emit('prepare_complete',requested=len(ids),protocol_hash=proto_fp)
    return root


def safe_json(path):
    import json
    return json.loads(Path(path).read_text(encoding='utf-8'))


def cache_one(sample,priors,geom,root,key,proto_fp,log,sites_per_block=4,stop_flag=None,score_site_scope='all'):
    """Static tensors are written ONCE; durable score blocks are append-only.

    This avoids rewriting a potentially 30MB geometry tensor after every few
    mutations. A crash loses at most one in-flight score block. Final publication
    is atomic and incomplete work cannot be consumed by the trainer.
    """
    if sites_per_block<1:
        raise ValueError('sites_per_block must be positive')
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    final=root/(key+'.pt')
    work=root/(key+'.work')
    partial=work/'static.pt'
    if final.exists():
        item=safe_load(final)
        if not item.get('complete') or item['identity']!=key or item['protocol_hash']!=proto_fp:
            raise ValueError('Cache identity mismatch or incomplete published artifact')
        return
    with exclusive_lock(root/(key+'.lock')):
        work.mkdir(exist_ok=True)
        t=time.monotonic()
        pc=priors[0].encode(sample.protein,sample.id)
        rc=priors[1].encode(sample.rna,sample.id)
        if partial.exists():
            out=safe_load(partial)
            if out['identity']!=key or out['protocol_hash']!=proto_fp:
                raise ValueError('Partial cache identity mismatch')
            if not torch.equal(out['p_order'],pc.order.cpu()) or not torch.equal(out['r_order'],rc.order.cpu()):
                raise ValueError('Cached scoring order changed')
        else:
            parity_p=priors[0].verify_reference(pc,sample.p_seq)
            parity_r=priors[1].verify_reference(rc,sample.r_seq)
            graph=build_graph(sample.protein,sample.rna,geom)
            out={'version':CACHE_VERSION,'identity':key,'protocol_hash':proto_fp,
                 'sample':sample.state(),'graph':graph.state(),
                 'hp':pc.h[0].cpu().clone(),'hr':rc.h[0].cpu().clone(),
                 'p_order':pc.order.cpu(),'r_order':rc.order.cpu(),
                 'prior_parity':{'protein':parity_p,'rna':parity_r}}
            atomic_torch(partial,out)
        graph_state=out['graph']
        for name,prior,ctx,native,gold_key,edge_key in [
            ('p',priors[0],pc,sample.p_seq,'gold_interface_p','p'),
            ('r',priors[1],rc,sample.r_seq,'gold_interface_r','r')]:
            if score_site_scope=='all':
                target_sites=torch.arange(ctx.n,dtype=torch.long)
            elif score_site_scope=='gold_only':
                target_sites=torch.as_tensor(sample.metadata.get(gold_key,[]),dtype=torch.long).unique(sorted=True)
            else:
                target_sites=torch.cat([graph_state[edge_key].long().unique(),
                    torch.as_tensor(sample.metadata.get(gold_key,[]),dtype=torch.long)]).unique(sorted=True)
            scores=torch.zeros(ctx.n,prior.alphabet_size)
            score_mask=torch.zeros(ctx.n,dtype=torch.bool)
            done=0
            for path in sorted(work.glob(name+'_*.pt')):
                block=safe_load(path)
                if block['offset']!=done or block['identity']!=key:
                    raise ValueError('Non-contiguous or mismatched prior-cache block')
                values=block['scores']
                block_sites=block.get('sites',target_sites[done:done+len(values)])
                if (values.ndim!=2 or values.shape[1]!=prior.alphabet_size or len(values)<1 or
                    not torch.equal(block_sites,target_sites[done:done+len(values)])):
                    raise ValueError('Invalid prior-cache block shape')
                scores[block_sites]=values;score_mask[block_sites]=True
                done+=len(values)
            for offset,block in prior.mutation_blocks(ctx,native.to(ctx.device),start=done,sites_per_block=sites_per_block,
                                                      sites=target_sites.to(ctx.device)):
                if not torch.isfinite(block).all():
                    raise ValueError('Nonfinite prior mutation scores')
                values=block.cpu()
                block_sites=target_sites[offset:offset+len(values)]
                atomic_torch(work/f'{name}_{offset:09d}.pt',{'identity':key,'offset':offset,'sites':block_sites,'scores':values})
                scores[block_sites]=values;score_mask[block_sites]=True
                done=offset+len(values)
                atomic_json(work/'progress.json',{'sample_id':sample.id,'molecule':name,'done':done,'total':len(target_sites),
                                                 'elapsed_seconds':time.monotonic()-t})
                log.emit('prior_cache_block',sample_id=sample.id,molecule=name,done=done,total=len(target_sites),
                         elapsed_seconds=time.monotonic()-t)
                if stop_flag is not None and stop_flag.requested:
                    log.emit('cache_stopped_safely',sample_id=sample.id,molecule=name,done=done)
                    raise KeyboardInterrupt('Cache stopped at a durable block boundary; rerun prepare to continue')
            if done!=len(target_sites) or not torch.isfinite(scores[score_mask]).all():
                raise ValueError('Incomplete or nonfinite prior scores')
            out[name+'_scores']=scores
            out[name+'_score_mask']=score_mask
            out[name+'_done']=done
        out['complete']=True
        atomic_torch(final,out)
        shutil.rmtree(work)


class CacheDataset(Dataset):
    def __init__(self,root,split):
        self.root=Path(root)
        self.index=safe_json(self.root/'index.json')
        from .runtime import implementation_hash
        if self.index['protocol'].get('implementation')!=implementation_hash(CACHE_CODE_FILES):
            raise ValueError('Cache geometry/prior implementation changed; regenerate caches with prepare')
        if split not in self.index['splits']:
            raise ValueError(f'Unknown split {split}')
        self.ids=list(self.index['splits'][split])
        self.split=split
        missing=[key for key in self.ids if key not in self.index['identities'] or not (self.root/(self.index['identities'][key]+'.pt')).is_file()]
        if missing:
            raise FileNotFoundError(f'{len(missing)} {split} caches missing; first: {missing[:5]}')
        self.fingerprint=digest({'protocol':self.index['protocol_hash'],'manifest':self.index['manifest_fingerprint'],
                                 'ids':self.ids,'identities':[self.index['identities'][i] for i in self.ids]})

    def __len__(self):
        return len(self.ids)

    def __getitem__(self,k):
        key=self.index['identities'][self.ids[k]]
        item=safe_load(self.root/(key+'.pt'))
        if not item.get('complete') or item['identity']!=key or item['protocol_hash']!=self.index['protocol_hash']:
            raise ValueError('Incomplete or stale sample cache')
        return item


def device_item(item,device):
    if 'p_score_mask' not in item or 'r_score_mask' not in item:
        raise ValueError('Score coverage masks missing from cache; do not assume all positions scored')
    graph=InterfaceGraph(**item['graph']).to(device)
    meta=item['sample']['metadata']
    return {'graph':graph,'hp':item['hp'].to(device),'hr':item['hr'].to(device),
            'ps':item['sample']['p_seq'].to(device),'rs':item['sample']['r_seq'].to(device),
            'p_scores':item['p_scores'].to(device),'r_scores':item['r_scores'].to(device),
            'p_score_mask':item['p_score_mask'].to(device),
            'r_score_mask':item['r_score_mask'].to(device),
            'gold_interface_p':torch.as_tensor(meta.get('gold_interface_p',[]),dtype=torch.long,device=device),
            'gold_interface_r':torch.as_tensor(meta.get('gold_interface_r',[]),dtype=torch.long,device=device),
            'gold_contact_pairs':torch.as_tensor(meta.get('gold_contact_pairs',[]),dtype=torch.long,device=device).reshape(-1,2),
            'gold_contact_types':torch.as_tensor(meta.get('gold_contact_types',[]),dtype=torch.long,device=device)}


def validate_cache_settings(config,index):
    """Cached priors are authoritative; detect contradictory accessible config."""
    if asdict(GeometryConfig(**config['geometry']))!=index['protocol']['geometry']:
        raise ValueError('Configured geometry differs from selected cache protocol')
    prior_cfg=config.get('priors',{})
    authoritative=bool(config.get('cache',{}).get('authoritative',False))
    acknowledgement=config.get('cache',{}).get('authoritative_acknowledgement','')
    if authoritative and acknowledgement!='I_ACCEPT_CACHE_EMBEDDED_PRIOR_FINGERPRINTS':
        raise ValueError('cache.authoritative requires explicit authoritative_acknowledgement')
    for name,short in [('protein','p'),('rna','r')]:
        current=index['protocol']['prior_'+short]
        cfg=prior_cfg.get(name,{})
        path=cfg.get('checkpoint')
        if path:
            if not Path(path).is_file():
                if not authoritative:
                    raise FileNotFoundError(f'{name} configured checkpoint is missing: {path}')
            elif file_sha256(path)!=current['source'].get('checkpoint_sha256'):
                raise ValueError(f'{name} configured checkpoint differs from cached prior')
        for field in ('seed','order_mode'):
            if field in prior_cfg.get('scoring',{}) and prior_cfg['scoring'][field]!=current[field]:
                raise ValueError(f'{name} scoring protocol differs from prepared cache')
    cached_scope=index['protocol'].get('scores',{}).get('site_scope','all')
    configured_scope=config.get('cache',{}).get('score_site_scope',cached_scope)
    if configured_scope!=cached_scope:
        raise ValueError(f'Configured cache score scope {configured_scope} differs from selected cache protocol {cached_scope}')
    loss=config.get('training',{}).get('loss',{})
    singleton='gold_interface' if loss.get('interface_only',False) else loss.get('singleton_scope','all')
    pair_weight=float(loss.get('pair_weight',.1))
    pair_scope=loss.get('pair_scope','gold_contacts')
    near_weight=float(loss.get('near_interface_aux_weight',0.))
    failures=[]
    if singleton=='all' and cached_scope!='all':
        failures.append('singleton_scope=all requires score_site_scope=all')
    if singleton=='gold_interface' and cached_scope not in ('gold_only','graph_and_gold','all'):
        failures.append('gold_interface scores are unavailable')
    if near_weight>0 and cached_scope not in ('graph_and_gold','all'):
        failures.append('near_interface_aux_weight>0 requires graph_and_gold or all scores')
    if pair_weight>0 and pair_scope=='graph' and cached_scope not in ('graph_and_gold','all'):
        failures.append('pair_scope=graph requires graph_and_gold or all scores')
    if pair_weight>0 and pair_scope=='gold_contacts' and cached_scope not in ('gold_only','graph_and_gold','all'):
        failures.append('gold-contact endpoint scores are unavailable')
    if failures:
        raise ValueError(f'Cache/loss score coverage mismatch ({cached_scope}): '+'; '.join(failures))
