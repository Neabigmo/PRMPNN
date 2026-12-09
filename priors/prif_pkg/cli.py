"""Command-line workflows with no implicit splitting or prior retraining."""
from __future__ import annotations
import argparse
import json
from dataclasses import asdict
from pathlib import Path
import sys
import torch
from .config import load_config
from .runtime import atomic_json,safe_load,configure_threads,file_sha256


def cache_path(cfg,explicit=None):
    if explicit:
        return Path(explicit).resolve()
    base=Path(cfg['data']['cache_dir'])
    if (base/'index.json').is_file():
        return base
    dirs=[p.parent for p in base.glob('*/index.json')]
    if len(dirs)!=1:
        raise ValueError('Specify --cache-root; expected exactly one prepared protocol directory')
    return dirs[0]


def resolve_device(cfg):
    val=cfg['runtime'].get('device','auto')
    if val=='auto':
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    if str(val).startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('Requested CUDA device is unavailable')
    return val


def adapter_from_checkpoint(path,device):
    from .adapter import InterfaceAdapter,AdapterConfig
    ck=safe_load(path)
    model=InterfaceAdapter(ck['feature_dim'],AdapterConfig(**ck['adapter_config'])).to(device)
    model.load_state_dict(ck['model'],strict=True)
    return model.eval(),ck


def main(argv=None):
    parser=argparse.ArgumentParser(prog='prif')
    sub=parser.add_subparsers(dest='command',required=True)
    for name in ('doctor','prepare','train','evaluate','design','status'):
        p=sub.add_parser(name)
        p.add_argument('--config',required=True)
        if name in ('train','evaluate'):
            p.add_argument('--cache-root')
    prep=sub.choices['prepare']
    prep.add_argument('--splits',default='train,val')
    prep.add_argument('--workers',type=int,default=0)
    prep.add_argument('--shard',type=int,default=0)
    prep.add_argument('--num-shards',type=int,default=1)
    prep.add_argument('--phases',default='small,medium,large',
                      help='Comma-separated deterministic size phases to prepare')
    trainp=sub.choices['train']
    trainp.add_argument('--resume')
    trainp.add_argument('--init-from')
    trainp.add_argument('--stop-after-steps',type=int)
    ev=sub.choices['evaluate']
    ev.add_argument('--checkpoint',required=True)
    ev.add_argument('--split',choices=['val','test'],default='val')
    ev.add_argument('--output',required=True)
    ev.add_argument('--save-predictions',action='store_true')
    ev.add_argument('--resume',action='store_true')
    dec=sub.choices['design']
    dec.add_argument('--checkpoint',required=True)
    dec.add_argument('--sample-id',required=True)
    dec.add_argument('--task',choices=['protein','rna','joint','interface','local'],default='joint')
    dec.add_argument('--constraints')
    dec.add_argument('--output',required=True)
    dec.add_argument('--resume',action='store_true')
    dec.add_argument('--updates',type=int,default=20)
    dec.add_argument('--candidates',type=int,default=8)
    dec.add_argument('--outputs',type=int,default=4)
    dec.add_argument('--seed',type=int,default=0)
    dec.add_argument('--strategy',choices=['independent','rerank','refine'],default='refine')
    dec.add_argument('--factor-mode',choices=['prior','geometry','full'],default='full')
    dec.add_argument('--temperature',type=float,default=1.)
    dec.add_argument('--proposal-temperature',type=float,default=1.)
    dec.add_argument('--pair-probability',type=float,default=.5)
    dec.add_argument('--mode',choices=['gibbs','greedy'],default='gibbs')
    de=sub.add_parser('demo')
    de.add_argument('--output',required=True)
    de.add_argument('--updates',type=int,default=3)
    src=sub.add_parser('verify-sources')
    args=parser.parse_args(argv)
    try:
        if args.command=='verify-sources':
            base=Path(__file__).resolve().parents[1]
            manifest_path=base/'sources.lock.json'
            if not manifest_path.is_file():
                manifest_path=Path(__file__).resolve().parent/'_resources'/'sources.lock.json'
            manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
            errors=[]
            for file,expected in manifest['vendored_file_sha256'].items():
                if not (base/file).is_file() or file_sha256(base/file)!=expected:
                    errors.append(file)
            result={'verified':not errors,'mismatches':errors,'upstream_sources':manifest['sources']}
            print(json.dumps(result,indent=2))
            return 1 if errors else 0
        if args.command=='demo':
            from .demo import build_demo
            from .train import train
            from .evaluation import evaluate
            from .cache import CacheDataset
            from .inference import design,DesignConfig,make_constraints
            from .geometry import GeometryConfig
            configure_threads(.7)
            cfg,cache,samples,priors=build_demo(args.output)
            train(cfg,cache)
            path=Path(cfg['run_dir'])/'checkpoints'/'best.pt'
            model,_=adapter_from_checkpoint(path,'cpu')
            evaluate(model,CacheDataset(cache,'test'),'cpu',Path(args.output)/'evaluation',True)
            s=samples[-1]
            design(s,model,priors,GeometryConfig(**cfg['geometry']),make_constraints(s,'joint'),
                   DesignConfig(candidates_per_prior=2,outputs=2,updates=args.updates),Path(args.output)/'design',file_sha256(path))
            print(json.dumps({'status':'synthetic_demo_complete','biological_validation':False,'output':str(Path(args.output).resolve())}))
            return 0
        cfg=load_config(args.config)
        configure_threads(cfg['runtime'].get('cpu_fraction',.7))
        if args.command=='status':
            root=Path(cfg['run_dir'])
            found={str(p.relative_to(root)):json.loads(p.read_text()) for p in root.glob('**/last_rank*.json')}
            if (root/'checkpoint_status.json').exists():
                found['checkpoint']=json.loads((root/'checkpoint_status.json').read_text())
            print(json.dumps(found,indent=2))
            return 0
        if args.command=='train':
            from .train import train
            result=train(cfg,cache_path(cfg,args.cache_root),args.resume,args.init_from,args.stop_after_steps)
        elif args.command=='evaluate':
            from .cache import CacheDataset,validate_cache_settings
            from .evaluation import evaluate,paired_bootstrap
            data=CacheDataset(cache_path(cfg,args.cache_root),args.split)
            validate_cache_settings(cfg,data.index)
            device=resolve_device(cfg)
            model,ck=adapter_from_checkpoint(args.checkpoint,device)
            if ck['cache_protocol_hash']!=data.index['protocol_hash']:
                raise ValueError('Evaluation caches do not match checkpoint prior protocol')
            result=evaluate(model,data,device,args.output,args.save_predictions,resume=args.resume)
            result['rna_interface_paired_bootstrap']=paired_bootstrap(result['per_complex'],result['baseline_per_complex'])
            atomic_json(Path(args.output)/'metrics.json',result)
        else:
            from .priors.load import load_priors
            from .data import load_existing_dataset,parse_record
            from .geometry import GeometryConfig,build_graph
            priors=load_priors(cfg['priors'],resolve_device(cfg))
            if args.command=='prepare':
                from .cache import prepare
                names=tuple(args.splits.split(','))
                if any(n not in ('train','val','test') for n in names):
                    raise ValueError('prepare --splits must contain train,val,test')
                phases=tuple(p.strip() for p in args.phases.split(',') if p.strip())
                result={'cache_root':str(prepare(cfg,priors,names,args.shard,args.num_shards,args.workers,phases))}
            else:
                records,splits,fp=load_existing_dataset(
                    cfg['data']['records'], cfg['data']['splits'],
                    cfg['data'].get('raw_root'),
                    cfg['data'].get('chain_id_namespace', 'auth_asym_id'),
                )
                key=splits['train'][0] if args.command=='doctor' else args.sample_id
                if key not in records:
                    raise KeyError('sample-id not found in existing manifest/splits')
                sample=parse_record(records[key])
                geom=GeometryConfig(**cfg['geometry'])
                if args.command=='doctor':
                    checks={}
                    for name,prior,b,seq in [('protein',priors[0],sample.protein,sample.p_seq),('rna',priors[1],sample.rna,sample.r_seq)]:
                        ctx=prior.encode(b,sample.id)
                        checks[name]=prior.verify_reference(ctx,seq)
                        checks[name]['hidden_dim']=prior.hidden_dim
                        checks[name]['fingerprint']=prior.fingerprint
                    graph=build_graph(sample.protein,sample.rna,geom)
                    result={'ok':True,'manifest_fingerprint':fp,'unchanged_split_counts':{k:len(v) for k,v in splits.items()},
                            'checked_sample':sample.id,'edges':graph.edges,'feature_dim':geom.feature_dim,'priors':checks}
                    atomic_json(Path(cfg['run_dir'])/'doctor.json',result)
                else:
                    from .cache import protocol
                    from .runtime import digest
                    from .inference import design,DesignConfig,make_constraints
                    model,ck=adapter_from_checkpoint(args.checkpoint,resolve_device(cfg))
                    if any(p.score_mode!='full_sequence_delta' for p in priors):
                        raise ValueError('Joint candidate design requires full_sequence_delta priors; site_log_odds is diagnostic only')
                    if digest(protocol(priors,geom,cfg.get('cache',{}).get('score_site_scope','all')))!=ck['cache_protocol_hash']:
                        raise ValueError('Current prior/geometry protocol does not match checkpoint')
                    graph=build_graph(sample.protein,sample.rna,geom)
                    spec=json.loads(Path(args.constraints).read_text()) if args.constraints else None
                    request=make_constraints(sample,args.task,graph,spec)
                    result=design(sample,model,priors,geom,request,
                                  DesignConfig(candidates_per_prior=args.candidates,outputs=args.outputs,
                                               updates=args.updates if args.strategy=='refine' else 0,
                                               strategy=args.strategy,factor_mode=args.factor_mode,temperature=args.temperature,
                                               proposal_temperature=args.proposal_temperature,pair_probability=args.pair_probability,
                                               seed=args.seed,mode=args.mode),args.output,file_sha256(args.checkpoint),args.resume)
        print(json.dumps(result,indent=2,default=str))
        return 0
    except Exception as exc:
        print(json.dumps({'status':'failed','type':type(exc).__name__,'message':str(exc)},indent=2),file=sys.stderr)
        raise


if __name__=='__main__':
    raise SystemExit(main())
