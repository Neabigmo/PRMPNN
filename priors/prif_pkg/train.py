"""Deterministic cursor-based training with optional torchrun DDP.

An optimizer update is the transaction boundary. Checkpoint stores all rank RNG
states, optimizer/scheduler/scaler, epoch and next global data cursor. SIGINT or
SIGTERM saves at the next safe update boundary. Hard kills replay from the most
recent durable checkpoint; sessions distinguish replayed logs.
"""
from __future__ import annotations
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
import math
import os
import time
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from .adapter import InterfaceAdapter,AdapterConfig
from .geometry import GeometryConfig
from .cache import CacheDataset,device_item,validate_cache_settings
from .objectives import LossConfig,objective
from .evaluation import evaluate
from .config import training_identity
from .runtime import (atomic_torch,atomic_json,safe_load,digest,seed_all,rng_state,restore_rng,
                      EventLog,StopFlag,configure_threads,exclusive_lock,implementation_hash,environment_info)


def identity_collate(batch):
    return batch[0]


def _init_distributed(device_request):
    world=int(os.environ.get('WORLD_SIZE','1'))
    rank=int(os.environ.get('RANK','0'))
    local=int(os.environ.get('LOCAL_RANK','0'))
    if device_request=='auto':
        device_request='cuda' if torch.cuda.is_available() else 'cpu'
    if device_request.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; no silent CPU fallback')
    if device_request.startswith('cuda'):
        # torch.cuda.set_device requires an indexed CUDA device. Keep an
        # explicitly requested index for single-GPU runs; torchrun uses the
        # process-local index.
        requested=torch.device(device_request)
        device=torch.device(f'cuda:{local}' if world>1 or requested.index is None else device_request)
    else:
        device=torch.device(device_request)
    if device.type=='cuda':
        torch.cuda.set_device(device)
    if world>1 and not dist.is_initialized():
        dist.init_process_group('nccl' if device.type=='cuda' else 'gloo')
    return world,rank,device


def build_adapter(cache_dataset,config,device):
    sample=cache_dataset[0]
    raw=dict(config['adapter'])
    raw['protein_hidden']=int(sample['hp'].shape[1])
    raw['rna_hidden']=int(sample['hr'].shape[1])
    raw['radius']=float(cache_dataset.index['protocol']['geometry']['radius'])
    ac=AdapterConfig(**raw)
    adapter=InterfaceAdapter(sample['graph']['features'].shape[1],ac).to(device)
    return adapter,ac


def load_extended_warm_start(model,checkpoint):
    """Load an earlier stage while allowing only explicitly new V3 branches.

    Every parameter shared by the two stages remains strict.  Newly introduced
    coupling, chemistry and contact-head tensors keep their safe initialization.
    Newly enabled side gates retain their neutral zero-logit initialization;
    copying the old shared EDGE gate into an OUTPUT gate is not valid.
    """
    source=checkpoint['model']
    target=model.state_dict()
    allowed_prefixes=('a_embed','b_embed','pair_coeff.','chem_p.','chem_r.',
                      'contact_head.','protein_gate.','rna_gate.')
    unexpected=sorted(set(source)-set(target))
    if unexpected:
        raise ValueError(f'Warm start has unexpected parameters: {unexpected}')
    missing=[]
    loaded={}
    for name,value in target.items():
        if name in source:
            if source[name].shape!=value.shape:
                raise ValueError(f'Warm-start shape mismatch for {name}: {source[name].shape} != {value.shape}')
            loaded[name]=source[name]
            continue
        if name.startswith(('protein_gate.','rna_gate.')):
            # Zero-logit output gate = identity, never copy an unrelated edge gate.
            continue
        if not name.startswith(allowed_prefixes):
            missing.append(name)
    if missing:
        raise ValueError(f'Warm start is missing non-extension parameters: {missing}')
    target.update(loaded)
    model.load_state_dict(target,strict=True)
    return {'loaded':len(loaded),'new':sorted(set(target)-set(loaded))}


def _global_stop(flag,device,world):
    t=torch.tensor(int(flag),device=device)
    if world>1:
        dist.all_reduce(t,op=dist.ReduceOp.MAX)
    return bool(t.item())


def _gradient_branch_norms(model):
    groups={'protein_unary':('unary_p',),'rna_unary':('unary_r',),
            'pair':('pair_coeff','a_embed','b_embed','chem_p','chem_r'),
            'shared':('hp','hr','edge','context','gate')}
    out={}
    for group,prefixes in groups.items():
        total=None
        for name,param in model.named_parameters():
            if param.grad is not None and any(name==p or name.startswith(p+'.') for p in prefixes):
                value=param.grad.detach().float().square().sum()
                total=value if total is None else total+value
        out['gradient_'+group+'_norm']=0. if total is None else float(total.sqrt())
    return out


def configure_trainable_parameters(model,freeze_base):
    """Freeze previously validated geometry/unary path in warm-start stage."""
    if freeze_base:
        allowed=('a_embed','b_embed','pair_coeff.','chem_p.','chem_r.','contact_head.')
        for name,param in model.named_parameters():
            param.requires_grad_(name.startswith(allowed))
    return {'trainable':sum(p.numel() for p in model.parameters() if p.requires_grad),
            'frozen':sum(p.numel() for p in model.parameters() if not p.requires_grad)}


def checkpoint_selection_key(side_deltas,selection_config):
    """Return a stable three-part key for the explicitly declared task."""
    pd=float(side_deltas['protein']); rd=float(side_deltas['rna'])
    mode=selection_config.get('mode')
    if mode is None:
        version=selection_config.get('version','side_noninferiority_v1')
        mode='joint_pareto' if version=='side_noninferiority_v1' else version
    if mode=='joint_pareto':
        pm=float(selection_config.get('protein_max_delta',0.0))
        rm=float(selection_config.get('rna_max_delta',0.0))
        violation=max(0.,pd-pm)+max(0.,rd-rm)
        return (violation,pd+rd,max(pd,rd))
    if mode=='rna_only':
        return (rd,rd,pd)
    if mode=='protein_only':
        return (pd,pd,rd)
    raise ValueError('training.selection.mode must be joint_pareto, rna_only, or protein_only')


def train(config,cache_root,resume=None,init_from=None,stop_after_steps=None):
    world,rank,device=_init_distributed(config['runtime'].get('device','auto'))
    cpu_budget=configure_threads(config['runtime'].get('cpu_fraction',.7),world)
    workers=max(0,min(cpu_budget-1,int(config['runtime'].get('loader_workers',0))))
    torch.set_num_threads(max(1,cpu_budget-workers))
    torch.use_deterministic_algorithms(bool(config['runtime'].get('deterministic',False)))
    seed_all(int(config['training'].get('seed',0))+rank)
    run=Path(config['run_dir'])
    run.mkdir(parents=True,exist_ok=True)
    data=CacheDataset(cache_root,'train')
    val=CacheDataset(cache_root,'val')
    validate_cache_settings(config,data.index)
    if not len(data) or not len(val):
        raise ValueError('Training and validation splits must both be nonempty')
    model,adapter_cfg=build_adapter(data,config,device)
    # Preserve the independently validated unary/geometry model while fitting
    # only genuinely new J/chemical branches. This does not modify cache bytes.
    freeze_base=bool(config['training'].get('freeze_base_adapter',False))
    if freeze_base:
        if not (init_from or resume):
            raise ValueError('freeze_base_adapter requires --init-from or --resume')
        if not adapter_cfg.use_coupling:
            raise ValueError('freeze_base_adapter requires use_coupling=True')
    parameter_freeze_report=configure_trainable_parameters(model,freeze_base)
    trainable=[p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise ValueError('No trainable Adapter parameters')
    optimizer=torch.optim.AdamW(trainable,lr=float(config['training']['learning_rate']),
                               weight_decay=float(config['training'].get('weight_decay',1e-2)))
    accumulation=int(config['training'].get('accumulation',1))
    epochs=int(config['training']['epochs'])
    if accumulation<1 or epochs<1:
        raise ValueError('accumulation and epochs must be positive')
    slots=world*accumulation
    updates_per_epoch=math.ceil(len(data)/slots)
    total=epochs*updates_per_epoch
    warmup=int(config['training'].get('warmup_steps',0))
    min_factor=float(config['training'].get('min_lr_factor',.1))
    def lr_scale(step):
        if warmup and step<warmup:
            return (step+1)/warmup
        progress=min(1.,max(0.,(step-warmup)/max(1,total-warmup)))
        return min_factor+(1-min_factor)*.5*(1+math.cos(math.pi*progress))
    scheduler_name=str(config['training'].get('scheduler','cosine')).lower()
    if scheduler_name == 'cosine':
        scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lr_scale)
    elif scheduler_name == 'plateau':
        scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,mode='min',factor=float(config['training'].get('plateau_factor',.5)),
            patience=int(config['training'].get('plateau_patience',5)),
            min_lr=float(config['training']['learning_rate'])*min_factor)
    else:
        raise ValueError('training.scheduler must be cosine or plateau')
    precision=config['runtime'].get('precision','float32')
    if precision not in ('float32','float16','bfloat16'):
        raise ValueError('Unsupported precision')
    if precision=='float16' and device.type!='cuda':
        raise ValueError('float16 training requires CUDA')
    amp_enabled=precision!='float32'
    amp_dtype=torch.float16 if precision=='float16' else torch.bfloat16
    scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda' and precision=='float16')
    losses=LossConfig(**config['training'].get('loss',{}))
    if (losses.protein_weight<0 or losses.rna_weight<0 or losses.pair_weight<0 or
            losses.regularization<0 or losses.contact_aux_weight<0):
        raise ValueError('Loss weights must be nonnegative')
    for value in (losses.min_gold_residue_graph_coverage,losses.min_gold_contact_graph_coverage):
        if not 0 <= value <= 1:
            raise ValueError('Graph coverage thresholds must be within [0,1]')
    if losses.protein_weight+losses.rna_weight+losses.pair_weight<=0:
        raise ValueError('At least one supervised loss must be enabled')
    run_identity=digest({'config':training_identity(config),'train':data.fingerprint,'val':val.fingerprint,
                         'adapter':asdict(adapter_cfg),'world_size':world,'precision':precision,
                         'implementation_hash':implementation_hash()})
    state={'epoch':0,'cursor':0,'step':0,'best':None,'best_key':None,'bad_epochs':0,
           'best_protein_delta':None,'best_rna_delta':None,'pareto':[]}
    if resume and init_from:
        raise ValueError('resume and init_from are mutually exclusive')
    if init_from:
        ck=safe_load(init_from)
        # Stage changes are explicit warm starts, not optimizer resume.
        warm_start_report=load_extended_warm_start(model,ck)
        if ck['cache_protocol_hash']!=data.index['protocol_hash']:
            raise ValueError('Warm start uses different prior/cache protocol')
    else:
        warm_start_report=None
    if resume:
        ck=safe_load(resume)
        if ck['run_identity']!=run_identity:
            raise ValueError('Resume identity mismatch (split, prior, model, stage, optimizer, world size, or precision changed)')
        model.load_state_dict(ck['model'],strict=True)
        optimizer.load_state_dict(ck['optimizer'])
        scheduler.load_state_dict(ck['scheduler'])
        scaler.load_state_dict(ck['scaler'])
        state=ck['progress']
        restore_rng(ck['rng_states'][rank])
    wrapped=DDP(model,device_ids=[device.index] if device.type=='cuda' else None,
                broadcast_buffers=False,find_unused_parameters=False) if world>1 else model
    def checkpoint(name='last.pt'):
        own=rng_state()
        rngs=[None]*world if rank==0 else None
        if world>1:
            dist.gather_object(own,rngs,dst=0)
        else:
            rngs=[own]
        if rank==0:
            payload={'version':2,'model':model.state_dict(),'optimizer':optimizer.state_dict(),
                     'scheduler':scheduler.state_dict(),'scaler':scaler.state_dict(),
                     'rng_states':rngs,'progress':dict(state),'run_identity':run_identity,
                     'adapter_config':asdict(adapter_cfg),'feature_dim':data[0]['graph']['features'].shape[1],
                     'cache_protocol_hash':data.index['protocol_hash'],'cache_protocol':data.index['protocol'],
                     'config':config,'world_size':world,'checkpoint_boundary':'after optimizer update'}
            atomic_torch(run/'checkpoints'/name,payload)
            atomic_json(run/'checkpoint_status.json',{'file':name,**state,'run_identity':run_identity})
        if world>1:
            dist.barrier()
    lock=exclusive_lock(run/f'train.rank{rank}.lock')
    if not resume and (run/'checkpoints'/'last.pt').exists():
        raise FileExistsError('Run already has a checkpoint: use --resume or a new run_dir')
    with lock,EventLog(run/'logs',rank,config['runtime'].get('tensorboard',False)) as log,StopFlag() as flag:
        if rank==0:
            atomic_json(run/'resolved_config.json',config)
            atomic_json(run/'manifest.json',{'run_identity':run_identity,'train_fingerprint':data.fingerprint,
                        'val_fingerprint':val.fingerprint,'cache_protocol':data.index['protocol'],
                        'parameters':model.parameter_count(),'parameter_report':model.parameter_report(),
                        'freeze_base_adapter':freeze_base,'parameter_freeze_report':parameter_freeze_report,
                        'adapter':asdict(adapter_cfg),'environment':environment_info()})
        log.emit('train_start',step=state['step'],epoch=state['epoch'],cursor=state['cursor'],
                 parameters=model.parameter_count(),parameter_report=model.parameter_report(),
                 device=str(device),world_size=world,run_identity=run_identity,
                 warm_start=warm_start_report,parameter_freeze_report=parameter_freeze_report)
        checkpoint_every=max(1,int(config['runtime'].get('checkpoint_every',10)))
        try:
            while state['epoch']<epochs:
                generator=torch.Generator().manual_seed(int(config['training'].get('seed',0))+state['epoch'])
                order=torch.randperm(len(data),generator=generator).tolist()
                # DataLoader only prefetches immutable cache objects. Its private
                # generator does not advance the training RNG during resume.
                start_cursor=state['cursor']
                local_indices=[]
                for start in range(start_cursor,len(data),slots):
                    for micro in range(accumulation):
                        pos=start+micro*world+rank
                        local_indices.append(order[pos] if pos<len(order) else order[0])
                loader=DataLoader(data,batch_size=1,sampler=local_indices,num_workers=workers,
                                  collate_fn=identity_collate,pin_memory=device.type=='cuda',
                                  generator=torch.Generator().manual_seed(9871+state['epoch']),
                                  **({'prefetch_factor':2,'multiprocessing_context':'spawn'} if workers else {}))
                iterator=iter(loader)
                while state['cursor']<len(data):
                    tic=time.monotonic()
                    model.train()
                    start=state['cursor']
                    actual=min(slots,len(data)-start)
                    optimizer.zero_grad(set_to_none=True)
                    local_loss=0.
                    current_ids=[]
                    for micro in range(accumulation):
                        item=next(iterator)
                        valid=start+micro*world+rank<len(data)
                        x=device_item(item,device)
                        sync=wrapped.no_sync() if world>1 and micro<accumulation-1 else nullcontext()
                        with sync:
                            autocast=torch.autocast(device_type=device.type,dtype=amp_dtype,enabled=amp_enabled)
                            with autocast:
                                tables=wrapped(x['graph'],x['hp'],x['hr'])
                            # Normalize by true global sample count; DDP averages
                            # rank gradients, hence multiply local contributions by world.
                            loss,metrics=objective(tables,x['ps'],x['rs'],x['p_scores'],x['r_scores'],losses,
                                gold_interface_p=x['gold_interface_p'],gold_interface_r=x['gold_interface_r'],
                                gold_contact_pairs=x['gold_contact_pairs'],gold_contact_types=x['gold_contact_types'],
                                p_score_mask=x['p_score_mask'],r_score_mask=x['r_score_mask'],
                                sample_id=item['sample']['id'],cache_protocol=data.index['protocol'])
                            scaled=loss*(world/actual if valid else 0.)
                            scaler.scale(scaled).backward()
                        if valid:
                            local_loss+=float(loss.detach())
                            current_ids.append(item['sample']['id'])
                    scaler.unscale_(optimizer)
                    branch_gradients=_gradient_branch_norms(model)
                    grad=torch.nn.utils.clip_grad_norm_(model.parameters(),float(config['training'].get('gradient_clip',1.)),error_if_nonfinite=True)
                    scaler.step(optimizer)
                    scaler.update()
                    if scheduler_name == 'cosine':
                        scheduler.step()
                    state['step']+=1
                    state['cursor']=min(len(data),start+slots)
                    avg=torch.tensor(local_loss,device=device,dtype=torch.float64)
                    if world>1:
                        dist.all_reduce(avg)
                    log.emit('optimizer_step',**state,loss=float(avg)/actual,learning_rate=optimizer.param_groups[0]['lr'],
                             gradient_norm=float(grad),seconds=time.monotonic()-tic,sample_ids=current_ids,
                             precision=precision,**branch_gradients,
                             **{'last_micro_'+k:v for k,v in metrics.items()})
                    should_stop=flag.requested or (stop_after_steps is not None and state['step']>=stop_after_steps)
                    should_stop=_global_stop(should_stop,device,world)
                    if should_stop or state['step']%checkpoint_every==0:
                        checkpoint()
                    if should_stop:
                        log.emit('stopped_safely',**state,checkpoint=str(run/'checkpoints'/'last.pt'))
                        return {'status':'interrupted','progress':state,'run_dir':str(run)}
                # Commit the final optimizer boundary before potentially long validation.
                checkpoint()
                # All ranks wait while rank zero validates the same held-out set.
                selection=None; selection_key=None; side_deltas=None
                if rank==0:
                    results=evaluate(model,val,device,run/'validation'/f'epoch_{state["epoch"]:04d}')
                    side_deltas=results['side_interface_delta_nll']
                    pd,rd=side_deltas['protein'],side_deltas['rna']
                    rule=config['training'].get('selection',{})
                    selection_key=checkpoint_selection_key(side_deltas,rule)
                    selection=float(selection_key[1])
                packed=torch.tensor((*selection_key,side_deltas['protein'],side_deltas['rna']) if selection_key is not None
                                    else (0.,0.,0.,0.,0.),device=device,dtype=torch.float64)
                if world>1:
                    dist.broadcast(packed,src=0)
                values=[float(v) for v in packed.tolist()]
                selection_key=tuple(values[:3]); side_deltas={'protein':values[3],'rna':values[4]}
                selection=selection_key[1]
                if not math.isfinite(selection):
                    raise FloatingPointError('Nonfinite validation metric')
                if scheduler_name == 'plateau':
                    scheduler.step(selection)
                improved=state['best_key'] is None or selection_key<tuple(state['best_key'])
                if improved:
                    state['best']=selection
                    state['best_key']=list(selection_key)
                    state['bad_epochs']=0
                else:
                    state['bad_epochs']+=1
                pd,rd=side_deltas['protein'],side_deltas['rna']
                protein_best=state['best_protein_delta'] is None or pd<state['best_protein_delta']
                rna_best=state['best_rna_delta'] is None or rd<state['best_rna_delta']
                if protein_best: state['best_protein_delta']=pd
                if rna_best: state['best_rna_delta']=rd
                old_pareto=list(state.get('pareto',[]))
                pareto_new=not any(x['protein_delta']<=pd and x['rna_delta']<=rd and
                                   (x['protein_delta']<pd or x['rna_delta']<rd) for x in old_pareto)
                if pareto_new:
                    kept=[x for x in old_pareto if not (pd<=x['protein_delta'] and rd<=x['rna_delta'] and
                                                        (pd<x['protein_delta'] or rd<x['rna_delta']))]
                    kept.append({'epoch':state['epoch'],'protein_delta':pd,'rna_delta':rd,
                                 'checkpoint':f'pareto_epoch_{state["epoch"]:04d}.pt'})
                    state['pareto']=kept
                log.emit('validation',epoch=state['epoch'],step=state['step'],selection_score=selection,
                         selection_key=selection_key,side_deltas=side_deltas,pareto=pareto_new,improved=improved)
                pareto_name=f'pareto_epoch_{state["epoch"]:04d}.pt'
                state['epoch']+=1
                state['cursor']=0
                checkpoint()
                if improved:
                    checkpoint('best.pt')
                if protein_best:
                    checkpoint('best_protein.pt')
                if rna_best:
                    checkpoint('best_rna.pt')
                if pareto_new:
                    checkpoint(pareto_name)
                patience=int(config['training'].get('patience',20))
                if patience>0 and state['bad_epochs']>=patience:
                    break
            log.emit('training_complete',**state)
            return {'status':'complete','progress':state,'run_dir':str(run)}
        except BaseException as exc:
            # Do not commit partially accumulated/invalid gradients as resumable
            # state. Last durable optimizer-boundary checkpoint stays untouched.
            log.emit('training_failed',step=state['step'],epoch=state['epoch'],cursor=state['cursor'],
                     error_type=type(exc).__name__,message=str(exc),recovery='resume last durable checkpoint')
            raise
