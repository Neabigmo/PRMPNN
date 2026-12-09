"""Explicit synthetic engineering fixtures. NEVER a pretrained-model fallback.

The miniature RNA fixture exercises the real decoder contract with synthetic
backbone features. It has no learned biological capability. Production loaders
cannot select this class. Artifacts are stamped SYNTHETIC_TEST_ONLY.
"""
from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
import torch
from .schema import Backbone,Complex,ATOMS,AA,RNA
from .vendor.mpnn import ProteinMPNN
from .priors.mpnn import MPNNPrior
from .geometry import GeometryConfig
from .cache import cache_one,protocol
from .runtime import atomic_torch,atomic_json,digest,EventLog,seed_all


class SyntheticRNA(ProteinMPNN):
    def __init__(self,hidden=16):
        super().__init__(num_letters=4,vocab=4,node_features=hidden,edge_features=hidden,
                         hidden_dim=hidden,num_encoder_layers=1,num_decoder_layers=2,k_neighbors=4)

    def encode(self,*args):
        if isinstance(args[0],dict):
            f=args[0]
            X=f['X'][:,:,[10,15,13,9]]
            return super().encode(X,f['mask'],f['R_idx'],f['chain_labels'])
        return super().encode(*args)

    def score(self,f):
        X=f['X'][:,:,[10,15,13,9]]
        order=torch.argsort(f['randn'].abs(),dim=-1)
        lp=super().forward(X,f['S'],f['mask'],f['chain_mask'],f['R_idx'],f['chain_labels'],f['randn'],
                           use_input_decoding_order=True,decoding_order=order)
        return {'log_probs':lp,'decoding_order':order[0]}


def fixture_priors(seed=71,device='cpu',hidden=16):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        pmodel=ProteinMPNN(node_features=hidden,edge_features=hidden,hidden_dim=hidden,
                           num_encoder_layers=1,num_decoder_layers=2,k_neighbors=4)
        rmodel=SyntheticRNA(hidden)
    meta=SimpleNamespace(atom_dict={a:i for i,a in enumerate(ATOMS)},polytype_to_int={'RNA':2})
    provenance={'kind':'SYNTHETIC_TEST_ONLY','seed':seed,'hidden':hidden}
    p=MPNNPrior(pmodel,list(range(20)),'protein',device,seed=19,provenance=provenance,candidate_batch=64)
    r=MPNNPrior(rmodel,list(range(4)),'rna',device,seed=19,metadata=meta,provenance=provenance,candidate_batch=64)
    return p,r


def fixture_complex(seed=0,np_=5,nr=3,hidden=16):
    gen=torch.Generator().manual_seed(seed)
    px=torch.zeros(np_,16,3);rx=torch.zeros(nr,16,3)
    pm=torch.zeros(np_,16,dtype=torch.bool);rm=torch.zeros(nr,16,dtype=torch.bool)
    ca=torch.randn(np_,3,generator=gen)*2
    ca[:,0]+=torch.arange(np_)*3.4
    px[:,1]=ca;px[:,0]=ca+torch.tensor([-1.2,.8,.1]);px[:,2]=ca+torch.tensor([1.3,.3,.0]);px[:,3]=ca+torch.tensor([1.9,1.2,.2])
    pm[:,:4]=True
    base=torch.randn(nr,3,generator=gen)*1.5
    base[:,0]+=torch.arange(nr)*4.5;base[:,1]+=5.
    for i,a in enumerate(ATOMS[4:],start=4):
        angle=(i-4)*.6
        offset=torch.tensor([2.*__import__('math').cos(angle),1.5*__import__('math').sin(angle),.2*(i-4)])
        rx[:,i]=base+offset;rm[:,i]=True
    p=Backbone(px,pm,torch.arange(np_),torch.zeros(np_,dtype=torch.long),'protein')
    r=Backbone(rx,rm,torch.arange(nr),torch.zeros(nr,dtype=torch.long),'rna')
    ps=torch.randint(20,(np_,),generator=gen);rs=torch.randint(4,(nr,),generator=gen)
    return Complex(f'synthetic_{seed:03d}',p,r,ps,rs,{'synthetic':True,'group':f'test_group_{seed%3}',
                   'gold_interface_p':list(range(np_)),'gold_interface_r':list(range(nr))}).validate()


def build_demo(root,count=9):
    root=Path(root).resolve();root.mkdir(parents=True,exist_ok=True)
    geom=GeometryConfig(radius=16.,top_k=4,rbf_bins=4)
    priors=fixture_priors()
    prot=protocol(priors,geom);proto_fp=digest(prot)
    cache=root/'cache';cache.mkdir(exist_ok=True)
    records={};identities={};samples=[]
    for i in range(count):
        s=fixture_complex(i,np_=4+i%2,nr=2+i%2)
        samples.append(s)
        path=root/'samples'/(s.id+'.pt')
        atomic_torch(path,s.state())
        records[s.id]={'id':s.id,'tensor_path':str(path)}
        identities[s.id]=digest({'synthetic':i,'protocol':proto_fp,'p':s.protein.fingerprint(),'r':s.rna.fingerprint()})
    splits={'train':[s.id for s in samples[:-4]],'val':[s.id for s in samples[-4:-2]],'test':[s.id for s in samples[-2:]]}
    atomic_json(root/'records.json',records);atomic_json(root/'splits.json',splits)
    atomic_json(cache/'index.json',{'protocol':prot,'protocol_hash':proto_fp,'manifest_fingerprint':digest(splits),
                                  'identities':identities,'splits':splits})
    with EventLog(root/'prepare_logs') as log:
        for s in samples:
            cache_one(s,priors,geom,cache,identities[s.id],proto_fp,log,sites_per_block=4)
    config={'project_root':str(root),'run_dir':str(root/'train'),
            'data':{'records':str(root/'records.json'),'splits':str(root/'splits.json'),'cache_dir':str(cache)},
            'priors':{'synthetic_test_only':True},'geometry':asdict(geom),
            'adapter':{'hidden':24,'candidate_dim':6,'local_context':'mean','chemistry':True},
            'training':{'epochs':3,'learning_rate':.001,'weight_decay':.01,'accumulation':2,'seed':32,
                        'warmup_steps':0,'patience':0,'loss':{'pair_weight':.1,'max_pairs':0}},
            'runtime':{'device':'cpu','precision':'float32','checkpoint_every':1,'loader_workers':0,
                       'cpu_fraction':.7,'tensorboard':False,'deterministic':True}}
    atomic_json(root/'config.json',config)
    return config,cache,samples,priors
