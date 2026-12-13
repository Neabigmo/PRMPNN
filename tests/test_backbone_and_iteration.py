from copy import deepcopy
from dataclasses import replace
import random

import pytest
import torch

from data_pipeline.fairness_audit import assert_backbone_only
from data_pipeline.structures import backbone
from prmpnn.inference import _rollout, direct_prior, design_complex, initialize, prepare
from prmpnn.model import ModelOptions
from prmpnn.modules import Adapter
from prmpnn.physics import FEATURE_COUNT, features
from tests.runtime_fixture import runtime
from training.trainer import optimization_step


@pytest.fixture(scope="module")
def setup():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(41)
    return runtime(device, ModelOptions(shared=True, site_steps=2, rounds=2, refine_sweeps=1))


def test_scale_and_zero_features():
    adapter = Adapter()
    assert adapter.feat_scale.shape == (1, FEATURE_COUNT)
    with torch.no_grad():
        adapter.logit_head.weight.normal_()
        adapter.node_head.weight.normal_()
    features = torch.zeros(3, 4, 2, FEATURE_COUNT)
    logits = torch.rand(3, 4)
    dh, dl = adapter(features, torch.ones(3, 4, 2, dtype=torch.bool),
                     torch.rand(3, 128), logits, logits.softmax(-1), torch.ones(3))
    assert torch.count_nonzero(dh) == torch.count_nonzero(dl) == 0


def test_identity_exclusion_and_future_tokens(setup):
    s,t,m,p = setup
    m = deepcopy(m)
    with torch.no_grad():
        for adapter in m.adapters:
            adapter.node_head.weight.fill_(.01)
            adapter.logit_head.weight.fill_(.01)
    mods = []
    for pol, allowed in ((s.protein, range(4)), (s.rna, range(4,16))):
        raw = dict(vars(pol))
        raw["coords"] = pol.coords.clone()
        raw["atom_mask"] = pol.atom_mask.clone()
        hidden = sorted(set(range(16)) - set(allowed))
        raw["coords"][:,hidden] = 1e3
        raw["atom_mask"][:,hidden] = True
        mods.append(backbone(raw, pol.kind))
        torch.testing.assert_close(mods[-1].coords, pol.coords, rtol=0, atol=0)
    other = replace(s, protein=mods[0], rna=mods[1],
                    targets=tuple(torch.where(mask, (target + 1) % vocab, target)
                                  for mask,target,vocab in zip(t.design,s.targets,(20,4))))
    assert_backbone_only(other)
    with torch.no_grad():
        a,b = prepare(m,p,s,t),prepare(m,p,other,t)
        x,y = initialize(m,a), initialize(m,b)
        for u,v in zip(x.logits,y.logits):
            torch.testing.assert_close(u,v,rtol=0,atol=0)
        before, _, trace_a = _rollout(m,a,x,limit=6)
        after, _, trace_b = _rollout(m,b,y,limit=6)
        for u,v in zip(before,after):
            assert torch.equal(u,v)
        for (side_a,idx_a,logits_a,base_a),(side_b,idx_b,logits_b,base_b) in zip(trace_a,trace_b):
            assert (side_a,idx_a)==(side_b,idx_b)
            torch.testing.assert_close(logits_a,logits_b,rtol=0,atol=0)
            torch.testing.assert_close(base_a,base_b,rtol=0,atol=0)


def test_se3_and_zero_init(setup):
    s,t,m,p = setup
    rot = s.protein.coords.new_tensor([[0,1,0],[-1,0,0],[0,0,1]])
    translation = s.protein.coords.new_tensor([3.,-2.,4.])
    transform = lambda pol: replace(pol, coords=torch.where(pol.atom_mask[...,None],pol.coords@rot.T+translation,0))
    other = replace(s, id=s.id+"_transform", protein=transform(s.protein), rna=transform(s.rna))
    with torch.no_grad():
        a,b=prepare(m,p,s,t),prepare(m,p,other,t)
        x,y=initialize(m,a),initialize(m,b)
        for u,v in zip(x.logits,y.logits):
            torch.testing.assert_close(u,v,rtol=0,atol=1e-3)
        for i in (0,1):
            active=torch.where(a.fields[i].gate>.1)[0][:2]
            if active.numel():
                src=features(a.fields[i],a.fields[1-i],x.belief[i],x.belief[1-i],active)
                dst=features(b.fields[i],b.fields[1-i],x.belief[i],x.belief[1-i],active)
                torch.testing.assert_close(src,dst,rtol=0,atol=2e-3)
        baseline=direct_prior(p,s,t,a.contexts)
        out=design_complex(m,p,s,t,contexts=a.contexts,fields=a.fields)
    # Pair refinement may change the zero-initialized causal decode.
    for v,b,design in zip(out,baseline,t.design):
        assert torch.equal(v[~design],b[~design])


def test_two_steps_and_frozen_priors(setup):
    s,t,m,p = setup
    contexts = prepare(m,p,s,t)
    prior = tuple(w.prior.model for w in (p.protein,p.rna))
    before = [[q.detach().cpu().clone() for q in w.parameters()] for w in prior]
    optimizer = torch.optim.AdamW(m.parameters(),lr=2e-3)
    first = optimization_step(m,p,s,t,contexts.contexts,optimizer,random.Random(2),contexts.fields)
    second = optimization_step(m,p,s,t,contexts.contexts,optimizer,random.Random(2),contexts.fields)
    assert second[0] < first[0]
    assert all(torch.equal(a,b.detach().cpu()) for group,w in zip(before,prior) for a,b in zip(group,w.parameters()))


def test_query_decoder_matches_full_causal_decode(setup):
    s,task,model,priors = setup
    prepared = prepare(model,priors,s,task)
    target = s.targets[1]
    for wrapper,ctx,side in zip(prepared.wrappers,prepared.contexts,(0,1)):
        design = task.design[side]
        ranks = task.ranks[side]
        query = torch.where(design)[0][::max(1,int(design.sum())//3)][:3]
        if not query.numel():
            continue
        visible = (~design)[None] | (design[None] & (ranks[None] < ranks[query,None]))
        target = s.targets[side].expand(len(query),-1)
        with torch.no_grad():
            full,_ = wrapper.forward_exact_prefixes_differentiable(ctx,target,visible)
            sparse,_ = wrapper.forward_exact_prefixes_differentiable(ctx,target,visible,queries=query)
            torch.testing.assert_close(sparse,full[torch.arange(len(query),device=query.device),query],
                                       rtol=1e-4,atol=1e-4)


def test_refinement_reuses_saved_prior(setup,monkeypatch):
    from prmpnn import inference

    s,task,model,priors = setup
    prepared = prepare(model,priors,s,task)
    state = initialize(model,prepared)
    tokens,_,trace = _rollout(model,prepared,state)
    base = {(side,idx):prior for side,idx,_,prior in trace}
    block = [(side,idx) for side,idx,_,_ in trace if side==1][:2]
    if block:
        def unexpected_decode(*args, **kwargs):
            raise AssertionError("refinement must reuse the causal prior")
        monkeypatch.setattr(inference,"decode",unexpected_decode)
        scores = inference._evaluate_configuration(model,prepared,state,tokens,block,base)
        assert len(scores)==len(block)
        assert all(torch.isfinite(x).all() for x in scores)
