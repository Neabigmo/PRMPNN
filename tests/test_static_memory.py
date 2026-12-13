from types import SimpleNamespace
import torch
from training.build_cache import move_static, StaticInputs
from tests.runtime_fixture import runtime


def test_context_compaction_drops_decoder_cache():
    original=SimpleNamespace(h=torch.randn(1,4,8),e=torch.randn(1,4,3,8),idx=torch.arange(4),
                             features={'X':torch.randn(4,3)},_static_decoder_cache={'large':torch.randn(100)})
    stored,=move_static((original,),'cpu',compact=True)
    assert not hasattr(stored,'_static_decoder_cache')
    assert stored.h.dtype==stored.e.dtype==torch.float16
    restored,=move_static((stored,),'cpu',restore=True)
    torch.testing.assert_close(restored.h,original.h.half().float(),rtol=0,atol=0)
    assert original.h.dtype==torch.float32 and hasattr(original,'_static_decoder_cache')


def test_fields_keep_templates_instead_of_chain_atoms():
    s,t,m,p=runtime('cpu')
    fields=m.fields(s)
    for f in fields:
        assert not hasattr(f,'atoms')
        assert f.local.ndim==4 and f.outward.ndim==4
        ids=torch.where(f.valid)[0][:3]
        expected=f.origin[ids,None,None,None,:]+torch.einsum('nij,vmaj->nvmai',f.axes[ids],f.local)
        torch.testing.assert_close(f.atom_positions(ids),expected)
        assert not hasattr(f,'partner_conformer_index')
        assert f.conformer_ok.shape[2]==f.local.shape[1]
    assert StaticInputs.size(fields)<2**24


def test_batched_query_specific_node_shifts():
    from prmpnn.inference import prepare
    s,t,m,p=runtime('cpu')
    prepared=prepare(m,p,s,t)
    wrapper,ctx=prepared.wrappers[1],prepared.contexts[1]
    queries=torch.arange(min(2,ctx.n))
    tokens=prepared.tokens[1][None].expand(len(queries),-1)
    visible=prepared.visible[1][None].expand(len(queries),-1)
    shift=torch.randn(len(queries),ctx.n,128)*.01
    with torch.no_grad():
        batch,_=wrapper.forward_exact_prefixes_differentiable(ctx,tokens,visible,shift,queries=queries)
        for i,index in enumerate(queries):
            single,_=wrapper.forward_exact_prefixes_differentiable(ctx,tokens[i:i+1],visible[i:i+1],shift[i],queries=index[None])
            torch.testing.assert_close(batch[i],single[0],rtol=1e-4,atol=1e-4)


def test_recorded_initial_matches_refinement_disabled():
    from dataclasses import replace
    from prmpnn.inference import design_complex, prepare
    from prmpnn.model import ModelOptions
    s,t,m,p=runtime('cpu',ModelOptions(shared=True,site_steps=2,rounds=2,refine_sweeps=1))
    prepared=prepare(m,p,s,t)
    initial=[]
    design_complex(m,p,s,t,contexts=prepared.contexts,fields=prepared.fields,initial_out=initial)
    m.options=replace(m.options,refine_sweeps=0)
    direct=design_complex(m,p,s,t,contexts=prepared.contexts,fields=prepared.fields)
    assert len(initial)==2
    for a,b in zip(initial,direct):
        torch.testing.assert_close(a,b,rtol=0,atol=0)
