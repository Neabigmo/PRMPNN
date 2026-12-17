from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

from baselines.causal_rollout import _ligandmpnn_freerunning_greedy, _na_mpnn_freerunning_greedy
from data_pipeline.external_inputs import external_inputs
from data_pipeline.structures import read_complex
from evaluation.evaluate_prmpnn import load_model
from training.build_cache import EncodedContexts

ROOT = Path(__file__).resolve().parents[1]


def test_baseline_encoders_receive_no_design_labels(monkeypatch):
    class Probe(Exception):
        pass

    def inspect(data):
        assert data["S"].tolist() == [[0, 8, 0, 7]]
        raise Probe

    monkeypatch.setitem(sys.modules, "na_model_utils",
                        SimpleNamespace(cat_neighbors_nodes=None,gather_nodes=None))
    model = SimpleNamespace(features=inspect,encode=inspect)
    data = dict(S=torch.tensor([[9,8,6,7]]),mask=torch.ones(1,4))
    mask = torch.tensor([True,False,True,False])
    ranks = torch.tensor([0,-1,1,-1])
    with pytest.raises(Probe):
        _ligandmpnn_freerunning_greedy(model,data,mask,ranks,None)
    with pytest.raises(Probe):
        _na_mpnn_freerunning_greedy(model,data,2,2,mask[:2],mask[2:],
                                   ranks[:2],ranks[2:],None,None,None)
    assert data["S"].tolist() == [[9,8,6,7]]


def test_cache_does_not_trust_preexisting_files(tmp_path):
    (tmp_path/"complex.pt").write_bytes(b"stale")
    def encode(value, cid):
        return SimpleNamespace(h=torch.tensor([value]), e=torch.tensor([value]))
    encoder = SimpleNamespace(encode=encode)
    contexts = EncodedContexts(tmp_path, SimpleNamespace(protein=encoder,rna=encoder), "cpu")
    item = SimpleNamespace(id="complex",protein=1.,rna=2.)
    for _ in range(2):
        assert [x.h.item() for x in contexts.get(item)] == [1.,2.]


def test_external_inputs_separate():
    if not (ROOT/"cache/external_inputs").exists():
        pytest.skip("External assembly inputs are optional local assets")
    ids, groups, inputs = external_inputs(ROOT)
    assert len(ids) == len(inputs) and set(ids) == set(groups)
    from dataclasses import replace
    from data_pipeline.tasks import task_for, benchmark_seed
    from evaluation.evaluate_prmpnn import task_specs
    for s,_ in inputs.values():
        other = replace(s, targets=tuple((x+1)%v for x,v in zip(s.targets,(20,4))),
                        interface=tuple(~x for x in s.interface))
        for scope,name,policy,seed in task_specs():
            args = scope,name,policy,benchmark_seed(seed,s.id,name,scope,policy)
            before, after = task_for(s,*args),task_for(other,*args)
            assert before is not None and after is not None and before.order == after.order
            assert all(torch.equal(x,y) for x,y in zip(before.design+before.ranks,after.design+after.ranks))
    assert all(s.interface[0].any() and s.interface[1].any() and len(mask)==s.rna.n
               for s, mask in inputs.values())


@torch.no_grad()
def test_actual_asymmetric_terms_are_finite():
    path = ROOT/"data/complexes/train/2RSK-ASSEMBLY1.pt"
    if not path.exists():
        pytest.skip("Local fixture required")
    model = load_model(ROOT/"archive/historical/weights/prmpnn/prmpnn.pt","cpu")
    s = read_complex(path)
    fields = model.fields(s)
    beliefs = (torch.full((s.protein.n,20),.05), torch.full((s.rna.n,4),.25))
    for i,field in enumerate(fields):
        ids = torch.where(field.gate>.05)[0][:2]
        assert ids.numel() > 0
        h = torch.zeros(len(field.gate),128)
        dh, dl = model.terms(fields,i,ids,h,beliefs[i].log(),beliefs,
                             partner_h=torch.zeros(len(fields[1-i].gate),128))
        assert dh.shape==(len(ids),128) and dl.shape==(len(ids),beliefs[i].shape[-1])
        assert torch.isfinite(dh).all() and torch.isfinite(dl).all()
        torch.testing.assert_close(dl.mean(-1),torch.zeros(len(ids)),rtol=0,atol=1e-5)

