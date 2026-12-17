from dataclasses import replace
from pathlib import Path
import json

import pytest
import torch

from data_pipeline.screen_overlap import near
from data_pipeline.splits import SplitManifests
from evaluation.evaluate_prmpnn import load_model, task_specs
from evaluation.metrics import unique_predictions
from evaluation.reanalyse import holm
from experiments.data_efficiency import nested_cluster_subsets, scrub_partner_fields
from prmpnn.chemistry import PROTEIN_ALPHABET, RNA_ALPHABET
from prmpnn.conformers import BASE, SIDECHAIN, build_conformer_library
from prmpnn.model import ModelOptions, PRMPNN
from prmpnn.physics import PolymerField, features

ROOT = Path(__file__).resolve().parents[1]


def synthetic():
    sample, atoms = {}, {}
    for kind, alphabet, mapping, slots in (
            ("protein", PROTEIN_ALPHABET, SIDECHAIN, (0, 1, 2)),
            ("rna", RNA_ALPHABET, BASE, (10, 13, 15))):
        coords = torch.zeros(len(alphabet), 16, 3)
        coords[:, list(slots)] = torch.eye(3)
        sample[kind] = dict(coords=coords, atom_mask=torch.ones(coords.shape[:2], dtype=torch.bool))
        sample[kind[0]+"_seq"] = torch.arange(len(alphabet))
        atoms[kind] = [dict(names=mapping[letter].split(), xyz=torch.ones(len(mapping[letter].split()), 3))
                       for letter in alphabet]
    return dict(sample=sample, atoms=atoms)


def test_incomplete_first_observation():
    bad = synthetic()
    ser = PROTEIN_ALPHABET.index("S")
    bad["atoms"]["protein"][ser]["names"] = ["CB"]
    bad["atoms"]["rna"][0]["names"].remove("N6")
    with pytest.raises(ValueError, match="No complete"):
        build_conformer_library([bad])
    lib = build_conformer_library([bad, synthetic()])
    assert lib.p_mask.sum(-1).tolist() == [1,2,4,5,7,0,6,4,5,4,4,4,3,5,7,2,3,3,10,8]
    assert lib.r_mask.sum(-1).tolist() == [10,8,11,8]
    assert lib.p_props[ser, 1, 2:4].tolist() == [1., 1.]


def test_blind_has_live_heads_without_partner():
    lib = build_conformer_library([synthetic()])
    model = PRMPNN(lib, ModelOptions.from_config(json.loads((ROOT / "configs/default.json").read_text())))
    for side, vocab in enumerate((20,4)):
        f = PolymerField(**{name: None for name in PolymerField.__dataclass_fields__})
        f = replace(f, origin=torch.zeros(2,3), geometry=torch.rand(2,31), gate=torch.rand(2),
                    exposed=torch.rand(2), opposing=torch.tensor([[123],[456]]),
                    conformer_ok=torch.zeros(2,vocab,2,dtype=torch.bool),
                    local=torch.zeros(vocab,2,10,3))
        blind, = scrub_partner_fields((f,))
        ids = torch.arange(2)
        raw = features(blind,None,None,None,ids)
        assert raw[...,20].eq(1).all() and raw[...,19].eq(0).all()
        assert model.partner_context(side,blind,None,ids,torch.empty(0),None) is None
        assert blind.conformer_ok.all() and blind.geometry.eq(0).all()
        logits = torch.randn(2,vocab)
        dh, dl = model.terms((blind,blind),side,ids,torch.randn(2,128),logits,
                             (logits.softmax(-1),logits.softmax(-1)))
        (dh[:,0].sum()+dl[:,0].sum()).backward()
        for head in (model.adapters[side].node_head,model.adapters[side].logit_head):
            assert head.weight.grad.abs().sum() > 0


def test_release_template_disagreement(tmp_path):
    folder = ROOT / "archive/historical/weights/prmpnn"
    model = load_model(folder/"prmpnn.pt","cpu")
    assert model.parameter_count() == 143432
    data = torch.load(folder/"conformers.pt", weights_only=True, map_location="cpu")
    data["p_mask"][0,0].logical_not_()
    torch.save(data,tmp_path/"conformers.pt")
    torch.save(torch.load(folder/"prmpnn.pt",weights_only=True,map_location="cpu"),tmp_path/"candidate.pt")
    with pytest.raises(ValueError,match="differ"):
        load_model(tmp_path/"candidate.pt","cpu")


def test_membership_and_design_seeds():
    m = SplitManifests(ROOT)
    subsets = nested_cluster_subsets(m,(.1,.25,.5,1.))
    assert [len(x) for x in subsets.values()] == [174,410,822,1641]
    assert set(subsets[1.]) == set(m.rows("train"))
    assert set(subsets[1.]).isdisjoint(m.rows("val"))
    with pytest.raises(PermissionError):
        m.rows("test")
    specs = list(task_specs())
    assert len(specs) == 10 and len(set(specs)) == 10
    assert all(seed == 20261190 or policy == "joint_random" for _,_,policy,seed in specs)


def test_dependent_repeats():
    r = dict(condition="interface_region|joint|alternating/rna",region="interface_5A",
             complex_id="example",sites=1,repairs=1,regressions=0,prior=0.,model=1.,delta_pp=100.,seed=1)
    assert unique_predictions([r,dict(r,seed=2)]) == [r]
    with pytest.raises(ValueError):
        unique_predictions([r,r])
    with pytest.raises(ValueError):
        unique_predictions([r,dict(r,seed=2,model=0.)])
    assert holm({"a":.03,"b":.01,"c":.04}) == pytest.approx({"a":.06,"b":.03,"c":.06})


def test_rna_overlap():
    assert near("ACGU","ACGUU") and near("ACGUA","ACGUC")
    assert not near("ACGU","AGGU") and not near("ACGU","ACGUAC")

