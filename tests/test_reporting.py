import json
from pathlib import Path

import pytest

from evaluation.evaluate_baselines import align
from evaluation.final_report import verify_shared_rows
from evaluation.metrics import summary
from evaluation.reanalyse import main_statistics, paired
from training.selector import merge

ROOT = Path(__file__).resolve().parents[1]


def row(policy="alternating"):
    return dict(complex_id="a", condition="interface_region|joint|"+policy+"/protein",
                region="interface_5A", seed=20261190, prior=0., model=1., delta_pp=100.,
                repairs=1, regressions=0, sites=1)


def test_hybrid_stale_and_missing():
    main = paired([row()])
    candidate = dict(row(),condition="prmpnn/protein")
    verify_shared_rows(main,dict(records=[candidate]),"prmpnn","alternating")
    for rows in ([],[candidate,candidate],[dict(candidate,repairs=2)]):
        with pytest.raises(ValueError):
            verify_shared_rows(main,dict(records=rows),"prmpnn","alternating")


def test_macro_does_not_pool_orders_as_complexes():
    a = row("joint_random")
    b = dict(a,complex_id="b",model=0.,delta_pp=0.,repairs=0)
    rows = [a,dict(a,seed=20261191),b]
    v = summary(rows,{"a":"x","b":"y"})[a["condition"]]["interface_5A"]
    assert v["delta_pp"]==50 and v["prediction_count"]==3
    assert v["first_seed_repairs"]==1 and v["repairs"]==2
    with pytest.raises(ValueError,match="Missing main"):
        main_statistics(rows,{"a":"x","b":"y"})


def test_baseline_refuses_partial_population(tmp_path):
    p = tmp_path/"part.json"
    p.write_text(json.dumps(dict(split="test",raw_records={"NA-MPNN_official":[]})))
    with pytest.raises(ValueError,match="coverage"):
        align([p],dict(split="test",records=[row()]),{"a":"x"})


def test_shard_merge_rejects_empty_assigned_sources(tmp_path):
    p = tmp_path/"part.json"
    ids = json.loads((ROOT/"data/splits/splits.json").read_text())["val"]
    p.write_text(json.dumps(dict(source=[0,1],cids=ids,split="val",checkpoint="file",records=[])))
    with pytest.raises(ValueError,match="no records"):
        merge([p],ROOT,"val","file")



def test_efficiency_controls_use_matched_orders_and_priors():
    from experiments.data_efficiency import check_matched_predictions, EVAL_SEEDS
    records = [dict(row(),condition="joint_random/protein",seed=seed) for seed in EVAL_SEEDS]
    check_matched_predictions([records, list(reversed(records))])
    with pytest.raises(ValueError,match="Missing"):
        check_matched_predictions([records,records[:-1]])
    with pytest.raises(ValueError,match="Unmatched"):
        check_matched_predictions([records,[dict(r,sites=2) for r in records]])


def test_external_comparators_reject_prior_mismatch():
    from evaluation.evaluate_baselines import verify_comparators
    methods = {f"{name}_{source}":[row()] for name in ("NA-MPNN","LigandMPNN")
               for source in ("official","retrained")}
    verify_comparators({"records":[row()]},methods)
    methods["NA-MPNN_official"] = [dict(row(),prior=.2)]
    with pytest.raises(ValueError,match="Unmatched"):
        verify_comparators({"records":[row()]},methods)
