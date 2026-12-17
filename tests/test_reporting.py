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
                repairs=1, regressions=0, sites=1,
                mask_fp="m0", prior_fp="p0", model_fp="q0")


def test_hybrid_stale_and_missing():
    main = paired([row()])
    candidate = dict(row(),condition="prmpnn/protein")
    verify_shared_rows(main,dict(records=[candidate]),"prmpnn","alternating")
    # Same scalars but a different scored-position fingerprint must also fail.
    displaced = dict(candidate, mask_fp="mX", model_fp="qX")
    for rows in ([],[candidate,candidate],[dict(candidate,repairs=2)],[displaced]):
        with pytest.raises(ValueError):
            verify_shared_rows(main,dict(records=rows),"prmpnn","alternating")
    legacy = dict(candidate)
    del legacy["mask_fp"]
    with pytest.raises(ValueError, match="fingerprint"):
        verify_shared_rows(main,dict(records=[legacy]),"prmpnn","alternating")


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
    from evaluation.evaluate_prmpnn import task_specs
    keys = {f"{sc}|{t}|{po}|{sd}" for sc, t, po, sd in task_specs()}
    full = {cid: {"evaluated": len(keys), "skipped": []} for cid in ids}
    p.write_text(json.dumps(dict(source=[0,1],cids=ids,split="val",checkpoint="file",
                                 checkpoint_sha256="abc",records=[],coverage=full,skip=0)))
    with pytest.raises(ValueError,match="no records"):
        merge([p],ROOT,"val","file")



def test_efficiency_controls_use_matched_orders_and_priors():
    from experiments.data_efficiency import check_matched_predictions, EVAL_SEEDS
    records = [dict(row(),condition="joint_random/protein",seed=seed) for seed in EVAL_SEEDS]
    check_matched_predictions([records, list(reversed(records))])
    with pytest.raises(ValueError,match="Missing"):
        check_matched_predictions([records,records[:-1]])
    # Identical site counts and priors but different scored positions: the exact
    # loophole scalar comparisons cannot see. Fingerprints must catch it.
    displaced = [dict(r, mask_fp="mX") for r in records]
    with pytest.raises(ValueError,match="Unmatched"):
        check_matched_predictions([records,displaced])
    legacy = [dict(r) for r in records]
    for r in legacy:
        del r["mask_fp"]
    with pytest.raises(ValueError,match="fingerprint"):
        check_matched_predictions([records,legacy])


def test_external_comparators_reject_prior_mismatch():
    from evaluation.evaluate_baselines import verify_comparators
    methods = {f"{name}_{source}":[row()] for name in ("NA-MPNN","LigandMPNN")
               for source in ("official","retrained")}
    verify_comparators({"records":[row()]},methods)
    methods["NA-MPNN_official"] = [dict(row(),prior_fp="pX")]
    with pytest.raises(ValueError,match="Unmatched"):
        verify_comparators({"records":[row()]},methods)


def test_paired_metrics_fingerprints_distinguish_disjoint_masks():
    import torch
    from evaluation.metrics import paired_metrics
    target = torch.tensor([1, 2, 3, 4, 1, 2, 3, 4])
    baseline = torch.tensor([1, 2, 0, 0, 1, 2, 0, 0])
    prediction = torch.tensor([1, 2, 3, 0, 1, 2, 3, 0])
    first = torch.tensor([True, True, True, True, False, False, False, False])
    second = torch.tensor([False, False, False, False, True, True, True, True])
    a = paired_metrics(target, baseline, prediction, first)
    b = paired_metrics(target, baseline, prediction, second)
    # Both masks score four sites with the same scalar recovery, yet the
    # fingerprints must prove disjoint residue sets.
    assert a["sites"] == b["sites"] == 4
    assert a["prior"] == b["prior"]
    assert a["mask_fp"] != b["mask_fp"]
    again = paired_metrics(target, baseline, prediction, first.clone())
    assert again["mask_fp"] == a["mask_fp"] and again["prior_fp"] == a["prior_fp"]


def test_shard_merge_requires_complete_coverage(tmp_path):
    import json as js
    ids = js.loads((ROOT/"data/splits/splits.json").read_text())["val"]
    from evaluation.evaluate_prmpnn import task_specs
    keys = {f"{sc}|{t}|{p}|{sd}" for sc, t, p, sd in task_specs()}

    def shard(coverage, records):
        return dict(source=[0, 1], cids=ids, split="val", checkpoint="file",
                    checkpoint_sha256="abc123",
                    records=records, coverage=coverage, skip=0)

    # Non-empty shards with complete coverage accounting are legitimate.
    first_spec = next(iter(task_specs()))
    valid_row = dict(row(), complex_id=ids[0],
                     condition=f"{first_spec[0]}|{first_spec[1]}|{first_spec[2]}/protein",
                     seed=first_spec[3])
    full = {cid: {"evaluated": len(keys), "skipped": []} for cid in ids}
    p = tmp_path/"full.json"
    p.write_text(js.dumps(shard(full, [valid_row])))
    merge([p], ROOT, "val", "file")

    # A shard that lost one complex's coverage entirely must be rejected even
    # though sibling shards and records look normal.
    broken = {cid: {"evaluated": len(keys), "skipped": []} for cid in ids[1:]}
    p2 = tmp_path/"broken.json"
    p2.write_text(js.dumps(shard(broken, [valid_row])))
    with pytest.raises(ValueError, match="coverage"):
        merge([p2], ROOT, "val", "file")

    # Count mismatch: silently dropped tasks inside the coverage record.
    miscount = {cid: {"evaluated": len(keys) - 1, "skipped": []} for cid in ids}
    p3 = tmp_path/"miscount.json"
    p3.write_text(js.dumps(shard(miscount, [valid_row])))
    with pytest.raises(ValueError, match="Incomplete task accounting"):
        merge([p3], ROOT, "val", "file")


def test_verify_provenance_rejects_foreign_or_legacy_inputs():
    from evaluation.final_report import verify_provenance
    verify_provenance({"checkpoint_sha256": "abc"}, "x", "abc")
    for payload in ({}, {"checkpoint_sha256": "other"}, {"checkpoint": "weights/prmpnn/prmpnn.pt"}):
        with pytest.raises(ValueError, match="regenerate"):
            verify_provenance(payload, "x", "abc")


def test_shard_merge_rejects_missing_or_mixed_provenance(tmp_path):
    import json as js
    ids = js.loads((ROOT/"data/splits/splits.json").read_text())["val"]
    from evaluation.evaluate_prmpnn import task_specs
    keys = {f"{sc}|{t}|{p}|{sd}" for sc, t, p, sd in task_specs()}
    first_spec = next(iter(task_specs()))
    valid_row = dict(row(), complex_id=ids[0],
                     condition=f"{first_spec[0]}|{first_spec[1]}|{first_spec[2]}/protein",
                     seed=first_spec[3])
    full = {cid: {"evaluated": len(keys), "skipped": []} for cid in ids}

    def shard(sha):
        return dict(source=[0, 1], cids=ids, split="val", checkpoint="file",
                    records=[valid_row], coverage=full, skip=0,
                    **({"checkpoint_sha256": sha} if sha else {}))

    legacy = tmp_path/"legacy.json"
    legacy.write_text(js.dumps(shard(None)))
    with pytest.raises(ValueError, match="provenance"):
        merge([legacy], ROOT, "val", "file")

    good = tmp_path/"good.json"
    good.write_text(js.dumps(shard("sha-a")))
    result = merge([good], ROOT, "val", "file")
    assert result["checkpoint_sha256"] == "sha-a"
