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


def shard_fixture(tmp_path, ids, task_spec, *, name="ckpt.pt"):
    """Build a merge-legitimate single shard: every complex evaluates exactly one
    protein-only task (one mandatory global row) and explicitly skips everything
    else, with provenance matching a real on-disk checkpoint file."""
    import hashlib
    import json as js
    from evaluation.evaluate_prmpnn import task_specs
    ckpt = tmp_path / name
    ckpt.write_bytes(b"fixture-checkpoint-" + name.encode())
    sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    scope, task_name, policy, seed = task_spec
    tkey = f"{scope}|{task_name}|{policy}|{seed}"
    all_keys = {f"{sc}|{t}|{p}|{sd}" for sc, t, p, sd in task_specs()}

    def coverage(cid_list):
        return {
            cid: {"evaluated": 1, "skipped": sorted(all_keys - {tkey}), "rows": {tkey: 1}}
            for cid in cid_list
        }

    def global_row(cid):
        return dict(complex_id=cid, condition=f"{scope}|{task_name}|{policy}/protein",
                    region="global", seed=seed, prior=0.5, model=0.75, delta_pp=25.0,
                    repairs=1, regressions=0, sites=4,
                    mask_fp="m" + cid, prior_fp="p" + cid, model_fp="q" + cid)

    def write_shard(fname, cid_list, rows, sha_override=None, **extra):
        payload = dict(source=[0, 1], cids=cid_list, split="val", checkpoint=str(ckpt),
                       checkpoint_sha256=sha if sha_override is None else sha_override,
                       records=rows, coverage=coverage(cid_list), skip=len(all_keys) - 1)
        payload.update(extra)
        path = tmp_path / fname
        path.write_text(js.dumps(payload))
        return path

    return ckpt, sha, tkey, coverage, global_row, write_shard


def first_spec():
    from evaluation.evaluate_prmpnn import task_specs
    return next(iter(task_specs()))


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
    ids = json.loads((ROOT/"data/splits/splits.json").read_text())["val"]
    ckpt, sha, tkey, coverage, global_row, write_shard = shard_fixture(tmp_path, ids, first_spec())
    p = write_shard("part.json", ids, [])
    with pytest.raises(ValueError,match="no records"):
        merge([p],ROOT,"val",str(ckpt))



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
    spec = first_spec()
    ckpt, sha, tkey, coverage, global_row, write_shard = shard_fixture(tmp_path, ids, spec)

    # Positive control: every complex evaluates one task and contributes exactly
    # its mandatory global row. This is the minimum legitimate population.
    rows = [global_row(cid) for cid in ids]
    p = write_shard("full.json", ids, rows)
    merge([p], ROOT, "val", str(ckpt))

    # Coverage claims without matching rows must fail: the historical hole where
    # 205 coverage declarations paired with a single record still merged.
    p_sparse = write_shard("sparse.json", ids, rows[:1])
    with pytest.raises(ValueError, match="Row count mismatch"):
        merge([p_sparse], ROOT, "val", str(ckpt))

    # A shard that lost one complex's coverage entirely must be rejected.
    broken = write_shard("broken.json", ids, rows)
    payload = js.loads(broken.read_text())
    del payload["coverage"][ids[0]]
    broken.write_text(js.dumps(payload))
    with pytest.raises(ValueError, match="coverage"):
        merge([broken], ROOT, "val", str(ckpt))

    # Count mismatch: silently dropped tasks inside the coverage record.
    miscount = write_shard("miscount.json", ids, rows)
    payload = js.loads(miscount.read_text())
    for cid in ids:
        payload["coverage"][cid]["evaluated"] = 0
    miscount.write_text(js.dumps(payload))
    with pytest.raises(ValueError, match="Incomplete task accounting"):
        merge([miscount], ROOT, "val", str(ckpt))

    # Semantic minimum: an interface-only row population can be legitimately
    # empty per-complex, but the mandatory global row for the designed side
    # cannot vanish even when the declared count happens to match.
    iface_rows = [dict(r, region="interface_5A") for r in rows]
    p_iface = write_shard("iface.json", ids, iface_rows)
    with pytest.raises(ValueError, match="mandatory global"):
        merge([p_iface], ROOT, "val", str(ckpt))

    # Declared counts must agree with actual rows per task, not merely exist.
    lying = write_shard("lying.json", ids, rows)
    payload = js.loads(lying.read_text())
    for cid in ids:
        payload["coverage"][cid]["rows"][tkey] = 2
    lying.write_text(js.dumps(payload))
    with pytest.raises(ValueError, match="Row count mismatch"):
        merge([lying], ROOT, "val", str(ckpt))


def test_verify_provenance_rejects_foreign_or_legacy_inputs():
    from evaluation.final_report import verify_provenance
    verify_provenance({"checkpoint_sha256": "abc", "split": "test"}, "x", "abc")
    for payload in ({}, {"checkpoint_sha256": "other"}, {"checkpoint": "weights/prmpnn/prmpnn.pt"}):
        with pytest.raises(ValueError, match="regenerate"):
            verify_provenance(payload, "x", "abc")
    # correct checkpoint but wrong measurement population is still rejected:
    # validation-split evidence must not serve test-split claims
    with pytest.raises(ValueError, match="split"):
        verify_provenance({"checkpoint_sha256": "abc", "split": "val"}, "x", "abc")
    # a missing split declaration is hollow provenance, not a pass
    with pytest.raises(ValueError, match="split"):
        verify_provenance({"checkpoint_sha256": "abc"}, "x", "abc")


def test_shard_merge_rejects_missing_or_mixed_provenance(tmp_path):
    import json as js
    ids = js.loads((ROOT/"data/splits/splits.json").read_text())["val"]
    spec = first_spec()
    ckpt, sha, tkey, coverage, global_row, write_shard = shard_fixture(tmp_path, ids, spec)
    rows = [global_row(cid) for cid in ids]

    legacy = write_shard("legacy.json", ids, rows)
    payload = js.loads(legacy.read_text())
    del payload["checkpoint_sha256"]
    legacy.write_text(js.dumps(payload))
    with pytest.raises(ValueError, match="provenance"):
        merge([legacy], ROOT, "val", str(ckpt))

    # Provenance that disagrees with the designated checkpoint bytes is rejected
    # even when it is internally consistent.
    foreign = write_shard("foreign.json", ids, rows, sha_override="0" * 64)
    with pytest.raises(ValueError, match="designated checkpoint"):
        merge([foreign], ROOT, "val", str(ckpt))

    good = write_shard("good.json", ids, rows)
    result = merge([good], ROOT, "val", str(ckpt))
    assert result["checkpoint_sha256"] == sha

    # Genuine two-shard mixing: shards partitioned across the same complexes but
    # carrying different provenance must not merge.
    def two_shard(sha_a, sha_b):
        import hashlib
        paths = []
        for idx, part, sh in ((0, ids[0::2], sha_a), (1, ids[1::2], sha_b)):
            tkey_rows = [global_row(cid) for cid in part]
            cov = coverage(part)
            payload = dict(source=[idx, 2], cids=part, split="val", checkpoint=str(ckpt),
                           checkpoint_sha256=sh, records=tkey_rows, coverage=cov, skip=0)
            path = tmp_path / f"shard{idx}_{sha_a[:4]}_{sha_b[:4]}.json"
            path.write_text(js.dumps(payload))
            paths.append(path)
        return paths

    mixed = two_shard(sha, "0" * 64)
    with pytest.raises(ValueError, match="designated checkpoint"):
        merge(mixed, ROOT, "val", str(ckpt))

    consistent = two_shard(sha, sha)
    out = merge(consistent, ROOT, "val", str(ckpt))
    assert out["checkpoint_sha256"] == sha and len(out["records"]) == len(ids)


def test_merge_rejects_undeclared_task_records(tmp_path):
    """Re-review drill: a record belonging to no declared evaluated task must not
    merge even when every declared task is consistent - nothing accounts for its
    provenance."""
    import json as js
    ids = js.loads((ROOT/"data/splits/splits.json").read_text())["val"]
    spec = first_spec()
    ckpt, sha, tkey, coverage, global_row, write_shard = shard_fixture(tmp_path, ids, spec)
    rows = [global_row(cid) for cid in ids]
    extra = dict(global_row(ids[0]), condition="interface_region|bogus_unprotocolled_task|joint_random/protein",
                 region="global")
    shard = write_shard("s.json", ids, rows + [extra])
    from training.selector import merge
    with pytest.raises(ValueError, match="undeclared task"):
        merge([shard], ROOT, "val", ckpt)


def test_merge_rejects_internally_inconsistent_rows(tmp_path):
    """Re-review drill: flipping delta_pp while keeping every other scalar identical
    must fail - the row's derived fields are bound by integer identities."""
    import json as js
    ids = js.loads((ROOT/"data/splits/splits.json").read_text())["val"]
    spec = first_spec()
    ckpt, sha, tkey, coverage, global_row, write_shard = shard_fixture(tmp_path, ids, spec)
    rows = [global_row(cid) for cid in ids]
    rows[0] = dict(rows[0], delta_pp=-100.0)  # tampered: inconsistent with prior/model
    shard = write_shard("s.json", ids, rows)
    from training.selector import merge
    with pytest.raises(ValueError, match="inconsistent|identity"):
        merge([shard], ROOT, "val", ckpt)


def test_validate_row_internals_identities():
    from evaluation.metrics import validate_row_internals
    validate_row_internals({"prior": 0.5, "model": 0.75, "delta_pp": 25.0,
                            "sites": 4, "repairs": 1, "regressions": 0})
    for bad in (
        dict(prior=0.5, model=0.75, delta_pp=-100.0, sites=4, repairs=1, regressions=0),
        dict(prior=0.5, model=0.75, delta_pp=25.0, sites=4, repairs=3, regressions=0),
        dict(prior=0.5, model=0.75, delta_pp=25.0, sites=4, repairs=5, regressions=0),
    ):
        with pytest.raises(ValueError):
            validate_row_internals(bad)
