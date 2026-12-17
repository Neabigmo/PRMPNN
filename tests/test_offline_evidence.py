"""Synthetic bookkeeping cases. These do not read a checkpoint or invoke inference."""
from run_audit import PAIR, RANDOM, SEEDS, control_notes, coverage, declared_source, paired_gap


def test_global_rows_required_even_when_counts_look_complete():
    data = {"coverage": {cid: {"evaluated": 10, "skipped": []} for cid in ("a", "b")},
            "records": [dict(complex_id="a", condition="global|joint|joint_random/protein",
                             region="global", seed=SEEDS[0])]}
    notes = coverage(data, {"a", "b"})
    assert any("缺 31" in s for s in notes)


def test_orders_match_but_source_evidence_differs():
    reference = {("a", "joint_random/protein", seed): ("x", "y") for seed in SEEDS}
    rows = [dict(complex_id=cid, condition=cond, region="interface_5A", seed=seed,
                 **dict(zip(PAIR, values))) for (cid, cond, seed), values in reference.items()]
    assert "相符" in paired_gap(reference, rows)
    assert "少 1" in paired_gap(reference, rows[:-1])
    rows[1]["prior_fp"] = "other"
    assert "1 行与主基准" in paired_gap(reference, rows)
    del rows[0]["prior_fp"]
    assert "缺位置" in paired_gap(reference, rows)


def test_equal_recovery_is_not_equal_repair_counts():
    row = dict(complex_id="a", seed=SEEDS[0], condition=RANDOM+"protein",
               region="interface_5A", prior=.5, model=.5, delta_pp=0.,
               sites=4, repairs=0, regressions=0)
    other = dict(row, condition="full/protein", repairs=1, regressions=1)
    note = control_notes({"records": [row]}, {"records": [other]}, "full", "joint_random")
    assert "标量不同 1 行" in note and "恢复率不同 0 行" in note


def test_missing_metadata_is_not_a_match():
    assert declared_source({}, "主基准", None) == "缺声明"
    assert declared_source({"checkpoint_sha256": "A"}, "四组基线", "A") == "缺声明"
    assert declared_source({"benchmark_checkpoint_sha256": "A"}, "四组基线", "B") == "声明冲突"
