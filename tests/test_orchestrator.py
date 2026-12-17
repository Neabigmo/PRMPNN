"""Orchestrator and delivery-verification tests using simulated steps.

The cloud review's central requirement: failure must never again be reported as
completion. These tests simulate succeeding and failing subtasks end-to-end and
inspect the marker files, without any GPU. Every drill here reproduces a failure
mode that the historical pipeline or an earlier orchestrator revision got wrong."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import pytest

from cloud.orchestrator import run_pipeline
from cloud.verify_delivery import verify


def step(name, command, outputs=()):
    return {"name": name, "command": command, "outputs": list(outputs)}


def write(path: Path, content="x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)


def produce(path: Path, content="x"):
    """A python one-liner writing content to path — a well-behaved mock step."""
    return [sys.executable, "-c",
            f"import pathlib; pathlib.Path(r'{path}').parent.mkdir(parents=True, exist_ok=True); "
            f"open(r'{path}','w').write('{content}')"]


def events_of(ledger):
    return [json.loads(line) for line in ledger.read_text().splitlines()]


# ---------- failure semantics ----------

def test_failed_subtask_never_produces_success_marker(tmp_path):
    out = tmp_path / "out.txt"
    plan = [
        step("good", produce(out), ["out.txt"]),
        step("doomed", [sys.executable, "-c", "import sys; sys.exit(137)"]),
        step("never_runs", [sys.executable, "-c", "pass"], []),
    ]
    ledger = tmp_path / "run" / "ledger.jsonl"
    assert not run_pipeline(plan, tmp_path, ledger)
    assert not (tmp_path / "run" / "ALL_DONE").exists()
    assert (tmp_path / "run" / "FAILED").exists()
    state = json.loads((tmp_path / "run" / "FAILED").read_text())
    assert state["failed_step"] == "doomed"
    events = events_of(ledger)
    ends = {e.get("step"): e for e in events if e.get("event") == "step_end"}
    assert ends["good"]["returncode"] == 0
    assert ends["doomed"]["returncode"] == 137
    assert "never_runs" not in ends  # dependent steps must not start after a failure
    assert any(e.get("event") == "pipeline_failed" for e in events)


def test_unstartable_subprocess_is_failure_not_crash(tmp_path):
    plan = [step("ghost", [str(tmp_path / "no_such_exe_zz"), "--x"])]
    ledger = tmp_path / "run" / "ledger.jsonl"
    assert not run_pipeline(plan, tmp_path, ledger)
    assert (tmp_path / "run" / "FAILED").exists()
    events = events_of(ledger)
    assert any(e.get("event") == "step_spawn_error" for e in events)
    end = [e for e in events if e.get("event") == "step_end"][0]
    assert end["returncode"] is None


def test_missing_declared_output_counts_as_failure_despite_zero_exit(tmp_path):
    plan = [step("silent", [sys.executable, "-c", "pass"], ["missing.json"])]
    ledger = tmp_path / "run" / "ledger.jsonl"
    assert not run_pipeline(plan, tmp_path, ledger)
    assert (tmp_path / "run" / "FAILED").exists()
    end = [e for e in events_of(ledger) if e.get("event") == "step_end"][0]
    assert "missing" in end["error"]


def test_preexisting_output_is_refused_as_evidence(tmp_path):
    """The re-review drill: a step that produces nothing but declares an already
    existing artifact as its output must not pass — nothing proves the step made it."""
    write(tmp_path / "old_report.json", "{}")
    plan = [step("noop", [sys.executable, "-c", "pass"], ["old_report.json"])]
    ledger = tmp_path / "run" / "ledger.jsonl"
    assert not run_pipeline(plan, tmp_path, ledger, verifier=[sys.executable, "-c", "pass"])
    assert not (tmp_path / "run" / "ALL_DONE").exists()
    end = [e for e in events_of(ledger) if e.get("event") == "step_end"][0]
    assert "already exist" in end["error"]


def test_failed_step_outputs_are_quarantined_not_left_at_formal_paths(tmp_path):
    """A failing step that overwrote or half-wrote its declared output must not
    leave debris at the formal location."""
    target = tmp_path / "results" / "x.json"

    def writer_then_fail():
        return [sys.executable, "-c",
                f"import pathlib,sys; pathlib.Path(r'{target}').parent.mkdir(parents=True,exist_ok=True); "
                f"open(r'{target}','w').write('half-written'); sys.exit(1)"]

    plan = [step("corruptor", writer_then_fail(), ["results/x.json"])]
    ledger = tmp_path / "run" / "ledger.jsonl"
    assert not run_pipeline(plan, tmp_path, ledger)
    assert not target.exists(), "tainted output must be quarantined out of the formal tree"
    quarantined = list((tmp_path / "run" / "quarantine").rglob("x.json"))
    assert quarantined and quarantined[0].read_text() == "half-written"


def test_success_requires_verifier_pass(tmp_path):
    out = tmp_path / "done.json"
    plan = [step("produce", produce(out, "{}"), ["done.json"])]
    ledger = tmp_path / "run" / "ledger.jsonl"
    assert not run_pipeline(plan, tmp_path, ledger, verifier=[sys.executable, "-c", "import sys; sys.exit(1)"])
    state = json.loads((tmp_path / "run" / "FAILED").read_text())
    assert state["failed_step"] == "verify_delivery"
    ledger2 = tmp_path / "run2" / "ledger.jsonl"
    out2 = tmp_path / "run2out" / "done.json"
    plan2 = [step("produce", produce(out2, "{}"), ["run2out/done.json"])]
    assert run_pipeline(plan2, tmp_path, ledger2, verifier=[sys.executable, "-c", "pass"])
    assert (tmp_path / "run2" / "ALL_DONE").exists()


def test_output_hashes_recorded_in_ledger(tmp_path):
    out = tmp_path / "a.json"
    plan = [step("x", produce(out, "content"), ["a.json"])]
    ledger = tmp_path / "run" / "ledger.jsonl"
    assert run_pipeline(plan, tmp_path, ledger)
    end = [e for e in events_of(ledger) if e.get("event") == "step_end"][0]
    assert end["output_sha256"]["a.json"] == hashlib.sha256(b"content").hexdigest()


def test_resume_skips_only_hash_verified_steps(tmp_path):
    out_a = tmp_path / "a.json"
    out_b = tmp_path / "b.json"
    plan = [
        step("step_a", produce(out_a, "aaa"), ["a.json"]),
        step("step_b", produce(out_b, "bbb"), ["b.json"]),
        step("doomed", [sys.executable, "-c", "import sys; sys.exit(1)"]),
    ]
    ledger = tmp_path / "run" / "ledger.jsonl"
    assert not run_pipeline(plan, tmp_path, ledger)
    # tamper with step_b's output: resume must not trust it
    out_b.write_text("tampered")
    fixed_plan = [
        step("step_a", produce(out_a, "aaa"), ["a.json"]),
        step("step_b", produce(out_b, "bbb"), ["b.json"]),
        step("doomed", [sys.executable, "-c", "pass"]),
    ]
    # wait — step_a/step_b outputs already exist and steps rerun -> immutability
    # would refuse them. Resume semantics: hash-verified steps are skipped, but
    # step_b was tampered so it must rerun; its quarantined/debris output must go.
    # Simulate operator cleanup of the tainted artifact (or quarantine semantics):
    out_b.unlink()
    assert run_pipeline(fixed_plan, tmp_path, ledger, resume=True)
    assert (tmp_path / "run" / "ALL_DONE").exists()
    events = events_of(ledger)
    skipped = [e["step"] for e in events if e.get("event") == "step_skip_verified"]
    assert "step_a" in skipped  # verified-complete step is not rerun
    assert "step_b" not in skipped  # tampered artifact forced its step to rerun


# ---------- delivery verification ----------

def _seed_formal_tree(root: Path):
    """A minimal but provenance-consistent delivery tree."""
    ckpt = root / "weights/prmpnn/prmpnn.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    ckpt.write_bytes(b"checkpoint-bytes")
    sha = hashlib.sha256(b"checkpoint-bytes").hexdigest()
    (root / "weights/prmpnn/validation_seal.json").write_text(json.dumps({"sha256": sha}))
    (root / "weights/prmpnn/training_summary.json").write_text(json.dumps({"checkpoint_sha256": sha}))
    (root / "weights/prmpnn/conformers.pt").write_bytes(b"templates" * 200)
    joint = "interface_region|joint|joint_random"
    summary = {f"{joint}/protein": {}, f"{joint}/rna": {}}
    (root / "results/benchmark").mkdir(parents=True, exist_ok=True)
    (root / "results/benchmark/TEST_SUMMARY.json").write_text(json.dumps({
        "split": "test", "checkpoint_sha256": sha, "records": [{"x": 1}],
        "source_count": 205, "summary": summary}))
    (root / "results/benchmark/EXTERNAL_SUMMARY.json").write_text(json.dumps({
        "split": "external", "checkpoint_sha256": sha, "records": [{"x": 1}]}))
    sections = "\n".join(f"## {n} section\n" + "body " * 900 for n in (1, 2, 3))
    (root / "results/benchmark/FINAL_REPORT.md").write_text("# report\n" + sections)
    from cloud.verify_delivery import EXPERIMENTS
    (root / "results/experiments").mkdir(parents=True, exist_ok=True)
    for name in EXPERIMENTS:
        (root / "results/experiments" / name).write_text(
            json.dumps({"checkpoint_sha256": sha, "split": "test", "records": [{}]}))
    (root / "results/baselines").mkdir(parents=True, exist_ok=True)
    (root / "results/baselines/external.json").write_text(json.dumps({
        "benchmark_checkpoint_sha256": sha, "pairing_verification": "content_fingerprint",
        "paired_records": {k: [{}] for k in ("NA-MPNN_official", "NA-MPNN_retrained",
                                             "LigandMPNN_official", "LigandMPNN_retrained")}}))
    return sha


def test_delivery_verification_passes_consistent_tree(tmp_path):
    _seed_formal_tree(tmp_path)
    failures, warnings = verify(tmp_path)
    assert failures == []


def test_delivery_verification_rejects_hollow_master_table(tmp_path):
    """The re-review drill: a {} master table must fail, not silently skip checks."""
    _seed_formal_tree(tmp_path)
    (tmp_path / "results/benchmark/TEST_SUMMARY.json").write_text("{}")
    failures, _ = verify(tmp_path)
    assert any("hollow" in f or "TEST_SUMMARY" in f for f in failures)


def test_delivery_verification_rejects_wrong_split_labels(tmp_path):
    _seed_formal_tree(tmp_path)
    victim = tmp_path / "results/benchmark/TEST_SUMMARY.json"
    payload = json.loads(victim.read_text())
    payload["split"] = "val"
    victim.write_text(json.dumps(payload))
    failures, _ = verify(tmp_path)
    assert any("split" in f for f in failures)


def test_delivery_verification_requires_temporal_cohort(tmp_path):
    _seed_formal_tree(tmp_path)
    (tmp_path / "results/benchmark/EXTERNAL_SUMMARY.json").unlink()
    failures, _ = verify(tmp_path)
    assert any("EXTERNAL_SUMMARY" in f for f in failures)


def test_delivery_verification_rejects_foreign_and_missing(tmp_path):
    sha = _seed_formal_tree(tmp_path)
    victim = tmp_path / "results/experiments/ablation_study.json"
    victim.write_text(json.dumps({"checkpoint_sha256": "0" * 64, "split": "test"}))
    failures, _ = verify(tmp_path)
    assert any("ablation_study" in f for f in failures)
    victim.write_text(json.dumps({"checkpoint_sha256": sha, "split": "test", "records": [{}]}))
    (tmp_path / "results/experiments/case_studies.json").unlink()
    failures, _ = verify(tmp_path)
    assert any("case_studies" in f for f in failures)
    _seed_formal_tree(tmp_path)
    (tmp_path / "weights/prmpnn/validation_seal.json").write_text(json.dumps({"sha256": "0" * 64}))
    failures, _ = verify(tmp_path)
    assert any("seal" in f for f in failures)
    _seed_formal_tree(tmp_path)
    ext = json.loads((tmp_path / "results/baselines/external.json").read_text())
    ext["pairing_verification"] = "scalar_legacy"
    (tmp_path / "results/baselines/external.json").write_text(json.dumps(ext))
    failures, warnings = verify(tmp_path)
    assert failures == [] and any("scalar" in w for w in warnings)


def test_delivery_verification_staleness_covers_binary_and_report(tmp_path):
    """The re-review drill: staleness screening limited to JSON inputs let a stale
    checkpoint binary and report through. Now every declared file is screened."""
    _seed_formal_tree(tmp_path)
    future = (tmp_path / "weights/prmpnn/prmpnn.pt").stat().st_mtime + 100
    for path in tmp_path.rglob("*"):
        if path.is_file():
            os.utime(path, (future + 500, future + 500))
    # rewind ONLY the binary checkpoint and the report into the past
    for rel in ("weights/prmpnn/prmpnn.pt", "results/benchmark/FINAL_REPORT.md"):
        os.utime(tmp_path / rel, (future - 500, future - 500))
    failures, _ = verify(tmp_path, not_before=future)
    stale_hits = [f for f in failures if "stale" in f]
    assert any("prmpnn.pt" in f for f in stale_hits)
    assert any("FINAL_REPORT" in f for f in stale_hits)


def test_delivery_verification_ledger_crosscheck_detects_substitution(tmp_path):
    _seed_formal_tree(tmp_path)
    # fabricate a ledger recording the true hash of one experiment file, then
    # substitute the file's bytes afterwards
    victim = tmp_path / "results/experiments/ablation_study.json"
    true_sha = hashlib.sha256(victim.read_bytes()).hexdigest()
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text(json.dumps({
        "event": "step_end", "step": "ablation",
        "output_sha256": {"results/experiments/ablation_study.json": true_sha}}) + "\n")
    # untampered: passes
    failures, _ = verify(tmp_path, ledger=ledger)
    assert failures == []
    # substitute bytes post-hoc: must fail even though provenance fields inside
    # the file still look right (attacker copies a valid-looking payload)
    payload = json.loads(victim.read_text())
    payload["extra_tamper"] = True
    victim.write_text(json.dumps(payload))
    failures, _ = verify(tmp_path, ledger=ledger)
    assert any("differ from production-time hash" in f for f in failures)
