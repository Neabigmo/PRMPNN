"""Orchestrator and delivery-verification tests using simulated steps.

The cloud review's central requirement: failure must never again be reported as
completion. These tests simulate succeeding and failing subtasks end-to-end and
inspect the marker files, without any GPU."""
import hashlib
import json
import sys
from pathlib import Path

import pytest

from cloud.orchestrator import run_pipeline
from cloud.verify_delivery import verify


def step(name, command, outputs=()):
    return {"name": name, "command": command, "outputs": list(outputs)}


def write(path: Path, content="x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)


def test_failed_subtask_never_produces_success_marker(tmp_path):
    out = tmp_path / "out.txt"
    plan = [
        step("good", [sys.executable, "-c", f"open(r'{out}','w').write('ok')"], ["out.txt"]),
        step("doomed", [sys.executable, "-c", "import sys; sys.exit(137)"]),
        step("never_runs", [sys.executable, "-c", "open(r'x','w')"], []),
    ]
    ledger = tmp_path / "run" / "ledger.jsonl"
    assert not run_pipeline(plan, tmp_path, ledger)
    assert not (tmp_path / "run" / "ALL_DONE").exists()
    assert (tmp_path / "run" / "FAILED").exists()
    state = json.loads((tmp_path / "run" / "FAILED").read_text())
    assert state["failed_step"] == "doomed"
    events = [json.loads(line) for line in ledger.read_text().splitlines()]
    ends = {e.get("step"): e for e in events if e.get("event") == "step_end"}
    assert ends["good"]["returncode"] == 0
    assert ends["doomed"]["returncode"] == 137
    assert "never_runs" not in ends  # dependent steps must not start after a failure
    assert any(e.get("event") == "pipeline_failed" for e in events)


def test_missing_declared_output_counts_as_failure_despite_zero_exit(tmp_path):
    plan = [step("silent", [sys.executable, "-c", "pass"], ["missing.json"])]
    ledger = tmp_path / "run" / "ledger.jsonl"
    assert not run_pipeline(plan, tmp_path, ledger)
    assert (tmp_path / "run" / "FAILED").exists()
    events = [json.loads(line) for line in ledger.read_text().splitlines()]
    end = [e for e in events if e.get("event") == "step_end"][0]
    assert end["error"] == "declared outputs missing or empty"


def test_success_requires_verifier_pass(tmp_path):
    write(tmp_path / "done.json", "{}")
    plan = [step("produce", [sys.executable, "-c", "pass"], ["done.json"])]
    # verifier fails
    ledger = tmp_path / "run" / "ledger.jsonl"
    bad = [sys.executable, "-c", "import sys; sys.exit(1)"]
    assert not run_pipeline(plan, tmp_path, ledger, verifier=bad)
    state = json.loads((tmp_path / "run" / "FAILED").read_text())
    assert state["failed_step"] == "verify_delivery"
    # verifier passes
    ledger2 = tmp_path / "run2" / "ledger.jsonl"
    good = [sys.executable, "-c", "pass"]
    assert run_pipeline(plan, tmp_path, ledger2, verifier=good)
    assert (tmp_path / "run2" / "ALL_DONE").exists()


def test_output_hashes_recorded_in_ledger(tmp_path):
    write(tmp_path / "a.json", "content")
    plan = [step("x", [sys.executable, "-c", "pass"], ["a.json"])]
    ledger = tmp_path / "run" / "ledger.jsonl"
    assert run_pipeline(plan, tmp_path, ledger)
    events = [json.loads(line) for line in ledger.read_text().splitlines()]
    end = [e for e in events if e.get("event") == "step_end"][0]
    assert end["output_sha256"]["a.json"] == hashlib.sha256(b"content").hexdigest()


def _seed_formal_tree(root: Path):
    """A minimal but provenance-consistent delivery tree."""
    ckpt = root / "weights/prmpnn/prmpnn.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    ckpt.write_bytes(b"checkpoint-bytes")
    sha = hashlib.sha256(b"checkpoint-bytes").hexdigest()
    (root / "weights/prmpnn/validation_seal.json").write_text(json.dumps({"sha256": sha}))
    (root / "weights/prmpnn/training_summary.json").write_text(json.dumps({"checkpoint_sha256": sha}))
    joint = "interface_region|joint|joint_random"
    summary = {f"{joint}/protein": {}, f"{joint}/rna": {}}
    (root / "results/benchmark").mkdir(parents=True, exist_ok=True)
    (root / "results/benchmark/TEST_SUMMARY.json").write_text(json.dumps({
        "checkpoint_sha256": sha, "records": [{"x": 1}], "source_count": 205, "summary": summary}))
    (root / "results/benchmark/FINAL_REPORT.md").write_text("# report\n" + "x" * 5000)
    from cloud.verify_delivery import EXPERIMENTS
    (root / "results/experiments").mkdir(parents=True, exist_ok=True)
    for name in EXPERIMENTS:
        (root / "results/experiments" / name).write_text(json.dumps({"checkpoint_sha256": sha}))
    (root / "results/baselines").mkdir(parents=True, exist_ok=True)
    (root / "results/baselines/external.json").write_text(json.dumps({
        "benchmark_checkpoint_sha256": sha, "pairing_verification": "content_fingerprint",
        "paired_records": {k: [] for k in ("NA-MPNN_official", "NA-MPNN_retrained",
                                           "LigandMPNN_official", "LigandMPNN_retrained")}}))
    return sha


def test_delivery_verification_passes_consistent_tree(tmp_path):
    _seed_formal_tree(tmp_path)
    failures, warnings = verify(tmp_path)
    assert failures == []


def test_delivery_verification_rejects_foreign_and_missing(tmp_path):
    sha = _seed_formal_tree(tmp_path)
    # foreign checkpoint mixed into one experiment file
    victim = tmp_path / "results/experiments/ablation_study.json"
    victim.write_text(json.dumps({"checkpoint_sha256": "0" * 64}))
    failures, _ = verify(tmp_path)
    assert any("ablation_study" in f for f in failures)
    # restore, then remove a required file entirely
    victim.write_text(json.dumps({"checkpoint_sha256": sha}))
    (tmp_path / "results/experiments/case_studies.json").unlink()
    failures, _ = verify(tmp_path)
    assert any("case_studies" in f for f in failures)
    # seal forged away from the checkpoint bytes
    _seed_formal_tree(tmp_path)
    (tmp_path / "weights/prmpnn/validation_seal.json").write_text(json.dumps({"sha256": "0" * 64}))
    failures, _ = verify(tmp_path)
    assert any("seal" in f for f in failures)
    # scalar legacy baselines: pass but must surface a warning
    _seed_formal_tree(tmp_path)
    ext = json.loads((tmp_path / "results/baselines/external.json").read_text())
    ext["pairing_verification"] = "scalar_legacy"
    (tmp_path / "results/baselines/external.json").write_text(json.dumps(ext))
    failures, warnings = verify(tmp_path)
    assert failures == [] and any("scalar" in w for w in warnings)


def test_delivery_verification_detects_stale_leftovers(tmp_path):
    import os
    _seed_formal_tree(tmp_path)
    future = (tmp_path / "weights/prmpnn/prmpnn.pt").stat().st_mtime + 100
    # rewind every file's mtime into the past relative to the threshold
    for path in tmp_path.rglob("*"):
        if path.is_file():
            os.utime(path, (future - 500, future - 500))
    failures, _ = verify(tmp_path, not_before=future)
    assert any("stale" in f for f in failures)
