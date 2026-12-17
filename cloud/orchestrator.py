"""Strict pipeline orchestrator for the formal cloud rerun.

Design constraints (from CLOUD_ENGINEERING_REVIEW, non-negotiable):

1. Every subtask's exit code is collected individually. Any non-zero exit marks
   the whole run FAILED; dependent steps never start.
2. A step whose declared output files are missing or empty afterwards counts as
   failed even when its exit code is zero.
3. The success marker is written only after every step succeeded AND the
   independent delivery verification passes. Failure preserves the scene and
   never overwrites formal results.
4. Task state and power state are separate: this program never powers off the
   machine. Shutdown decisions are operator actions taken after reading the
   ledger.
5. Steps run serially. Parallel execution on a single GPU must be justified
   explicitly and is not the default.

The ledger is JSONL, one object per event, so a crashed run still leaves a
complete account up to the last finished step.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Ledger:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, **event):
        event = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **event}
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, ensure_ascii=False) + "\n")
        return event


def run_step(step, workdir, ledger, logdir):
    """Run one planned step. Returns (ok, detail)."""
    name = step["name"]
    logdir.mkdir(parents=True, exist_ok=True)
    log_path = logdir / f"{name}.log"
    started = time.monotonic()
    ledger.emit(event="step_start", step=name, command=step["command"])
    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        proc = subprocess.run(
            step["command"], cwd=workdir, shell=isinstance(step["command"], str),
            stdout=log, stderr=subprocess.STDOUT,
        )
    duration = time.monotonic() - started
    detail = {
        "event": "step_end", "step": name, "returncode": proc.returncode,
        "seconds": round(duration, 2), "log": str(log_path),
    }
    if proc.returncode != 0:
        detail["error"] = "nonzero exit"
        ledger.emit(**detail)
        return False, detail
    missing = []
    empty = []
    for rel in step.get("outputs", []):
        path = Path(workdir) / rel
        if not path.exists():
            missing.append(rel)
        elif path.is_file() and path.stat().st_size == 0:
            empty.append(rel)
    if missing or empty:
        detail["error"] = "declared outputs missing or empty"
        detail["missing"], detail["empty"] = missing, empty
        ledger.emit(**detail)
        return False, detail
    # Hash declared outputs into the ledger so later substitution is detectable.
    detail["output_sha256"] = {
        rel: sha256(Path(workdir) / rel) for rel in step.get("outputs", [])
        if (Path(workdir) / rel).is_file()
    }
    ledger.emit(**detail)
    return True, detail


def run_pipeline(plan, workdir, ledger_path, *, verifier=None):
    """Execute a plan (list of step dicts) serially. Returns True only when every
    step succeeded and the optional verifier also passed."""
    workdir = Path(workdir)
    ledger = Ledger(ledger_path)
    logdir = Path(ledger_path).parent / "step_logs"
    ledger.emit(event="pipeline_start", steps=[s["name"] for s in plan])
    failed_at = None
    for step in plan:
        ok, detail = run_step(step, workdir, ledger, logdir)
        if not ok:
            failed_at = step["name"]
            ledger.emit(event="pipeline_failed", step=step["name"],
                        detail=detail.get("error"))
            break
    if failed_at is None and verifier is not None:
        ok, detail = run_step(
            {"name": "verify_delivery", "command": verifier, "outputs": []},
            workdir, ledger, logdir)
        if not ok:
            failed_at = "verify_delivery"
            ledger.emit(event="pipeline_failed", step="verify_delivery",
                        detail="delivery verification rejected the run outputs")
    success = failed_at is None
    if success:
        ledger.emit(event="pipeline_success")
        marker = Path(ledger_path).parent / "ALL_DONE"
        marker.write_text(
            json.dumps({"ledger": str(ledger_path), "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}),
            encoding="utf-8")
    else:
        # Explicit failure marker: the absence of ALL_DONE is ambiguous between
        # "still running" and "crashed", so failure is recorded positively.
        marker = Path(ledger_path).parent / "FAILED"
        marker.write_text(
            json.dumps({"failed_step": failed_at, "ledger": str(ledger_path),
                        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}),
            encoding="utf-8")
    return success


def load_plan(path):
    plan = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(plan, list) or not plan:
        raise ValueError("plan must be a non-empty list of steps")
    names = set()
    for step in plan:
        if not step.get("name") or not step.get("command"):
            raise ValueError("every step needs a name and a command")
        if step["name"] in names:
            raise ValueError(f"duplicate step name {step['name']}")
        names.add(step["name"])
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--workdir", type=Path, default=Path.cwd())
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--verifier", default=None,
                        help="command run after all steps; its non-zero exit fails the pipeline")
    args = parser.parse_args()
    # A ledger directory with a previous FAILED/ALL_DONE marker is stale state:
    # refuse to continue inside it so markers always describe exactly one run.
    for stale in ("ALL_DONE", "FAILED"):
        if (args.ledger.parent / stale).exists():
            raise FileExistsError(f"ledger directory already carries a {stale} marker; use a fresh run directory")
    plan = load_plan(args.plan)
    success = run_pipeline(plan, args.workdir, args.ledger, verifier=args.verifier)
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
