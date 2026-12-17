"""Strict pipeline orchestrator for the formal cloud rerun.

Design constraints (from CLOUD_ENGINEERING_REVIEW and the local re-review,
non-negotiable):

1. Every subtask's exit code is collected individually. Any non-zero exit —
   or a subprocess that cannot even start — marks the run FAILED; dependent
   steps never start.
2. A step whose declared output files are missing or empty afterwards counts
   as failed even when its exit code is zero.
3. Outputs are immutable evidence: a declared output that already exists
   before its step starts means the step cannot be the artifact's producer,
   so the pipeline refuses to run it. Outputs must also be written within the
   step's own time window.
4. The success marker is written only after every step succeeded AND the
   independent delivery verification passes. Failure preserves the scene:
   tainted partial outputs are quarantined into the run directory, never
   silently left at formal locations.
5. Task state and power state are separate: this program never powers off the
   machine. Shutdown decisions are operator actions taken after reading the
   ledger.
6. Steps run serially. Parallel execution on a single GPU must be justified
   explicitly and is not the default.

Resume: `--resume` re-enters a FAILED run directory, skipping steps whose
ledger entry is successful and whose recorded output hashes still match the
bytes on disk. Anything else reruns. A successful run directory stays
single-use.

The ledger is JSONL, one object per event, so a crashed run still leaves a
complete account up to the last finished step.
"""
import argparse
import hashlib
import json
import shutil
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

    def events(self):
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines() if line.strip()]


def quarantine(workdir, run_dir, step_name, outputs, ledger):
    """Move a failed step's partial declared outputs out of their formal
    locations into the run directory. The formal tree must never keep
    half-written products of a failed step, and reruns must not be blocked
    by debris that would violate output immutability."""
    moved = []
    target_dir = Path(run_dir) / "quarantine" / step_name
    for rel in outputs:
        path = Path(workdir) / rel
        if path.exists():
            target_dir.mkdir(parents=True, exist_ok=True)
            dest = target_dir / Path(rel).name
            shutil.move(str(path), str(dest))
            moved.append({"from": rel, "to": str(dest)})
    if moved:
        ledger.emit(event="quarantine", step=step_name, moved=moved)
    return moved


def run_step(step, workdir, ledger, logdir, run_dir):
    """Run one planned step. Returns (ok, detail). Never raises for step-level
    failures: a subprocess that cannot start, a nonzero exit, missing outputs
    and out-of-window writes are all step failures, not orchestrator crashes."""
    name = step["name"]
    workdir = Path(workdir)
    outputs = list(step.get("outputs", []))
    logdir.mkdir(parents=True, exist_ok=True)
    log_path = logdir / f"{name}.log"

    # Immutability: declared outputs must not exist before the step produces
    # them. A pre-existing artifact cannot be evidence of this step's work.
    preexisting = [rel for rel in outputs if (workdir / rel).exists()]
    if preexisting:
        detail = {"event": "step_end", "step": name, "returncode": None,
                  "error": "declared outputs already exist before the step ran",
                  "preexisting": preexisting}
        ledger.emit(**detail)
        return False, detail

    started = time.monotonic()
    start_wall = time.time()
    ledger.emit(event="step_start", step=name, command=step["command"])
    try:
        with log_path.open("w", encoding="utf-8", errors="replace") as log:
            proc = subprocess.run(
                step["command"], cwd=workdir, shell=isinstance(step["command"], str),
                stdout=log, stderr=subprocess.STDOUT,
            )
        returncode = proc.returncode
    except (OSError, subprocess.SubprocessError) as exc:
        # The subprocess could not even be started (missing executable, shell
        # failure). That is a step failure with no process exit code at all.
        returncode = None
        ledger.emit(event="step_spawn_error", step=name, error=repr(exc))
    duration = time.monotonic() - started
    detail = {
        "event": "step_end", "step": name, "returncode": returncode,
        "seconds": round(duration, 2), "log": str(log_path),
    }
    if returncode is None:
        detail["error"] = "subprocess could not be started"
        ledger.emit(**detail)
        quarantine(workdir, run_dir, name, outputs, ledger)
        return False, detail
    if returncode != 0:
        detail["error"] = "nonzero exit"
        ledger.emit(**detail)
        quarantine(workdir, run_dir, name, outputs, ledger)
        return False, detail
    missing, empty, stale = [], [], []
    for rel in outputs:
        path = workdir / rel
        if not path.exists():
            missing.append(rel)
        elif path.is_file() and path.stat().st_size == 0:
            empty.append(rel)
        elif path.is_file() and path.stat().st_mtime < start_wall - 1:
            # Output bytes predate the step: the step cannot have produced them.
            stale.append(rel)
    if missing or empty or stale:
        detail["error"] = "declared outputs missing, empty or older than the step itself"
        detail["missing"], detail["empty"], detail["stale"] = missing, empty, stale
        ledger.emit(**detail)
        quarantine(workdir, run_dir, name, outputs, ledger)
        return False, detail
    detail["output_sha256"] = {
        rel: sha256(workdir / rel) for rel in outputs if (workdir / rel).is_file()
    }
    ledger.emit(**detail)
    return True, detail


def resume_index(ledger, workdir, plan):
    """Steps safe to skip in a resumed run: ledger success whose recorded output
    hashes still match the bytes on disk. A tampered or missing artifact forces
    its step (and everything after it) to rerun."""
    workdir = Path(workdir)
    ends = {}
    for event in ledger.events():
        if event.get("event") == "step_end":
            ends[event["step"]] = event
    completed = []
    for step in plan:
        end = ends.get(step["name"])
        if not end or end.get("returncode") != 0 or end.get("error"):
            break
        recorded = end.get("output_sha256", {})
        ok = True
        for rel, expect in recorded.items():
            path = workdir / rel
            if not path.exists() or sha256(path) != expect:
                ok = False
                break
        if not ok:
            break
        completed.append(step["name"])
    else:
        return completed
    return completed


def run_pipeline(plan, workdir, ledger_path, *, verifier=None, resume=False):
    """Execute a plan (list of step dicts) serially. Returns True only when every
    step succeeded and the optional verifier also passed."""
    workdir = Path(workdir)
    ledger_path = Path(ledger_path)
    run_dir = ledger_path.parent
    ledger = Ledger(ledger_path)
    logdir = run_dir / "step_logs"
    skip = set()
    if resume:
        skip = set(resume_index(ledger, workdir, plan))
        ledger.emit(event="pipeline_resume", verified_completed=sorted(skip))
        # A resumed run must clear the previous terminal marker: it describes
        # the previous attempt, not this one.
        for stale_marker in ("FAILED",):
            marker = run_dir / stale_marker
            if marker.exists():
                marker.rename(run_dir / f"{stale_marker}.superseded")
    else:
        ledger.emit(event="pipeline_start", steps=[s["name"] for s in plan])
    failed_at = None
    for step in plan:
        if step["name"] in skip:
            ledger.emit(event="step_skip_verified", step=step["name"])
            continue
        ok, detail = run_step(step, workdir, ledger, logdir, run_dir)
        if not ok:
            failed_at = step["name"]
            ledger.emit(event="pipeline_failed", step=step["name"],
                        detail=detail.get("error"))
            break
    if failed_at is None and verifier is not None:
        ok, detail = run_step(
            {"name": "verify_delivery", "command": verifier, "outputs": []},
            workdir, ledger, logdir, run_dir)
        if not ok:
            failed_at = "verify_delivery"
            ledger.emit(event="pipeline_failed", step="verify_delivery",
                        detail="delivery verification rejected the run outputs")
    success = failed_at is None
    if success:
        ledger.emit(event="pipeline_success")
        marker = run_dir / "ALL_DONE"
        marker.write_text(
            json.dumps({"ledger": str(ledger_path), "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}),
            encoding="utf-8")
    else:
        # Explicit failure marker: the absence of ALL_DONE is ambiguous between
        # "still running" and "crashed", so failure is recorded positively.
        marker = run_dir / "FAILED"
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
    parser.add_argument("--resume", action="store_true",
                        help="re-enter a FAILED run directory, skipping steps whose "
                             "ledger-recorded output hashes still match the bytes on disk")
    parser.add_argument("--verifier", default=None,
                        help="command run after all steps; its non-zero exit fails the pipeline")
    args = parser.parse_args()
    run_dir = args.ledger.parent
    terminal = (run_dir / "ALL_DONE").exists(), (run_dir / "FAILED").exists()
    if terminal[0]:
        raise FileExistsError("ledger directory already carries an ALL_DONE marker; use a fresh run directory")
    if terminal[1] and not args.resume:
        raise FileExistsError("ledger directory carries a FAILED marker; pass --resume to continue it deliberately")
    if args.resume and not terminal[1]:
        raise FileExistsError("--resume is only meaningful in a FAILED run directory")
    plan = load_plan(args.plan)
    success = run_pipeline(plan, args.workdir, args.ledger, verifier=args.verifier, resume=args.resume)
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
