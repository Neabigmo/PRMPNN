"""Chain auditable full-Val merge and generated evaluation after teacher shards.

This is an orchestration helper only. It does not alter the split, protocol,
checkpoint, model, masks, decode policies, or metric definitions. It waits for
two source-disjoint teacher-forced shards, requires their strict merge to pass,
then starts two source-disjoint generated shards on the same fixed protocol.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import time


def _pass_val(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return payload.get("status") == "PASS" and payload.get("split") == "val" and not payload.get("test_accessed")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--teacher-pid", nargs=2, type=int, required=True)
    parser.add_argument("--teacher-prefix", required=True)
    parser.add_argument("--teacher-merged", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest-dir", default="baselines/common")
    parser.add_argument("--generated-prefix", required=True)
    parser.add_argument("--poll-seconds", type=int, default=30)
    args = parser.parse_args()

    root = args.root.resolve()
    teacher_paths = [root / f"{args.teacher_prefix}_shard{index}.json" for index in (0, 1)]
    while any(Path(f"/proc/{pid}").exists() for pid in args.teacher_pid):
        time.sleep(max(1, args.poll_seconds))
    if not all(_pass_val(path) for path in teacher_paths):
        raise SystemExit("teacher shards did not both finish as eligible Val PASS artifacts")

    merge_cmd = [
        "/root/miniconda3/bin/python", "scripts/merge_val_shards.py",
        "--prefix", args.teacher_prefix,
        "--output", args.teacher_merged,
        "--expected-shards", "2",
        "--expected-complexes", "205",
    ]
    merged = subprocess.run(merge_cmd, cwd=root, check=False)
    if merged.returncode != 0 or not _pass_val(root / args.teacher_merged):
        raise SystemExit("teacher shard merge failed; generated evaluation not started")

    base = [
        "/root/miniconda3/bin/python", "scripts/evaluate_prmpnn.py",
        "--config", args.config,
        "--manifest-dir", args.manifest_dir,
        "--split", "val",
        "--checkpoint", args.checkpoint,
        "--device", "cuda:0",
        "--generation-interface-order", "predicted",
    ]
    for index, (start, stop) in enumerate(((0, 103), (103, 205))):
        output = f"{args.generated_prefix}_shard{index}.json"
        generation_output = f"{args.generated_prefix}_shard{index}.jsonl"
        log_path = root / f"{args.generated_prefix}_shard{index}.log"
        command = base + [
            "--output", output,
            "--generation-output", generation_output,
            "--complex-start", str(start),
            "--complex-stop", str(stop),
        ]
        with log_path.open("w", encoding="utf-8") as log:
            process = subprocess.Popen(command, cwd=root, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
        print(json.dumps({"status": "STARTED", "shard": index,
                          "pid": process.pid, "start": start, "stop": stop,
                          "test_accessed": False}), flush=True)


if __name__ == "__main__":
    main()
