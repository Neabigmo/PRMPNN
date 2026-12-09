"""Merge source-disjoint mapping preflight shards with coverage checks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-dir", default="baselines/common")
    parser.add_argument("--input-glob", default="baselines/ligandmpnn/preflight_mapping.part*.jsonl")
    parser.add_argument("--output", default="baselines/ligandmpnn/preflight_mapping.jsonl")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    expected = {}
    for split in ("train", "val"):
        for line in (root / args.manifest_dir / f"{split}.jsonl").open():
            row = json.loads(line)
            expected[row["complex_id"]] = split
    records = {}
    for path in sorted(root.glob(args.input_glob)):
        for line in path.open():
            record = json.loads(line)
            cid = record["complex_id"]
            if cid in records:
                raise SystemExit(f"duplicate preflight record: {cid}")
            if cid not in expected:
                raise SystemExit(f"unexpected preflight record: {cid}")
            if record["split"] != expected[cid]:
                raise SystemExit(f"split mismatch for {cid}: {record['split']} != {expected[cid]}")
            records[cid] = record
    missing = sorted(set(expected) - set(records))
    if missing:
        raise SystemExit(f"missing preflight records: {len(missing)}; first={missing[:5]}")
    output = root / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as handle:
        for split in ("train", "val"):
            for line in (root / args.manifest_dir / f"{split}.jsonl").open():
                cid = json.loads(line)["complex_id"]
                handle.write(json.dumps(records[cid], sort_keys=True) + "\n")
    counts = {split: sum(record["split"] == split for record in records.values())
              for split in ("train", "val")}
    print(json.dumps({"records": len(records), "counts": counts, "output": str(output)}))


if __name__ == "__main__":
    main()
