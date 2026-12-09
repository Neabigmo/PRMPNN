"""Merge source-disjoint Val evaluator shards into an auditable summary.

The raw shard JSON files intentionally remain separate because they are large.
This script verifies split coverage and Test-lock status, then recomputes the
summary and paired bootstrap comparisons over all valid metric records.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--expected-shards", type=int, default=8,
                        help="Number of source-disjoint shards to require")
    parser.add_argument("--expected-complexes", type=int, default=205,
                        help="Number of unique complexes required after merging")
    args = parser.parse_args()

    root = args.root
    paths = sorted(root.glob(f"{args.prefix}_shard*.json"))
    if len(paths) != args.expected_shards:
        raise RuntimeError(f"expected {args.expected_shards} Val shards, found {len(paths)}")

    all_records = []
    all_skips = []
    complex_sets = []
    shard_meta = []
    expected_plan = 0
    expected_valid = 0
    expected_records = 0
    split = None
    seeds = None
    checkpoint = None
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            payload = json.load(handle)
        if payload.get("split") != "val" or payload.get("test_accessed"):
            raise RuntimeError(f"Test leakage or wrong split in {path}")
        if payload.get("status") != "PASS":
            raise RuntimeError(f"non-PASS shard: {path}")
        if split is None:
            split = payload["split"]
            seeds = payload["evaluation_seeds"]
            checkpoint = payload["checkpoint_sha256"]
        elif (payload["split"], payload["evaluation_seeds"],
              payload["checkpoint_sha256"]) != (split, seeds, checkpoint):
            raise RuntimeError(f"protocol/checkpoint mismatch in {path}")
        ids = {record["complex_id"] for record in payload["records"]}
        if complex_sets and ids & set.union(*complex_sets):
            raise RuntimeError(f"overlapping Val complexes in {path}")
        complex_sets.append(ids)
        all_records.extend(payload["records"])
        all_skips.extend(payload.get("skipped_entries", []))
        expected_plan += int(payload["n_plan_entries"])
        expected_valid += int(payload["n_valid_plan_entries"])
        expected_records += int(payload["n_metric_records"])
        shard_meta.append({
            "path": str(path),
            "sha256": sha256(path),
            "n_complexes": payload["n_complexes"],
            "n_plan_entries": payload["n_plan_entries"],
            "n_valid_plan_entries": payload["n_valid_plan_entries"],
            "n_skipped_plan_entries": payload["n_skipped_plan_entries"],
            "n_metric_records": payload["n_metric_records"],
        })

    unique_complexes = len(set.union(*complex_sets))
    if unique_complexes != args.expected_complexes:
        raise RuntimeError(f"expected {args.expected_complexes} unique Val complexes, found {unique_complexes}")
    if expected_plan != args.expected_complexes * 16 * 5 * len(seeds):
        raise RuntimeError(f"unexpected plan count: {expected_plan}")
    if expected_records != len(all_records):
        raise RuntimeError("record count mismatch across shards")

    sys.path.insert(0, str(root))
    from prmpnn_benchmark import metrics
    from scripts.evaluate_prmpnn import _paired

    summary = metrics.summarize_complex_metrics(all_records)
    comparisons = []
    for baseline in ("proteinmpnn_official", "rna_only_mpnn_prior", "direct_dual_prior"):
        comparisons.extend(_paired(all_records, "PRMPNN", baseline))
    output = root / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({
        "status": "PASS",
        "split": split,
        "test_accessed": False,
        "n_complexes": unique_complexes,
        "evaluation_seeds": seeds,
        "n_plan_entries": expected_plan,
        "n_valid_plan_entries": expected_valid,
        "n_skipped_plan_entries": len(all_skips),
        "n_metric_records": len(all_records),
        "skipped_entries": all_skips,
        "checkpoint_sha256": checkpoint,
        "shards": shard_meta,
        "summary": summary,
        "paired_comparisons": comparisons,
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": "PASS",
        "n_complexes": unique_complexes,
        "n_plan_entries": expected_plan,
        "n_skipped_plan_entries": len(all_skips),
        "n_metric_records": len(all_records),
        "n_summary_rows": len(summary),
        "n_comparison_rows": len(comparisons),
        "output": str(output),
    }, indent=2))


if __name__ == "__main__":
    main()
