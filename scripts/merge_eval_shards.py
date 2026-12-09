"""Merge source-disjoint evaluator shards without changing benchmark semantics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    scripts_dir = Path(__file__).resolve().parent
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from evaluate_prmpnn import _paired
    from prmpnn_benchmark import metrics

    payloads = [json.loads(Path(path).read_text(encoding="utf-8"))
                for path in args.inputs]
    if not payloads:
        raise ValueError("no evaluator shards supplied")
    if any(item.get("status") != "PASS" for item in payloads):
        raise RuntimeError("refusing to merge a non-PASS evaluator shard")
    if any(item.get("test_accessed") for item in payloads):
        raise RuntimeError("refusing to merge a Test-accessing shard")
    invariant_keys = ("split", "evaluation_seeds", "metric_semantics", "protocol")
    for key in invariant_keys:
        values = [item.get(key) for item in payloads if key in item]
        if values and any(value != values[0] for value in values[1:]):
            raise RuntimeError(f"shard invariant differs for {key}")

    records = []
    complex_ids = set()
    plan_count = 0
    for item in payloads:
        shard_ids = {row.get("complex_id") for row in item.get("records", [])}
        overlap = complex_ids & shard_ids
        if overlap:
            raise RuntimeError(f"overlapping complex IDs across shards: {sorted(overlap)[:5]}")
        complex_ids.update(shard_ids)
        records.extend(item.get("records", []))
        plan_count += int(item.get("n_plan_entries", 0))
    comparisons = []
    for baseline in ("proteinmpnn_official", "rna_only_mpnn_prior", "direct_dual_prior"):
        comparisons.extend(_paired(records, "PRMPNN", baseline))
    if any(row.get("run_id") == "mlp_adapter" for row in records):
        comparisons.extend(_paired(records, "PRMPNN", "mlp_adapter"))
    if any(row.get("run_id") == "PRMPNN_greedy" for row in records):
        comparisons.extend(_paired(records, "PRMPNN_greedy", "direct_dual_prior_greedy"))
        if any(row.get("run_id") == "mlp_adapter_greedy" for row in records):
            comparisons.extend(_paired(records, "PRMPNN_greedy", "mlp_adapter_greedy"))

    first = payloads[0]
    output = dict(first)
    output.update({
        "n_complexes": len(complex_ids),
        "n_plan_entries": plan_count,
        "n_metric_records": len(records),
        "records": records,
        "summary": metrics.summarize_complex_metrics(records),
        "comparisons": comparisons,
        "merged_shards": [str(Path(path)) for path in args.inputs],
        "source_disjoint": True,
    })
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    temp_path.write_text(json.dumps(output), encoding="utf-8")
    temp_path.replace(output_path)


if __name__ == "__main__":
    main()
