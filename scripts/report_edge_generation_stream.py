"""Read-only paired, component-aware recovery from a Val generation trace.

Only global masks are used: every active-side site is designed, so sequence
recovery can be reconstructed without re-running the frozen priors. A trace
prefix is exploratory and cannot be used for checkpoint selection.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
import torch


CONDITIONS = {
    ("joint", "partial_partner", "joint_random"),
    ("joint", "partial_partner", "protein_first"),
    ("joint", "partial_partner", "rna_first"),
    ("protein_only", "known_partner", "protein_first"),
    ("rna_only", "known_partner", "rna_first"),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generation-output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--components", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--count", type=int, default=0,
                        help="Use the first N manifest complexes to match a teacher-forced shard")
    parser.add_argument("--evaluation-seeds", default="",
                        help="Comma-separated, fully completed seeds for a prefix report")
    args = parser.parse_args()
    if args.draws < 1:
        raise ValueError("draws must be positive")
    manifest = {row["complex_id"]: row for line in args.manifest.open()
                if (row := json.loads(line))["split"] == "val"}
    if args.count:
        manifest = dict(list(manifest.items())[:args.count])
    with args.components.open(newline="", encoding="utf-8") as handle:
        components = {row["complex_id"]: row["component_id"]
                      for row in csv.DictReader(handle) if row["split"] == "val"}
    if not manifest or set(manifest) - set(components):
        raise ValueError("missing Val manifest or component membership")
    selected_seeds = ({int(value) for value in args.evaluation_seeds.split(",")}
                      if args.evaluation_seeds else None)
    targets: dict[str, dict[str, list[int]]] = {}
    scores: dict[tuple, tuple[float, int, np.ndarray]] = {}
    size_at_start = args.generation_output.stat().st_size
    read_rows = 0
    with args.generation_output.open(encoding="utf-8") as handle:
        while handle.tell() < size_at_start:
            line = handle.readline()
            if not line.endswith("\n"):
                break
            if '"mask_mode": "global"' not in line:
                continue
            item = json.loads(line)
            if selected_seeds is not None and item["evaluation_seed"] not in selected_seeds:
                continue
            condition = (item["task_type"], item["partner_condition"],
                         item["decode_policy"])
            if condition not in CONDITIONS:
                continue
            complex_id = item["complex_id"]
            if complex_id not in manifest:
                if args.count:
                    continue
                raise ValueError(f"generation row outside Val manifest: {complex_id}")
            if complex_id not in targets:
                payload = torch.load(manifest[complex_id]["payload_path"],
                                     map_location="cpu", weights_only=False)
                targets[complex_id] = {
                    "protein": payload["sample"]["p_seq"].tolist(),
                    "rna": payload["sample"]["r_seq"].tolist()}
            for side in ("protein", "rna"):
                if item["task_type"] == f"{'rna' if side == 'protein' else 'protein'}_only":
                    continue
                truth = np.asarray(targets[complex_id][side], dtype=np.int64)
                sequence = np.asarray(item[f"{side}_sequence"], dtype=np.int64)
                if len(sequence) != len(truth) or not len(truth):
                    raise ValueError(f"sequence length mismatch: {complex_id}/{side}")
                key = (complex_id, item["evaluation_seed"], *condition,
                       side, item["run_id"])
                if key in scores:
                    raise ValueError(f"duplicate generation record {key}")
                correct = truth == sequence
                scores[key] = (float(correct.mean()), len(truth), correct)
            read_rows += 1
    pairs = defaultdict(lambda: defaultdict(list))
    for key in scores:
        complex_id, eval_seed, task, partner, decode, side, run_id = key
        if run_id != "PRMPNN_greedy":
            continue
        baseline = (complex_id, eval_seed, task, partner, decode,
                    side, "direct_dual_prior_greedy")
        if baseline not in scores:
            continue
        model_value, n, model_correct = scores[key]
        baseline_value, n_baseline, baseline_correct = scores[baseline]
        if n != n_baseline:
            raise ValueError(f"unmatched design size {key}")
        pairs[task, partner, decode, side][complex_id].append(
            (eval_seed, model_value, baseline_value, n,
             int((model_correct & ~baseline_correct).sum()),
             int((~model_correct & baseline_correct).sum())))
    rng = np.random.default_rng(20261123)
    result = []
    for condition, by_complex in sorted(pairs.items()):
        complex_ids = sorted(by_complex)
        rows = []
        for complex_id in complex_ids:
            matched = by_complex[complex_id]
            if len(set(seed for seed, *_ in matched)) != len(matched):
                raise ValueError(f"duplicate paired seed {complex_id}")
            if selected_seeds is not None and {seed for seed, *_ in matched} != selected_seeds:
                raise ValueError(f"incomplete selected seeds for {complex_id}/{condition}")
            rows.append((complex_id,
                         np.mean([v[1] for v in matched]),
                         np.mean([v[2] for v in matched]),
                         np.mean([v[3] for v in matched]),
                         len(matched)))
        delta = np.asarray([row[1] - row[2] for row in rows])
        weights = np.asarray([row[3] for row in rows])
        clusters = defaultdict(list)
        for index, row in enumerate(rows):
            clusters[components[row[0]]].append(index)
        members = [np.asarray(indices) for indices in clusters.values()]
        boot = []
        for _ in range(args.draws):
            selected = rng.integers(len(members), size=len(members))
            indices = np.concatenate([members[i] for i in selected])
            boot.append(float(delta[indices].mean()))
        result.append({
            "condition": condition, "n_complexes": len(rows),
            "n_components": len(clusters), "n_paired_seed_rows": sum(row[4] for row in rows),
            "min_seeds_per_complex": min(row[4] for row in rows),
            "max_seeds_per_complex": max(row[4] for row in rows),
            "prior_macro": float(np.mean([row[2] for row in rows])),
            "model_macro": float(np.mean([row[1] for row in rows])),
            "paired_delta_macro_pp": float(100 * delta.mean()),
            "paired_delta_micro_pp": float(100 * np.average(delta, weights=weights)),
            "repairs": sum(sum(row[4] for row in matched)
                           for matched in by_complex.values()),
            "regressions": sum(sum(row[5] for row in matched)
                               for matched in by_complex.values()),
            "paired_component_bootstrap_95ci_pp":
                (100 * np.quantile(boot, [0.025, 0.975])).tolist(),
        })
    all_selected_global_complete = (
        selected_seeds is not None and len(result) == 8
        and all(item["n_complexes"] == len(manifest) and
                item["min_seeds_per_complex"] == len(selected_seeds)
                for item in result))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "source": str(args.generation_output), "source_bytes_at_start": size_at_start,
        "manifest_complex_count": len(manifest),
        "split": "val",
        "complete_selected_global_conditions": all_selected_global_complete,
        "trace_prefix_may_be_incomplete": not all_selected_global_complete,
        "selected_evaluation_seeds": sorted(selected_seeds) if selected_seeds else None,
        "metric": "global-mask greedy free-running sequence recovery",
        "per_complex_seeds_averaged_before_component_bootstrap": True,
        "n_generation_rows_read": read_rows, "results": result,
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "rows": read_rows,
                      "n_conditions": len(result)}))


if __name__ == "__main__":
    main()
