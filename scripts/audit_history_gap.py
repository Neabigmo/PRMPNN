"""Paired teacher-forced versus greedy recovery on identical Val plans."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--generation", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--components", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    teacher = json.loads(args.teacher.read_text())
    if teacher["split"] != "val" or teacher["test_accessed"]:
        raise ValueError("expected locked Val teacher-forced evaluation")
    fields = ("task_type", "mask_mode", "partner_condition", "decode_policy")
    expected = {tuple(record[field] for field in fields) for record
                in teacher["records"] if record["metric"] == "recovery"}
    if expected != {("protein_only", "global", "known_partner", "protein_first")}:
        raise ValueError(f"unexpected task grid: {expected}")
    seed = teacher["evaluation_seeds"]
    if len(seed) != 1:
        raise ValueError("use a single matching evaluation seed")
    tf = defaultdict(dict)
    for item in teacher["records"]:
        if (item["side"] == "protein" and item["region"] == "overall"
                and item["metric"] == "recovery"
                and item["run_id"] in ("PRMPNN", "direct_dual_prior")
                and item["evaluation_seed"] == seed[0]):
            key = item["complex_id"]
            if item["run_id"] in tf[key]:
                raise ValueError(f"duplicate teacher-forced record {key}")
            tf[key][item["run_id"]] = item["value"]
    if len(tf) != teacher["n_complexes"] or any(len(values) != 2 for values in tf.values()):
        raise ValueError("teacher-forced pairs are incomplete")
    with args.components.open(newline="", encoding="utf-8") as handle:
        groups = {row["complex_id"]: row["component_id"]
                  for row in csv.DictReader(handle) if row["split"] == "val"}
    manifest = {item["complex_id"]: item for line in args.manifest.open()
                if (item := json.loads(line))["split"] == "val"}
    free = defaultdict(dict)
    source_bytes = args.generation.stat().st_size
    with args.generation.open(encoding="utf-8") as handle:
        while handle.tell() < source_bytes:
            line = handle.readline()
            if not line.endswith("\n"):
                break
            item = json.loads(line)
            key = item["complex_id"]
            if key not in tf:
                continue
            if (tuple(item[field] for field in fields) not in expected
                    or item["evaluation_seed"] != seed[0]):
                raise ValueError(f"generator plan mismatch for {key}")
            run = item["run_id"]
            if run not in ("PRMPNN_greedy", "direct_dual_prior_greedy"):
                continue
            if run in free[key]:
                raise ValueError(f"duplicate generated record for {key}/{run}")
            free[key][run] = item["protein_sequence"]
    if set(free) != set(tf) or any(len(values) != 2 for values in free.values()):
        raise ValueError("generated pairs are incomplete for the teacher-forced shard")
    rows = []
    for key, pair in tf.items():
        payload = torch.load(manifest[key]["payload_path"],
                             map_location="cpu", weights_only=False)
        truth = np.asarray(payload["sample"]["p_seq"], dtype=np.int64)
        generated = free[key]
        adapted = np.asarray(generated["PRMPNN_greedy"], dtype=np.int64)
        prior = np.asarray(generated["direct_dual_prior_greedy"], dtype=np.int64)
        if len(truth) != len(adapted) or len(truth) != len(prior):
            raise ValueError(f"sequence length mismatch {key}")
        tf_pp = 100 * (pair["PRMPNN"] - pair["direct_dual_prior"])
        free_pp = 100 * ((adapted == truth).mean() - (prior == truth).mean())
        rows.append({"complex_id": key, "component_id": groups[key],
                     "teacher_delta_pp": tf_pp,
                     "greedy_delta_pp": free_pp,
                     "history_gap_pp": tf_pp - free_pp})
    clusters = defaultdict(list)
    for row in rows:
        clusters[row["component_id"]].append(row)
    members = list(clusters.values())
    rng = np.random.default_rng(20261124)
    boots = []
    for _ in range(3000):
        chosen = rng.integers(len(members), size=len(members))
        sample = [row for index in chosen for row in members[index]]
        boots.append(np.mean([row["history_gap_pp"] for row in sample]))
    report = {
        "split": "val", "test_accessed": False, "evaluation_seed": seed[0],
        "checkpoint_sha256": teacher["checkpoint_sha256"],
        "source_generation_bytes": source_bytes, "n_complexes": len(rows),
        "n_components": len(clusters),
        "teacher_macro_delta_pp": float(np.mean(
            [row["teacher_delta_pp"] for row in rows])),
        "greedy_macro_delta_pp": float(np.mean(
            [row["greedy_delta_pp"] for row in rows])),
        "paired_teacher_minus_greedy_pp": float(np.mean(
            [row["history_gap_pp"] for row in rows])),
        "component_bootstrap_95_gap_pp": np.quantile(
            boots, [0.025, 0.975]).tolist(),
        "rows": rows}
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}))


if __name__ == "__main__":
    main()
