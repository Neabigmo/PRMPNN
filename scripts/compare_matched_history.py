"""Compare two rollout-trained heads on identical held Train generation plans."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
import torch


def _load(path: Path, ids: set[str]) -> dict:
    records: dict[str, dict] = defaultdict(dict)
    with path.open() as handle:
        for line in handle:
            item = json.loads(line)
            complex_id = item["complex_id"]
            if complex_id not in ids:
                raise ValueError(f"{path}: unexpected complex {complex_id}")
            expected = ("protein_only", "global", "known_partner", "protein_first")
            actual = tuple(item[key] for key in (
                "task_type", "mask_mode", "partner_condition", "decode_policy"))
            if actual != expected:
                raise ValueError(f"{path}: task mismatch {actual}")
            run = item["run_id"]
            if run in records[complex_id]:
                raise ValueError(f"{path}: duplicate {complex_id}/{run}")
            records[complex_id][run] = item
    if set(records) != ids or any(set(value) != {
            "PRMPNN_greedy", "direct_dual_prior_greedy"}
            for value in records.values()):
        raise ValueError(f"{path}: missing paired runs")
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generated", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--components", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = {item["complex_id"]: item for line in args.manifest.open()
                if (item := json.loads(line))["split"] == "train"}
    if len(manifest) != 40:
        raise ValueError("requires exactly 40 held Train complexes")
    with args.components.open(newline="") as handle:
        clusters = {item["complex_id"]: item["component_id"]
                    for item in csv.DictReader(handle)
                    if item["split"] == "train"}
    if len({clusters[key] for key in manifest}) != len(manifest):
        raise ValueError("held examples are not component-isolated")
    generated = _load(args.generated, set(manifest))
    teacher = _load(args.teacher, set(manifest))
    rows = []
    for complex_id, item in manifest.items():
        a, b = generated[complex_id], teacher[complex_id]
        for run in ("PRMPNN_greedy", "direct_dual_prior_greedy"):
            if a[run]["evaluation_seed"] != b[run]["evaluation_seed"]:
                raise ValueError(f"evaluation seed mismatch: {complex_id}/{run}")
        if (a["direct_dual_prior_greedy"]["protein_sequence"] !=
                b["direct_dual_prior_greedy"]["protein_sequence"]):
            raise ValueError(f"baseline generation mismatch: {complex_id}")
        native = torch.load(item["payload_path"], map_location="cpu",
                            weights_only=False)["sample"]["p_seq"].numpy()
        baseline = np.asarray(a["direct_dual_prior_greedy"]["protein_sequence"])
        later = np.asarray(a["PRMPNN_greedy"]["protein_sequence"])
        earlier = np.asarray(b["PRMPNN_greedy"]["protein_sequence"])
        if any(len(x) != len(native) for x in (baseline, later, earlier)):
            raise ValueError(f"sequence length mismatch: {complex_id}")
        b_correct = baseline == native
        t_correct = earlier == native
        g_correct = later == native
        rows.append({
            "complex_id": complex_id, "component": clusters[complex_id],
            "design": len(native),
            "teacher_delta_pp": 100 * float(t_correct.mean() - b_correct.mean()),
            "generated_delta_pp": 100 * float(g_correct.mean() - b_correct.mean()),
            "generated_minus_teacher_pp": 100 * float(
                g_correct.mean() - t_correct.mean()),
            "teacher_repairs": int((t_correct & ~b_correct).sum()),
            "teacher_regressions": int((~t_correct & b_correct).sum()),
            "generated_repairs": int((g_correct & ~b_correct).sum()),
            "generated_regressions": int((~g_correct & b_correct).sum()),
        })
    diff = np.asarray([row["generated_minus_teacher_pp"] for row in rows])
    rng = np.random.default_rng(20261124)
    draws = [float(diff[rng.integers(len(diff), size=len(diff))].mean())
             for _ in range(3000)]
    report = {
        "split": "train", "test_accessed": False,
        "n_components": len(rows),
        "baseline_sequences_identical": True,
        "teacher_delta_macro_pp": float(np.mean(
            [row["teacher_delta_pp"] for row in rows])),
        "generated_delta_macro_pp": float(np.mean(
            [row["generated_delta_pp"] for row in rows])),
        "generated_minus_teacher_macro_pp": float(diff.mean()),
        "generated_minus_teacher_95ci_pp": np.quantile(
            draws, [0.025, 0.975]).tolist(),
        "generated_minus_teacher_micro_pp": float(np.average(
            diff, weights=[row["design"] for row in rows])),
        "rows": rows,
    }
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps({key: value for key, value in report.items() if key != "rows"}))


if __name__ == "__main__":
    main()
