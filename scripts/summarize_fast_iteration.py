"""Compact, fail-fast summary for an active PRMPNN short iteration."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    log_path = run_dir / "train.jsonl"
    if not log_path.is_file():
        raise FileNotFoundError(log_path)
    rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    train = [row for row in rows if "loss_total" in row]
    validations = []
    for row in rows:
        if "validation" not in row or int(row.get("step", -1)) <= 0:
            continue
        validation = row["validation"]
        # Validation selection is deliberately configurable.  The current
        # protocol selects the weaker-side interface-first recovery, while
        # older runs selected balanced overall NLL.  Read the canonical score
        # field emitted by train_prmpnn.py instead of assuming the legacy key.
        if "selection_score" not in validation:
            raise ValueError(
                f"validation record at step {row['step']} lacks selection_score")
        validations.append({
            "step": int(row["step"]),
            "score": float(validation["selection_score"]),
            "metric": validation.get("selection_metric", "unspecified"),
            "bad_checks": int(validation.get("bad_checks", 0)),
        })
    provenance_path = run_dir / "PROVENANCE.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8")) \
        if provenance_path.is_file() else None
    best_checkpoint_path = run_dir / "best.pt"
    selected_best = None
    if provenance and best_checkpoint_path.is_file():
        checkpoint = torch.load(best_checkpoint_path, map_location="cpu", weights_only=False)
        selected_best = {"step": int(checkpoint["step"]),
                         "score": float(provenance["best_val_score"])}
    numeric_fields = ("loss_total", "protein_correction_rms", "rna_correction_rms",
                      "loss_protein_non_interface_prior_kl",
                      "loss_rna_non_interface_prior_kl")
    nonfinite = []
    for row in train:
        for field in numeric_fields:
            value = row.get(field)
            if value is not None and not math.isfinite(float(value)):
                nonfinite.append({"step": row.get("step"), "field": field, "value": value})
    best = min(validations, key=lambda item: item["score"]) if validations else None
    output = {
        "status": "PASS" if provenance else "RUNNING",
        "last_step": int(train[-1]["step"]) if train else 0,
        "validation": validations,
        "lowest_observed": best,
        "selected_best": selected_best,
        "early_stop": next((row["early_stop"] for row in reversed(train)
                            if "early_stop" in row), None),
        "nonfinite": nonfinite,
        "test_accessed": provenance.get("test_accessed") if provenance else False,
        "completed_steps": provenance.get("completed_steps") if provenance else None,
    }
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
