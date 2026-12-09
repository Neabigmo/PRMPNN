"""Materialize the Train-only held-component manifest for rollout evaluation."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    provenance = checkpoint["provenance"]
    fit = set(provenance["fit_components"])
    held = set(provenance["held_components"])
    if (provenance["split"] != "train" or provenance["test_accessed"]
            or fit & held or len(held) != len(provenance["held_components"])):
        raise ValueError("invalid Train component isolation")
    entries = {}
    with (root / "data/split/component_manifest.csv").open(newline="") as handle:
        for record in csv.DictReader(handle):
            if record["split"] == "train" and record["component_id"] in held:
                entries.setdefault(record["component_id"], []).append(record["complex_id"])
    rows = {item["complex_id"]: item for line in
            (root / "baselines/common/train.jsonl").open()
            if (item := json.loads(line))["split"] == "train"}
    if set(entries) != held:
        raise ValueError("not all held components have Train examples")
    chosen = [rows[sorted(entries[component])[0]]
              for component in provenance["held_components"]]
    if len(chosen) != len(held):
        raise ValueError("held component manifest has duplicates")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "train.jsonl"
    output.write_text("".join(json.dumps(item) + "\n" for item in chosen))
    print(json.dumps({"output": str(output), "n_components": len(held),
                      "test_accessed": False}))


if __name__ == "__main__":
    main()
