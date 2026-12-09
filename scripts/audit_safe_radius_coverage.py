"""Measure identity-neutral safe-edge coverage of native interface sites."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--radii", default="4,5,6,7,8,9,10,12")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from prmpnn_benchmark.audit import interface_masks_from_payload
    from prmpnn_benchmark.data import load_payload
    from prmpnn_benchmark.geometry import build_safe_graph

    rows = [json.loads(line) for line in Path(args.manifest).read_text(
        encoding="utf-8").splitlines() if line.strip()]
    radii = [float(value) for value in args.radii.split(",")]
    maximum = max(radii)
    counts = {
        side: {radius: {"native_interface": 0, "native_non_interface": 0,
                        "covered_interface": 0, "covered_non_interface": 0}
               for radius in radii}
        for side in ("protein", "rna")}
    for row in rows:
        payload = load_payload(row["payload_path"])
        sample = payload["sample"]
        p_native, r_native = interface_masks_from_payload(payload, 5.0)
        graph = build_safe_graph(
            sample["protein"], sample["rna"],
            torch.zeros(len(sample["p_seq"]), dtype=torch.bool),
            torch.zeros(len(sample["r_seq"]), dtype=torch.bool),
            atom_policy="safe_only", radius=maximum, max_neighbors=32)
        for side, axis, native, size in (
                ("protein", 0, p_native.bool(), len(sample["p_seq"])),
                ("rna", 1, r_native.bool(), len(sample["r_seq"]))):
            minimum = torch.full((size,), float("inf"))
            if graph.edge_index.numel():
                minimum.scatter_reduce_(
                    0, graph.edge_index[axis].cpu(), graph.distances.cpu(),
                    reduce="amin", include_self=True)
            for radius in radii:
                covered = minimum <= radius
                item = counts[side][radius]
                item["native_interface"] += int(native.sum())
                item["native_non_interface"] += int((~native).sum())
                item["covered_interface"] += int((covered & native).sum())
                item["covered_non_interface"] += int((covered & ~native).sum())
    output = {"n_complexes": len(rows), "native_interface_threshold": 5.0,
              "sides": {}}
    for side, by_radius in counts.items():
        output["sides"][side] = {}
        for radius, item in by_radius.items():
            selected = item["covered_interface"] + item["covered_non_interface"]
            recall = item["covered_interface"] / max(item["native_interface"], 1)
            precision = item["covered_interface"] / max(selected, 1)
            f1 = 2 * precision * recall / max(precision + recall, 1e-12)
            output["sides"][side][str(radius)] = {
                **item, "recall": recall, "precision": precision, "f1": f1,
                "selected_fraction": selected / max(
                    item["native_interface"] + item["native_non_interface"], 1)}
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
