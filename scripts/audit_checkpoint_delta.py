"""Report parameter movement between two PRMPNN checkpoints."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict

import torch


def group(name: str) -> str:
    for token in (
        "rna_pair_head", "pair_head", "contact_head", "protein_cross_gate",
        "rna_cross_gate", "protein_residual_calibrator",
        "rna_residual_calibrator", "interface_priority_p",
        "interface_priority_r", "interface_memory", "global_protein",
        "global_rna", "local_protein", "local_rna",
    ):
        if token in name:
            return token
    return name.split(".")[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("before")
    parser.add_argument("after")
    args = parser.parse_args()
    before = torch.load(args.before, map_location="cpu", weights_only=False)["model"]
    after = torch.load(args.after, map_location="cpu", weights_only=False)["model"]
    stats: dict[str, dict[str, float]] = defaultdict(
        lambda: {"squared_delta": 0.0, "squared_before": 0.0, "count": 0})
    for name, old in before.items():
        if name not in after or not torch.is_floating_point(old):
            continue
        new = after[name]
        item = stats[group(name)]
        item["squared_delta"] += float((new - old).double().square().sum())
        item["squared_before"] += float(old.double().square().sum())
        item["count"] += old.numel()
    result = {}
    for name, item in stats.items():
        count = max(1, int(item["count"]))
        result[name] = {
            "parameter_count": int(item["count"]),
            "delta_rms": (item["squared_delta"] / count) ** 0.5,
            "before_rms": (item["squared_before"] / count) ** 0.5,
            "relative_l2_delta": (item["squared_delta"] ** 0.5 /
                                  max(item["squared_before"] ** 0.5, 1e-30)),
        }
    print(json.dumps(dict(sorted(result.items())), indent=2))


if __name__ == "__main__":
    main()
