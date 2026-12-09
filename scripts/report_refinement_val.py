"""Paired, complex-level uncertainty for generated-history validation.

Reads the per-complex rows saved by train_prmpnn validation. It does not
inspect Test, change the evaluation plan, or select a checkpoint.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def summarize(rows: list[dict], seed: int = 20261190,
              draws: int = 5000,
              component_ids: dict[str, str] | None = None) -> list[dict]:
    if draws < 1:
        raise ValueError("draws must be positive")
    groups = defaultdict(list)
    for row in rows:
        groups[row["side"], row["region"]].append(row)
    result = []
    for (side, region), group in sorted(groups.items()):
        ids = [str(row["complex_id"]) for row in group]
        if len(ids) != len(set(ids)):
            raise ValueError(f"duplicate complex in {side}/{region}")
        n_tokens = np.asarray([row["n_valid_tokens"] for row in group], dtype=int)
        if (n_tokens <= 0).any():
            raise ValueError(f"empty region in {side}/{region}")
        model = np.asarray([row["model_recovery"] for row in group], dtype=float)
        prior = np.asarray([row["prior_recovery"] for row in group], dtype=float)
        if not (np.isfinite(model).all() and np.isfinite(prior).all()):
            raise ValueError(f"nonfinite recovery in {side}/{region}")
        delta = model - prior
        rng = np.random.default_rng(seed)
        if component_ids is None:
            indices = rng.integers(0, len(group), (draws, len(group)))
            boot = delta[indices].mean(axis=1)
            unit = "complex"
            n_clusters = len(group)
        else:
            clusters: dict[str, list[int]] = defaultdict(list)
            for index, complex_id in enumerate(ids):
                if complex_id not in component_ids:
                    raise ValueError(f"missing split component for {complex_id}")
                clusters[component_ids[complex_id]].append(index)
            members = [np.asarray(indices, dtype=int)
                       for indices in clusters.values()]
            n_clusters = len(members)
            draws_of_clusters = rng.integers(0, n_clusters,
                                            (draws, n_clusters))
            boot = np.asarray([
                delta[np.concatenate([members[index] for index in draw])].mean()
                for draw in draws_of_clusters
            ])
            unit = "cluster_disjoint_v1_component"
        low, high = np.quantile(boot, [0.025, 0.975])
        result.append({
            "side": side, "region": region, "n_complexes": len(group),
            "n_resampling_components": n_clusters,
            "n_valid_tokens": int(n_tokens.sum()),
            "prior_macro": float(prior.mean()),
            "model_macro": float(model.mean()),
            "paired_delta_macro": float(delta.mean()),
            "paired_bootstrap_95ci": [float(low), float(high)],
            "paired_delta_micro": float(np.average(delta, weights=n_tokens)),
            "bootstrap_unit": unit, "bootstrap_draws": draws,
        })
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provenance", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20261190)
    parser.add_argument("--component-manifest", type=Path, default=None,
                        help="Split component map for cluster-aware bootstrap")
    args = parser.parse_args()
    provenance = json.loads(args.provenance.read_text(encoding="utf-8"))
    if provenance.get("test_accessed") is not False:
        raise ValueError("only provenance declaring test_accessed=false is supported")
    validation = provenance["best_validation"]
    rows = validation.get("generated_per_complex")
    if not rows:
        raise ValueError("per-complex generated results missing; rerun validation")
    component_manifest = (args.component_manifest
                          if args.component_manifest is not None else
                          Path(__file__).resolve().parents[1]
                          / "data/split/component_manifest.csv")
    with component_manifest.open(encoding="utf-8", newline="") as handle:
        components = {
            row["complex_id"]: row["component_id"]
            for row in csv.DictReader(handle) if row["split"] == "val"
        }
    report = {
        "source": str(args.provenance),
        "split": "val",
        "metric_semantics": "paired free-running recovery under the saved validation plan",
        "n_plan_complexes": validation["n_plan_complexes"],
        "conditions": summarize(rows, args.seed, args.draws, components),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "n_plan_complexes": report["n_plan_complexes"],
    }))


if __name__ == "__main__":
    main()
