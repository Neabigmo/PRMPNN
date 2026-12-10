"""Compare causal split-decoder and single-model runs using paired records."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from eval_deep_phys_modes import _cluster_bootstrap_ci


def record_key(row):
    return tuple(row[key] for key in ("complex_id", "seed", "mask_mode", "task", "decode_policy", "side"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    models = defaultdict(dict)
    splits = set()
    for file in args.shards:
        report = json.loads(file.read_text())
        splits.add(report["split"])
        for model, rows in report["raw_records"].items():
            for row in rows:
                key = record_key(row)
                if key in models[model]:
                    raise ValueError(f"duplicate record {model}: {key}")
                models[model][key] = row

    if len(splits) != 1:
        raise ValueError("mixed dataset splits")
    hybrid = models["alternating_ligandmpnn_nampnn_same_data"]
    reference = models["na_mpnn_retrained_same_data"]
    ligand = models["ligandmpnn_retrained_same_data_tierA_safe"]
    if not hybrid or not set(hybrid) <= reference.keys():
        raise ValueError("missing paired hybrid or NA-MPNN records")
    raw = defaultdict(lambda: defaultdict(list))
    for key, row in hybrid.items():
        cid, _, mask, task, policy, side = key
        if task != "joint":
            raise ValueError("hybrid statistics require a joint task")
        if side == "protein" and any(row[f"{r}_after_acc"] != ligand[key][f"{r}_after_acc"] for r in ("global", "iface5A", "base_readout4A")):
            raise ValueError(f"LigandMPNN protein results differ from hybrid: {key}")
        base = reference[key]
        for region in ("global", "iface5A", "base_readout4A"):
            if region != "global" and not (row[f"has_{region}"] and base[f"has_{region}"]):
                continue
            delta = 100 * (row[f"{region}_after_acc"] - base[f"{region}_after_acc"])
            raw[f"{mask}|{policy}/{side}|{region}"][cid].append(delta)
    manifest = Path(__file__).resolve().parents[1] / "data/split/component_manifest.csv"
    with manifest.open(newline="") as stream:
        components = {r["complex_id"]: r["component_id"] for r in csv.DictReader(stream)}
    stats = {}
    for condition, rows in sorted(raw.items()):
        per_complex = {cid: float(np.mean(values)) for cid, values in rows.items()}
        pp, ci, clusters = _cluster_bootstrap_ci(per_complex, components)
        paired = list(per_complex.values())
        stats[condition] = {
            "delta_pp": round(pp, 3), "ci95_pp": [round(x, 3) for x in ci],
            "n_complexes": len(rows), "n_components": clusters,
            "wins": sum(value > 0 for value in paired),
            "ties": sum(value == 0 for value in paired),
            "losses": sum(value < 0 for value in paired),
        }
    result = {
        "split":splits.pop(), "atom_policy": "safe_only",
        "comparison": "LigandMPNN protein plus NA-MPNN RNA versus joint NA-MPNN; exact paired masks, seeds and ranks",
        "notes": "Both source weights are trained from random initialization on the same data. LigandMPNN sees RNA backbone geometry. NA-MPNN sees committed LigandMPNN protein identities only at earlier global ranks. These are exploratory comparisons.",
        "n_paired_trajectories": len(hybrid),
        "conditions": stats,
    }
    args.output.write_text(json.dumps(result, indent=2)+"\n")
    print("Compared", len(hybrid), "paired side trajectories in", len(stats), "conditions")


if __name__ == "__main__":
    main()
