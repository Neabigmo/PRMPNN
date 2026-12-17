from collections import defaultdict
from pathlib import Path
import json

from data_pipeline.splits import SplitManifests
from evaluation.metrics import summary


def merge(paths, root, split="val", checkpoint=None):
    manifests = SplitManifests(root, checkpoint if split == "test" else None)
    files = [json.loads(Path(path).read_text()) for path in paths]
    if not files:
        raise ValueError("no evaluation shards")
    n = files[0]["source"][1]
    expected = manifests.rows(split)
    indices = set()
    rows = []
    keys = set()
    for obj in files:
        idx, count = obj["source"]
        if not 0 <= idx < n or count != n or idx in indices or obj["checkpoint"] != str(checkpoint) or obj["split"] != split:
            raise ValueError("inconsistent source, split or checkpoint across shards")
        if obj["cids"] != expected[idx::n]:
            raise ValueError("invalid shard assignment")
        assigned = set(obj["cids"])
        if not obj["records"] and assigned:
            raise ValueError("Assigned sources have no records")
        indices.add(idx)
        for row in obj["records"]:
            key = tuple(row[field] for field in ("complex_id", "condition", "region", "seed"))
            if key in keys or key[0] not in assigned:
                raise ValueError("duplicate or misplaced record")
            keys.add(key)
            rows.append(row)
    if indices != set(range(n)):
        raise ValueError("missing evaluation shards")
    return {
        "split": split, "checkpoint": str(checkpoint), "records": rows,
        "summary": summary(rows, manifests.components()), "source_count": len(expected),
        "diagnostics": [row for obj in files for row in obj.get("diagnostics", [])],
        "skipped": sum(obj["skip"] for obj in files),
    }


def validation_score(stats):
    by_side = defaultdict(list)
    for condition, rows in stats.items():
        if "interface_5A" in rows:
            by_side[condition.split("/")[-1]].append(rows["interface_5A"])
    if not all(by_side.values()) or set(by_side) != {"rna", "protein"}:
        raise ValueError("missing validation sides")
    average = lambda rows: sum(row["delta_pp"] for row in rows) / len(rows)
    rna = by_side["rna"]
    significant_losses = sum(row["ci95_pp"][1] < 0 for row in rna)
    net_positives = sum(row["delta_pp"] > 0 and row["repairs"] > row["regressions"] for row in rna)
    return (-significant_losses, net_positives, (average(rna) + average(by_side["protein"])) / 2)


def branch_scores(stats):
    protein = [
        v["interface_5A"] for k, v in stats.items()
        if k.startswith("interface_region|") and k.endswith("/protein") and "interface_5A" in v
    ]
    if not protein:
        raise ValueError("missing protein interface conditions")
    rna = [v["interface_5A"] for k, v in stats.items() if k.endswith("/rna") and "interface_5A" in v]
    if not rna:
        raise ValueError("missing RNA interface conditions")
    return {
        "protein": (sum(r["delta_pp"] for r in protein) / len(protein),),
        "rna": (sum(r["delta_pp"] > 0 for r in rna), sum(r["delta_pp"] for r in rna) / len(rna)),
    }


def passes_validation(rows, rna_mean):
    """Release guard verifying positive validation gains and absence of severe regressions."""
    rna = [r for condition, r in rows.items() if condition.endswith("/rna")]
    protein = [
        r for condition, r in rows.items()
        if condition.startswith("interface_region|") and condition.endswith("/protein")
    ]
    if len(rna) != 6 or not protein:
        raise ValueError("missing RNA or protein validation conditions")
    severe_loss = any(r["delta_pp"] < -3.0 and r["ci95_pp"][1] < 0.0 for r in rows.values())
    mean_protein = sum(r["delta_pp"] for r in protein) / len(protein)
    return (not severe_loss) and (rna_mean["ci95_pp"][1] > 0.0) and (mean_protein > 0.0)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Merge Val-205 / Test-205 evaluation shards.")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--shards", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = merge(args.shards, args.root, args.split, args.checkpoint)
    partial = args.output.with_suffix(".partial")
    partial.write_text(json.dumps(result, indent=2))
    partial.replace(args.output)


if __name__ == "__main__":
    main()
