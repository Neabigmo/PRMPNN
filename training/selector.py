from collections import defaultdict
from pathlib import Path
import json

from data_pipeline.splits import SplitManifests
from evaluation.metrics import summary


TASK_SIDES = {"joint": ("protein", "rna"), "protein_only": ("protein",), "rna_only": ("rna",)}


def merge(paths, root, split="val", checkpoint=None):
    manifests = SplitManifests(root, checkpoint if split == "test" else None)
    files = [json.loads(Path(path).read_text()) for path in paths]
    if not files:
        raise ValueError("no evaluation shards")
    # The declared shard provenance is verified against the actual checkpoint
    # bytes, not merely for internal consistency across shards: a complete set of
    # consistently mislabeled shards must not merge.
    import hashlib
    checkpoint_sha = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
    n = files[0]["source"][1]
    expected = manifests.rows(split)
    indices = set()
    rows = []
    keys = set()
    shas = set()
    for obj in files:
        idx, count = obj["source"]
        if not 0 <= idx < n or count != n or idx in indices or obj["checkpoint"] != str(checkpoint) or obj["split"] != split:
            raise ValueError("inconsistent source, split or checkpoint across shards")
        sha = obj.get("checkpoint_sha256")
        if sha is None:
            raise ValueError("Shard lacks checkpoint provenance; regenerate evaluation")
        if sha != checkpoint_sha:
            raise ValueError("Shard provenance does not match the designated checkpoint")
        shas.add(sha)
        if obj["cids"] != expected[idx::n]:
            raise ValueError("invalid shard assignment")
        assigned = set(obj["cids"])
        if not obj["records"] and assigned:
            raise ValueError("Assigned sources have no records")
        # Per-complex coverage accounting: every assigned complex must account for
        # every protocol task as either evaluated or explicitly skipped. A non-empty
        # shard can still silently lose individual complexes without this check.
        from evaluation.evaluate_prmpnn import task_specs
        expected_keys = {f"{scope}|{task}|{policy}|{seed}" for scope, task, policy, seed in task_specs()}
        cov_all = obj.get("coverage")
        if not isinstance(cov_all, dict):
            raise ValueError("Shard lacks per-complex coverage accounting")
        # Index this shard's records by (complex, task) once so that declared
        # per-task row counts can be verified against what is actually present.
        from collections import defaultdict as _dd
        actual_rows = _dd(list)
        for row in obj["records"]:
            task_key = row["condition"].rsplit("/", 1)[0] + f"|{row['seed']}"
            actual_rows[(row["complex_id"], task_key)].append(row)
        for cid in obj["cids"]:
            cov = cov_all.get(cid)
            if cov is None:
                raise ValueError(f"Complex {cid} has no coverage record in shard {idx}")
            skips = set(cov.get("skipped", []))
            if not skips <= expected_keys:
                raise ValueError(f"Unknown skipped tasks for {cid}")
            if cov.get("evaluated", 0) + len(skips) != len(expected_keys):
                raise ValueError(
                    f"Incomplete task accounting for {cid}: "
                    f"{cov.get('evaluated', 0)} evaluated + {len(skips)} skipped != {len(expected_keys)}"
                )
            declared = cov.get("rows")
            if not isinstance(declared, dict) or set(declared) != expected_keys - skips:
                raise ValueError(
                    f"Per-task row accounting missing for {cid}: evaluated tasks must "
                    "declare exactly the non-skipped task keys"
                )
            for task_key, count in declared.items():
                present = actual_rows.get((cid, task_key), [])
                if len(present) != count:
                    raise ValueError(
                        f"Row count mismatch for {cid} {task_key}: coverage declares "
                        f"{count}, shard contains {len(present)}"
                    )
                # Semantic minimum: a legitimate evaluated task always produces one
                # global-scope row per designed side. Interface and 4A readouts can
                # be empty, but the design mask itself never is for a created task.
                _, task_name, _, _ = task_key.split("|")
                for side in TASK_SIDES[task_name]:
                    if not any(r["region"] == "global" and r["condition"].endswith(f"/{side}")
                               for r in present):
                        raise ValueError(
                            f"Missing mandatory global {side} row for {cid} {task_key}"
                        )
        indices.add(idx)
        for row in obj["records"]:
            key = tuple(row[field] for field in ("complex_id", "condition", "region", "seed"))
            if key in keys or key[0] not in assigned:
                raise ValueError("duplicate or misplaced record")
            task_key = row["condition"].rsplit("/", 1)[0] + f"|{row['seed']}"
            cov_row = cov_all[row["complex_id"]]
            if task_key in set(cov_row.get("skipped", [])):
                raise ValueError(f"Record reported for a skipped task: {key}")
            # Reverse direction: every record must belong to a task the coverage
            # ledger declared as evaluated. Undeclared extra records — for tasks
            # neither evaluated nor skipped — cannot be merged, because nothing
            # accounts for their provenance.
            declared_rows = cov_row.get("rows") or {}
            if task_key not in declared_rows:
                raise ValueError(f"Record reported for an undeclared task: {key}")
            from evaluation.metrics import validate_row_internals
            validate_row_internals(row)
            keys.add(key)
            rows.append(row)
    if indices != set(range(n)):
        raise ValueError("missing evaluation shards")
    if len(shas) != 1:
        raise ValueError("Shards originate from different checkpoints")
    return {
        "split": split, "checkpoint": str(checkpoint), "checkpoint_sha256": shas.pop(),
        "records": rows,
        "summary": summary(rows, manifests.components()), "source_count": len(expected),
        "diagnostics": [row for obj in files for row in obj.get("diagnostics", [])],
        # Two different quantities, honestly named: whole complexes skipped
        # entirely versus individual protocol tasks skipped per complex.
        "complexes_skipped": sum(obj["skip"] for obj in files),
        "task_skips": sum(
            len(cov.get("skipped", []))
            for obj in files for cov in obj.get("coverage", {}).values()
        ),
        # Phase timing and coverage propagate so the merged benchmark explains
        # where evaluation time went instead of dropping the shards' accounting.
        "timing": _merge_timing(files),
    }


def _merge_timing(files):
    """Aggregate per-shard phase timings; shards without timing are reported as
    missing rather than silently zeroed."""
    total = {"read_s": 0.0, "encode_s": 0.0, "inference_s": 0.0, "total_s": 0.0}
    missing = 0
    for obj in files:
        timing = obj.get("timing")
        if not timing:
            missing += 1
            continue
        for key in total:
            total[key] += float(timing.get(key, 0.0))
    return {**{k: round(v, 2) for k, v in total.items()}, "shards_without_timing": missing}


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
    """Release sanity gate for formal checkpoints.

    This is a model-selection sanity check, not a significance test. It requires:
    (1) no condition with a severe, significant regression (delta < -3 pp with the
    whole 95% interval below zero); (2) positive mean protein interface gain across
    the interface-region protein conditions; (3) positive macro-averaged RNA
    interface gain point estimate. Multiple-comparison-corrected significance is a
    post-hoc property of the evaluation benchmark and never enters model selection.
    """
    rna = [r for condition, r in rows.items() if condition.endswith("/rna")]
    protein = [
        r for condition, r in rows.items()
        if condition.startswith("interface_region|") and condition.endswith("/protein")
    ]
    # Completeness is enforced against the full twelve-condition protocol derived
    # from the task specifications themselves, not against convenient subsets:
    # dropping global-scope conditions must not leave a passable gate.
    from evaluation.evaluate_prmpnn import task_specs
    expected = set()
    for scope, task_name, policy, _seed in task_specs():
        for side in TASK_SIDES[task_name]:
            expected.add(f"{scope}|{task_name}|{policy}/{side}")
    if len(expected) != 12:
        raise ValueError(f"protocol derivation changed: expected 12 conditions, got {len(expected)}")
    missing = expected - set(rows)
    if missing:
        raise ValueError(f"incomplete validation protocol: missing {sorted(missing)}")
    if len(rna) != 6 or len(protein) != 4:
        raise ValueError("missing RNA or protein validation conditions")
    severe_loss = any(r["delta_pp"] < -3.0 and r["ci95_pp"][1] < 0.0 for r in rows.values())
    mean_protein = sum(r["delta_pp"] for r in protein) / len(protein)
    return (not severe_loss) and (mean_protein > 0.0) and (rna_mean["delta_pp"] > 0.0)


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
