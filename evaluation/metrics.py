from collections import defaultdict
import math

import numpy as np


def paired_metrics(target, baseline, prediction, mask):
    before, after = (baseline == target)[mask], (prediction == target)[mask]
    if not before.numel():
        return None
    return {
        "prior": float(before.float().mean()), "model": float(after.float().mean()),
        "delta_pp": 100 * float(after.float().mean() - before.float().mean()),
        "repairs": int((~before & after).sum()), "regressions": int((before & ~after).sum()),
        "sites": before.numel(),
    }


def cluster_ci(per_complex, components, n_boot=2000, seed=20261111):
    by_cluster = defaultdict(list)
    for cid, value in sorted(per_complex.items()):
        by_cluster[components[cid]].append(value)
    values = list(by_cluster.values())
    if not values:
        return None, None, 0
    sums = np.asarray([sum(group) for group in values])
    counts = np.asarray([len(group) for group in values])
    choice = np.random.default_rng(seed).integers(0, len(values), (n_boot, len(values)))
    draws = sums[choice].sum(axis=1) / counts[choice].sum(axis=1)
    return float(sums.sum() / counts.sum()), np.quantile(draws, [.025, .975]).tolist(), len(values)


def unique_predictions(rows):
    seen = {}
    for row in rows:
        key = (row["complex_id"], row["condition"], row["region"], row["seed"])
        if key in seen:
            raise ValueError(f"Duplicate prediction {key}")
        seen[key] = row
    kept = {}
    for key, row in sorted(seen.items()):
        policy = row["condition"].split("/")[0].split("|")[-1]
        if policy not in {"protein_first", "rna_first", "alternating"}:
            kept[key] = row
            continue
        previous = kept.setdefault(key[:3], row)
        for name in ("prior", "model", "delta_pp", "repairs", "regressions", "sites"):
            if previous[name] != row[name]:
                raise ValueError(f"Deterministic repeats disagree: {key} {name}")
    return list(kept.values())


def summary(records, components):
    grouped = defaultdict(list)
    for r in unique_predictions(records):
        grouped[r["condition"],r["region"]].append(r)
    result = {}
    for (condition,region), rows in sorted(grouped.items()):
        by_id = defaultdict(list)
        for r in rows:
            by_id[r["complex_id"]].append(r["delta_pp"])
        means = {cid: float(np.mean(values)) for cid,values in by_id.items()}
        delta, ci, clusters = cluster_ci(means, components)
        first_seed = min(r["seed"] for r in rows)
        first = [r for r in rows if r["seed"] == first_seed]
        per_complex = defaultdict(list)
        for row in rows:
            per_complex[row["complex_id"]].append((row["prior"],row["model"]))
        macro = np.stack([np.mean(values,axis=0) for values in per_complex.values()]).mean(axis=0)
        b = sum(r["repairs"] for r in first)
        c = sum(r["regressions"] for r in first)
        result.setdefault(condition, {})[region] = {
            "prior_recovery": float(macro[0]), "model_recovery": float(macro[1]),
            "delta_pp": delta, "ci95_pp": ci, "components": clusters, "complexes": len(means),
            "repairs": sum(r["repairs"] for r in rows), "regressions": sum(r["regressions"] for r in rows),
            "prediction_count": len(rows), "seeds": sorted({r["seed"] for r in rows}),
            "first_seed": first_seed, "first_seed_repairs": b, "first_seed_regressions": c,
            "seed1_mcnemar": math.erfc(max(0,abs(b-c)-1)/math.sqrt(2*(b+c))) if b+c else 1.,
        }
    return result
