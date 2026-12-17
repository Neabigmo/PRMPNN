from collections import defaultdict
import hashlib
import math

import numpy as np
import torch


def _fingerprint(positions, values=None):
    """Content hash of scored positions, optionally combined with the tokens at them.

    Two rows can share identical scalar summaries (site count, recovery) while
    scoring disjoint residue sets; only a position-aware fingerprint proves that
    the same residues were scored with the same reference predictions."""
    h = hashlib.sha256()
    h.update(",".join(str(int(p)) for p in positions).encode())
    if values is not None:
        h.update(b"|")
        h.update(",".join(str(int(v)) for v in values).encode())
    return h.hexdigest()[:16]


def paired_metrics(target, baseline, prediction, mask):
    before, after = (baseline == target)[mask], (prediction == target)[mask]
    if not before.numel():
        return None
    positions = torch.nonzero(mask.reshape(-1)).flatten().cpu()
    flat_baseline = baseline.reshape(-1).cpu()
    flat_prediction = prediction.reshape(-1).cpu()
    return {
        "prior": float(before.float().mean()), "model": float(after.float().mean()),
        "delta_pp": 100 * float(after.float().mean() - before.float().mean()),
        "repairs": int((~before & after).sum()), "regressions": int((before & ~after).sum()),
        "sites": before.numel(),
        "mask_fp": _fingerprint(positions.tolist()),
        "prior_fp": _fingerprint(positions.tolist(), flat_baseline[positions].tolist()),
        "model_fp": _fingerprint(positions.tolist(), flat_prediction[positions].tolist()),
    }


def validate_row_internals(row):
    """A result row carries derived quantities that must agree with each other.

    delta_pp is exactly 100*(model-prior) by construction, and the correct-count
    identity (model-prior)*sites == repairs-regressions holds as an integer
    identity of the underlying matches. Trusting any one of these fields without
    the others let a tampered or corrupted row pass pairing verification while
    silently changing every downstream statistic."""
    try:
        prior, model, delta = float(row["prior"]), float(row["model"]), float(row["delta_pp"])
        sites, repairs = int(row["sites"]), int(row["repairs"])
        regressions = int(row["regressions"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"result row lacks required scalar fields: {exc}") from exc
    if abs(delta - 100 * (model - prior)) > 1e-4:
        raise ValueError("row delta_pp inconsistent with prior/model accuracies")
    if not (0 <= repairs <= sites and 0 <= regressions <= sites):
        raise ValueError("row repairs/regressions outside scored-site bounds")
    if abs((model - prior) * sites - (repairs - regressions)) > 0.51:
        raise ValueError("row correct-count identity violated: fields disagree")
    return True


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
        for name in ("prior", "model", "delta_pp", "repairs", "regressions", "sites", "mask_fp", "prior_fp", "model_fp"):
            if previous.get(name) != row.get(name):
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
