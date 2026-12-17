"""Recompute historical summaries without running any model or modifying raw results."""
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from evaluation.metrics import cluster_ci, summary, unique_predictions

REGION = "interface_5A"


def holm(p):
    adjusted = {}
    largest = 0.0
    for i, name in enumerate(sorted(p, key=p.get)):
        largest = max(largest, (len(p) - i) * p[name])
        adjusted[name] = min(1., largest)
    return adjusted


def cluster_sign_test(means, groups, draws=50000):
    """Two-sided paired randomization under cluster-wise sign symmetry."""
    sums = defaultdict(float)
    for cid, value in sorted(means.items()):
        sums[groups[cid]] += value
    x = np.asarray(list(sums.values()))
    rng = np.random.default_rng(20261111)
    tail = 0
    for start in range(0, draws, 1000):
        signs = 2 * rng.integers(0, 2, (min(1000, draws-start), len(x))) - 1
        tail += np.count_nonzero(abs(signs @ x) >= abs(x.sum()) - 1e-10)
    return (1 + tail) / (1 + draws)


def paired(rows):
    out = defaultdict(dict)
    for r in rows:
        if r["region"] != REGION:
            continue
        key = (r["complex_id"], r["seed"])
        group = out[r["condition"]]
        if key in group:
            raise ValueError("Repeated row")
        group[key] = r
    return out


def main_statistics(rows, groups):
    stats = summary(rows, groups)
    conditions = paired(rows)
    if len(conditions) != 12:
        raise ValueError("Missing main condition")
    p = {}
    for name, values in conditions.items():
        per_id = defaultdict(list)
        for (cid, seed), row in values.items():
            per_id[cid].append(row["delta_pp"])
        expected = {20261190,20261191,20261192} if name.startswith("interface_region|joint|joint_random/") else {20261190}
        if set(seed for _,seed in values) != expected or any(len(v) != len(expected) for v in per_id.values()):
            raise ValueError(name)
        p[name] = cluster_sign_test({k: np.mean(v) for k,v in per_id.items()}, groups)
    for name, adjusted in holm(p).items():
        stats[name][REGION].update(p_cluster=p[name], p_holm=adjusted)
    return stats, conditions


def audit(root):
    splits = root / "data/splits"
    with (splits / "component_manifest.csv").open() as stream:
        membership = list(csv.DictReader(stream))
    groups, by_id, owners, pdb = {}, {}, {}, defaultdict(set)
    for r in membership:
        c, g, s = r["complex_id"], r["component_id"], r["split"]
        if c in by_id or owners.setdefault(g, s) != s:
            raise ValueError("Overlapping components or IDs")
        by_id[c] = s
        pdb[c.split("-")[0]].add(s)
        if s == "test":
            groups[c] = g
    details = {}
    for s, ids in json.loads((splits / "splits.json").read_text()).items():
        lines = [json.loads(line)["complex_id"] for line in (splits / f"{s}.jsonl").read_text().splitlines()]
        if sorted(lines) != sorted(ids) or sorted(ids) != sorted(c for c in by_id if by_id[c] == s):
            raise ValueError(s)
        details[s] = [len(ids), list(owners.values()).count(s)]
    clusters, seqs = defaultdict(set), defaultdict(set)
    for line in (splits / "protein_mmseqs_cluster.tsv").read_text().splitlines():
        rep, member = line.split()
        clusters[rep].add(by_id[member.split("__")[0]])
    for entry in (splits / "protein_chains.fasta").read_text().split(">")[1:]:
        header, *seq = entry.splitlines()
        seqs["".join(seq)].add(by_id[header.split("__")[0]])
    overlaps = {k: sum(len(v) > 1 for v in table.values())
                for k, table in dict(pdb=pdb, protein_clusters=clusters, protein_sequences=seqs).items()}

    def read(path):
        data = json.loads((root / "results" / path).read_text())
        if data["split"] != "test" or any(r["complex_id"] not in groups for r in data["records"]):
            raise ValueError(path)
        return data["records"]

    raw = read("benchmark/TEST_SUMMARY.json")
    rows = unique_predictions(raw)
    stats, conditions = main_statistics(rows, groups)
    ablation = paired(read("experiments/ablation_study.json"))
    effects = {}
    for name, vals in ablation.items():
        side = name.split("/")[-1]
        full = ablation["full_prmpnn/" + side]
        main = conditions["interface_region|joint|joint_random/" + side]
        if full.keys() != vals.keys() or any(full[k]["delta_pp"] != main[k]["delta_pp"] for k in full):
            raise ValueError(name)
        if any(vals[k]["sites"] != full[k]["sites"] or vals[k]["prior"] != full[k]["prior"] for k in vals):
            raise ValueError("Incomparable ablation")
        delta = {k[0]: full[k]["delta_pp"] - vals[k]["delta_pp"] for k in full}
        if len(delta) != len(full):
            raise ValueError("Expected one ablation draw per complex")
        effects[name] = cluster_ci(delta, groups)
    hybrid = read("experiments/alternating_hybrid.json")
    replacements = []
    for r in hybrid:
        if r["condition"].startswith("prmpnn/"):
            name = "interface_region|joint|alternating/" + r["condition"].split("/")[-1]
            current = conditions[name][r["complex_id"], r["seed"]]
            if any(current[k] != r[k] for k in ("prior", "sites")):
                raise ValueError("Hybrid baseline mismatch")
            replacements.append(dict(current, condition=r["condition"]))
    if len(replacements) != sum(len(v) for k,v in conditions.items() if "|alternating/" in k):
        raise ValueError("Incomplete hybrid matching")
    return dict(status="HISTORICAL AUDIT ONLY; no retraining or new predictions", splits=details,
                cross_split=overlaps, raw=len(raw), unique=len(rows), main=stats,
                full_minus_ablation=effects, hybrid_prmpnn_only=summary(replacements, groups))


if __name__ == "__main__":
    output = Path("results/audit/historical.json")
    output.parent.mkdir(exist_ok=True)
    report = audit(Path.cwd())
    output.write_text(json.dumps(report, indent=2, allow_nan=False))
    print(report["splits"], report["cross_split"], report["raw"], report["unique"])
    for k,v in report["main"].items():
        print(k, round(v[REGION]["delta_pp"], 3), round(v[REGION]["p_holm"], 5))

