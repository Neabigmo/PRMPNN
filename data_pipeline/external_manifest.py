"""Build a separate prospective assessment list without inspecting model performance."""
import json
from collections import defaultdict
from pathlib import Path

from data_pipeline.screen_overlap import near


def finalize():
    cache = Path("cache")
    audit = Path("results/audit")
    qc = json.loads((audit/"external_qc.json").read_text())
    full = json.loads((cache/"rna.json").read_text())
    observed = json.loads((cache/"external_rna.json").read_text())
    candidates = json.loads((audit/"external_candidates.json").read_text())
    reference = {s for cid, seqs in full.items() if cid not in candidates for s in seqs}
    canonical = json.loads((cache/"canonical_rna.json").read_text())
    splits = json.loads(Path("data/splits/splits.json").read_text())
    if set(canonical) != set(splits["train"] + splits["val"]):
        raise ValueError("Incomplete canonical training/validation sequence inventory")
    reference.update(seq for seqs in canonical.values() for seq in seqs)
    groups = {cid:v["component"] for cid,v in qc.items()}
    excluded = defaultdict(set)
    expected = {x[1:] for x in (cache/"external_resolved.fa").read_text().splitlines() if x.startswith(">")}
    for line in (cache/"observed_hits.tsv").read_text().splitlines():
        a,b,*_ = line.split()
        if a == b:
            expected.discard(a)
        x,y = a.split("__")[0], b.split("__")[0]
        if y not in qc:
            excluded[x].add("protein match outside shortlist")
        elif groups[x] != groups[y]:
            raise ValueError("Reconcile newly linked protein components")
    if expected:
        raise ValueError("Unverified resolved protein chains")
    for cid, row in qc.items():
        if row["resolved_rna_match"] or any(near(x,y) for x in observed[cid]+full[cid] for y in reference):
            excluded[cid].add("resolved RNA match")
        if not min(row["interface"]):
            excluded[cid].add("no cross-chain interface")
        for other in qc:
            if groups[cid] == groups[other]:
                continue
            if any(near(x,y) for x in observed[cid] for y in observed[other]+full[other]):
                old, new = max(groups[cid],groups[other]), min(groups[cid],groups[other])
                groups = {c:new if g==old else g for c,g in groups.items()}
    drop = {groups[x] for x in excluded}
    kept = []
    for cid, row in sorted(qc.items()):
        if groups[cid] in drop:
            if not excluded[cid]:
                excluded[cid].add("related to excluded assembly")
        else:
            kept.append(dict(complex_id=cid+"-ASSEMBLY1",component=groups[cid],released=row["released"]))
    (audit/"external_exclusions.json").write_text(json.dumps({k:sorted(v) for k,v in excluded.items()},indent=2))
    path = Path("data/external/manifest.jsonl")
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text("".join(json.dumps(r)+"\n" for r in kept))
    print(len(kept),len({x["component"] for x in kept}),[r["complex_id"] for r in kept])


if __name__ == "__main__":
    finalize()

