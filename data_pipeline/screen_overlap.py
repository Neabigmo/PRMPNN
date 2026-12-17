"""Conservative sequence screen. No outcomes or model scores are read."""
from collections import defaultdict
import json
from pathlib import Path

CACHE = Path("cache")


def near(a, b):
    """Myers bit-vector global edit distance, identity >= 80% of longer length."""
    if len(a) > len(b):
        a, b = b, a
    if not a or len(a) * 5 < 4 * len(b):
        return False
    if a == b:
        return True
    eq = defaultdict(int)
    for j, c in enumerate(a):
        eq[c] |= 1 << j
    positive, negative, distance = -1, 0, len(a)
    last = 1 << (len(a) - 1)
    for c in b:
        x = eq[c] | negative
        d = (((x & positive) + positive) ^ positive) | x
        hi = negative | ~(d | positive)
        lo = positive & d
        distance += int(bool(hi & last)) - int(bool(lo & last))
        hi = (hi << 1) | 1
        positive, negative = (lo << 1) | ~(d | hi), hi & d
    return 5 * distance <= len(b)


def screen():
    ids = set(json.loads((CACHE / "external_ids.json").read_text()))
    rna = json.loads((CACHE / "rna.json").read_text())
    reference = {s for k, seqs in rna.items() if k not in ids for s in seqs}
    observed = json.loads((CACHE / "observed_rna.json").read_text())
    reference.update(s for seqs in observed.values() for s in seqs)
    parent = {x:x for x in ids}

    def root(x):
        while parent[x] != x:
            x = parent[x]
        return x

    def link(a, b):
        lo, hi = sorted([root(a), root(b)])
        parent[hi] = lo

    excluded = defaultdict(set)
    queries = {line[1:] for line in (CACHE / "queries.fasta").read_text().splitlines() if line.startswith(">")}
    covered = set()
    for line in (CACHE / "aligned.tsv").read_text().splitlines():
        query, target, *_ = line.split()
        a, b = query.split("__")[0], target.split("__")[0]
        if a not in ids:
            continue
        if query == target:
            covered.add(query)
        if b not in ids:
            excluded[a].add("protein")
        else:
            link(a,b)
    for query in queries - covered:
        excluded[query.split("__")[0]].add("missing_self_hit")
    for cid in sorted(ids):
        if not rna.get(cid) or not any(q.startswith(cid+"__") for q in queries):
            excluded[cid].add("missing_chain")
        for seq in set(rna.get(cid, [])):
            if seq in reference or (not excluded[cid] and any(near(seq, s) for s in reference)):
                excluded[cid].add("RNA")
    for a in sorted(ids):
        if excluded[a]:
            continue
        for b in sorted(ids):
            if b >= a or excluded[b]:
                continue
            if any(near(x,y) for x in rna[a] for y in rna[b]):
                link(a,b)
    contaminated = {root(c) for c in ids if excluded[c]}
    result = {}
    for cid in sorted(ids):
        if not excluded[cid] and root(cid) in contaminated:
            excluded[cid].add("linked_to_exclusion")
        entry = json.loads((CACHE / "external" / (cid+".json")).read_text())
        result[cid] = dict(released=entry["rcsb_accession_info"]["initial_release_date"][:10],
                           exclusions=sorted(excluded[cid]), component=root(cid))
    return result


if __name__ == "__main__":
    rows = screen()
    candidates = [k for k,v in rows.items() if not v["exclusions"]]
    print(len(rows), len(candidates), len({rows[c]["component"] for c in candidates}), candidates)
    out = Path("results/audit/external_candidates.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2))

