"""Secondary sensitivity analyses only. Keep all registered splits unchanged."""
from collections import defaultdict
import csv
from collections import Counter
import math
import json
from pathlib import Path

from data_pipeline.screen_overlap import near
from evaluation.metrics import summary

CACHE = Path("cache")


def informative(seq):
    if not seq:
        return False
    freq = [count/len(seq) for count in Counter(seq).values()]
    return max(freq)<.8 and -sum(x*math.log2(x) for x in freq)>=.8


def collect():
    with open("data/splits/component_manifest.csv") as f:
        entries = list(csv.DictReader(f))
    split = {r["complex_id"]:r["split"] for r in entries}
    groups = {r["complex_id"]:r["component_id"] for r in entries}
    hits = defaultdict(list)
    for line in (CACHE / "aligned.tsv").read_text().splitlines():
        a,b,f,qa,qb = line.split()
        x,y = a.split("__")[0], b.split("__")[0]
        if x in split and y in split and split[x] != split[y] and "__chain_" in b:
            hits[x].append([a,b,float(f),float(qa),float(qb)])
    raw = json.loads((CACHE / "observed_rna.json").read_text())
    unresolved = set(json.loads(Path("results/audit/resolved_rna.json").read_text())["mismatched_or_unparsed"])
    canonical = json.loads((CACHE / "canonical_rna.json").read_text())
    if set(canonical) != {cid for cid in split if split[cid]!="test"}:
        raise ValueError("Incomplete canonical inventory")
    raw.update(canonical)
    train = {seq for cid,seqs in raw.items() if split[cid]=="train" for seq in seqs}
    signatures = {tuple(sorted(raw[cid])) for cid in canonical if split[cid]=="train"}
    exact_composition = []
    informative_match = []
    matches = {}
    for cid,seqs in raw.items():
        if split[cid]=="train":
            continue
        if tuple(sorted(seqs)) in signatures and any(map(informative,seqs)):
            exact_composition.append(cid)
        if any(near(seq,t) for seq in set(seqs) if informative(seq) for t in train if informative(t)):
            informative_match.append(cid)
        for seq in sorted(set(seqs)):
            if seq in train or any(near(seq,t) for t in train):
                matches.setdefault(cid,[]).append(dict(length=len(seq),alphabet=len(set(seq)),exact=seq in train))
    records = json.loads(Path("archive/historical/results/benchmark/TEST_SUMMARY.json").read_text())["records"]
    secondary = {}
    for label, exclude in (("protein_alignment",set(hits)),
                           ("informative_chain_or_protein_match",set(informative_match)|set(hits)),
                           ("any_rna_or_protein_match",set(matches)|set(hits)),
                           ("also_remove_uncertain_lengths",set(matches)|set(hits)|unresolved)):
        filtered = [r for r in records if r["region"]=="interface_5A" and r["complex_id"] not in exclude]
        stats = summary(filtered,groups)
        secondary[label] = dict(excluded_test=sum(split[k]=="test" for k in exclude),
                                summaries={k:v["interface_5A"] for k,v in stats.items()})
    entities = json.loads((CACHE / "rna.json").read_text())
    locations = defaultdict(set)
    for cid in split:
        for seq in entities[cid]:
            locations[seq].add(split[cid])
    return dict(status="Exploratory historical sensitivity. Canonical Train/Val and proxy CIF Test chains including low complexity. Original split preserved.",
                cross_split_entity_sequences=sum(len(v)>1 for v in locations.values()),
                exact_nontrivial_composition=sorted(exact_composition),
                informative_chain_matches=sorted(informative_match),protein_hits=hits, observed_rna_matches_to_train=matches, sensitivity=secondary)


if __name__ == "__main__":
    result = collect()
    print("protein hits",list(result["protein_hits"]))
    for key, data in result["sensitivity"].items():
        print(key, data["excluded_test"], [round(v["delta_pp"],3) for v in data["summaries"].values()])
    Path("results/audit/sensitivity.json").write_text(json.dumps(result, indent=2))

