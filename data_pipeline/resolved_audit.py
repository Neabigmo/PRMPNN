"""Check resolved canonical RNA chains against the published split mask lengths."""
from collections import defaultdict
from pathlib import Path
import ast
import csv
import gzip
import json
import sys


def chains(path):
    residues = defaultdict(dict)
    cols = {}
    with path.open("rb") as stream:
        for line in stream:
            if line.startswith(b"_atom_site."):
                cols[line.split()[0].split(b".")[1]] = len(cols)
            if not line.startswith((b"ATOM ", b"HETATM ")):
                continue
            parts = line.split()
            if len(parts) != len(cols):
                raise ValueError((path.name, len(parts), len(cols)))
            if parts[cols[b"pdbx_PDB_model_num"]] != b"1":
                break
            nm = parts[cols[b"label_comp_id"]]
            if nm not in (b"A", b"C", b"G", b"U"):
                continue
            pos = parts[cols[b"label_seq_id"]]
            if pos in (b".", b"?"):
                continue
            chain = parts[cols[b"label_asym_id"]]
            residues[chain].setdefault(pos, nm)
    return [b"".join(v.values()).decode() for v in residues.values()]


def audit(raw):
    files = {p.stem:p for p in raw.glob("*/*.cif")}
    with gzip.open("data/splits/interface_manifest.csv.gz","rt") as f:
        masks = {r["complex_id"]:ast.literal_eval(r["rna_interface_mask"]) for r in csv.DictReader(f)}
    membership = json.loads(Path("data/splits/splits.json").read_text())
    apparent = defaultdict(lambda:defaultdict(list))
    unresolved = []
    observed = {}
    for split, ids in membership.items():
        for cid in ids:
            try:
                seqs = chains(files[cid])
            except (ValueError, KeyError, IndexError):
                unresolved.append(cid)
                continue
            observed[cid] = seqs
            if sum(map(len, seqs)) != len(masks[cid]):
                unresolved.append(cid)
                continue
            for seq in set(seqs):
                apparent[seq][split].append(cid)
    Path("cache/observed_rna.json").write_text(json.dumps(observed))
    duplicates = [dict(length=len(s), alphabet=len(set(s)), members=d)
                  for s,d in apparent.items() if len(d)>1]
    print(len(observed), len(unresolved), len(duplicates))
    Path("results/audit/resolved_rna.json").write_text(json.dumps(
        dict(status="CIF proxy only, chain membership not verified against training tensors",
             mismatched_or_unparsed=unresolved, overlaps=duplicates),indent=2))


if __name__ == "__main__":
    audit(Path(sys.argv[1]))

