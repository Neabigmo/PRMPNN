"""Prepare an independent candidate inventory without loading or scoring models."""
from collections import defaultdict
from pathlib import Path
import io
import json
import sys

from Bio.PDB.MMCIF2Dict import MMCIF2Dict

CACHE = Path("cache")
SPLITS = Path("data/splits")


def polymers(path):
    with path.open(encoding="utf8", errors="replace") as stream:
        block = []
        for line in stream:
            if line.startswith("_entity_poly.") or block:
                if line.startswith("#"):
                    break
                block.append(line)
    data = MMCIF2Dict(io.StringIO("data_ref\nloop_\n" + "".join(block)))
    return zip(data["_entity_poly.type"], data["_entity_poly.pdbx_seq_one_letter_code_can"], strict=True)


def prepare(raw):
    members = json.loads((SPLITS / "splits.json").read_text())
    split = {cid: name for name, ids in members.items() for cid in ids}
    paths = {p.stem: p for p in raw.glob("*/*.cif")}
    references = {cid.split("-")[0] for cid in paths}
    entries = (SPLITS / "protein_chains.fasta").read_text().split(">")[1:]
    with (CACHE / "heldout.fasta").open("w") as handle:
        for entry in entries:
            if split[entry.split("__")[0]] != "train":
                handle.write(">" + entry)
    external = {}
    for item in json.loads((CACHE / "external.json").read_text())["result_set"]:
        cid = item["identifier"]
        entry = json.loads((CACHE / "external" / (cid + ".json")).read_text())
        date = entry["rcsb_accession_info"]["initial_release_date"][:10]
        if cid != entry["rcsb_id"] or not "2026-10-17" < date <= "2026-12-17":
            raise ValueError((cid, date))
        if cid in references:
            continue
        external[cid] = [(p["entity_poly"]["type"], p["entity_poly"]["pdbx_seq_one_letter_code_can"])
                         for p in entry["polymer_entities"]]
    rna = defaultdict(list)
    with (CACHE / "reference.fasta").open("w") as ref, (CACHE / "queries.fasta").open("w") as query:
        ref.write((SPLITS / "protein_chains.fasta").read_text().rstrip() + "\n")
        for cid in sorted(set(split) | set(external)):
            entities = external[cid] if cid in external else polymers(paths[cid])
            for n, (kind, seq) in enumerate(entities):
                seq = "".join(seq.split()).upper()
                if kind == "polypeptide(L)":
                    out = query if cid in external else ref
                    out.write(f">{cid}__entity_{n}\n{seq}\n")
                elif kind == "polyribonucleotide":
                    rna[cid].append(seq)
    (CACHE / "rna.json").write_text(json.dumps(rna))
    (CACHE / "external_ids.json").write_text(json.dumps(sorted(external)))
    print(len(external), len(split), len(rna), "missing RNA", len((set(split) | set(external)) - rna.keys()))


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))

