"""Materialize candidate assemblies separately from all train, validation and benchmark data."""
from collections import defaultdict
import gzip
import json
from pathlib import Path

from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.SeqUtils import seq1
import numpy as np
from scipy.spatial import cKDTree
import torch

from data_pipeline.fairness_audit import assert_backbone_only
from data_pipeline.screen_overlap import near
from data_pipeline.structures import from_payload
from data_pipeline.tasks import task_for
from prmpnn.chemistry import PROTEIN_ALPHABET, RNA_ALPHABET, RNA_SAFE_NAMES

NAMES = ("N","CA","C","O","OP1","OP2","P","O5'","C5'","C4'","O4'","C3'","O3'","C2'","O2'","C1'")


def read_atoms(stream):
    data = MMCIF2Dict(stream)
    columns = ("pdbx_PDB_model_num", "label_asym_id", "label_seq_id", "label_comp_id",
               "type_symbol", "label_atom_id", "label_alt_id", "occupancy", "Cartn_x", "Cartn_y", "Cartn_z")
    sides = {"protein":{}, "rna":{}}
    for model, chain, pos, aa, elem, atom, alt, occ, x,y,z in zip(
            *(data["_atom_site."+k] for k in columns), strict=True):
        if model != "1" or pos in {".","?"} or elem in {"H","D"} or float(occ) <= 0:
            continue
        if aa in RNA_ALPHABET and len(aa)==1:
            kind, letter = "rna", aa
        elif len(aa)==3 and seq1(aa) in PROTEIN_ALPHABET:
            kind, letter = "protein", seq1(aa)
        else:
            continue
        atoms = sides[kind].setdefault((chain, int(pos), letter), {})
        if alt in {".","A","1"}:
            atoms.setdefault(atom,(float(x),float(y),float(z)))
    return sides


def payload(cid, sides, *, training_atoms=False):
    sample = {"id":cid}
    atoms, clouds, indices, seqs = {}, {}, {}, {}
    for kind, residues in sides.items():
        vocab = PROTEIN_ALPHABET if kind=="protein" else RNA_ALPHABET
        chains = {}
        seq = defaultdict(str)
        rows, xyz, index = [], [], []
        for (chain, pos, letter), lookup in residues.items():
            if not lookup:
                continue
            chain_id = chains.setdefault(chain,len(chains))
            token = vocab.index(letter)
            coords = np.zeros((16,3),dtype=np.float32)
            mask = np.zeros(16,dtype=bool)
            for i in (range(4) if kind=="protein" else range(4,16)):
                if NAMES[i] in lookup:
                    coords[i], mask[i] = lookup[NAMES[i]], True
            rows.append((coords, mask, chain_id, len(seq[chain]), token))
            seq[chain] += letter
            xyz.extend(lookup.values())
            index.extend([len(rows)-1]*len(lookup))
        if not rows:
            raise ValueError(f"Missing {kind}: {cid}")
        coords, mask, labels, pos, tokens = [torch.from_numpy(np.asarray(col)) for col in zip(*rows)]
        sample[kind] = dict(coords=coords,atom_mask=mask,chain_labels=labels,residue_idx=pos)
        sample[kind[0]+"_seq"] = tokens
        clouds[kind], indices[kind] = np.asarray(xyz), np.asarray(index)
        seqs[kind] = list(seq.values())
        atoms[kind] = [dict(names=list(d),xyz=list(d.values())) for d in residues.values() if d]
    labels = {}
    for kind, other in (("protein","rna"),("rna","protein")):
        dist = cKDTree(clouds[other]).query(clouds[kind])[0]
        contact = torch.zeros(len(atoms[kind]), dtype=torch.bool)
        contact[indices[kind][dist <= 5.0]] = True
        labels[kind+"_interface"] = contact
        if kind == "rna":
            base = np.array([name not in RNA_SAFE_NAMES and name != "OP3"
                             for residue in atoms[kind] for name in residue["names"]])
            readout = torch.zeros_like(contact)
            readout[indices[kind][base & (dist <= 4.)]] = True
            labels["base_readout_4A"] = readout
    result = dict(complete=True,sample=sample,labels=labels)
    if training_atoms:
        result["atoms"] = atoms
    return result, seqs


def main():
    audit = Path("results/audit")
    cache = Path("cache")
    candidates = json.loads((audit/"external_candidates.json").read_text())
    output = cache/"external_inputs"
    output.mkdir(exist_ok=True)
    ref = {s for ss in json.loads((cache/"observed_rna.json").read_text()).values() for s in ss}
    report = {}
    observed = {}
    with (cache/"external_resolved.fa").open("w") as fasta:
        for cid, meta in candidates.items():
            if meta["exclusions"]:
                continue
            with gzip.open(cache/"assemblies"/(cid+"-assembly1.cif.gz"), "rt") as stream:
                data, seqs = payload(cid+"-ASSEMBLY1", read_atoms(stream))
            observed[cid] = seqs["rna"]
            structure = from_payload(data)
            assert_backbone_only(structure)
            for i,seq in enumerate(seqs["protein"]):
                fasta.write(f">{cid}__observed_{i}\n{seq}\n")
            task = task_for(structure,"interface_region","joint","alternating",0)
            sizes = [int(x.sum()) for x in structure.interface]
            matched = any(near(x,y) for x in seqs["rna"] for y in ref)
            designed = [int((x & y).sum()) for x,y in zip(task.design,structure.interface)] if task else [0,0]
            report[cid] = dict(component=meta["component"],released=meta["released"],
                lengths=[structure.protein.n,structure.rna.n], interface=sizes, designed_interface=designed,
                resolved_rna_match=matched)
            torch.save(data,output/(cid+"-ASSEMBLY1.pt"))
    (cache/"external_rna.json").write_text(json.dumps(observed))
    (audit/"external_qc.json").write_text(json.dumps(report,indent=2))
    print(len(report), "materialized candidates",sum(v["resolved_rna_match"] for v in report.values()), "RNA matches")


if __name__ == "__main__":
    main()

