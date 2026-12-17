"""Compare canonical train/validation inputs to the independent scoring masks."""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree
import torch

from .fairness_audit import assert_backbone_only
from .splits import SplitManifests
from .structures import from_payload
from prmpnn.chemistry import PROTEIN_ALPHABET, RNA_ALPHABET, RNA_SAFE_NAMES


def heavy_mask(residues):
    return np.array([not name.lstrip("0123456789").upper().startswith(("H","D"))
                     for r in residues for name in r["names"]],dtype=bool)


def cloud(residues):
    xyz = np.concatenate([np.asarray(r["xyz"]).reshape(-1,3) for r in residues])
    index = np.repeat(np.arange(len(residues)), [len(r["xyz"]) for r in residues])
    return xyz, index


def audit(source):
    manifests = SplitManifests(".")
    reference = defaultdict(list)
    for record in Path("data/splits/protein_chains.fasta").read_text().split(">")[1:]:
        header, *seq = record.splitlines()
        reference[header.split("__")[0]].append("".join(seq))
    output, rna = {}, {}
    readout = json.loads(Path("data/splits/val_base_readout_4A.json").read_text())
    for split in ("train","val"):
        issues = defaultdict(list)
        labels = manifests.interface_labels(split)
        ids = manifests.rows(split)
        for i,cid in enumerate(ids):
            d = torch.load(source/split/(cid+".pt"),map_location="cpu",weights_only=False)
            s = from_payload(d)
            assert_backbone_only(s)
            if not d["complete"] or cid != s.id:
                raise ValueError(cid)
            for j,(kind,pol,vocab) in enumerate((("protein",s.protein,PROTEIN_ALPHABET),("rna",s.rna,RNA_ALPHABET))):
                pol.validate()
                tokens = s.targets[j]
                seqs = ["".join(vocab[t] for t in tokens[pol.chain_labels==k].tolist()) for k in pol.chain_labels.unique()]
                if kind=="rna":
                    rna[cid] = seqs
                elif sorted(x for x in seqs if len(x)>=20)!=sorted(reference[cid]):
                    issues["protein_sequence"].append(cid)
                if len(tokens)!=len(d["atoms"][kind]) or len(tokens)!=pol.n:
                    raise ValueError(cid)
                if not torch.equal(s.interface[j],labels[cid][0][j]):
                    issues[kind+"_stored_mask_differs"].append(cid)
            px,pi = cloud(d["atoms"]["protein"])
            rx,ri = cloud(d["atoms"]["rna"])
            ph = heavy_mask(d["atoms"]["protein"])
            rh = heavy_mask(d["atoms"]["rna"])
            tree = cKDTree(px)
            dp = cKDTree(rx).query(px)[0]
            dr = tree.query(rx)[0]
            hp = cKDTree(rx[rh]).query(px[ph])[0] if not (ph.all() and rh.all()) else dp
            hr = cKDTree(px[ph]).query(rx[rh])[0] if not (ph.all() and rh.all()) else dr
            for j,(idx,dist,kind) in enumerate(((pi,dp,"protein"),(ri,dr,"rna"))):
                mask = torch.zeros(len(s.targets[j]),dtype=torch.bool)
                mask[idx[dist<=5.0]]=True
                if not torch.equal(mask,labels[cid][0][j]):
                    issues[kind+"_all_atoms_5A"].append(cid)
                idx_h, dist_h = (pi[ph],hp) if j==0 else (ri[rh],hr)
                heavy = torch.zeros_like(mask)
                heavy[idx_h[dist_h<=5.0]]=True
                if not torch.equal(heavy,labels[cid][0][j]):
                    issues[kind+"_heavy_5A"].append(cid)
            if split=="val":
                names = [n for r in d["atoms"]["rna"] for n in r["names"]]
                base = np.array([n not in RNA_SAFE_NAMES and n!="OP3" for n in names])
                mask = torch.zeros(s.rna.n,dtype=torch.bool)
                mask[ri[base & (dr<=4.)]]=True
                if mask.tolist()!=readout[cid]:
                    issues["base_4A"].append(cid)
                heavy = torch.zeros_like(mask)
                heavy[ri[rh][base[rh] & (hr<=4.)]]=True
                if heavy.tolist()!=readout[cid]:
                    issues["base_heavy_4A"].append(cid)
            if (i+1)%100==0:
                print(split,i+1,flush=True)
        output[split] = dict(n=len(ids),counts={k:len(v) for k,v in issues.items()},ids=issues)
        print(split,output[split]["counts"],flush=True)
        Path("results/audit/canonical.json").write_text(json.dumps(output,indent=2))
        Path("cache/canonical_rna.json").write_text(json.dumps(rna))


if __name__ == "__main__":
    audit(Path(sys.argv[1]))

