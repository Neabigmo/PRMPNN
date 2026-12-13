"""Stage 1: complex records - full-assembly polymer payloads per complex."""
import json
from types import SimpleNamespace
import numpy as np
import torch
from .paths import RECORDS, COMPLEXES, SPLITS_JSON

ATOM_NAMES = ('N','CA','C','O','OP1','OP2','P',"O5'","C5'","C4'","O4'","C3'","O3'","C2'","O2'","C1'")

def index():
    return json.loads((RECORDS/'index.json').read_text())

def record(sid):
    return torch.load(RECORDS/(index()['identities'][sid]+'.pt'), map_location='cpu', weights_only=False)

def split_ids(split):
    return list(map(str, json.loads(SPLITS_JSON.read_text())[split]))

def canonical(sid, split):
    return torch.load(COMPLEXES/split/(sid+'.pt'), map_location='cpu', weights_only=False)

def sample_state(rec):
    s = rec['sample']
    return {'id': s['id'], 'protein': s['protein'], 'rna': s['rna'],
            'p_seq': s['p_seq'].long(), 'r_seq': s['r_seq'].long(), 'metadata': {}}

def atom_records(rec):
    out = {}
    for side in ('protein','rna'):
        d = rec['sample'][side]; c, m = d['coords'], d['atom_mask']
        out[side] = [SimpleNamespace(atoms={ATOM_NAMES[j]: c[i,j].numpy().astype(np.float32)
                     for j in range(16) if bool(m[i,j])}) for i in range(len(c))]
    return out
