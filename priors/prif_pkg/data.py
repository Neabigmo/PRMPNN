"""Read existing splits; parse structures without filtering/repartitioning."""
from __future__ import annotations
import csv
import gzip
import json
from pathlib import Path
import numpy as np
import torch
import gemmi
from scipy.spatial import cKDTree
from .schema import AA, RNA, ATOMS, ATOM_INDEX, Backbone, Complex, encode_sequence
from .runtime import file_sha256, digest, safe_load

AA3 = dict(zip(('ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL').split(),
               'ARNDCQEGHILKMFPSTWYV'))
MODIFIED = {
    'MSE':'M','SEC':'C','PYL':'K','HID':'H','HIE':'H','HIP':'H','LLP':'K',
    'ADE':'A','CYT':'C','GUA':'G','URA':'U','URI':'U','PSU':'U','5MC':'C',
    '1MA':'A','2MG':'G','M2G':'G','7MG':'G','M7G':'G',
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def resolve_path(value: str, base: Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (base/path).resolve()


def load_existing_dataset(
    records_path: str | Path, splits_path: str | Path, raw_root=None,
    chain_id_namespace: str = 'auth_asym_id', required_splits=None,
):
    if chain_id_namespace not in ('auth_asym_id', 'label_asym_id'):
        raise ValueError('chain_id_namespace must be auth_asym_id or label_asym_id')
    records_path, splits_path = Path(records_path).resolve(),Path(splits_path).resolve()
    if records_path.suffix == '.csv':
        with records_path.open(encoding='utf-8-sig', newline='') as f:
            rows = list(csv.DictReader(f))
        records = {}
        for row in rows:
            key = row.get('id',row.get('pdb_id'))
            if not key or key in records:
                raise ValueError('CSV record IDs missing or duplicated')
            records[key] = row
    elif records_path.suffix == '.jsonl':
        rows = [json.loads(line) for line in records_path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
        records = {row['id']:row for row in rows}
        if len(records)!=len(rows):
            raise ValueError('Duplicate IDs in JSONL manifest')
    else:
        raw = read_json(records_path)
        if isinstance(raw,list):
            records = {str(row.get('id',row.get('pdb_id'))):row for row in raw}
            if len(records)!=len(raw):
                raise ValueError('Duplicate manifest IDs')
        else:
            records = raw.get('records',raw)
    raw_splits = read_json(splits_path)
    raw_splits = raw_splits.get('splits',raw_splits)
    splits = {}
    seen = set()
    for key in ('train','val','test'):
        values = raw_splits.get(key,raw_splits.get('validation') if key=='val' else None)
        if not isinstance(values,list) or any(not isinstance(v,str) for v in values):
            raise ValueError(f'Existing split {key} must be a JSON list of string IDs')
        if len(values)!=len(set(values)) or seen.intersection(values):
            raise ValueError(f'Duplicate ID or split overlap in {key}; input will NOT be changed')
        missing = set(values)-set(records)
        if missing:
            raise ValueError(f'Split IDs absent from manifest: {sorted(missing)[:10]}')
        splits[key] = list(values)
        seen.update(values)
    if required_splits is None:
        required_splits = ('train','val','test')
    required_splits = tuple(required_splits)
    if not required_splits or any(name not in splits for name in required_splits):
        raise ValueError('required_splits must name one or more existing splits')
    required_ids = {key for name in required_splits for key in splits[name]}
    # Distinct IDs pointing to one raw record are a likely leakage bug. Report/fail,
    # never move samples. Biological homology requires the user's upstream audit.
    # Only explicitly requested splits are resolved, so train/val preparation does
    # not require opening or even possessing test structures.
    paths, normalized = {},{}
    base = Path(raw_root).resolve() if raw_root else records_path.parent
    for key in required_ids:
        rec = dict(records[key])
        raw_path = rec.get('tensor_path',rec.get('file_path',''))
        if raw_path:
            p = Path(str(raw_path)).expanduser()
            if not p.is_file():
                text = str(raw_path).replace('\\','/')
                rel = text.split('/raw_cif/',1)[-1] if '/raw_cif/' in text else text
                p = resolve_path(rel,base)
        else:
            assembly = str(rec.get('assembly_id',key))
            p = base/(assembly if assembly.endswith(('.cif','.cif.gz','.pdb','.pt')) else assembly+'.cif')
        if not p.is_file():
            raise FileNotFoundError(f'{key}: input not found: {p}')
        rec['resolved_path'] = str(p.resolve())
        rec['id'] = key
        rec.setdefault('chain_id_namespace', chain_id_namespace)
        for field in ('protein_chains','rna_chains'):
            val = rec.get(field,[])
            if isinstance(val,str):
                val = json.loads(val) if val.strip().startswith('[') else [v.strip() for v in val.split(',') if v.strip()]
            rec[field] = val
        # Multiple chain selections from one structure are legal within a split.
        selection = (rec['resolved_path'],tuple(rec['protein_chains']),tuple(rec['rna_chains']))
        owner = next(s for s,ids in splits.items() if key in ids)
        if selection in paths and paths[selection][0] != owner:
            raise ValueError(f'Identical structure/chain selection crosses splits: {paths[selection][1]} and {key}')
        paths[selection] = (owner,key)
        normalized[key] = rec
    fingerprint = digest({'records_sha256':file_sha256(records_path),'splits_sha256':file_sha256(splits_path)})
    return normalized,splits,fingerprint


def _read_structure(path: Path):
    if path.suffix == '.gz':
        with gzip.open(path,'rt') as f:
            text = f.read()
        if path.name.endswith('.cif.gz'):
            return gemmi.make_structure_from_block(gemmi.cif.read_string(text).sole_block())
        return gemmi.read_pdb_string(text)
    return gemmi.read_structure(str(path))


def parse_record(record: dict) -> Complex:
    path = Path(record['resolved_path'])
    if path.suffix == '.pt':
        complex_ = Complex.from_state(safe_load(path))
        if complex_.id != record['id']:
            raise ValueError('Tensor sample ID differs from manifest ID')
        return complex_
    structure = _read_structure(path)
    if len(structure) < 1:
        raise ValueError(f'Empty structure: {path}')
    model_index = int(record.get('model_index',0))
    if not 0 <= model_index < len(structure):
        raise ValueError('Requested model_index is absent')
    model = structure[model_index]
    # File must already contain the chosen biological assembly; no guessed
    # assembly expansion is performed here.
    custom_map = {**MODIFIED,**record.get('residue_mapping',{})}
    requested_p = record.get('protein_chains',[])
    requested_r = record.get('rna_chains',[])
    auth_chains = {ch.name: ch for ch in model}
    if len(auth_chains) != len(model):
        raise ValueError('Duplicate auth chain IDs in model; supply a normalized assembly with unique IDs')
    namespace = record.get('chain_id_namespace', 'auth_asym_id')
    if namespace == 'label_asym_id':
        chain_lookup = {}
        for chain in model:
            for subchain in chain.subchains():
                label = subchain.subchain_id()
                if label in chain_lookup and chain_lookup[label] is not chain:
                    raise ValueError(f'Duplicate label_asym_id {label!r} in model')
                chain_lookup[label] = chain
    elif namespace == 'auth_asym_id':
        chain_lookup = auth_chains
    else:
        raise ValueError(f'Unsupported chain_id_namespace: {namespace!r}')
    for cid in requested_p+requested_r:
        if cid not in chain_lookup:
            raise ValueError(f'Requested chain {cid!r} absent in {record["id"]}; no fallback selection')
    maps, mods = {},[]
    molecule_data = {}
    for kind,requested,alphabet in [('protein',requested_p,AA),('rna',requested_r,RNA)]:
        selected = [(cid,chain_lookup[cid]) for cid in requested] if requested else [
            (chain.name, chain) for chain in model
        ]
        coords, masks, tokens, indices, labels, mapping, heavy, heavy_groups = [],[],[],[],[],[],[],[]
        chain_counter = 0
        global_offset = 0
        for selected_chain_id, chain in selected:
            retained = []
            for residue in chain:
                name = residue.name.strip().upper()
                # Polymer identity is determined by residue name AND atom layout;
                # waters/ligands are not promoted to nucleotides by one-letter names.
                atom_names = {a.name.replace('*',"'") for a in residue}
                is_p = name in AA3 or (name in custom_map and 'CA' in atom_names)
                is_r = (name in RNA or (name in custom_map and "C1'" in atom_names)) and 'CA' not in atom_names
                if not (is_p if kind=='protein' else is_r):
                    if requested and residue.entity_type == gemmi.EntityType.Polymer:
                        raise ValueError(f'Unmapped polymer residue {selected_chain_id}:{residue.seqid} {name}')
                    continue
                letter = AA3.get(name,custom_map.get(name,name)) if kind=='protein' else custom_map.get(name,name)
                if letter not in alphabet:
                    raise ValueError(f'Cannot map {name} to {kind} alphabet')
                retained.append((residue,letter,name))
            if not retained:
                if requested:
                    raise ValueError(f'Requested {kind} chain {selected_chain_id} has no supported residues')
                continue
            last_num, insertion_offset = None,0
            for residue,letter,name in retained:
                row = torch.zeros(len(ATOMS),3)
                mask = torch.zeros(len(ATOMS),dtype=torch.bool)
                # Choose ONE residue alternate conformer using summed occupancy.
                # Blank atoms are common to all conformers. Per-atom occupancy then
                # resolves duplicate records; do not mix alternate A/B conformers.
                alternates = {}
                for atom in residue:
                    alt = atom.altloc
                    if alt not in ('\x00',' ',''):
                        alternates[alt] = alternates.get(alt,0.)+float(atom.occ)
                alt = sorted(alternates,key=lambda a:(-alternates[a],a))[0] if alternates else None
                chosen = {}
                for atom in residue:
                    if atom.altloc not in ('\x00',' ','',alt) or atom.occ <= 0:
                        continue
                    aname = atom.name.replace('*',"'")
                    if aname not in chosen or atom.occ > chosen[aname].occ:
                        chosen[aname] = atom
                residue_heavy, residue_heavy_groups = [],[]
                for aname,atom in chosen.items():
                    xyz = [atom.pos.x,atom.pos.y,atom.pos.z]
                    if not np.isfinite(xyz).all():
                        raise ValueError('Nonfinite coordinates in observed structure')
                    if atom.element.name not in ('H','D'):
                        residue_heavy.append(xyz)
                        if kind == 'rna':
                            if aname in ('P','OP1','OP2','OP3'):
                                residue_heavy_groups.append(0)  # phosphate
                            elif "'" in aname:
                                residue_heavy_groups.append(1)  # ribose
                            else:
                                residue_heavy_groups.append(2)  # base-associated
                    if aname in ATOM_INDEX:
                        row[ATOM_INDEX[aname]] = torch.tensor(xyz)
                        mask[ATOM_INDEX[aname]] = True
                number = int(residue.seqid.num)
                if last_num is not None and number == last_num:
                    insertion_offset += 1
                # Preserve gaps while distinguishing inserted residues.
                idx = int(residue.label_seq) if residue.label_seq is not None else number+insertion_offset
                indices.append(global_offset+idx)
                last_num = number
                coords.append(row)
                masks.append(mask)
                tokens.append(letter)
                labels.append(chain_counter)
                mapping.append({'index':len(tokens)-1,'chain':selected_chain_id,'auth_seq_id':number,
                                'insertion_code':residue.seqid.icode.strip(),'resname':name,'canonical':letter})
                heavy.append(np.asarray(residue_heavy,dtype=np.float64).reshape(-1,3))
                heavy_groups.append(np.asarray(residue_heavy_groups,dtype=np.int64))
                if name not in (AA3 if kind=='protein' else RNA):
                    mods.append(mapping[-1])
            chain_counter += 1
            global_offset = max(indices)+100
        if not coords:
            raise ValueError(f'{record["id"]}: no {kind} chain')
        backbone = Backbone(torch.stack(coords),torch.stack(masks),torch.tensor(indices),torch.tensor(labels),kind).validate()
        molecule_data[kind] = (backbone,encode_sequence(''.join(tokens),alphabet),heavy,heavy_groups)
        maps[kind] = mapping
    p,ps,ph,_ = molecule_data['protein']
    r,rs,rh,rhg = molecule_data['rna']
    # Gold contact labels are EVALUATION ONLY; never used to create input edges.
    rp = np.concatenate([np.full(len(a),i,dtype=int) for i,a in enumerate(ph)])
    rr = np.concatenate([np.full(len(a),j,dtype=int) for j,a in enumerate(rh)])
    pa,ra = np.concatenate(ph),np.concatenate(rh)
    rag = np.concatenate(rhg)
    contact_p,contact_r,contact_pairs = set(),set(),set()
    # Auxiliary labels are evaluation/training targets only.  For each residue
    # pair choose the RNA atom group of its closest heavy-atom contact.
    contact_best = {}
    if len(pa) and len(ra):
        neighbors = cKDTree(pa).query_ball_tree(cKDTree(ra),float(record.get('gold_contact_cutoff',5.0)))
        for ai, js in enumerate(neighbors):
            if js:
                contact_p.add(int(rp[ai]))
                for j in js:
                    contact_r.add(int(rr[j]))
                    pair=(int(rp[ai]),int(rr[j]))
                    contact_pairs.add(pair)
                    distance=float(np.linalg.norm(pa[ai]-ra[j]))
                    candidate=(distance,int(rag[j]))
                    if pair not in contact_best or candidate < contact_best[pair]:
                        contact_best[pair]=candidate
    ordered_pairs=sorted(contact_pairs)
    metadata = {'source':str(path),'source_sha256':file_sha256(path), 'residue_map':maps,
                'mapped_modifications':mods,'model_index':model_index,
                'gold_interface_p':sorted(contact_p),'gold_interface_r':sorted(contact_r),
                'gold_contact_pairs':[list(pair) for pair in ordered_pairs],
                'gold_contact_types':[contact_best[pair][1] for pair in ordered_pairs],
                'gold_contact_type_names':['phosphate','ribose','base_associated'],
                'gold_contact_cutoff':float(record.get('gold_contact_cutoff',5.0)),
                'group':str(record.get('group',record.get('family','unassigned'))),
                'biological_assembly_policy':'use supplied coordinates unchanged'}
    return Complex(record['id'],p,r,ps,rs,metadata).validate()
