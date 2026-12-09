from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from scipy.spatial import cKDTree

from .data import load_payload
from .registry import active_baselines, deprecated_baselines
from .tasks import make_design_masks, stable_seed


def audit_split_membership(splits: dict[str, list[str]]) -> dict:
    required = {"train", "val", "test"}
    if set(splits) != required:
        raise ValueError(f"split manifest must contain exactly {sorted(required)}")
    membership: dict[str, list[str]] = defaultdict(list)
    for split in sorted(splits):
        for complex_id in map(str, splits[split]):
            membership[complex_id].append(split)
    duplicates = {k: sorted(v) for k, v in membership.items() if len(v) > 1}
    return {"counts": {k: len(splits[k]) for k in ("train", "val", "test")},
            "cross_split_duplicates": duplicates,
            "unique_complexes": len(membership)}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_values(values: Iterable[str]) -> str:
    return hashlib.sha256(("\n".join(sorted(map(str, values))) + "\n").encode()).hexdigest()


def _tensor_hash(value: torch.Tensor) -> str:
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _atom_points(records: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    points, owners = [], []
    for owner, atoms in enumerate(records):
        if "names" in atoms and "xyz" in atoms:
            iterator = zip(atoms["names"], atoms["xyz"])
        else:
            iterator = atoms.items()
        for name, coordinate in iterator:
            if str(name).upper().startswith("H"):
                continue
            array = np.asarray(coordinate, dtype=np.float32)
            if array.shape == (3,) and np.isfinite(array).all():
                points.append(array); owners.append(owner)
    if not points:
        return np.zeros((0, 3), dtype=np.float32), np.zeros(0, dtype=np.int64)
    return np.stack(points), np.asarray(owners, dtype=np.int64)


def _altloc_sort_key(altloc: str, occupancy: float) -> tuple[int, float, str]:
    """Reproduce the canonical builder's primary-conformer preference."""
    priority = 0 if altloc in ("", "\x00") else (1 if altloc == "A" else 2)
    return priority, -occupancy, altloc


def _full_atom_records_from_pdb(path: Path, payload: dict) -> tuple[list[dict], list[dict]]:
    import gemmi

    structure = gemmi.read_structure(str(path))
    if len(structure) < 1:
        raise ValueError(f"PDB has no model: {path}")
    structure.setup_entities()
    candidates: dict[str, list[tuple[str, list[dict]]]] = {"protein": [], "rna": []}
    for chain in structure[0]:
        # get_polymer() excludes nucleotide-like ligands (for example GTP)
        # that happen to contain a complete sugar but are not sequence tokens.
        protein_records, rna_records = [], []
        for residue in chain.get_polymer():
            selected: dict[str, tuple[int, float, str, np.ndarray]] = {}
            for atom in residue:
                name = atom.name.strip().replace("*", "'")
                if atom.element.name.upper() == "H":
                    continue
                altloc = str(atom.altloc).strip()
                candidate = (*_altloc_sort_key(altloc, float(atom.occ)),
                             np.asarray([atom.pos.x, atom.pos.y, atom.pos.z], dtype=np.float32))
                previous = selected.get(name)
                if previous is None or candidate[:3] < previous[:3]:
                    selected[name] = candidate
            names = set(selected)
            record = {name: value[3] for name, value in selected.items()}
            if {"N", "CA", "C", "O"}.issubset(names):
                protein_records.append(record)
            elif {"C1'", "C4'"}.issubset(names) and ("P" in names or "O4'" in names):
                rna_records.append(record)
        if protein_records and not rna_records:
            candidates["protein"].append((chain.name, protein_records))
        elif rna_records and not protein_records:
            candidates["rna"].append((chain.name, rna_records))

    mapped: dict[str, list[dict]] = {}
    for side, anchor_name, anchor_index in (("protein", "CA", 1), ("rna", "C1'", 15)):
        raw = payload["sample"][side]
        labels = raw["chain_labels"]
        output: list[dict | None] = [None] * len(labels)
        used: set[str] = set()
        for label in torch.unique(labels, sorted=True).tolist():
            target_indices = torch.where(labels == label)[0]
            valid = raw["atom_mask"][target_indices, anchor_index]
            target_xyz = raw["coords"][target_indices[valid], anchor_index].numpy()
            if len(target_xyz) == 0:
                raise ValueError(f"canonical {side} chain {label} has no valid anchor")
            matches = []
            for chain_name, records in candidates[side]:
                if chain_name in used:
                    continue
                source_xyz = np.stack([record[anchor_name] for record in records])
                distance, source_index = cKDTree(source_xyz).query(target_xyz, k=1)
                if (distance <= 0.05).all() and len(np.unique(source_index)) == len(source_index) \
                        and np.all(np.diff(source_index) > 0):
                    matches.append((float(np.mean(distance)), chain_name, records, source_index))
            if not matches:
                raise ValueError(f"no coordinate-exact source chain for canonical {side} chain {label}")
            matches.sort(key=lambda item: (item[0], item[1]))
            _, chain_name, records, source_index = matches[0]
            used.add(chain_name)
            valid_positions = target_indices[valid].tolist()
            for target_index, source_index_one in zip(valid_positions, source_index.tolist()):
                output[target_index] = records[source_index_one]
            if not valid.all():
                raise ValueError(f"canonical {side} chain {label} has missing mapping anchor")
        if any(record is None for record in output):
            raise ValueError(f"incomplete source mapping for {side}")
        mapped[side] = list(output)  # type: ignore[arg-type]
    return mapped["protein"], mapped["rna"]


def _interface_records(payload: dict) -> tuple[list[dict], list[dict], str]:
    expected_p = len(payload["sample"]["p_seq"])
    expected_r = len(payload["sample"]["r_seq"])
    # These records were emitted by canonical_pdb_direct_v1 at the same time as
    # the aligned sequences.  They preserve the builder's exact chain and
    # alternate-conformer choices and contain all observed heavy atoms.  A
    # second PDB parse can select a different altloc or assembly chain and is
    # therefore useful for provenance checks, but not as interface ground truth.
    protein, rna = payload["atoms"]["protein"], payload["atoms"]["rna"]
    if len(protein) != expected_p or len(rna) != expected_r:
        raise ValueError("payload atom record length mismatch")
    for side, records in (("protein", protein), ("rna", rna)):
        for index, record in enumerate(records):
            if not record.get("valid", True) or not record.get("names") or "xyz" not in record:
                raise ValueError(f"invalid canonical atom record: {side}[{index}]")
            if len(record["names"]) != len(record["xyz"]):
                raise ValueError(f"atom name/coordinate mismatch: {side}[{index}]")
    return protein, rna, "canonical_payload_full_atom_records"


def _interface_audit(protein_atoms: list[dict], rna_atoms: list[dict], threshold: float = 5.0) -> dict:
    pxyz, powner = _atom_points(protein_atoms)
    rxyz, rowner = _atom_points(rna_atoms)
    p_mask = np.zeros(len(protein_atoms), dtype=bool)
    r_mask = np.zeros(len(rna_atoms), dtype=bool)
    contacts = 0
    if len(pxyz) and len(rxyz):
        tree = cKDTree(rxyz)
        for p_atom, neighbors in enumerate(tree.query_ball_point(pxyz, threshold)):
            if neighbors:
                p_mask[powner[p_atom]] = True
                r_mask[rowner[np.asarray(neighbors, dtype=np.int64)]] = True
                contacts += len(neighbors)
    return {"protein_interface_count": int(p_mask.sum()),
            "rna_interface_count": int(r_mask.sum()),
            "interface_atom_pair_count": int(contacts),
            "protein_interface_mask": p_mask.tolist(),
            "rna_interface_mask": r_mask.tolist()}


def interface_masks_from_payload(payload: dict, threshold: float = 5.0) -> tuple[torch.Tensor, torch.Tensor]:
    protein, rna, _ = _interface_records(payload)
    result = _interface_audit(protein, rna, threshold)
    return (torch.tensor(result["protein_interface_mask"], dtype=torch.bool),
            torch.tensor(result["rna_interface_mask"], dtype=torch.bool))


def interface_contact_pairs_from_payload(payload: dict, threshold: float = 5.0) -> torch.Tensor:
    """Return unique residue pairs having at least one canonical heavy-atom contact."""
    protein, rna, _ = _interface_records(payload)
    pxyz, powner = _atom_points(protein)
    rxyz, rowner = _atom_points(rna)
    pairs: set[tuple[int, int]] = set()
    if len(pxyz) and len(rxyz):
        tree = cKDTree(rxyz)
        for p_atom, neighbors in enumerate(tree.query_ball_point(pxyz, threshold)):
            for r_atom in neighbors:
                pairs.add((int(powner[p_atom]), int(rowner[r_atom])))
    if not pairs:
        return torch.zeros((0, 2), dtype=torch.long)
    return torch.tensor(sorted(pairs), dtype=torch.long)


def _chain_rows(sample: dict, side: str, complex_id: str, split: str) -> list[dict]:
    polymer = sample[side]
    sequence = sample["p_seq" if side == "protein" else "r_seq"]
    rows = []
    for chain in torch.unique(polymer["chain_labels"], sorted=True).tolist():
        selected = polymer["chain_labels"] == chain
        rows.append({"complex_id": complex_id, "split": split, "side": side,
                     "chain_id_internal": int(chain), "n_residues": int(selected.sum()),
                     "sequence_sha256": _tensor_hash(sequence[selected]),
                     "original_chain_id": "unknown_in_canonical_payload",
                     "mapping_status": "internal_index_only"})
    return rows


def _audit_one(task: tuple[str, str, bool]) -> dict:
    path_string, split, full_file_hash = task
    path = Path(path_string)
    payload = load_payload(path)
    sample = payload["sample"]
    complex_id = str(sample["id"])
    if path.stem != complex_id:
        raise ValueError(f"filename/sample ID mismatch: {path.stem} != {complex_id}")
    protein, rna = sample["protein"], sample["rna"]
    p_required = protein["atom_mask"][:, [0, 1, 2, 3]].all(1)
    r_required = rna["atom_mask"][:, [6, 9, 15]].all(1)
    protein_atoms, rna_atoms, interface_source = _interface_records(payload)
    interface = _interface_audit(protein_atoms, rna_atoms, 5.0)
    pseq, rseq = sample["p_seq"].long(), sample["r_seq"].long()
    structure_hash = _sha256_file(path) if full_file_hash else "not_computed"
    pair_hash = hashlib.sha256((_tensor_hash(pseq) + _tensor_hash(rseq)).encode()).hexdigest()
    complex_row = {
        "complex_id": complex_id, "pdb_id": complex_id.split("-")[0],
        "assembly_id": complex_id.split("-", 1)[1] if "-" in complex_id else "unknown",
        "split": split, "payload_path": str(path), "structure_sha256": structure_hash,
        "protein_length": len(pseq), "rna_length": len(rseq),
        "protein_chain_ids": ";".join(map(str, torch.unique(protein["chain_labels"]).tolist())),
        "rna_chain_ids": ";".join(map(str, torch.unique(rna["chain_labels"]).tolist())),
        "protein_backbone_valid_fraction": float(p_required.float().mean()),
        "rna_backbone_valid_fraction": float(r_required.float().mean()),
        "protein_sequence_sha256": _tensor_hash(pseq), "rna_sequence_sha256": _tensor_hash(rseq),
        "sequence_pair_sha256": pair_hash, "protocol_hash": payload.get("protocol_hash", "unknown"),
        "parse_status": "PASS", "parse_reason": "", "interface_source": interface_source,
    }
    complex_row.update({k: interface[k] for k in (
        "protein_interface_count", "rna_interface_count", "interface_atom_pair_count")})
    return {"complex": complex_row,
            "chains": _chain_rows(sample, "protein", complex_id, split) + _chain_rows(sample, "rna", complex_id, split),
            "interface": {"complex_id": complex_id, "split": split,
                          "threshold_angstrom": 5.0, "interface_source": interface_source, **interface},
            "qc": {"complex_id": complex_id, "split": split,
                   "protein_backbone_valid_fraction": float(p_required.float().mean()),
                   "rna_backbone_valid_fraction": float(r_required.float().mean()),
                   "native_tokens_model_visible": payload.get("provenance", {}).get("native_tokens_model_visible", "unknown"),
                   "status": "PASS"}}


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    if fieldnames is None:
        fieldnames = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _file_hash_or_unknown(path: Path) -> str:
    return _sha256_file(path) if path.is_file() else "unknown"


def _duplicate_rows(complex_rows: list[dict]) -> list[dict]:
    output = []
    for kind, field in (("structure_file", "structure_sha256"),
                        ("sequence_pair", "sequence_pair_sha256"),
                        ("protein_sequence", "protein_sequence_sha256"),
                        ("rna_sequence", "rna_sequence_sha256")):
        groups: dict[str, list[dict]] = defaultdict(list)
        for row in complex_rows:
            groups[row[field]].append(row)
        for digest, members in groups.items():
            if len(members) < 2:
                continue
            splits = sorted({r["split"] for r in members})
            output.append({"duplicate_kind": kind, "digest": digest,
                           "complex_ids": ";".join(sorted(r["complex_id"] for r in members)),
                           "splits": ";".join(splits), "cross_split": len(splits) > 1,
                           "member_count": len(members)})
    return output


def _benchmark_manifest(test_rows: list[dict]) -> list[dict]:
    scenarios = [
        ("protein_only", "geometry_only", "protein_first"),
        ("protein_only", "known_partner", "protein_first"),
        ("rna_only", "geometry_only", "rna_first"),
        ("rna_only", "known_partner", "rna_first"),
        ("joint", "partial_partner", "joint_random"),
    ]
    rows = []
    for item in test_rows:
        for task, condition, decode in scenarios:
            for mask_mode in ("global", "contiguous", "scattered"):
                # Partner-condition comparisons must reuse the exact same
                # design question.  Conditioning changes visibility, not the
                # mask or decode order.
                seed = stable_seed("PRMPNN-v1.2", item["complex_id"], task, mask_mode, decode)
                pd, rd = make_design_masks(int(item["protein_length"]), int(item["rna_length"]),
                                           task, mask_mode, seed)
                rows.append({"complex_id": item["complex_id"], "task_type": task,
                             "mask_mode": mask_mode, "mask_id": hashlib.sha256(
                                 (pd.numpy().tobytes() + rd.numpy().tobytes())).hexdigest(),
                             "partner_condition": condition, "atom_policy": "safe_only",
                             "decode_policy": decode, "mask_seed": seed,
                             "protein_design_indices": json.dumps(torch.where(pd)[0].tolist()),
                             "rna_design_indices": json.dumps(torch.where(rd)[0].tolist())})
    return rows


def run_dataset_audit(dataset_root: str | Path, split_path: str | Path,
                      output_dir: str | Path, workers: int = 1,
                      project_root: str | Path = "/root/autodl-tmp/pri",
                      full_file_hash: bool = True) -> dict:
    """Audit the immutable existing split without changing membership.

    File and split hashes are warranted because the dataset is stored outside
    Git: moving or replacing a payload can silently change benchmark membership
    while code commits and version numbers remain unchanged.
    """
    dataset_root, split_path, output_dir = Path(dataset_root), Path(split_path), Path(output_dir)
    project_root = Path(project_root)
    splits = json.loads(split_path.read_text())
    split_report = audit_split_membership(splits)
    tasks = []
    for split in ("train", "val", "test"):
        for complex_id in splits[split]:
            tasks.append((str(dataset_root / split / f"{complex_id}.pt"), split, full_file_hash))
    if len({path for path, _, _ in tasks}) != len(tasks):
        raise ValueError("audit task ranges overlap")
    missing = [path for path, _, _ in tasks if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError(f"manifest payloads missing: {missing[:5]}")
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_audit_one, tasks, chunksize=max(1, len(tasks) // (workers * 8))))
    else:
        results = [_audit_one(task) for task in tasks]
    if len(results) != len(tasks):
        raise RuntimeError("audit result count mismatch")
    complex_rows = sorted((r["complex"] for r in results), key=lambda x: (x["split"], x["complex_id"]))
    if len({r["complex_id"] for r in complex_rows}) != len(complex_rows):
        raise ValueError("duplicate complex IDs after audit")
    output_dir.mkdir(parents=True, exist_ok=True)
    chain_rows = [row for result in results for row in result["chains"]]
    interface_rows = [result["interface"] for result in results]
    qc_rows = [result["qc"] for result in results]
    duplicate_rows = _duplicate_rows(complex_rows)
    split_hashes = {split: _sha256_values(splits[split]) for split in ("train", "val", "test")}
    split_hashes["manifest_file_sha256"] = _sha256_file(split_path)
    (output_dir / "split_hashes.json").write_text(json.dumps(split_hashes, indent=2) + "\n")
    lock = {"dataset_name": "PRMPNN protein-RNA complexes", "version": "cluster_disjoint_v1",
            "source_root": str(dataset_root), "split_manifest": str(split_path),
            "split_counts": split_report["counts"], "split_hashes": split_hashes,
            "coordinate_unit": "Angstrom", "interface_eval_rule": "native all-heavy-atom distance < 5.0 Angstrom",
            "complex_manifest": str(output_dir / "complex_manifest.csv"),
            "hash_rationale": "dataset membership is outside Git; content and sorted-ID hashes detect silent replacement or movement",
            "created_at_utc": datetime.now(timezone.utc).isoformat(), "created_by": "PRMPNN benchmark audit v1.2"}
    (output_dir / "dataset_lock.json").write_text(json.dumps(lock, indent=2) + "\n")
    _write_csv(output_dir / "complex_manifest.csv", complex_rows)
    _write_csv(output_dir / "chain_manifest.csv", chain_rows)
    _write_csv(output_dir / "interface_manifest.csv", interface_rows)
    _write_csv(output_dir / "preprocess_qc.csv", qc_rows)
    _write_csv(output_dir / "duplicate_groups.csv", duplicate_rows,
               ["duplicate_kind", "digest", "complex_ids", "splits", "cross_split", "member_count"])
    integrity_rows = [
        {"check": "cross_split_complex_id", "status": "PASS" if not split_report["cross_split_duplicates"] else "WARN",
         "finding_count": len(split_report["cross_split_duplicates"]), "details": json.dumps(split_report["cross_split_duplicates"], sort_keys=True)},
        {"check": "payload_coverage", "status": "PASS", "finding_count": len(complex_rows),
         "details": f"audited {len(complex_rows)} of {len(tasks)} manifest entries"},
        {"check": "cross_split_exact_duplicates", "status": "WARN" if any(r["cross_split"] for r in duplicate_rows) else "PASS",
         "finding_count": sum(bool(r["cross_split"]) for r in duplicate_rows), "details": "see duplicate_groups.csv"},
    ]
    _write_csv(output_dir / "split_integrity_audit.csv", integrity_rows)
    active = active_baselines()
    p_ckpt, r_ckpt = project_root / "priors/protein/v_48_020.pt", project_root / "priors/rna/best.pt"
    for row in active:
        if row["baseline_id"] == "proteinmpnn_official":
            row.update(checkpoint_path=str(p_ckpt), checkpoint_sha256=_file_hash_or_unknown(p_ckpt))
        elif row["baseline_id"] == "rna_only_mpnn_prior":
            row.update(checkpoint_path=str(r_ckpt), checkpoint_sha256=_file_hash_or_unknown(r_ckpt))
        else:
            row.update(checkpoint_path="not_applicable_trainable_benchmark_component", checkpoint_sha256="not_applicable")
        row["include_in_benchmark"] = True
    deprecated = deprecated_baselines()
    for row in deprecated:
        row["include_in_benchmark"] = False
    _write_csv(output_dir / "baseline_registry.csv", active)
    _write_csv(output_dir / "deprecated_baselines.csv", deprecated)
    reconciliation = [{"baseline_id": r["baseline_id"], "status": r["status"],
                       "include_in_benchmark": False, "split_reconciliation": "NOT_RUN_BY_USER_POLICY",
                       "notes": r["reason"]} for r in deprecated]
    _write_csv(output_dir / "baseline_split_reconciliation.csv", reconciliation)
    overlap = [
        {"prior_id":"proteinmpnn_official", "training_source":"official ProteinMPNN training corpus",
         "source_version":"unavailable locally", "overlap_status":"overlap_unknown",
         "notes":"Do not claim test structures were unseen by all pretrained models"},
        {"prior_id":"rna_only_mpnn_prior", "training_source":"gRNAde/RNAdesign RNA-only corpus",
         "source_version":"commit e473636bef037be1e1b2516cf00af71e3334bd4f",
         "overlap_status":"overlap_unknown", "notes":"source chain manifest is not present in this resource tree"},
    ]
    _write_csv(output_dir / "pretraining_overlap_audit.csv", overlap)
    _write_csv(output_dir / "rna_prior_overlap_audit.csv", [overlap[1]])
    _write_csv(output_dir / "benchmark_sample_manifest.csv",
               _benchmark_manifest([r for r in complex_rows if r["split"] == "test"]))
    return {"processed": len(results), "split_counts": split_report["counts"],
            "cross_split_duplicate_groups": sum(bool(r["cross_split"]) for r in duplicate_rows),
            "output_dir": str(output_dir)}

