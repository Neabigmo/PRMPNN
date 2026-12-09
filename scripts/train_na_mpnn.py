from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from canonical_structure import (
    _align_ca_coordinates,
    apply_canonical_protein_mapping,
    build_canonical_protein_mapping,
    mapping_audit_record,
)


# Benchmark protein tokens use ACDEFGHIKLMNPQRSTVWYX; NA-MPNN uses the
# conventional amino-acid order ARNDCQEGHILKMFPSTWYV.  Mapping is explicit so
# chain/sequence validation is performed in one shared alphabet.
_NA_TO_BENCH = torch.tensor([0, 14, 11, 2, 1, 13, 3, 5, 6, 7, 9, 8, 10,
                             4, 12, 15, 16, 18, 19, 17, 20], dtype=torch.long)
_BENCH_TO_NA = torch.empty_like(_NA_TO_BENCH)
for _na_index, _bench_index in enumerate(_NA_TO_BENCH.tolist()):
    _BENCH_TO_NA[_bench_index] = _na_index
_NA_RNA_TO_BENCH = torch.full((33,), -1, dtype=torch.long)
_NA_RNA_TO_BENCH[21:25] = torch.arange(4)
_NA_RNA_TO_BENCH[25] = 4


def _build_rna_mapping(payload: dict, out_dict: dict) -> dict:
    """Map payload RNA chains to NA-MPNN residues by C1' coordinates."""
    sample = payload["sample"]
    raw = sample["rna"]
    p_labels = raw["chain_labels"].detach().cpu().numpy()
    p_coords = raw["coords"].detach().cpu().numpy()
    p_mask = raw["atom_mask"].detach().cpu().numpy().astype(bool)
    p_seq = sample["r_seq"].detach().cpu().numpy().astype("int64")
    p_specs = []
    for chain in sorted(set(p_labels.tolist())):
        indices = np.flatnonzero(p_labels == chain)
        valid = p_mask[indices, 15] & np.isfinite(p_coords[indices, 15]).all(axis=1)
        indices = indices[valid]
        p_specs.append((int(chain), p_coords[indices, 15], p_seq[indices], indices))

    source_global = torch.nonzero(out_dict["rna_mask"].bool(), as_tuple=False).flatten().cpu().numpy()
    source_labels = out_dict["chain_labels"].index_select(0, torch.as_tensor(source_global)).cpu().numpy().astype(str)
    source_x = out_dict["X"].index_select(0, torch.as_tensor(source_global)).cpu().numpy()
    source_s = out_dict["S"].index_select(0, torch.as_tensor(source_global)).long()
    source_s = _NA_RNA_TO_BENCH[source_s].cpu().numpy()
    source_specs = {}
    for letter in dict.fromkeys(source_labels.tolist()):
        local = np.flatnonzero(source_labels == letter)
        valid = np.isfinite(source_x[local, 15]).all(axis=1)
        local = local[valid]
        source_specs[letter] = (source_global[local], source_x[local, 15], source_s[local])

    candidates = []
    for chain, target_xyz, target_seq, _ in p_specs:
        for letter, (indices, source_xyz, source_seq) in source_specs.items():
            aligned = _align_ca_coordinates(target_xyz, source_xyz, max_gap=64)
            if aligned is None:
                continue
            local_map, errors, gaps = aligned
            if not (local_map >= 0).any():
                continue
            mean_error, max_error = float(errors.mean()), float(errors.max())
            mapped = local_map >= 0
            observed = source_seq[np.maximum(local_map, 0)][mapped]
            expected = target_seq[mapped]
            # A representative assembly copy may be geometrically identical
            # but carry a different RNA sequence. It is not a valid source
            # mapping for that payload chain; retain the payload copy instead.
            if np.any((observed != expected) & (observed != 4)):
                continue
            if mean_error <= 0.25 and max_error <= 0.50:
                candidates.append((gaps, mean_error, max_error, chain, letter, local_map))
    selected = {}
    used = set()
    deferred = []
    for gaps, mean_error, max_error, chain, letter, local_map in sorted(candidates, key=lambda x: x[:5]):
        if chain in selected:
            continue
        if letter in used:
            prior = [value for value in selected.values() if value[2] == letter]
            if prior and gaps == 0 and mean_error <= 1e-6 and any(np.array_equal(local_map, value[3]) for value in prior):
                selected[chain] = (mean_error, max_error, letter, local_map)
                continue
            deferred.append((mean_error, max_error, chain, local_map))
            continue
        selected[chain] = (mean_error, max_error, letter, local_map)
        used.add(letter)
    for mean_error, max_error, chain, local_map in deferred:
        if chain not in selected:
            selected[chain] = (mean_error, max_error, "PAYLOAD", np.full(len(local_map), -1, dtype=np.int64))
    # Some legacy PDBs use an ambiguous one-letter residue name (for example
    # ``C``) and the upstream parser classifies the entire nucleic-acid chain
    # as neither RNA nor DNA.  The canonical payload is the audited polymer
    # source in this benchmark; retain such chains explicitly instead of
    # dropping them or pretending the source parser saw them.
    for chain, _, _, target_indices in p_specs:
        if chain not in selected:
            selected[chain] = (0.0, 0.0, "PAYLOAD",
                               np.full(len(target_indices), -1, dtype=np.int64))
    if len(selected) != len(p_specs):
        raise ValueError("canonical RNA coordinate mapping failed")

    source_maps, payload_indices, assignments = [], [], []
    for chain, _, target_seq, target_indices in p_specs:
        mean_error, max_error, letter, local_map = selected[chain]
        if letter == "PAYLOAD":
            source_map = np.full(len(local_map), -1, dtype=np.int64)
            source_length = 0
        else:
            source_indices = source_specs[letter][0]
            source_map = np.where(local_map >= 0, source_indices[np.maximum(local_map, 0)], -1)
            source_length = len(source_indices)
            source_tokens = out_dict["S"].detach().cpu().numpy().astype("int64")[source_map[source_map >= 0]]
            source_tokens = _NA_RNA_TO_BENCH[torch.as_tensor(source_tokens)].numpy()
            expected_tokens = target_seq[local_map >= 0]
            bad = (source_tokens != expected_tokens) & (source_tokens != 4)
            if np.any(bad & (max_error > 1e-6)):
                raise ValueError(f"canonical RNA sequence mismatch in chain {chain}")
        source_maps.append(source_map.astype(np.int64, copy=False))
        payload_indices.append(target_indices)
        assignments.append({"payload_chain": chain, "source_chain": letter,
                            "length": len(target_indices), "source_length": source_length,
                            "missing_source_residues": int(np.sum(source_map < 0)),
                            "mean_c1_error": mean_error, "max_c1_error": max_error})
    return {"source_index_map": np.concatenate(source_maps).astype(np.int64),
            "payload_indices": np.concatenate(payload_indices).astype(np.int64),
            "assignments": assignments}


class CanonicalDataset:
    """NA-MPNN parser with explicit zero auxiliary annotations.

    Interface/base-pair annotations are not used as inputs in this baseline;
    the native structure and polymer types are parsed by the upstream code.
    """
    def __init__(self, module):
        self.module = module
        self.mapping_cache = {}
        self.rna_mapping_cache = {}
        self.payload_cache = {}
        self.rna_sequence_cache = {}
        self.mapping_records = {}
        self.sanitized_paths = {}
        self.atoms = ['N', 'CA', 'C', 'O', 'OP1', 'OP2', 'P', "O5'", "C5'", "C4'",
                      "O4'", "C3'", "O3'", "C2'", "O2'", "C1'"]
        self.dataset = self._new_dataset()

    def _new_dataset(self):
        """Create an isolated upstream parser for one structure.

        NA-MPNN's PDBDataset keeps parser/assembly state internally. Reusing
        one instance across unrelated complexes can contaminate a later
        assembly's chain bookkeeping, which is especially visible in the
        long CPU preflight shards. The model vocabulary/atom dictionaries are
        stable, so the training caller may keep the initial instance for
        model construction while each load gets a fresh parser.
        """
        return self.module.PDBDataset(
            # The benchmark source is legacy PDB; avoiding CIFParser also
            # avoids its upstream absolute ligand-cache dependency.
            cif_parser=None,
            pdb_parser=self.module.pdbutils.PDBParser(), atom_list_to_save=self.atoms,
            parse_protein=1, parse_dna=0, parse_rna=1, parse_rna_as_dna=0,
            na_shared_tokens=1,
            # The canonical payload retains valid low-occupancy coordinates;
            # the upstream defaults would silently remove such chains.
            protein_backbone_occ_cutoff=0.0, protein_side_chain_occ_cutoff=0.0,
            dna_backbone_occ_cutoff=0.0, dna_side_chain_occ_cutoff=0.0,
            rna_backbone_occ_cutoff=0.0, rna_side_chain_occ_cutoff=0.0,
            crop_large_structures=0,
            batch_tokens=6000, na_ref_atom="C1'", parse_ppms=0,
            min_overlap_length=5)

    def _sanitized_structure_path(self, source_path: str) -> str:
        if source_path in self.sanitized_paths:
            return self.sanitized_paths[source_path]
        source = Path(source_path)
        digest = hashlib.sha256(source.read_bytes()).hexdigest()[:20]
        target_dir = Path(tempfile.gettempdir()) / "prmpnn_na_polymer_pdb"
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / f"{source.stem}_{digest}.pdb"
        if not target.exists():
            # NA-MPNN's PDB parser classifies every chain and rejects a chain
            # containing both polymer and HETATM water/ligand records.  Its
            # upstream featurizer has no ligand context, so parse only polymer
            # ATOM records and retain the original path in the manifest.
            lines = source.read_text(errors="replace").splitlines(True)
            # Four CPU preflight workers can request the same source PDB at
            # once.  Write to a PID-specific temporary file and atomically
            # publish it; a reader must never observe a partially written
            # sanitized structure.
            temporary = target.with_name(f"{target.name}.{os.getpid()}.tmp")
            temporary.write_text("".join(line for line in lines
                                         if line.startswith("ATOM  ") or line.startswith("TER   ")))
            os.replace(temporary, target)
        self.sanitized_paths[source_path] = str(target)
        return str(target)

    def load(self, row: dict):
        structure_path = self._sanitized_structure_path(row["structure_path"])
        dataset = self._new_dataset()
        chains, assemblies, _, _ = dataset.parse_structure(structure_path)
        assembly_id = sorted(assemblies.keys())[0]
        def no_aux(out_dict, example_dict, assembly):
            length = out_dict["macromolecule_L"]
            out_dict["interface_mask"] = np.zeros(length, dtype=np.int32)
            out_dict["side_chain_interface_mask"] = np.zeros(length, dtype=np.int32)
            out_dict["nearest_protein_side_chain_index"] = np.zeros(length, dtype=np.int64)
            out_dict["base_pair_mask"] = np.zeros(length, dtype=np.int32)
            out_dict["base_pair_index"] = np.zeros(length, dtype=np.int64)
            out_dict["canonical_base_pair_mask"] = np.zeros(length, dtype=np.int32)
            out_dict["canonical_base_pair_index"] = np.zeros(length, dtype=np.int64)
        dataset.load_preprocessed_data = no_aux
        loaded = dataset.loader({"structure_path": structure_path, "ppm_paths": "[]"}, assembly_id)
        out_dict = loaded[0]
        for key, value in list(out_dict.items()):
            if isinstance(value, np.ndarray):
                out_dict[key] = torch.from_numpy(value)
        complex_id = row["complex_id"]
        protein_indices = torch.nonzero(out_dict["protein_mask"].bool(), as_tuple=False).flatten().cpu().numpy()
        if complex_id not in self.mapping_cache:
            payload = torch.load(row["payload_path"], map_location="cpu", weights_only=False)
            self.payload_cache[complex_id] = payload
            protein_view = {
                "X": out_dict["X"].index_select(0, torch.as_tensor(protein_indices)),
                "S": _NA_TO_BENCH[out_dict["S"].index_select(
                    0, torch.as_tensor(protein_indices)).long()],
                "chain_letters": out_dict["chain_labels"].index_select(
                    0, torch.as_tensor(protein_indices)).cpu().numpy().astype(str),
            }
            self.mapping_cache[complex_id] = build_canonical_protein_mapping(payload, protein_view)
            self.rna_mapping_cache[complex_id] = _build_rna_mapping(payload, out_dict)
            self.mapping_records[complex_id] = mapping_audit_record(complex_id, self.mapping_cache[complex_id])
            self.mapping_records[complex_id]["rna_assignments"] = self.rna_mapping_cache[complex_id]["assignments"]
            self.rna_sequence_cache[complex_id] = tuple(
                payload["sample"]["r_seq"].detach().cpu().long().tolist())
            if (not any(a.missing_source_residues for a in self.mapping_cache[complex_id].assignments)
                    and not any(a["missing_source_residues"] for a in self.rna_mapping_cache[complex_id]["assignments"])):
                self.payload_cache[complex_id] = None
        payload = self.payload_cache.get(complex_id)
        out_dict = self._apply_canonical_payload(out_dict, protein_indices, payload,
                                                 self.mapping_cache[complex_id],
                                                 self.rna_sequence_cache[complex_id],
                                                 self.rna_mapping_cache[complex_id])
        out_dict["structure_path"] = row["structure_path"]
        return out_dict, torch.tensor(int(out_dict["macromolecule_L"]), dtype=torch.long)

    @staticmethod
    def _apply_canonical_payload(out_dict, protein_indices, payload, mapping, expected_rna, rna_mapping):
        """Keep canonical proteins, all RNA residues, and zero auxiliary indices."""
        protein_view = {
            "X": out_dict["X"].index_select(0, torch.as_tensor(protein_indices)),
            "S": out_dict["S"].index_select(0, torch.as_tensor(protein_indices)),
            "chain_letters": out_dict["chain_labels"].index_select(
                0, torch.as_tensor(protein_indices)).cpu().numpy().astype(str),
        }
        canonical = apply_canonical_protein_mapping(protein_view, mapping, payload)
        canonical["S"] = _BENCH_TO_NA[canonical["S"].long()]
        old_length = int(out_dict["macromolecule_L"])
        rna_source_map = rna_mapping["source_index_map"]
        rna_valid = rna_source_map >= 0
        rna_indices = torch.nonzero(out_dict["rna_mask"].bool(), as_tuple=False).flatten().long()
        source_rna = out_dict["S"].index_select(0, rna_indices).long()
        expected_rna_t = torch.as_tensor(expected_rna, dtype=torch.long)
        source_rna_bench = _NA_RNA_TO_BENCH[source_rna.cpu()]
        protein_indices_t = torch.as_tensor(protein_indices, dtype=torch.long)
        source_map = mapping.source_index_map
        valid = source_map >= 0
        source_valid = torch.as_tensor(source_map[valid], dtype=torch.long)
        pidx = torch.as_tensor(mapping.payload_indices, dtype=torch.long)
        protein_len, rna_len = len(source_map), len(rna_source_map)
        new_length = protein_len + rna_len
        result = dict(out_dict)
        per_residue_keys = [key for key, value in out_dict.items()
                            if isinstance(value, torch.Tensor) and value.ndim >= 1
                            and value.shape[0] == old_length]
        for key in per_residue_keys:
            value = out_dict[key]
            shape = (new_length,) + tuple(value.shape[1:])
            merged = torch.zeros(shape, dtype=value.dtype, device=value.device)
            if key in canonical and canonical[key].shape[0] == protein_len:
                merged[:protein_len] = canonical[key].to(value.device)
            else:
                source_rows = value.index_select(0, protein_indices_t.to(value.device))
                valid_t = torch.as_tensor(valid, dtype=torch.bool, device=value.device)
                merged[:protein_len][valid_t] = source_rows.index_select(
                    0, source_valid.to(value.device))
            rna_map_t = torch.as_tensor(rna_source_map, dtype=torch.long, device=value.device)
            rna_valid_t = torch.as_tensor(rna_valid, dtype=torch.bool, device=value.device)
            rna_result = torch.zeros((rna_len,) + tuple(value.shape[1:]), dtype=value.dtype, device=value.device)
            rna_result[rna_valid_t] = value.index_select(0, rna_map_t[rna_valid_t])
            if not rna_valid.all():
                rna_pidx = torch.as_tensor(rna_mapping["payload_indices"], dtype=torch.long, device=value.device)
                rna_raw = payload["sample"]["rna"]
                if key == "X":
                    rna_result[~rna_valid_t] = torch.as_tensor(rna_raw["coords"], dtype=value.dtype, device=value.device)[rna_pidx[~rna_valid_t]]
                elif key == "X_m":
                    rna_result[~rna_valid_t] = torch.as_tensor(rna_raw["atom_mask"], dtype=value.dtype, device=value.device)[rna_pidx[~rna_valid_t]]
                elif key == "R_idx":
                    rna_result[~rna_valid_t] = torch.as_tensor(rna_raw["residue_idx"], dtype=value.dtype, device=value.device)[rna_pidx[~rna_valid_t]]
                elif key == "residue_idx":
                    rna_result[~rna_valid_t] = torch.as_tensor(rna_raw["residue_idx"], dtype=value.dtype, device=value.device)[rna_pidx[~rna_valid_t]]
                elif key == "frame_valid":
                    rna_result[~rna_valid_t] = torch.as_tensor(rna_raw["frame_valid"], dtype=value.dtype, device=value.device)[rna_pidx[~rna_valid_t]]
            if key == "S":
                rna_result = expected_rna_t.to(value.device) + 21
            merged[protein_len:] = rna_result
            result[key] = merged

        # The input tensors used by the upstream featurizer must describe the
        # canonical mixed polymer exactly, including compact chain labels.
        result["protein_mask"] = torch.cat([
            torch.ones(protein_len, dtype=torch.int64),
            torch.zeros(rna_len, dtype=torch.int64)])
        result["rna_mask"] = torch.cat([
            torch.zeros(protein_len, dtype=torch.int64),
            torch.ones(rna_len, dtype=torch.int64)])
        result["dna_mask"] = torch.zeros(new_length, dtype=torch.int64)
        result["R_polymer_type"] = torch.cat([
            torch.zeros(protein_len, dtype=torch.int32),
            torch.full((rna_len,), 2, dtype=torch.int32)])
        rna_labels = torch.empty(rna_len, dtype=torch.int32)
        next_label = len(mapping.assignments)
        offset = 0
        for assignment in rna_mapping["assignments"]:
            rna_labels[offset:offset + assignment["length"]] = next_label
            next_label += 1
            offset += assignment["length"]
        result["chain_labels"] = torch.cat([canonical["chain_labels"].cpu(), rna_labels])
        result["protein_L"] = torch.tensor(protein_len, dtype=torch.int64)
        result["rna_L"] = torch.tensor(rna_len, dtype=torch.int64)
        result["macromolecule_L"] = torch.tensor(new_length, dtype=torch.int64)
        for key in ("nearest_protein_side_chain_index", "base_pair_index",
                    "canonical_base_pair_index"):
            if key in result:
                result[key] = torch.zeros(new_length, dtype=result[key].dtype)
        return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-dir", default="baselines/common")
    parser.add_argument("--output", default="baselines/na_mpnn/run_seed0")
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--val-interval", type=int, default=500)
    parser.add_argument("--smoke-count", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "third_party/NA-MPNN"))
    import cifutils, na_data_utils, na_model_utils, pdbutils
    na_data_utils.cifutils, na_data_utils.pdbutils = cifutils, pdbutils
    rows = [json.loads(line) for line in (root / args.manifest_dir / "train.jsonl").open()]
    val_rows = [json.loads(line) for line in (root / args.manifest_dir / "val.jsonl").open()]
    if args.smoke_count:
        rows, val_rows = rows[:args.smoke_count], val_rows[:max(1, args.smoke_count // 2)]
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    source = CanonicalDataset(na_data_utils)
    d = source.dataset
    model = na_model_utils.ProteinMPNN(node_features=128, edge_features=128, hidden_dim=128,
        num_encoder_layers=3, num_decoder_layers=3, k_neighbors=32, dropout=0.1,
        atom_dict=d.atom_dict, restype_to_int=d.restype_to_int, polytype_to_int=d.polytype_to_int,
        protein_augment_eps=0.1, dna_augment_eps=0.1, rna_augment_eps=0.1,
        decode_protein_first=0, na_ref_atom="C1'", include_pred_na_N=1,
        device=device, vocab=33, num_letters=33).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    out = root / args.output; out.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    mapping_log = out / "mapping_audit.jsonl"
    state = {"seed": args.seed, "model": "official NA-MPNN architecture",
             "random_initialization": True, "manifest": str(root / args.manifest_dir),
             "test_accessed": False,
             "canonical_mapping": "payload CA-coordinate chain assignment; all RNA residues retained",
             "occupancy_cutoff": 0.0,
             "invalid_pre_fix_runs_excluded": True}
    (out / "PROVENANCE.json").write_text(json.dumps(state, indent=2) + "\n")
    def step(row: dict, train: bool) -> float:
        was_mapped = row["complex_id"] in source.mapping_records
        loaded = source.load(row)
        if not was_mapped:
            with mapping_log.open("a") as handle:
                handle.write(json.dumps(source.mapping_records[row["complex_id"]]) + "\n")
        feature = na_model_utils.featurize([loaded], d.polytype_to_int, d.restype_to_int, d.atom_dict, device)
        output = model(feature)
        target = feature["S"]
        valid = feature["mask"].bool() & ~((target == d.restype_to_int["UNK"]) | (target == d.restype_to_int["PAD"]))
        loss = torch.nn.functional.nll_loss(output[0].transpose(1, 2), target, reduction="none")[valid].mean()
        if train:
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
        return float(loss.detach())
    for step_index in range(1, args.steps + 1):
        model.train(); train_loss = step(rows[(step_index - 1) % len(rows)], True)
        record = {"step": step_index, "train_nll": train_loss, "test_accessed": False}
        if step_index % args.val_interval == 0 or step_index == args.steps:
            model.eval()
            with torch.no_grad(): vals = [step(row, False) for row in val_rows]
            val_loss = float(np.mean(vals)); record["val_nll"] = val_loss
            payload = {"model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                       "step": step_index, "seed": args.seed, "val_nll": val_loss, **state}
            torch.save(payload, out / "last.pt")
            if val_loss < best: best = val_loss; torch.save(payload, out / "best.pt")
        with (out / "train.jsonl").open("a") as handle: handle.write(json.dumps(record) + "\n")
        if step_index % 10 == 0: print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
