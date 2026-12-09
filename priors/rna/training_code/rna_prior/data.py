from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import torch

from .common import make_official_dataset_metadata, resolve_project_path


RNA_ATOM_ORDER = [
    "P", "C5'", "O5'", "C4'", "O4'", "C3'", "O3'", "C2'", "O2'",
    "C1'", "N1", "C2", "O2", "N2", "N3", "C4", "O4", "N4", "C5",
    "C6", "O6", "N6", "N7", "C8", "N9", "OP1", "OP2",
]
FILL_VALUE = 1.0e-5
SPLIT_NAMES = ("train", "val", "test")


@dataclass(frozen=True)
class StructureRef:
    split: str
    entry_index: int
    conformer_index: int
    rna_id: str
    structure_id: str
    sequence: str
    length: int

    @property
    def sample_id(self) -> str:
        return f"{self.split}:{self.entry_index}:{self.conformer_index}:{self.structure_id}"


@dataclass(frozen=True)
class ParseFailure:
    split: str
    entry_index: int
    conformer_index: int
    rna_id: str
    structure_id: str
    reason: str


class RNADataStore:
    """Lazy view over gRNAde's authoritative processed.pt and das_split.pt."""

    def __init__(self, data_path: Path, split_path: Path, config: dict[str, Any]):
        self.data_path = data_path
        self.split_path = split_path
        self.config = config
        self.metadata = make_official_dataset_metadata(config)
        self._data = torch.load(data_path, map_location="cpu", weights_only=False)
        self._entries = list(self._data.items())
        self._split_indices = torch.load(split_path, map_location="cpu", weights_only=False)
        if len(self._split_indices) != 3:
            raise ValueError(f"Expected three split index lists, got {len(self._split_indices)}")
        self.refs: dict[str, list[StructureRef]] = {name: [] for name in SPLIT_NAMES}
        self.failures: list[ParseFailure] = []
        self._index_source_items()

    def _index_source_items(self) -> None:
        for split, entry_indices in zip(SPLIT_NAMES, self._split_indices):
            for entry_index in [int(x) for x in entry_indices]:
                if entry_index < 0 or entry_index >= len(self._entries):
                    self.failures.append(ParseFailure(
                        split, entry_index, -1, f"entry_{entry_index:05d}", "",
                        "split index is outside processed.pt entry range",
                    ))
                    continue
                rna_key, entry = self._entries[entry_index]
                rna_id = f"entry_{entry_index:05d}"
                sequence = self._normalize_sequence(entry.get("sequence", rna_key))
                ids = entry.get("id_list")
                coords = entry.get("coords_list")
                if ids is None or coords is None:
                    self.failures.append(ParseFailure(
                        split, entry_index, -1, rna_id, "",
                        "missing id_list or coords_list",
                    ))
                    continue
                if len(ids) != len(coords):
                    self.failures.append(ParseFailure(
                        split, entry_index, -1, rna_id, "",
                        f"id_list/coords_list length mismatch: {len(ids)} != {len(coords)}",
                    ))
                    continue
                for conformer_index, structure_id in enumerate(ids):
                    structure_id = str(structure_id)
                    try:
                        length = int(torch.as_tensor(coords[conformer_index]).shape[0])
                    except Exception as exc:  # indexing audit only; conversion failure is retained
                        self.failures.append(ParseFailure(
                            split, entry_index, conformer_index, rna_id, structure_id,
                            f"cannot read coordinate length: {type(exc).__name__}: {exc}",
                        ))
                        continue
                    self.refs[split].append(StructureRef(
                        split=split,
                        entry_index=entry_index,
                        conformer_index=conformer_index,
                        rna_id=rna_id,
                        structure_id=structure_id,
                        sequence=sequence,
                        length=length,
                    ))

    @staticmethod
    def _normalize_sequence(sequence: Any) -> str:
        if isinstance(sequence, str):
            return sequence.upper()
        if isinstance(sequence, (list, tuple)):
            return "".join(str(x) for x in sequence).upper()
        return str(sequence).upper()

    def _raw_entry(self, ref: StructureRef) -> dict[str, Any]:
        return self._entries[ref.entry_index][1]

    def _sequence_tokens(self, sequence: str) -> torch.Tensor:
        restype_to_int = self.metadata.restype_to_int
        unknown = restype_to_int["RX"]
        mapping = {
            "A": restype_to_int["A"],
            "C": restype_to_int["C"],
            "G": restype_to_int["G"],
            "U": restype_to_int["U"],
            "T": restype_to_int["U"],
        }
        return torch.tensor([mapping.get(char, unknown) for char in sequence], dtype=torch.long)

    def get(self, ref: StructureRef) -> tuple[dict[str, torch.Tensor | str], torch.Tensor]:
        entry = self._raw_entry(ref)
        coords_list = entry["coords_list"]
        coords = torch.as_tensor(coords_list[ref.conformer_index], dtype=torch.float32)
        if coords.ndim != 3 or coords.shape[-1] != 3:
            raise ValueError(f"coords must have shape [L, atoms, 3], got {tuple(coords.shape)}")
        if coords.shape[0] != len(ref.sequence):
            raise ValueError(
                f"sequence/coordinates length mismatch: {len(ref.sequence)} != {coords.shape[0]}"
            )
        if coords.shape[1] != len(RNA_ATOM_ORDER):
            raise ValueError(
                f"gRNAde coordinate atom count is {coords.shape[1]}, expected {len(RNA_ATOM_ORDER)}"
            )

        atom_indices = {name: index for index, name in enumerate(RNA_ATOM_ORDER)}
        official_atoms = self.metadata.atom_dict
        length = coords.shape[0]
        X = torch.zeros((length, len(official_atoms), 3), dtype=torch.float32)
        X_m = torch.zeros((length, len(official_atoms)), dtype=torch.int32)
        for atom_name, target_index in official_atoms.items():
            if atom_name not in atom_indices:
                continue
            source_index = atom_indices[atom_name]
            atom_coords = coords[:, source_index, :]
            missing = torch.all(atom_coords == FILL_VALUE, dim=-1) | ~torch.isfinite(atom_coords).all(dim=-1)
            X[:, target_index, :] = torch.where(missing[:, None], torch.zeros_like(atom_coords), atom_coords)
            X_m[:, target_index] = (~missing).to(torch.int32)

        S = self._sequence_tokens(ref.sequence)
        rna_type = self.metadata.polytype_to_int["RNA"]
        zero_i32 = torch.zeros(length, dtype=torch.int32)
        zero_i64 = torch.zeros(length, dtype=torch.long)
        out: dict[str, torch.Tensor | str] = {
            "X": X,
            "X_m": X_m,
            "S": S,
            "R_idx": torch.arange(length, dtype=torch.int32),
            "chain_labels": zero_i64.clone(),
            "protein_mask": zero_i32.clone(),
            "dna_mask": zero_i32.clone(),
            "rna_mask": torch.ones(length, dtype=torch.int32),
            "R_polymer_type": torch.full((length,), rna_type, dtype=torch.long),
            "interface_mask": zero_i32.clone(),
            "base_pair_mask": zero_i32.clone(),
            "base_pair_index": zero_i64.clone(),
            "canonical_base_pair_mask": zero_i32.clone(),
            "canonical_base_pair_index": zero_i64.clone(),
            "aligned_ppm": torch.zeros((length, len(self.metadata.restype_to_int)), dtype=torch.float64),
            "ppm_mask": zero_i32.clone(),
            "structure_path": ref.structure_id,
            "assembly_id": ref.structure_id,
            "_sample_id": ref.sample_id,
            "_rna_id": ref.rna_id,
            "_entry_index": ref.entry_index,
            "_conformer_index": ref.conformer_index,
        }
        return out, torch.tensor(length, dtype=torch.long)

    def iter_refs(self, split: str) -> Iterable[StructureRef]:
        return self.refs[split]

    def counts(self) -> dict[str, int]:
        return {split: len(refs) for split, refs in self.refs.items()}

    def expected_rna_counts(self) -> dict[str, int]:
        return {
            split: len({ref.entry_index for ref in refs})
            for split, refs in self.refs.items()
        }

    def manifest_rows(self) -> Iterable[dict[str, Any]]:
        for split in SPLIT_NAMES:
            for ref in self.refs[split]:
                yield {
                    "sample_id": ref.sample_id,
                    "split": ref.split,
                    "entry_index": ref.entry_index,
                    "conformer_index": ref.conformer_index,
                    "rna_id": ref.rna_id,
                    "structure_id": ref.structure_id,
                    "length": ref.length,
                    "status": "indexed",
                }

    def write_audit(self, output_dir: Path) -> dict[str, Any]:
        output_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = output_dir / "structure_manifest.csv"
        rows = list(self.manifest_rows())
        with manifest_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) if rows else ["status"])
            writer.writeheader()
            writer.writerows(rows)

        failure_path = output_dir / "parse_failures.csv"
        with failure_path.open("w", newline="", encoding="utf-8") as handle:
            fields = ["split", "entry_index", "conformer_index", "rna_id", "structure_id", "reason"]
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows([failure.__dict__ for failure in self.failures])

        conversion_failures: list[ParseFailure] = []
        conversion_success = {split: 0 for split in SPLIT_NAMES}
        for split in SPLIT_NAMES:
            for ref in self.refs[split]:
                try:
                    self.get(ref)
                    conversion_success[split] += 1
                except Exception as exc:
                    conversion_failures.append(ParseFailure(
                        ref.split, ref.entry_index, ref.conformer_index, ref.rna_id,
                        ref.structure_id, f"{type(exc).__name__}: {exc}",
                    ))
        if conversion_failures:
            with failure_path.open("a", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=[
                    "split", "entry_index", "conformer_index", "rna_id", "structure_id", "reason",
                ])
                writer.writerows([failure.__dict__ for failure in conversion_failures])
        counts = {
            "source_entries": len(self._entries),
            "expected_rnas": self.expected_rna_counts(),
            "indexed_structures": self.counts(),
            "conversion_success": conversion_success,
            "parse_failure_count": len(self.failures) + len(conversion_failures),
            "parse_failures_by_split": {
                split: sum(1 for failure in self.failures + conversion_failures if failure.split == split)
                for split in SPLIT_NAMES
            },
        }
        with (output_dir / "counts.json").open("w", encoding="utf-8") as handle:
            json.dump(counts, handle, indent=2)
        return counts


def load_store(config: dict[str, Any]) -> RNADataStore:
    if config.get("data_format") == "prif_complex_cache":
        from .complex_data import load_complex_store
        return load_complex_store(config)
    return RNADataStore(
        resolve_project_path(config["data_path"]),
        resolve_project_path(config["split_path"]),
        config,
    )
