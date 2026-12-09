from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import torch

from .common import make_official_dataset_metadata, resolve_project_path


LOCAL_ATOMS = ("N", "CA", "C", "O", "OP1", "OP2", "P", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "O2'", "C1'")
LOCAL_AA = "ACDEFGHIKLMNPQRSTVWY"
LOCAL_RNA = "ACGU"
AA1_TO_3 = dict(zip(LOCAL_AA, (
    "ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN ARG SER THR VAL TRP TYR"
).split()))


@dataclass(frozen=True)
class ComplexRef:
    split: str
    sample_id: str
    path: Path
    length: int


class ComplexCacheStore:
    """Lazy, read-only adapter from PRIF complex caches to official NA-MPNN inputs."""

    def __init__(self, cache_root: Path, splits_path: Path, config: dict[str, Any]):
        self.cache_root = cache_root
        self.splits_path = splits_path
        self.config = config
        self.metadata = make_official_dataset_metadata(config)
        self.failures: list[Any] = []
        raw_splits = json.loads(splits_path.read_text(encoding="utf-8-sig"))
        raw_splits = raw_splits.get("splits", raw_splits)
        # The positive-control experiment uses a pre-registered Train-only
        # partition file with fit/tune/confirm names. Map these to the store
        # slots without ever reading the real Val224/Test209 membership lists.
        if "partition_ids" in raw_splits:
            partitions = raw_splits["partition_ids"]
            required = {"fit", "tune", "confirm"}
            if set(partitions) != required:
                raise ValueError(f"expected fit/tune/confirm partitions, got {sorted(partitions)}")
            raw_splits = {
                "train": partitions["fit"],
                "val": partitions["tune"],
                "test": partitions["confirm"],
            }
        self.refs: dict[str, list[ComplexRef]] = {name: [] for name in ("train", "val", "test")}
        wanted = {sample_id: split for split in self.refs for sample_id in raw_splits[split]}
        if len(wanted) != sum(len(raw_splits[x]) for x in self.refs):
            raise ValueError("split overlap or duplicate sample IDs")

        found: dict[str, ComplexRef] = {}
        for path in sorted(cache_root.glob("*.pt")):
            state = torch.load(path, map_location="cpu", weights_only=False)
            if not state.get("complete", False):
                continue
            if state.get("protocol_hash") != config["cache_protocol_hash"]:
                continue
            sample = state.get("sample", {})
            sample_id = str(sample.get("id", ""))
            if sample_id not in wanted:
                continue
            if "protein" not in sample or "rna" not in sample:
                raise ValueError(f"{sample_id}: expected a protein-RNA complex")
            p_len = int(sample["protein"]["coords"].shape[0])
            r_len = int(sample["rna"]["coords"].shape[0])
            if p_len < 1 or r_len < 1:
                raise ValueError(f"{sample_id}: empty protein or RNA component")
            if sample_id in found:
                raise ValueError(f"duplicate complete cache sample: {sample_id}")
            found[sample_id] = ComplexRef(wanted[sample_id], sample_id, path, p_len + r_len)

        missing = sorted(set(wanted) - set(found))
        if missing:
            raise ValueError(f"missing {len(missing)} complex caches; first={missing[:5]}")
        for split in self.refs:
            self.refs[split] = [found[sample_id] for sample_id in raw_splits[split]]

    def _tokens(self, local: torch.Tensor, alphabet: str) -> torch.Tensor:
        names = [alphabet[int(index)] for index in local.tolist()]
        if alphabet == LOCAL_AA:
            names = [AA1_TO_3[name] for name in names]
        return torch.tensor([self.metadata.restype_to_int[name] for name in names], dtype=torch.long)

    def _molecule(self, state: dict[str, Any], kind: str) -> tuple[torch.Tensor, ...]:
        molecule = state["sample"][kind]
        coords = torch.as_tensor(molecule["coords"], dtype=torch.float32)
        atom_mask = torch.as_tensor(molecule["atom_mask"], dtype=torch.bool)
        if coords.shape[1:] != (len(LOCAL_ATOMS), 3) or atom_mask.shape != coords.shape[:2]:
            raise ValueError(f"{state['sample']['id']}: invalid {kind} coordinate shape")
        X = torch.zeros((coords.shape[0], len(self.metadata.atom_dict), 3), dtype=torch.float32)
        X_m = torch.zeros((coords.shape[0], len(self.metadata.atom_dict)), dtype=torch.int32)
        local_index = {name: index for index, name in enumerate(LOCAL_ATOMS)}
        for name, target_index in self.metadata.atom_dict.items():
            if name in local_index:
                source_index = local_index[name]
                X[:, target_index] = coords[:, source_index]
                X_m[:, target_index] = atom_mask[:, source_index].to(torch.int32)
        sequence_key = "p_seq" if kind == "protein" else "r_seq"
        alphabet = LOCAL_AA if kind == "protein" else LOCAL_RNA
        S = self._tokens(torch.as_tensor(state["sample"][sequence_key]), alphabet)
        labels = torch.as_tensor(molecule["chain_labels"], dtype=torch.long)
        indices = torch.as_tensor(molecule["residue_idx"], dtype=torch.int32)
        return X, X_m, S, indices, labels

    def get(self, ref: ComplexRef) -> tuple[dict[str, Any], torch.Tensor]:
        state = torch.load(ref.path, map_location="cpu", weights_only=False)
        p = self._molecule(state, "protein")
        r = self._molecule(state, "rna")
        p_len, r_len = p[0].shape[0], r[0].shape[0]
        r_labels = r[4] + int(p[4].max().item()) + 1
        length = p_len + r_len
        zero_i32 = torch.zeros(length, dtype=torch.int32)
        zero_i64 = torch.zeros(length, dtype=torch.long)
        protein_mask = torch.cat((torch.ones(p_len, dtype=torch.int32), torch.zeros(r_len, dtype=torch.int32)))
        rna_mask = 1 - protein_mask
        out = {
            "X": torch.cat((p[0], r[0])),
            "X_m": torch.cat((p[1], r[1])),
            "S": torch.cat((p[2], r[2])),
            "R_idx": torch.cat((p[3], r[3])),
            "chain_labels": torch.cat((p[4], r_labels)),
            "protein_mask": protein_mask,
            "dna_mask": zero_i32.clone(),
            "rna_mask": rna_mask,
            "R_polymer_type": torch.cat((
                torch.full((p_len,), self.metadata.polytype_to_int["PP"], dtype=torch.long),
                torch.full((r_len,), self.metadata.polytype_to_int["RNA"], dtype=torch.long),
            )),
            "interface_mask": zero_i32.clone(),
            "base_pair_mask": zero_i32.clone(),
            "base_pair_index": zero_i64.clone(),
            "canonical_base_pair_mask": zero_i32.clone(),
            "canonical_base_pair_index": zero_i64.clone(),
            "aligned_ppm": torch.zeros((length, len(self.metadata.restype_to_int)), dtype=torch.float64),
            "ppm_mask": zero_i32.clone(),
            "structure_path": str(ref.path),
            "assembly_id": ref.sample_id,
            "_sample_id": ref.sample_id,
            "_rna_id": ref.sample_id,
            "_entry_index": -1,
            "_conformer_index": 0,
        }
        return out, torch.tensor(length, dtype=torch.long)

    def iter_refs(self, split: str) -> Iterable[ComplexRef]:
        return self.refs[split]

    def counts(self) -> dict[str, int]:
        return {split: len(refs) for split, refs in self.refs.items()}

    def expected_rna_counts(self) -> dict[str, int]:
        return self.counts()

    def write_audit(self, output_dir: Path) -> dict[str, Any]:
        output_dir.mkdir(parents=True, exist_ok=True)
        counts = {"complexes": self.counts(), "protocol_hash": self.config["cache_protocol_hash"]}
        (output_dir / "counts.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
        return counts


def load_complex_store(config: dict[str, Any]) -> ComplexCacheStore:
    return ComplexCacheStore(
        resolve_project_path(config["cache_root"]),
        resolve_project_path(config["split_path"]),
        config,
    )
