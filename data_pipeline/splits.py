import ast
import csv
import gzip
import hashlib
import json
from pathlib import Path

import torch


class SplitManifests:
    def __init__(self, root, test_checkpoint=None):
        self.root = Path(root)
        self.checkpoint = None
        if test_checkpoint is not None:
            checkpoint = Path(test_checkpoint)
            seal_file = checkpoint.parent / "validation_seal.json"
            seal = json.loads(seal_file.read_text())
            digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            if (checkpoint.name != "prmpnn.pt" or seal["split"] != "val" or
                    seal["source_count"] != 205 or seal["sha256"] != digest):
                raise PermissionError("Test-205 requires the Val-205 sealed prmpnn.pt checkpoint and matching SHA-256.")
            self.checkpoint = checkpoint
        self.manifest = self.root / "data/splits"

    def rows(self, split):
        if split not in {"train", "val", "test"}:
            raise ValueError(f"unknown split: {split}")
        if split == "test" and self.checkpoint is None:
            raise PermissionError("Test-205 requires a validation-selected checkpoint.")
        expected = {"train": 1641, "val": 205, "test": 205}[split]
        file = self.manifest / f"{split}.jsonl"
        if not file.exists():
            file = self.root / "baselines/common" / file.name
        rows = [json.loads(line) for line in file.read_text().splitlines() if line.strip()]
        ids = [row["complex_id"] for row in rows]
        if len(ids) != expected or len(set(ids)) != expected:
            raise ValueError(f"{split} expected {expected} unique complexes, got {len(set(ids))}")
        with (self.manifest / "component_manifest.csv").open(newline="") as stream:
            expected_ids = {row["complex_id"] for row in csv.DictReader(stream) if row["split"] == split}
        if set(ids) != expected_ids:
            raise ValueError(f"{split} membership differs from component manifest")
        return ids

    def components(self):
        with (self.manifest / "component_manifest.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        component_splits = {}
        by_id = {}
        for row in rows:
            split, component, cid = row["split"], row["component_id"], row["complex_id"]
            if component_splits.setdefault(component, split) != split or cid in by_id:
                raise ValueError(f"duplicate/overlapping split component: {component}")
            by_id[cid] = component
        if self.checkpoint is None:
            return {cid: c for cid, c in by_id.items() if component_splits[c] != "test"}
        return by_id

    def path(self, split, complex_id):
        if split == "test" and self.checkpoint is None:
            raise PermissionError("Test-205 requires a validation-selected checkpoint.")
        return self.root / "data/complexes" / split / f"{complex_id}.pt"


    def interface_labels(self, split):
        """Read precomputed audit labels. Geometry never enters this path."""
        ids = set(self.rows(split))
        file = self.manifest / "interface_manifest.csv"
        compressed = file.with_suffix(".csv.gz")
        if file.exists():
            records = file.open(newline="")
        elif compressed.exists():
            records = gzip.open(compressed,"rt",newline="")
        else:
            raise FileNotFoundError(f"audited interface labels missing: {file}")
        result = {}
        with records as stream:
            for row in csv.DictReader(stream):
                if row["split"] != split or row["complex_id"] not in ids:
                    continue
                if row["complex_id"] in result:
                    raise ValueError("Duplicate interface labels")
                if float(row["threshold_angstrom"]) != 5.0:
                    raise ValueError("unexpected interface label threshold")
                interface = tuple(torch.tensor(ast.literal_eval(row[f"{side}_interface_mask"]), dtype=torch.bool)
                                  for side in ("protein", "rna"))
                base = row.get("rna_base_readout_4A")
                result[row["complex_id"]] = (interface, torch.tensor(ast.literal_eval(base), dtype=torch.bool) if base else None)
        if set(result) != ids:
            raise ValueError(f"missing audited labels for {split}")
        return result
