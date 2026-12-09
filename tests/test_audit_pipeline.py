from __future__ import annotations

import csv
import json
from pathlib import Path

import torch

from prmpnn_benchmark.audit import _altloc_sort_key, run_dataset_audit


def test_altloc_primary_conformer_precedes_higher_occupancy():
    assert _altloc_sort_key("A", 0.4) < _altloc_sort_key("B", 0.6)
    assert _altloc_sort_key("\x00", 0.2) < _altloc_sort_key("A", 0.9)


def _payload(complex_id: str, p: dict, r: dict) -> dict:
    atoms_p = []
    for i in range(len(p["coords"])):
        atoms_p.append({"names":["N", "CA", "C", "O"],
                        "xyz":p["coords"][i, [0, 1, 2, 3]].clone(), "valid":True})
    atoms_r = []
    for i in range(len(r["coords"])):
        atoms_r.append({"names":["P", "C4'", "C1'"],
                        "xyz":r["coords"][i, [6, 9, 15]].clone(), "valid":True})
    return {
        "complete": True,
        "protocol_hash": "synthetic",
        "sample": {"id": complex_id, "p_seq": torch.arange(len(p["coords"])) % 20,
                   "r_seq": torch.arange(len(r["coords"])) % 4,
                   "protein": p, "rna": r},
        "atoms": {"protein": atoms_p, "rna": atoms_r},
        "labels": {"protein": torch.arange(len(p["coords"])) % 20,
                   "rna": torch.arange(len(r["coords"])) % 4,
                   "protein_interface": torch.zeros(len(p["coords"]), dtype=torch.bool),
                   "rna_interface": torch.zeros(len(r["coords"]), dtype=torch.bool)},
        "provenance": {"builder":"test", "source":complex_id, "interface":"legacy_6A",
                       "native_tokens_model_visible":False},
    }


def test_dataset_audit_emits_complete_machine_readable_contract(tmp_path: Path, synthetic_complex) -> None:
    p, r = synthetic_complex
    dataset = tmp_path / "complexes"
    splits = {"train":["TRAIN-1"], "val":["VAL-1"], "test":["TEST-1"]}
    for split, ids in splits.items():
        (dataset / split).mkdir(parents=True)
        torch.save(_payload(ids[0], p, r), dataset / split / f"{ids[0]}.pt")
    split_path = tmp_path / "splits.json"
    split_path.write_text(json.dumps(splits))
    output = tmp_path / "audit"
    result = run_dataset_audit(dataset, split_path, output, workers=1,
                               project_root=tmp_path, full_file_hash=True)
    required = {
        "dataset_lock.json", "split_integrity_audit.csv", "duplicate_groups.csv",
        "complex_manifest.csv", "chain_manifest.csv", "interface_manifest.csv",
        "preprocess_qc.csv", "baseline_registry.csv", "deprecated_baselines.csv",
        "baseline_split_reconciliation.csv", "pretraining_overlap_audit.csv",
        "rna_prior_overlap_audit.csv", "split_hashes.json", "benchmark_sample_manifest.csv",
    }
    assert required.issubset({p.name for p in output.iterdir()})
    lock = json.loads((output / "dataset_lock.json").read_text())
    assert lock["split_counts"] == {"train":1, "val":1, "test":1}
    assert lock["interface_eval_rule"] == "native all-heavy-atom distance < 5.0 Angstrom"
    with (output / "complex_manifest.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 3
    assert all(row["parse_status"] == "PASS" for row in rows)
    with (output / "deprecated_baselines.csv").open() as handle:
        deprecated = list(csv.DictReader(handle))
    assert {r["baseline_id"] for r in deprecated} == {
        "ligandmpnn_retrained_same_data", "na_mpnn_retrained_same_data"}
    assert result["processed"] == 3

