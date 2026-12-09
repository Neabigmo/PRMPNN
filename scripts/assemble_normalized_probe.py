"""Package Train-only probe parameters for exact causal rollout diagnostics."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch
import yaml


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--audit", required=True)
    parser.add_argument("--protein-only", action="store_true",
                        help="Leave RNA exactly at its frozen prior after independent Train rejection")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    from prmpnn_benchmark.geometry import FEATURE_DIM
    from prmpnn_benchmark.normalized_geometry import NormalizedGeometryAdapter

    run = Path(args.run_dir)
    audit_path = Path(args.audit)
    audit = json.loads(audit_path.read_text())
    if audit["split"] != "train" or not audit["compact"] or audit["full_atom_probe"]:
        raise ValueError("requires a safe-only compact Train probe")
    config_path = root / "configs/benchmark_normalized_geometry_v1.yaml"
    config = yaml.safe_load(config_path.read_text())
    model = NormalizedGeometryAdapter(
        128, 128, FEATURE_DIM,
        protein_correction_radius_angstrom=float(
            config["model"]["protein_correction_radius_angstrom"]),
        rna_correction_radius_angstrom=float(
            config["model"]["rna_correction_radius_angstrom"]))
    for side in ("protein", "rna"):
        payload = torch.load(run / f"{side}_geometry.pt",
                             map_location="cpu", weights_only=False)
        getattr(model, f"{side}_head").load_probe(payload)
    if args.protein_only:
        with torch.no_grad():
            model.rna_head.probe.weight.zero_()
            model.rna_head.probe.bias.zero_()
    provenance = {
        "selection_status": ("protein_only_exploratory_train_held"
                             if args.protein_only else "experimental_train_held_only"),
        "active_sides": ["protein"] if args.protein_only else ["protein", "rna"],
        "test_accessed": False,
        "fit_components": audit["fit_components"],
        "held_train_components": audit["held_train_components"],
        "probe_audit": str(audit_path),
        "probe_code_sha256": audit["code_sha256"],
        "input_hashes": {
            "train_manifest": sha256(root / "baselines/common/train.jsonl"),
            "component_manifest": sha256(root / "data/split/component_manifest.csv"),
            "protein_probe": sha256(run / "protein_geometry.pt"),
            "rna_probe": sha256(run / "rna_geometry.pt"),
        },
    }
    checkpoint = run / ("protein_only_experimental.pt" if args.protein_only
                        else "combined_experimental.pt")
    torch.save({"model": model.state_dict(), "step": audit["epochs"],
                "config": config, "hidden_dim": 128,
                "architecture": "normalized_geometry_v1",
                "provenance": provenance}, checkpoint)
    provenance_name = ("PROVENANCE_PROTEIN_ONLY.json" if args.protein_only
                       else "PROVENANCE.json")
    (run / provenance_name).write_text(json.dumps(provenance, indent=2))
    print(json.dumps({"checkpoint": str(checkpoint),
                      "sha256": sha256(checkpoint), "provenance": provenance}))


if __name__ == "__main__":
    main()
