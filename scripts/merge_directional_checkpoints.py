"""Combine independently selected clean-bilateral directional heads."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path

import torch


PREFIXES = {
    "clean_bilateral": ("core.protein_from_rna.", "core.rna_from_protein."),
    "minimal_bilateral": ("core.protein_head.", "core.rna_head."),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protein-checkpoint", required=True)
    parser.add_argument("--rna-checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--compatible-rna-corrector-only", action="store_true",
        help=("Permit a legacy minimal-bilateral RNA checkpoint whose only "
              "state-schema difference is the gate. Copy shape-compatible "
              "RNA corrector tensors while retaining the destination gate."))
    args = parser.parse_args()

    protein_path = Path(args.protein_checkpoint)
    rna_path = Path(args.rna_checkpoint)
    protein = torch.load(protein_path, map_location="cpu", weights_only=False)
    rna = torch.load(rna_path, map_location="cpu", weights_only=False)
    architectures = [payload.get("config", {}).get("model", {}).get("architecture")
                     for payload in (protein, rna)]
    if architectures[0] != architectures[1] or architectures[0] not in PREFIXES:
        raise RuntimeError(f"incompatible directional architectures: {architectures}")
    protein_prefix, rna_prefix = PREFIXES[architectures[0]]
    if protein.get("split_hash") != rna.get("split_hash"):
        raise RuntimeError("directional checkpoints use different split manifests")
    if protein.get("prior_hashes") != rna.get("prior_hashes"):
        raise RuntimeError("directional checkpoints use different frozen priors")
    protein_state, rna_state = protein["model"], rna["model"]
    if protein_state.keys() != rna_state.keys() and not args.compatible_rna_corrector_only:
        raise RuntimeError("directional checkpoint state keys differ")
    shared = [key for key in protein_state if key in rna_state
              if not (key.startswith(protein_prefix) or key.startswith(rna_prefix))]
    mismatched = [key for key in shared
                  if not torch.equal(protein_state[key], rna_state[key])]
    if mismatched:
        raise RuntimeError(f"shared fixed representation differs: {mismatched[:5]}")

    merged = deepcopy(protein)
    if args.compatible_rna_corrector_only:
        if architectures[0] != "minimal_bilateral":
            raise RuntimeError("compatible corrector migration is minimal_bilateral-only")
        transferable = [
            key for key, value in protein_state.items()
            if key.startswith(rna_prefix)
            and ".gate." not in key
            and key in rna_state
            and rna_state[key].shape == value.shape
        ]
        if not transferable:
            raise RuntimeError("no shape-compatible RNA corrector tensors found")
        merged["model"] = dict(protein_state)
        for key in transferable:
            merged["model"][key] = rna_state[key]
    else:
        transferable = [key for key in protein_state if key.startswith(rna_prefix)]
        merged["model"] = {
            key: (rna_state[key] if key.startswith(rna_prefix) else value)
            for key, value in protein_state.items()
        }
    # Joint fine-tuning always creates fresh independent optimizers.  Keeping
    # one direction's Adam moments would give it an undocumented advantage.
    merged["optimizer"] = {}
    merged["step"] = 0
    merged["config"] = deepcopy(protein["config"])
    merged["config"].setdefault("training", {})["phase"] = "merged_directional_init"
    merged["directional_sources"] = {
        "protein_from_rna": str(protein_path),
        "rna_from_protein": str(rna_path),
        "protein_step": int(protein.get("step", -1)),
        "rna_step": int(rna.get("step", -1)),
        "protein_validation": protein.get("best_validation", {}),
        "rna_validation": rna.get("best_validation", {}),
        "rna_transferred_tensors": transferable,
        "retained_destination_gate": bool(args.compatible_rna_corrector_only),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    torch.save(merged, temporary)
    temporary.replace(output)
    output.with_suffix(output.suffix + ".json").write_text(json.dumps(
        merged["directional_sources"], indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
