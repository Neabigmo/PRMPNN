from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

from canonical_structure import (
    apply_canonical_protein_mapping,
    build_canonical_protein_mapping,
    mapping_audit_record,
)
from ligand_parser import parse_ligand_structure


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-dir", default="baselines/common")
    parser.add_argument("--output", default="baselines/ligandmpnn/run_seed0")
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--val-interval", type=int, default=500)
    parser.add_argument("--smoke-count", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "third_party/LigandMPNN"))
    from data_utils import featurize, parse_PDB
    from data_utils import element_list
    from model_utils import ProteinMPNN

    rows = [json.loads(line) for line in (root / args.manifest_dir / "train.jsonl").open()]
    val_rows = [json.loads(line) for line in (root / args.manifest_dir / "val.jsonl").open()]
    if args.smoke_count:
        rows, val_rows = rows[:args.smoke_count], val_rows[:max(1, args.smoke_count // 2)]
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = ProteinMPNN(node_features=128, edge_features=128, hidden_dim=128,
                        num_encoder_layers=3, num_decoder_layers=3,
                        k_neighbors=32, device=device, atom_context_num=16,
                        model_type="ligand_mpnn").to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    out = root / args.output; out.mkdir(parents=True, exist_ok=True)
    best = float("inf"); log = out / "train.jsonl"
    mapping_cache = {}
    payload_cache = {}
    parser_mode_cache = {}
    mapping_log = out / "mapping_audit.jsonl"
    state = {"seed": args.seed, "model": "official LigandMPNN architecture",
             "random_initialization": True, "manifest": str(root / args.manifest_dir),
             "test_accessed": False,
             "canonical_mapping": "payload CA-coordinate chain assignment; all non-protein atoms retained",
             "invalid_pre_fix_runs_excluded": True}
    (out / "PROVENANCE.json").write_text(json.dumps(state, indent=2) + "\n")

    def step(row: dict, train: bool) -> float:
        complex_id = row["complex_id"]
        payload = None
        if complex_id not in mapping_cache:
            payload = torch.load(row["payload_path"], map_location="cpu", weights_only=False)
        elif parser_mode_cache.get(complex_id, {}).get("mode") != "official_parse_PDB":
            payload = payload_cache[complex_id]
        parsed, parser_info = parse_ligand_structure(
            parse_PDB, row["structure_path"], payload,
            device, element_list)
        if complex_id not in mapping_cache:
            mapping = build_canonical_protein_mapping(payload, parsed)
            mapping_cache[complex_id] = mapping
            parser_mode_cache[complex_id] = parser_info
            payload_cache[complex_id] = (payload if parser_info["mode"] != "official_parse_PDB" or any(
                assignment.missing_source_residues for assignment in mapping.assignments
            ) else None)
            with mapping_log.open("a") as handle:
                audit = mapping_audit_record(complex_id, mapping)
                audit["parser"] = parser_info
                handle.write(json.dumps(audit) + "\n")
        parsed = apply_canonical_protein_mapping(parsed, mapping_cache[complex_id], payload_cache[complex_id])
        # Only canonical payload protein residues are designed.  Y/Y_m still
        # contain the complete non-protein context from the source structure.
        parsed["chain_mask"] = parsed["mask"].clone()
        features = featurize(parsed, cutoff_for_score=8.0, use_atom_context=True,
                             number_of_ligand_atoms=16, model_type="ligand_mpnn")
        features.update({"batch_size": 1, "randn": torch.randn((1, features["mask"].shape[1]), device=device),
                         "temperature": 1.0, "symmetry_residues": [[]], "symmetry_weights": [[]]})
        target = features["S"].long()
        valid = (features["mask"] * features["chain_mask"] * (target != 20)).bool()
        output = model.score(features, use_sequence=False)
        loss = torch.nn.functional.nll_loss(output["log_probs"].transpose(1, 2), target, reduction="none")
        loss = loss[valid].mean()
        if train:
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
        return float(loss.detach())

    for step_index in range(1, args.steps + 1):
        model.train(); row = rows[(step_index - 1) % len(rows)]
        train_loss = step(row, True)
        record = {"step": step_index, "train_nll": train_loss, "test_accessed": False}
        if step_index % args.val_interval == 0 or step_index == args.steps:
            model.eval()
            with torch.no_grad():
                losses = [step(row, False) for row in val_rows]
            val_loss = float(np.mean(losses)); record["val_nll"] = val_loss
            payload = {"model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                       "step": step_index, "seed": args.seed, "val_nll": val_loss, **state}
            torch.save(payload, out / "last.pt")
            if val_loss < best:
                best = val_loss; torch.save(payload, out / "best.pt")
        with log.open("a") as handle: handle.write(json.dumps(record) + "\n")
        if step_index % 10 == 0: print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
