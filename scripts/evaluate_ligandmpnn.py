"""Score the corrected from-scratch official LigandMPNN checkpoint on Val.

This is deliberately separate from ``evaluate_prmpnn.py`` until the upstream
adapter passes its own smoke.  It uses the same locked plan construction and
canonical payload ordering, but records the upstream model's full-atom
structure context explicitly: LigandMPNN receives no partner sequence.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch
import yaml


def _load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _score_features(model, features: dict, ranks: torch.Tensor) -> torch.Tensor:
    """Run official score with the benchmark design positions/order."""
    design = features["chain_mask"][0].bool()
    randn = torch.zeros((1, len(design)), device=design.device)
    randn[0, design] = ranks[design].float() + 1.0
    features = dict(features)
    features.update({"batch_size": 1, "randn": randn,
                     "temperature": 1.0, "symmetry_residues": [[]],
                     "symmetry_weights": [[]]})
    output = model.score(features, use_sequence=False)
    # Official LigandMPNN has an explicit X class at index 20.  The benchmark
    # excludes X at metric time, so retain the canonical 20 residue logits.
    return output["logits"][0, :, :20]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest-dir", default="baselines/common")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--count", type=int, default=0)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=20261111)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--allow-test", action="store_true")
    args = parser.parse_args()
    if args.split == "test" and not args.allow_test:
        raise RuntimeError("Test evaluation is locked")

    root = Path(__file__).resolve().parents[1]
    scripts_root = root / "scripts"
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    if str(scripts_root) not in sys.path:
        sys.path.insert(0, str(scripts_root))
    upstream_root = root / "third_party/LigandMPNN"
    if str(upstream_root) not in sys.path:
        sys.path.insert(0, str(upstream_root))
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = root / config_path
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    from canonical_structure import (apply_canonical_protein_mapping,
                                     build_canonical_protein_mapping,
                                     mapping_audit_record)
    from data_utils import element_list, featurize, parse_PDB
    from ligand_parser import parse_ligand_structure
    from prmpnn_benchmark.audit import (interface_contact_pairs_from_payload,
                                        interface_masks_from_payload)
    from prmpnn_benchmark.data import backbone_from_payload, load_payload
    from prmpnn_benchmark.geometry import build_safe_graph
    from prmpnn_benchmark.metrics import evaluate_side, summarize_complex_metrics
    from prmpnn_benchmark.prior import FrozenMPNNWrapper
    from prmpnn_benchmark.tasks import make_design_masks, make_global_decode_ranks
    from pri import priors
    from train_prmpnn import _prepare
    from evaluate_prmpnn import MASKS, TASKS, _plan

    # Import the pinned upstream implementation, not a replacement model.
    from model_utils import ProteinMPNN

    rows = _load_jsonl(root / args.manifest_dir / f"{args.split}.jsonl")
    if args.count:
        rows = rows[:args.count]
    if not rows:
        raise ValueError("no manifest rows selected")
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_absolute():
        checkpoint_path = root / checkpoint_path
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = ProteinMPNN(node_features=128, edge_features=128, hidden_dim=128,
                        num_encoder_layers=3, num_decoder_layers=3,
                        k_neighbors=32, device=device, atom_context_num=16,
                        model_type="ligand_mpnn").to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    pp, rp = priors.load(str(device))
    modules = {"load_payload": load_payload,
               "backbone_from_payload": backbone_from_payload,
               "make_design_masks": make_design_masks,
               "make_global_decode_ranks": make_global_decode_ranks,
               "build_safe_graph": build_safe_graph,
               "FrozenMPNNWrapper": FrozenMPNNWrapper,
               "interface_masks_from_payload": interface_masks_from_payload,
               "interface_contact_pairs_from_payload": interface_contact_pairs_from_payload}
    plan = _plan(rows, args.seed)
    records: list[dict] = []
    mapping_audits: list[dict] = []
    cache: dict[str, dict] = {}
    for item in plan:
        row = item["row"]
        batch = _prepare(row, item["task_type"], item["mask_mode"],
                         item["partner_condition"], item["decode_policy"],
                         item["seed"], config, pp, rp, device, modules)
        if not batch["protein_design"].any():
            continue
        complex_id = batch["complex_id"]
        if complex_id not in cache:
            payload = load_payload(row["payload_path"])
            parsed, parser_info = parse_ligand_structure(
                parse_PDB, row["structure_path"], payload, device, element_list)
            mapping = build_canonical_protein_mapping(payload, parsed)
            payload_for_apply = payload if parser_info["mode"] != "official_parse_PDB" or any(
                assignment.missing_source_residues for assignment in mapping.assignments) else None
            parsed = apply_canonical_protein_mapping(parsed, mapping, payload_for_apply)
            cache[complex_id] = {"parsed": parsed, "mapping": mapping,
                                 "parser": parser_info}
            audit = mapping_audit_record(complex_id, mapping)
            audit["parser"] = parser_info
            mapping_audits.append(audit)
        parsed = cache[complex_id]["parsed"]
        parsed = dict(parsed)
        # ``chain_mask`` is the exact benchmark protein design mask; ``mask``
        # remains the full observed structure so fixed residues are context.
        parsed["chain_mask"] = batch["protein_design"].detach().to(device).float()
        features = featurize(parsed, cutoff_for_score=8.0,
                              use_atom_context=True, number_of_ligand_atoms=16,
                              model_type="ligand_mpnn")
        with torch.no_grad():
            logits = _score_features(model, features, batch["protein_rank"])
        if logits.shape[0] != batch["protein_target"].shape[0]:
            raise RuntimeError(f"canonical length mismatch for {complex_id}: "
                               f"{logits.shape[0]} != {len(batch['protein_target'])}")
        metadata = {"task_type": item["task_type"], "mask_mode": item["mask_mode"],
                    "partner_condition": item["partner_condition"],
                    "decode_policy": item["decode_policy"], "split": args.split,
                    "atom_policy": "official_full_atom_context",
                    "inference_mode": "teacher_forced",
                    "partner_sequence": "not_consumed_by_LigandMPNN"}
        with torch.no_grad():
            records.extend(evaluate_side(
                "ligandmpnn_retrained_official", complex_id, "protein", logits,
                batch["protein_target"], batch["protein_design"],
                batch["protein_interface"], **metadata))

    output = root / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({
        "status": "PASS", "split": args.split,
        "test_accessed": args.split == "test", "n_complexes": len(rows),
        "n_plan_entries": len(plan), "n_metric_records": len(records),
        "records": records, "mapping_audits": mapping_audits,
        "summary": summarize_complex_metrics(records),
        "metric_semantics": {"nll": "teacher-forced conditional negative log likelihood",
                             "recovery": "teacher-forced per-position argmax accuracy",
                             "sequence_recovery": "not produced by this scorer"},
        "input_semantics": "official LigandMPNN full-atom context; no partner sequence",
        "checkpoint": str(checkpoint_path), "checkpoint_step": checkpoint.get("step"),
        "checkpoint_test_accessed": checkpoint.get("test_accessed", False),
        "created_at_utc": datetime.now(timezone.utc).isoformat()}, indent=2) + "\n",
                         encoding="utf-8")
    print(json.dumps({"status": "PASS", "split": args.split,
                      "n_complexes": len(rows), "n_plan_entries": len(plan),
                      "n_records": len(records), "output": str(output)}, indent=2))


if __name__ == "__main__":
    main()
