"""Score the corrected from-scratch official NA-MPNN checkpoint on Val.

The upstream ``forward`` samples a fresh random decode order and conflates
structure validity with the design mask.  This adapter keeps its official
encoder/decoder modules, but constructs the benchmark's fixed global order
explicitly and masks partner sequence only for the geometry-only condition.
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


def _score_with_fixed_order(model, feature: dict, design_mask: torch.Tensor,
                            ranks: torch.Tensor, mask_partner: torch.Tensor) -> torch.Tensor:
    """Run the official NA-MPNN modules with a deterministic causal order."""
    from na_model_utils import cat_neighbors_nodes, gather_nodes, gather_edges

    feature = dict(feature)
    feature["S"] = feature["S"].clone()
    if mask_partner.any():
        feature["S"][0, mask_partner] = model.mask_token
    X = feature["X"]
    full_mask = feature["mask"].float()
    R_idx = feature["R_idx"]
    chain_labels = feature["chain_labels"]
    V, E, E_idx = model.features(feature)
    h_V = model.W_v(V)
    h_E = model.W_e(E)
    mask_attend = gather_nodes(full_mask.unsqueeze(-1), E_idx).squeeze(-1)
    mask_attend = full_mask.unsqueeze(-1) * mask_attend
    for layer in model.encoder_layers:
        h_V, h_E = layer(h_V, h_E, E_idx, full_mask, mask_attend)

    h_S = model.W_s(feature["S"])
    h_ES = cat_neighbors_nodes(h_S, h_E, E_idx)
    h_EX_encoder = cat_neighbors_nodes(torch.zeros_like(h_S), h_E, E_idx)
    h_EXV_encoder = cat_neighbors_nodes(h_V, h_EX_encoder, E_idx)

    # Fixed/context residues are decoded first; design residues follow the
    # exact combined rank supplied by make_global_decode_ranks.
    order_value = torch.where(design_mask[None].bool(), ranks[None].float() + 1.0,
                              torch.zeros_like(ranks[None].float()))
    decoding_order = torch.argsort(order_value, dim=-1)
    permutation = torch.nn.functional.one_hot(
        decoding_order, num_classes=full_mask.shape[1]).float()
    order_mask_backward = torch.einsum(
        "ij,biq,bjp->bqp",
        1 - torch.triu(torch.ones(full_mask.shape[1], full_mask.shape[1],
                                  device=full_mask.device)),
        permutation, permutation)
    mask_attend = torch.gather(order_mask_backward, 2, E_idx).unsqueeze(-1)
    mask_1d = full_mask.view(full_mask.shape[0], full_mask.shape[1], 1, 1)
    mask_bw = mask_1d * mask_attend
    mask_fw = mask_1d * (1.0 - mask_attend)
    h_EXV_encoder_fw = mask_fw * h_EXV_encoder
    for layer in model.decoder_layers:
        h_ESV = cat_neighbors_nodes(h_V, h_ES, E_idx)
        h_ESV = mask_bw * h_ESV + h_EXV_encoder_fw
        h_V = layer(h_V, h_ESV, full_mask)
    logits = model.W_out(h_V)
    return torch.nn.functional.log_softmax(logits, dim=-1)[0]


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
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = root / config_path
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    from prmpnn_benchmark.audit import (interface_contact_pairs_from_payload,
                                        interface_masks_from_payload)
    from prmpnn_benchmark.data import backbone_from_payload, load_payload
    from prmpnn_benchmark.geometry import build_safe_graph
    from prmpnn_benchmark.metrics import evaluate_side, summarize_complex_metrics
    from prmpnn_benchmark.prior import FrozenMPNNWrapper
    from prmpnn_benchmark.tasks import make_design_masks, make_global_decode_ranks
    from pri import priors
    from train_na_mpnn import CanonicalDataset, _BENCH_TO_NA
    from train_prmpnn import _prepare
    from evaluate_prmpnn import _plan

    rows = _load_jsonl(root / args.manifest_dir / f"{args.split}.jsonl")
    if args.count:
        rows = rows[:args.count]
    if not rows:
        raise ValueError("no manifest rows selected")
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    pp, rp = priors.load(str(device))
    upstream_root = root / "third_party/NA-MPNN"
    if str(upstream_root) not in sys.path:
        sys.path.insert(0, str(upstream_root))
    import cifutils, na_data_utils, na_model_utils, pdbutils
    na_data_utils.cifutils, na_data_utils.pdbutils = cifutils, pdbutils
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_absolute():
        checkpoint_path = root / checkpoint_path
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    source = CanonicalDataset(na_data_utils)
    d = source.dataset
    model = na_model_utils.ProteinMPNN(
        node_features=128, edge_features=128, hidden_dim=128,
        num_encoder_layers=3, num_decoder_layers=3, k_neighbors=32,
        dropout=0.1, atom_dict=d.atom_dict, restype_to_int=d.restype_to_int,
        polytype_to_int=d.polytype_to_int, protein_augment_eps=0.0,
        dna_augment_eps=0.0, rna_augment_eps=0.0, decode_protein_first=0,
        na_ref_atom="C1'", include_pred_na_N=1, device=device,
        vocab=33, num_letters=33).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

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
    feature_cache: dict[str, dict] = {}
    for item in plan:
        row = item["row"]
        batch = _prepare(row, item["task_type"], item["mask_mode"],
                         item["partner_condition"], item["decode_policy"],
                         item["seed"], config, pp, rp, device, modules)
        if not batch["protein_design"].any() and not batch["rna_design"].any():
            continue
        complex_id = batch["complex_id"]
        if complex_id not in feature_cache:
            was_mapped = complex_id in source.mapping_records
            loaded = source.load(row)
            if not was_mapped:
                mapping_audits.append(source.mapping_records[complex_id])
            feature_cache[complex_id] = na_model_utils.featurize(
                [loaded], d.polytype_to_int, d.restype_to_int, d.atom_dict, device)
        feature = feature_cache[complex_id]
        design_mask = torch.cat([batch["protein_design"], batch["rna_design"]]).to(device)
        ranks = torch.cat([batch["protein_rank"], batch["rna_rank"]]).to(device)
        p_len = len(batch["protein_target"])
        r_len = len(batch["rna_target"])
        if feature["S"].shape[1] != p_len + r_len:
            raise RuntimeError(f"canonical length mismatch for {complex_id}: "
                               f"{feature['S'].shape[1]} != {p_len + r_len}")
        mask_partner = torch.zeros_like(design_mask)
        if item["partner_condition"] == "geometry_only":
            if item["task_type"] == "protein_only":
                mask_partner[p_len:] = True
            elif item["task_type"] == "rna_only":
                mask_partner[:p_len] = True
        with torch.no_grad():
            log_probs = _score_with_fixed_order(model, feature, design_mask,
                                                 ranks, mask_partner)
        # NA-MPNN shares DA/DC/DG/DT tokens with RNA A/C/G/U.  Protein columns
        # are explicitly reordered into the benchmark alphabet.
        protein_cols = _BENCH_TO_NA[:20].to(device)
        rna_cols = torch.tensor([d.restype_to_int["A"], d.restype_to_int["C"],
                                 d.restype_to_int["G"], d.restype_to_int["U"]],
                                dtype=torch.long, device=device)
        metadata = {"task_type": item["task_type"], "mask_mode": item["mask_mode"],
                    "partner_condition": item["partner_condition"],
                    "decode_policy": item["decode_policy"], "split": args.split,
                    "atom_policy": "official_full_atom_context",
                    "inference_mode": "teacher_forced",
                    "partner_sequence": "conditioned_by_fixed_order_and_MAS"}
        if batch["protein_design"].any():
            records.extend(evaluate_side(
                "na_mpnn_retrained_official", complex_id, "protein",
                log_probs[:p_len, protein_cols], batch["protein_target"],
                batch["protein_design"], batch["protein_interface"], **metadata))
        if batch["rna_design"].any():
            records.extend(evaluate_side(
                "na_mpnn_retrained_official", complex_id, "rna",
                log_probs[p_len:p_len + r_len, rna_cols], batch["rna_target"],
                batch["rna_design"], batch["rna_interface"], **metadata))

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
        "input_semantics": "official NA-MPNN full-backbone context with fixed-order causal decoder",
        "checkpoint": str(checkpoint_path), "checkpoint_step": checkpoint.get("step"),
        "checkpoint_test_accessed": checkpoint.get("test_accessed", False),
        "created_at_utc": datetime.now(timezone.utc).isoformat()}, indent=2) + "\n",
                         encoding="utf-8")
    print(json.dumps({"status": "PASS", "split": args.split,
                      "n_complexes": len(rows), "n_plan_entries": len(plan),
                      "n_records": len(records), "output": str(output)}, indent=2))


if __name__ == "__main__":
    main()
