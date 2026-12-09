"""Common teacher-forced evaluator for PRMPNN and the two frozen priors.

The same complex, mask, partner condition, decode policy and causal ranks are
fed to every eligible model. LigandMPNN/NA-MPNN are not silently substituted
here: their separate architecture-specific inference adapters are registered
only after their from-scratch runs pass preflight. This evaluator therefore
provides the clean PRMPNN-vs-ProteinMPNN-vs-RNA-MPNN comparison first.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
import yaml


TASKS = (
    ("protein_only", "geometry_only", "protein_first"),
    ("protein_only", "geometry_only", "protein_first_reverse"),
    ("protein_only", "known_partner", "protein_first"),
    ("protein_only", "known_partner", "protein_first_reverse"),
    ("rna_only", "geometry_only", "rna_first"),
    ("rna_only", "geometry_only", "rna_first_reverse"),
    ("rna_only", "known_partner", "rna_first"),
    ("rna_only", "known_partner", "rna_first_reverse"),
    ("joint", "partial_partner", "protein_first"),
    ("joint", "partial_partner", "protein_first_reverse"),
    ("joint", "partial_partner", "rna_first"),
    ("joint", "partial_partner", "rna_first_reverse"),
    ("joint", "partial_partner", "joint_random"),
    ("joint", "partial_partner", "alternating"),
    ("joint", "partial_partner", "alternating_reverse"),
    ("joint", "partial_partner", "interface_first"),
)
MASKS = ("global", "contiguous", "scattered", "interface_block", "shell_completion")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _plan(rows: list[dict], seed: int) -> list[dict]:
    from prmpnn_benchmark.tasks import stable_seed
    plan = []
    for row in rows:
        for task_type, partner_condition, decode_policy in TASKS:
            for mask_mode in MASKS:
                plan.append({"row": row, "task_type": task_type,
                             "partner_condition": partner_condition,
                             "decode_policy": decode_policy, "mask_mode": mask_mode,
                             "evaluation_seed": seed,
                             "seed": stable_seed("PRMPNN-eval-v1.2", seed,
                                                   row["complex_id"], task_type,
                                                   mask_mode, decode_policy)})
    return plan


def _paired(rows: list[dict], improved: str, baseline: str,
            component_ids: dict[str, str] | None = None) -> list[dict]:
    grouped: dict[tuple, dict[str, float]] = defaultdict(dict)
    keys = ("complex_id", "evaluation_seed", "task_type", "mask_mode",
            "partner_condition", "decode_policy", "side", "region", "metric")
    for row in rows:
        if row["run_id"] not in {improved, baseline}:
            continue
        key = tuple(row.get(name) for name in keys)
        if row["run_id"] in grouped[key]:
            raise ValueError(f"duplicate paired metric row: {key}/{row['run_id']}")
        grouped[key][row["run_id"]] = float(row["value"])
    by_condition: dict[tuple, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list))
    for key, values in grouped.items():
        if improved not in values or baseline not in values:
            continue
        # Positive means PRMPNN is better: lower is better for losses and
        # calibration errors, higher is better for recovery.
        metric = key[-1]
        delta = values[baseline] - values[improved]
        if metric in {"recovery", "sequence_recovery"}:
            delta = values[improved] - values[baseline]
        by_condition[key[2:]][str(key[0])].append(delta)
    output = []
    rng = np.random.default_rng(20261111)
    for condition, by_complex in sorted(by_condition.items(), key=lambda item: str(item[0])):
        ids = sorted(by_complex)
        array = np.asarray([np.mean(by_complex[complex_id])
                            for complex_id in ids], dtype=float)
        if not len(array):
            continue
        if component_ids is None:
            samples = rng.choice(array, size=(2000, len(array)), replace=True)
            boot = samples.mean(axis=1)
            n_components = len(array)
            bootstrap_unit = "complex"
        else:
            clusters: dict[str, list[int]] = defaultdict(list)
            for index, complex_id in enumerate(ids):
                if complex_id not in component_ids:
                    raise ValueError(f"missing component for {complex_id}")
                clusters[component_ids[complex_id]].append(index)
            members = [np.asarray(indices) for indices in clusters.values()]
            draw = rng.integers(len(members), size=(2000, len(members)))
            boot = np.asarray([
                array[np.concatenate([members[index] for index in sample])].mean()
                for sample in draw])
            n_components = len(members)
            bootstrap_unit = "split_component"
        ci_low, ci_high = np.percentile(boot, [2.5, 97.5])
        output.append({"improved_model": improved, "baseline_model": baseline,
                       "task_type": condition[0], "mask_mode": condition[1],
                       "partner_condition": condition[2], "decode_policy": condition[3],
                       "side": condition[4], "region": condition[5], "metric": condition[6],
                       "n_complexes": int(len(array)), "mean_improvement": float(array.mean()),
                       "n_paired_seed_rows": sum(map(len, by_complex.values())),
                       "n_resampling_components": n_components,
                       "bootstrap_unit": bootstrap_unit,
                       "median_improvement": float(np.median(array)),
                       "bootstrap_95ci_low": float(ci_low), "bootstrap_95ci_high": float(ci_high),
                       "fraction_positive": float((array > 0).mean())})
    return output


def _generated_recovery_rows(run_id: str, batch: dict, generated, metadata: dict) -> list[dict]:
    rows = []
    for side in ("protein", "rna"):
        design = batch[f"{side}_design"].bool()
        if not design.any():
            continue
        target = batch[f"{side}_target"]
        sequence = getattr(generated, f"{side}_sequence")
        interface = batch[f"{side}_interface"].bool()
        shell = batch[f"{side}_shell"]
        regions = [("overall", torch.ones_like(design)),
                   ("interface", interface), ("non_interface", ~interface),
                   ("shell_1", shell == 1), ("shell_2", shell == 2),
                   ("shell_3", shell == 3), ("distal", shell >= 4)]
        for region, region_mask in regions:
            selected = design & region_mask
            if not selected.any():
                continue
            rows.append({"run_id": run_id, "complex_id": batch["complex_id"],
                         "side": side, "region": region,
                         "metric": "sequence_recovery",
                         "value": float((sequence[selected] == target[selected]).float().mean()),
                         "n_valid_tokens": int(selected.sum()), **metadata})
    return rows


def _select_interface_sites(candidates: torch.Tensor, count: int,
                            priority_logits: torch.Tensor,
                            native_interface: torch.Tensor | None,
                            mode: str) -> torch.Tensor:
    """Select the interface block for generation.

    ``predicted`` is the formal generation policy.  ``oracle_label`` is an
    intentionally non-formal diagnostic: it uses the evaluation interface
    labels only to rank candidate sites, while retaining the same block size,
    beam search, shell traversal, model checkpoint, and paired metrics.  It
    answers whether a poor priority head is the bottleneck without allowing
    native labels into a reportable benchmark result.
    """
    if mode not in {"predicted", "safe_geometry", "oracle_label"}:
        raise ValueError(f"unknown interface order mode: {mode}")
    if count <= 0 or not len(candidates):
        return candidates[:0]
    if mode == "safe_geometry":
        if native_interface is None:
            raise ValueError("safe_geometry requires identity-neutral geometry labels")
        eligible = candidates[native_interface[candidates].bool()]
        # Geometry defines the admissible set, not an unlimited number of
        # interface sites.  Respect the declared block budget.
        return eligible[:min(count, len(eligible))]
    score = priority_logits[candidates].detach().float()
    if mode == "oracle_label":
        if native_interface is None:
            raise ValueError("oracle_label requires native interface labels")
        # The large finite offset makes native interface sites rank first;
        # priority remains the deterministic tie-breaker within each group.
        score = score + native_interface[candidates].bool().float() * 1_000_000.0
    return candidates[torch.topk(score, min(count, len(candidates))).indices]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest-dir", default="baselines/common")
    parser.add_argument("--split", choices=["train", "val", "test"], default="val")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--mlp-checkpoint", default="",
                        help="Optional trained MLP adapter checkpoint on the same split and objective")
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=20261111)
    parser.add_argument("--seeds", default="",
                        help="Comma-separated evaluation seeds; defaults to config evaluation.seeds")
    parser.add_argument("--count", type=int, default=0)
    parser.add_argument("--complex-start", type=int, default=0,
                        help="Inclusive Val-row start for a source-disjoint evaluation shard")
    parser.add_argument("--complex-stop", type=int, default=0,
                        help="Exclusive Val-row stop for a source-disjoint evaluation shard; 0 means end")
    parser.add_argument("--task-filter",
                        choices=("all", "joint", "protein_only", "rna_only"),
                        default="all",
                        help="Evaluate only the selected existing task family")
    parser.add_argument("--partner-filter",
                        choices=("all", "geometry_only", "known_partner",
                                 "partial_partner"), default="all",
                        help="Restrict the protocol plan without changing task semantics")
    parser.add_argument("--mask-filter", default="all",
                        choices=("all",) + MASKS)
    parser.add_argument("--decode-filter", default="all",
                        choices=("all", "protein_first", "protein_first_reverse",
                                 "rna_first", "rna_first_reverse", "joint_random",
                                 "alternating", "alternating_reverse", "interface_first"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--runtime-stage", choices=("deployment", "checkpoint", "candidate"),
        default="deployment",
        help=("Runtime gate semantics: deployment applies calibrated gates; "
              "checkpoint reproduces the serialized training stage; candidate "
              "opens both gates for an explicitly labelled diagnostic."))
    parser.add_argument("--atom-policy", choices=("safe_only", "fixed_partner_full"), default=None,
                        help="Optional diagnostic geometry policy; fixed_partner_full is not formal")
    parser.add_argument("--generation-output", default="",
                        help="Optional JSONL path for greedy generated sequences and decode traces")
    parser.add_argument("--generation-interface-order",
                        choices=("predicted", "safe_geometry", "oracle_label"),
                        default="predicted",
                        help=("Interface block ranking for generation. 'predicted' is formal; "
                              "'oracle_label' is a label-using diagnostic only and must not "
                              "be used as a benchmark result."))
    parser.add_argument("--generation-protein-fraction", type=float, default=None,
                        help="Override the frozen Train-calibrated protein interface block fraction")
    parser.add_argument("--generation-rna-fraction", type=float, default=None,
                        help="Override the frozen Train-calibrated RNA interface block fraction")
    parser.add_argument("--generation-pair-weight", type=float, default=None,
                        help=("Override the PRMPNN interface-beam pair score for a diagnostic. "
                              "Default uses the configured formal value; this does not affect "
                              "teacher-forced records or the direct-prior control."))
    parser.add_argument("--refinement-sweeps", type=int, default=None,
                        help="Diagnostic override for cyclic interface/shell refinement")
    parser.add_argument("--disable-pair-messages", action="store_true",
                        help="Diagnostic: keep pair heads for auditing but exclude pair messages from sequence logits")
    parser.add_argument("--protein-correction-multiplier", type=float, default=None,
                        help="Diagnostic inference override for the protein residual amplitude")
    parser.add_argument("--rna-correction-multiplier", type=float, default=None,
                        help="Diagnostic inference override for the RNA residual amplitude")
    parser.add_argument("--protein-gate-policy",
                        choices=("probability", "selective"), default=None)
    parser.add_argument("--rna-gate-policy",
                        choices=("probability", "selective"), default=None)
    parser.add_argument("--allow-test", action="store_true")
    args = parser.parse_args()
    if args.split == "test" and not args.allow_test:
        raise RuntimeError("Test evaluation is locked; pass --allow-test only after Val choices are frozen")
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = root / config_path
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if args.atom_policy is not None:
        config["geometry"]["atom_policy"] = args.atom_policy
    if args.disable_pair_messages:
        config["model"]["disable_pair_messages"] = True
    from prmpnn_benchmark import metrics
    from prmpnn_benchmark.adapter import (MLPBaseline, PairwiseDualPriorAdapter,
                                          SparseBidirectionalAdapter)
    from prmpnn_benchmark.audit import (interface_contact_pairs_from_payload,
                                        interface_masks_from_payload)
    from prmpnn_benchmark.data import backbone_from_payload, load_payload
    from prmpnn_benchmark.geometry import build_safe_graph
    from prmpnn_benchmark.inference import generate_autoregressive
    from prmpnn_benchmark.prior import FrozenMPNNWrapper
    from prmpnn_benchmark.tasks import (UndefinedEvaluationTask,
                                        make_design_masks, make_global_decode_ranks,
                                        make_hierarchical_decode_ranks,
                                        make_paired_hierarchical_decode_ranks)
    from prmpnn_benchmark.v3 import (PRMPNNv3Adapter, graph_shells,
                                     neighbor_adjacency,
                                     physical_distance_to_interface,
                                     shell_distance_statistics)
    from prmpnn_benchmark.clean_bilateral import CleanBilateralAdapter
    from prmpnn_benchmark.candidate_bilateral import CandidateBilateralAdapter
    from prmpnn_benchmark.minimal_bilateral import MinimalBilateralAdapter
    from prmpnn_benchmark.edge_residual import EdgeResidualAdapter
    from prmpnn_benchmark.compact_edge import CompactEdgeAdapter
    from prmpnn_benchmark.reciprocal_chemistry import ReciprocalChemistryAdapter
    from prmpnn_benchmark.normalized_geometry import NormalizedGeometryAdapter
    from prmpnn_benchmark.v3_inference import generate_interface_first
    from train_prmpnn import _install_pri_root, _load_jsonl, _prepare
    _install_pri_root(config)
    from pri import priors

    rows = _load_jsonl(root / args.manifest_dir / f"{args.split}.jsonl")
    if args.count:
        rows = rows[:args.count]
    if args.complex_start < 0 or args.complex_stop < 0:
        raise ValueError("complex shard bounds must be non-negative")
    if args.complex_stop and args.complex_stop < args.complex_start:
        raise ValueError("complex-stop must be >= complex-start")
    if args.complex_start or args.complex_stop:
        stop = args.complex_stop or len(rows)
        rows = rows[args.complex_start:stop]
    device = torch.device(args.device)
    pp, rp = priors.load(args.device)
    modules = {"load_payload": load_payload, "backbone_from_payload": backbone_from_payload,
               "make_design_masks": make_design_masks, "make_global_decode_ranks": make_global_decode_ranks,
               "make_hierarchical_decode_ranks": make_hierarchical_decode_ranks,
               "make_paired_hierarchical_decode_ranks": make_paired_hierarchical_decode_ranks,
               "graph_shells": graph_shells, "neighbor_adjacency": neighbor_adjacency,
               "build_safe_graph": build_safe_graph, "FrozenMPNNWrapper": FrozenMPNNWrapper,
               "interface_masks_from_payload": interface_masks_from_payload,
               "interface_contact_pairs_from_payload": interface_contact_pairs_from_payload,
               "metrics": metrics}
    checkpoint = torch.load(root / args.checkpoint if not Path(args.checkpoint).is_absolute()
                            else args.checkpoint, map_location=device, weights_only=False)
    checkpoint_model_config = dict(checkpoint.get("config", {}).get("model", {}))
    if args.protein_gate_policy is not None:
        checkpoint_model_config["protein_gate_policy"] = args.protein_gate_policy
    if args.rna_gate_policy is not None:
        checkpoint_model_config["rna_gate_policy"] = args.rna_gate_policy
    if "edge_policy" in checkpoint_model_config:
        config["model"]["edge_policy"] = checkpoint_model_config["edge_policy"]
    first = _prepare(rows[0], "joint", "global", "partial_partner", "joint_random",
                     args.seed, config, pp, rp, device, modules)
    architecture = str(checkpoint_model_config.get("architecture", "sparse_graph"))
    architecture = str(checkpoint.get("architecture", architecture))
    if architecture == "pairwise_v2":
        model = PairwiseDualPriorAdapter(
            first["protein_decode"].shape[-1], first["rna_decode"].shape[-1],
            first["graph"].feature_dim,
            int(checkpoint_model_config.get("adapter_dim", config["model"]["adapter_dim"])),
            int(checkpoint_model_config.get("candidate_dim", 8)),
            float(config["geometry"]["candidate_radius_angstrom"]),
            str(checkpoint_model_config.get("hidden_partner_mode", "soft_prior")),
            str(checkpoint_model_config.get("pair_factor_mode", "low_rank"))).to(device)
    elif architecture == "clean_bilateral":
        model = CleanBilateralAdapter(
            first["protein_decode"].shape[-1], first["rna_decode"].shape[-1],
            first["graph"].feature_dim,
            int(checkpoint_model_config.get("pair_hidden_dim", 160)),
            float(checkpoint_model_config.get("distance_temperature", 4.0)),
            float(checkpoint_model_config.get(
                "protein_correction_radius_angstrom",
                config["model"].get("protein_correction_radius_angstrom", 8.0))),
            float(checkpoint_model_config.get(
                "rna_correction_radius_angstrom",
                config["model"].get("rna_correction_radius_angstrom", 9.0))),
            float(checkpoint_model_config.get(
                "protein_prior_margin_threshold",
                config["model"].get("protein_prior_margin_threshold", 0.485))),
            float(checkpoint_model_config.get(
                "rna_prior_margin_threshold",
                config["model"].get("rna_prior_margin_threshold", 0.542))),
            float(checkpoint_model_config.get(
                "prior_margin_gate_temperature",
                config["model"].get("prior_margin_gate_temperature", 0.05))),
            float(checkpoint_model_config.get(
                "prior_margin_gate_floor",
                config["model"].get("prior_margin_gate_floor", 0.25))),
            float(checkpoint_model_config.get(
                "interface_block_fraction_protein", 0.15)),
            float(checkpoint_model_config.get(
                "interface_block_fraction_rna", 0.50)),
            float(checkpoint_model_config.get("protein_correction_multiplier", 1.0)),
            float(checkpoint_model_config.get("rna_correction_multiplier", 1.0)),
            bool(checkpoint_model_config.get(
                "rna_candidate_neighborhood", False)),
            bool(checkpoint_model_config.get(
                "rna_direct_reranker", False)),
            bool(checkpoint_model_config.get(
                "protein_candidate_neighborhood", False)),
            bool(checkpoint_model_config.get(
                "protein_direct_reranker", False))).to(device)
    elif architecture == "candidate_bilateral_v9":
        model = CandidateBilateralAdapter(
            first["protein_decode"].shape[-1], first["rna_decode"].shape[-1],
            first["graph"].feature_dim,
            int(checkpoint_model_config.get("pair_hidden_dim", 192)),
            float(checkpoint_model_config.get("distance_temperature", 4.0)),
            float(checkpoint_model_config.get(
                "protein_correction_radius_angstrom",
                config["model"].get("protein_correction_radius_angstrom", 8.0))),
            float(checkpoint_model_config.get(
                "rna_correction_radius_angstrom",
                config["model"].get("rna_correction_radius_angstrom", 12.0))),
            float(checkpoint_model_config.get(
                "interface_block_fraction_protein",
                config["model"].get("interface_block_fraction_protein", 0.15))),
            float(checkpoint_model_config.get(
                "interface_block_fraction_rna",
                config["model"].get("interface_block_fraction_rna", 0.50))),
            str(checkpoint_model_config.get(
                "protein_head_partner_mode",
                config["model"].get("protein_head_partner_mode", "soft"))),
            str(checkpoint_model_config.get(
                "rna_head_partner_mode",
                config["model"].get("rna_head_partner_mode", "soft"))),
            str(checkpoint_model_config.get(
                "protein_gate_policy",
                config["model"].get("protein_gate_policy", "probability"))),
            str(checkpoint_model_config.get(
                "rna_gate_policy",
                config["model"].get("rna_gate_policy", "probability"))),
            bool(checkpoint_model_config.get(
                "use_target_prior_features",
                config["model"].get("use_target_prior_features", True))),
            float(checkpoint_model_config.get(
                "protein_max_correction_logit",
                config["model"].get("protein_max_correction_logit", 0.75))),
            float(checkpoint_model_config.get(
                "rna_max_correction_logit",
                config["model"].get("rna_max_correction_logit", 0.75))),
            float(checkpoint_model_config.get(
                "protein_risk_threshold",
                config["model"].get("protein_risk_threshold", 0.5))),
            float(checkpoint_model_config.get(
                "rna_risk_threshold",
                config["model"].get("rna_risk_threshold", 0.5))),
            float(checkpoint_model_config.get(
                "protein_correction_scale",
                config["model"].get("protein_correction_scale", 1.0))),
            float(checkpoint_model_config.get(
                "rna_correction_scale",
                config["model"].get("rna_correction_scale", 1.0))),
            float(checkpoint_model_config.get(
                "risk_temperature",
                config["model"].get("risk_temperature", 0.05))),
            float(checkpoint_model_config.get(
                "max_learned_correction_scale",
                config["model"].get("max_learned_correction_scale", 4.0)))).to(device)
    elif architecture == "minimal_bilateral":
        model = MinimalBilateralAdapter(
            first["protein_decode"].shape[-1], first["rna_decode"].shape[-1],
            first["graph"].feature_dim,
            int(checkpoint_model_config.get("head_hidden_dim", 64)),
            float(checkpoint_model_config.get("distance_temperature", 4.0)),
            float(checkpoint_model_config.get(
                "protein_correction_radius_angstrom",
                config["model"].get("protein_correction_radius_angstrom", 8.0))),
            float(checkpoint_model_config.get(
                "rna_correction_radius_angstrom",
                config["model"].get("rna_correction_radius_angstrom", 12.0))),
            float(checkpoint_model_config.get(
                "interface_block_fraction_protein",
                config["model"].get("interface_block_fraction_protein", 0.15))),
            float(checkpoint_model_config.get(
                "interface_block_fraction_rna",
                config["model"].get("interface_block_fraction_rna", 0.50))),
            str(checkpoint_model_config.get(
                "protein_head_partner_mode",
                config["model"].get("protein_head_partner_mode", "soft"))),
            str(checkpoint_model_config.get(
                "rna_head_partner_mode",
                config["model"].get("rna_head_partner_mode", "soft"))),
            str(checkpoint_model_config.get(
                "protein_gate_policy",
                config["model"].get("protein_gate_policy", "probability"))),
            str(checkpoint_model_config.get(
                "rna_gate_policy",
                config["model"].get("rna_gate_policy", "probability"))),
            bool(checkpoint_model_config.get(
                "use_target_prior_features",
                config["model"].get("use_target_prior_features", True))),
            float(checkpoint_model_config.get(
                "protein_max_correction_logit",
                config["model"].get("protein_max_correction_logit", 0.75))),
            float(checkpoint_model_config.get(
                "rna_max_correction_logit",
                config["model"].get("rna_max_correction_logit", 0.75))),
            float(checkpoint_model_config.get(
                "protein_risk_threshold",
                config["model"].get("protein_risk_threshold", 0.5))),
            float(checkpoint_model_config.get(
                "rna_risk_threshold",
                config["model"].get("rna_risk_threshold", 0.5))),
            float(checkpoint_model_config.get(
                "protein_correction_scale",
                config["model"].get("protein_correction_scale", 1.0))),
            float(checkpoint_model_config.get(
                "rna_correction_scale",
                config["model"].get("rna_correction_scale", 1.0))),
            float(checkpoint_model_config.get(
                "risk_temperature",
                config["model"].get("risk_temperature", 0.05))),
            float(checkpoint_model_config.get(
                "max_learned_correction_scale",
                config["model"].get("max_learned_correction_scale", 4.0))),
            bool(checkpoint_model_config.get("protein_contact_table", False)),
            bool(checkpoint_model_config.get("protein_contact_geometry", False))).to(device)
    elif architecture in {"edge_residual_v1", "compact_edge_v1", "reciprocal_chem_v1",
                          "normalized_geometry_v1"}:
        adapter_type = {"edge_residual_v1": EdgeResidualAdapter,
                        "compact_edge_v1": CompactEdgeAdapter,
                        "reciprocal_chem_v1": ReciprocalChemistryAdapter,
                        "normalized_geometry_v1": NormalizedGeometryAdapter}[architecture]
        model = adapter_type(
            first["protein_decode"].shape[-1], first["rna_decode"].shape[-1],
            first["graph"].feature_dim,
            int(checkpoint.get("hidden_dim", 128)),
            float(checkpoint_model_config.get("distance_temperature", 4.0)),
            float(checkpoint_model_config.get(
                "protein_correction_radius_angstrom",
                config["model"].get("protein_correction_radius_angstrom", 8.0))),
            float(checkpoint_model_config.get(
                "rna_correction_radius_angstrom",
                config["model"].get("rna_correction_radius_angstrom", 12.0))),
            float(checkpoint_model_config.get(
                "protein_max_correction_logit",
                config["model"].get("protein_max_correction_logit", 2.0))),
            float(checkpoint_model_config.get(
                "rna_max_correction_logit",
                config["model"].get("rna_max_correction_logit", 1.5)))).to(device)
    elif architecture == "pairwise_v3":
        checkpoint_model_config = dict(checkpoint_model_config)
        if args.protein_correction_multiplier is not None:
            checkpoint_model_config["protein_correction_multiplier"] = args.protein_correction_multiplier
        if args.rna_correction_multiplier is not None:
            checkpoint_model_config["rna_correction_multiplier"] = args.rna_correction_multiplier
        model = PRMPNNv3Adapter(
            first["protein_decode"].shape[-1], first["rna_decode"].shape[-1],
            first["graph"].feature_dim,
            int(checkpoint_model_config.get("pair_hidden_dim", 192)),
            int(checkpoint_model_config.get("memory_dim", 128)),
            float(checkpoint_model_config.get(
                "interface_block_fraction_protein",
                config["model"].get("interface_block_fraction_protein", 0.15))),
            float(checkpoint_model_config.get(
                "interface_block_fraction_rna",
                config["model"].get("interface_block_fraction_rna", 0.15))),
            str(checkpoint_model_config.get("local_edge_pooling", "mean")),
            float(checkpoint_model_config.get("local_edge_temperature", 4.0)),
            bool(checkpoint_model_config.get("disable_pair_messages", False)),
            float(checkpoint_model_config.get("pair_message_scale",
                                              config["model"].get("pair_message_scale", 1.0))),
            bool(checkpoint_model_config.get("compatibility_only", False)),
            int(checkpoint_model_config.get("protein_topk", 5)),
             int(checkpoint_model_config.get("rna_topk", 3)),
             float(checkpoint_model_config.get("protein_correction_multiplier", 1.0)),
             float(checkpoint_model_config.get("rna_correction_multiplier", 1.0))).to(device)
        if bool(checkpoint_model_config.get("disable_pair_unary", False)):
            # This behavioral flag is not a tensor state-dict entry. Restore
            # it from checkpoint provenance or a diagnostic checkpoint would
            # silently be evaluated with the target-only unary shortcut back
            # on, invalidating its comparison.
            model.core.pair_factor.disable_unary_messages = True
    else:
        model = SparseBidirectionalAdapter(
            first["protein_decode"].shape[-1], first["rna_decode"].shape[-1],
            first["graph"].feature_dim,
            int(checkpoint_model_config.get("adapter_dim", config["model"]["adapter_dim"])),
            bool(checkpoint_model_config.get("gate_uses_message", False)),
            float(checkpoint_model_config.get("gate_init_bias", -4.0))).to(device)
    saved_contract = checkpoint.get("model_contract")
    if saved_contract is not None and hasattr(model, "checkpoint_contract"):
        current_contract = model.checkpoint_contract()
        saved_schema = saved_contract.get("pair_view_schema")
        current_schema = current_contract.get("pair_view_schema")
        if saved_schema != current_schema:
            raise RuntimeError(
                "checkpoint pair-view feature schema mismatch: "
                f"saved={saved_schema!r}, current={current_schema!r}")
    try:
        state = checkpoint["model"]
        if hasattr(model, "compatible_state_dict"):
            state = model.compatible_state_dict(state, saved_contract)
        model.load_state_dict(state)
    except RuntimeError as exc:
        raise RuntimeError(
            "PRMPNN checkpoint is incompatible with the current adapter architecture; "
            "refusing partial/strict=False loading. Re-train or evaluate with the "
            "matching code revision. Original error: " + str(exc)
        ) from exc
    if saved_contract is not None and hasattr(model, "core"):
        saved_stage = saved_contract.get("directional_stage")
        if saved_stage is not None:
            if (set(saved_stage) != {"protein", "rna"}
                    or any(value not in {"all", "gate", "delta"}
                           for value in saved_stage.values())):
                raise RuntimeError(
                    f"invalid checkpoint directional stage: {saved_stage!r}")
            model.core.directional_stage = dict(saved_stage)
    if hasattr(model, "core") and hasattr(model.core, "directional_stage"):
        if args.runtime_stage == "deployment":
            model.core.directional_stage = {"protein": "all", "rna": "all"}
        elif args.runtime_stage == "candidate":
            model.core.directional_stage = {"protein": "delta", "rna": "delta"}
    model.eval()
    mlp_model = None
    if args.mlp_checkpoint:
        mlp_path = Path(args.mlp_checkpoint)
        if not mlp_path.is_absolute():
            mlp_path = root / mlp_path
        mlp_checkpoint = torch.load(mlp_path, map_location=device, weights_only=False)
        mlp_model = MLPBaseline(first["protein_decode"].shape[-1],
                                first["rna_decode"].shape[-1],
                                int(mlp_checkpoint.get("config", {}).get("model", {}).get(
                                    "adapter_dim", config["model"]["adapter_dim"]))).to(device)
        try:
            mlp_model.load_state_dict(mlp_checkpoint["model"])
        except RuntimeError as exc:
            raise RuntimeError(
                "MLP checkpoint is incompatible with the current adapter architecture; "
                "refusing partial/strict=False loading. Original error: " + str(exc)
            ) from exc
        mlp_model.eval()
    evaluation_seeds = ([int(value) for value in args.seeds.split(",") if value.strip()]
                        if args.seeds else
                        [int(value) for value in config.get("evaluation", {}).get(
                            "seeds", [args.seed])])
    if not evaluation_seeds:
        raise ValueError("at least one evaluation seed is required")
    plan = [item for evaluation_seed in evaluation_seeds
            for item in _plan(rows, evaluation_seed)]
    if args.task_filter != "all":
        plan = [item for item in plan if item["task_type"] == args.task_filter]
    if args.partner_filter != "all":
        plan = [item for item in plan
                if item["partner_condition"] == args.partner_filter]
    if args.mask_filter != "all":
        plan = [item for item in plan if item["mask_mode"] == args.mask_filter]
    if args.decode_filter != "all":
        plan = [item for item in plan if item["decode_policy"] == args.decode_filter]
    if not plan:
        raise ValueError("evaluation filters selected no protocol entries")
    records = []
    skipped_entries = []
    pair_diagnostics = []
    priority_diagnostics = []
    shell_diagnostics = []
    generation_records = []
    generation_path = Path(args.generation_output) if args.generation_output else None
    if generation_path is not None and not generation_path.is_absolute():
        generation_path = root / generation_path
    generation_handle = None
    # The frozen prior encoders and safe cross-graph geometry do not depend on
    # task/mask/partner/decode choices.  Reuse them for all protocol entries
    # of the current complex; this changes no inputs or metrics, but avoids
    # recomputing the same expensive structural encodings 80 times per seed.
    base_cache = {}
    if generation_path is not None:
        generation_path.parent.mkdir(parents=True, exist_ok=True)
        generation_handle = generation_path.open("w", encoding="utf-8")

    class _PriorOnly:
        def __call__(self, **kwargs):
            return {"protein_logits": kwargs["protein_prior_logits"],
                    "rna_logits": kwargs["rna_prior_logits"]}

    generation_pair_weight = (float(config["inference"].get("pair_weight", 1.0))
                              if args.generation_pair_weight is None
                              else float(args.generation_pair_weight))
    generation_protein_fraction = float(
        checkpoint_model_config.get("interface_block_fraction_protein",
                                    config["model"].get("interface_block_fraction_protein", 0.15))
        if args.generation_protein_fraction is None else args.generation_protein_fraction)
    generation_rna_fraction = float(
        checkpoint_model_config.get("interface_block_fraction_rna",
                                    config["model"].get("interface_block_fraction_rna", 0.15))
        if args.generation_rna_fraction is None else args.generation_rna_fraction)
    if not (0.0 < generation_protein_fraction <= 1.0
            and 0.0 < generation_rna_fraction <= 1.0):
        raise ValueError("generation interface fractions must be in (0, 1]")
    if generation_pair_weight < 0:
        raise ValueError("generation pair weight must be non-negative")
    refinement_sweeps = (int(config["inference"].get("refinement_sweeps", 0))
                         if args.refinement_sweeps is None else args.refinement_sweeps)
    if refinement_sweeps < 0:
        raise ValueError("refinement_sweeps must be non-negative")
    try:
      progress_interval = max(1, len(plan) // 20)
      for plan_index, item in enumerate(plan, start=1):
        if plan_index == 1 or plan_index % progress_interval == 0:
            print(json.dumps({
                "status": "RUNNING",
                "split": args.split,
                "pid": os.getpid(),
                "plan_index": plan_index,
                "plan_total": len(plan),
                "complex_start": args.complex_start,
                "complex_stop": args.complex_stop,
            }), flush=True)
        try:
            batch = _prepare(item["row"], item["task_type"], item["mask_mode"],
                             item["partner_condition"], item["decode_policy"], item["seed"],
                             config, pp, rp, device, modules, base_cache=base_cache)
        except UndefinedEvaluationTask as exc:
            # Some protocol entries are mathematically undefined for a
            # particular complex (e.g. an interface-block task whose active
            # side has no audited interface residue).  Keep the entry in the
            # audit trail, exclude it from metrics, and continue the complete
            # matrix.  Any other exception still fails closed as an
            # implementation/data-contract error.
            skipped_entries.append({
                "complex_id": item["row"].get("complex_id"),
                "task_type": item["task_type"],
                "mask_mode": item["mask_mode"],
                "partner_condition": item["partner_condition"],
                "decode_policy": item["decode_policy"],
                "evaluation_seed": item["evaluation_seed"],
                "seed": item["seed"],
                "reason": str(exc),
                "status": "undefined_task_skipped",
            })
            continue
        metadata = {"task_type": item["task_type"], "mask_mode": item["mask_mode"],
                    "partner_condition": item["partner_condition"],
                    "decode_policy": item["decode_policy"], "split": args.split,
                    "atom_policy": batch["atom_policy"],
                    "evaluation_seed": item["evaluation_seed"],
                    "inference_mode": "teacher_forced"}
        model_inputs = {key: batch[key] for key in (
                "protein_prior_logits", "rna_prior_logits", "protein_decode", "rna_decode",
                "protein_struct", "rna_struct", "protein_tokens", "rna_tokens",
                "protein_visible", "rna_visible", "protein_rank", "rna_rank", "graph")}
        if getattr(model, "requires_design_masks", False):
            model_inputs["protein_design"] = batch["protein_design"]
            model_inputs["rna_design"] = batch["rna_design"]
        if getattr(model, "requires_structure_only_proposals", False):
            model_inputs["protein_structure_only_logits"] = batch[
                "protein_structure_only_logits"]
            model_inputs["rna_structure_only_logits"] = batch[
                "rna_structure_only_logits"]
            model_inputs["protein_structure_only_decode"] = batch[
                "protein_structure_only_decode"]
            model_inputs["rna_structure_only_decode"] = batch[
                "rna_structure_only_decode"]
        if getattr(model, "requires_fixed_partner_masks", False):
            # Keep the formal teacher-forced pass explicit: visible history
            # and immutable conditioning are distinct model inputs even when
            # no generated token has been committed yet.
            model_inputs["protein_fixed"] = batch["protein_visible"]
            model_inputs["rna_fixed"] = batch["rna_visible"]
        with torch.no_grad():
            adapted = model(**model_inputs)
        if architecture == "pairwise_v3":
            j_raw = adapted["j_raw"].detach().float()
            pair_diagnostics.append({
                "complex_id": batch["complex_id"],
                "task_type": item["task_type"],
                "mask_mode": item["mask_mode"],
                "partner_condition": item["partner_condition"],
                "n_edges": int(j_raw.shape[0]),
                "rms": float(j_raw.square().mean().sqrt()) if j_raw.numel() else 0.0,
                "mean_abs": float(j_raw.abs().mean()) if j_raw.numel() else 0.0,
                "max_abs": float(j_raw.abs().max()) if j_raw.numel() else 0.0,
            })
            for side in ("protein", "rna"):
                if f"{side}_priority_logits" not in adapted:
                    continue
                design = batch[f"{side}_design"].bool()
                truth = batch[f"{side}_interface"].bool() & design
                candidates = torch.where(design)[0]
                fraction = (generation_protein_fraction if side == "protein"
                            else generation_rna_fraction)
                count = max(1, int(len(candidates) * fraction)) if len(candidates) else 0
                predicted = torch.zeros_like(design)
                if count:
                    selected = _select_interface_sites(
                        candidates, count, adapted[f"{side}_priority_logits"],
                        batch[f"{side}_model_interface"], "safe_geometry")
                    predicted[selected] = True
                tp = int((predicted & truth).sum())
                priority_diagnostics.append({
                    "complex_id": batch["complex_id"], "side": side,
                    "selected": int(predicted.sum()), "native_interface": int(truth.sum()),
                    "true_positive": tp,
                    "precision": tp / max(int(predicted.sum()), 1),
                    "recall": tp / max(int(truth.sum()), 1),
                    "fraction": fraction,
                })
                distance = physical_distance_to_interface(
                    batch[f"{side}_coords"], batch[f"{side}_interface"],
                    batch[f"{side}_atom_mask"])
                shell_diagnostics.append({
                    "complex_id": batch["complex_id"], "side": side,
                    "shells": shell_distance_statistics(batch[f"{side}_shell"], distance)})
        model_logits = {
            "PRMPNN": (adapted["protein_logits"], adapted["rna_logits"]),
            "direct_dual_prior": (batch["protein_prior_logits"], batch["rna_prior_logits"]),
            "proteinmpnn_official": (batch["protein_prior_logits"], None),
            "rna_only_mpnn_prior": (None, batch["rna_prior_logits"]),
        }
        if mlp_model is not None:
            with torch.no_grad():
                mlp_inputs = {key: batch[key] for key in (
                    "protein_prior_logits", "rna_prior_logits", "protein_decode", "rna_decode",
                    "protein_struct", "rna_struct", "protein_tokens", "rna_tokens",
                    "protein_visible", "rna_visible", "protein_rank", "rna_rank", "graph")}
                if getattr(mlp_model, "requires_design_masks", False):
                    mlp_inputs["protein_design"] = batch["protein_design"]
                    mlp_inputs["rna_design"] = batch["rna_design"]
                if getattr(mlp_model, "requires_structure_only_proposals", False):
                    mlp_inputs["protein_structure_only_logits"] = batch[
                        "protein_structure_only_logits"]
                    mlp_inputs["rna_structure_only_logits"] = batch[
                        "rna_structure_only_logits"]
                mlp_adapted = mlp_model(**mlp_inputs)
            model_logits["mlp_adapter"] = (mlp_adapted["protein_logits"], mlp_adapted["rna_logits"])
        for run_id, (p_logits, r_logits) in model_logits.items():
            if p_logits is not None and batch["protein_design"].any():
                records.extend(metrics.evaluate_side(
                    run_id, batch["complex_id"], "protein", p_logits, batch["protein_target"],
                    batch["protein_design"], batch["protein_interface"],
                    shell=batch["protein_shell"], **metadata))
            if r_logits is not None and batch["rna_design"].any():
                records.extend(metrics.evaluate_side(
                    run_id, batch["complex_id"], "rna", r_logits, batch["rna_target"],
                    batch["rna_design"], batch["rna_interface"],
                    shell=batch["rna_shell"], **metadata))
        if generation_handle is not None:
            generator_models = [("PRMPNN_greedy", model),
                                ("direct_dual_prior_greedy", _PriorOnly())]
            if mlp_model is not None:
                generator_models.append(("mlp_adapter_greedy", mlp_model))
            p_interface = r_interface = p_shell = r_shell = None
            edge_adapter = architecture in {"edge_residual_v1", "compact_edge_v1",
                                             "reciprocal_chem_v1", "normalized_geometry_v1"}
            order_mode = ("safe_geometry" if edge_adapter
                          else args.generation_interface_order)
            if architecture in {"pairwise_v3", "clean_bilateral", "candidate_bilateral_v9", "minimal_bilateral", "edge_residual_v1", "compact_edge_v1", "reciprocal_chem_v1", "normalized_geometry_v1"}:
                # All generation models share the same interface order.
                p_count = max(1, int(batch["protein_design"].sum().item()
                                     * generation_protein_fraction))
                r_count = max(1, int(batch["rna_design"].sum().item()
                                     * generation_rna_fraction))
                p_interface = torch.zeros_like(batch["protein_design"])
                r_interface = torch.zeros_like(batch["rna_design"])
                p_candidates = torch.where(batch["protein_design"])[0]
                r_candidates = torch.where(batch["rna_design"])[0]
                if len(p_candidates):
                    p_interface[_select_interface_sites(
                        p_candidates, p_count,
                        adapted.get("protein_priority_logits",
                                    torch.zeros_like(batch["protein_design"], dtype=torch.float)),
                        (batch["protein_model_interface"] if
                         order_mode == "safe_geometry" else
                         batch["protein_interface"]),
                        order_mode)] = True
                if len(r_candidates):
                    r_interface[_select_interface_sites(
                        r_candidates, r_count,
                        adapted.get("rna_priority_logits",
                                    torch.zeros_like(batch["rna_design"], dtype=torch.float)),
                        (batch["rna_model_interface"] if
                         order_mode == "safe_geometry" else
                         batch["rna_interface"]),
                        order_mode)] = True
                p_shell = graph_shells(len(p_interface), neighbor_adjacency(
                    batch["protein_context"].idx, batch["protein_context"].mask), p_interface)
                r_shell = graph_shells(len(r_interface), neighbor_adjacency(
                    batch["rna_context"].idx, batch["rna_context"].mask), r_interface)

                prior_cache = {"protein": {}, "rna": {}}

                def cached_prior(side, tokens, visible, ranks):
                    key = (tokens.detach().cpu().numpy().tobytes(),
                           visible.detach().cpu().numpy().tobytes(),
                           ranks.detach().cpu().numpy().tobytes())
                    cache = prior_cache[side]
                    if key not in cache:
                        wrapper = batch[f"{side}_wrapper"]
                        cache[key] = wrapper.forward_teacher_forced(
                            batch[f"{side}_context"], tokens, visible, ranks,
                            design_mask=batch[f"{side}_design"])
                    return cache[key]

                def _v3_step(p_tokens, r_tokens, p_fixed, r_fixed, p_rank, r_rank):
                    p_prior_visible = (batch["protein_prior_visible"]
                                       | (p_fixed & batch["protein_design"]))
                    r_prior_visible = (batch["rna_prior_visible"]
                                       | (r_fixed & batch["rna_design"]))
                    p_out = cached_prior("protein", p_tokens, p_prior_visible, p_rank)
                    r_out = cached_prior("rna", r_tokens, r_prior_visible, r_rank)
                    p_visible = batch["protein_visible"] | (p_fixed & batch["protein_design"])
                    r_visible = batch["rna_visible"] | (r_fixed & batch["rna_design"])
                    kwargs = {"protein_design": batch["protein_design"],
                              "rna_design": batch["rna_design"]}
                    if getattr(model, "requires_structure_only_proposals", False):
                        kwargs.update({
                            "protein_structure_only_logits": batch[
                                "protein_structure_only_logits"],
                            "rna_structure_only_logits": batch[
                                "rna_structure_only_logits"],
                            "protein_structure_only_decode": batch[
                                "protein_structure_only_decode"],
                            "rna_structure_only_decode": batch[
                                "rna_structure_only_decode"]})
                    return model(
                        p_out.logits, r_out.logits, p_out.h_decode, r_out.h_decode,
                        p_out.h_struct, r_out.h_struct, p_tokens, r_tokens,
                        p_visible, r_visible, p_rank, r_rank,
                        batch["graph"], p_interface, r_interface, **kwargs)

                def _edge_step(p_tokens, r_tokens, p_fixed, r_fixed, p_rank, r_rank):
                    p_prior_visible = (batch["protein_prior_visible"]
                                       | (p_fixed & batch["protein_design"]))
                    r_prior_visible = (batch["rna_prior_visible"]
                                       | (r_fixed & batch["rna_design"]))
                    p_out = cached_prior("protein", p_tokens, p_prior_visible, p_rank)
                    r_out = cached_prior("rna", r_tokens, r_prior_visible, r_rank)
                    out = model(
                        protein_prior_logits=p_out.logits,
                        rna_prior_logits=r_out.logits,
                        protein_decode=p_out.h_decode,
                        rna_decode=r_out.h_decode,
                        protein_struct=p_out.h_struct,
                        rna_struct=r_out.h_struct,
                        protein_tokens=p_tokens, rna_tokens=r_tokens,
                        protein_visible=(batch["protein_visible"]
                                         | (p_fixed & batch["protein_design"])),
                        rna_visible=(batch["rna_visible"]
                                     | (r_fixed & batch["rna_design"])),
                        protein_rank=p_rank, rna_rank=r_rank,
                        graph=batch["graph"],
                        protein_fixed=batch["protein_visible"],
                        rna_fixed=batch["rna_visible"],
                        protein_design=batch["protein_design"],
                        rna_design=batch["rna_design"])
                    out["pair_edge_index"] = batch["graph"].edge_index
                    return out

                def _prior_step(p_tokens, r_tokens, p_fixed, r_fixed, p_rank, r_rank):
                    p_prior_visible = (batch["protein_prior_visible"]
                                       | (p_fixed & batch["protein_design"]))
                    r_prior_visible = (batch["rna_prior_visible"]
                                       | (r_fixed & batch["rna_design"]))
                    p_out = cached_prior("protein", p_tokens, p_prior_visible, p_rank)
                    r_out = cached_prior("rna", r_tokens, r_prior_visible, r_rank)
                    edge_count = batch["graph"].edge_index.shape[1]
                    return {"protein_logits": p_out.logits, "rna_logits": r_out.logits,
                            "pair_edge_index": batch["graph"].edge_index,
                            "j_aggregate": p_out.logits.new_zeros((edge_count, 20, 4)),
                            "protein_partner_distribution": p_out.logits.new_zeros((edge_count, 20)),
                            "rna_partner_distribution": r_out.logits.new_zeros((edge_count, 4))}
            for run_id, generator_model in generator_models:
                if (architecture in {"pairwise_v3", "clean_bilateral", "candidate_bilateral_v9", "minimal_bilateral", "edge_residual_v1", "compact_edge_v1", "reciprocal_chem_v1", "normalized_geometry_v1"}
                        and item["decode_policy"] == "interface_first"
                        and run_id in {
                        "PRMPNN_greedy", "direct_dual_prior_greedy"}):
                    generated = generate_interface_first(
                        (_edge_step if edge_adapter else _v3_step) if run_id == "PRMPNN_greedy" else _prior_step,
                        batch["protein_target"], batch["rna_target"],
                        batch["protein_design"], batch["rna_design"], p_shell, r_shell,
                        beam_size=int(config["inference"].get("beam_size", 16)),
                        candidates_per_site=int(config["inference"].get("candidates_per_site", 4)),
                        pair_weight=(generation_pair_weight
                                    if run_id == "PRMPNN_greedy" else 0.0),
                        seed=item["seed"], pair_edge_scores=-batch["graph"].distances,
                        refinement_sweeps=refinement_sweeps)
                else:
                    generated = generate_autoregressive(
                        generator_model, batch, temperature=0.0, seed=item["seed"])
                actual_decode_policy = ("interface_first"
                                         if (architecture in {"pairwise_v3", "clean_bilateral", "candidate_bilateral_v9", "minimal_bilateral", "edge_residual_v1", "compact_edge_v1", "reciprocal_chem_v1", "normalized_geometry_v1"}
                                            and item["decode_policy"] == "interface_first"
                                            and run_id in {"PRMPNN_greedy",
                                                           "direct_dual_prior_greedy"})
                                        else item["decode_policy"])
                generation_records.extend(_generated_recovery_rows(
                    run_id, batch, generated, {**metadata,
                                               "decode_policy": actual_decode_policy,
                                               "requested_decode_policy": item["decode_policy"],
                                               "inference_mode": "greedy_autoregressive"}))
                generation_handle.write(json.dumps({
                    "run_id": run_id, "complex_id": batch["complex_id"],
                    "task_type": item["task_type"], "mask_mode": item["mask_mode"],
                    "partner_condition": item["partner_condition"],
                    "decode_policy": actual_decode_policy,
                    "requested_decode_policy": item["decode_policy"], "seed": item["seed"],
                    "evaluation_seed": item["evaluation_seed"],
                    "interface_order_source": order_mode,
                    "generation_pair_weight": (generation_pair_weight
                                                if run_id == "PRMPNN_greedy" else 0.0),
                    "protein_sequence": generated.protein_sequence.cpu().tolist(),
                    "rna_sequence": generated.rna_sequence.cpu().tolist(),
                    "trace": generated.trace,
                }) + "\n")
                generation_handle.flush()
    finally:
        if generation_handle is not None:
            generation_handle.close()
    records.extend(generation_records)
    summary = metrics.summarize_complex_metrics(records)
    with (root / "data/split/component_manifest.csv").open(
            encoding="utf-8", newline="") as handle:
        components = {entry["complex_id"]: entry["component_id"]
                      for entry in csv.DictReader(handle) if entry["split"] == args.split}
    comparisons = []
    for baseline in ("proteinmpnn_official", "rna_only_mpnn_prior", "direct_dual_prior"):
        comparisons.extend(_paired(records, "PRMPNN", baseline, components))
    if mlp_model is not None:
        comparisons.extend(_paired(records, "PRMPNN", "mlp_adapter", components))
    if generation_records:
        comparisons.extend(_paired(records, "PRMPNN_greedy",
                                   "direct_dual_prior_greedy", components))
        if mlp_model is not None:
            comparisons.extend(_paired(records, "PRMPNN_greedy",
                                       "mlp_adapter_greedy", components))
    output = root / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({
        "status": "PASS", "split": args.split, "test_accessed": args.split == "test",
        "n_complexes": len(rows), "n_plan_entries": len(plan),
        "n_valid_plan_entries": len(plan) - len(skipped_entries),
        "n_skipped_plan_entries": len(skipped_entries),
        "skipped_entries": skipped_entries,
        "evaluation_seeds": evaluation_seeds,
        "n_metric_records": len(records), "records": records,
        "metric_semantics": {
            "nll": "teacher-forced conditional negative log likelihood",
            "recovery": "teacher-forced per-position argmax accuracy; not free-running sequence recovery",
            "sequence_recovery": "exact token recovery from greedy autoregressive generated sequences",
        },
        "generation_output": str(generation_path) if generation_path is not None else None,
        "generation_interface_order": args.generation_interface_order,
        "effective_generation_interface_order": (
            "safe_geometry" if architecture in {"edge_residual_v1", "compact_edge_v1",
                                                "reciprocal_chem_v1", "normalized_geometry_v1"}
            else args.generation_interface_order),
        "generation_pair_weight": generation_pair_weight,
        "refinement_sweeps": refinement_sweeps,
        "generation_interface_fractions": {
            "protein": generation_protein_fraction,
            "rna": generation_rna_fraction,
        },
        "condition_semantics": {
            "geometry_only": "safe identity-neutral geometry; partner sequence hidden",
            "known_partner": "safe identity-neutral geometry plus fixed partner sequence",
            "partial_partner": "safe identity-neutral geometry plus fixed/earlier decoded partner sequence",
        },
        "summary": summary, "paired_comparisons": comparisons,
        "pair_diagnostics": pair_diagnostics,
        "interface_priority_diagnostics": priority_diagnostics,
        "shell_physical_distance_diagnostics": shell_diagnostics,
        "shell_semantics": {
            "model_shell": "hop distance on the identity-neutral safe cross-graph",
            "physical_distance": "minimum finite atom-anchor distance using atom_mask",
            "model_shell_and_physical_distance_are_not_interchangeable": True,
        },
        "checkpoint_sha256": _sha256_file(root / args.checkpoint),
        "prior_parameter_hashes": {"protein": FrozenMPNNWrapper(pp).parameter_sha256(),
                                   "rna": FrozenMPNNWrapper(rp).parameter_sha256()},
        "created_at_utc": datetime.now(timezone.utc).isoformat()}, indent=2) + "\n",
                              encoding="utf-8")
    print(json.dumps({"status": "PASS", "split": args.split, "n_complexes": len(rows),
                      "n_plan_entries": len(plan),
                      "n_skipped_plan_entries": len(skipped_entries),
                      "n_records": len(records), "output": str(output)}, indent=2))


if __name__ == "__main__":
    main()
