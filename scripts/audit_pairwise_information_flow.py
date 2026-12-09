"""Fixed-plan counterfactual audit for the v2 dual-prior pairwise adapter."""
from __future__ import annotations

import argparse
import copy
import json
from dataclasses import replace
from pathlib import Path
import sys

import torch
import torch.nn.functional as F
import yaml


def _stats(logits: torch.Tensor, prior: torch.Tensor, target: torch.Tensor,
           design: torch.Tensor, interface: torch.Tensor) -> dict[str, float]:
    selected = design.bool()
    out: dict[str, float] = {}
    for name, mask in (("overall", selected), ("interface", selected & interface.bool()),
                       ("non_interface", selected & ~interface.bool())):
        if mask.any():
            out[f"{name}_nll"] = float(F.cross_entropy(logits[mask], target[mask].long()))
            out[f"{name}_recovery"] = float((logits[mask].argmax(-1) == target[mask]).float().mean())
        else:
            out[f"{name}_nll"] = None
            out[f"{name}_recovery"] = None
    delta = logits - prior
    out["delta_rms"] = float(delta[selected].square().mean().sqrt()) if selected.any() else 0.0
    flips = (logits[selected].argmax(-1) != prior[selected].argmax(-1)).float()
    out["top1_flip_rate"] = float(flips.mean()) if len(flips) else 0.0
    return out


def _add(acc: dict, side: str, stats: dict[str, float]) -> None:
    for key, value in stats.items():
        if value is None:
            continue
        acc.setdefault(side + "." + key, []).append(value)


def _mean_lists(acc: dict[str, list[float]]) -> dict[str, float]:
    return {key: sum(values) / len(values) for key, values in sorted(acc.items())}


def _component_rms(output: dict[str, torch.Tensor], side: str,
                   design: torch.Tensor, interface: torch.Tensor,
                   accumulator: dict[str, list[float]]) -> None:
    """Collect region-wise RMS for the additive v3 correction paths."""
    selected = design.bool()
    regions = (("overall", selected),
               ("interface", selected & interface.bool()),
               ("non_interface", selected & ~interface.bool()))
    for component in ("pair", "global", "local", "memory"):
        delta = output[f"{side}_delta_{component}"]
        for region, mask in regions:
            if mask.any():
                key = f"{side}.{component}.{region}_rms"
                accumulator.setdefault(key, []).append(
                    float(delta[mask].square().mean().sqrt()))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest-dir", default="baselines/common")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="val", choices=["val"])
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261111)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--pair-message-scales", type=float, nargs="*", default=[])
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    config_path = root / args.config if not Path(args.config).is_absolute() else Path(args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    from pri import priors
    from prmpnn_benchmark.adapter import PairwiseDualPriorAdapter
    from prmpnn_benchmark.v3 import PRMPNNv3Adapter
    from prmpnn_benchmark.audit import interface_contact_pairs_from_payload, interface_masks_from_payload
    from prmpnn_benchmark.data import backbone_from_payload, load_payload
    from prmpnn_benchmark.geometry import SAFE_FEATURE_DIM
    from prmpnn_benchmark.geometry import build_safe_graph
    from prmpnn_benchmark.prior import FrozenMPNNWrapper
    from prmpnn_benchmark.tasks import make_design_masks, make_global_decode_ranks
    from scripts.train_prmpnn import _load_jsonl, _make_plan, _prepare

    rows = _load_jsonl(root / args.manifest_dir / f"{args.split}.jsonl")
    device = torch.device(args.device)
    pp, rp = priors.load(args.device)
    modules = {"load_payload": load_payload, "backbone_from_payload": backbone_from_payload,
               "make_design_masks": make_design_masks, "make_global_decode_ranks": make_global_decode_ranks,
               "build_safe_graph": build_safe_graph, "FrozenMPNNWrapper": FrozenMPNNWrapper,
               "interface_masks_from_payload": interface_masks_from_payload,
               "interface_contact_pairs_from_payload": interface_contact_pairs_from_payload}
    first = _prepare(rows[0], "joint", "global", "partial_partner", "joint_random",
                     args.seed, config, pp, rp, device, modules)
    checkpoint_path = root / args.checkpoint if not Path(args.checkpoint).is_absolute() else Path(args.checkpoint)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_config = checkpoint.get("config", {}).get("model", {})
    # v3 checkpoints are wrapped under ``core.*`` and require the same
    # design-mask-aware forward used by train/eval.  Keep the v2 loader for
    # historical checkpoints, but never silently try to load a v3 state dict
    # into the v2 class (that produced a false audit failure before).
    is_v3 = any(key.startswith("core.") for key in checkpoint["model"])
    if is_v3:
        model = PRMPNNv3Adapter(
            first["protein_decode"].shape[-1], first["rna_decode"].shape[-1],
            first["graph"].feature_dim,
            int(model_config.get("pair_hidden_dim", 192)),
            int(model_config.get("memory_dim", 128)),
            float(model_config.get("interface_block_fraction_protein", 0.15)),
            float(model_config.get("interface_block_fraction_rna", 0.15)),
            str(model_config.get("local_edge_pooling", "mean")),
            float(model_config.get("local_edge_temperature", 4.0)),
            bool(model_config.get("disable_pair_messages", False)),
            float(model_config.get("pair_message_scale", 1.0))).to(device)
    else:
        model = PairwiseDualPriorAdapter(
            first["protein_decode"].shape[-1], first["rna_decode"].shape[-1],
            first["graph"].feature_dim, int(model_config.get("adapter_dim", 128)),
            int(model_config.get("candidate_dim", 8)),
            float(config["geometry"]["candidate_radius_angstrom"]),
            str(model_config.get("hidden_partner_mode", "soft_prior")),
            str(model_config.get("pair_factor_mode", "low_rank"))).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    no_pair = copy.deepcopy(model)
    with torch.no_grad():
        if is_v3:
            # This ablation follows the v3 forward contract: disable both
            # pair-derived messages while retaining global/local/memory paths.
            no_pair.core.disable_pair_messages = True
        elif no_pair.pair_factor_mode == "full_rank":
            no_pair.pair_head.weight.zero_()
            no_pair.pair_head.bias.zero_()
        else:
            no_pair.pair_coeff.weight.zero_()
            no_pair.pair_coeff.bias.zero_()
    if is_v3:
        models = {"normal": model, "no_pair_messages": no_pair}
        interaction_only = copy.deepcopy(model)
        unary_only = copy.deepcopy(model)
        with torch.no_grad():
            interaction_only.core.pair_factor.p_unary.weight.zero_()
            interaction_only.core.pair_factor.p_unary.bias.zero_()
            interaction_only.core.pair_factor.r_unary.weight.zero_()
            interaction_only.core.pair_factor.r_unary.bias.zero_()
        unary_only.core.pair_factor.pair_message_scale = 0.0
        models["pair_interaction_only"] = interaction_only
        models["pair_unary_only"] = unary_only
        for scale in args.pair_message_scales:
            if scale < 0.0:
                raise ValueError("pair-message scales must be non-negative")
            scaled = copy.deepcopy(model)
            scaled.core.pair_factor.pair_message_scale = float(scale)
            models[f"pair_scale_{scale:g}"] = scaled
    else:
        uniform = copy.deepcopy(model)
        uniform.hidden_partner_mode = "uniform"
        models = {"normal": model, "no_pair_factor": no_pair,
                  "uniform_hidden_partner": uniform}
    accum = {name: {} for name in models}
    component_accum: dict[str, list[float]] = {}
    accum["no_full_atom"] = {}
    accum["shuffled_full_atom"] = {}
    prior_response = {"protein": [], "rna": []}
    plan = _make_plan(rows, args.seed ^ 0xBEEF, args.count)
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    for item in plan:
        batch = _prepare(item["row"], item["task_type"], item["mask_mode"],
                         item["partner_condition"], item["decode_policy"], item["seed"],
                         config, pp, rp, device, modules)
        model_input_keys = ("protein_prior_logits", "rna_prior_logits", "protein_decode", "rna_decode",
                            "protein_struct", "rna_struct", "protein_tokens", "rna_tokens",
                            "protein_visible", "rna_visible", "protein_rank", "rna_rank", "graph")
        if is_v3:
            model_input_keys = model_input_keys + ("protein_design", "rna_design")

        def evaluate(name: str, candidate: dict) -> None:
            with torch.no_grad():
                output = models["normal"](**{key: candidate[key] for key in model_input_keys})
            _add(accum[name], "protein", _stats(output["protein_logits"], candidate["protein_prior_logits"],
                                                   candidate["protein_target"], candidate["protein_design"],
                                                   candidate["protein_interface"]))
            _add(accum[name], "rna", _stats(output["rna_logits"], candidate["rna_prior_logits"],
                                              candidate["rna_target"], candidate["rna_design"],
                                              candidate["rna_interface"]))

        for name, candidate_model in models.items():
            with torch.no_grad():
                output = candidate_model(**{key: batch[key] for key in model_input_keys})
            _add(accum[name], "protein", _stats(output["protein_logits"], batch["protein_prior_logits"],
                                                   batch["protein_target"], batch["protein_design"],
                                                   batch["protein_interface"]))
            _add(accum[name], "rna", _stats(output["rna_logits"], batch["rna_prior_logits"],
                                              batch["rna_target"], batch["rna_design"],
                                              batch["rna_interface"]))
            if is_v3 and name == "normal":
                _component_rms(output, "protein", batch["protein_design"],
                               batch["protein_interface"], component_accum)
                _component_rms(output, "rna", batch["rna_design"],
                               batch["rna_interface"], component_accum)
        features = batch["graph"].edge_features.clone()
        features[:, SAFE_FEATURE_DIM:] = 0.0
        no_full_graph = replace(batch["graph"], edge_features=features)
        candidate = {**batch, "graph": no_full_graph}
        with torch.no_grad():
            output = model(**{key: candidate[key] for key in model_input_keys})
        _add(accum["no_full_atom"], "protein", _stats(output["protein_logits"], batch["protein_prior_logits"],
                                                         batch["protein_target"], batch["protein_design"],
                                                         batch["protein_interface"]))
        _add(accum["no_full_atom"], "rna", _stats(output["rna_logits"], batch["rna_prior_logits"],
                                                    batch["rna_target"], batch["rna_design"],
                                                    batch["rna_interface"]))
        shuffled = batch["graph"].edge_features.clone()
        perm = torch.randperm(len(shuffled), generator=generator)
        shuffled[:, SAFE_FEATURE_DIM:] = shuffled[perm, SAFE_FEATURE_DIM:]
        candidate = {**batch, "graph": replace(batch["graph"], edge_features=shuffled)}
        with torch.no_grad():
            output = model(**{key: candidate[key] for key in model_input_keys})
        _add(accum["shuffled_full_atom"], "protein", _stats(output["protein_logits"], batch["protein_prior_logits"],
                                                                batch["protein_target"], batch["protein_design"],
                                                                batch["protein_interface"]))
        _add(accum["shuffled_full_atom"], "rna", _stats(output["rna_logits"], batch["rna_prior_logits"],
                                                           batch["rna_target"], batch["rna_design"],
                                                           batch["rna_interface"]))
        if item["partner_condition"] == "geometry_only":
            perturbed = dict(batch)
            perturbed["rna_prior_logits"] = torch.roll(batch["rna_prior_logits"], 1, dims=-1)
            perturbed["protein_prior_logits"] = torch.roll(batch["protein_prior_logits"], 1, dims=-1)
            with torch.no_grad():
                base = model(**{key: batch[key] for key in model_input_keys})
                changed = model(**{key: perturbed[key] for key in model_input_keys})
            if batch["protein_design"].any():
                prior_response["protein"].append(float(
                    (changed["protein_logits"][batch["protein_design"]]
                     - base["protein_logits"][batch["protein_design"]]).square().mean().sqrt()))
            if batch["rna_design"].any():
                prior_response["rna"].append(float(
                    (changed["rna_logits"][batch["rna_design"]]
                     - base["rna_logits"][batch["rna_design"]]).square().mean().sqrt()))

    result = {"status": "PASS", "split": args.split, "test_accessed": False,
              "n_plan_entries": len(plan), "checkpoint_step": checkpoint.get("step"),
              "modes": {name: _mean_lists(values) for name, values in accum.items()},
              "v3_component_rms": _mean_lists(component_accum) if is_v3 else {},
              "counterfactual_partner_prior_response_rms": {
                  side: (sum(values) / len(values) if values else 0.0)
                  for side, values in prior_response.items()},
              "semantics": {
                  "no_full_atom": "zero only fixed-partner full-atom feature channels; safe geometry retained",
                  "shuffled_full_atom": "permute full-atom edge channels while preserving edge count",
                  "uniform_hidden_partner": "replace hidden partner soft prior with uniform distribution",
                  "no_pair_factor": "zero learned pair coefficient after loading checkpoint"}}
    output = root / args.output if not Path(args.output).is_absolute() else Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "n_plan_entries": len(plan), "output": str(output)}, indent=2))


if __name__ == "__main__":
    main()
