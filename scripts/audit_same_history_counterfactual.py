"""Audit partner information on one fixed autoregressive generation history.

For every decode rank, the base Protein/RNA tokens and fixed masks are kept
unchanged.  Only already committed generated tokens on the opposite polymer
are replaced by a deterministic cyclic mismatch.  The audit therefore
separates a missing information path from a bad gate/objective without using
native future design tokens or changing the task, mask, order, or geometry.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import torch
import yaml


def _rms(value: torch.Tensor) -> float:
    return float(value.float().square().mean().sqrt()) if value.numel() else 0.0


def _margin(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    chosen = logits.gather(-1, target.long().unsqueeze(-1)).squeeze(-1)
    other = logits.clone()
    other.scatter_(-1, target.long().unsqueeze(-1), float("-inf"))
    return chosen - other.max(-1).values


def _model_inputs(batch: dict[str, Any], model: torch.nn.Module,
                  p_out: Any, r_out: Any, p_tokens: torch.Tensor,
                  r_tokens: torch.Tensor, p_visible: torch.Tensor,
                  r_visible: torch.Tensor, p_fixed: torch.Tensor,
                  r_fixed: torch.Tensor) -> dict[str, Any]:
    inputs: dict[str, Any] = {
        "protein_prior_logits": p_out.logits,
        "rna_prior_logits": r_out.logits,
        "protein_decode": p_out.h_decode,
        "rna_decode": r_out.h_decode,
        "protein_struct": p_out.h_struct,
        "rna_struct": r_out.h_struct,
        "protein_tokens": p_tokens,
        "rna_tokens": r_tokens,
        "protein_visible": p_visible,
        "rna_visible": r_visible,
        "protein_rank": batch["protein_rank"],
        "rna_rank": batch["rna_rank"],
        "graph": batch["graph"],
    }
    if getattr(model, "requires_design_masks", False):
        inputs["protein_design"] = batch["protein_design"]
        inputs["rna_design"] = batch["rna_design"]
    if getattr(model, "requires_structure_only_proposals", False):
        inputs.update({
            "protein_structure_only_logits": batch["protein_structure_only_logits"],
            "rna_structure_only_logits": batch["rna_structure_only_logits"],
            "protein_structure_only_decode": batch["protein_structure_only_decode"],
            "rna_structure_only_decode": batch["rna_structure_only_decode"],
        })
    if getattr(model, "requires_fixed_partner_masks", False):
        inputs["protein_fixed"] = p_fixed
        inputs["rna_fixed"] = r_fixed
    return inputs


@torch.no_grad()
def _forward_history(batch: dict[str, Any], model: torch.nn.Module,
                     p_tokens: torch.Tensor, r_tokens: torch.Tensor,
                     p_done: torch.Tensor, r_done: torch.Tensor) -> dict[str, torch.Tensor]:
    p_design = batch["protein_design"].bool()
    r_design = batch["rna_design"].bool()
    p_prior_visible = batch["protein_prior_visible"] | (p_done & p_design)
    r_prior_visible = batch["rna_prior_visible"] | (r_done & r_design)
    p_out = batch["protein_wrapper"].forward_teacher_forced(
        batch["protein_context"], p_tokens, p_prior_visible,
        batch["protein_rank"], design_mask=p_design)
    r_out = batch["rna_wrapper"].forward_teacher_forced(
        batch["rna_context"], r_tokens, r_prior_visible,
        batch["rna_rank"], design_mask=r_design)
    p_visible = batch["protein_visible"] | (p_done & p_design)
    r_visible = batch["rna_visible"] | (r_done & r_design)
    return model(**_model_inputs(
        batch, model, p_out, r_out, p_tokens, r_tokens, p_visible, r_visible,
        batch["protein_visible"], batch["rna_visible"]))


def _rotate_generated(tokens: torch.Tensor, done: torch.Tensor,
                      design: torch.Tensor, vocab: int) -> tuple[torch.Tensor, int]:
    """Create a mismatch only among already generated design positions."""
    indices = torch.where(done & design)[0]
    if not len(indices):
        return tokens, 0
    changed = tokens.clone()
    if len(indices) == 1:
        position = int(indices[0])
        changed[position] = (changed[position] + 1) % vocab
    else:
        changed[indices] = tokens[torch.roll(indices, 1, dims=0)]
    return changed, int(len(indices))


def _load_minimal_model(root: Path, config: dict[str, Any], first: dict[str, Any],
                        checkpoint: dict[str, Any], device: torch.device):
    from prmpnn_benchmark.minimal_bilateral import MinimalBilateralAdapter
    # The checkpoint stores the training-time model configuration, but this
    # audit is explicitly about the *current deployment* information path.
    # In particular, using an old checkpoint's ``soft`` generated-partner
    # mode here would silently invalidate the post-fix one-hot counterfactual.
    # Keep checkpoint-only fields for backward compatibility, then let the
    # current protocol/config override every deployment-sensitive field.
    checkpoint_mc = checkpoint.get("config", {}).get("model", {})
    mc = dict(checkpoint_mc)
    mc.update(config.get("model", {}))
    model = MinimalBilateralAdapter(
        first["protein_decode"].shape[-1], first["rna_decode"].shape[-1],
        first["graph"].feature_dim, int(mc.get("head_hidden_dim", 64)),
        float(mc.get("distance_temperature", 4.0)),
        float(mc.get("protein_correction_radius_angstrom", 8.0)),
        float(mc.get("rna_correction_radius_angstrom", 12.0)),
        float(mc.get("interface_block_fraction_protein", 0.15)),
        float(mc.get("interface_block_fraction_rna", 0.50)),
        str(mc.get("protein_head_partner_mode", "soft")),
        str(mc.get("rna_head_partner_mode", "soft")),
        str(mc.get("protein_gate_policy", "probability")),
        str(mc.get("rna_gate_policy", "probability")),
        bool(mc.get("use_target_prior_features", True)),
        float(mc.get("protein_max_correction_logit", 0.75)),
        float(mc.get("rna_max_correction_logit", 0.75)),
        float(mc.get("protein_risk_threshold", 0.5)),
        float(mc.get("rna_risk_threshold", 0.5)),
        float(mc.get("protein_correction_scale", 1.0)),
        float(mc.get("rna_correction_scale", 1.0)),
        float(mc.get("risk_temperature", 0.05)),
        float(mc.get("max_learned_correction_scale", 4.0)),
        bool(mc.get("protein_contact_table", False)),
        bool(mc.get("protein_contact_geometry", False))).to(device)
    model.load_state_dict(model.compatible_state_dict(
        checkpoint["model"], checkpoint.get("model_contract")))
    model.eval()
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest-dir", default="baselines/common")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--count", type=int, default=205)
    parser.add_argument("--seed", type=int, default=20261190)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    config = yaml.safe_load((root / args.config).read_text(encoding="utf-8"))
    device = torch.device(args.device)

    # ``pri`` is a sibling repository on the benchmark host rather than an
    # installed wheel.  Use the same configured-root resolution as training;
    # otherwise this audit fails before loading either frozen prior.
    from scripts.train_prmpnn import _install_pri_root
    _install_pri_root(config)
    from pri import priors
    from prmpnn_benchmark.audit import (interface_contact_pairs_from_payload,
                                         interface_masks_from_payload)
    from prmpnn_benchmark.data import backbone_from_payload, load_payload
    from prmpnn_benchmark.geometry import build_safe_graph
    from prmpnn_benchmark.prior import FrozenMPNNWrapper
    from prmpnn_benchmark.tasks import make_design_masks, make_global_decode_ranks
    from scripts.evaluate_prmpnn import _load_jsonl
    from scripts.train_prmpnn import _prepare
    from prmpnn_benchmark.inference import generate_autoregressive

    pp, rp = priors.load(args.device)
    modules = {
        "load_payload": load_payload,
        "backbone_from_payload": backbone_from_payload,
        "make_design_masks": make_design_masks,
        "make_global_decode_ranks": make_global_decode_ranks,
        "build_safe_graph": build_safe_graph,
        "FrozenMPNNWrapper": FrozenMPNNWrapper,
        "interface_masks_from_payload": interface_masks_from_payload,
        "interface_contact_pairs_from_payload": interface_contact_pairs_from_payload,
    }
    rows = _load_jsonl(root / args.manifest_dir / "val.jsonl")[:args.count]
    if not rows:
        raise RuntimeError("empty Val manifest")
    checkpoint_path = root / args.checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    base = _prepare(rows[0], "joint", "global", "partial_partner", "joint_random",
                    args.seed, config, pp, rp, device, modules)
    model = _load_minimal_model(root, config, base, checkpoint, device)

    sums: dict[str, dict[str, float]] = {
        side: {key: 0.0 for key in (
            "steps_with_visible_generated_partner", "partner_effect_rms",
            "margin_delta_true_minus_counterfactual",
            "target_logprob_delta_true_minus_counterfactual",
            "top1_flip_count", "target_site_count", "complex_count")
        }
        for side in ("protein", "rna")
    }
    layer_names = ("partner_distribution", "pair_energy", "pair_delta",
                   "auxiliary_delta", "candidate_delta", "gate_logit",
                   "deployed_logits")
    layer_sums = {side: {name: 0.0 for name in layer_names}
                  for side in ("protein", "rna")}
    per_complex: list[dict[str, Any]] = []
    for row_index, row in enumerate(rows):
        batch = _prepare(row, "joint", "global", "partial_partner", "joint_random",
                         args.seed + row_index, config, pp, rp, device, modules)
        # Generate once.  All counterfactual calls below replay this exact
        # sequence history and never commit the mismatched token.
        generated = generate_autoregressive(model, batch, temperature=0.0,
                                            seed=args.seed + row_index)
        p_tokens = batch["protein_target"].clone()
        r_tokens = batch["rna_target"].clone()
        p_design = batch["protein_design"].bool()
        r_design = batch["rna_design"].bool()
        p_tokens[p_design] = 0
        r_tokens[r_design] = 0
        p_done = ~p_design
        r_done = ~r_design
        trace_by_rank = {int(item["rank"]): item for item in generated.trace}
        complex_result: dict[str, Any] = {"complex_id": str(batch["complex_id"]),
                                          "sides": {"protein": {}, "rna": {}}}
        for rank in range(int(p_design.sum() + r_design.sum())):
            trace = trace_by_rank.get(rank)
            if trace is None:
                raise RuntimeError(f"missing generation trace rank {rank}")
            side = str(trace["side"])
            position = int(trace["position"])
            target_design = p_design if side == "protein" else r_design
            partner = "rna" if side == "protein" else "protein"
            true_out = _forward_history(batch, model, p_tokens, r_tokens,
                                         p_done, r_done)
            cf_p, cf_r = p_tokens, r_tokens
            if partner == "rna":
                cf_r, visible_count = _rotate_generated(r_tokens, r_done, r_design, 4)
            else:
                cf_p, visible_count = _rotate_generated(p_tokens, p_done, p_design, 20)
            if visible_count:
                cf_out = _forward_history(batch, model, cf_p, cf_r, p_done, r_done)
                target_key = f"{side}_logits"
                true_logits = true_out[target_key][position]
                cf_logits = cf_out[target_key][position]
                label = batch[f"{side}_target"][position]
                true_margin = _margin(true_logits[None], label[None])[0]
                cf_margin = _margin(cf_logits[None], label[None])[0]
                true_logprob = torch.log_softmax(true_logits, -1)[label]
                cf_logprob = torch.log_softmax(cf_logits, -1)[label]
                target_stats = sums[side]
                target_stats["steps_with_visible_generated_partner"] += 1.0
                target_stats["partner_effect_rms"] += _rms(true_logits - cf_logits)
                target_stats["margin_delta_true_minus_counterfactual"] += float(true_margin - cf_margin)
                target_stats["target_logprob_delta_true_minus_counterfactual"] += float(true_logprob - cf_logprob)
                target_stats["top1_flip_count"] += float(int(true_logits.argmax() != cf_logits.argmax()))
                target_stats["target_site_count"] += 1.0
                edge = true_out["pair_edge_index"]
                edge_hits = ((edge[0] == position) if side == "protein"
                             else (edge[1] == position))
                # Output names are target-side names: the Protein head's
                # partner distribution is RNA, and conversely for RNA.
                partner_key = f"{side}_partner_distribution"
                pair_key = ("j_protein_raw" if side == "protein"
                            else "j_rna_raw")
                layer_pairs = {
                    "partner_distribution": (true_out[partner_key][edge_hits],
                                             cf_out[partner_key][edge_hits]),
                    "pair_energy": (true_out[pair_key][edge_hits],
                                    cf_out[pair_key][edge_hits]),
                    "pair_delta": (true_out[f"{side}_pair_primary_delta"][position],
                                   cf_out[f"{side}_pair_primary_delta"][position]),
                    "auxiliary_delta": (true_out[f"{side}_auxiliary_delta"][position],
                                        cf_out[f"{side}_auxiliary_delta"][position]),
                    "candidate_delta": (true_out[f"{side}_candidate_delta"][position],
                                        cf_out[f"{side}_candidate_delta"][position]),
                    "gate_logit": (true_out[f"{side}_repair_gate_logits"][position:position+1],
                                   cf_out[f"{side}_repair_gate_logits"][position:position+1]),
                    "deployed_logits": (true_logits, cf_logits),
                }
                for name, (native_value, cf_value) in layer_pairs.items():
                    layer_sums[side][name] += _rms(native_value - cf_value)
                side_result = complex_result["sides"][side]
                side_result.setdefault("steps", 0)
                side_result["steps"] += 1
                side_result.setdefault("partner_effect_rms", 0.0)
                side_result["partner_effect_rms"] += _rms(true_logits - cf_logits)
        # The committed token comes from the original generation trace.
            token = int(trace["token"])
            if side == "protein":
                p_tokens[position] = token; p_done[position] = True
            else:
                r_tokens[position] = token; r_done[position] = True
        for side in ("protein", "rna"):
            sums[side]["complex_count"] += 1.0
            if complex_result["sides"][side].get("steps", 0):
                complex_result["sides"][side]["partner_effect_rms"] /= complex_result["sides"][side]["steps"]
        per_complex.append(complex_result)

    summary: dict[str, Any] = {}
    for side, values in sums.items():
        count = max(values["target_site_count"], 1.0)
        summary[side] = {
            "complexes": int(values["complex_count"]),
            "steps_with_visible_generated_partner": int(values["steps_with_visible_generated_partner"]),
            "mean_partner_effect_rms": values["partner_effect_rms"] / count,
            "mean_margin_delta_true_minus_counterfactual": values["margin_delta_true_minus_counterfactual"] / count,
            "mean_target_logprob_delta_true_minus_counterfactual": values["target_logprob_delta_true_minus_counterfactual"] / count,
            "top1_flip_rate_true_vs_counterfactual": values["top1_flip_count"] / count,
            "target_site_count": int(values["target_site_count"]),
            "mean_layer_effect_rms": {
                name: layer_sums[side][name] / count for name in layer_names},
        }
    result = {
        "status": "PASS", "split": "val", "test_accessed": False,
        "protocol": {
            "task_type": "joint", "mask_mode": "global",
            "partner_condition": "partial_partner", "decode_policy": "joint_random",
            "history": "one exact PRMPNN greedy generation replayed; only already generated opposite-side tokens rotated",
            "native_future_tokens_used": False,
        },
        "checkpoint_step": checkpoint.get("step"),
        "n_complexes": len(rows), "summary": summary,
        "per_complex": per_complex,
    }
    output = root / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "n_complexes": len(rows),
                      "summary": summary, "output": str(output)}, indent=2))


if __name__ == "__main__":
    main()
