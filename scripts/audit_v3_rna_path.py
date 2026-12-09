"""Audit the RNA-side interface, priority and conditioning paths on Val only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F
import yaml


def _inputs(batch: dict) -> dict:
    return {key: batch[key] for key in (
        "protein_prior_logits", "rna_prior_logits", "protein_decode", "rna_decode",
        "protein_struct", "rna_struct", "protein_tokens", "rna_tokens",
        "protein_visible", "rna_visible", "protein_rank", "rna_rank", "graph",
        "protein_design", "rna_design")}


def _rms(value: torch.Tensor, mask: torch.Tensor) -> float:
    selected = value[mask.bool()]
    return float(selected.square().mean().sqrt()) if selected.numel() else 0.0


def _grad_norm(module: torch.nn.Module) -> float:
    values = [p.grad.detach().square().sum() for p in module.parameters()
              if p.grad is not None]
    return float(torch.stack(values).sum().sqrt()) if values else 0.0


def _priority_stats(priority: torch.Tensor, design: torch.Tensor,
                    interface: torch.Tensor) -> dict[str, float | int]:
    candidates = torch.where(design.bool())[0]
    if not len(candidates):
        return {"topk": 0, "positive": 0, "precision": 0.0, "recall": 0.0}
    count = max(1, int(len(candidates) * 0.15))
    selected = candidates[torch.topk(priority[candidates].detach(), min(count, len(candidates))).indices]
    truth = interface.bool()
    hits = int(truth[selected].sum())
    positives = int(truth[candidates].sum())
    return {"topk": int(len(selected)), "positive": positives,
            "precision": hits / max(1, len(selected)),
            "recall": hits / max(1, positives)}


def _decision_stats(prior: torch.Tensor, adapted: torch.Tensor,
                    target: torch.Tensor, design: torch.Tensor) -> dict[str, float | int]:
    """Report decision-boundary changes without changing model state or protocol."""
    selected = design.bool()
    if not selected.any():
        return {"n": 0, "prior_wrong": 0, "adapted_wrong": 0,
                "wrong_to_right": 0, "right_to_wrong": 0,
                "mean_target_margin_delta": 0.0}
    prior_selected = prior[selected]
    adapted_selected = adapted[selected]
    target_selected = target[selected].long()
    prior_top = prior_selected.argmax(-1)
    adapted_top = adapted_selected.argmax(-1)
    prior_correct = prior_top.eq(target_selected)
    adapted_correct = adapted_top.eq(target_selected)

    def target_margin(logits: torch.Tensor) -> torch.Tensor:
        target_logit = logits.gather(1, target_selected[:, None]).squeeze(1)
        alternatives = logits.masked_fill(
            F.one_hot(target_selected, logits.shape[-1]).bool(), float("-inf"))
        return target_logit - alternatives.max(-1).values

    return {
        "n": int(selected.sum()),
        "prior_wrong": int((~prior_correct).sum()),
        "adapted_wrong": int((~adapted_correct).sum()),
        "wrong_to_right": int((~prior_correct & adapted_correct).sum()),
        "right_to_wrong": int((prior_correct & ~adapted_correct).sum()),
        "mean_target_margin_delta": float(
            (target_margin(adapted_selected) - target_margin(prior_selected)).mean()),
    }


def _component_stats(output: dict, side: str, design: torch.Tensor,
                     interface: torch.Tensor) -> dict[str, float | dict]:
    """Decompose the deployed residual and its gate on interface/non-interface sites."""
    selected = design.bool()
    interface = interface.bool() & selected
    non_interface = selected & ~interface
    fields = {}
    for name in ("pair", "global", "local", "memory"):
        value = output[f"{side}_delta_{name}"]
        fields[name] = {
            "all_rms": _rms(value, selected),
            "interface_rms": _rms(value, interface),
            "non_interface_rms": _rms(value, non_interface),
        }
    gate = output[f"{side}_cross_gate"].squeeze(-1)
    scale = output[f"{side}_residual_scale"].squeeze(-1)
    return {
        "components": fields,
        "cross_gate": {
            "all_mean": float(gate[selected].mean()) if selected.any() else 0.0,
            "interface_mean": float(gate[interface].mean()) if interface.any() else 0.0,
            "non_interface_mean": float(gate[non_interface].mean()) if non_interface.any() else 0.0,
        },
        "residual_scale": {
            "all_mean": float(scale[selected].mean()) if selected.any() else 0.0,
            "interface_mean": float(scale[interface].mean()) if interface.any() else 0.0,
            "non_interface_mean": float(scale[non_interface].mean()) if non_interface.any() else 0.0,
        },
    }


def _pair_counterfactuals(output: dict, side: str, prior: torch.Tensor,
                          target: torch.Tensor, design: torch.Tensor) -> dict:
    """Test whether the learned partner path is merely under-scaled."""
    delta = output[f"{side}_delta_pair"]
    deployed = output[f"{side}_logits"]
    result = {}
    for label, logits in (
            ("no_pair", deployed - delta),
            ("x10", deployed + 9.0 * delta),
            ("x100", deployed + 99.0 * delta)):
        result[label] = _decision_stats(prior, logits, target, design)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest-dir", default="baselines/common")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=20261111)
    parser.add_argument("--count", type=int, default=2)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = root / config_path
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    from pri import priors
    from prmpnn_benchmark.audit import interface_contact_pairs_from_payload, interface_masks_from_payload
    from prmpnn_benchmark.data import backbone_from_payload, load_payload
    from prmpnn_benchmark.geometry import build_safe_graph
    from prmpnn_benchmark.prior import FrozenMPNNWrapper
    from prmpnn_benchmark.tasks import (make_design_masks, make_global_decode_ranks,
                                        make_hierarchical_decode_ranks)
    from prmpnn_benchmark.v3 import PRMPNNv3Adapter, graph_shells, neighbor_adjacency
    from scripts.evaluate_prmpnn import _load_jsonl, _plan
    from scripts.train_prmpnn import _prepare

    if args.count < 1:
        raise ValueError("count must be positive")
    rows = _load_jsonl(root / args.manifest_dir / "val.jsonl")[:args.count]
    device = torch.device(args.device)
    pp, rp = priors.load(args.device)
    modules = {
        "load_payload": load_payload,
        "backbone_from_payload": backbone_from_payload,
        "make_design_masks": make_design_masks,
        "make_global_decode_ranks": make_global_decode_ranks,
        "make_hierarchical_decode_ranks": make_hierarchical_decode_ranks,
        "graph_shells": graph_shells,
        "neighbor_adjacency": neighbor_adjacency,
        "build_safe_graph": build_safe_graph,
        "FrozenMPNNWrapper": FrozenMPNNWrapper,
        "interface_masks_from_payload": interface_masks_from_payload,
        "interface_contact_pairs_from_payload": interface_contact_pairs_from_payload,
    }
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_absolute():
        checkpoint_path = root / checkpoint_path
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_config = checkpoint.get("config", {}).get("model", {})
    if model_config.get("architecture") != "pairwise_v3":
        raise RuntimeError("this audit requires a pairwise_v3 checkpoint")
    first = _prepare(rows[0], "rna_only", "global", "geometry_only", "rna_first",
                    args.seed, config, pp, rp, device, modules)
    model = PRMPNNv3Adapter(
        first["protein_decode"].shape[-1], first["rna_decode"].shape[-1],
        first["graph"].feature_dim,
        int(model_config.get("pair_hidden_dim", 192)),
        int(model_config.get("memory_dim", 128))).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    records = []
    plan = [item for item in _plan(rows, args.seed)
            if item["task_type"] in {"rna_only", "joint"}]
    for item in plan:
        batch = _prepare(item["row"], item["task_type"], item["mask_mode"],
                         item["partner_condition"], item["decode_policy"], item["seed"],
                         config, pp, rp, device, modules)
        inputs = _inputs(batch)
        with torch.no_grad():
            base = model(**inputs)
            no_memory = model(**inputs, use_memory=False)
            no_rna_memory = model(**inputs,
                                  rna_interface=torch.zeros_like(batch["rna_design"]))
            no_protein_memory = model(**inputs,
                                      protein_interface=torch.zeros_like(batch["protein_design"]))
        r_design = batch["rna_design"].bool()
        # Direct RNA CE gradient audit.  This is intentionally a backward-only
        # probe: no optimizer step and no checkpoint mutation occurs.
        model.zero_grad(set_to_none=True)
        grad_output = model(**inputs)
        r_loss = (F.cross_entropy(grad_output["rna_logits"][r_design], batch["rna_target"][r_design])
                  if r_design.any() else None)
        r_grad = {}
        if r_loss is not None:
            r_loss.backward()
            r_grad = {
                "global_rna": _grad_norm(model.core.global_rna),
                "interface_memory_r_read": _grad_norm(model.core.interface_memory.r_read),
                "interface_memory_r_token": _grad_norm(model.core.interface_memory.r_token),
                "pair_head": _grad_norm(model.core.pair_factor.pair_head),
            }
        model.zero_grad(set_to_none=True)
        priority_grad = {}
        priority_output = model(**inputs)
        r_priority = priority_output["rna_priority_logits"][r_design] if r_design.any() else None
        if r_priority is not None and len(r_priority):
            label = batch["rna_interface"][r_design].to(r_priority.dtype)
            positive = label.sum()
            negative = label.numel() - positive
            pos_weight = (negative / positive.clamp_min(1.0)).clamp(1.0, 20.0)
            F.binary_cross_entropy_with_logits(r_priority, label, pos_weight=pos_weight).backward()
            priority_grad = {"interface_priority_r": _grad_norm(model.core.interface_priority_r)}
        model.zero_grad(set_to_none=True)
        p_design = batch["protein_design"].bool()
        p_interface = batch["protein_interface"].bool()
        p_prior = batch["protein_prior_logits"]
        r_prior = batch["rna_prior_logits"]
        records.append({
            "complex_id": batch["complex_id"],
            "task_type": item["task_type"],
            "mask_mode": item["mask_mode"],
            "partner_condition": item["partner_condition"],
            "decode_policy": item["decode_policy"],
            "n_rna_design": int(r_design.sum()),
            "protein_priority_stats": _priority_stats(
                base["protein_priority_logits"], batch["protein_design"],
                batch["protein_interface"]),
            "rna_priority_stats": _priority_stats(
                base["rna_priority_logits"], batch["rna_design"],
                batch["rna_interface"]),
            "rna_delta_vs_no_memory_rms": _rms(base["rna_logits"] - no_memory["rna_logits"], r_design),
            "rna_delta_vs_no_rna_selected_memory_rms": _rms(
                base["rna_logits"] - no_rna_memory["rna_logits"], r_design),
            "rna_delta_vs_no_protein_selected_memory_rms": _rms(
                base["rna_logits"] - no_protein_memory["rna_logits"], r_design),
            "protein_decisions": _decision_stats(
                p_prior, base["protein_logits"], batch["protein_target"], p_design),
            "rna_decisions": _decision_stats(
                r_prior, base["rna_logits"], batch["rna_target"], r_design),
            "protein_components": _component_stats(
                base, "protein", p_design, p_interface),
            "rna_components": _component_stats(
                base, "rna", r_design, batch["rna_interface"]),
            "protein_pair_counterfactuals": _pair_counterfactuals(
                {**base, "protein_logits": base["protein_logits"]}, "protein",
                p_prior, batch["protein_target"], p_design),
            "rna_pair_counterfactuals": _pair_counterfactuals(
                {**base, "rna_logits": base["rna_logits"]}, "rna",
                r_prior, batch["rna_target"], r_design),
            "rna_ce_grad_norms": r_grad,
            "priority_grad_norms": priority_grad,
            "test_accessed": False,
        })
    output = Path(args.output)
    if not output.is_absolute():
        output = root / output
    output.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "status": "PASS", "split": "val", "test_accessed": False,
        "checkpoint_step": checkpoint.get("step"), "n_plan_entries": len(plan),
        "records": records,
        "semantics": {
            "no_memory": "call the same adapter with use_memory=False",
            "no_rna_selected_memory": "zero only the selected RNA memory sites while preserving the plan",
            "no_protein_selected_memory": "zero only the selected protein memory sites while preserving the plan",
            "gradients": "backward probes only; no optimizer step or checkpoint mutation",
        },
    }
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "n_plan_entries": len(plan), "output": str(output)}, indent=2))


if __name__ == "__main__":
    main()
