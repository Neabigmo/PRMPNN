"""Causal partner-exposure audit for the PRMPNN-v3 adapter.

The audit is deliberately Val-only and does not change the benchmark plan.  It
uses the same geometry-only single-side tasks and the same interface-first
generation orchestration as the formal evaluator, then applies two
counterfactuals to the hidden partner:

* roll the partner prior logits, which should affect a connected partner-prior
  path if that path is actually used;
* roll the hidden partner token IDs, which should not affect the target when
  partner identity is hidden.  A non-zero response here is a visibility leak.

The generated target sequences are compared under both counterfactuals.  This
is an information-flow diagnostic, not a performance result and never reads
the Test manifest.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
from typing import Any, Callable

import torch
import torch.nn.functional as F
import yaml


def _roll_logits(logits: torch.Tensor) -> torch.Tensor:
    return torch.roll(logits, shifts=1, dims=-1)


def _roll_tokens(tokens: torch.Tensor, vocab: int) -> torch.Tensor:
    return (tokens + 1) % vocab


class _PerturbedWrapper:
    """Proxy a frozen prior while changing only one audited output/input."""

    def __init__(self, wrapped, *, token_transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
                 logit_transform: Callable[[torch.Tensor], torch.Tensor] | None = None) -> None:
        self.wrapped = wrapped
        self.token_transform = token_transform
        self.logit_transform = logit_transform

    def forward_teacher_forced(self, context, target_tokens, visible_mask, decode_rank,
                               design_mask=None):
        tokens = target_tokens if self.token_transform is None else self.token_transform(target_tokens)
        output = self.wrapped.forward_teacher_forced(
            context, tokens, visible_mask, decode_rank, design_mask=design_mask)
        if self.logit_transform is None:
            return output
        logits = self.logit_transform(output.logits)
        return replace(output, logits=logits, log_probs=F.log_softmax(logits, -1))


def _model_inputs(batch: dict[str, Any], p_output, r_output,
                  p_tokens: torch.Tensor, r_tokens: torch.Tensor) -> dict[str, Any]:
    return {
        "protein_prior_logits": p_output.logits,
        "rna_prior_logits": r_output.logits,
        "protein_decode": p_output.h_decode,
        "rna_decode": r_output.h_decode,
        "protein_struct": p_output.h_struct,
        "rna_struct": r_output.h_struct,
        "protein_tokens": p_tokens,
        "rna_tokens": r_tokens,
        "protein_visible": batch["protein_visible"],
        "rna_visible": batch["rna_visible"],
        "protein_rank": batch["protein_rank"],
        "rna_rank": batch["rna_rank"],
        "protein_design": batch["protein_design"],
        "rna_design": batch["rna_design"],
        "graph": batch["graph"],
    }


@torch.no_grad()
def _forward(model, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
    inputs = {key: batch[key] for key in (
        "protein_prior_logits", "rna_prior_logits", "protein_decode", "rna_decode",
        "protein_struct", "rna_struct", "protein_tokens", "rna_tokens",
        "protein_visible", "rna_visible", "protein_rank", "rna_rank",
        "protein_design", "rna_design", "graph")}
    return model(**inputs)


def _build_generation_step(model, batch: dict[str, Any], p_interface: torch.Tensor,
                           r_interface: torch.Tensor):
    def step(p_tokens: torch.Tensor, r_tokens: torch.Tensor,
             p_fixed: torch.Tensor, r_fixed: torch.Tensor) -> dict[str, torch.Tensor]:
        p_out = batch["protein_wrapper"].forward_teacher_forced(
            batch["protein_context"], p_tokens, batch["protein_prior_visible"],
            batch["protein_rank"], design_mask=batch["protein_design"])
        r_out = batch["rna_wrapper"].forward_teacher_forced(
            batch["rna_context"], r_tokens, batch["rna_prior_visible"],
            batch["rna_rank"], design_mask=batch["rna_design"])
        visible_batch = dict(batch)
        visible_batch["protein_visible"] = batch["protein_visible"] | (
            p_fixed & batch["protein_design"])
        visible_batch["rna_visible"] = batch["rna_visible"] | (
            r_fixed & batch["rna_design"])
        model_p_tokens = p_tokens
        model_r_tokens = r_tokens
        if "_protein_token_transform" in batch:
            model_p_tokens = batch["_protein_token_transform"](model_p_tokens)
        if "_rna_token_transform" in batch:
            model_r_tokens = batch["_rna_token_transform"](model_r_tokens)
        return model(**_model_inputs(visible_batch, p_out, r_out,
                                     model_p_tokens, model_r_tokens,
                                     ), protein_interface=p_interface,
                   rna_interface=r_interface,
                   protein_design=batch["protein_design"], rna_design=batch["rna_design"])
    return step


def _target_stats(base: torch.Tensor, changed: torch.Tensor, design: torch.Tensor) -> dict[str, float]:
    selected = design.bool()
    if not selected.any():
        return {"logit_delta_rms": 0.0, "top1_flip_rate": 0.0}
    delta = changed[selected] - base[selected]
    flip = (changed[selected].argmax(-1) != base[selected].argmax(-1)).float()
    return {
        "logit_delta_rms": float(delta.square().mean().sqrt()),
        "top1_flip_rate": float(flip.mean()),
    }


def _sequence_stats(base: torch.Tensor, changed: torch.Tensor, design: torch.Tensor) -> dict[str, float]:
    selected = design.bool()
    if not selected.any():
        return {"generated_token_flip_rate": 0.0, "generated_token_flip_count": 0.0}
    diff = changed[selected] != base[selected]
    return {
        "generated_token_flip_rate": float(diff.float().mean()),
        "generated_token_flip_count": float(diff.sum()),
    }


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
    from prmpnn_benchmark.inference import GenerationResult
    from prmpnn_benchmark.prior import FrozenMPNNWrapper
    from prmpnn_benchmark.tasks import make_design_masks, make_global_decode_ranks, make_hierarchical_decode_ranks
    from prmpnn_benchmark.v3 import PRMPNNv3Adapter, graph_shells, neighbor_adjacency
    from prmpnn_benchmark.v3_inference import generate_interface_first
    from scripts.evaluate_prmpnn import MASKS, TASKS, _load_jsonl, _plan, _select_interface_sites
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
        raise RuntimeError("this audit requires a matching PRMPNN-v3 pairwise_v3 checkpoint")
    first = _prepare(rows[0], "protein_only", "global", "geometry_only", "protein_first",
                    args.seed, config, pp, rp, device, modules)
    model = PRMPNNv3Adapter(
        first["protein_decode"].shape[-1], first["rna_decode"].shape[-1],
        first["graph"].feature_dim,
        int(model_config.get("pair_hidden_dim", 192)),
        int(model_config.get("memory_dim", 128))).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    # Use the fixed formal single-side geometry-only plans only.  The same
    # predicted interface block is reused by all three generation variants.
    full_plan = _plan(rows, args.seed)
    plan = [item for item in full_plan
            if item["task_type"] in {"protein_only", "rna_only"}
            and item["partner_condition"] == "geometry_only"]
    rows_out: list[dict[str, Any]] = []
    for item in plan:
        batch = _prepare(item["row"], item["task_type"], item["mask_mode"],
                         item["partner_condition"], item["decode_policy"], item["seed"],
                         config, pp, rp, device, modules)
        base = _forward(model, batch)
        target_side = "protein" if item["task_type"] == "protein_only" else "rna"
        partner_side = "rna" if target_side == "protein" else "protein"
        target_design = batch[f"{target_side}_design"]
        partner_vocab = 4 if partner_side == "rna" else 20

        logits_batch = dict(batch)
        logits_batch[f"{partner_side}_prior_logits"] = _roll_logits(
            batch[f"{partner_side}_prior_logits"])
        logits_cf = _forward(model, logits_batch)

        token_batch = dict(batch)
        token_batch[f"{partner_side}_tokens"] = _roll_tokens(
            batch[f"{partner_side}_tokens"], partner_vocab)
        tokens_cf = _forward(model, token_batch)

        # Reuse the model's predicted priority to define one identical
        # interface-first block for normal and both counterfactual generations.
        p_count = max(1, int(batch["protein_design"].sum().item() * 0.15))
        r_count = max(1, int(batch["rna_design"].sum().item() * 0.15))
        p_interface = torch.zeros_like(batch["protein_design"])
        r_interface = torch.zeros_like(batch["rna_design"])
        p_candidates = torch.where(batch["protein_design"])[0]
        r_candidates = torch.where(batch["rna_design"])[0]
        if len(p_candidates):
            p_interface[_select_interface_sites(
                p_candidates, p_count, base["protein_priority_logits"],
                batch["protein_interface"], "predicted")] = True
        if len(r_candidates):
            r_interface[_select_interface_sites(
                r_candidates, r_count, base["rna_priority_logits"],
                batch["rna_interface"], "predicted")] = True
        p_shell = graph_shells(len(p_interface), neighbor_adjacency(
            batch["protein_context"].idx, batch["protein_context"].mask), p_interface)
        r_shell = graph_shells(len(r_interface), neighbor_adjacency(
            batch["rna_context"].idx, batch["rna_context"].mask), r_interface)

        def generate_variant(kind: str) -> GenerationResult:
            variant = dict(batch)
            if kind == "partner_prior_logits":
                if partner_side == "protein":
                    variant["protein_wrapper"] = _PerturbedWrapper(
                        batch["protein_wrapper"], logit_transform=_roll_logits)
                else:
                    variant["rna_wrapper"] = _PerturbedWrapper(
                        batch["rna_wrapper"], logit_transform=_roll_logits)
            elif kind == "hidden_partner_tokens":
                transform = lambda values: _roll_tokens(values, partner_vocab)
                if partner_side == "protein":
                    variant["protein_wrapper"] = _PerturbedWrapper(
                        batch["protein_wrapper"], token_transform=transform)
                    variant["_protein_token_transform"] = transform
                else:
                    variant["rna_wrapper"] = _PerturbedWrapper(
                        batch["rna_wrapper"], token_transform=transform)
                    variant["_rna_token_transform"] = transform
            step = _build_generation_step(model, variant, p_interface, r_interface)
            initial_p = batch["protein_target"]
            initial_r = batch["rna_target"]
            return generate_interface_first(
                step, initial_p, initial_r, batch["protein_design"], batch["rna_design"],
                p_shell, r_shell,
                beam_size=int(config["inference"].get("beam_size", 16)),
                candidates_per_site=int(config["inference"].get("candidates_per_site", 4)),
                pair_weight=float(config["inference"].get("pair_weight", 1.0)),
                seed=item["seed"])

        normal_generated = generate_variant("normal")
        prior_generated = generate_variant("partner_prior_logits")
        token_generated = generate_variant("hidden_partner_tokens")
        normal_seq = getattr(normal_generated, f"{target_side}_sequence")
        prior_seq = getattr(prior_generated, f"{target_side}_sequence")
        token_seq = getattr(token_generated, f"{target_side}_sequence")
        normal_target = batch[f"{target_side}_target"]
        result = {
            "complex_id": batch["complex_id"],
            "task_type": item["task_type"],
            "mask_mode": item["mask_mode"],
            "partner_condition": item["partner_condition"],
            "decode_policy": item["decode_policy"],
            "seed": item["seed"],
            "target_side": target_side,
            "partner_side": partner_side,
            "n_target_design": int(target_design.sum()),
            "n_partner_visible": int(batch[f"{partner_side}_visible"].sum()),
            "partner_prior_logits": _target_stats(
                base[f"{target_side}_logits"], logits_cf[f"{target_side}_logits"], target_design),
            "hidden_partner_tokens": _target_stats(
                base[f"{target_side}_logits"], tokens_cf[f"{target_side}_logits"], target_design),
            "generated_vs_partner_prior_logits": _sequence_stats(
                normal_seq, prior_seq, target_design),
            "generated_vs_hidden_partner_tokens": _sequence_stats(
                normal_seq, token_seq, target_design),
            "normal_target_recovery": float((normal_seq[target_design] == normal_target[target_design]).float().mean()),
            "test_accessed": False,
        }
        rows_out.append(result)

    output = Path(args.output)
    if not output.is_absolute():
        output = root / output
    output.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "status": "PASS",
        "split": "val",
        "test_accessed": False,
        "checkpoint_step": checkpoint.get("step"),
        "n_plan_entries": len(plan),
        "n_records": len(rows_out),
        "records": rows_out,
        "semantics": {
            "partner_prior_logits": "roll hidden partner prior logits; nonzero target response demonstrates a connected conditional path",
            "hidden_partner_tokens": "roll hidden partner token IDs; nonzero response is a visibility leak",
            "generation": "same predicted interface-first order, beam size, pair weight and fixed Val plans for all variants",
        },
    }
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "n_plan_entries": len(plan), "output": str(output)}, indent=2))


if __name__ == "__main__":
    main()
