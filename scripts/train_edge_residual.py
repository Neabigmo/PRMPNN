"""Dedicated trainer for the pure edge-residual adapter (edge_residual_v1).

Deliberately separate from the multi-stage ``train_prmpnn`` engine: one
architecture, one causal teacher-forced objective, three fixed loss terms.

Per complex, over its design sites under one sampled task condition:
    CE(adapted_logits, native)                          -- what to change to
  + beta * KL(p_prior || p_adapted) on prior-correct    -- don't regress
  + gamma * ||delta||^2                                  -- stay near prior
per-site mean inside the complex, then mean over complexes.

Checkpoint selection can instead use disjoint Train components, keeping
Val for a separate free-running evaluation.
Train only; Test is never opened by this code path.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import sys
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml


def _load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _component_holdout(rows: list[dict], manifest: Path, n_components: int,
                       seed: int) -> tuple[list[dict], list[dict], list[str]]:
    groups: dict[str, set[str]] = {}
    with manifest.open(encoding="utf-8", newline="") as handle:
        for record in csv.DictReader(handle):
            if record["split"] == "train":
                groups.setdefault(record["component_id"], set()).add(record["complex_id"])
    assigned = {complex_id for members in groups.values() for complex_id in members}
    if {row["complex_id"] for row in rows} != assigned:
        raise ValueError("Train manifest and component mapping disagree")
    if not 0 < n_components < len(groups):
        raise ValueError("held-components must leave both fit and held components")
    candidates = sorted(groups)
    random.Random(seed).shuffle(candidates)
    held_ids = set(candidates[:n_components])
    belonging = {complex_id: component for component, members in groups.items()
                 for complex_id in members}
    fit = [row for row in rows if belonging[row["complex_id"]] not in held_ids]
    selected = {component: min(groups[component]) for component in held_ids}
    held = [row for row in rows
            if selected.get(belonging[row["complex_id"]]) == row["complex_id"]]
    if len(held) != n_components or not fit:
        raise ValueError("empty or incomplete component holdout")
    return fit, held, sorted(held_ids)


def _side_loss(out: dict[str, torch.Tensor], batch: dict[str, Any],
               side: str, beta: float, gamma: float,
               wrong_covered_weight: float = 0.0,
               scope: str = "design") -> dict[str, torch.Tensor]:
    design = batch[f"{side}_design"].bool()
    if not design.any():
        return {"loss": None}
    prior = batch[f"{side}_prior_logits"]
    adapted = out[f"{side}_logits"]
    target = batch[f"{side}_target"]
    delta = out[f"{side}_delta"]
    covered = design & out[f"{side}_evidence_mask"].bool()
    if scope not in {"design", "covered"}:
        raise ValueError("loss scope must be design or covered")
    selected = covered if scope == "covered" else design
    if not selected.any():
        return {"loss": None}
    prior_correct = prior[selected].argmax(-1) == target[selected]
    weights = torch.ones(int(selected.sum()), device=prior.device)
    if wrong_covered_weight > 0:
        weights += wrong_covered_weight * (~prior_correct
                                           & covered[selected]).float()
    ce_all = F.cross_entropy(adapted[selected], target[selected],
                             reduction="none")
    ce = (ce_all * weights).sum() / weights.sum()
    kl = torch.zeros((), device=prior.device)
    if prior_correct.any():
        p_prior = F.log_softmax(prior[selected][prior_correct], -1)
        p_adapt = F.log_softmax(adapted[selected][prior_correct], -1)
        kl = F.kl_div(p_adapt, p_prior.exp(), reduction="batchmean",
                      log_target=False)
    reg = delta[selected].square().mean()
    return {"loss": ce + beta * kl + gamma * reg,
            "ce": ce.detach(), "kl": kl.detach(), "reg": reg.detach(),
            "n_design": int(design.sum()), "n_covered": int(covered.sum())}


def _side_stats(out: dict[str, torch.Tensor], batch: dict[str, Any],
                side: str) -> dict[str, int]:
    design = batch[f"{side}_design"].bool()
    covered = design & out[f"{side}_evidence_mask"].bool()
    prior_top = batch[f"{side}_prior_logits"].argmax(-1)
    model_top = out[f"{side}_logits"].argmax(-1)
    target = batch[f"{side}_target"]
    repairs = int(((prior_top != target) & (model_top == target)
                   & covered).sum())
    regressions = int(((prior_top == target) & (model_top != target)
                       & design).sum())
    prior_correct = int((prior_top[design] == target[design]).sum())
    return {"design": int(design.sum()), "covered": int(covered.sum()),
            "repairs": repairs, "regressions": regressions,
            "prior_correct": prior_correct,
            "prior_wrong": int(design.sum()) - prior_correct}


def _promotable(validation: dict[str, Any]) -> bool:
    return all(validation[side]["macro_delta_pp"] > 0
               and validation[side]["repairs"] > validation[side]["regressions"]
               and validation[side]["n_conditions"] > 0
               for side in ("protein", "rna")) and not validation["failures"]


def _run_validation(model, rows, conditions, config, pp, rp, device,
                    modules, val_seed: int) -> dict[str, Any]:
    from train_prmpnn import _prepare
    from prmpnn_benchmark.tasks import UndefinedEvaluationTask, stable_seed
    model.eval()
    failures: list[str] = []
    agg = {side: {"repairs": 0, "regressions": 0, "design": 0, "covered": 0,
                  "prior_correct": 0, "per_complex_delta": []}
           for side in ("protein", "rna")}
    with torch.no_grad():
        for index, row in enumerate(rows):
            for task_type, mask_mode, partner_condition, decode_policy, w in conditions:
                seed = stable_seed("edge-residual-val", val_seed,
                                   row["complex_id"], task_type, mask_mode,
                                   partner_condition, decode_policy)
                try:
                    batch = _prepare(row, task_type, mask_mode,
                                     partner_condition, decode_policy, seed,
                                     config, pp, rp, device, modules)
                except UndefinedEvaluationTask as exc:
                    failures.append(f"{row['complex_id']}: {exc!r}")
                    continue
                out = model(**{
                    key: batch[key] for key in (
                        "protein_prior_logits", "rna_prior_logits",
                        "protein_decode", "rna_decode",
                        "protein_struct", "rna_struct",
                        "protein_tokens", "rna_tokens",
                        "protein_visible", "rna_visible",
                        "protein_rank", "rna_rank", "graph",
                        "protein_design", "rna_design")})
                for side in ("protein", "rna"):
                    stats = _side_stats(out, batch, side)
                    if not stats["design"]:
                        continue
                    for key in ("repairs", "regressions", "design", "covered",
                                "prior_correct"):
                        agg[side][key] += stats[key]
                    design = batch[f"{side}_design"].bool()
                    pr = (batch[f"{side}_prior_logits"].argmax(-1)[design]
                          == batch[f"{side}_target"][design]).float().mean()
                    md = (out[f"{side}_logits"].argmax(-1)[design]
                          == batch[f"{side}_target"][design]).float().mean()
                    agg[side]["per_complex_delta"].append(
                        float(md - pr) * 100.0)
    result = {}
    for side, a in agg.items():
        deltas = a.pop("per_complex_delta")
        result[side] = {**a,
                        "macro_delta_pp": float(np.mean(deltas))
                        if deltas else 0.0,
                        "n_conditions": len(deltas)}
    result["failures"] = failures[:10]
    model.train()
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest-dir", default="baselines/common")
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--complexes-per-step", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--beta", type=float, default=2.0,
                        help="KL-to-prior weight on prior-correct sites")
    parser.add_argument("--wrong-covered-weight", type=float, default=0.0)
    parser.add_argument("--loss-scope", choices=("design", "covered"),
                        default="design")
    parser.add_argument("--gamma", type=float, default=0.01,
                        help="residual L2 weight")
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--architecture", choices=("edge_residual_v1", "compact_edge_v1",
                                                    "reciprocal_chem_v1"),
                        default="edge_residual_v1")
    parser.add_argument("--seed", type=int, default=20261122)
    parser.add_argument("--val-interval", type=int, default=100)
    parser.add_argument("--val-count", type=int, default=64)
    parser.add_argument("--val-seed", type=int, default=20261190)
    parser.add_argument("--selection-split", choices=("val", "train_component"),
                        default="val")
    parser.add_argument("--held-components", type=int, default=40)
    parser.add_argument("--validate-at-start", action="store_true")
    parser.add_argument("--train-conditions", default="joint_block")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    from prmpnn_benchmark.data import backbone_from_payload, load_payload
    from prmpnn_benchmark.audit import (interface_contact_pairs_from_payload,
                                        interface_masks_from_payload)
    from prmpnn_benchmark.geometry import build_safe_graph
    from prmpnn_benchmark.prior import FrozenMPNNWrapper
    from prmpnn_benchmark.tasks import (make_design_masks,
                                        make_global_decode_ranks,
                                        make_hierarchical_decode_ranks,
                                        make_paired_hierarchical_decode_ranks,
                                        stable_seed, UndefinedEvaluationTask)
    from prmpnn_benchmark.v3 import (graph_shells, neighbor_adjacency)
    from prmpnn_benchmark.edge_residual import EdgeResidualAdapter
    from prmpnn_benchmark.compact_edge import CompactEdgeAdapter
    from prmpnn_benchmark.reciprocal_chemistry import ReciprocalChemistryAdapter
    from train_prmpnn import _install_pri_root, _prepare
    _install_pri_root(config)
    from pri import priors
    modules = {"load_payload": load_payload,
               "backbone_from_payload": backbone_from_payload,
               "make_design_masks": make_design_masks,
               "make_global_decode_ranks": make_global_decode_ranks,
               "make_hierarchical_decode_ranks": make_hierarchical_decode_ranks,
               "make_paired_hierarchical_decode_ranks": make_paired_hierarchical_decode_ranks,
               "graph_shells": graph_shells,
               "neighbor_adjacency": neighbor_adjacency,
               "build_safe_graph": build_safe_graph,
               "FrozenMPNNWrapper": FrozenMPNNWrapper,
               "interface_masks_from_payload": interface_masks_from_payload,
               "interface_contact_pairs_from_payload": interface_contact_pairs_from_payload}
    train_rows = _load_jsonl(root / args.manifest_dir / "train.jsonl")
    if args.selection_split == "train_component":
        train_rows, val_rows, held_ids = _component_holdout(
            train_rows, root / "data/split/component_manifest.csv",
            args.held_components, args.seed)
    else:
        val_rows = _load_jsonl(root / args.manifest_dir / "val.jsonl")[:args.val_count]
        held_ids = []
    device = torch.device(args.device)
    pp, rp = priors.load(args.device)

    cond_sets = {
        "balanced_global": [
            ("joint", "global", "partial_partner", "joint_random", 0.5),
            ("protein_only", "global", "known_partner", "protein_first", 0.25),
            ("rna_only", "global", "known_partner", "rna_first", 0.25)],
        "joint_block": [("joint", "interface_block", "partial_partner",
                         "interface_first", 0.6),
                        ("joint", "global", "partial_partner",
                         "joint_random", 0.2),
                        ("protein_only", "global", "known_partner",
                         "protein_first", 0.1),
                        ("rna_only", "global", "known_partner",
                         "rna_first", 0.1)],
        "joint_only": [("joint", "interface_block", "partial_partner",
                        "interface_first", 1.0)],
    }
    train_conditions = cond_sets[args.train_conditions]
    val_conditions = (
        [("joint", "global", "partial_partner", "joint_random", 1.0),
         ("protein_only", "global", "known_partner", "protein_first", 1.0),
         ("rna_only", "global", "known_partner", "rna_first", 1.0)]
        if args.selection_split == "train_component"
        else [("joint", "interface_block", "partial_partner",
               "interface_first", 1.0)])

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    # Model dims are fixed by prior wrappers: probe once.
    probe = _prepare(train_rows[0], "joint", "global", "partial_partner",
                     "joint_random", args.seed, config, pp, rp, device,
                     modules)
    adapter_type = {"edge_residual_v1": EdgeResidualAdapter,
                    "compact_edge_v1": CompactEdgeAdapter,
                    "reciprocal_chem_v1": ReciprocalChemistryAdapter}[args.architecture]
    model = adapter_type(
        probe["protein_decode"].shape[-1], probe["rna_decode"].shape[-1],
        probe["graph"].feature_dim, hidden_dim=args.hidden_dim,
        protein_correction_radius_angstrom=float(
            config["model"].get("protein_correction_radius_angstrom", 8.0)),
        rna_correction_radius_angstrom=float(
            config["model"].get("rna_correction_radius_angstrom", 12.0)),
        protein_max_correction_logit=float(
            config["model"].get("protein_max_correction_logit", 2.0)),
        rna_max_correction_logit=float(
            config["model"].get("rna_max_correction_logit", 1.5))).to(device)
    # Zero-init contract: adapted logits must equal the priors exactly.
    out0 = model(**{key: probe[key] for key in (
        "protein_prior_logits", "rna_prior_logits", "protein_decode",
        "rna_decode", "protein_struct", "rna_struct", "protein_tokens",
        "rna_tokens", "protein_visible", "rna_visible", "protein_rank",
        "rna_rank", "graph", "protein_design", "rna_design")})
    assert torch.equal(out0["protein_logits"], probe["protein_prior_logits"])
    assert torch.equal(out0["rna_logits"], probe["rna_prior_logits"])

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  weight_decay=1e-4)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.jsonl"
    rng = random.Random(args.seed)
    val_history = []
    best_macro = 0.0 if args.selection_split == "train_component" else -1e9
    if args.selection_split == "train_component":
        torch.save({"model": model.state_dict(), "step": 0,
                    "config": config, "hidden_dim": args.hidden_dim,
                    "architecture": args.architecture,
                    "validation": None}, out_dir / "best.pt")
    if args.validate_at_start:
        v = _run_validation(model, val_rows, val_conditions, config, pp, rp,
                            device, modules, args.val_seed)
        v["step"] = 0
        val_history.append(v)
        print(json.dumps({"val": v}), flush=True)

    weights = [c[4] for c in train_conditions]
    for step in range(1, args.steps + 1):
        losses, side_totals = [], {s: 0.0 for s in ("protein", "rna")}
        counts = {s: 0 for s in ("protein", "rna")}
        for _ in range(args.complexes_per_step):
            row = rng.choice(train_rows)
            cond = rng.choices(train_conditions, weights=weights)[0]
            seed = stable_seed("edge-residual-train", args.seed, step,
                               row["complex_id"], *cond[:4])
            try:
                batch = _prepare(row, *cond[:4], seed, config, pp, rp, device,
                                 modules)
            except UndefinedEvaluationTask:
                continue
            out = model(**{key: batch[key] for key in (
                "protein_prior_logits", "rna_prior_logits", "protein_decode",
                "rna_decode", "protein_struct", "rna_struct",
                "protein_tokens", "rna_tokens", "protein_visible",
                "rna_visible", "protein_rank", "rna_rank", "graph",
                "protein_design", "rna_design")})
            for side in ("protein", "rna"):
                result = _side_loss(out, batch, side, args.beta, args.gamma,
                                    args.wrong_covered_weight, args.loss_scope)
                if result["loss"] is not None:
                    losses.append(result["loss"])
                    side_totals[side] += float(result["loss"].detach())
                    counts[side] += 1
        if not losses:
            continue
        loss = torch.stack(losses).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        record = {"step": step, "loss": float(loss.detach()),
                  "protein_loss": side_totals["protein"],
                  "rna_loss": side_totals["rna"],
                  "n_protein": counts["protein"], "n_rna": counts["rna"]}
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        if step % 10 == 0:
            print(json.dumps(record), flush=True)
        if step % args.val_interval == 0:
            v = _run_validation(model, val_rows, val_conditions, config, pp,
                                rp, device, modules, args.val_seed)
            v["step"] = step
            val_history.append(v)
            macro = (v["protein"]["macro_delta_pp"]
                     + v["rna"]["macro_delta_pp"])
            promoted = (macro > best_macro and
                        (args.selection_split != "train_component" or
                         _promotable(v)))
            tag = "best" if promoted else "last"
            if promoted:
                best_macro = macro
            torch.save({"model": model.state_dict(), "step": step,
                        "config": config, "hidden_dim": args.hidden_dim,
                        "architecture": args.architecture,
                        "validation": v}, out_dir / f"{tag}.pt")
            print(json.dumps({"val": v}), flush=True)
    provenance = {"args": vars(args), "val_history": val_history,
                  "selection_split": args.selection_split,
                  "held_component_ids": held_ids,
                  "promotion_rule": ("both sides positive macro and repairs > regressions"
                                     if args.selection_split == "train_component"
                                     else "combined macro delta"),
                  "best_macro_delta": best_macro,
                  "seed_policy": "stable_seed-v1 (not Python hash)",
                  "train_conditions": ["/".join(map(str, c[:4]))
                                       for c in train_conditions],
                  "test_accessed": False}
    (out_dir / "PROVENANCE.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
