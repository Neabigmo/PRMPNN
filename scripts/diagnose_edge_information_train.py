"""Matched Train-only audit of available and used cross-polymer information.

This is a same-history diagnostic, not a physical affinity or binding test.
Partner-token substitutions keep geometry, target prior, and decode history
fixed; they test whether the adapter reads identity, not whether the altered
complex is biologically plausible.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import replace
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F
import yaml


CONDITIONS = (
    ("joint", "global", "partial_partner", "joint_random"),
    ("joint", "interface_block", "partial_partner", "interface_first"),
    ("protein_only", "global", "known_partner", "protein_first"),
    ("rna_only", "global", "known_partner", "rna_first"),
)
INPUTS = ("protein_prior_logits", "rna_prior_logits", "protein_decode",
          "rna_decode", "protein_struct", "rna_struct", "protein_tokens",
          "rna_tokens", "protein_visible", "rna_visible", "protein_rank",
          "rna_rank", "graph", "protein_design", "rna_design")


def summarize(values: list[float]) -> dict:
    if not values:
        return {"n": 0}
    arr = np.asarray(values, dtype=np.float64)
    return {"n": len(arr), "mean": float(arr.mean()),
            "median": float(np.median(arr)),
            "q25": float(np.quantile(arr, 0.25)),
            "q75": float(np.quantile(arr, 0.75))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/benchmark_minimal_bilateral.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--count", type=int, default=40)
    parser.add_argument("--one-per-component", action="store_true")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    config = yaml.safe_load((root / args.config).read_text(encoding="utf-8"))
    from prmpnn_benchmark import metrics
    from prmpnn_benchmark.audit import (interface_contact_pairs_from_payload,
                                        interface_masks_from_payload)
    from prmpnn_benchmark.data import backbone_from_payload, load_payload
    from prmpnn_benchmark.edge_residual import EdgeResidualAdapter, _edge_visibility
    from prmpnn_benchmark.geometry import build_safe_graph
    from prmpnn_benchmark.prior import FrozenMPNNWrapper
    from prmpnn_benchmark.tasks import (make_design_masks,
                                        make_global_decode_ranks,
                                        make_hierarchical_decode_ranks,
                                        make_paired_hierarchical_decode_ranks,
                                        stable_seed)
    from prmpnn_benchmark.v3 import graph_shells, neighbor_adjacency
    from scripts.train_prmpnn import _install_pri_root, _load_jsonl, _prepare
    _install_pri_root(config)
    from pri import priors

    modules = locals()
    device = torch.device(args.device)
    pp, rp = priors.load(args.device)
    ckpt_path = root / args.checkpoint
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    train_rows = _load_jsonl(root / "baselines/common/train.jsonl")
    if args.one_per_component:
        by_id = {row["complex_id"]: row for row in train_rows}
        grouped = defaultdict(list)
        with (root / "data/split/component_manifest.csv").open(
                newline="", encoding="utf-8") as handle:
            for entry in csv.DictReader(handle):
                if entry["split"] == "train" and entry["complex_id"] in by_id:
                    grouped[entry["component_id"]].append(entry["complex_id"])
        component_keys = list(grouped)
        np.random.default_rng(20261123).shuffle(component_keys)
        rows = [by_id[sorted(grouped[key])[0]]
                for key in component_keys[:args.count]]
    else:
        rows = train_rows[:args.count]
    first = _prepare(rows[0], *CONDITIONS[0], stable_seed("edge-audit", rows[0]["complex_id"],
                     *CONDITIONS[0]), config, pp, rp, device, modules)
    mc = checkpoint["config"]["model"]
    model = EdgeResidualAdapter(
        first["protein_decode"].shape[-1], first["rna_decode"].shape[-1],
        first["graph"].feature_dim, hidden_dim=checkpoint["hidden_dim"],
        distance_temperature=float(mc.get("distance_temperature", 4.0)),
        protein_correction_radius_angstrom=float(mc["protein_correction_radius_angstrom"]),
        rna_correction_radius_angstrom=float(mc["rna_correction_radius_angstrom"]),
        protein_max_correction_logit=float(mc["protein_max_correction_logit"]),
        rna_max_correction_logit=float(mc["rna_max_correction_logit"])).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    counts = defaultdict(lambda: defaultdict(int))
    values = defaultdict(lambda: defaultdict(list))
    skipped = []
    for index, row in enumerate(rows):
        for condition in CONDITIONS:
            seed = stable_seed("edge-audit", row["complex_id"], *condition)
            try:
                batch = _prepare(row, *condition, seed, config, pp, rp,
                                 device, modules)
            except Exception as exc:
                from prmpnn_benchmark.tasks import UndefinedEvaluationTask
                if not isinstance(exc, UndefinedEvaluationTask):
                    raise
                skipped.append([row["complex_id"], condition, str(exc)])
                continue
            inputs = {key: batch[key] for key in INPUTS}
            partner_mutation = {}
            # Change ONLY legally visible tokens. Invisible native answers
            # are left unchanged; the structural/prior state is identical.
            for side, vocab in (("protein", 20), ("rna", 4)):
                visible = batch[f"{side}_visible"].bool() | (
                    batch[f"{side}_rank"] >= 0)
                tokens = batch[f"{side}_tokens"]
                partner_mutation[f"{side}_tokens"] = torch.where(
                    visible, (tokens + 1) % vocab, tokens)
            with torch.no_grad():
                adapted = model(**inputs)
                altered = model(**{**inputs, **partner_mutation})
                ablated = {}
                geometry_ablation = None
                structural_ablation = {}
                for side in ("protein", "rna"):
                    partner = "rna" if side == "protein" else "protein"
                    if condition[0] != f"{side}_only":
                        continue
                    hidden = {**inputs, f"{partner}_visible":
                              torch.zeros_like(batch[f"{partner}_visible"])}
                    ablated[side] = model(**hidden)
                    structural_ablation[side] = model(
                        **{**inputs, f"{partner}_struct":
                           torch.zeros_like(inputs[f"{partner}_struct"])})
                if ablated:
                    geometry_ablation = model(**{**inputs, "graph": replace(
                        batch["graph"],
                        edge_features=torch.zeros_like(batch["graph"].edge_features))})
            graph = batch["graph"]
            for side in ("protein", "rna"):
                design = batch[f"{side}_design"].bool()
                if not design.any():
                    continue
                other = "rna" if side == "protein" else "protein"
                idx_target, idx_partner = graph.edge_index if side == "protein" else graph.edge_index.flip(0)
                visible_edge = _edge_visibility(
                    batch[f"{other}_visible"].bool(),
                    batch[f"{other}_visible"].bool(),
                    batch[f"{other}_rank"], batch[f"{side}_rank"],
                    idx_partner, idx_target)
                within = (graph.distances <= model.protein_head.correction_radius
                          if side == "protein" else
                          graph.distances <= model.rna_head.correction_radius)
                has_visible = torch.zeros_like(design)
                has_visible[idx_target[visible_edge & within]] = True
                evidence = adapted[f"{side}_evidence_mask"].bool() & design
                graph_covered = design & (graph.p_has_edge if side == "protein"
                                          else graph.r_has_edge).to(device)
                native_if = batch[f"{side}_interface"].bool() & design
                prior = batch[f"{side}_prior_logits"]
                target = batch[f"{side}_target"]
                prior_top = prior.argmax(-1)
                wrong = (prior_top != target) & design
                correct = design & ~wrong
                changed_top = adapted[f"{side}_logits"].argmax(-1)
                key = "/".join(condition) + "/" + side
                c = counts[key]
                for name, mask in (("design", design), ("native_interface", native_if),
                                   ("graph_12A_covered", graph_covered),
                                   ("graph_12A_wrong", graph_covered & wrong),
                                   ("covered", evidence),
                                   ("interface_covered", evidence & native_if),
                                   ("wrong", wrong), ("wrong_covered", wrong & evidence),
                                   ("wrong_covered_interface", wrong & evidence & native_if),
                                   ("wrong_visible", wrong & evidence & has_visible),
                                   ("covered_visible", evidence & has_visible),
                                   ("repairs", wrong & (changed_top == target)),
                                   ("regressions", correct & (changed_top != target)),
                                   ("wrong_to_other", wrong & evidence &
                                    (changed_top != target) & (changed_top != prior_top))):
                    c[name] += int(mask.sum())
                delta = adapted[f"{side}_delta"]
                moved = altered[f"{side}_delta"]
                if evidence.any():
                    v = values[key]
                    identity_max = (delta[evidence] - moved[evidence]).abs().amax(-1)
                    residual_max = delta[evidence].abs().amax(-1)
                    v["identity_change_max"] += identity_max.tolist()
                    v["residual_max"] += residual_max.tolist()
                    selection = wrong & evidence
                    if selection.any():
                        old = prior[selection]
                        nat = target[selection]
                        old_top = prior_top[selection]
                        needed = old.gather(-1, old_top[:, None]).squeeze(-1) - (
                            old.gather(-1, nat[:, None]).squeeze(-1))
                        corrected = delta[selection].gather(-1, nat[:, None]).squeeze(-1) - (
                            delta[selection].gather(-1, old_top[:, None]).squeeze(-1))
                        v["needed_logit_gap"] += needed.tolist()
                        v["native_vs_prior_residual"] += corrected.tolist()
                        native_logp = F.log_softmax(adapted[f"{side}_logits"][selection], -1)
                        altered_logp = F.log_softmax(altered[f"{side}_logits"][selection], -1)
                        v["native_minus_shifted_target_logp"] += (
                            native_logp.gather(-1, nat[:, None]).squeeze(-1) -
                            altered_logp.gather(-1, nat[:, None]).squeeze(-1)).tolist()
                    if side in ablated:
                        hidden = ablated[side][f"{side}_logits"]
                        v["geometry_feature_change_max"] += (
                            delta[evidence] -
                            geometry_ablation[f"{side}_delta"][evidence]).abs().amax(-1).tolist()
                        v["partner_struct_change_max"] += (
                            delta[evidence] -
                            structural_ablation[side][f"{side}_delta"][evidence]).abs().amax(-1).tolist()
                        v["known_minus_geometry_logp"] += (
                            F.log_softmax(adapted[f"{side}_logits"][evidence], -1)
                            .gather(-1, target[evidence, None]).squeeze(-1) -
                            F.log_softmax(hidden[evidence], -1)
                            .gather(-1, target[evidence, None]).squeeze(-1)).tolist()
                        c["geometry_only_repairs"] += int(
                            (wrong & evidence & (hidden.argmax(-1) == target)).sum())
                        c["geometry_only_regressions"] += int(
                            (correct & evidence & (hidden.argmax(-1) != target)).sum())
            if index % 10 == 9:
                print(f"{index + 1}/{len(rows)}", flush=True)
    result = {"split": "train", "test_accessed": False,
              "n_complexes": len(rows), "one_per_component": args.one_per_component,
              "checkpoint_step": checkpoint["step"],
              "checkpoint_sha256": hashlib.sha256(ckpt_path.read_bytes()).hexdigest(),
              "seed_policy": "stable_seed('edge-audit', complex_id, condition)",
              "skipped": skipped,
              "conditions": {
                  key: {"counts": counts[key],
                        "distributions": {name: summarize(vals)
                                          for name, vals in values[key].items()}}
                  for key in counts}}
    output = root / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "n_complexes": len(rows),
                      "skipped": len(skipped)}), flush=True)


if __name__ == "__main__":
    main()
