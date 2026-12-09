"""Measure structural information limits of bilateral_pair_v1 from its Train cache.

Answers, per task and side, with no model training involved:
  H1 coverage: fraction of design sites carrying safe cross evidence (the only
    sites whose logits can ever be corrected), plus the idealized one-step macro
    gain if every covered prior error were repaired with zero regressions.
  H2 legality: at each covered design site's decode rank, how many edge partners
    are legally known (fixed or generated earlier) versus unknown (structure-only
    proposal), and the entropy of the partner distribution in each case.

Train-only diagnostic. Reads the cache written by train_bilateral_pair_v1.py.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch


def _entropy(q: torch.Tensor) -> torch.Tensor:
    safe = q.clamp_min(1e-12)
    return -(safe * safe.log()).sum(-1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    datasets = payload["datasets"]

    report = {}
    for split, records in datasets.items():
        for record in records:
            task = record["task"]
            graph = record["graph"]
            pi, ri = graph.edge_index
            for side in ("protein", "rna"):
                design = record[f"{side}_design"].bool()
                if not design.any():
                    continue
                evidence = (graph.p_has_edge if side == "protein"
                            else graph.r_has_edge).bool()
                target = record[f"{side}_target"]
                prior_correct = (
                    record[f"{side}_prior_logits"].argmax(-1) == target)
                own_rank = record[f"{side}_rank"]
                other = "rna" if side == "protein" else "protein"
                other_fixed = record[f"{other}_fixed"].bool()
                other_design = record[f"{other}_design"].bool()
                other_rank = record[f"{other}_rank"]
                other_struct = record[f"{other}_structure_only_logits"]
                src, dst = (pi, ri) if side == "protein" else (ri, pi)
                key = f"{task}/{side}"
                bucket = report.setdefault(f"{split}/{key}", {
                    "components": set(), "design": 0, "covered": 0,
                    "prior_wrong": 0, "prior_wrong_covered": 0,
                    "edges": 0, "edges_legal_known": 0,
                    "entropy_known": [], "entropy_unknown": [],
                    "per_component": {},
                })
                comp = record["component"]
                bucket["components"].add(comp)
                cbucket = bucket["per_component"].setdefault(comp, {
                    "design": 0, "covered": 0, "prior_wrong": 0,
                    "prior_wrong_covered": 0})
                n_design = int(design.sum())
                bucket["design"] += n_design
                cbucket["design"] += n_design
                wrong = design & ~prior_correct
                bucket["prior_wrong"] += int(wrong.sum())
                cbucket["prior_wrong"] += int(wrong.sum())
                covered = design & evidence
                bucket["covered"] += int(covered.sum())
                cbucket["covered"] += int(covered.sum())
                bucket["prior_wrong_covered"] += int((wrong & evidence).sum())
                cbucket["prior_wrong_covered"] += int((wrong & evidence).sum())
                # Edge-level legality at the target site's own decode rank.
                for position in torch.nonzero(covered).flatten().tolist():
                    mask = src == position
                    if not mask.any():
                        continue
                    partners = dst[mask]
                    legal = other_fixed[partners] | (
                        other_design[partners]
                        & (other_rank[partners] < own_rank[position]))
                    q = torch.softmax(other_struct[partners].float(), -1)
                    ent = _entropy(q)
                    bucket["edges"] += int(mask.sum())
                    bucket["edges_legal_known"] += int(legal.sum())
                    if legal.any():
                        bucket["entropy_known"].extend(
                            ent[legal].tolist())
                    if (~legal).any():
                        bucket["entropy_unknown"].extend(
                            ent[~legal].tolist())

    summary = {}
    for key, bucket in report.items():
        ncomp = len(bucket["components"])
        per_comp = []
        for comp, cb in sorted(bucket["per_component"].items()):
            ideal = 0.
            if cb["design"]:
                ideal = 100. * cb["prior_wrong_covered"] / cb["design"]
            per_comp.append({
                "component": comp, "design": cb["design"],
                "coverage": cb["covered"] / max(cb["design"], 1),
                "ideal_one_step_gain_pp": ideal,
            })
        macros = [row["ideal_one_step_gain_pp"] for row in per_comp]
        summary[key] = {
            "components": ncomp,
            "design_positions": bucket["design"],
            "coverage_fraction": bucket["covered"] / max(bucket["design"], 1),
            "prior_wrong_fraction": bucket["prior_wrong"] /
                max(bucket["design"], 1),
            "prior_wrong_covered_fraction_of_wrong":
                bucket["prior_wrong_covered"] / max(bucket["prior_wrong"], 1),
            "ideal_one_step_macro_gain_pp":
                sum(macros) / max(len(macros), 1),
            "edges": bucket["edges"],
            "edge_partner_legal_known_fraction":
                bucket["edges_legal_known"] / max(bucket["edges"], 1),
            "partner_entropy_known_mean":
                sum(bucket["entropy_known"]) /
                max(len(bucket["entropy_known"]), 1),
            "partner_entropy_unknown_mean":
                sum(bucket["entropy_unknown"]) /
                max(len(bucket["entropy_unknown"]), 1),
            "max_entropy_nats_protein": 2.995732273553991,
            "max_entropy_nats_rna": 1.3862943611198906,
        }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    print(json.dumps({key: {
        "coverage": round(value["coverage_fraction"], 3),
        "ideal_macro_pp": round(value["ideal_one_step_macro_gain_pp"], 2),
        "legal_edge_fraction":
            round(value["edge_partner_legal_known_fraction"], 3),
    } for key, value in summary.items()}, indent=1), flush=True)


if __name__ == "__main__":
    sys.exit(main())
