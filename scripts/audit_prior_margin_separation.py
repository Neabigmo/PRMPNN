"""Audit whether frozen-prior confidence separates correct and wrong interface sites."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
import yaml


def summarize(margins: np.ndarray, wrong: np.ndarray) -> dict:
    quantiles = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
    groups = {}
    for name, mask in (("wrong", wrong), ("correct", ~wrong)):
        values = margins[mask]
        groups[name] = {"count": int(len(values)), "mean": float(values.mean()),
                        "quantiles": {str(q): float(np.quantile(values, q))
                                      for q in quantiles}}
    candidates = np.unique(np.concatenate(([0.0], margins, [1.0])))
    best = None
    for threshold in candidates:
        eligible = margins <= threshold
        tp = int((eligible & wrong).sum())
        fp = int((eligible & ~wrong).sum())
        fn = int((~eligible & wrong).sum())
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        item = {"threshold": float(threshold), "precision": precision,
                "recall": recall, "f1": f1, "eligible": int(eligible.sum())}
        if best is None or item["f1"] > best["f1"]:
            best = item
    return {"total": int(len(margins)), "wrong_fraction": float(wrong.mean()),
            "groups": groups, "best_low_margin_rule": best}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--count", type=int, default=None)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    config = yaml.safe_load((root / args.config).read_text(encoding="utf-8"))
    from scripts.train_prmpnn import _install_pri_root, _prepare
    _install_pri_root(config)
    from pri import priors
    from prmpnn_benchmark import metrics
    from prmpnn_benchmark.audit import (interface_contact_pairs_from_payload,
                                        interface_masks_from_payload)
    from prmpnn_benchmark.data import backbone_from_payload, load_payload
    from prmpnn_benchmark.geometry import build_safe_graph
    from prmpnn_benchmark.prior import FrozenMPNNWrapper
    from prmpnn_benchmark.tasks import (make_design_masks, make_global_decode_ranks,
                                        make_hierarchical_decode_ranks,
                                        make_paired_hierarchical_decode_ranks)
    from prmpnn_benchmark.v3 import graph_shells, neighbor_adjacency

    modules = locals()
    device = torch.device(args.device)
    pp, rp = priors.load(args.device)
    rows = [json.loads(line) for line in Path(args.manifest).read_text(
        encoding="utf-8").splitlines() if line.strip()]
    if args.count is not None:
        rows = rows[:args.count]
    collected = {"protein": {"margin": [], "wrong": []},
                 "rna": {"margin": [], "wrong": []}}
    cache = {}
    for row_index, row in enumerate(rows):
        for side in ("protein", "rna"):
            batch = _prepare(
                row, f"{side}_only", "global", "known_partner",
                f"{side}_first", 20261200 + row_index,
                config, pp, rp, device, modules, base_cache=cache)
            selected = batch[f"{side}_design"].bool() & batch[f"{side}_interface"].bool()
            if not selected.any():
                continue
            logits = batch[f"{side}_prior_logits"][selected]
            target = batch[f"{side}_target"][selected].long()
            probability = torch.softmax(logits, -1)
            top = probability.topk(2, -1).values
            margin = (top[:, 0] - top[:, 1]).detach().cpu().numpy()
            wrong = (logits.argmax(-1) != target).detach().cpu().numpy()
            collected[side]["margin"].append(margin)
            collected[side]["wrong"].append(wrong)
    output = {"n_complexes": len(rows), "sides": {}}
    for side, values in collected.items():
        margins = np.concatenate(values["margin"])
        wrong = np.concatenate(values["wrong"]).astype(bool)
        output["sides"][side] = summarize(margins, wrong)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
