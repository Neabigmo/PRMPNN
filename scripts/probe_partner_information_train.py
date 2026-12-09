"""Train-disjoint positive control for incremental partner-identity information.

Compare two identical, small offset-logit classifiers: structure/prior only,
and structure/prior plus visible partner identity x relative geometry. Split
by cluster_disjoint_v1 component WITHIN Train, never use Val/Test to fit or
select a probe. This is a capacity/information check, not a deployable model.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F
import yaml


def _features(batch: dict, side: str, compact: bool = False,
              full_atom_probe: bool = False
              ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from prmpnn_benchmark.geometry import SAFE_FEATURE_DIM, FULL_RBF_BINS

    partner = "rna" if side == "protein" else "protein"
    n_vocab = 4 if side == "protein" else 20
    target_logits = batch[f"{side}_prior_logits"]
    graph = batch["graph"]
    target_index, partner_index = (graph.edge_index if side == "protein"
                                   else graph.edge_index.flip(0))
    radius = 8.0 if side == "protein" else 12.0
    active = graph.distances <= radius
    weight = torch.exp(-graph.distances / 4.0) * active.float()
    n = target_logits.shape[0]
    denominator = weight.new_zeros(n)
    denominator.index_add_(0, target_index, weight)
    design = batch[f"{side}_design"].bool()
    covered = design & (denominator > 0)
    def pool(feat: torch.Tensor) -> torch.Tensor:
        out = feat.new_zeros((n, feat.shape[-1]))
        out.index_add_(0, target_index, feat * weight[:, None])
        return out / denominator[:, None].clamp_min(1e-8)

    edge = graph.edge_features
    spatial = torch.cat([
        torch.exp(-0.5 * ((graph.distances[:, None] -
                            edge.new_tensor([3.0, 5.0, 7.0, 9.0])) / 2.0) ** 2),
        (edge[:, 64:70] / 10.0).clamp(-2.0, 2.0)], dim=-1)
    identity = F.one_hot(batch[f"{partner}_tokens"][partner_index],
                         num_classes=n_vocab).float()
    # The known-partner task fixes the whole partner; no native designed
    # partner identities or future tokens enter these probe features.
    assert bool(batch[f"{partner}_visible"].all())
    identity_spatial = (identity[:, :, None] *
                        torch.cat([torch.ones_like(spatial[:, :1]), spatial], -1)[:, None, :])
    if compact:
        fields = [F.log_softmax(target_logits, -1),
                  pool(spatial), denominator[:, None].log1p()]
        if full_atom_probe:
            span = 4 * (FULL_RBF_BINS + 1)
            start = SAFE_FEATURE_DIM + (0 if side == "protein" else span)
            full = edge[:, start:start + span]
            # Identity-dependent atoms belong only to the genuinely fixed
            # opposite polymer; all design positions remain safe-only.
            near = full[:, :4 * FULL_RBF_BINS].reshape(-1, 4, FULL_RBF_BINS).amax(-1)
            fields.append(pool(torch.cat([near, full[:, 4 * FULL_RBF_BINS:]], -1)))
        common = torch.cat(fields, dim=-1)
        pair = pool(identity_spatial[:, :, :5].flatten(1))
    else:
        common = torch.cat([
            F.log_softmax(target_logits, -1),
            batch[f"{side}_decode"],
            pool(edge[:, :SAFE_FEATURE_DIM]),
            pool(batch[f"{partner}_struct"][partner_index]),
            denominator[:, None].log1p()], dim=-1)
        pair = pool(identity_spatial.flatten(1))
    truth = batch[f"{side}_target"]
    return common[covered], pair[covered], target_logits[covered], truth[covered]


def _score(model: torch.nn.Linear, data: list[tuple], id_features: bool,
           mean: torch.Tensor, std: torch.Tensor, bound: float) -> dict:
    nll, recovery, prior_recovery, n_sites, repairs, regressions = [], [], [], [], 0, 0
    with torch.no_grad():
        for common, pair, prior, truth in data:
            features = torch.cat([common, pair], -1) if id_features else common
            features = ((features - mean) / std).clamp(-6, 6)
            logits = prior + bound * torch.tanh(model(features) / bound)
            old = prior.argmax(-1)
            new = logits.argmax(-1)
            nll.append(float(F.cross_entropy(logits, truth)))
            recovery.append(float((new == truth).float().mean()))
            prior_recovery.append(float((old == truth).float().mean()))
            n_sites.append(len(truth))
            repairs += int(((old != truth) & (new == truth)).sum())
            regressions += int(((old == truth) & (new != truth)).sum())
    return {"n_complexes": len(data), "n_covered_sites": sum(n_sites),
            "nll_macro": float(np.mean(nll)),
            "recovery_macro": float(np.mean(recovery)),
            "prior_recovery_macro": float(np.mean(prior_recovery)),
            "delta_recovery_macro_pp": float(100 * np.mean(np.array(recovery) - prior_recovery)),
            "repairs": repairs, "regressions": regressions}


def _fit(data: list[tuple], held: list[tuple], id_features: bool,
         bound: float, epochs: int, lr: float,
         model_path: Path | None = None) -> dict:
    def features(item: tuple) -> torch.Tensor:
        return torch.cat([item[0], item[1]], -1) if id_features else item[0]
    all_features = torch.cat([features(item) for item in data])
    mean = all_features.mean(0)
    std = all_features.std(0).clamp_min(0.1)
    # The output dimension must be the full vocabulary, even when a small
    # Train subset lacks one of the less frequent amino acids.
    vocab = data[0][2].shape[-1]
    model = torch.nn.Linear(all_features.shape[-1], vocab).to(all_features.device)
    torch.nn.init.zeros_(model.weight)
    torch.nn.init.zeros_(model.bias)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    x = torch.cat([((features(item) - mean) / std).clamp(-6, 6)
                   for item in data])
    prior = torch.cat([item[2] for item in data])
    target = torch.cat([item[3] for item in data])
    weights = torch.cat([
        prior.new_full((len(item[3]),), 1.0 / (len(data) * len(item[3])))
        for item in data])
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        logits = prior + bound * torch.tanh(model(x) / bound)
        loss = (F.cross_entropy(logits, target, reduction="none") *
                weights).sum()
        loss = loss + 0.001 * model.weight.square().mean()
        loss.backward()
        opt.step()
    if model_path is not None:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"weight": model.weight.detach().cpu(),
                    "bias": model.bias.detach().cpu(),
                    "mean": mean.detach().cpu(), "std": std.detach().cpu(),
                    "bound": bound, "id_features": id_features,
                    "n_fit_complexes": len(data)}, model_path)
    return {"train": _score(model, data, id_features, mean, std, bound),
            "held_train": _score(model, held, id_features, mean, std, bound),
            "n_features": all_features.shape[-1], "epochs": epochs,
            "lr": lr}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/benchmark_minimal_bilateral.yaml")
    parser.add_argument("--train-components", type=int, default=80)
    parser.add_argument("--held-components", type=int, default=40)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--compact", action="store_true",
                        help="Low-dimensional prior + geometry + identity RBF control")
    parser.add_argument("--full-atom-probe", action="store_true",
                        help="Use legal fixed-partner atoms; requires --compact")
    parser.add_argument("--output", required=True)
    parser.add_argument("--save-model-dir", default=None)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    config = yaml.safe_load((root / args.config).read_text())
    if args.full_atom_probe:
        if not args.compact:
            raise ValueError("full-atom probe needs the compact readout")
        config["geometry"]["atom_policy"] = "task_aware_fixed_partner_full"
    from prmpnn_benchmark import metrics
    from prmpnn_benchmark.audit import (interface_contact_pairs_from_payload,
                                        interface_masks_from_payload)
    from prmpnn_benchmark.data import backbone_from_payload, load_payload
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
    pp, rp = priors.load(args.device)
    device = torch.device(args.device)
    rows = {item["complex_id"]: item for item in
            _load_jsonl(root / "baselines/common/train.jsonl")}
    by_component = defaultdict(list)
    with (root / "data/split/component_manifest.csv").open(newline="") as handle:
        for entry in csv.DictReader(handle):
            if entry["split"] == "train" and entry["complex_id"] in rows:
                by_component[entry["component_id"]].append(entry["complex_id"])
    chosen = list(by_component)
    np.random.default_rng(20261123).shuffle(chosen)
    take = args.train_components + args.held_components
    if take > len(chosen):
        raise ValueError("requested more Train components than available")
    selected = [(component, sorted(by_component[component])[0])
                for component in chosen[:take]]
    audit = {"split": "train", "test_accessed": False,
             "fit_components": args.train_components,
             "held_train_components": args.held_components,
             "seed": 20261123, "epochs": args.epochs,
             "compact": args.compact, "full_atom_probe": args.full_atom_probe,
             "conditions": {}}
    for side, bound, policy in (("protein", 2.0, "protein_first"),
                                 ("rna", 1.5, "rna_first")):
        fit, held = [], []
        for index, (_, complex_id) in enumerate(selected):
            condition = (f"{side}_only", "global", "known_partner", policy)
            batch = _prepare(
                rows[complex_id], *condition,
                stable_seed("partner-probe", complex_id, *condition),
                config, pp, rp, device, modules)
            item = _features(batch, side, args.compact, args.full_atom_probe)
            if item[3].numel():
                (fit if index < args.train_components else held).append(
                    tuple(t.detach() for t in item))
            if index % 20 == 19:
                print(f"{side}: {index + 1}/{len(selected)}", flush=True)
        if not fit or not held:
            raise ValueError(f"no covered training/held sites for {side}")
        audit["conditions"][side] = {
            "geometry_prior": _fit(
                fit, held, False, bound, args.epochs, 0.01,
                Path(args.save_model_dir) / f"{side}_geometry.pt"
                if args.save_model_dir else None),
            "identity_geometry_prior": _fit(
                fit, held, True, bound, args.epochs, 0.01,
                Path(args.save_model_dir) / f"{side}_identity.pt"
                if args.save_model_dir else None)}
        print(json.dumps({side: audit["conditions"][side]}), flush=True)
    audit["code_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    out = root / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(out)}), flush=True)


if __name__ == "__main__":
    main()
