"""Train-only RNA candidate-query control on real frozen-prior rollouts.

Uses only genuinely fixed Protein partner identities and full atoms.
The selected Train components are held out in their entirety; this is
not a promoted model or a joint-task evaluation.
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


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _score(model, examples, *, ablate_contact=False, ablate_identity=False):
    rows = []
    model.eval()
    with torch.no_grad():
        for contact, identity, prior, truth, component, n_design in examples:
            if not len(truth):
                rows.append({
                    "component": component, "design": n_design,
                    "covered": 0, "repairs": 0, "regressions": 0,
                    "delta_overall_pp": 0., "delta_covered_pp": 0.,
                    "nll_delta_covered": 0.,
                })
                continue
            old = prior.argmax(-1)
            adapted = model(prior, contact, identity,
                            torch.ones(len(prior), dtype=torch.bool,
                                       device=prior.device),
                            ablate_contact=ablate_contact,
                            ablate_identity=ablate_identity)
            new = adapted.argmax(-1)
            repairs = int(((old != truth) & (new == truth)).sum())
            regressions = int(((old == truth) & (new != truth)).sum())
            rows.append({
                "component": component, "design": n_design,
                "covered": len(truth),
                "repairs": repairs, "regressions": regressions,
                "delta_overall_pp": 100 * (repairs - regressions) / n_design,
                "delta_covered_pp": 100 * (repairs - regressions) / len(truth),
                "nll_delta_covered": float(
                    F.cross_entropy(adapted, truth) -
                    F.cross_entropy(prior, truth)),
            })
    if not rows:
        raise ValueError("no rows to score")
    by_component = defaultdict(list)
    for row in rows:
        by_component[row["component"]].append(row)
    component_delta = [
        float(np.mean([r["delta_overall_pp"] for r in group]))
        for group in by_component.values()]
    rng = np.random.default_rng(20261124)
    bootstrap = np.asarray(component_delta)
    indices = rng.integers(len(bootstrap), size=(4000, len(bootstrap)))
    return {
        "n_complexes": len(rows), "n_components": len(by_component),
        "n_covered_sites": sum(r["covered"] for r in rows),
        "n_design_sites": sum(r["design"] for r in rows),
        "repairs": sum(r["repairs"] for r in rows),
        "regressions": sum(r["regressions"] for r in rows),
        "macro_overall_pp": float(np.mean(component_delta)),
        "component_bootstrap_95ci_pp": np.quantile(
            bootstrap[indices].mean(1), [0.025, 0.975]).tolist(),
        "micro_overall_pp": 100 * sum(
            r["repairs"] - r["regressions"] for r in rows
        ) / sum(r["design"] for r in rows),
        "macro_covered_pp": float(np.mean([
            r["delta_covered_pp"] for r in rows])),
        "macro_nll_delta_covered": float(np.mean([
            r["nll_delta_covered"] for r in rows])),
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--fit-components", type=int, default=209)
    parser.add_argument("--held-components", type=int, default=40)
    parser.add_argument("--max-fit-per-component", type=int, default=4)
    parser.add_argument("--inner-components", type=int, default=0,
                        help="Disjoint Train components for checkpoint selection")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--bound", type=float, default=1.0)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--objective", choices=("ce", "repair_margin"),
                        default="ce")
    parser.add_argument("--couple-partner-identity", action="store_true")
    parser.add_argument("--cache-input", default=None)
    parser.add_argument("--cache-output", default=None)
    parser.add_argument("--cache-only", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root / "scripts"), str(root)]
    from train_generated_geometry import DirectPrior
    from train_prmpnn import _install_pri_root, _load_jsonl, _prepare
    if Path(_prepare.__code__.co_filename).resolve() != (
            root / "scripts/train_prmpnn.py").resolve():
        raise RuntimeError("loaded obsolete training task builder")
    from prmpnn_benchmark.audit import (interface_contact_pairs_from_payload,
                                        interface_masks_from_payload)
    from prmpnn_benchmark.candidate_atom_contact import (
        KnownProteinCandidateHead, PairedProteinCandidateHead,
        fixed_protein_contact_features,
        fixed_protein_identity_context, train_templates)
    from prmpnn_benchmark.data import backbone_from_payload, load_payload
    from prmpnn_benchmark.geometry import build_safe_graph
    from prmpnn_benchmark.inference import generate_autoregressive
    from prmpnn_benchmark.prior import FrozenMPNNWrapper
    from prmpnn_benchmark.tasks import (make_design_masks,
                                        make_global_decode_ranks,
                                        make_hierarchical_decode_ranks,
                                        make_paired_hierarchical_decode_ranks,
                                        stable_seed)
    from prmpnn_benchmark.v3 import graph_shells, neighbor_adjacency
    config = yaml.safe_load((root / "configs/benchmark_normalized_geometry_v1.yaml")
                            .read_text())
    _install_pri_root(config)
    from pri import priors
    modules = locals()
    device = torch.device("cuda:0")
    pp, rp = priors.load("cuda:0")
    rows = {row["complex_id"]: row for row in
            _load_jsonl(root / "baselines/common/train.jsonl")}
    by_component = defaultdict(list)
    manifest = root / "data/split/component_manifest.csv"
    with manifest.open(newline="") as handle:
        for record in csv.DictReader(handle):
            if record["split"] == "train" and record["complex_id"] in rows:
                by_component[record["component_id"]].append(record["complex_id"])
    components = list(by_component)
    np.random.default_rng(20261124).shuffle(components)
    if (args.fit_components <= args.inner_components or
            args.inner_components < 0 or args.held_components <= 0 or
            args.fit_components + args.held_components > len(components)):
        raise ValueError("fit/held Train components must be disjoint")
    fit_ids = components[:args.fit_components]
    train_ids = fit_ids[:len(fit_ids) - args.inner_components]
    inner_ids = fit_ids[len(fit_ids) - args.inner_components:]
    held_ids = components[args.fit_components:
                          args.fit_components + args.held_components]
    fit_selected = [(component, complex_id) for component in train_ids
                    for complex_id in sorted(by_component[component])[
                        :args.max_fit_per_component
                        if args.max_fit_per_component > 0 else None]]
    inner_selected = [(component, sorted(by_component[component])[0])
                      for component in inner_ids]
    held_selected = [(component, sorted(by_component[component])[0])
                     for component in held_ids]
    if args.cache_input:
        cache = torch.load(root / args.cache_input,
                           map_location=device, weights_only=False)
        if (cache.get("test_accessed") is not False or
                cache["train_ids"] != train_ids or
                cache["inner_ids"] != inner_ids or
                cache["held_ids"] != held_ids or
                cache["fit_selected"] != fit_selected or
                cache["couple_partner_identity"] != args.couple_partner_identity or
                cache.get("task_builder_sha256") != _hash(
                    root / "scripts/train_prmpnn.py") or
                cache["component_manifest_sha256"] != _hash(manifest) or
                cache["feature_code_sha256"] != _hash(
                    root / "prmpnn_benchmark/candidate_atom_contact.py") or
                cache["config_sha256"] != _hash(
                    root / "configs/benchmark_normalized_geometry_v1.yaml")):
            raise ValueError("cached state does not match Train component protocol")
        fit, inner, held = cache["fit"], cache["inner"], cache["held"]
        templates = cache["templates"]
    else:
        template_records = []
        for _, complex_id in fit_selected[:80]:
            template_records.extend(load_payload(
                rows[complex_id]["payload_path"])["atoms"]["rna"])
        templates = train_templates(template_records)
        fit, inner, held = [], [], []
        with torch.no_grad():
            for index, (component, complex_id) in enumerate(
                    fit_selected + inner_selected + held_selected):
                row = rows[complex_id]
                batch = _prepare(
                    row, "rna_only", "global", "known_partner", "rna_first",
                    stable_seed("prior-generated-history", complex_id),
                    config, pp, rp, device, modules)
                baseline = generate_autoregressive(
                    DirectPrior(), batch, temperature=0)
                payload = load_payload(row["payload_path"])
                fixed = ~batch["protein_design"]
                contact = fixed_protein_contact_features(
                    payload["sample"]["rna"], payload["atoms"]["protein"],
                    batch["graph"], fixed, templates,
                    partner_atom_policy="roles",
                    couple_partner_identity=args.couple_partner_identity)
                identity = fixed_protein_identity_context(
                    batch["protein_tokens"], batch["graph"], fixed)
                prior = baseline.rna_step_logits
                design = batch["rna_design"].bool()
                covered = design & batch["graph"].r_has_edge & (
                    contact.abs().sum(dim=tuple(range(1, contact.ndim))) > 0)
                if covered.any():
                    target = batch["rna_target"]
                    destination = (fit if index < len(fit_selected) else
                                   inner if index < len(fit_selected) + len(inner_selected)
                                   else held)
                    destination.append(
                        (contact[covered], identity[covered], prior[covered],
                         target[covered], component, int(design.sum())))
                elif index >= len(fit_selected):
                    destination = (
                        inner if index < len(fit_selected) + len(inner_selected)
                        else held)
                    destination.append(
                        (contact[:0], identity[:0], prior[:0],
                         batch["rna_target"][:0], component, int(design.sum())))
                if (index + 1) % 25 == 0:
                    print(json.dumps({"completed": index + 1,
                                      "total": (len(fit_selected) +
                                                len(inner_selected) +
                                                len(held_selected)),
                                      "fit": len(fit), "inner": len(inner),
                                      "held": len(held)}),
                          flush=True)
        if args.cache_output:
            path = root / args.cache_output
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "train_ids": train_ids, "inner_ids": inner_ids,
                "held_ids": held_ids, "fit_selected": fit_selected,
                "couple_partner_identity": args.couple_partner_identity,
                "task_builder_sha256": _hash(
                    root / "scripts/train_prmpnn.py"),
                "component_manifest_sha256": _hash(manifest),
                "feature_code_sha256": _hash(
                    root / "prmpnn_benchmark/candidate_atom_contact.py"),
                "config_sha256": _hash(
                    root / "configs/benchmark_normalized_geometry_v1.yaml"),
                "templates": templates, "fit": fit, "inner": inner,
                "held": held, "test_accessed": False}, path)
            print(json.dumps({"cache_output": str(path),
                              "n_fit": len(fit), "n_inner": len(inner),
                              "n_held": len(held)}), flush=True)
    if len({item[4] for item in inner}) != args.inner_components:
        raise ValueError("incomplete inner component accounting")
    if len({item[4] for item in held}) != args.held_components:
        raise ValueError("incomplete held component accounting")
    if args.cache_only:
        if not args.cache_output:
            raise ValueError("--cache-only requires --cache-output")
        return
    torch.manual_seed(20261124)
    model_class = (PairedProteinCandidateHead if args.couple_partner_identity
                   else KnownProteinCandidateHead)
    model = model_class(
        bound=args.bound, hidden=args.hidden).to(device)
    all_c = torch.cat([item[0] for item in fit])
    all_i = torch.cat([item[1] for item in fit])
    with torch.no_grad():
        model.contact_mean.copy_(all_c.mean(0))
        model.contact_std.copy_(all_c.std(0).clamp_min(0.1))
        if not args.couple_partner_identity:
            model.identity_mean.copy_(all_i.mean(0))
            model.identity_std.copy_(all_i.std(0).clamp_min(0.1))
    prior = torch.cat([item[2] for item in fit])
    target = torch.cat([item[3] for item in fit])
    count = defaultdict(int)
    for item in fit:
        count[item[4]] += len(item[3])
    represented = len(count)
    weights = torch.cat([prior.new_full((len(item[3]),),
                          1. / (represented * count[item[4]]))
                         for item in fit])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003,
                                  weight_decay=1e-4)
    best_score = 0.
    best_epoch = 0
    best_state = {name: tensor.detach().clone()
                  for name, tensor in model.state_dict().items()}
    inner_history = []
    for epoch in range(args.epochs):
        optimizer.zero_grad(set_to_none=True)
        adapted = model(prior, all_c, all_i,
                        torch.ones(len(prior), dtype=torch.bool, device=device))
        if args.objective == "repair_margin":
            target_logit = adapted.gather(-1, target[:, None]).squeeze(-1)
            other = adapted.scatter(1, target[:, None], -1e4)
            competitor = torch.logsumexp(other, -1)
            rank_loss = F.softplus((competitor - target_logit + 0.2) / 0.5)
            correct_weight = torch.where(prior.argmax(-1) == target, 2., 1.)
            loss = (rank_loss * weights * correct_weight).sum()
        else:
            loss = (F.cross_entropy(adapted, target, reduction="none") *
                    weights).sum()
        prior_correct = prior.argmax(-1) == target
        log_p = F.log_softmax(adapted[prior_correct], -1)
        p0 = F.softmax(prior[prior_correct], -1)
        kl = F.kl_div(log_p, p0, reduction="none").sum(-1)
        loss = loss + 0.3 * (kl * weights[prior_correct]).sum()
        loss = loss + 0.001 * (adapted - prior).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        if (epoch + 1) % 25 == 0:
            if inner:
                result = _score(model, inner)
                value = result["macro_overall_pp"]
                inner_history.append({
                    "epoch": epoch + 1,
                    "macro_overall_pp": value,
                    "nll_delta_covered": result["macro_nll_delta_covered"],
                    "repairs": result["repairs"],
                    "regressions": result["regressions"],
                })
                if value > best_score and result["repairs"] > result["regressions"]:
                    best_score = value
                    best_epoch = epoch + 1
                    best_state = {name: tensor.detach().clone()
                                  for name, tensor in model.state_dict().items()}
            print(json.dumps({"epoch": epoch + 1,
                              "loss": float(loss.detach()),
                              "inner_macro_pp": (
                                  inner_history[-1]["macro_overall_pp"]
                                  if inner else None)}), flush=True)
    if inner:
        model.load_state_dict(best_state)
    report = {
        "split": "train", "test_accessed": False,
        "status": "site-level known-partner generated-prior-history control",
        "architecture": ("paired_protein_candidate_atom_v1"
                         if args.couple_partner_identity
                         else "known_protein_candidate_atom_v1"),
        "free_running_checked": False,
        "args": vars(args), "fit_components": train_ids,
        "inner_components": inner_ids,
        "held_components": held_ids,
        "n_fit_complexes": len(fit_selected),
        "model_init_seed": 20261124,
        "selected_epoch": best_epoch if inner else args.epochs,
        "inner_selection_history": inner_history,
        "template_source": "fit Train complexes only",
        "component_manifest_sha256": _hash(manifest),
        "code_sha256": _hash(Path(__file__)),
        "fit": _score(model, fit[:min(50, len(fit))]),
        "inner": _score(model, inner) if inner else None,
        "held": _score(model, held),
        "held_no_contact": _score(model, held, ablate_contact=True),
        "held_no_identity": _score(model, held, ablate_identity=True),
    }
    output = root / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"architecture": report["architecture"],
                "model": model.state_dict(), "templates": templates,
                "provenance": {
                    "split": "train",
                    "condition": "rna_only/global/known_partner/rna_first",
                    "history": "actual frozen-prior greedy rollout",
                    "seed_policy": "stable_seed('prior-generated-history', complex_id)",
                    "architecture": report["architecture"],
                    "objective": args.objective,
                    "fit_components": train_ids,
                    "inner_components": inner_ids,
                    "held_components": held_ids,
                    "component_manifest_sha256": report[
                        "component_manifest_sha256"],
                    "code_sha256": report["code_sha256"],
                    "selected_epoch": report["selected_epoch"],
                    "test_accessed": False,
                }}, output.with_suffix(".pt"))
    output.write_text(json.dumps(report, indent=2))
    print(json.dumps({"output": str(output), "held": {
        key: {name: value for name, value in report[key].items()
              if name != "rows"} for key in (
                  "held", "held_no_contact", "held_no_identity")}}), flush=True)


if __name__ == "__main__":
    main()
