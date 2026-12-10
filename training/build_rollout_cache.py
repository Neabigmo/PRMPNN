"""Train a fresh bilateral pair potential on genuine frozen-prior rollouts.

All checkpoint selection uses disjoint Train components and real greedy
generation. Val/Test are intentionally not loaded by this script.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import dataclasses
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F
import yaml


TASKS = (
    ("protein_only", "global", "known_partner", "protein_first"),
    ("rna_only", "global", "known_partner", "rna_first"),
    ("joint", "global", "partial_partner", "joint_random"),
)


class DirectPrior:
    def __call__(self, **inputs):
        return {"protein_logits": inputs["protein_prior_logits"],
                "rna_logits": inputs["rna_prior_logits"]}


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _compact(batch, baseline, component: str, task: str, complex_id: str):
    if batch["graph"].pair_candidate_geometry is None:
        raise ValueError(f"missing pair geometry in {task} / {complex_id}")
    fields = ("protein_structure_only_logits", "rna_structure_only_logits",
              "protein_visible", "rna_visible", "protein_design", "rna_design",
              "protein_rank", "rna_rank", "protein_target", "rna_target")
    record = {key: batch[key].detach().cpu() for key in fields}
    record.update({
        "protein_prior_logits": baseline.protein_prior_step_logits.cpu(),
        "rna_prior_logits": baseline.rna_prior_step_logits.cpu(),
        "protein_tokens": baseline.protein_sequence.cpu(),
        "rna_tokens": baseline.rna_sequence.cpu(),
        "protein_fixed": record["protein_visible"].clone(),
        "rna_fixed": record["rna_visible"].clone(),
        "graph": batch["graph"].to("cpu"),
        "complex_id": complex_id, "component": component,
        "task": task,
    })
    # The cache contains a *completed* generated trajectory. Decode ranks
    # restore the legal prefix per target; these flags must include generated
    # residues, while *_fixed stays the immutable initial partner mask.
    for side in ("protein", "rna"):
        record[f"{side}_visible"] = (
            record[f"{side}_visible"] | record[f"{side}_design"])
    for side in ("protein", "rna"):
        design = record[f"{side}_design"]
        if design.any() and not torch.isfinite(
                record[f"{side}_prior_logits"][design]).all():
            raise ValueError(f"incomplete exact {side} rollout state: {complex_id}")
    return record


def _device(record: dict, device: torch.device) -> dict:
    return {key: (value.to(device) if hasattr(value, "to") else value)
            for key, value in record.items()}


def _site_legality(record: dict, side: str) -> torch.Tensor:
    """Fraction of each design site's pair edges whose partner identity is
    legal (fixed or already generated) at the site's own decode rank."""
    graph = record["graph"]
    pi, ri = graph.edge_index
    if side == "protein":
        own, partner = pi, ri
        pf, pd, pr = (record["rna_fixed"], record["rna_design"],
                      record["rna_rank"])
        n = graph.n_protein
    else:
        own, partner = ri, pi
        pf, pd, pr = (record["protein_fixed"], record["protein_design"],
                      record["protein_rank"])
        n = graph.n_rna
    if not len(own):
        return torch.ones(n, device=record[f"{side}_design"].device)
    own_rank = record[f"{side}_rank"][own]
    legal_e = (pf[partner].bool() |
               (pd[partner].bool() & (pr[partner] < own_rank))).float()
    cnt = legal_e.new_zeros(n)
    legal = legal_e.new_zeros(n)
    cnt.index_add_(0, own, torch.ones_like(legal_e))
    legal.index_add_(0, own, legal_e)
    return legal / cnt.clamp_min(1.)


def _drop_edges(record: dict, prob: float) -> dict:
    """Training-time edge dropout: the forward pass sees a random subset of
    the pair graph, so a site cannot overfit one exact evidence configuration.
    Supervision masks still use the original record."""
    graph = record["graph"]
    ei = graph.edge_index
    n_edges = len(ei[0])
    if not n_edges:
        return record
    keep = torch.rand(n_edges, device=ei[0].device) >= prob
    idx = torch.nonzero(keep).squeeze(-1)
    if not len(idx) or len(idx) == n_edges:
        return record
    new_ei = (ei[0][idx], ei[1][idx]) if isinstance(ei, (tuple, list)) \
        else ei[:, idx]
    repl = {"edge_index": new_ei, "distances": graph.distances[idx]}
    if graph.edge_features is not None:
        repl["edge_features"] = graph.edge_features[idx]
    if graph.pair_candidate_geometry is not None:
        repl["pair_candidate_geometry"] = graph.pair_candidate_geometry[idx]
    rec2 = dict(record)
    rec2["graph"] = dataclasses.replace(graph, **repl)
    return rec2


def _pair_compat_loss(output: dict, record: dict) -> torch.Tensor | None:
    """Direct supervision of the pair compatibility table with native pairings.

    Each edge contributes a 20-way and a 4-way ranking of the true partner
    pair against alternatives, so the table receives dense chemistry signal
    that never passes through the noisy decode-state partner distribution."""
    score = output.get("pair_score")
    if score is None:
        return None
    graph = record["graph"]
    pi, ri = graph.edge_index
    a_true = record["protein_target"][pi].long().clamp(0, 19)
    b_true = record["rna_target"][ri].long().clamp(0, 3)
    s_correct = score.gather(1, a_true[:, None, None].expand(-1, 1, 4))
    s_correct = s_correct.gather(2, b_true[:, None, None]).squeeze(-1).squeeze(-1)
    alt_p = score.gather(2, b_true[:, None, None].expand(-1, 20, 1)).squeeze(2)
    comp_p = torch.logsumexp(
        alt_p.scatter(1, a_true[:, None], -1e4), -1)
    alt_r = score.gather(1, a_true[:, None, None].expand(-1, 1, 4)).squeeze(1)
    comp_r = torch.logsumexp(
        alt_r.scatter(1, b_true[:, None], -1e4), -1)
    loss_p = F.softplus((comp_p - s_correct + 0.2) / 0.7)
    loss_r = F.softplus((comp_r - s_correct + 0.2) / 0.7)
    return (loss_p + loss_r).mean()


def _loss(model, record: dict, preserve_weight: float = 0.8,
          kl_weight: float = 0.25, legality_weight: float = 0.,
          edge_dropout: float = 0., pair_aux_weight: float = 0.) -> torch.Tensor:
    output = model(**(_drop_edges(record, edge_dropout)
                      if edge_dropout else record))
    terms = []
    for side in ("protein", "rna"):
        evidence = (record["graph"].p_has_edge if side == "protein"
                    else record["graph"].r_has_edge)
        design = record[f"{side}_design"].bool() & evidence
        if not design.any():
            continue
        logits = output[f"{side}_logits"][design]
        prior = record[f"{side}_prior_logits"][design].detach()
        target = record[f"{side}_target"][design].long()
        native = logits.gather(1, target[:, None]).squeeze(1)
        competitor = torch.logsumexp(
            logits.scatter(1, target[:, None], -1e4), -1)
        preserve = prior.argmax(-1) == target
        site_w = torch.ones_like(native)
        if legality_weight:
            site_w = 1 - legality_weight + legality_weight * _site_legality(
                record, side)[design]
        rank = F.softplus((competitor - native + 0.2) / 0.7)
        ranking = (rank * site_w *
                   torch.where(preserve, preserve_weight, 1.)).mean()
        if preserve.any() and kl_weight:
            kl = F.kl_div(
                F.log_softmax(logits[preserve], -1),
                F.softmax(prior[preserve], -1),
                reduction="batchmean")
            ranking = ranking + kl_weight * kl
        terms.append(ranking)
    if not terms:
        raise ValueError("no designed sites")
    total = torch.stack(terms).mean()
    if pair_aux_weight:
        aux = _pair_compat_loss(output, record)
        if aux is not None:
            total = total + pair_aux_weight * aux
    return total


@torch.no_grad()
def _static_score(model, records, device):
    model.eval()
    groups = defaultdict(list)
    for cpu in records:
        record = _device(cpu, device)
        output = model(**record)
        for side in ("protein", "rna"):
            design = record[f"{side}_design"].bool()
            if not design.any():
                continue
            truth = record[f"{side}_target"][design]
            prior = record[f"{side}_prior_logits"][design].argmax(-1) == truth
            adapted = output[f"{side}_logits"][design].argmax(-1) == truth
            groups[f"{cpu['task']}/{side}"].append(
                100. * float(adapted.float().mean() - prior.float().mean()))
    return {key: float(np.mean(values)) for key, values in groups.items()}


def _score_rows(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[f"{row['task']}/{row['side']}"].append(row)
    results = {}
    rng = np.random.default_rng(20261125)
    for condition, records in groups.items():
        deltas = np.asarray([record["delta_pp"] for record in records])
        sample = rng.integers(len(deltas), size=(3000, len(deltas)))
        results[condition] = {
            "components": len(deltas),
            "macro_delta_pp": float(deltas.mean()),
            "component_bootstrap_95ci_pp":
                np.quantile(deltas[sample].mean(1), [0.025, 0.975]).tolist(),
            "micro_delta_pp": 100 * sum(
                row["repairs"] - row["regressions"] for row in records) /
                sum(row["design"] for row in records),
            "repairs": sum(row["repairs"] for row in records),
            "regressions": sum(row["regressions"] for row in records),
        }
    return results


@torch.no_grad()
def _free_score(model, records, rows, prepare, device, *, include_rows=False):
    from prmpnn_benchmark.inference import generate_autoregressive

    model.eval()
    results = []
    base_cache = {}
    for number, cpu in enumerate(records):
        batch = prepare(
            rows[cpu["complex_id"]], *next(
                task for task in TASKS if task[0] == cpu["task"]),
            cpu["seed"], base_cache)
        for side in ("protein", "rna"):
            if not torch.equal(batch[f"{side}_rank"].cpu(),
                               cpu[f"{side}_rank"]):
                raise ValueError("regenerated task differs from Train cache")
        generated = generate_autoregressive(model, batch, temperature=0)
        for side in ("protein", "rna"):
            design = batch[f"{side}_design"].bool()
            if not design.any():
                continue
            truth = batch[f"{side}_target"][design]
            before = cpu[f"{side}_tokens"].to(device)[design] == truth
            after = getattr(generated, f"{side}_sequence")[design] == truth
            results.append({
                "component": cpu["component"], "complex_id": cpu["complex_id"],
                "task": cpu["task"], "side": side,
                "design": int(design.sum()),
                "repairs": int((~before & after).sum()),
                "regressions": int((before & ~after).sum()),
                "delta_pp": 100. * float(after.float().mean() -
                                         before.float().mean()),
            })
        if (number + 1) % 15 == 0:
            print(json.dumps({"free_completed": number + 1,
                              "free_total": len(records)}), flush=True)
    return _score_rows(results), results if include_rows else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--cache-output", required=True)
    parser.add_argument("--cache-input")
    parser.add_argument("--fit-components", type=int, default=160)
    parser.add_argument("--inner-components", type=int, default=20)
    parser.add_argument("--held-components", type=int, default=40)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--preserve-weight", type=float, default=0.8)
    parser.add_argument("--kl-weight", type=float, default=0.25)
    parser.add_argument("--site-readout", action="store_true")
    parser.add_argument("--protein-bound", type=float, default=2.0)
    parser.add_argument("--rna-bound", type=float, default=1.5)
    parser.add_argument("--legality-weight", type=float, default=0.)
    parser.add_argument("--edge-dropout", type=float, default=0.)
    parser.add_argument("--pair-aux-weight", type=float, default=0.)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    # The repository root also contains a legacy train_prmpnn.py. The
    # protocol-aware task builder lives in scripts/ and must win imports.
    sys.path[:0] = [str(root / "training"), str(root)]
    from train_prmpnn import _install_pri_root, _load_jsonl, _prepare
    if Path(_prepare.__code__.co_filename).resolve() != (
            root / "training/train_prmpnn.py").resolve():
        raise RuntimeError("loaded obsolete training task builder")
    from prmpnn_benchmark.audit import (
        interface_contact_pairs_from_payload, interface_masks_from_payload)
    from prmpnn_benchmark.bilateral_pair_v1 import BilateralPairV1
    from prmpnn_benchmark.data import backbone_from_payload, load_payload
    from prmpnn_benchmark.geometry import build_safe_graph
    from prmpnn_benchmark.inference import generate_autoregressive
    from prmpnn_benchmark.prior import FrozenMPNNWrapper
    from prmpnn_benchmark.tasks import (
        make_design_masks, make_global_decode_ranks,
        make_hierarchical_decode_ranks, make_paired_hierarchical_decode_ranks,
        stable_seed)
    from prmpnn_benchmark.v3 import graph_shells, neighbor_adjacency

    config_path = root / "configs/benchmark_normalized_geometry_v1.yaml"
    config = yaml.safe_load(config_path.read_text())
    # Only identity-neutral safe pseudo-atom pairs enter the model.
    config["model"]["protein_contact_geometry"] = True
    config["geometry"]["atom_policy"] = "safe_only"
    _install_pri_root(config)
    from pri import priors
    modules = locals()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    pp, rp = priors.load(str(device))
    data_rows = {row["complex_id"]: row for row in
                 _load_jsonl(root / "baselines/common/train.jsonl")}
    manifest = root / "data/split/component_manifest.csv"
    by_component = defaultdict(list)
    with manifest.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["split"] == "train" and row["complex_id"] in data_rows:
                by_component[row["component_id"]].append(row["complex_id"])
    components = list(by_component)
    np.random.default_rng(20261125).shuffle(components)
    if (args.inner_components >= args.fit_components or
            args.fit_components + args.held_components > len(components)):
        raise ValueError("invalid component-disjoint Train protocol")
    fit_ids = components[:args.fit_components - args.inner_components]
    inner_ids = components[
        args.fit_components - args.inner_components:args.fit_components]
    held_ids = components[
        args.fit_components:args.fit_components + args.held_components]
    component_sets = {"fit": fit_ids, "inner": inner_ids, "held": held_ids}
    protocol = {
        "manifest_sha256": _hash(manifest),
        "task_builder_sha256": _hash(root / "training/train_prmpnn.py"),
        "model_sha256": _hash(root / "prmpnn/bilateral_pair_v1.py"),
        "geometry_sha256": _hash(root / "prmpnn/geometry.py"),
        "training_script_sha256": _hash(Path(__file__)),
        "config_sha256": _hash(config_path),
        "tasks": [list(task) for task in TASKS],
        "split": "train", "test_accessed": False,
        "fit_components": fit_ids, "inner_components": inner_ids,
        "held_components": held_ids,
    }

    def prepare(row, task_type, mode, partner, order, seed, base_cache):
        return _prepare(row, task_type, mode, partner, order, seed,
                        config, pp, rp, device, modules,
                        base_cache=base_cache)

    if args.cache_input:
        payload = torch.load(root / args.cache_input, map_location="cpu",
                             weights_only=False)
        if payload["protocol"] != protocol:
            raise ValueError("Train cache violates frozen data/model protocol")
        datasets = payload["datasets"]
    else:
        datasets = {"fit": [], "inner": [], "held": []}
        with torch.no_grad():
            for split, comp_ids in component_sets.items():
                for index, component in enumerate(comp_ids):
                    complex_id = sorted(by_component[component])[0]
                    row = data_rows[complex_id]
                    base_cache = {}
                    for task in TASKS:
                        seed = stable_seed("bilateral-pair-v1", complex_id, task[0])
                        batch = prepare(row, *task, seed, base_cache)
                        baseline = generate_autoregressive(
                            DirectPrior(), batch, temperature=0)
                        example = _compact(
                            batch, baseline, component, task[0], complex_id)
                        example["seed"] = seed
                        datasets[split].append(example)
                    if (index + 1) % 20 == 0:
                        print(json.dumps({
                            "split": split, "cached_components": index + 1,
                            "total_components": len(comp_ids)}), flush=True)
                    base_cache.clear()
        if args.cache_output:
            cache_path = root / args.cache_output
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"protocol": protocol, "datasets": datasets}, cache_path)
            print(json.dumps({"cache": str(cache_path)}), flush=True)
    if args.epochs == 0:
        return
    torch.manual_seed(20261125)
    model = BilateralPairV1(site_readout=args.site_readout,
                            protein_bound=args.protein_bound,
                            rna_bound=args.rna_bound).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=1e-4)
    # Records whose design positions carry no safe cross evidence on either
    # side contribute zero gradient by construction; they must not enter the
    # loss or the per-component normalization (the first pilot crashed on
    # them). Components left with no contributing record are skipped below.
    def _contributing(record):
        graph = record["graph"]
        return any(
            (record[f"{side}_design"].bool() & (
                graph.p_has_edge if side == "protein"
                else graph.r_has_edge).bool()).any()
            for side in ("protein", "rna"))

    record_by_component = defaultdict(list)
    dropped_records = 0
    for record in datasets["fit"]:
        if _contributing(record):
            record_by_component[record["component"]].append(record)
        else:
            dropped_records += 1
    if dropped_records:
        print(json.dumps({"fit_records_dropped_no_evidence":
                          dropped_records}), flush=True)

    # Inner Train is the only source for model selection; held Train is read
    # exactly once after the best checkpoint has been frozen.
    inner_history = []
    epoch_states = {}
    best_state = {name: value.detach().cpu().clone()
                  for name, value in model.state_dict().items()}
    best_epoch, best_min_gain = 0, 0.
    for epoch in range(1, args.epochs + 1):
        model.train()
        shuffled = np.random.default_rng(20261125 + epoch).permutation(fit_ids)
        losses = []
        for component in shuffled:
            if not record_by_component[component]:
                continue
            optimizer.zero_grad(set_to_none=True)
            for example in record_by_component[component]:
                record = _device(example, device)
                loss = _loss(model, record, args.preserve_weight,
                             args.kl_weight, args.legality_weight,
                             args.edge_dropout, args.pair_aux_weight) / len(
                    record_by_component[component])
                loss.backward()
                losses.append(float(loss.detach()))
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
            optimizer.step()
        if epoch in {1, 5, 10, 15, 20, args.epochs}:
            inner_static = _static_score(model, datasets["inner"], device)
            inner_free, _ = _free_score(
                model, datasets["inner"], data_rows, prepare, device)
            checks = ("protein_only/protein", "rna_only/rna",
                      "joint/protein", "joint/rna")
            min_gain = min(inner_free[key]["macro_delta_pp"] for key in checks)
            inner_history.append({
                "epoch": epoch, "fit_loss": float(np.mean(losses)),
                "static": inner_static, "free": inner_free,
                "min_directional_macro_pp": min_gain,
            })
            print(json.dumps({"epoch": epoch,
                              "fit_loss": float(np.mean(losses)),
                              "inner_min_directional_pp": min_gain,
                              "inner_free": {
                                  key: round(inner_free[key]["macro_delta_pp"], 3)
                                  for key in checks}}), flush=True)
            epoch_states[epoch] = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()}
            ck_out = root / args.output
            ck_dir = ck_out.parent / (ck_out.stem + "_epoch_ckpts")
            ck_dir.mkdir(parents=True, exist_ok=True)
            torch.save({"model": epoch_states[epoch], "epoch": epoch},
                       ck_dir / f"ep{epoch}.pt")
            if min_gain > best_min_gain:
                best_min_gain, best_epoch = min_gain, epoch
                best_state = {name: value.detach().cpu().clone()
                              for name, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    held_static = _static_score(model, datasets["held"], device)
    held_free, held_rows = _free_score(
        model, datasets["held"], data_rows, prepare, device,
        include_rows=True)
    # Sensitivity: held performance of the late-training checkpoints, whose
    # inner min-directional can be vetoed by noise in a single direction even
    # when the collapse pathology is absent.  These are reported as
    # diagnostics; the a priori selection above is unchanged.
    epoch_held = {}
    for ep in sorted(epoch_states):
        if ep not in {20, args.epochs}:
            continue
        model.load_state_dict({name: value.to(device)
                               for name, value in epoch_states[ep].items()})
        hf, _ = _free_score(model, datasets["held"], data_rows, prepare,
                            device)
        epoch_held[str(ep)] = hf
        print(json.dumps({"epoch_held_done": ep,
                          "macro": {key: round(hf[key]["macro_delta_pp"], 3)
                                    for key in hf}}), flush=True)
    model.load_state_dict(best_state)
    report = {
        "architecture": "bilateral_pair_v1",
        "protocol": protocol, "args": vars(args),
        "selected_epoch": best_epoch, "inner_history": inner_history,
        "held_static": held_static, "held_free": held_free,
        "held_rows": held_rows, "epoch_held": epoch_held,
        "bilateral_train_gate_passed": bool(
            best_epoch > 0 and all(
                held_free[key]["component_bootstrap_95ci_pp"][0] > 0
                for key in ("protein_only/protein", "rna_only/rna",
                            "joint/protein", "joint/rna"))),
        "test_accessed": False,
    }
    output = root / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "architecture": "bilateral_pair_v1", "model": model.state_dict(),
        "provenance": {
            **protocol, "selected_epoch": best_epoch,
            "bilateral_train_gate_passed": report[
                "bilateral_train_gate_passed"],
            "source_code_sha256": _hash(Path(__file__)),
        },
    }, output.with_suffix(".pt"))
    output.write_text(json.dumps(report, indent=2))
    print(json.dumps({"output": str(output), "selected_epoch": best_epoch,
                      "held_free": held_free,
                      "bilateral_train_gate_passed":
                          report["bilateral_train_gate_passed"]}), flush=True)


if __name__ == "__main__":
    main()
