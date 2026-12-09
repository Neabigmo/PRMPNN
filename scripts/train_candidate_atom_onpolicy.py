"""Train-only one-step on-policy correction using exact rollout prior logits."""
from __future__ import annotations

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


def _rank_loss(model, examples):
    contact = torch.cat([item[0] for item in examples])
    identity = torch.cat([item[1] for item in examples])
    prior = torch.cat([item[2] for item in examples])
    target = torch.cat([item[3] for item in examples])
    counts = defaultdict(int)
    for item in examples:
        counts[item[4]] += len(item[3])
    weights = torch.cat([
        prior.new_full((len(item[3]),),
                       1. / (len(counts) * counts[item[4]]))
        for item in examples])
    adapted = model(prior, contact, identity,
                    torch.ones(len(prior), device=prior.device,
                               dtype=torch.bool))
    correct = prior.argmax(-1) == target
    y = adapted.gather(1, target[:, None]).squeeze(1)
    competitor = torch.logsumexp(
        adapted.scatter(1, target[:, None], -1e4), dim=-1)
    rank_loss = F.softplus((competitor - y + 0.2) / 0.5)
    loss = (rank_loss * weights * torch.where(correct, 2., 1.)).sum()
    kl = F.kl_div(F.log_softmax(adapted[correct], -1),
                  F.softmax(prior[correct], -1),
                  reduction="none").sum(-1)
    return (loss + 0.3 * (kl * weights[correct]).sum() +
            0.001 * (adapted - prior).square().mean())


def _free_score(model, entries):
    from eval_candidate_atom_holdout import CandidateRuntime
    from prmpnn_benchmark.inference import generate_autoregressive

    rows = []
    model.eval()
    with torch.no_grad():
        for component, complex_id, batch, contact, identity, evidence, before in entries:
            result = generate_autoregressive(
                CandidateRuntime(model, contact, identity, evidence, "none"),
                batch, temperature=0)
            design = batch["rna_design"].bool()
            target = batch["rna_target"][design]
            b = before[design] == target
            a = result.rna_sequence[design] == target
            rows.append({
                "component": component, "complex_id": complex_id,
                "design": int(design.sum()), "covered": int(evidence.sum()),
                "repairs": int((~b & a).sum()),
                "regressions": int((b & ~a).sum()),
                "delta_pp": 100 * float(a.float().mean() - b.float().mean()),
            })
    values = np.asarray([row["delta_pp"] for row in rows])
    rng = np.random.default_rng(20261124)
    indices = rng.integers(len(values), size=(5000, len(values)))
    return {
        "n_components": len(rows),
        "macro_delta_pp": float(values.mean()),
        "component_bootstrap_95ci_pp": np.quantile(
            values[indices].mean(1), [0.025, 0.975]).tolist(),
        "micro_delta_pp": 100 * sum(
            row["repairs"] - row["regressions"] for row in rows
        ) / sum(row["design"] for row in rows),
        "repairs": sum(row["repairs"] for row in rows),
        "regressions": sum(row["regressions"] for row in rows),
        "rows": rows,
    }


def main():
    if len(sys.argv) != 5:
        raise SystemExit(
            "usage: train_candidate_atom_onpolicy.py CHECKPOINT "
            "TRAIN_REPORT FEATURE_CACHE OUTPUT")
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root / "scripts"), str(root)]
    from eval_candidate_atom_holdout import CandidateRuntime
    from train_candidate_atom_mlp import _score
    from train_generated_geometry import DirectPrior
    from train_prmpnn import _install_pri_root, _load_jsonl, _prepare
    if Path(_prepare.__code__.co_filename).resolve() != (
            root / "scripts/train_prmpnn.py").resolve():
        raise RuntimeError("loaded obsolete training task builder")
    from prmpnn_benchmark.audit import (interface_contact_pairs_from_payload,
                                        interface_masks_from_payload)
    from prmpnn_benchmark.candidate_atom_contact import (
        KnownProteinCandidateHead, fixed_protein_contact_features,
        fixed_protein_identity_context)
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

    checkpoint_path = root / sys.argv[1]
    source_report = json.loads((root / sys.argv[2]).read_text())
    cache = torch.load(root / sys.argv[3], map_location="cuda:0",
                       weights_only=False)
    checkpoint = torch.load(checkpoint_path, map_location="cuda:0",
                            weights_only=False)
    if (cache.get("test_accessed") is not False or
            cache.get("task_builder_sha256") != _hash(
                root / "scripts/train_prmpnn.py") or
            source_report.get("test_accessed") is not False or
            cache["train_ids"] != source_report["fit_components"] or
            cache["inner_ids"] != source_report["inner_components"] or
            cache["held_ids"] != source_report["held_components"]):
        raise ValueError("Train-only component/cache provenance mismatch")
    output = root / sys.argv[4]
    config = yaml.safe_load(
        (root / "configs/benchmark_normalized_geometry_v1.yaml").read_text())
    _install_pri_root(config)
    from pri import priors
    modules = locals()
    device = torch.device("cuda:0")
    pp, rp = priors.load("cuda:0")
    model = KnownProteinCandidateHead(
        bound=source_report["args"]["bound"],
        hidden=source_report["args"]["hidden"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    rows = {row["complex_id"]: row for row in
            _load_jsonl(root / "baselines/common/train.jsonl")}
    by_component = defaultdict(list)
    manifest = root / "data/split/component_manifest.csv"
    with manifest.open(newline="") as handle:
        for record in csv.DictReader(handle):
            if record["split"] == "train" and record["complex_id"] in rows:
                by_component[record["component_id"]].append(record["complex_id"])
    if (_hash(manifest) != cache["component_manifest_sha256"] or
            _hash(root / "prmpnn_benchmark/candidate_atom_contact.py") !=
            cache["feature_code_sha256"]):
        raise ValueError("Train component manifest or feature code changed")

    def prepare(component, complex_id):
        row = rows[complex_id]
        batch = _prepare(
            row, "rna_only", "global", "known_partner", "rna_first",
            stable_seed("prior-generated-history", complex_id),
            config, pp, rp, device, modules)
        payload = load_payload(row["payload_path"])
        fixed = ~batch["protein_design"]
        contact = fixed_protein_contact_features(
            payload["sample"]["rna"], payload["atoms"]["protein"],
            batch["graph"], fixed, checkpoint["templates"],
            partner_atom_policy="roles")
        identity = fixed_protein_identity_context(
            batch["protein_tokens"], batch["graph"], fixed)
        evidence = (batch["rna_design"] & batch["graph"].r_has_edge &
                    (contact.abs().sum(dim=(1, 2)) > 0))
        return batch, contact, identity, evidence

    selected = {}
    for component, complex_id in cache["fit_selected"]:
        selected.setdefault(component, complex_id)
    online = []
    with torch.no_grad():
        for component in cache["train_ids"][:100]:
            complex_id = selected[component]
            batch, contact, identity, evidence = prepare(component, complex_id)
            generated = generate_autoregressive(
                CandidateRuntime(model, contact, identity, evidence, "none"),
                batch, temperature=0)
            design = batch["rna_design"].bool()
            if not torch.isfinite(
                    generated.rna_prior_step_logits[design]).all():
                raise ValueError("missing exact rollout prior logits")
            replay = model(generated.rna_prior_step_logits[design],
                           contact[design], identity[design], evidence[design])
            error = float((replay - generated.rna_step_logits[design]).abs().max())
            if error > 2e-4:
                raise ValueError("recorded rollout prior does not replay adapter")
            if evidence.any():
                online.append((
                    contact[evidence], identity[evidence],
                    generated.rna_prior_step_logits[evidence],
                    batch["rna_target"][evidence], component,
                    int(design.sum())))
            if len(online) % 25 == 0 and online:
                print(json.dumps({"online_complexes": len(online),
                                  "last_replay_error": error}), flush=True)
    inner_entries = []
    with torch.no_grad():
        for component in cache["inner_ids"]:
            complex_id = sorted(by_component[component])[0]
            batch, contact, identity, evidence = prepare(component, complex_id)
            baseline = generate_autoregressive(
                DirectPrior(), batch, temperature=0)
            inner_entries.append((component, complex_id, batch, contact,
                                  identity, evidence, baseline.rna_sequence))
    best = _free_score(model, inner_entries)
    best_epoch = 0
    best_state = {key: tensor.detach().clone()
                  for key, tensor in model.state_dict().items()}
    history = [{"epoch": 0,
                "inner_free_macro_pp": best["macro_delta_pp"],
                "inner_repairs": best["repairs"],
                "inner_regressions": best["regressions"]}]
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005,
                                  weight_decay=1e-4)
    for epoch in range(1, 21):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = 0.5 * _rank_loss(model, cache["fit"]) + (
            0.5 * _rank_loss(model, online))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        if epoch % 5 == 0:
            result = _free_score(model, inner_entries)
            history.append({"epoch": epoch,
                            "inner_free_macro_pp": result["macro_delta_pp"],
                            "inner_repairs": result["repairs"],
                            "inner_regressions": result["regressions"],
                            "loss": float(loss.detach())})
            print(json.dumps(history[-1]), flush=True)
            if (result["macro_delta_pp"] > best["macro_delta_pp"] and
                    result["repairs"] > result["regressions"]):
                best = result
                best_epoch = epoch
                best_state = {key: tensor.detach().clone()
                              for key, tensor in model.state_dict().items()}
    model.load_state_dict(best_state)
    held_entries = []
    with torch.no_grad():
        for component in cache["held_ids"]:
            complex_id = sorted(by_component[component])[0]
            batch, contact, identity, evidence = prepare(component, complex_id)
            baseline = generate_autoregressive(
                DirectPrior(), batch, temperature=0)
            held_entries.append((component, complex_id, batch, contact,
                                 identity, evidence, baseline.rna_sequence))
    outer = _free_score(model, held_entries)
    report = {
        "split": "train", "test_accessed": False,
        "condition": "rna_only/global/known_partner/rna_first",
        "architecture": "known_protein_candidate_atom_v1",
        "history": "exact model-generated on-policy prior step logits",
        "history_replay_verified": True,
        "fit_components": cache["train_ids"],
        "on_policy_components": cache["train_ids"][:100],
        "inner_components": cache["inner_ids"],
        "held_components": cache["held_ids"],
        "source_checkpoint_sha256": _hash(checkpoint_path),
        "model_init_seed": source_report["model_init_seed"],
        "selected_epoch": best_epoch,
        "inner_selection_history": history,
        "inner_free": best,
        "held_free": outer,
        "held_static": _score(model, cache["held"]),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "architecture": "known_protein_candidate_atom_v1",
        "model": model.state_dict(), "templates": checkpoint["templates"],
        "provenance": {
            "split": "train",
            "condition": report["condition"],
            "architecture": report["architecture"],
            "history": report["history"],
            "seed_policy": "stable_seed('prior-generated-history', complex_id)",
            "fit_components": report["fit_components"],
            "on_policy_components": report["on_policy_components"],
            "inner_components": report["inner_components"],
            "held_components": report["held_components"],
            "source_checkpoint_sha256": report["source_checkpoint_sha256"],
            "selected_epoch": best_epoch, "test_accessed": False,
        },
    }, output.with_suffix(".pt"))
    output.write_text(json.dumps(report, indent=2))
    print(json.dumps({"output": str(output), "selected_epoch": best_epoch,
                      "inner_free_macro_pp": best["macro_delta_pp"],
                      "held_free_macro_pp": outer["macro_delta_pp"],
                      "held_free_component_ci": outer["component_bootstrap_95ci_pp"],
                      "held_free_repairs": outer["repairs"],
                      "held_free_regressions": outer["regressions"]}),
          flush=True)


if __name__ == "__main__":
    main()
