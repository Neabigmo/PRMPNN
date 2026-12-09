"""Paired greedy rollout for a fixed-partner candidate head on held Train."""
from __future__ import annotations

from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
import yaml


class CandidateRuntime:
    def __init__(self, head, contact, identity, evidence, ablation):
        self.head = head
        self.contact = contact
        self.identity = identity
        self.evidence = evidence
        self.ablation = ablation

    def __call__(self, **kwargs):
        return {
            "protein_logits": kwargs["protein_prior_logits"],
            "rna_logits": self.head(
                kwargs["rna_prior_logits"], self.contact, self.identity,
                self.evidence, ablate_contact=self.ablation == "contact",
                ablate_identity=self.ablation == "identity"),
        }


def main() -> None:
    if len(sys.argv) not in (4, 5):
        raise SystemExit(
            "usage: eval_candidate_atom_holdout.py CHECKPOINT TRAIN_REPORT OUTPUT "
            "[contact|identity]")
    ablation = sys.argv[4] if len(sys.argv) == 5 else "none"
    if ablation not in {"none", "contact", "identity"}:
        raise ValueError("unknown ablation")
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
    train_report = json.loads((root / sys.argv[2]).read_text())
    output = root / sys.argv[3]
    checkpoint = torch.load(checkpoint_path, map_location="cpu",
                            weights_only=False)
    heads = {
        "known_protein_candidate_atom_v1": KnownProteinCandidateHead,
        "paired_protein_candidate_atom_v1": PairedProteinCandidateHead,
    }
    if checkpoint["architecture"] not in heads:
        raise ValueError("wrong architecture")
    coupled = checkpoint["architecture"] == "paired_protein_candidate_atom_v1"
    if bool(train_report["args"].get("couple_partner_identity", False)) != coupled:
        raise ValueError("report/checkpoint candidate architecture mismatch")
    if (checkpoint["provenance"]["held_components"] !=
            train_report["held_components"]):
        raise ValueError("held Train components differ from fitted checkpoint")
    if train_report["test_accessed"] or checkpoint["provenance"]["test_accessed"]:
        raise ValueError("Test must remain locked")
    config = yaml.safe_load(
        (root / "configs/benchmark_normalized_geometry_v1.yaml").read_text())
    _install_pri_root(config)
    from pri import priors
    pp, rp = priors.load("cuda:0")
    modules = locals()
    device = torch.device("cuda:0")
    head = heads[checkpoint["architecture"]](
        bound=train_report["args"]["bound"],
        hidden=train_report["args"]["hidden"]).to(device)
    head.load_state_dict(checkpoint["model"])
    head.eval()
    rows = {r["complex_id"]: r for r in
            _load_jsonl(root / "baselines/common/train.jsonl")}
    components = defaultdict(list)
    with (root / "data/split/component_manifest.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["split"] == "train" and row["complex_id"] in rows:
                components[row["component_id"]].append(row["complex_id"])
    result = []
    with torch.no_grad():
        for component in train_report["held_components"]:
            complex_id = sorted(components[component])[0]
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
                partner_atom_policy="roles",
                couple_partner_identity=coupled)
            identity = fixed_protein_identity_context(
                batch["protein_tokens"], batch["graph"], fixed)
            evidence = (batch["rna_design"] & batch["graph"].r_has_edge &
                        (contact.abs().sum(
                            dim=tuple(range(1, contact.ndim))) > 0))
            baseline = generate_autoregressive(
                DirectPrior(), batch, temperature=0)
            adapted = generate_autoregressive(
                CandidateRuntime(head, contact, identity, evidence, ablation), batch,
                temperature=0)
            design = batch["rna_design"].bool()
            native = batch["rna_target"][design]
            before = baseline.rna_sequence[design] == native
            after = adapted.rna_sequence[design] == native
            if not torch.equal(baseline.protein_sequence,
                               adapted.protein_sequence):
                raise ValueError("fixed partner must not change")
            result.append({
                "component": component, "complex_id": complex_id,
                "design": int(design.sum()),
                "covered": int(evidence[design].sum()),
                "prior_correct": int(before.sum()),
                "model_correct": int(after.sum()),
                "repairs": int((~before & after).sum()),
                "regressions": int((before & ~after).sum()),
                "delta_pp": 100 * float(after.float().mean() -
                                         before.float().mean()),
            })
            if len(result) % 10 == 0:
                print(json.dumps({"completed": len(result),
                                  "total": len(train_report["held_components"])}),
                      flush=True)
    if len(result) != len(train_report["held_components"]):
        raise ValueError("incomplete held Train evaluation")
    values = np.asarray([row["delta_pp"] for row in result])
    rng = np.random.default_rng(20261124)
    resampled = values[rng.integers(len(values), size=(6000, len(values)))].mean(1)
    report = {
        "split": "train", "test_accessed": False,
        "condition": "rna_only/global/known_partner/rna_first",
        "ablation": ablation,
        "n_components": len(result),
        "checkpoint_sha256": hashlib.sha256(
            checkpoint_path.read_bytes()).hexdigest(),
        "prior_histories": "each model's own greedy sequence",
        "macro_delta_pp": float(values.mean()),
        "component_bootstrap_95ci_pp": np.quantile(
            resampled, [.025, .975]).tolist(),
        "micro_delta_pp": 100 * sum(
            r["repairs"] - r["regressions"] for r in result
        ) / sum(r["design"] for r in result),
        "repairs": sum(r["repairs"] for r in result),
        "regressions": sum(r["regressions"] for r in result),
        "rows": result,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items()
                      if k != "rows"}), flush=True)


if __name__ == "__main__":
    main()
