"""Train-only audit of legal RNA contact evidence versus native base contacts.

Native base atoms determine *audit labels only*. Eligibility for a
deployable model must use candidate atoms and truly fixed partner atoms.
"""
from __future__ import annotations

from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch
import yaml


def _native_base_contact(payload: dict, threshold: float = 4.5) -> torch.Tensor:
    from prmpnn_benchmark.candidate_atom_contact import RNA_BASE_ATOMS

    partner = [xyz for record in payload["atoms"]["protein"]
               if record.get("valid", False)
               for name, xyz, element in zip(
                   record["names"], record["xyz"], record["element"])
               if name not in {"N", "CA", "C", "O"} and int(element) in (1, 2)]
    answer = torch.zeros(len(payload["atoms"]["rna"]), dtype=torch.bool)
    if not partner:
        return answer
    xyz_partner = torch.stack(partner)
    for index, record in enumerate(payload["atoms"]["rna"]):
        if not record.get("valid", False):
            continue
        roles = RNA_BASE_ATOMS.get(int(record["token"]))
        if roles is None:
            continue
        names = roles["donor"] + roles["acceptor"]
        by_name = dict(zip(record["names"], record["xyz"]))
        if all(name in by_name for name in names):
            base_xyz = torch.stack([by_name[name] for name in names])
            answer[index] = torch.cdist(base_xyz, xyz_partner).min() <= threshold
    return answer


def _aggregate(rows: list[dict]) -> dict:
    keys = ("design", "safe_covered", "native_base_contact", "base_contact_covered",
            "prior_wrong", "prior_wrong_safe", "prior_wrong_base_contact",
            "predicted_atom_evidence", "native_contact_predicted",
            "prior_wrong_predicted")
    return {"n_components": len(rows), "totals": {
        name: sum(item[name] for item in rows) for name in keys},
        "mean_native_base_contact_percent": float(np.mean([
            100 * item["native_base_contact"] / item["design"] for item in rows
            if item["design"]])),
        "rows": rows}


def main() -> None:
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
        fixed_protein_contact_features, train_templates)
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
    device = torch.device("cuda:0")
    pp, rp = priors.load("cuda:0")
    rows = {item["complex_id"]: item for item in
            _load_jsonl(root / "baselines/common/train.jsonl")}
    by_component = defaultdict(list)
    with (root / "data/split/component_manifest.csv").open(newline="") as handle:
        for record in csv.DictReader(handle):
            if record["split"] == "train" and record["complex_id"] in rows:
                by_component[record["component_id"]].append(record["complex_id"])
    components = list(by_component)
    np.random.default_rng(20261124).shuffle(components)
    selected = [(key, sorted(by_component[key])[0]) for key in components[:120]]
    examples = [load_payload(rows[complex_id]["payload_path"])
                for _, complex_id in selected[:80]]
    templates = train_templates([record for item in examples
                                 for record in item["atoms"]["rna"]])
    modules = locals()
    fit, held = [], []
    with torch.no_grad():
        for index, (component, complex_id) in enumerate(selected):
            batch = _prepare(rows[complex_id], "rna_only", "global",
                             "known_partner", "rna_first",
                             stable_seed("prior-generated-history", complex_id),
                             config, pp, rp, device, modules)
            prior = generate_autoregressive(
                DirectPrior(), batch, temperature=0).rna_step_logits
            payload = examples[index] if index < 80 else load_payload(
                rows[complex_id]["payload_path"])
            contact = _native_base_contact(payload).to(device)
            evidence = fixed_protein_contact_features(
                payload["sample"]["rna"], payload["atoms"]["protein"],
                batch["graph"], ~batch["protein_design"], templates,
                partner_atom_policy="roles")
            # This threshold is computed from permitted candidate atom
            # geometry. It never reads the native base-contact label.
            eligible = evidence.amax((1, 2)) > 0.2
            design = batch["rna_design"].bool()
            covered = design & batch["graph"].r_has_edge
            wrong = design & (prior.argmax(-1) != batch["rna_target"])
            actual = contact & design
            predicted = design & eligible
            result = {
                "component": component,
                "design": int(design.sum()),
                "safe_covered": int(covered.sum()),
                "native_base_contact": int(actual.sum()),
                "base_contact_covered": int((actual & covered).sum()),
                "prior_wrong": int(wrong.sum()),
                "prior_wrong_safe": int((wrong & covered).sum()),
                "prior_wrong_base_contact": int((wrong & actual).sum()),
                "predicted_atom_evidence": int(predicted.sum()),
                "native_contact_predicted": int((predicted & actual).sum()),
                "prior_wrong_predicted": int((predicted & wrong).sum()),
            }
            (fit if index < 80 else held).append(result)
            if (index + 1) % 10 == 0:
                print(json.dumps({"completed": index + 1}), flush=True)
    report = {"split": "train", "test_accessed": False,
              "contact_threshold_angstrom": 4.5,
              "predicted_eligibility_threshold": 0.2,
              "native_base_contacts_are_diagnostic_only": True,
              "fit": _aggregate(fit), "held": _aggregate(held)}
    output = root / "artifacts/audit/base_contact_opportunity_train80_held40_20261124.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2))
    print(json.dumps({"output": str(output),
                      "fit": report["fit"]["totals"],
                      "held": report["held"]["totals"]}), flush=True)


if __name__ == "__main__":
    main()
