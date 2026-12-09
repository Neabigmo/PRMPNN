"""Demonstrate why a final-sequence causal pass cannot replace step logits."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import torch
import yaml


def main():
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root / "scripts"), str(root)]
    from train_generated_geometry import DirectPrior
    from train_prmpnn import _install_pri_root, _load_jsonl, _prepare
    if Path(_prepare.__code__.co_filename).resolve() != (
            root / "scripts/train_prmpnn.py").resolve():
        raise RuntimeError("loaded obsolete training task builder")
    from prmpnn_benchmark.audit import (interface_contact_pairs_from_payload,
                                        interface_masks_from_payload)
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
    config = yaml.safe_load(
        (root / "configs/benchmark_normalized_geometry_v1.yaml").read_text())
    _install_pri_root(config)
    from pri import priors
    modules = locals()
    pp, rp = priors.load("cuda:0")
    rows = _load_jsonl(root / "baselines/common/train.jsonl")
    checked = 0
    with torch.no_grad():
        for row in rows:
            batch = _prepare(
                row, "rna_only", "global", "known_partner", "rna_first",
                stable_seed("prior-generated-history", row["complex_id"]),
                config, pp, rp, torch.device("cuda:0"), modules)
            baseline = generate_autoregressive(DirectPrior(), batch,
                                                temperature=0)
            recomputed = batch["rna_wrapper"].forward_teacher_forced(
                batch["rna_context"], baseline.rna_sequence,
                batch["rna_prior_visible"], batch["rna_rank"],
                design_mask=batch["rna_design"]).logits
            design = batch["rna_design"].bool()
            prefix = batch["rna_target"].clone()
            prefix[design] = 0
            visible = batch["rna_prior_visible"].clone()
            prefix_error = 0.
            for record in baseline.trace:
                if record["side"] != "rna":
                    continue
                position = record["position"]
                reference = batch["rna_wrapper"].forward_teacher_forced(
                    batch["rna_context"], prefix, visible,
                    batch["rna_rank"], design_mask=batch["rna_design"])
                prefix_error = max(
                    prefix_error,
                    float((reference.logits[position] -
                           baseline.rna_prior_step_logits[position]).abs().max()))
                prefix[position] = record["token"]
                visible[position] = True
            error = float((recomputed[design] -
                           baseline.rna_prior_step_logits[design]).abs().max())
            stored_error = float((
                baseline.rna_prior_step_logits[design] -
                baseline.rna_step_logits[design]).abs().max())
            print(json.dumps({"complex_id": row["complex_id"],
                              "final_pass_vs_step_max_logit_delta": error,
                              "exact_prefix_reference_max_logit_delta":
                              prefix_error,
                              "recorded_prior_vs_direct_prior_delta": stored_error,
                              "n_design": int(design.sum())}), flush=True)
            if stored_error > 1e-6:
                raise ValueError("stored rollout prior differs from direct prior")
            if prefix_error > 2e-4:
                raise ValueError("cached rollout differs from full-prefix reference")
            if checked == 0 and error < 2e-4:
                raise ValueError("real-data control did not expose history mismatch")
            checked += 1
            if checked == 3:
                break
    if checked != 3:
        raise ValueError("incomplete Train-only generated-history parity")


if __name__ == "__main__":
    main()
