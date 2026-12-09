"""Train-only real-prior rollout parity at the compact adapter's zero init."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import torch
import yaml


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "scripts"))
    config = yaml.safe_load((root / "configs/benchmark_compact_edge_v1.yaml").read_text())
    from train_prmpnn import _install_pri_root, _load_jsonl, _prepare
    _install_pri_root(config)
    from pri import priors
    from prmpnn_benchmark.audit import (interface_contact_pairs_from_payload,
                                        interface_masks_from_payload)
    from prmpnn_benchmark.compact_edge import CompactEdgeAdapter
    from prmpnn_benchmark.data import backbone_from_payload, load_payload
    from prmpnn_benchmark.geometry import build_safe_graph
    from prmpnn_benchmark.inference import generate_autoregressive
    from prmpnn_benchmark.prior import FrozenMPNNWrapper
    from prmpnn_benchmark.tasks import (make_design_masks, make_global_decode_ranks,
                                        make_hierarchical_decode_ranks,
                                        make_paired_hierarchical_decode_ranks,
                                        stable_seed)
    from prmpnn_benchmark.v3 import graph_shells, neighbor_adjacency

    modules = locals()
    device = torch.device("cuda:0")
    pp, rp = priors.load("cuda:0")
    row = _load_jsonl(root / "baselines/common/train.jsonl")[0]
    task = ("protein_only", "contiguous", "known_partner", "protein_first")
    batch = _prepare(row, *task, stable_seed("compact-rollout-contract", *task),
                     config, pp, rp, device, modules)
    model = CompactEdgeAdapter(
        batch["protein_decode"].shape[-1], batch["rna_decode"].shape[-1],
        batch["graph"].feature_dim,
        protein_correction_radius_angstrom=12.0).to(device)

    class DirectPrior:
        def __call__(self, **kwargs):
            return {"protein_logits": kwargs["protein_prior_logits"],
                    "rna_logits": kwargs["rna_prior_logits"]}

    baseline = generate_autoregressive(DirectPrior(), batch, temperature=0)
    adapted = generate_autoregressive(model, batch, temperature=0)
    assert torch.equal(baseline.protein_sequence, adapted.protein_sequence)
    assert torch.equal(baseline.rna_sequence, adapted.rna_sequence)
    modified = dict(batch)
    modified["protein_target"] = batch["protein_target"].clone()
    design = batch["protein_design"]
    modified["protein_target"][design] = (modified["protein_target"][design] + 1) % 20
    future = generate_autoregressive(model, modified, temperature=0)
    assert torch.equal(adapted.protein_sequence, future.protein_sequence)
    print(json.dumps({"status": "PASS", "split": "train",
                      "n_protein_design": int(design.sum()),
                      "test_accessed": False}))


if __name__ == "__main__":
    main()
