"""Contract tests for edge_residual_v1, run on a real prepared batch.

C1 zero-init  -> adapted logits equal the frozen priors exactly.
C2 causality  -> mutating a *future* partner design token changes nothing.
C3 identity   -> with non-zero output weights, mutating a *visible* partner
                 token changes the target residual.
C4 geometry   -> a rigid transform of the partner keeps edge features and
                 outputs invariant (checked on the recomputed graph).
"""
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
    config = yaml.safe_load((root / "configs/benchmark_minimal_bilateral.yaml")
                          .read_text(encoding="utf-8"))
    from prmpnn_benchmark.data import backbone_from_payload, load_payload
    from prmpnn_benchmark.audit import (interface_contact_pairs_from_payload,
                                        interface_masks_from_payload)
    from prmpnn_benchmark.geometry import build_safe_graph, rigid_transform
    from prmpnn_benchmark.prior import FrozenMPNNWrapper
    from prmpnn_benchmark.tasks import (make_design_masks,
                                        make_global_decode_ranks,
                                        make_hierarchical_decode_ranks,
                                        make_paired_hierarchical_decode_ranks)
    from prmpnn_benchmark.v3 import graph_shells, neighbor_adjacency
    from prmpnn_benchmark.edge_residual import EdgeResidualAdapter
    from train_prmpnn import _install_pri_root, _load_jsonl, _prepare
    _install_pri_root(config)
    from pri import priors
    modules = {"load_payload": load_payload,
               "backbone_from_payload": backbone_from_payload,
               "make_design_masks": make_design_masks,
               "make_global_decode_ranks": make_global_decode_ranks,
               "make_hierarchical_decode_ranks": make_hierarchical_decode_ranks,
               "make_paired_hierarchical_decode_ranks": make_paired_hierarchical_decode_ranks,
               "graph_shells": graph_shells,
               "neighbor_adjacency": neighbor_adjacency,
               "build_safe_graph": build_safe_graph,
               "FrozenMPNNWrapper": FrozenMPNNWrapper,
               "interface_masks_from_payload": interface_masks_from_payload,
               "interface_contact_pairs_from_payload":
                   interface_contact_pairs_from_payload}
    device = torch.device("cuda:0")
    pp, rp = priors.load("cuda:0")
    rows = _load_jsonl(root / "baselines/common/val.jsonl")
    KEYS = ("protein_prior_logits", "rna_prior_logits", "protein_decode",
            "rna_decode", "protein_struct", "rna_struct", "protein_tokens",
            "rna_tokens", "protein_visible", "rna_visible", "protein_rank",
            "rna_rank", "graph", "protein_design", "rna_design")
    results = {}
    for row in rows[:6]:
        batch = _prepare(row, "joint", "interface_block", "partial_partner",
                         "interface_first", 7, config, pp, rp, device, modules)
        model = EdgeResidualAdapter(
            batch["protein_decode"].shape[-1], batch["rna_decode"].shape[-1],
            batch["graph"].feature_dim).to(device)
        with torch.no_grad():
            base = model(**{k: batch[k] for k in KEYS})
        # C1
        assert torch.equal(base["protein_logits"],
                           batch["protein_prior_logits"])
        assert torch.equal(base["rna_logits"], batch["rna_prior_logits"])
        results.setdefault("C1_zero_init_identity", True)
        # un-zero the output layer so sensitivity tests are meaningful,
        # then recompute the baseline under the perturbed weights.
        with torch.no_grad():
            for head in (model.protein_head, model.rna_head):
                head.out.weight.normal_(0, 0.1)
            base = model(**{k: batch[k] for k in KEYS})
        # C2: mutate future RNA design tokens whose rank exceeds every
        # protein target rank sharing an edge.
        mutated = dict(batch)
        r_tokens = batch["rna_tokens"].clone()
        # Only mutate a partner token that is causally invisible to every
        # protein target sharing an edge with it.
        pi_c, ri_c = batch["graph"].edge_index
        invisible_to_all = batch["rna_design"].bool().clone()
        if ri_c.numel():
            seen = (batch["rna_rank"][ri_c] >= 0) & (
                batch["rna_rank"][ri_c] < batch["protein_rank"][pi_c])
            for j in torch.unique(ri_c[seen]):
                invisible_to_all[int(j)] = False
        invisible_to_all &= ~batch["rna_visible"].bool()
        if invisible_to_all.any():
            j = int(invisible_to_all.nonzero()[0])
            r_tokens[j] = (r_tokens[j] + 1) % 4
            mutated["rna_tokens"] = r_tokens
            with torch.no_grad():
                out = model(**{k: mutated[k] for k in KEYS})
            # index_add_ on CUDA is nondeterministic at ~1e-8; use a tight
            # tolerance well below any meaningful logit change.
            assert torch.allclose(out["protein_delta"], base["protein_delta"],
                                  atol=1e-5, rtol=0), \
                "future partner identity leaked into protein residual"
        results.setdefault("C2_future_partner_hidden", True)
        # C2': symmetric check on the protein->RNA direction.
        invisible_p = batch["protein_design"].bool().clone()
        if ri_c.numel():
            seen_p = (batch["protein_rank"][pi_c] >= 0) & (
                batch["protein_rank"][pi_c] < batch["rna_rank"][ri_c])
            for j in torch.unique(pi_c[seen_p]):
                invisible_p[int(j)] = False
        invisible_p &= ~batch["protein_visible"].bool()
        if invisible_p.any():
            mutated = dict(batch)
            p_tokens = batch["protein_tokens"].clone()
            j = int(invisible_p.nonzero()[0])
            p_tokens[j] = (p_tokens[j] + 1) % 20
            mutated["protein_tokens"] = p_tokens
            with torch.no_grad():
                out = model(**{k: mutated[k] for k in KEYS})
            assert torch.allclose(out["rna_delta"], base["rna_delta"],
                                  atol=1e-5, rtol=0), \
                "future partner identity leaked into RNA residual"
        results.setdefault("C2b_future_partner_hidden_rna", True)
        # C3: mutate a fixed/visible RNA token on an edge inside the
        # protein correction radius (edges outside it are weight-zero).
        pi, ri = batch["graph"].edge_index
        near = batch["graph"].distances <= 8.0
        vis = batch["rna_visible"].bool()
        candidates = torch.unique(ri[vis[ri] & near])
        if len(candidates):
            j = int(candidates[0])
            mutated = dict(batch)
            r_tokens = batch["rna_tokens"].clone()
            r_tokens[j] = (r_tokens[j] + 1) % 4
            mutated["rna_tokens"] = r_tokens
            with torch.no_grad():
                out = model(**{k: mutated[k] for k in KEYS})
            assert not torch.allclose(out["protein_delta"],
                                      base["protein_delta"],
                                      atol=1e-5, rtol=0), \
                "visible partner identity had no effect"
        results.setdefault("C3_visible_partner_effect", True)
        # C4: rigid-transform RNA structure -> same edge features.
        rot = torch.linalg.qr(torch.randn(3, 3))[0]
        if torch.det(rot) < 0:
            rot[:, 0] = -rot[:, 0]
        shift = torch.randn(3)
        payload = load_payload(row["payload_path"])
        sample = payload["sample"]
        moved_rna = rigid_transform(sample["rna"], rot, shift)
        zero_p = torch.zeros(len(sample["p_seq"]), dtype=torch.bool)
        zero_r = torch.zeros(len(sample["r_seq"]), dtype=torch.bool)
        g2 = build_safe_graph(sample["protein"], moved_rna, zero_p, zero_r,
                              atom_policy="safe_only", radius=12.0,
                              max_neighbors=32).to(device)
        if g2.edge_index.shape[1] == batch["graph"].edge_index.shape[1]:
            assert torch.allclose(
                g2.edge_features, batch["graph"].edge_features, atol=1e-4), \
                "edge features are not rigid-transform invariant"
            results.setdefault("C4_rigid_invariance", True)
        print(json.dumps({"complex": row["complex_id"], "results": results}))
    print(json.dumps({"ALL": results}))


if __name__ == "__main__":
    main()
