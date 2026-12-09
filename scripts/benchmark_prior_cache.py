"""Measure exact frozen-prior rollout cache overhead on Train data only."""
from __future__ import annotations

import glob
import json
import os
import time

import torch

from prmpnn_benchmark.data import backbone_from_payload, load_payload
from prmpnn_benchmark.prior import FrozenMPNNWrapper, ranks_from_order


def main() -> None:
    from pri import priors

    # Use the largest Train complex to expose the rollout bottleneck rather
    # than hiding it behind a tiny smoke structure.
    path = max(glob.glob("data/complexes/train/*.pt"), key=os.path.getsize)
    payload = load_payload(path)
    sample = payload["sample"]
    protein_prior, rna_prior = priors.load("cuda:0")
    rows = []
    for side, prior, sequence_key in (
            ("protein", protein_prior, "p_seq"),
            ("rna", rna_prior, "r_seq")):
        wrapper = FrozenMPNNWrapper(prior)
        context = wrapper.encode(backbone_from_payload(payload, side), sample["id"])
        target = sample[sequence_key].to("cuda:0")
        ranks = ranks_from_order(context.order[0])
        visible = torch.zeros_like(target, dtype=torch.bool)
        wrapper.forward_teacher_forced(context, target, visible, ranks)
        torch.cuda.synchronize()
        cached = []
        for _ in range(6):
            start = time.perf_counter()
            wrapper.forward_teacher_forced(context, target, visible, ranks)
            torch.cuda.synchronize()
            cached.append(time.perf_counter() - start)
        uncached = []
        for _ in range(6):
            wrapper._static_cache.clear()
            start = time.perf_counter()
            wrapper.forward_teacher_forced(context, target, visible, ranks)
            torch.cuda.synchronize()
            uncached.append(time.perf_counter() - start)
        rows.append({
            "side": side,
            "n": len(target),
            "cached_mean_s": sum(cached) / len(cached),
            "uncached_mean_s": sum(uncached) / len(uncached),
            "speedup": sum(uncached) / sum(cached),
        })
    print(json.dumps({"payload": sample["id"], "rows": rows,
                      "test_accessed": False}, sort_keys=True))


if __name__ == "__main__":
    main()
