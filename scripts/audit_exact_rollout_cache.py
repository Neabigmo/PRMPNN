"""Audit the exact frozen-prior rollout cache on one real Val payload.

This is an implementation audit only.  It opens the smallest Val payload,
never the Test manifest, and compares every generated rank against a full
prefix recomputation before committing the cache's argmax token.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prmpnn_benchmark.data import backbone_from_payload, load_payload
from prmpnn_benchmark.prior import FrozenMPNNWrapper


def _audit_side(wrapper, payload, side: str) -> dict[str, object]:
    sample = payload["sample"]
    sequence_key = "p_seq" if side == "protein" else "r_seq"
    target = sample[sequence_key].to(wrapper.prior.device).long()
    context = wrapper.encode(
        backbone_from_payload(payload, side), sample["id"])
    n = int(target.numel())
    if n < 2:
        return {"side": side, "n": n, "ranks": 0,
                "max_logit_error": 0.0, "max_hidden_error": 0.0}
    visible = torch.zeros(n, dtype=torch.bool, device=target.device)
    visible[0] = True
    design = ~visible
    ranks = torch.arange(n, device=target.device, dtype=torch.long) - 1
    tokens = target.clone()
    tokens[design] = 0
    state = wrapper.start_rollout(context, tokens, visible, ranks, design)
    max_logit_error = 0.0
    max_hidden_error = 0.0
    first_bad_rank = None
    first_bad_stack_errors = None
    for rank in range(n - 1):
        cached = wrapper.advance_rollout(state, rank)
        full = wrapper.forward_teacher_forced(
            context, state.tokens, state.visible_mask, ranks,
            design_mask=design)
        if rank == 1:
            _, full_stack = wrapper._forward_teacher_forced_with_stack(
                context, state.tokens, state.visible_mask, ranks,
                design_mask=design)
            first_bad_stack_errors = [float(
                (state.stack[level][:, state.processed] -
                 full_stack[level][:, state.processed]).abs().max())
                for level in range(len(state.stack))]
        current = design & (ranks == rank)
        logit_error = float((cached.logits[current] - full.logits[current]).abs().max())
        hidden_error = float((cached.h_decode[current] - full.h_decode[current]).abs().max())
        max_logit_error = max(max_logit_error, logit_error)
        max_hidden_error = max(max_hidden_error, hidden_error)
        if first_bad_rank is None and max(logit_error, hidden_error) > 2e-5:
            first_bad_rank = rank
        next_tokens = state.tokens.clone()
        next_tokens[current] = cached.logits[current].argmax(-1)
        wrapper.commit_rollout(state, current, next_tokens)
    return {"side": side, "n": n, "ranks": n - 1,
            "max_logit_error": max_logit_error,
            "max_hidden_error": max_hidden_error,
            "first_bad_rank": first_bad_rank,
            "first_bad_stack_errors": first_bad_stack_errors}


def main() -> None:
    val_paths = sorted(Path("data/complexes/val").glob("*.pt"),
                       key=lambda path: path.stat().st_size)
    if not val_paths:
        raise FileNotFoundError("Val payload store is empty")
    payload_path = val_paths[0]
    payload = load_payload(payload_path)
    protein_prior, rna_prior = __import__("pri.priors", fromlist=["load"]).load("cuda:0")
    rows = [
        _audit_side(FrozenMPNNWrapper(protein_prior), payload, "protein"),
        _audit_side(FrozenMPNNWrapper(rna_prior), payload, "rna"),
    ]
    result = {"payload": payload["sample"]["id"], "rows": rows,
              "split": "val", "test_accessed": False}
    if max(max(float(row["max_logit_error"]), float(row["max_hidden_error"]))
           for row in rows) > 2e-5:
        raise AssertionError(json.dumps(result, sort_keys=True))
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
