from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from prmpnn_benchmark.data import backbone_from_payload, load_payload
from prmpnn_benchmark.prior import FrozenMPNNWrapper, ranks_from_order


PRI_ROOT = Path("/root/autodl-tmp/pri")


class _TinyDecoder(torch.nn.Module):
    def __init__(self, hidden: int, message: int) -> None:
        super().__init__()
        self.self_proj = torch.nn.Linear(hidden, hidden)
        self.message_proj = torch.nn.Linear(message, hidden)

    def forward(self, h, message, mask):
        if message.ndim == 4:
            message = message.sum(dim=2)
        return torch.tanh(self.self_proj(h) + self.message_proj(message)) * mask[..., None]


def _tiny_prior_context():
    torch.manual_seed(17)
    hidden, edge, neighbors, n = 7, 3, 2, 5
    model = torch.nn.Module()
    model.W_s = torch.nn.Embedding(4, hidden)
    model.decoder_layers = torch.nn.ModuleList([
        _TinyDecoder(hidden, edge + hidden + hidden),
        _TinyDecoder(hidden, edge + hidden + hidden),
    ])
    model.W_out = torch.nn.Linear(hidden, 4)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    prior = SimpleNamespace(model=model, alphabet_size=4,
                            token_ids=torch.arange(4), device=torch.device("cpu"))
    idx = torch.tensor([[[1, 2], [0, 2], [1, 3], [2, 4], [3, 0]]])
    context = SimpleNamespace(
        h=torch.randn(1, n, hidden), e=torch.randn(1, n, neighbors, edge),
        idx=idx, mask=torch.ones(1, n), order=torch.arange(n)[None],
        n=n, device=torch.device("cpu"))
    return FrozenMPNNWrapper(prior), context


def test_exact_rollout_cache_matches_full_prefix_recomputation():
    wrapper, context = _tiny_prior_context()
    target = torch.tensor([2, 1, 3, 0, 2])
    visible = torch.tensor([True, False, False, False, False])
    design = ~visible
    ranks = torch.tensor([-1, 0, 1, 2, 3])
    state = wrapper.start_rollout(context, target, visible, ranks, design)
    for rank in range(4):
        output = wrapper.advance_rollout(state, rank)
        reference = wrapper.forward_teacher_forced(
            context, state.tokens, state.visible_mask, ranks, design)
        current = design & (ranks == rank)
        assert torch.allclose(output.logits[current], reference.logits[current], atol=1e-6)
        assert torch.allclose(output.h_decode[current], reference.h_decode[current], atol=1e-6)
        next_tokens = state.tokens.clone()
        next_tokens[current] = output.logits[current].argmax(-1)
        wrapper.commit_rollout(state, current, next_tokens)


def test_frozen_wrapper_forces_prior_eval_mode() -> None:
    model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Dropout(0.9))
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.train()
    prior = type("Prior", (), {"model": model, "alphabet_size": 2})()
    FrozenMPNNWrapper(prior)
    assert not model.training


def test_backbone_conversion_drops_non_schema_fields(synthetic_complex) -> None:
    protein, _ = synthetic_complex
    protein["frame_valid"] = torch.ones(len(protein["coords"]), dtype=torch.bool)
    payload = {"sample": {"protein": protein}}
    backbone = backbone_from_payload(payload, "protein")
    assert backbone.kind == "protein"
    assert backbone.coords.shape[-2:] == (16, 3)
    assert not hasattr(backbone, "frame_valid")


@pytest.mark.integration
@pytest.mark.skipif(not (PRI_ROOT / "data/complexes/train").exists(), reason="remote integration data unavailable")
def test_real_wrappers_match_archived_prior_logits() -> None:
    import sys
    sys.path.insert(0, str(PRI_ROOT))
    from pri import priors

    path = min((PRI_ROOT / "data/complexes/train").glob("*.pt"), key=lambda p: p.stat().st_size)
    payload = load_payload(path)
    pp, rp = priors.load("cuda:0")
    for side, prior in (("protein", pp), ("rna", rp)):
        wrapper = FrozenMPNNWrapper(prior)
        backbone = backbone_from_payload(payload, side)
        target = payload["sample"]["p_seq" if side == "protein" else "r_seq"].to(prior.device)
        ctx = wrapper.encode(backbone, payload["sample"]["id"])
        ranks = ranks_from_order(ctx.order[0])
        out = wrapper.forward_teacher_forced(ctx, target, torch.zeros_like(target, dtype=torch.bool), ranks)
        reference = prior.log_probs(ctx, target)[0]
        assert torch.allclose(out.log_probs, reference, atol=2e-5)
        assert not out.h_struct.requires_grad
        assert not out.h_decode.requires_grad


@pytest.mark.integration
@pytest.mark.skipif(not (PRI_ROOT / "data/complexes/train").exists(), reason="remote integration data unavailable")
def test_real_wrapper_future_token_mutation_does_not_change_earlier_logits() -> None:
    import sys
    sys.path.insert(0, str(PRI_ROOT))
    from pri import priors

    path = min((PRI_ROOT / "data/complexes/train").glob("*.pt"), key=lambda p: p.stat().st_size)
    payload = load_payload(path)
    prior = priors.load("cuda:0")[1]
    wrapper = FrozenMPNNWrapper(prior)
    target = payload["sample"]["r_seq"].to(prior.device)
    ctx = wrapper.encode(backbone_from_payload(payload, "rna"), payload["sample"]["id"])
    ranks = ranks_from_order(ctx.order[0])
    changed = target.clone()
    future = int(ctx.order[0][-1])
    earlier = int(ctx.order[0][0])
    changed[future] = (changed[future] + 1) % 4
    visible = torch.zeros_like(target, dtype=torch.bool)
    a = wrapper.forward_teacher_forced(ctx, target, visible, ranks).log_probs
    b = wrapper.forward_teacher_forced(ctx, changed, visible, ranks).log_probs
    assert torch.equal(a[earlier], b[earlier])

