from __future__ import annotations

import torch

from prmpnn_benchmark.adapter import (DirectDualPrior, MLPBaseline, PairwiseDualPriorAdapter,
                                      SparseBidirectionalAdapter)
from prmpnn_benchmark.geometry import build_safe_graph


def _inputs(synthetic_complex):
    p, r = synthetic_complex
    pd = torch.ones(len(p["coords"]), dtype=torch.bool)
    rd = torch.ones(len(r["coords"]), dtype=torch.bool)
    graph = build_safe_graph(p, r, pd, rd)
    torch.manual_seed(3)
    return {
        "protein_prior_logits": torch.randn(len(pd), 20),
        "rna_prior_logits": torch.randn(len(rd), 4),
        "protein_decode": torch.randn(len(pd), 12),
        "rna_decode": torch.randn(len(rd), 10),
        "protein_struct": torch.randn(len(pd), 12),
        "rna_struct": torch.randn(len(rd), 10),
        "protein_tokens": torch.tensor([0, 1, 2, 3]),
        "rna_tokens": torch.tensor([0, 1, 2]),
        "protein_visible": torch.zeros(len(pd), dtype=torch.bool),
        "rna_visible": torch.zeros(len(rd), dtype=torch.bool),
        "protein_rank": torch.arange(len(pd)),
        "rna_rank": torch.arange(len(rd)),
        "graph": graph,
    }


def test_direct_dual_prior_is_exact_identity(synthetic_complex) -> None:
    x = _inputs(synthetic_complex)
    out = DirectDualPrior()(**x)
    assert torch.equal(out["protein_logits"], x["protein_prior_logits"])
    assert torch.equal(out["rna_logits"], x["rna_prior_logits"])


def test_sparse_adapter_zero_init_is_exact_prior(synthetic_complex) -> None:
    x = _inputs(synthetic_complex)
    model = SparseBidirectionalAdapter(12, 10, x["graph"].feature_dim, adapter_dim=16)
    out = model(**x)
    assert torch.equal(out["protein_logits"], x["protein_prior_logits"])
    assert torch.equal(out["rna_logits"], x["rna_prior_logits"])
    assert torch.count_nonzero(out["protein_delta"]) == 0
    assert torch.count_nonzero(out["rna_delta"]) == 0
    assert torch.count_nonzero(model.protein_direction.graph_residual.weight) == 0
    assert torch.count_nonzero(model.rna_direction.graph_residual.weight) == 0


def test_message_conditioned_gate_preserves_exact_zero_init(synthetic_complex) -> None:
    x = _inputs(synthetic_complex)
    model = SparseBidirectionalAdapter(
        12, 10, x["graph"].feature_dim, adapter_dim=16,
        gate_uses_message=True, gate_init_bias=-2.0)
    out = model(**x)
    assert torch.equal(out["protein_logits"], x["protein_prior_logits"])
    assert torch.equal(out["rna_logits"], x["rna_prior_logits"])
    assert torch.count_nonzero(model.protein_direction.global_output.weight) == 0
    assert torch.count_nonzero(model.protein_direction.graph_residual.weight) == 0
    assert model.protein_direction.gate.in_features == 48


def test_hidden_partner_token_mutation_is_invariant(synthetic_complex) -> None:
    x = _inputs(synthetic_complex)
    x["protein_rank"][:] = -1
    x["rna_rank"][:] = -1
    model = SparseBidirectionalAdapter(12, 10, x["graph"].feature_dim, adapter_dim=16)
    with torch.no_grad():
        model.protein_direction.global_output.weight.fill_(0.02)
        model.rna_direction.global_output.weight.fill_(0.02)
    a = model(**x)
    x["rna_tokens"] = (x["rna_tokens"] + 1) % 4
    x["protein_tokens"] = (x["protein_tokens"] + 1) % 20
    b = model(**x)
    assert torch.equal(a["protein_logits"], b["protein_logits"])
    assert torch.equal(a["rna_logits"], b["rna_logits"])


def test_visible_partner_token_mutation_changes_cross_message(synthetic_complex) -> None:
    x = _inputs(synthetic_complex)
    x["rna_visible"][:] = True
    model = SparseBidirectionalAdapter(12, 10, x["graph"].feature_dim, adapter_dim=16)
    with torch.no_grad():
        model.protein_direction.global_output.weight.fill_(0.02)
    a = model(**x)["protein_logits"]
    x["rna_tokens"] = (x["rna_tokens"] + 1) % 4
    b = model(**x)["protein_logits"]
    assert not torch.equal(a, b)


def test_future_partner_token_mutation_is_causally_hidden(synthetic_complex) -> None:
    x = _inputs(synthetic_complex)
    x["rna_visible"][:] = False
    x["protein_rank"][:] = 0
    x["rna_rank"][:] = torch.arange(len(x["rna_rank"]))
    model = SparseBidirectionalAdapter(12, 10, x["graph"].feature_dim, adapter_dim=16)
    with torch.no_grad():
        model.protein_direction.global_output.weight.fill_(0.02)
    a = model(**x)["protein_logits"]
    x["rna_tokens"] = (x["rna_tokens"] + 1) % 4
    b = model(**x)["protein_logits"]
    assert torch.equal(a, b)


def test_no_edge_nodes_receive_global_partner_context(synthetic_complex) -> None:
    x = _inputs(synthetic_complex)
    keep = x["graph"].edge_index[0] != 0
    x["graph"] = x["graph"].subset(keep)
    model = SparseBidirectionalAdapter(12, 10, x["graph"].feature_dim, adapter_dim=16)
    with torch.no_grad():
        model.protein_direction.global_output.weight.fill_(0.02)
        model.rna_direction.global_output.weight.fill_(0.02)
    out = model(**x)
    assert torch.count_nonzero(out["protein_delta"][0]) > 0


def test_both_directions_receive_gradients(synthetic_complex) -> None:
    x = _inputs(synthetic_complex)
    model = SparseBidirectionalAdapter(12, 10, x["graph"].feature_dim, adapter_dim=16)
    with torch.no_grad():
        model.protein_direction.global_output.weight.normal_(std=0.01)
        model.rna_direction.global_output.weight.normal_(std=0.01)
    out = model(**x)
    (out["protein_logits"].square().mean() + out["rna_logits"].square().mean()).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.protein_direction.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.rna_direction.parameters())


def test_mlp_baseline_preserves_side_vocab_shapes(synthetic_complex) -> None:
    x = _inputs(synthetic_complex)
    model = MLPBaseline(12, 10, adapter_dim=16)
    out = model(**x)
    assert out["protein_logits"].shape[-1] == 20
    assert out["rna_logits"].shape[-1] == 4


def test_pairwise_adapter_zero_init_is_exact_prior(synthetic_complex) -> None:
    x = _inputs(synthetic_complex)
    model = PairwiseDualPriorAdapter(12, 10, x["graph"].feature_dim,
                                     adapter_dim=16, candidate_dim=4)
    out = model(**x)
    assert torch.equal(out["protein_logits"], x["protein_prior_logits"])
    assert torch.equal(out["rna_logits"], x["rna_prior_logits"])
    assert out["pair_logits"].shape == (x["graph"].edge_index.shape[1], 20, 4)


def test_pairwise_full_rank_has_direct_pair_gradient(synthetic_complex) -> None:
    x = _inputs(synthetic_complex)
    model = PairwiseDualPriorAdapter(12, 10, x["graph"].feature_dim,
                                     adapter_dim=16, candidate_dim=4,
                                     pair_factor_mode="full_rank")
    out = model(**x)
    assert torch.equal(out["protein_logits"], x["protein_prior_logits"])
    assert torch.equal(out["rna_logits"], x["rna_prior_logits"])
    loss = out["pair_logits"].square().mean()
    loss.backward()
    assert model.pair_head.weight.grad is not None


def test_pairwise_hidden_partner_uses_soft_prior_not_native_token(synthetic_complex) -> None:
    x = _inputs(synthetic_complex)
    x["protein_rank"][:] = 0
    x["rna_rank"][:] = 1
    model = PairwiseDualPriorAdapter(12, 10, x["graph"].feature_dim,
                                     adapter_dim=16, candidate_dim=4)
    with torch.no_grad():
        model.pair_coeff.bias.copy_(torch.linspace(-1, 1, model.pair_coeff.bias.numel()))
    original = model(**x)["protein_logits"]
    changed_tokens = {**x, "rna_tokens": (x["rna_tokens"] + 1) % 4}
    assert torch.equal(original, model(**changed_tokens)["protein_logits"])
    changed_prior = {**x, "rna_prior_logits": torch.flip(x["rna_prior_logits"], dims=[-1])}
    assert not torch.equal(original, model(**changed_prior)["protein_logits"])


def test_pairwise_visible_partner_one_hot_overrides_soft_prior(synthetic_complex) -> None:
    x = _inputs(synthetic_complex)
    x["rna_visible"][:] = True
    model = PairwiseDualPriorAdapter(12, 10, x["graph"].feature_dim,
                                     adapter_dim=16, candidate_dim=4)
    with torch.no_grad():
        model.pair_coeff.bias.copy_(torch.linspace(-1, 1, model.pair_coeff.bias.numel()))
    original = model(**x)["protein_logits"]
    changed_prior = {**x, "rna_prior_logits": torch.flip(x["rna_prior_logits"], dims=[-1])}
    assert torch.equal(original, model(**changed_prior)["protein_logits"])

