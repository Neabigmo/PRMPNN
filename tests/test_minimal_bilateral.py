from __future__ import annotations

import torch

from prmpnn_benchmark.minimal_bilateral import (
    DirectionalInteractionHead, IndependentPredictionHead, MinimalBilateralAdapter,
    CANDIDATE_GEOMETRY_DIM,
)
from prmpnn_benchmark.geometry import build_safe_graph


def test_independent_pair_head_can_represent_nonseparable_pair_score() -> None:
    torch.manual_seed(7)
    head = IndependentPredictionHead(input_dim=5, hidden_dim=12,
                                     aggregation="consensus_hotspot",
                                     pair_dim=6)
    assert head.pair_compatibility is not None
    with torch.no_grad():
        head.pair_compatibility[-1].weight.normal_(0.0, 0.2)
        head.pair_compatibility[-1].bias.zero_()
    candidate = torch.randn(3, 20, 5)
    pair_view = torch.randn(3, 20, 4, 6)
    result = head(candidate, torch.tensor([0, 1, 0]),
                  torch.ones(3), torch.ones(2, dtype=torch.bool), 2,
                  pair_view)
    score = result["pair_score"][0]
    mixed_difference = score[0, 0] + score[1, 1] - score[0, 1] - score[1, 0]
    assert result["pair_score"].shape == (3, 20, 4)
    assert abs(float(mixed_difference)) > 1e-7


def test_protein_contact_table_is_zero_init_conditional_and_spatially_scoped() -> None:
    torch.manual_seed(19)
    candidate_dim = CANDIDATE_GEOMETRY_DIM + 7
    control = DirectionalInteractionHead(
        6, 8, candidate_dim, 20, 16, "direct", 2.0, 0.6)
    proposed = DirectionalInteractionHead(
        6, 8, candidate_dim, 20, 16, "direct", 2.0, 0.6, True)
    proposed.load_state_dict(control.state_dict(), strict=False)
    pair_view = torch.randn(2, 20, 4, 6)
    context = torch.randn(2, 8)
    edge_candidate = torch.randn(2, 20, candidate_dim)
    node_candidate = torch.randn(2, 20, 7)
    logits = torch.randn(2, 20)
    index = torch.tensor([0, 1])
    weights = torch.ones(2)
    evidence = torch.tensor([True, False])
    partner = torch.nn.functional.one_hot(torch.tensor([0, 0]), 4).float()
    distances = torch.tensor([4.0, 9.0])

    def run(head, distribution, active=evidence):
        return head(pair_view, context, edge_candidate, node_candidate,
                    logits, index, weights, active, 2, distribution,
                    "protein", distances)

    before = run(control, partner)
    initial = run(proposed, partner)
    assert torch.equal(before["candidate_delta"], initial["candidate_delta"])
    with torch.no_grad():
        proposed.contact_table[:, 0, 0] = 4.0
    changed = run(proposed, partner)
    alternative = run(proposed, torch.nn.functional.one_hot(
        torch.tensor([1, 0]), 4).float())
    assert not torch.allclose(changed["candidate_delta"][0],
                              alternative["candidate_delta"][0])
    assert torch.equal(changed["candidate_delta"][1],
                       initial["candidate_delta"][1])
    loss = -torch.log_softmax(logits + changed["candidate_delta"], -1)[0, 0]
    loss.backward()
    assert proposed.contact_table.grad is not None
    assert float(proposed.contact_table.grad.abs().sum()) > 0


def test_contact_table_checkpoint_migrates_only_the_zero_initialized_field() -> None:
    args = (8, 8, 12)
    original = MinimalBilateralAdapter(*args)
    updated = MinimalBilateralAdapter(*args, protein_contact_table=True)
    migrated = updated.compatible_state_dict(
        original.state_dict(), original.checkpoint_contract())
    updated.load_state_dict(migrated, strict=True)
    assert torch.count_nonzero(updated.core.protein_head.contact_table) == 0
    assert all(torch.equal(original.state_dict()[key], value)
               for key, value in updated.state_dict().items()
               if key != "core.protein_head.contact_table")
    assert updated.core.rna_head.contact_table is None


def test_contact_table_cannot_read_future_native_rna_identity(synthetic_complex) -> None:
    p, r = synthetic_complex
    graph = build_safe_graph(
        p, r, torch.ones(len(p["coords"]), dtype=torch.bool),
        torch.ones(len(r["coords"]), dtype=torch.bool))
    model = MinimalBilateralAdapter(
        8, 8, graph.feature_dim, protein_contact_table=True)
    with torch.no_grad():
        model.core.protein_head.contact_table[:, 0, 0] = 5.0
    inputs = {
        "protein_prior_logits": torch.zeros(len(p["coords"]), 20),
        "rna_prior_logits": torch.zeros(len(r["coords"]), 4),
        "protein_decode": torch.zeros(len(p["coords"]), 8),
        "rna_decode": torch.zeros(len(r["coords"]), 8),
        "protein_struct": torch.zeros(len(p["coords"]), 8),
        "rna_struct": torch.zeros(len(r["coords"]), 8),
        "protein_tokens": torch.zeros(len(p["coords"]), dtype=torch.long),
        "rna_tokens": torch.zeros(len(r["coords"]), dtype=torch.long),
        "protein_visible": torch.zeros(len(p["coords"]), dtype=torch.bool),
        "rna_visible": torch.zeros(len(r["coords"]), dtype=torch.bool),
        "protein_fixed": torch.zeros(len(p["coords"]), dtype=torch.bool),
        "rna_fixed": torch.zeros(len(r["coords"]), dtype=torch.bool),
        "protein_rank": torch.zeros(len(p["coords"]), dtype=torch.long),
        "rna_rank": torch.ones(len(r["coords"]), dtype=torch.long),
        "protein_structure_only_logits": torch.zeros(len(p["coords"]), 20),
        "rna_structure_only_logits": torch.zeros(len(r["coords"]), 4),
        "protein_structure_only_decode": torch.zeros(len(p["coords"]), 8),
        "rna_structure_only_decode": torch.zeros(len(r["coords"]), 8),
        "graph": graph,
    }
    hidden = model(**inputs)
    different_tokens = dict(inputs, rna_tokens=torch.ones_like(inputs["rna_tokens"]))
    assert torch.equal(hidden["protein_candidate_delta"],
                       model(**different_tokens)["protein_candidate_delta"])
    visible = dict(inputs, rna_fixed=torch.ones_like(inputs["rna_fixed"]))
    assert not torch.equal(hidden["protein_candidate_delta"],
                           model(**visible)["protein_candidate_delta"])
    assert torch.equal(hidden["rna_candidate_delta"],
                       model(**visible)["rna_candidate_delta"])


def test_pair_geometry_head_migrates_old_weights_without_changing_logits(
        synthetic_complex) -> None:
    p, r = synthetic_complex
    graph = build_safe_graph(
        p, r, torch.ones(len(p["coords"]), dtype=torch.bool),
        torch.ones(len(r["coords"]), dtype=torch.bool),
        include_pair_candidate_geometry=True)
    original = MinimalBilateralAdapter(8, 8, graph.feature_dim)
    updated = MinimalBilateralAdapter(
        8, 8, graph.feature_dim, protein_contact_geometry=True)
    updated.load_state_dict(updated.compatible_state_dict(
        original.state_dict(), original.checkpoint_contract()), strict=True)
    assert updated.core.rna_head.pair_geometry is None
    pair_head = updated.core.protein_head.pair_geometry
    assert torch.count_nonzero(pair_head[-1].weight) == 0
    x = {
        "protein_prior_logits": torch.zeros(len(p["coords"]), 20),
        "rna_prior_logits": torch.zeros(len(r["coords"]), 4),
        "protein_decode": torch.zeros(len(p["coords"]), 8),
        "rna_decode": torch.zeros(len(r["coords"]), 8),
        "protein_struct": torch.zeros(len(p["coords"]), 8),
        "rna_struct": torch.zeros(len(r["coords"]), 8),
        "protein_tokens": torch.zeros(len(p["coords"]), dtype=torch.long),
        "rna_tokens": torch.zeros(len(r["coords"]), dtype=torch.long),
        "protein_visible": torch.zeros(len(p["coords"]), dtype=torch.bool),
        "rna_visible": torch.ones(len(r["coords"]), dtype=torch.bool),
        "protein_fixed": torch.zeros(len(p["coords"]), dtype=torch.bool),
        "rna_fixed": torch.ones(len(r["coords"]), dtype=torch.bool),
        "protein_rank": torch.zeros(len(p["coords"]), dtype=torch.long),
        "rna_rank": torch.ones(len(r["coords"]), dtype=torch.long),
        "protein_structure_only_logits": torch.zeros(len(p["coords"]), 20),
        "rna_structure_only_logits": torch.zeros(len(r["coords"]), 4),
        "protein_structure_only_decode": torch.zeros(len(p["coords"]), 8),
        "rna_structure_only_decode": torch.zeros(len(r["coords"]), 8),
        "graph": graph,
    }
    before = original(**x)
    after = updated(**x)
    assert torch.equal(before["protein_candidate_delta"],
                       after["protein_candidate_delta"])
    assert torch.equal(before["rna_candidate_delta"],
                       after["rna_candidate_delta"])
    with torch.no_grad():
        pair_head[-1].weight.fill_(0.1)
    changed = updated(**x)
    loss = -torch.log_softmax(changed["protein_candidate_logits"], -1)[0, 0]
    loss.backward()
    assert pair_head[-1].weight.grad is not None
    assert float(pair_head[-1].weight.grad.abs().sum()) > 0
    hidden_inputs = dict(
        x, rna_visible=torch.zeros_like(x["rna_visible"]),
        rna_fixed=torch.zeros_like(x["rna_fixed"]))
    hidden_original = updated(**hidden_inputs)["protein_candidate_delta"]
    hidden_mutation = updated(**dict(
        hidden_inputs, rna_tokens=torch.ones_like(x["rna_tokens"])))
    assert torch.equal(hidden_original,
                       hidden_mutation["protein_candidate_delta"])
    visible_mutation = updated(**dict(
        x, rna_tokens=torch.ones_like(x["rna_tokens"])))
    assert not torch.equal(changed["protein_candidate_delta"],
                           visible_mutation["protein_candidate_delta"])
    no_edges = updated(**dict(
        x, graph=graph.subset(torch.zeros(
            graph.edge_index.shape[1], dtype=torch.bool))))
    assert torch.equal(no_edges["protein_candidate_delta"],
                       torch.zeros_like(no_edges["protein_candidate_delta"]))
