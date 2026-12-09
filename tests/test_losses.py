from __future__ import annotations

import torch
import torch.nn.functional as F

from prmpnn_benchmark.losses import (conditioned_pairwise_contact_loss,
                                     contact_classification_loss,
                                     interface_balanced_side_loss, multitask_loss,
                                     pairwise_contact_loss, prior_anchored_side_loss,
                                     repair_gate_binary_loss)
from prmpnn_benchmark.v3_losses import (complex_pair_contrastive_loss,
                                        deployed_pair_residual_loss,
                                        raw_conditioned_pair_compatibility_loss,
                                        raw_conditioned_pair_loss,
                                        region_prior_kl)


def test_interface_balanced_loss_gives_regions_equal_weight() -> None:
    logits = torch.tensor([[5.0, 0.0], [0.0, 5.0], [5.0, 0.0]])
    target = torch.tensor([0, 0, 0])
    design = torch.ones(3, dtype=torch.bool)
    interface = torch.tensor([True, False, False])
    loss = interface_balanced_side_loss(logits, target, design, interface)
    ce = F.cross_entropy(logits, target, reduction="none")
    expected = 0.5 * ce[0] + 0.5 * ce[1:].mean()
    assert torch.allclose(loss, expected)


def test_single_region_loss_does_not_invent_zero_region() -> None:
    logits = torch.tensor([[2.0, 0.0], [0.0, 2.0]])
    target = torch.tensor([0, 1])
    design = torch.ones(2, dtype=torch.bool)
    interface = torch.ones(2, dtype=torch.bool)
    assert torch.allclose(interface_balanced_side_loss(logits, target, design, interface),
                          F.cross_entropy(logits, target))


def test_joint_loss_balances_sides_not_token_counts() -> None:
    p = torch.tensor(2.0)
    r = torch.tensor(6.0)
    assert multitask_loss("joint", p, r) == 4.0
    assert multitask_loss("protein_only", p, None) == 2.0
    assert multitask_loss("rna_only", None, r) == 6.0


def test_prior_anchored_loss_uses_overall_nll_and_off_interface_kl() -> None:
    prior = torch.tensor([[4.0, 0.0], [4.0, 0.0], [4.0, 0.0]])
    adapted = torch.tensor([[5.0, 0.0], [0.0, 5.0], [3.0, 0.0]], requires_grad=True)
    target = torch.tensor([0, 0, 0])
    design = torch.ones(3, dtype=torch.bool)
    interface = torch.tensor([True, False, False])
    loss, parts = prior_anchored_side_loss(
        adapted, prior, target, design, interface,
        interface_aux_weight=0.1, non_interface_prior_kl_weight=0.2)
    assert torch.allclose(parts["overall_nll"], F.cross_entropy(adapted, target))
    assert parts["interface_nll"] < parts["overall_nll"]
    assert parts["non_interface_prior_kl"] > 0
    loss.backward()
    assert adapted.grad is not None and adapted.grad.abs().sum() > 0


def test_prior_anchored_loss_can_optimize_greedy_decision_margin() -> None:
    prior = torch.zeros(2, 3)
    adapted = torch.tensor([[1.0, 1.1, 0.0], [0.4, 0.2, 0.0]], requires_grad=True)
    target = torch.tensor([0, 2])
    design = torch.ones(2, dtype=torch.bool)
    interface = torch.tensor([True, False])
    loss, parts = prior_anchored_side_loss(
        adapted, prior, target, design, interface,
        argmax_margin_weight=0.5, argmax_margin=0.25)
    assert parts["argmax_margin"] > 0
    assert torch.isfinite(loss)
    loss.backward()
    assert adapted.grad is not None and torch.isfinite(adapted.grad).all()
    perfect = torch.tensor([[2.0, 0.0, 0.0]], requires_grad=True)
    _, perfect_parts = prior_anchored_side_loss(
        perfect, torch.zeros_like(perfect), torch.tensor([0]),
        torch.ones(1, dtype=torch.bool), torch.ones(1, dtype=torch.bool),
        argmax_margin_weight=1.0, argmax_margin=0.25)
    assert perfect_parts["argmax_margin"] == 0


def test_decision_repair_margin_ignores_prior_correct_and_noninterface_sites() -> None:
    prior = torch.tensor([[0.0, 3.0], [3.0, 0.0], [0.0, 3.0]])
    adapted = torch.zeros(3, 2, requires_grad=True)
    target = torch.tensor([0, 0, 0])
    _, parts = prior_anchored_side_loss(
        adapted, prior, target, torch.ones(3, dtype=torch.bool),
        torch.tensor([True, True, False]), argmax_margin_weight=1.0,
        argmax_margin=0.5, repair_only=True)
    # Only position 0 is both interface and wrong under the frozen prior.
    assert torch.allclose(parts["argmax_margin"], torch.tensor(0.5))


def test_pair_loss_includes_frozen_prior_marginals() -> None:
    pair = torch.zeros(1, 20, 4, requires_grad=True)
    edge = torch.tensor([[0], [0]])
    p_prior = torch.zeros(1, 20); p_prior[0, 3] = 8.0
    r_prior = torch.zeros(1, 4); r_prior[0, 2] = 8.0
    p_target, r_target = torch.tensor([3]), torch.tensor([2])
    loss = pairwise_contact_loss(pair, edge, p_prior, r_prior, p_target, r_target,
                                 torch.tensor([True]))
    assert loss < 0.02
    loss.backward()
    assert pair.grad is not None and pair.grad.abs().sum() > 0


def test_complex_pair_contrastive_loss_prefers_native_over_composition_preserving_swap():
    j = torch.zeros(2, 20, 4, requires_grad=True)
    edge = torch.tensor([[0, 1], [0, 1]])
    p_target = torch.tensor([3, 7])
    r_target = torch.tensor([1, 2])
    with torch.no_grad():
        j[0, 3, 1] = 2.0; j[1, 7, 2] = 2.0
        j[0, 3, 2] = -2.0; j[1, 7, 1] = -2.0
    term = complex_pair_contrastive_loss(
        j, edge, p_target, r_target,
        protein_chain_labels=torch.tensor([0, 0]),
        rna_chain_labels=torch.tensor([0, 0]), margin=0.5)
    assert term.raw < 0.5
    term.raw.backward()
    assert j.grad is not None and torch.isfinite(j.grad).all()


def test_complex_pair_contrastive_loss_accepts_deployment_prior_distributions():
    j = torch.zeros(2, 20, 4, requires_grad=True)
    edge = torch.tensor([[0, 1], [0, 1]])
    p_target = torch.tensor([3, 4])
    r_target = torch.tensor([2, 1])
    p_prior = torch.full((2, 20), -4.0)
    r_prior = torch.full((2, 4), -4.0)
    p_prior[0, 3] = 4.0; p_prior[1, 4] = 4.0
    r_prior[0, 2] = 4.0; r_prior[1, 1] = 4.0
    with torch.no_grad():
        j[0, 3, 2] = 2.0; j[1, 4, 1] = 2.0
    term = complex_pair_contrastive_loss(
        j, edge, p_target, r_target,
        protein_chain_labels=torch.tensor([0, 0]),
        rna_chain_labels=torch.tensor([0, 0]),
        edge_mask=torch.ones(2, dtype=torch.bool), margin=0.5,
        protein_prior_logits=p_prior, rna_prior_logits=r_prior,
        prior_mix=0.5)
    assert torch.isfinite(term.raw)
    term.raw.backward()
    assert j.grad is not None and torch.isfinite(j.grad).all()


def test_complex_pair_contrastive_loss_uses_cross_complex_decoys():
    j = torch.zeros(2, 2, 2, requires_grad=True)
    with torch.no_grad():
        j[:, 0, 0] = 2.0
    edge = torch.tensor([[0, 1], [0, 1]])
    p = torch.tensor([0, 0]); r = torch.tensor([0, 0])
    native = torch.nn.functional.one_hot(p, 2).float()
    mismatch = torch.nn.functional.one_hot(torch.ones_like(r), 2).float()
    term = complex_pair_contrastive_loss(
        j, edge, p, r, margin=0.5,
        protein_decoy_distribution=mismatch,
        rna_decoy_distribution=mismatch)
    assert term.raw.item() == 0.0
    try:
        complex_pair_contrastive_loss(
            j, edge, p, r, protein_decoy_distribution=native[:1],
            rna_decoy_distribution=mismatch)
    except ValueError as exc:
        assert "decoy distributions" in str(exc)
    else:
        raise AssertionError("shape-mismatched cross-complex decoy must fail closed")
    term.raw.backward()
    assert j.grad is not None and torch.isfinite(j.grad).all()


def test_conditioned_pair_loss_uses_causal_distributions() -> None:
    pair = torch.zeros(2, 20, 4, requires_grad=True)
    edge = torch.tensor([[0, 1], [0, 1]])
    p_prior = torch.zeros(2, 20)
    r_prior = torch.zeros(2, 4)
    p_dist = torch.zeros(2, 20); p_dist[:, 0] = 1.0
    r_dist = torch.zeros(2, 4); r_dist[:, 1] = 1.0
    loss = conditioned_pairwise_contact_loss(
        pair, edge, p_prior, r_prior, p_dist, r_dist,
        torch.tensor([0, 1]), torch.tensor([1, 2]),
        torch.ones(2, dtype=torch.bool),
        torch.ones(2, dtype=torch.bool), torch.ones(2, dtype=torch.bool))
    assert torch.isfinite(loss)
    loss.backward()
    assert pair.grad is not None and pair.grad.abs().sum() > 0


def test_raw_conditioned_pair_loss_keeps_directional_heads_independent():
    p_head = torch.zeros(1, 2, 2, requires_grad=True)
    r_head = torch.zeros(1, 2, 2, requires_grad=True)
    edge = torch.tensor([[0], [0]])
    prior = torch.zeros(1, 2)
    loss = raw_conditioned_pair_loss(
        p_head, edge, prior, prior, torch.tensor([0]), torch.tensor([1]),
        torch.ones(1, dtype=torch.bool), rna_j_raw=r_head).raw
    loss.backward()
    assert p_head.grad is not None and p_head.grad.abs().sum() > 0
    assert r_head.grad is not None and r_head.grad.abs().sum() > 0


def test_raw_pair_compatibility_loss_supervises_raw_edge_tables_directly():
    p_j = torch.zeros(2, 3, 2, requires_grad=True)
    r_j = torch.zeros(2, 3, 2, requires_grad=True)
    edge = torch.tensor([[0, 1], [0, 1]])
    p_prior = torch.zeros(2, 3)
    r_prior = torch.zeros(2, 2)
    p_dist = torch.full((2, 3), 1 / 3)
    r_dist = torch.full((2, 2), 1 / 2)
    term = raw_conditioned_pair_compatibility_loss(
        p_j, r_j, edge, p_prior, r_prior,
        torch.tensor([1, 2]), torch.tensor([0, 1]),
        torch.ones(2, dtype=torch.bool), torch.ones(2, dtype=torch.bool),
        p_dist, r_dist)
    term.raw.backward()
    assert term.count == 4
    assert p_j.grad is not None and p_j.grad.abs().sum() > 0
    assert r_j.grad is not None and r_j.grad.abs().sum() > 0


def test_deployed_pair_loss_respects_side_design_masks():
    p_delta = torch.zeros(2, 3, requires_grad=True)
    r_delta = torch.zeros(2, 2, requires_grad=True)
    term = deployed_pair_residual_loss(
        torch.zeros_like(p_delta), torch.zeros_like(r_delta), p_delta, r_delta,
        torch.tensor([0, 1]), torch.tensor([0, 1]),
        torch.tensor([True, False]), torch.zeros(2, dtype=torch.bool))
    term.raw.backward()
    assert term.count == 1
    assert p_delta.grad is not None and p_delta.grad[0].abs().sum() > 0
    assert p_delta.grad[1].abs().sum() == 0
    assert r_delta.grad is None or r_delta.grad.abs().sum() == 0


def test_deployed_pair_loss_repair_only_ignores_correct_prior_decisions():
    p_delta = torch.zeros(2, 3, requires_grad=True)
    r_delta = torch.zeros(2, 2, requires_grad=True)
    term = deployed_pair_residual_loss(
        torch.tensor([[4.0, 0.0, 0.0], [0.0, 4.0, 0.0]]),
        torch.zeros(2, 2), p_delta, r_delta,
        torch.tensor([0, 0]), torch.tensor([0, 0]),
        torch.ones(2, dtype=torch.bool), torch.zeros(2, dtype=torch.bool),
        repair_only=True)
    term.raw.backward()
    assert term.count == 1
    assert p_delta.grad[0].abs().sum() == 0
    assert p_delta.grad[1].abs().sum() > 0


def test_region_prior_kl_never_regularizes_fixed_sites():
    logits = torch.tensor([[3.0, -3.0], [3.0, -3.0]], requires_grad=True)
    prior = torch.zeros_like(logits)
    term = region_prior_kl(logits, prior, torch.tensor([1, 1]), {1: 1.0},
                           torch.tensor([True, False]))
    term.raw.backward()
    assert term.count == 1
    assert logits.grad[0].abs().sum() > 0
    assert logits.grad[1].abs().sum() == 0


def test_contact_loss_trains_positive_and_negative_edges() -> None:
    logits = torch.zeros(4, requires_grad=True)
    labels = torch.tensor([True, False, False, True])
    loss = contact_classification_loss(logits, labels)
    loss.backward()
    assert loss > 0
    assert logits.grad is not None
    assert (logits.grad[labels] < 0).all()
    assert (logits.grad[~labels] > 0).all()


def test_repair_gate_balances_only_real_candidate_actions() -> None:
    # Site 0 is a repair, site 1 a regression and sites 2--3 no-op decisions.
    prior = torch.tensor([[0.0, 3.0], [3.0, 0.0],
                          [3.0, 0.0], [0.0, 3.0]])
    candidate = torch.tensor([[4.0, 0.0], [0.0, 4.0],
                              [5.0, 0.0], [0.0, 5.0]])
    target = torch.tensor([0, 0, 0, 0])
    gate = torch.zeros(4, requires_grad=True)
    loss, parts = repair_gate_binary_loss(
        gate, prior, target, torch.ones(4, dtype=torch.bool),
        torch.ones(4, dtype=torch.bool), "helpful_correction", candidate)
    assert parts["gate_actionable_sites"] == 2
    assert parts["gate_positive_sites"] == 1
    assert parts["gate_negative_sites"] == 1
    loss.backward()
    assert gate.grad[0] < 0
    assert gate.grad[1] > 0
    assert gate.grad[2:].abs().sum() == 0


def test_repair_gate_refuses_single_class_action_batch() -> None:
    prior = torch.tensor([[0.0, 3.0], [3.0, 0.0]])
    candidate = torch.tensor([[4.0, 0.0], [5.0, 0.0]])
    gate = torch.zeros(2, requires_grad=True)
    loss, parts = repair_gate_binary_loss(
        gate, prior, torch.tensor([0, 0]), torch.ones(2, dtype=torch.bool),
        torch.ones(2, dtype=torch.bool), "helpful_correction", candidate)
    assert parts["gate_positive_sites"] == 1
    assert parts["gate_negative_sites"] == 0
    loss.backward()
    assert gate.grad.abs().sum() == 0

