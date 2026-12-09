from types import SimpleNamespace

import torch

from prmpnn_benchmark.chemistry import candidate_chemistry
from prmpnn_benchmark.geometry import CrossGraph, FEATURE_DIM
from prmpnn_benchmark.tasks import make_hierarchical_decode_ranks
from prmpnn_benchmark.v3 import (ExplicitPairFactor, InterfaceConstraintMemory,
                                 PRMPNNv3, SideState,
                                 beam_search_interface, graph_shells,
                                 safe_cross_interface_masks,
                                 physical_distance_to_interface,
                                 shell_distance_statistics)
from prmpnn_benchmark.v3_losses import raw_conditioned_pair_loss


def _state(n, dim, vocab, tokens, fixed=None, rank=None):
    logits = torch.randn(n, vocab)
    return SideState(torch.randn(n, dim), torch.randn(n, dim), logits,
                     torch.zeros(n, 1), tokens,
                     torch.zeros(n, dtype=torch.bool) if fixed is None else fixed,
                     torch.arange(n) if rank is None else rank)


def _graph():
    edge = torch.tensor([[0, 1], [0, 1]])
    return CrossGraph(edge, torch.randn(2, FEATURE_DIM), torch.tensor([5.0, 7.0]),
                      torch.ones(2, dtype=torch.bool), torch.ones(2, dtype=torch.bool), 2, 2)


def test_safe_cross_interface_masks_use_only_identity_neutral_distance() -> None:
    p, r = safe_cross_interface_masks(_graph(), threshold=5.5)
    assert p.tolist() == [True, False]
    assert r.tolist() == [True, False]


def test_compatibility_only_keeps_all_vocab_logits_differentiable():
    torch.manual_seed(101)
    model = PRMPNNv3(3, 3, FEATURE_DIM, hidden_dim=8, memory_dim=8,
                     compatibility_only=True, protein_topk=2, rna_topk=2)
    p = _state(2, 3, 20, torch.tensor([1, 2]))
    r = _state(2, 3, 4, torch.tensor([1, 2]))
    with torch.no_grad():
        p.logits[:] = torch.arange(20).float()
        r.logits[:] = torch.arange(4).float()
        model.pair_factor.pair_head.weight.normal_(0, 0.2)
        model.pair_factor.rna_pair_head.weight.normal_(0, 0.2)
    out = model(p, r, _graph(), use_memory=False)
    # Compatibility-only now means partner-dependent paths only.  It must not
    # hard-forbid a native token absent from a frozen prior top-k shortlist.
    assert torch.count_nonzero(out["protein_delta"]) > 0
    assert torch.count_nonzero(out["rna_delta"]) > 0


def test_directional_pair_heads_can_change_one_polymer_without_the_other():
    torch.manual_seed(102)
    model = PRMPNNv3(3, 3, FEATURE_DIM, hidden_dim=8, memory_dim=8,
                     compatibility_only=True, protein_topk=20, rna_topk=4)
    model.pair_factor.disable_unary_messages = True
    p = _state(2, 3, 20, torch.tensor([1, 2]))
    r = _state(2, 3, 4, torch.tensor([1, 2]))
    with torch.no_grad():
        model.pair_factor.pair_head.weight.normal_(0, 0.2)
        model.pair_factor.rna_pair_head.weight.zero_()
        model.pair_factor.rna_pair_head.bias.zero_()
    out = model(p, r, _graph(), use_memory=False)
    assert out["protein_delta"].abs().sum() > 0
    assert torch.equal(out["rna_delta"], torch.zeros_like(out["rna_delta"]))


def test_candidate_chemistry_has_separate_vocabularies():
    assert candidate_chemistry("protein").shape == (20, 8)
    assert candidate_chemistry("rna").shape == (4, 8)


def test_protein_candidate_chemistry_matches_canonical_acdefghiklmnpqrstvwy_order():
    table = candidate_chemistry("protein")
    alphabet = "ACDEFGHIKLMNPQRSTVWY"
    row = {aa: table[index] for index, aa in enumerate(alphabet)}
    # charge, donor, acceptor, aromatic, hydrophobic, volume, polar, flexible
    assert row["D"][0] == -1 and row["E"][0] == -1
    assert row["K"][0] == 1 and row["R"][0] == 1
    assert row["F"][3] == 1 and row["W"][3] == 1 and row["Y"][3] == 1
    assert row["G"][5] < row["F"][5] < row["W"][5]
    assert row["V"][4] == 1 and row["V"][3] == 0
    assert row["K"][4] == 0 and row["K"][6] == 1


def test_memory_soft_selector_is_a_normalized_average_not_fraction_scaled():
    values = torch.tensor([[2.0], [6.0]])
    source = SideState(
        h_struct=torch.zeros(2, 1), h_decode=torch.zeros(2, 1),
        logits=torch.zeros(2, 2), uncertainty=torch.zeros(2, 1),
        tokens=torch.zeros(2, dtype=torch.long),
        fixed=torch.ones(2, dtype=torch.bool),
        decode_rank=torch.tensor([-1, -1]),
    )
    pooled = InterfaceConstraintMemory._causal_pool(
        values, source, torch.tensor([0.025, 0.075]), torch.tensor([0]))
    assert torch.allclose(pooled, torch.tensor([[5.0]]))


def test_memory_structure_pool_is_visible_before_interface_sequence():
    torch.manual_seed(91)
    memory = InterfaceConstraintMemory(2, 2, hidden_dim=2)
    p = SideState(torch.tensor([[1.0, 0.0]]), torch.zeros(1, 2),
                  torch.zeros(1, 20), torch.zeros(1, 1), torch.tensor([3]),
                  torch.tensor([False]), torch.tensor([1]))
    r = SideState(torch.tensor([[0.0, 1.0]]), torch.zeros(1, 2),
                  torch.zeros(1, 4), torch.zeros(1, 1), torch.tensor([2]),
                  torch.tensor([False]), torch.tensor([0]))
    pair = SimpleNamespace(j_raw=torch.empty(0, 20, 4),
                           edge_index=torch.empty((2, 0), dtype=torch.long))
    _, _, first = memory(p, r, pair, torch.tensor([1.0]), torch.tensor([1.0]))
    p_changed = SideState(p.h_struct + 1.0, p.h_decode, p.logits, p.uncertainty,
                          p.tokens, p.fixed, p.decode_rank)
    _, _, second = memory(p_changed, r, pair, torch.tensor([1.0]), torch.tensor([1.0]))
    assert not torch.equal(first, second)


def test_interface_memory_correction_is_target_specific() -> None:
    torch.manual_seed(92)
    memory = InterfaceConstraintMemory(2, 2, hidden_dim=4)
    with torch.no_grad():
        memory.p_read.weight.normal_(0, 0.2)
    p = SideState(torch.ones(2, 2), torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
                  torch.zeros(2, 20), torch.zeros(2, 1), torch.tensor([1, 2]),
                  torch.ones(2, dtype=torch.bool), torch.tensor([0, 1]))
    r = SideState(torch.ones(1, 2), torch.ones(1, 2), torch.zeros(1, 4),
                  torch.zeros(1, 1), torch.tensor([1]), torch.tensor([True]),
                  torch.tensor([0]))
    pair = SimpleNamespace(j_raw=torch.empty(0, 20, 4),
                           edge_index=torch.empty((2, 0), dtype=torch.long))
    delta, _, _ = memory(p, r, pair, torch.ones(2), torch.ones(1))
    assert not torch.allclose(delta[0], delta[1])


def test_raw_pair_is_not_contact_gated_and_receives_gradient():
    model = ExplicitPairFactor(8, 8, FEATURE_DIM, hidden_dim=16, chemistry_dim=4)
    with torch.no_grad():
        model.pair_head.weight.normal_(0, 0.02)
    p = _state(2, 8, 20, torch.tensor([1, 2]))
    r = _state(2, 8, 4, torch.tensor([1, 2]))
    graph = _graph()
    out = model(p, r, _graph())
    assert out.j_raw.shape == (2, 20, 4)
    assert not torch.equal(out.j_raw, out.j_aggregate)
    loss = raw_conditioned_pair_loss(out.j_raw, out.edge_index, p.logits, r.logits,
                                     p.tokens, r.tokens, torch.ones(2, dtype=torch.bool)).raw
    loss.backward()
    assert model.pair_head.weight.grad is not None
    assert model.pair_head.weight.grad.abs().sum() > 1e-5


def test_pair_message_scale_only_changes_aggregated_causal_message():
    torch.manual_seed(17)
    base = ExplicitPairFactor(8, 8, FEATURE_DIM, hidden_dim=16, chemistry_dim=4,
                              pair_message_scale=1.0)
    scaled = ExplicitPairFactor(8, 8, FEATURE_DIM, hidden_dim=16, chemistry_dim=4,
                                pair_message_scale=4.0)
    scaled.load_state_dict(base.state_dict())
    p = _state(2, 8, 20, torch.tensor([1, 2]))
    r = _state(2, 8, 4, torch.tensor([1, 2]))
    graph = _graph()
    with torch.no_grad():
        base.pair_head.weight.normal_(0, 0.02)
        scaled.pair_head.weight.copy_(base.pair_head.weight)
    first = base(p, r, graph)
    second = scaled(p, r, graph)
    assert torch.allclose(second.j_raw, first.j_raw)
    assert torch.allclose(second.j_aggregate, first.j_aggregate * 4.0)


def test_pair_factor_exposes_the_causal_distributions_used_by_messages():
    model = ExplicitPairFactor(8, 8, FEATURE_DIM, hidden_dim=16, chemistry_dim=4)
    p = _state(2, 8, 20, torch.tensor([1, 2]))
    r = _state(2, 8, 4, torch.tensor([1, 2]))
    out = model(p, r, _graph())
    assert out.protein_partner_distribution.shape == (2, 20)
    assert out.rna_partner_distribution.shape == (2, 4)
    assert torch.allclose(out.protein_partner_distribution.sum(-1), torch.ones(2))
    assert torch.allclose(out.rna_partner_distribution.sum(-1), torch.ones(2))


def test_fixed_shared_records_have_no_trainable_parameters():
    factor = ExplicitPairFactor(8, 8, FEATURE_DIM, hidden_dim=16, chemistry_dim=4)
    memory = InterfaceConstraintMemory(8, 8, hidden_dim=8)
    assert list(factor.p_chem.parameters()) == []
    assert list(factor.r_chem.parameters()) == []
    assert list(memory.summary.parameters()) == []
    assert list(memory.p_token.parameters()) == []
    assert list(memory.r_token.parameters()) == []
    assert list(memory.p_node.parameters()) == []
    assert list(memory.r_node.parameters()) == []
    assert list(memory.p_target.parameters()) == []
    assert list(memory.r_target.parameters()) == []
    assert list(factor.contact_head.parameters()) == []


def test_directional_j_alias_is_protein_only_and_never_an_average():
    torch.manual_seed(103)
    factor = ExplicitPairFactor(8, 8, FEATURE_DIM, hidden_dim=16, chemistry_dim=4)
    with torch.no_grad():
        factor.pair_head.weight.normal_(0.0, 0.1)
        factor.rna_pair_head.weight.normal_(0.0, 0.1)
    p = _state(2, 8, 20, torch.tensor([1, 2]))
    r = _state(2, 8, 4, torch.tensor([1, 2]))
    out = factor(p, r, _graph())
    assert torch.equal(out.j_raw, out.j_protein_raw)
    assert torch.equal(out.j_aggregate, out.j_protein_aggregate)
    assert out.j_rna_aggregate.shape == out.j_rna_raw.shape
    assert not torch.equal(out.j_protein_raw, out.j_rna_raw)


def test_fixed_contact_score_reads_geometry_only():
    torch.manual_seed(104)
    factor = ExplicitPairFactor(8, 8, FEATURE_DIM, hidden_dim=16, chemistry_dim=4)
    p = _state(2, 8, 20, torch.tensor([1, 2]))
    r = _state(2, 8, 4, torch.tensor([1, 2]))
    changed_p = SideState(p.h_struct + 100.0, p.h_decode, p.logits + 20.0,
                          p.uncertainty, p.tokens, p.fixed, p.decode_rank)
    first = factor(p, r, _graph())
    second = factor(changed_p, r, _graph())
    assert torch.equal(first.contact_logits, second.contact_logits)
    graph = _graph()
    graph_changed = CrossGraph(graph.edge_index, graph.edge_features,
                               torch.tensor([3.0, 9.0]), graph.p_has_edge,
                               graph.r_has_edge, 2, 2)
    third = factor(p, r, graph_changed)
    assert not torch.equal(first.contact_logits, third.contact_logits)


def test_future_partner_logits_do_not_change_current_proposal():
    state = _state(2, 8, 4, torch.tensor([0, 1]), rank=torch.tensor([1, 7]))
    changed_logits = state.logits.clone()
    changed_logits[1] += 100.0
    changed = SideState(state.h_struct, state.h_decode, changed_logits,
                        state.uncertainty, state.tokens, state.fixed,
                        state.decode_rank)
    target_rank = torch.tensor([4])
    indices = torch.tensor([0, 1])
    first = ExplicitPairFactor._visible_distribution(
        state, indices, target_rank, torch.tensor([0, 0]))
    second = ExplicitPairFactor._visible_distribution(
        changed, indices, target_rank, torch.tensor([0, 0]))
    # A future partner token remains hidden, but its frozen causal
    # structure-only prior is still the proposal used by the pair factor.
    # Replacing that prior must therefore change the proposal rather than
    # collapse every future site to an uninformative uniform distribution.
    assert not torch.equal(first[1], second[1])


def test_future_native_tokens_do_not_change_structure_only_proposal():
    state = _state(2, 8, 4, torch.tensor([0, 1]), rank=torch.tensor([1, 7]))
    changed_tokens = state.tokens.clone()
    changed_tokens[1] = 3
    changed = SideState(state.h_struct, state.h_decode, state.logits,
                        state.uncertainty, changed_tokens, state.fixed,
                        state.decode_rank)
    first = ExplicitPairFactor._visible_distribution(
        state, torch.tensor([0, 1]), torch.tensor([4]), torch.tensor([0, 0]))
    second = ExplicitPairFactor._visible_distribution(
        changed, torch.tensor([0, 1]), torch.tensor([4]), torch.tensor([0, 0]))
    assert torch.equal(first, second)


def test_cross_direction_norms_are_fixed_and_side_gradients_are_disjoint():
    torch.manual_seed(123)
    model = PRMPNNv3(3, 3, FEATURE_DIM, hidden_dim=8, memory_dim=8)
    norm_names = {
        "pair_factor.protein_input_norm", "pair_factor.rna_input_norm",
        "protein_struct_norm", "rna_struct_norm",
        "protein_decode_norm", "rna_decode_norm",
    }
    assert all(not name.startswith(tuple(norm_names))
               for name, _ in model.named_parameters())
    p = _state(2, 3, 20, torch.tensor([1, 2]))
    r = _state(2, 3, 4, torch.tensor([1, 2]))
    output = model(p, r, _graph(), use_memory=False)
    p_loss = output["protein_logits"].square().mean()
    p_loss.backward()
    groups = model.trainable_parameter_groups()
    assert all(parameter.grad is None for parameter in groups["rna"])


def test_future_partner_prior_logits_change_global_composition_without_native_tokens():
    partner = _state(2, 8, 4, torch.tensor([0, 1]), rank=torch.tensor([1, 7]))
    changed_logits = partner.logits.clone()
    changed_logits[1] += 100.0
    changed = SideState(partner.h_struct, partner.h_decode, changed_logits,
                        partner.uncertainty, partner.tokens, partner.fixed,
                        partner.decode_rank)
    first = PRMPNNv3._causal_composition(torch.tensor([4]), partner, 4)
    second = PRMPNNv3._causal_composition(torch.tensor([4]), changed, 4)
    assert not torch.equal(first, second)


def test_future_partner_native_tokens_do_not_change_global_composition():
    partner = _state(2, 8, 4, torch.tensor([0, 1]), rank=torch.tensor([1, 7]))
    changed = SideState(partner.h_struct, partner.h_decode, partner.logits,
                        partner.uncertainty, torch.tensor([0, 2]), partner.fixed,
                        partner.decode_rank)
    first = PRMPNNv3._causal_composition(torch.tensor([4]), partner, 4)
    second = PRMPNNv3._causal_composition(torch.tensor([4]), changed, 4)
    assert torch.equal(first, second)


def test_global_partner_summary_is_local_to_safe_graph_neighbors():
    torch.manual_seed(124)
    model = PRMPNNv3(8, 8, FEATURE_DIM, hidden_dim=16, memory_dim=8)
    p = _state(2, 8, 20, torch.tensor([1, 2]), rank=torch.tensor([0, 2]))
    r = _state(2, 8, 4, torch.tensor([1, 2]), rank=torch.tensor([1, 3]))
    changed = SideState(r.h_struct.clone(), r.h_decode, r.logits.clone(),
                        r.uncertainty, r.tokens, r.fixed, r.decode_rank)
    changed.h_struct[1] += 100.0
    changed.logits[1] += 100.0
    first = model(p, r, _graph(), use_memory=False)
    second = model(p, changed, _graph(), use_memory=False)
    # Edge 0 is p0-r0; changing the disconnected r1 must not change p0.
    assert torch.equal(first["protein_logits"][0], second["protein_logits"][0])


def test_v3_side_parameter_partitions_are_disjoint_and_complete():
    model = PRMPNNv3(8, 8, FEATURE_DIM, hidden_dim=16, memory_dim=8)
    groups = model.trainable_parameter_groups()
    grouped = {id(parameter) for values in groups.values() for parameter in values}
    trainable = {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    assert grouped == trainable
    assert not ({id(parameter) for parameter in groups["protein"]}
                & {id(parameter) for parameter in groups["rna"]})


def test_memory_reaches_node_without_direct_cross_edge():
    torch.manual_seed(123)
    model = PRMPNNv3(8, 8, FEATURE_DIM, hidden_dim=16, memory_dim=8)
    with torch.no_grad():
        model.interface_memory.p_read.weight.normal_(0, 0.2)
        model.interface_memory.r_read.weight.normal_(0, 0.2)
    p = _state(2, 8, 20, torch.tensor([1, 2]))
    r = _state(2, 8, 4, torch.tensor([1, 2]))
    graph = CrossGraph(torch.tensor([[0], [0]]), torch.randn(1, FEATURE_DIM),
                       torch.tensor([5.0]), torch.tensor([True, False]),
                       torch.tensor([True, False]), 2, 2)
    out = model(p, r, graph, torch.tensor([True, False]),
                torch.tensor([True, False]))
    assert out["protein_memory_gate"][1].item() == 1.0
    assert out["protein_delta_memory"][1].abs().sum() > 0


def test_hidden_partner_native_token_does_not_change_pair_output():
    torch.manual_seed(4)
    model = ExplicitPairFactor(8, 8, FEATURE_DIM, hidden_dim=16, chemistry_dim=4)
    p = _state(2, 8, 20, torch.tensor([1, 2]), rank=torch.tensor([0, 2]))
    r = _state(2, 8, 4, torch.tensor([0, 1]), rank=torch.tensor([1, 3]))
    changed = SideState(r.h_struct, r.h_decode, r.logits, r.uncertainty,
                        torch.tensor([3, 2]), r.fixed, r.decode_rank)
    graph = _graph()
    first = model(p, r, graph)
    second = model(p, changed, graph)
    assert torch.equal(first.j_raw, second.j_raw)
    # At protein rank 0 both RNA tokens are future and must not affect delta.
    assert torch.equal(first.protein_delta[0], second.protein_delta[0])


def test_hidden_partner_prior_logits_do_not_change_causal_pair_context():
    torch.manual_seed(5)
    model = ExplicitPairFactor(8, 8, FEATURE_DIM, hidden_dim=16, chemistry_dim=4)
    with torch.no_grad():
        model.pair_head.weight.normal_(0.0, 0.1)
        model.p_unary.weight.normal_(0.0, 0.1)
    p = _state(2, 8, 20, torch.tensor([1, 2]), rank=torch.tensor([0, 2]))
    r = _state(2, 8, 4, torch.tensor([0, 1]), rank=torch.tensor([1, 3]))
    changed_logits = r.logits.clone()
    changed_logits[0] += 100.0
    changed_logits[1] -= 100.0
    changed_probability = torch.softmax(changed_logits, -1)
    changed_uncertainty = -(changed_probability * torch.log_softmax(
        changed_logits, -1)).sum(-1, keepdim=True)
    changed = SideState(r.h_struct, r.h_decode, changed_logits, changed_uncertainty,
                        r.tokens, r.fixed, r.decode_rank)
    graph = _graph()
    first = model(p, r, graph)
    second = model(p, changed, graph)
    # Protein rank 0 sees both RNA residues as future.  Their native tokens
    # remain hidden, but their causal structure-only prior proposal is valid
    # context and therefore changes the pair correction.
    assert not torch.equal(first.protein_delta[0], second.protein_delta[0])
    assert torch.isfinite(first.j_protein_raw[0]).all()
    assert torch.isfinite(second.j_protein_raw[0]).all()


def test_conditional_interaction_is_causal_and_side_specific():
    torch.manual_seed(14)
    model = ExplicitPairFactor(8, 8, FEATURE_DIM, hidden_dim=16, chemistry_dim=4)
    model.disable_unary_messages = True
    with torch.no_grad():
        model.conditional_protein[-1].weight.normal_(0, 0.2)
        model.conditional_rna[-1].weight.zero_()
    p = _state(2, 8, 20, torch.tensor([1, 2]), rank=torch.tensor([0, 2]))
    r = _state(2, 8, 4, torch.tensor([0, 1]), rank=torch.tensor([1, 3]))
    graph = _graph()
    future_changed = SideState(
        r.h_struct, r.h_decode, r.logits, r.uncertainty,
        torch.tensor([3, 2]), r.fixed, r.decode_rank)
    first = model(p, r, graph)
    second = model(p, future_changed, graph)
    # At protein rank 0 both partner residues are future and therefore uniform.
    assert torch.equal(first.protein_delta[0], second.protein_delta[0])

    visible = SideState(
        r.h_struct, r.h_decode, r.logits, r.uncertainty,
        r.tokens, torch.ones_like(r.fixed), r.decode_rank)
    visible_changed = SideState(
        visible.h_struct, visible.h_decode, visible.logits, visible.uncertainty,
        torch.tensor([3, 2]), visible.fixed, visible.decode_rank)
    third = model(p, visible, graph)
    fourth = model(p, visible_changed, graph)
    assert not torch.equal(third.protein_delta[0], fourth.protein_delta[0])
    assert torch.equal(first.rna_delta, second.rna_delta)


def test_local_edge_residual_cannot_read_future_native_partner_token():
    torch.manual_seed(8)
    model = PRMPNNv3(8, 8, FEATURE_DIM, hidden_dim=16, memory_dim=8)
    with torch.no_grad():
        model.local_protein[-1].weight.normal_(0, 0.1)
        model.local_rna[-1].weight.normal_(0, 0.1)
    p = _state(2, 8, 20, torch.tensor([1, 2]), rank=torch.tensor([0, 2]))
    r = _state(2, 8, 4, torch.tensor([0, 1]), rank=torch.tensor([1, 3]))
    changed = SideState(r.h_struct, r.h_decode, r.logits, r.uncertainty,
                        torch.tensor([3, 2]), r.fixed, r.decode_rank)
    graph = _graph()
    first = model(p, r, graph)
    second = model(p, changed, graph)
    assert torch.equal(first["protein_logits"][0], second["protein_logits"][0])


def test_zero_initialized_full_v3_has_finite_backward():
    model = PRMPNNv3(8, 8, FEATURE_DIM, hidden_dim=16, memory_dim=8)
    p = _state(2, 8, 20, torch.tensor([1, 2]))
    r = _state(2, 8, 4, torch.tensor([1, 2]))
    output = model(p, r, _graph(), torch.tensor([True, False]),
                   torch.tensor([True, False]))
    loss = (torch.nn.functional.cross_entropy(output["protein_logits"], p.tokens)
            + torch.nn.functional.cross_entropy(output["rna_logits"], r.tokens))
    loss.backward()
    gradients = [parameter.grad for parameter in model.parameters()
                 if parameter.grad is not None]
    assert gradients
    assert all(torch.isfinite(gradient).all() for gradient in gradients)


def test_v3_exposes_additive_component_corrections_without_changing_logits():
    torch.manual_seed(21)
    model = PRMPNNv3(8, 8, FEATURE_DIM, hidden_dim=16, memory_dim=8)
    p = _state(2, 8, 20, torch.tensor([1, 2]))
    r = _state(2, 8, 4, torch.tensor([1, 2]))
    output = model(p, r, _graph(), torch.tensor([True, False]),
                   torch.tensor([True, False]))
    p_sum = sum(output[f"protein_delta_{name}"]
                for name in ("pair", "global", "local", "memory"))
    r_sum = sum(output[f"rna_delta_{name}"]
                for name in ("pair", "global", "local", "memory"))
    assert torch.allclose(p_sum, output["protein_delta"])
    assert torch.allclose(r_sum, output["rna_delta"])
    assert torch.allclose(output["protein_logits"], p.logits + p_sum)
    assert torch.allclose(output["rna_logits"], r.logits + r_sum)


def test_no_cross_edges_force_exact_frozen_prior_identity():
    torch.manual_seed(22)
    model = PRMPNNv3(8, 8, FEATURE_DIM, hidden_dim=16, memory_dim=8)
    p = _state(2, 8, 20, torch.tensor([1, 2]))
    r = _state(2, 8, 4, torch.tensor([1, 2]))
    graph = CrossGraph(
        torch.empty((2, 0), dtype=torch.long),
        torch.empty((0, FEATURE_DIM)), torch.empty(0),
        torch.zeros(2, dtype=torch.bool), torch.zeros(2, dtype=torch.bool), 2, 2)
    output = model(p, r, graph, torch.zeros(2, dtype=torch.bool),
                   torch.zeros(2, dtype=torch.bool))
    assert torch.equal(output["protein_cross_gate"], torch.zeros(2, 1))
    assert torch.equal(output["rna_cross_gate"], torch.zeros(2, 1))
    assert torch.equal(output["protein_logits"], p.logits)
    assert torch.equal(output["rna_logits"], r.logits)


def test_disable_pair_messages_keeps_sequence_delta_zero_but_preserves_pair_outputs():
    torch.manual_seed(12)
    model = PRMPNNv3(8, 8, FEATURE_DIM, hidden_dim=16, memory_dim=8,
                     disable_pair_messages=True)
    with torch.no_grad():
        model.pair_factor.p_unary.weight.normal_(0, 0.1)
        model.pair_factor.r_unary.weight.normal_(0, 0.1)
    p = _state(2, 8, 20, torch.tensor([1, 2]))
    r = _state(2, 8, 4, torch.tensor([1, 2]))
    output = model(p, r, _graph(), torch.tensor([True, False]),
                   torch.tensor([True, False]))
    assert torch.equal(output["protein_logits"], p.logits)
    assert torch.equal(output["rna_logits"], r.logits)
    assert output["j_raw"].shape[-2:] == (20, 4)


def test_disable_pair_unary_removes_target_only_edge_shortcut():
    torch.manual_seed(13)
    model = PRMPNNv3(8, 8, FEATURE_DIM, hidden_dim=16, memory_dim=8)
    with torch.no_grad():
        model.pair_factor.p_unary.weight.normal_(0, 0.1)
        model.pair_factor.r_unary.weight.normal_(0, 0.1)
    p = _state(2, 8, 20, torch.tensor([1, 2]))
    r = _state(2, 8, 4, torch.tensor([1, 2]))
    graph = _graph()
    baseline = model(p, r, graph, torch.ones(2, dtype=torch.bool),
                     torch.ones(2, dtype=torch.bool))
    model.pair_factor.disable_unary_messages = True
    stripped = model(p, r, graph, torch.ones(2, dtype=torch.bool),
                     torch.ones(2, dtype=torch.bool))
    assert not torch.equal(baseline["protein_delta"], stripped["protein_delta"])
    assert not torch.equal(baseline["rna_delta"], stripped["rna_delta"])


def test_interface_priority_uses_safe_cross_geometry_not_labels():
    graph = _graph()
    p_features, r_features = PRMPNNv3._safe_geometry_priority_features(graph)
    assert p_features.shape == (2, 3)
    assert r_features.shape == (2, 3)
    # The residue with the 5A candidate edge is geometrically more proximal
    # than the residue whose closest candidate edge is 7A.
    assert p_features[0, 2] > p_features[1, 2]
    assert r_features[0, 2] > r_features[1, 2]
    assert torch.isfinite(torch.cat([p_features, r_features])).all()


def test_interface_soft_pool_uses_side_specific_calibrated_block_size():
    priority = torch.arange(10, dtype=torch.float32)
    design = torch.ones(10, dtype=torch.bool)
    fixed = torch.zeros(3, dtype=torch.bool)
    fixed = torch.zeros(10, dtype=torch.bool)
    protein_mass = PRMPNNv3._soft_interface(priority, design, fixed, 0.10)
    rna_mass = PRMPNNv3._soft_interface(priority, design, fixed, 0.70)
    assert torch.isclose(protein_mass.sum(), torch.tensor(1.0))
    assert torch.isclose(rna_mass.sum(), torch.tensor(1.0))
    assert int((protein_mass > 0).sum()) == 1
    assert int((rna_mass > 0).sum()) == 7


def test_interface_memory_cannot_read_future_native_tokens():
    torch.manual_seed(3)
    model = PRMPNNv3(8, 8, FEATURE_DIM, hidden_dim=16, memory_dim=8)
    with torch.no_grad():
        model.interface_memory.p_read.weight.normal_(0, 0.1)
        model.interface_memory.r_read.weight.normal_(0, 0.1)
    p = _state(2, 8, 20, torch.tensor([1, 2]), rank=torch.tensor([0, 2]))
    r = _state(2, 8, 4, torch.tensor([0, 1]), rank=torch.tensor([1, 3]))
    changed = SideState(r.h_struct, r.h_decode, r.logits, r.uncertainty,
                        torch.tensor([3, 2]), r.fixed, r.decode_rank)
    masks = (torch.ones(2, dtype=torch.bool), torch.ones(2, dtype=torch.bool))
    first = model(p, r, _graph(), *masks)
    second = model(p, changed, _graph(), *masks)
    assert torch.equal(first["protein_logits"][0], second["protein_logits"][0])


def test_distance_weighted_local_pooling_prefers_close_safe_edges():
    model = PRMPNNv3(8, 8, FEATURE_DIM, hidden_dim=16, memory_dim=8,
                     local_edge_pooling="distance_weighted", local_edge_temperature=1.0)
    values = torch.tensor([[1.0], [3.0]])
    index = torch.tensor([0, 0])
    distances = torch.tensor([1.0, 3.0])
    pooled = model._pool_local_edges(values, index, distances, 1)
    expected = (torch.exp(torch.tensor(-1.0)) + 3.0 * torch.exp(torch.tensor(-3.0))) / (
        torch.exp(torch.tensor(-1.0)) + torch.exp(torch.tensor(-3.0)))
    assert torch.allclose(pooled.squeeze(), expected)
    assert float(pooled.squeeze()) < 2.0


def test_interface_beam_uses_pair_compatibility():
    p = torch.zeros(1, 20); r = torch.zeros(1, 4)
    j = torch.zeros(1, 20, 4); j[0, 7, 3] = 10
    result = beam_search_interface(p, r, torch.tensor([True]), torch.tensor([True]),
                                   torch.tensor([[0], [0]]), j,
                                   beam_size=20, candidates_per_site=20)
    assert result[0].protein_tokens[0] == 7
    assert result[0].rna_tokens[0] == 3


def test_shells_and_ranks_are_interface_first():
    adjacency = torch.tensor([[0, 1, 2], [1, 2, 3]])
    shell = graph_shells(5, adjacency, torch.tensor([True, False, False, False, False]))
    assert shell.tolist() == [0, 1, 2, 3, 4]
    pr, rr = make_hierarchical_decode_ranks(torch.ones(5, dtype=torch.bool),
                                            torch.ones(2, dtype=torch.bool), shell,
                                            torch.tensor([0, 4]), 9)
    assert max(int(pr[0]), int(rr[0])) < int(pr[1:4].min())


def test_graph_shells_report_their_physical_distance_distribution():
    coords = torch.tensor([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0],
                           [8.0, 0.0, 0.0]])
    shell = torch.tensor([0, 1, 2])
    distance = physical_distance_to_interface(
        coords, torch.tensor([True, False, False]))
    assert distance.tolist() == [0.0, 3.0, 8.0]
    stats = shell_distance_statistics(shell, distance)
    assert [row["count"] for row in stats] == [1, 1, 1]
    assert stats[2]["distance_mean"] == 8.0


def test_physical_distance_uses_atom_mask_not_zero_filled_missing_atoms():
    coords = torch.tensor([
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]],
    ])
    atom_mask = torch.tensor([[False, True], [False, True]])
    distance = physical_distance_to_interface(
        coords, torch.tensor([True, False]), atom_mask=atom_mask)
    assert torch.allclose(distance, torch.tensor([0.0, 3.0]))

