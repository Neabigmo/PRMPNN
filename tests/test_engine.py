from __future__ import annotations

from types import SimpleNamespace

import torch
from torch import nn

from prmpnn_benchmark.engine import (_interface_priority_weight,
                                     checkpoint_payload, train_step)
from prmpnn_benchmark.adapter import MLPBaseline, PairwiseDualPriorAdapter, SparseBidirectionalAdapter
from prmpnn_benchmark.geometry import build_safe_graph, FEATURE_DIM
from prmpnn_benchmark.v3 import PRMPNNv3Adapter
from training.train_prmpnn import (_make_plan, _optimizer_parameter_groups,
                                  _resolve_model_type)


class _ToyCausalPrior:
    def __init__(self, vocab: int, dim: int):
        self.vocab, self.dim = vocab, dim

    def forward_teacher_forced(self, context, tokens, visible, ranks,
                               design_mask=None):
        n = len(tokens)
        return SimpleNamespace(
            logits=torch.nn.functional.one_hot(tokens, self.vocab).float(),
            h_decode=torch.ones(n, self.dim),
            h_struct=torch.ones(n, self.dim))

    def start_rollout(self, context, tokens, visible, ranks, design_mask=None):
        return SimpleNamespace(context=context, tokens=tokens.clone(),
                               visible=visible.clone(), ranks=ranks,
                               design=design_mask)

    def advance_rollout(self, rollout, rank):
        return self.forward_teacher_forced(
            rollout.context, rollout.tokens, rollout.visible, rollout.ranks,
            design_mask=rollout.design)

    def commit_rollout(self, rollout, positions, tokens):
        rollout.tokens[positions] = tokens[positions]
        rollout.visible[positions] = True


def test_v3_config_selects_pairwise_v3_without_cli_override():
    assert _resolve_model_type({"model": {"name": "PRMPNN_v3"}}, None) == "pairwise_v3"
    assert _resolve_model_type(
        {"model": {"name": "PRMPNN_v3"}}, "mlp") == "mlp"


def test_interface_priority_weight_cannot_silently_disagree():
    assert _interface_priority_weight({"interface_priority_weight": 0.2,
                                       "losses": {"interface_priority": 0.2}}) == 0.2
    try:
        _interface_priority_weight({"interface_priority_weight": 0.2,
                                    "losses": {"interface_priority": 0.0}})
    except ValueError as exc:
        assert "ambiguous" in str(exc)
    else:
        raise AssertionError("mismatched interface weights must fail explicitly")


def test_checkpoint_selection_panel_is_always_joint_interface_first():
    rows = [{"complex_id": f"c{i}"} for i in range(8)]
    plan = _make_plan(rows, seed=7, count=4)
    assert len(plan) == 4
    assert {item["task_type"] for item in plan} == {"joint"}
    assert {item["partner_condition"] for item in plan} == {"partial_partner"}
    assert {item["decode_policy"] for item in plan} == {"interface_first"}


def test_train_step_updates_adapter_and_reports_both_sides(synthetic_complex) -> None:
    p, r = synthetic_complex
    pd = torch.ones(len(p["coords"]), dtype=torch.bool)
    rd = torch.ones(len(r["coords"]), dtype=torch.bool)
    graph = build_safe_graph(p, r, pd, rd)
    model = SparseBidirectionalAdapter(8, 8, graph.feature_dim, adapter_dim=16)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    torch.manual_seed(4)
    batch = {
        "protein_prior_logits": torch.randn(len(pd), 20), "rna_prior_logits": torch.randn(len(rd), 4),
        "protein_decode": torch.randn(len(pd), 8), "rna_decode": torch.randn(len(rd), 8),
        "protein_struct": torch.randn(len(pd), 8), "rna_struct": torch.randn(len(rd), 8),
        "protein_tokens": torch.arange(len(pd)) % 20, "rna_tokens": torch.arange(len(rd)) % 4,
        "protein_visible": ~pd, "rna_visible": ~rd, "graph": graph,
        "protein_rank": torch.arange(len(pd)), "rna_rank": torch.arange(len(rd)),
        "protein_target": torch.arange(len(pd)) % 20, "rna_target": torch.arange(len(rd)) % 4,
        "protein_design": pd, "rna_design": rd,
        "protein_interface": torch.tensor([True, False, True, False]),
        "rna_interface": torch.tensor([True, False, True]), "task_type":"joint",
    }
    result = train_step(model, optimizer, batch, gradient_clip_norm=1.0)
    assert result["loss_total"] > 0
    assert result["loss_protein"] > 0 and result["loss_rna"] > 0
    assert result["grad_norm_protein_direction"] > 0
    assert result["grad_norm_rna_direction"] > 0


def test_inactive_side_loss_is_null_not_nan(synthetic_complex) -> None:
    p, r = synthetic_complex
    pd = torch.zeros(len(p["coords"]), dtype=torch.bool)
    rd = torch.ones(len(r["coords"]), dtype=torch.bool)
    graph = build_safe_graph(p, r, pd, rd)
    model = SparseBidirectionalAdapter(8, 8, graph.feature_dim, adapter_dim=16)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batch = {
        "protein_prior_logits": torch.randn(len(pd), 20), "rna_prior_logits": torch.randn(len(rd), 4),
        "protein_decode": torch.randn(len(pd), 8), "rna_decode": torch.randn(len(rd), 8),
        "protein_struct": torch.randn(len(pd), 8), "rna_struct": torch.randn(len(rd), 8),
        "protein_tokens": torch.arange(len(pd)) % 20, "rna_tokens": torch.arange(len(rd)) % 4,
        "protein_visible": ~pd, "rna_visible": ~rd,
        "protein_rank": torch.arange(len(pd)), "rna_rank": torch.arange(len(rd)),
        "graph": graph, "protein_target": torch.arange(len(pd)) % 20,
        "rna_target": torch.arange(len(rd)) % 4, "protein_design": pd, "rna_design": rd,
        "protein_interface": torch.zeros(len(pd), dtype=torch.bool),
        "rna_interface": torch.tensor([True, False, True]), "task_type": "rna_only",
    }
    result = train_step(model, optimizer, batch, gradient_clip_norm=1.0)
    assert result["loss_protein"] is None
    assert result["loss_rna"] is not None
    assert result["loss_total"] > 0


def test_no_cross_edges_still_have_global_context_gradient(synthetic_complex) -> None:
    p, r = synthetic_complex
    pd = torch.ones(len(p["coords"]), dtype=torch.bool)
    rd = torch.ones(len(r["coords"]), dtype=torch.bool)
    graph = build_safe_graph(p, r, pd, rd, radius=0.1)
    assert graph.edge_index.numel() == 0
    model = SparseBidirectionalAdapter(8, 8, graph.feature_dim, adapter_dim=16)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batch = {
        "protein_prior_logits": torch.randn(len(pd), 20), "rna_prior_logits": torch.randn(len(rd), 4),
        "protein_decode": torch.randn(len(pd), 8), "rna_decode": torch.randn(len(rd), 8),
        "protein_struct": torch.randn(len(pd), 8), "rna_struct": torch.randn(len(rd), 8),
        "protein_tokens": torch.arange(len(pd)) % 20, "rna_tokens": torch.arange(len(rd)) % 4,
        "protein_visible": ~pd, "rna_visible": ~rd,
        "protein_rank": torch.arange(len(pd)), "rna_rank": torch.arange(len(rd)),
        "graph": graph, "protein_target": torch.arange(len(pd)) % 20,
        "rna_target": torch.arange(len(rd)) % 4, "protein_design": pd, "rna_design": rd,
        "protein_interface": torch.tensor([True, False, True, False]),
        "rna_interface": torch.tensor([True, False, True]), "task_type": "joint",
    }
    result = train_step(model, optimizer, batch, gradient_clip_norm=1.0)
    assert result["loss_total"] > 0
    assert result["grad_norm_total_before_clip"] > 0.0


def test_checkpoint_contains_reproducibility_contract() -> None:
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    payload = checkpoint_payload(model, optimizer, epoch=2, step=7,
                                 config={"a":1}, split_hash="split",
                                 prior_hashes={"protein":"p", "rna":"r"},
                                 best_validation={"score":1.2}, code_version="v")
    for key in ("model", "optimizer", "epoch", "step", "config", "split_hash",
                "prior_hashes", "best_validation", "code_version", "rng_state"):
        assert key in payload


def test_independent_side_optimizers_do_not_update_inactive_direction(synthetic_complex) -> None:
    p, r = synthetic_complex
    pd = torch.ones(len(p["coords"]), dtype=torch.bool)
    rd = torch.zeros(len(r["coords"]), dtype=torch.bool)
    graph = build_safe_graph(p, r, pd, rd)
    model = PRMPNNv3Adapter(8, 8, graph.feature_dim, hidden_dim=16, memory_dim=8)
    groups = model.trainable_parameter_groups()
    optimizers = {
        side: torch.optim.AdamW(values, lr=1e-3, weight_decay=1e-2)
        for side, values in groups.items()
    }
    before_protein = [value.detach().clone() for value in groups["protein"]]
    before_rna = [value.detach().clone() for value in groups["rna"]]
    batch = {
        "protein_prior_logits": torch.randn(len(pd), 20),
        "rna_prior_logits": torch.randn(len(rd), 4),
        "protein_decode": torch.randn(len(pd), 8), "rna_decode": torch.randn(len(rd), 8),
        "protein_struct": torch.randn(len(pd), 8), "rna_struct": torch.randn(len(rd), 8),
        "protein_tokens": torch.arange(len(pd)) % 20, "rna_tokens": torch.arange(len(rd)) % 4,
        "protein_visible": ~pd, "rna_visible": ~rd,
        "protein_rank": torch.arange(len(pd)), "rna_rank": torch.arange(len(rd)),
        "protein_target": torch.arange(len(pd)) % 20, "rna_target": torch.arange(len(rd)) % 4,
        "protein_design": pd, "rna_design": rd, "task_type": "protein_only",
        "protein_interface": torch.tensor([True, False, True, False]),
        "rna_interface": torch.zeros(len(rd), dtype=torch.bool),
        "protein_model_interface": torch.tensor([True, False, True, False]),
        "rna_model_interface": torch.zeros(len(rd), dtype=torch.bool),
        "graph": graph,
    }
    result = train_step(model, optimizers, batch, gradient_clip_norm=1.0,
                        loss_config={"objective": "prior_anchored_overall",
                                     "losses": {"protein_ce": 1.0, "rna_ce": 1.0}})
    assert result["loss_protein"] is not None and result["loss_rna"] is None
    assert any(not torch.equal(old, new) for old, new in zip(before_protein, groups["protein"]))
    assert all(torch.equal(old, new) for old, new in zip(before_rna, groups["rna"]))


def test_v3_train_step_uses_raw_edge_pair_objective(synthetic_complex) -> None:
    p, r = synthetic_complex
    pd = torch.ones(len(p["coords"]), dtype=torch.bool)
    # The RNA partner must actually be fixed/visible for a native pair
    # identity to be a legal supervised target.
    rd = torch.zeros(len(r["coords"]), dtype=torch.bool)
    graph = build_safe_graph(p, r, pd, rd)
    model = PRMPNNv3Adapter(8, 8, graph.feature_dim, hidden_dim=8, memory_dim=8)
    optimizers = {
        side: torch.optim.AdamW(values, lr=1e-3)
        for side, values in model.trainable_parameter_groups().items()
    }
    batch = {
        "protein_prior_logits": torch.randn(len(pd), 20),
        "rna_prior_logits": torch.randn(len(rd), 4),
        "protein_decode": torch.randn(len(pd), 8), "rna_decode": torch.randn(len(rd), 8),
        "protein_struct": torch.randn(len(pd), 8), "rna_struct": torch.randn(len(rd), 8),
        "protein_tokens": torch.arange(len(pd)) % 20, "rna_tokens": torch.arange(len(rd)) % 4,
        "protein_visible": ~pd, "rna_visible": ~rd,
        "protein_rank": torch.arange(len(pd)), "rna_rank": torch.arange(len(rd)),
        "protein_target": torch.arange(len(pd)) % 20, "rna_target": torch.arange(len(rd)) % 4,
        "protein_design": pd, "rna_design": rd,
        "protein_interface": torch.ones(len(pd), dtype=torch.bool),
        "rna_interface": torch.ones(len(rd), dtype=torch.bool),
        "protein_model_interface": torch.ones(len(pd), dtype=torch.bool),
            "rna_model_interface": torch.ones(len(rd), dtype=torch.bool),
            "pair_contact_mask": torch.ones(graph.edge_index.shape[1], dtype=torch.bool),
            "graph": graph, "task_type": "protein_only",
    }
    result = train_step(
        model, optimizers, batch, gradient_clip_norm=1.0,
        loss_config={"objective": "prior_anchored_overall",
                     "losses": {"protein_ce": 1.0, "rna_ce": 1.0,
                                 "raw_conditioned_pair": 0.25,
                                 "pair_repair_only": False,
                                 "interface_priority": 0.0},
                     "interface_priority_weight": 0.0,
                     "pair_loss_mode": "v3_raw_conditioned"})
    assert result["loss_pair_ce"] > 0
    assert result["pair_sites"] > 0


def test_train_step_supports_mlp_control(synthetic_complex) -> None:
    p, r = synthetic_complex
    pd = torch.ones(len(p["coords"]), dtype=torch.bool)
    rd = torch.ones(len(r["coords"]), dtype=torch.bool)
    graph = build_safe_graph(p, r, pd, rd)
    model = MLPBaseline(8, 8, adapter_dim=16)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batch = {
        "protein_prior_logits": torch.randn(len(pd), 20), "rna_prior_logits": torch.randn(len(rd), 4),
        "protein_decode": torch.randn(len(pd), 8), "rna_decode": torch.randn(len(rd), 8),
        "protein_struct": torch.randn(len(pd), 8), "rna_struct": torch.randn(len(rd), 8),
        "protein_tokens": torch.arange(len(pd)) % 20, "rna_tokens": torch.arange(len(rd)) % 4,
        "protein_visible": ~pd, "rna_visible": ~rd, "graph": graph,
        "protein_rank": torch.arange(len(pd)), "rna_rank": torch.arange(len(rd)),
        "protein_target": torch.arange(len(pd)) % 20, "rna_target": torch.arange(len(rd)) % 4,
        "protein_design": pd, "rna_design": rd,
        "protein_interface": torch.tensor([True, False, True, False]),
        "rna_interface": torch.tensor([True, False, True]), "task_type": "joint",
    }
    result = train_step(model, optimizer, batch, gradient_clip_norm=1.0)
    assert result["grad_norm_protein_direction"] > 0
    assert result["grad_norm_rna_direction"] > 0
    prior_history = train_step(model, optimizer, batch, gradient_clip_norm=1.0,
                               loss_config={"prior_history": True})
    assert prior_history["loss_total"] > 0


def test_pairwise_adapter_uses_contact_pair_loss(synthetic_complex) -> None:
    p, r = synthetic_complex
    pd = torch.ones(len(p["coords"]), dtype=torch.bool)
    rd = torch.ones(len(r["coords"]), dtype=torch.bool)
    graph = build_safe_graph(p, r, pd, rd)
    model = PairwiseDualPriorAdapter(8, 8, graph.feature_dim, adapter_dim=16,
                                     candidate_dim=4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batch = {
        "protein_prior_logits": torch.randn(len(pd), 20), "rna_prior_logits": torch.randn(len(rd), 4),
        "protein_decode": torch.randn(len(pd), 8), "rna_decode": torch.randn(len(rd), 8),
        "protein_struct": torch.randn(len(pd), 8), "rna_struct": torch.randn(len(rd), 8),
        "protein_tokens": torch.arange(len(pd)) % 20, "rna_tokens": torch.arange(len(rd)) % 4,
        "protein_visible": ~pd, "rna_visible": ~rd, "graph": graph,
        "protein_rank": torch.arange(len(pd)), "rna_rank": torch.arange(len(rd)),
        "protein_target": torch.arange(len(pd)) % 20, "rna_target": torch.arange(len(rd)) % 4,
        "protein_design": pd, "rna_design": rd,
        "protein_interface": torch.ones(len(pd), dtype=torch.bool),
        "rna_interface": torch.ones(len(rd), dtype=torch.bool), "task_type": "joint",
        "pair_contact_mask": torch.ones(graph.edge_index.shape[1], dtype=torch.bool),
    }
    result = train_step(model, optimizer, batch, gradient_clip_norm=1.0,
                        loss_config={"objective": "prior_anchored_overall",
                                     "pair_loss_weight": 0.5,
                                     "contact_loss_weight": 0.2})
    assert result["loss_pair_ce"] > 0
    assert result["loss_contact_ce"] > 0
    assert result["pair_sites"] == graph.edge_index.shape[1]
    assert result["grad_norm_total_before_clip"] > 0


def test_free_running_train_step_exposes_generated_history(synthetic_complex) -> None:
    p, r = synthetic_complex
    pd = torch.ones(len(p["coords"]), dtype=torch.bool)
    rd = torch.ones(len(r["coords"]), dtype=torch.bool)
    graph = build_safe_graph(p, r, pd, rd)

    model = MLPBaseline(8, 8, adapter_dim=16)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batch = {
        "protein_wrapper": _ToyCausalPrior(20, 8),
        "rna_wrapper": _ToyCausalPrior(4, 8),
        "protein_context": SimpleNamespace(), "rna_context": SimpleNamespace(),
        "protein_prior_visible": ~pd, "rna_prior_visible": ~rd,
        "protein_prior_logits": torch.zeros(len(pd), 20),
        "rna_prior_logits": torch.zeros(len(rd), 4),
        "protein_decode": torch.randn(len(pd), 8), "rna_decode": torch.randn(len(rd), 8),
        "protein_struct": torch.randn(len(pd), 8), "rna_struct": torch.randn(len(rd), 8),
        "protein_tokens": torch.arange(len(pd)) % 20, "rna_tokens": torch.arange(len(rd)) % 4,
        "protein_visible": ~pd, "rna_visible": ~rd, "graph": graph,
        "protein_rank": torch.tensor([0, 1, 2, 3]), "rna_rank": torch.tensor([0, 1, 2]),
        "protein_target": torch.arange(len(pd)) % 20, "rna_target": torch.arange(len(rd)) % 4,
        "protein_design": pd, "rna_design": rd, "task_type": "joint",
    }
    result = train_step(
        model, optimizer, batch, gradient_clip_norm=1.0,
        loss_config={"autoregressive_free_running": True})
    assert result["free_running_tokens"] == len(pd) + len(rd)
    assert result["loss_total"] > 0
    assert result["grad_norm_total_before_clip"] > 0


def test_hybrid_free_running_train_step_keeps_explicit_auxiliary_slot(synthetic_complex) -> None:
    p, r = synthetic_complex
    pd = torch.ones(len(p["coords"]), dtype=torch.bool)
    rd = torch.ones(len(r["coords"]), dtype=torch.bool)
    graph = build_safe_graph(p, r, pd, rd)

    model = MLPBaseline(8, 8, adapter_dim=16)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batch = {
        "protein_wrapper": _ToyCausalPrior(20, 8),
        "rna_wrapper": _ToyCausalPrior(4, 8),
        "protein_context": SimpleNamespace(), "rna_context": SimpleNamespace(),
        "protein_prior_visible": ~pd, "rna_prior_visible": ~rd,
        "protein_prior_logits": torch.zeros(len(pd), 20),
        "rna_prior_logits": torch.zeros(len(rd), 4),
        "protein_decode": torch.randn(len(pd), 8), "rna_decode": torch.randn(len(rd), 8),
        "protein_struct": torch.randn(len(pd), 8), "rna_struct": torch.randn(len(rd), 8),
        "protein_tokens": torch.arange(len(pd)) % 20, "rna_tokens": torch.arange(len(rd)) % 4,
        "protein_visible": ~pd, "rna_visible": ~rd, "graph": graph,
        "protein_rank": torch.tensor([0, 1, 2, 3]), "rna_rank": torch.tensor([0, 1, 2]),
        "protein_target": torch.arange(len(pd)) % 20, "rna_target": torch.arange(len(rd)) % 4,
        "protein_design": pd, "rna_design": rd, "task_type": "joint",
    }
    result = train_step(
        model, optimizer, batch, gradient_clip_norm=1.0,
        loss_config={"autoregressive_free_running": True,
                     "hybrid_autoregressive": True,
                     "pair_loss_weight": 0.0,
                     "contact_loss_weight": 0.0,
                     "interface_priority_weight": 0.0})
    assert result["free_running_tokens"] == len(pd) + len(rd)
    assert result["loss_hybrid_auxiliary"] == 0.0
    assert result["grad_norm_total_before_clip"] > 0


def test_adapter_free_running_train_step_uses_detached_history(synthetic_complex) -> None:
    p, r = synthetic_complex
    pd = torch.ones(len(p["coords"]), dtype=torch.bool)
    rd = torch.ones(len(r["coords"]), dtype=torch.bool)
    graph = build_safe_graph(p, r, pd, rd)
    model = MLPBaseline(8, 8, adapter_dim=16)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batch = {
        "protein_prior_visible": ~pd, "rna_prior_visible": ~rd,
        "protein_prior_logits": torch.randn(len(pd), 20), "rna_prior_logits": torch.randn(len(rd), 4),
        "protein_decode": torch.randn(len(pd), 8), "rna_decode": torch.randn(len(rd), 8),
        "protein_struct": torch.randn(len(pd), 8), "rna_struct": torch.randn(len(rd), 8),
        "protein_tokens": torch.arange(len(pd)) % 20, "rna_tokens": torch.arange(len(rd)) % 4,
        "protein_visible": ~pd, "rna_visible": ~rd, "graph": graph,
        "protein_rank": torch.tensor([0, 1, 2, 3]), "rna_rank": torch.tensor([0, 1, 2]),
        "protein_target": torch.arange(len(pd)) % 20, "rna_target": torch.arange(len(rd)) % 4,
        "protein_design": pd, "rna_design": rd, "task_type": "joint",
    }
    result = train_step(model, optimizer, batch, gradient_clip_norm=1.0,
                        loss_config={"adapter_free_running": True})
    assert result["adapter_free_running_tokens"] == len(pd) + len(rd)
    assert result["loss_total"] > 0
    assert result["grad_norm_total_before_clip"] > 0


def test_hybrid_adapter_free_running_reports_auxiliary_slot(synthetic_complex) -> None:
    p, r = synthetic_complex
    pd = torch.ones(len(p["coords"]), dtype=torch.bool)
    rd = torch.ones(len(r["coords"]), dtype=torch.bool)
    graph = build_safe_graph(p, r, pd, rd)
    model = MLPBaseline(8, 8, adapter_dim=16)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batch = {
        "protein_prior_visible": ~pd, "rna_prior_visible": ~rd,
        "protein_prior_logits": torch.zeros(len(pd), 20),
        "rna_prior_logits": torch.zeros(len(rd), 4),
        "protein_decode": torch.randn(len(pd), 8), "rna_decode": torch.randn(len(rd), 8),
        "protein_struct": torch.randn(len(pd), 8), "rna_struct": torch.randn(len(rd), 8),
        "protein_tokens": torch.arange(len(pd)) % 20, "rna_tokens": torch.arange(len(rd)) % 4,
        "protein_visible": ~pd, "rna_visible": ~rd, "graph": graph,
        "protein_rank": torch.tensor([0, 1, 2, 3]), "rna_rank": torch.tensor([0, 1, 2]),
        "protein_target": torch.arange(len(pd)) % 20, "rna_target": torch.arange(len(rd)) % 4,
        "protein_design": pd, "rna_design": rd, "task_type": "joint",
    }
    result = train_step(
        model, optimizer, batch, gradient_clip_norm=1.0,
        loss_config={"adapter_free_running": True,
                     "hybrid_autoregressive": True,
                     "pair_loss_weight": 0.0,
                     "contact_loss_weight": 0.0,
                     "interface_priority_weight": 0.0})
    assert result["adapter_free_running_tokens"] == len(pd) + len(rd)
    assert result["loss_hybrid_auxiliary"] == 0.0
    assert result["grad_norm_total_before_clip"] > 0


def test_rank_budget_is_screen_only_and_keeps_first_and_last():
    from prmpnn_benchmark.engine import _select_rank_budget
    assert _select_rank_budget([0, 1, 2, 3, 4], 3) == [0, 2, 4]
    assert _select_rank_budget([0, 1], 4) == [0, 1]


def test_optimizer_parameter_groups_warm_only_declared_heads():
    model = nn.Module()
    model.core = nn.Module()
    model.core.global_protein = nn.Linear(3, 2)
    model.other = nn.Linear(3, 2)
    groups = _optimizer_parameter_groups(model, 1e-4, 5.0)
    assert sorted(group["lr"] for group in groups) == [1e-4, 5e-4]
    fast_params = set(model.core.global_protein.parameters())
    grouped_fast = {parameter for group in groups if group["lr"] == 5e-4
                    for parameter in group["params"]}
    assert grouped_fast == fast_params
    assert sum(len(group["params"]) for group in groups) == len(list(model.parameters()))
