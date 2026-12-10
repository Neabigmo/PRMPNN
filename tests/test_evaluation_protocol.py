import torch

from evaluation.evaluate_prmpnn import _paired, _select_interface_sites
from scripts.report_refinement_val import summarize


def test_safe_geometry_selection_respects_interface_budget():
    candidates = torch.arange(6)
    safe = torch.tensor([False, True, True, False, True, True])
    selected = _select_interface_sites(
        candidates, count=2, priority_logits=torch.zeros(6),
        native_interface=safe, mode="safe_geometry")
    assert selected.tolist() == [1, 2]
    assert len(selected) == 2
    assert bool(safe[selected].all())


def test_predicted_selection_is_bounded_and_uses_no_native_label():
    candidates = torch.arange(5)
    priority = torch.tensor([0.1, 0.2, 5.0, 0.3, 0.4])
    selected = _select_interface_sites(
        candidates, count=2, priority_logits=priority,
        native_interface=torch.tensor([False, False, False, False, False]),
        mode="predicted")
    assert selected.tolist() == [2, 4]


def test_generated_recovery_uses_paired_complexes_not_token_weights():
    rows = [
        {"complex_id": "a", "side": "protein", "region": "overall",
         "model_recovery": 1.0, "prior_recovery": 0.0, "n_valid_tokens": 1},
        {"complex_id": "b", "side": "protein", "region": "overall",
         "model_recovery": 0.0, "prior_recovery": 1.0, "n_valid_tokens": 9},
    ]
    result = summarize(rows, draws=1000)[0]
    assert result["paired_delta_macro"] == 0.0
    assert result["paired_delta_micro"] == -0.8
    assert result["paired_bootstrap_95ci"] == [-1.0, 1.0]


def test_generated_recovery_rejects_duplicate_complex_rows():
    row = {"complex_id": "a", "side": "protein", "region": "overall",
           "model_recovery": 0.5, "prior_recovery": 0.5, "n_valid_tokens": 2}
    try:
        summarize([row, row])
    except ValueError as error:
        assert "duplicate complex" in str(error)
    else:
        raise AssertionError("duplicate complexes must not tighten the confidence interval")


def test_generated_recovery_resamples_split_components_together():
    rows = [
        {"complex_id": name, "side": "protein", "region": "overall",
         "model_recovery": model, "prior_recovery": prior,
         "n_valid_tokens": 1}
        for name, model, prior in (
            ("a", 1.0, 0.0), ("b", 1.0, 0.0), ("c", 0.0, 1.0))
    ]
    result = summarize(rows, draws=1000,
                       component_ids={"a": "group_a", "b": "group_a",
                                      "c": "group_c"})[0]
    assert result["n_resampling_components"] == 2
    assert result["bootstrap_unit"] == "cluster_disjoint_v1_component"
    assert result["paired_delta_macro"] == 1 / 3
    assert result["paired_bootstrap_95ci"] == [-1.0, 1.0]


def test_paired_evaluation_averages_seeds_per_complex_before_bootstrap():
    rows = []
    for complex_id, seed, model_value, prior_value in (
            ("a", 1, 0.6, 0.5),
            ("a", 2, 0.8, 0.5),
            ("b", 1, 0.2, 0.5),
            ("b", 2, 0.4, 0.5)):
        common = {"complex_id": complex_id, "evaluation_seed": seed,
                  "task_type": "joint", "mask_mode": "global",
                  "partner_condition": "partial_partner",
                  "decode_policy": "joint_random", "side": "protein",
                  "region": "overall", "metric": "sequence_recovery"}
        rows.append({**common, "run_id": "PRMPNN_greedy", "value": model_value})
        rows.append({**common, "run_id": "direct_dual_prior_greedy",
                     "value": prior_value})
    report = _paired(rows, "PRMPNN_greedy", "direct_dual_prior_greedy",
                     {"a": "cluster_a", "b": "cluster_b"})[0]
    assert report["n_complexes"] == 2
    assert report["n_paired_seed_rows"] == 4
    assert report["n_resampling_components"] == 2
    assert report["bootstrap_unit"] == "split_component"
    assert abs(report["mean_improvement"]) < 1e-10


def test_paired_evaluation_rejects_duplicate_seed_records():
    common = {"complex_id": "a", "evaluation_seed": 1,
              "task_type": "joint", "mask_mode": "global",
              "partner_condition": "partial_partner",
              "decode_policy": "joint_random", "side": "protein",
              "region": "overall", "metric": "sequence_recovery",
              "run_id": "PRMPNN_greedy", "value": 0.5}
    try:
        _paired([common, common], "PRMPNN_greedy", "direct_dual_prior_greedy")
    except ValueError as error:
        assert "duplicate paired metric" in str(error)
    else:
        raise AssertionError("duplicate seed rows must fail closed")
