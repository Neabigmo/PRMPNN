from __future__ import annotations

import math
import torch

from prmpnn_benchmark.metrics import evaluate_side, summarize_complex_metrics


def test_evaluate_side_reports_each_graph_shell_and_distal():
    logits = torch.zeros(5, 4)
    target = torch.zeros(5, dtype=torch.long)
    rows = evaluate_side("run", "x", "rna", logits, target,
                         torch.ones(5, dtype=torch.bool),
                         torch.tensor([True, False, False, False, False]),
                         shell=torch.tensor([0, 1, 2, 3, 4]))
    regions = {row["region"] for row in rows}
    assert {"shell_1", "shell_2", "shell_3", "distal"} <= regions


def test_partner_conditions_share_the_same_evaluation_mask_seed() -> None:
    from evaluation.evaluate_prmpnn import _plan
    rows = [{"complex_id": "X", "payload_path": "unused", "split": "val"}]
    plan = _plan(rows, 17)
    indexed = {(row["task_type"], row["partner_condition"], row["mask_mode"]): row
               for row in plan}
    for task in ("protein_only", "rna_only"):
        for mode in ("global", "contiguous", "scattered"):
            geometry = indexed[(task, "geometry_only", mode)]
            known = indexed[(task, "known_partner", mode)]
            assert geometry["seed"] == known["seed"]


def test_side_metrics_are_numerically_correct() -> None:
    logits = torch.tensor([[5.0, 0.0], [0.0, 5.0], [2.0, 1.0]])
    target = torch.tensor([0, 1, 1])
    design = torch.tensor([True, True, True])
    interface = torch.tensor([True, False, True])
    rows = evaluate_side("run", "cx", "protein", logits, target, design, interface,
                         task_type="protein_only", mask_mode="global",
                         partner_condition="geometry_only", decode_policy="protein_first",
                         seed=0, candidate_count=1, temperature=1.0)
    keyed = {(r["region"], r["metric"]): r["value"] for r in rows}
    assert math.isclose(keyed[("overall", "recovery")], 2 / 3, rel_tol=1e-6)
    assert math.isclose(keyed[("overall", "ppl")], math.exp(keyed[("overall", "nll")]))
    assert 0 <= keyed[("overall", "brier")] <= 2
    assert 0 <= keyed[("overall", "ece")] <= 1
    assert ("interface", "nll") in keyed and ("non_interface", "nll") in keyed


def test_no_design_tokens_returns_no_metric_rows() -> None:
    rows = evaluate_side("r", "c", "rna", torch.zeros(2, 4), torch.zeros(2, dtype=torch.long),
                         torch.zeros(2, dtype=torch.bool), torch.zeros(2, dtype=torch.bool),
                         task_type="rna_only", mask_mode="global",
                         partner_condition="known_partner", decode_policy="rna_first",
                         seed=0, candidate_count=1, temperature=1.0)
    assert rows == []


def test_summary_uses_complex_macro_not_token_weighting() -> None:
    rows = [
        {"run_id":"r","complex_id":"a","task_type":"joint","mask_mode":"global",
         "partner_condition":"partial_partner","decode_policy":"joint_random","side":"rna",
         "region":"overall","metric":"recovery","value":1.0,"n_valid_tokens":1,"seed":0,
         "candidate_count":1,"temperature":1.0},
        {"run_id":"r","complex_id":"b","task_type":"joint","mask_mode":"global",
         "partner_condition":"partial_partner","decode_policy":"joint_random","side":"rna",
         "region":"overall","metric":"recovery","value":0.0,"n_valid_tokens":100,"seed":0,
         "candidate_count":1,"temperature":1.0},
    ]
    summary = summarize_complex_metrics(rows)
    assert summary[0]["macro_mean"] == 0.5
    assert summary[0]["micro_mean"] == 1 / 101

