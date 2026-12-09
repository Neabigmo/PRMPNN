from __future__ import annotations

from collections import defaultdict
import math
from typing import Iterable

import torch
import torch.nn.functional as F


def _ece(probabilities: torch.Tensor, target: torch.Tensor, bins: int = 15) -> float:
    confidence, prediction = probabilities.max(-1)
    correct = prediction.eq(target).float()
    value = confidence.new_tensor(0.0)
    boundaries = torch.linspace(0, 1, bins + 1, device=confidence.device)
    for i in range(bins):
        selected = (confidence > boundaries[i]) & (confidence <= boundaries[i + 1])
        if selected.any():
            value += selected.float().mean() * (confidence[selected].mean() - correct[selected].mean()).abs()
    return float(value)


def binary_gate_metrics(logits: torch.Tensor, target: torch.Tensor,
                        bins: int = 15,
                        threshold: float = 0.5) -> dict[str, float | None]:
    """Report gate quality independently from sequence recovery.

    ``target`` is the frozen-prior error label used by the repair-gate BCE.
    AUROC/AUPRC are computed without a sklearn dependency, with stable
    tie-aware ranks.  The metric is diagnostic and does not consume Test.
    """
    logits, target = logits.detach().float().flatten(), target.detach().bool().flatten()
    if logits.numel() != target.numel():
        raise ValueError("gate logits/target size mismatch")
    if not logits.numel():
        return {"auroc": None, "auprc": None,
                "brier": None, "ece": None, "n": 0.0,
                "positive_rate": None}
    probability = torch.sigmoid(logits)
    y = target.to(probability.dtype)
    positives, negatives = int(target.sum()), int((~target).sum())
    if positives and negatives:
        order = torch.argsort(probability, descending=False, stable=True)
        sorted_prob = probability[order]
        sorted_target = y[order]
        ranks = torch.arange(1, len(sorted_prob) + 1, device=logits.device,
                             dtype=probability.dtype)
        # Midranks for ties; operate on tie runs rather than pairwise loops so
        # an initially constant gate remains cheap on a large Val panel.
        _, counts = torch.unique_consecutive(sorted_prob, return_counts=True)
        start = 0
        for count in counts.tolist():
            end = start + int(count)
            if count > 1:
                ranks[start:end] = (ranks[start] + ranks[end - 1]) / 2
            start = end
        positive_rank_sum = ranks[sorted_target.bool()].sum()
        auroc = float((positive_rank_sum - positives * (positives + 1) / 2)
                      / (positives * negatives))
        descending = torch.argsort(probability, descending=True, stable=True)
        yd = y[descending]
        tp = yd.cumsum(0)
        fp = (1.0 - yd).cumsum(0)
        precision = tp / (tp + fp).clamp_min(1.0)
        auprc = float((precision * yd).sum() / positives)
    else:
        # AUROC/AUPRC are undefined for a single-class validation sample.
        # Returning NaN here contaminates early-stop selection and can make an
        # invalid checkpoint look like a valid best model.  Keep calibration
        # metrics available, but make ranking metrics explicitly unavailable.
        auroc, auprc = None, None
    boundaries = torch.linspace(0, 1, bins + 1, device=probability.device)
    ece = probability.new_zeros(())
    for index in range(bins):
        selected = ((probability > boundaries[index]) &
                    (probability <= boundaries[index + 1]))
        if selected.any():
            ece = ece + selected.float().mean() * (
                probability[selected].mean() - y[selected].mean()).abs()
    decision = probability >= threshold
    predicted_positive = int(decision.sum())
    true_positive = int((decision & target).sum())
    recall = (float(true_positive) / positives if positives else None)
    false_positive_rate = (float((decision & ~target).sum()) / negatives
                           if negatives else None)
    precision = (float(true_positive) / predicted_positive
                 if predicted_positive else None)
    f1 = (2.0 * precision * recall / (precision + recall)
          if positives and precision is not None and recall is not None
          and (precision + recall) > 0.0 else (0.0 if positives else None))
    youden_j = (recall - false_positive_rate
                if recall is not None and false_positive_rate is not None
                else None)
    return {"auroc": auroc, "auprc": auprc,
            "brier": float((probability - y).square().mean()),
            "ece": float(ece), "n": float(len(logits)),
            "positive_rate": float(y.mean()),
            "decision_threshold": float(threshold),
            "predicted_positive_rate": float(decision.float().mean()),
            "precision": precision,
            "f1": (float(f1) if f1 is not None else None),
            "youden_j": youden_j,
            "prior_wrong_recall": recall,
            "prior_correct_false_positive_rate": false_positive_rate}


def evaluate_side(run_id: str, complex_id: str, side: str, logits: torch.Tensor,
                  target: torch.Tensor, design_mask: torch.Tensor, interface_mask: torch.Tensor,
                  shell: torch.Tensor | None = None,
                  **metadata) -> list[dict]:
    if side not in {"protein", "rna"}:
        raise ValueError("side must be protein or rna")
    if logits.shape[0] != len(target) or target.shape != design_mask.shape or target.shape != interface_mask.shape:
        raise ValueError("metric tensor shape mismatch")
    regions = {"overall": design_mask.bool(),
               "interface": design_mask.bool() & interface_mask.bool(),
               "non_interface": design_mask.bool() & ~interface_mask.bool()}
    if shell is not None:
        if shell.shape != target.shape:
            raise ValueError("shell tensor shape mismatch")
        for value, name in ((1, "shell_1"), (2, "shell_2"), (3, "shell_3")):
            regions[name] = design_mask.bool() & (shell == value)
        regions["distal"] = design_mask.bool() & (shell >= 4)
    rows: list[dict] = []
    for region, mask in regions.items():
        if not mask.any():
            continue
        selected_logits, selected_target = logits[mask].float(), target[mask].long()
        logp = F.log_softmax(selected_logits, -1)
        probs = logp.exp()
        nll = float(F.nll_loss(logp, selected_target))
        recovery = float((probs.argmax(-1) == selected_target).float().mean())
        onehot = F.one_hot(selected_target, num_classes=logits.shape[-1]).float()
        values = {"nll": nll, "ppl": math.exp(nll), "recovery": recovery,
                  "brier": float(((probs - onehot) ** 2).sum(-1).mean()),
                  "ece": _ece(probs, selected_target)}
        for metric, value in values.items():
            rows.append({"run_id": run_id, "complex_id": complex_id, "side": side,
                         "region": region, "metric": metric, "value": value,
                         "n_valid_tokens": int(mask.sum()), **metadata})
    return rows


def summarize_complex_metrics(rows: Iterable[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    excluded = {"complex_id", "value", "n_valid_tokens"}
    rows = list(rows)
    if not rows:
        return []
    keys = [k for k in rows[0] if k not in excluded]
    for row in rows:
        groups[tuple(row.get(k) for k in keys)].append(row)
    output = []
    for group, values in groups.items():
        weights = [int(v["n_valid_tokens"]) for v in values]
        record = dict(zip(keys, group))
        record.update({"n_complexes": len(values),
                       "macro_mean": sum(float(v["value"]) for v in values) / len(values),
                       "micro_mean": sum(float(v["value"]) * w for v, w in zip(values, weights)) / sum(weights),
                       "n_valid_tokens": sum(weights)})
        output.append(record)
    return output

