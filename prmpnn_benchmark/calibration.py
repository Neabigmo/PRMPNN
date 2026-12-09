"""Val-only calibration for the two-stage intervention contract.

This module deliberately contains no trainable model.  It searches the
detector threshold and corrector scale separately for Protein and RNA on a
declared calibration subset, subject to a no-worse-NLL constraint, and
reports the result on the disjoint remainder.  Records are produced by the
optional evaluator calibration export and must contain no native side-chain
or base coordinates.
"""
from __future__ import annotations

import hashlib
from typing import Iterable

import numpy as np


def _partition(complex_id: str, fraction: float = 0.5) -> bool:
    value = int(hashlib.sha256(complex_id.encode()).hexdigest()[:8], 16) / 2**32
    return value < fraction


def _metrics(records: list[dict], threshold: float, scale: float,
             temperature: float) -> dict[str, float | int]:
    if not records:
        return {"n": 0, "recovery": float("nan"), "nll": float("nan"),
                "wrong_to_right": 0, "right_to_wrong": 0, "net_repair": 0}
    prior_nll = adapted_nll = 0.0
    prior_correct = adapted_correct = 0
    wrong_to_right = right_to_wrong = 0
    for row in records:
        prior = np.asarray(row["prior_logits"], dtype=np.float64)
        delta = np.asarray(row["candidate_delta"], dtype=np.float64)
        risk = float(row["risk_probability"])
        target = int(row["target"])
        gate = 1.0 / (1.0 + np.exp(-(risk - threshold) / temperature))
        adapted = prior + scale * gate * delta
        prior_logp = prior - np.logaddexp.reduce(prior)
        adapted_logp = adapted - np.logaddexp.reduce(adapted)
        prior_nll -= float(prior_logp[target])
        adapted_nll -= float(adapted_logp[target])
        p = int(np.argmax(prior)) == target
        a = int(np.argmax(adapted)) == target
        prior_correct += int(p)
        adapted_correct += int(a)
        wrong_to_right += int((not p) and a)
        right_to_wrong += int(p and (not a))
    n = len(records)
    return {"n": n, "recovery": adapted_correct / n,
            "nll": adapted_nll / n, "prior_nll": prior_nll / n,
            "prior_recovery": prior_correct / n,
            "wrong_to_right": wrong_to_right,
            "right_to_wrong": right_to_wrong,
            "net_repair": wrong_to_right - right_to_wrong}


def calibrate_side(records: Iterable[dict], thresholds: Iterable[float] | None = None,
                   scales: Iterable[float] | None = None,
                   temperature: float = 0.05,
                   nll_tolerance: float = 1e-6) -> dict:
    rows = list(records)
    calibration = [r for r in rows if _partition(str(r["complex_id"]))]
    evaluation = [r for r in rows if not _partition(str(r["complex_id"]))]
    thresholds = list(thresholds or np.linspace(0.05, 0.95, 19))
    scales = list(scales or np.linspace(0.0, 2.0, 21))
    candidates = []
    for threshold in thresholds:
        for scale in scales:
            result = _metrics(calibration, float(threshold), float(scale), temperature)
            if (result["nll"] <= result["prior_nll"] + nll_tolerance):
                candidates.append((int(result["net_repair"]),
                                   -float(result["nll"]), float(threshold),
                                   float(scale), result))
    if not candidates:
        raise RuntimeError("no calibration point satisfies the no-worse-NLL constraint")
    _, _, threshold, scale, calibration_result = max(candidates)
    return {"threshold": threshold, "scale": scale,
            "temperature": temperature,
            "calibration_complexes": sorted({str(r["complex_id"]) for r in calibration}),
            "evaluation_complexes": sorted({str(r["complex_id"]) for r in evaluation}),
            "calibration": calibration_result,
            "evaluation": _metrics(evaluation, threshold, scale, temperature),
            "nll_constraint": "adapted_nll <= prior_nll + tolerance",
            "nll_tolerance": nll_tolerance}
