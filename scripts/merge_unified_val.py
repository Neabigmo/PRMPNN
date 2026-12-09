"""Merge separately scored Val artifacts only after exact-key reconciliation."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


KEYS = ("complex_id", "task_type", "mask_mode", "partner_condition",
        "decode_policy", "side", "region", "metric")


def _load(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("status") != "PASS" or data.get("split") != "val" or data.get("test_accessed"):
        raise RuntimeError(f"input is not an eligible Val artifact: {path}")
    return data


def _rows(data: dict, run_id: str) -> list[dict]:
    rows = [row for row in data.get("records", []) if row.get("run_id") == run_id]
    if not rows:
        raise RuntimeError(f"no {run_id!r} records in artifact")
    return rows


def _key(row: dict) -> tuple:
    return tuple(row.get(key) for key in KEYS)


def _compare(improved: list[dict], baseline: list[dict], improved_id: str,
             baseline_id: str) -> list[dict]:
    left = {_key(row): row for row in improved}
    right = {_key(row): row for row in baseline}
    if set(left) != set(right):
        missing = sorted(set(left) - set(right))[:3]
        extra = sorted(set(right) - set(left))[:3]
        raise RuntimeError(f"key mismatch {improved_id} vs {baseline_id}: "
                           f"missing={missing}, extra={extra}")
    grouped: dict[tuple, list[float]] = defaultdict(list)
    for key in sorted(left, key=str):
        row_l, row_r = left[key], right[key]
        value_l, value_r = float(row_l["value"]), float(row_r["value"])
        metric = key[-1]
        delta = value_r - value_l
        if metric in {"recovery", "sequence_recovery"}:
            delta = value_l - value_r
        grouped[key[1:]].append(delta)
    rng = np.random.default_rng(20261111)
    output = []
    for condition, values in sorted(grouped.items(), key=lambda item: str(item[0])):
        array = np.asarray(values, dtype=float)
        samples = rng.choice(array, size=(2000, len(array)), replace=True)
        low, high = np.percentile(samples.mean(axis=1), [2.5, 97.5])
        output.append({"improved_model": improved_id, "baseline_model": baseline_id,
                       "task_type": condition[0], "mask_mode": condition[1],
                       "partner_condition": condition[2], "decode_policy": condition[3],
                       "side": condition[4], "region": condition[5],
                       "metric": condition[6], "n_complexes": len(array),
                       "mean_improvement": float(array.mean()),
                       "bootstrap_95ci_low": float(low),
                       "bootstrap_95ci_high": float(high),
                       "fraction_positive": float((array > 0).mean())})
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prmpnn", required=True)
    parser.add_argument("--ligand", required=True)
    parser.add_argument("--na", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    paths = {name: Path(value) for name, value in {
        "prmpnn": args.prmpnn, "ligand": args.ligand, "na": args.na}.items()}
    paths = {name: path if path.is_absolute() else root / path for name, path in paths.items()}
    data = {name: _load(path) for name, path in paths.items()}
    prmpnn = _rows(data["prmpnn"], "PRMPNN")
    ligand = _rows(data["ligand"], "ligandmpnn_retrained_official")
    na = _rows(data["na"], "na_mpnn_retrained_official")
    p_keys = {_key(row) for row in prmpnn if row["side"] == "protein"}
    l_keys = {_key(row) for row in ligand}
    n_keys = {_key(row) for row in na}
    if p_keys != l_keys:
        raise RuntimeError("LigandMPNN does not cover exactly the PRMPNN protein Val plan")
    if {_key(row) for row in prmpnn} != n_keys:
        raise RuntimeError("NA-MPNN does not cover exactly the PRMPNN Val plan")
    # LigandMPNN receives full structural atoms but has no partner-sequence
    # input. Its known/partial-partner rows therefore have different
    # information semantics from PRMPNN and are coverage-audited only, not
    # admitted as fair paired comparisons.
    ligand_fair_prmpnn = [row for row in prmpnn
                          if row["side"] == "protein"
                          and row["task_type"] == "protein_only"
                          and row["partner_condition"] == "geometry_only"]
    ligand_fair = [row for row in ligand
                   if row["task_type"] == "protein_only"
                   and row["partner_condition"] == "geometry_only"]
    comparisons = []
    comparisons.extend(_compare(
        ligand_fair_prmpnn, ligand_fair,
        "PRMPNN", "ligandmpnn_retrained_official"))
    comparisons.extend(_compare(prmpnn, na, "PRMPNN", "na_mpnn_retrained_official"))
    output = root / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({
        "status": "PASS", "split": "val", "test_accessed": False,
        "source_artifacts": {name: str(path) for name, path in paths.items()},
        "n_prmpnn_records": len(prmpnn), "n_ligand_records": len(ligand),
        "n_na_records": len(na), "exact_key_reconciliation": {
            "protein_prmpnn_vs_ligand": True, "all_prmpnn_vs_na": True,
            "key_fields": list(KEYS)},
        "fair_comparison_scope": {
            "ligandmpnn_retrained_official": {
                "included": "protein_only + geometry_only",
                "excluded": "known_partner and joint/partial_partner",
                "reason": "official LigandMPNN does not consume partner sequence"},
            "na_mpnn_retrained_official": {
                "included": "all exact-key conditions",
                "reason": "adapter explicitly controls MAS partner masking and fixed causal order"}},
        "comparisons": comparisons,
        "input_semantics": {
            "prmpnn": data["prmpnn"].get("condition_semantics"),
            "ligand": data["ligand"].get("input_semantics"),
            "na": data["na"].get("input_semantics")},
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "protein_key_count": len(p_keys),
                      "all_key_count": len(n_keys), "comparisons": len(comparisons),
                      "output": str(output)}, indent=2))


if __name__ == "__main__":
    main()
