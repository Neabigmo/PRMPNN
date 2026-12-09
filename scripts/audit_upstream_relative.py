"""Sanity-check official upstream scorers against the frozen prior records."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


KEYS = ("complex_id", "task_type", "mask_mode", "partner_condition",
        "decode_policy", "side", "region", "metric")


def _rows(path: Path, run_id: str) -> dict[tuple, float]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("status") != "PASS" or data.get("split") != "val" or data.get("test_accessed"):
        raise RuntimeError(f"ineligible artifact: {path}")
    rows = [row for row in data["records"] if row.get("run_id") == run_id]
    return {tuple(row.get(key) for key in KEYS): float(row["value"]) for row in rows}


def _paired(upstream: dict[tuple, float], reference: dict[tuple, float], side: str,
            metric: str) -> dict:
    left = {key: value for key, value in upstream.items()
            if key[5] == side and key[6] == "overall" and key[7] == metric}
    right = {key: value for key, value in reference.items()
             if key[5] == side and key[6] == "overall" and key[7] == metric}
    if set(left) != set(right):
        raise RuntimeError(f"key mismatch for {side}/{metric}: {len(left)} vs {len(right)}")
    deltas = [(right[key] - value) if metric == "nll" else (value - right[key])
              for key, value in left.items()]
    return {"side": side, "metric": metric, "n": len(deltas),
            "mean_upstream_improvement_vs_reference": sum(deltas) / len(deltas)}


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
    prior_protein = _rows(paths["prmpnn"], "proteinmpnn_official")
    prior_rna = _rows(paths["prmpnn"], "rna_only_mpnn_prior")
    ligand = _rows(paths["ligand"], "ligandmpnn_retrained_official")
    na = _rows(paths["na"], "na_mpnn_retrained_official")
    checks = []
    for side in ("protein",):
        for metric in ("nll", "recovery"):
            checks.append({"baseline": "ligandmpnn_retrained_official",
                           "reference": "proteinmpnn_official",
                           **_paired(ligand, prior_protein, side, metric)})
            checks.append({"baseline": "na_mpnn_retrained_official",
                           "reference": "proteinmpnn_official",
                           **_paired(na, prior_protein, side, metric)})
    for metric in ("nll", "recovery"):
        checks.append({"baseline": "na_mpnn_retrained_official",
                       "reference": "rna_only_mpnn_prior",
                       **_paired(na, prior_rna, "rna", metric)})
    output = root / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"status": "PASS", "split": "val",
                                  "test_accessed": False, "checks": checks}, indent=2) + "\n",
                         encoding="utf-8")
    print(json.dumps({"status": "PASS", "checks": checks, "output": str(output)}, indent=2))


if __name__ == "__main__":
    main()
