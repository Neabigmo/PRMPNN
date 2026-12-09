#!/usr/bin/env python3
"""Build an evidence-oriented registry from PRMPNN evaluation JSON files.

The registry deliberately separates exploratory screens from confirmatory evidence.
It never promotes teacher-forced accuracy/NLL to a free-running generation claim.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def evidence_grade(path: Path, data: dict[str, Any]) -> tuple[str, str]:
    name = str(path).lower()
    n = int(data.get("n_complexes") or 0)
    if "_invalid" in name or data.get("test_accessed") is True:
        return "invalid", "invalidated path or Test access"
    if str(data.get("status", "pass")).lower() not in {
        "ok", "pass", "complete", "completed", "success"
    }:
        return "incomplete", f"status={data.get('status')}"
    if "oracle" in name:
        return "diagnostic", "oracle information; not deployable"
    if "smoke" in name or "count1" in name or n <= 1:
        return "smoke", "implementation smoke test"
    if "count2" in name or n <= 2:
        return "exploratory", "two-complex screen"
    if n < 20:
        return "screen", "small fixed Val screen; hypothesis generation only"
    return "candidate_confirmatory", "requires protocol/provenance review"


def sequence_rows(data: dict[str, Any]) -> list[dict[str, Any]]:
    rows = data.get("paired_comparisons")
    if not isinstance(rows, list):
        return []
    return [
        row for row in rows
        if isinstance(row, dict)
        and row.get("metric") == "sequence_recovery"
        and row.get("improved_model") == "PRMPNN_greedy"
        and row.get("baseline_model") == "direct_dual_prior_greedy"
    ]


def canonical_interface_pair(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    cells: dict[tuple[str, str, str, str], dict[str, dict[str, Any]]] = {}
    for row in rows:
        if row.get("region") != "interface" or row.get("side") not in {"protein", "rna"}:
            continue
        key = tuple(str(row.get(k, "")) for k in
                    ("task_type", "mask_mode", "partner_condition", "decode_policy"))
        cells.setdefault(key, {})[str(row["side"])] = row
    paired = []
    for key, sides in cells.items():
        if set(sides) != {"protein", "rna"}:
            continue
        p = float(sides["protein"].get("mean_improvement", 0.0))
        r = float(sides["rna"].get("mean_improvement", 0.0))
        paired.append({
            "task_type": key[0], "mask_mode": key[1],
            "partner_condition": key[2], "decode_policy": key[3],
            "protein_gain": p, "rna_gain": r, "worst_side_gain": min(p, r),
            "protein_ci": [sides["protein"].get("bootstrap_95ci_low"), sides["protein"].get("bootstrap_95ci_high")],
            "rna_ci": [sides["rna"].get("bootstrap_95ci_low"), sides["rna"].get("bootstrap_95ci_high")],
            "n_protein": sides["protein"].get("n_complexes"),
            "n_rna": sides["rna"].get("n_complexes"),
        })
    return max(paired, key=lambda x: x["worst_side_gain"], default=None)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-root", type=Path, default=Path("artifacts/eval"))
    parser.add_argument("--output-json", type=Path, default=Path("artifacts/audit/EXPERIMENT_REGISTRY.json"))
    parser.add_argument("--output-md", type=Path, default=Path("artifacts/audit/EXPERIMENT_REGISTRY.md"))
    args = parser.parse_args()

    entries: list[dict[str, Any]] = []
    for path in sorted(args.eval_root.rglob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            entries.append({"path": str(path), "grade": "unreadable"})
            continue
        if not isinstance(data, dict):
            continue
        grade, reason = evidence_grade(path, data)
        rows = sequence_rows(data)
        entries.append({
            "path": str(path), "grade": grade, "reason": reason,
            "status": data.get("status"), "split": data.get("split"),
            "test_accessed": data.get("test_accessed"),
            "n_complexes": data.get("n_complexes"),
            "n_sequence_recovery_comparisons": len(rows),
            "best_matched_two_sided_interface_cell": canonical_interface_pair(rows),
        })

    payload = {
        "claim_target": "PRMPNN free-running sequence recovery versus direct dual priors",
        "target_effect": {"protein": 0.10, "rna": 0.10, "unit": "absolute fraction"},
        "interpretation": "Exploratory screens cannot establish a significant +10 percentage-point effect.",
        "entries": entries,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = [
        "# PRMPNN experiment evidence registry", "",
        "Target: a real, matched-protocol, free-running sequence-recovery gain of +10 percentage points on both sides.", "",
        "Teacher-forced NLL/argmax, oracle inputs, smoke tests, and invalidated runs are not evidence for that claim.", "",
        "| Grade | File | N | Best matched interface gain (protein / RNA / worst) |", "|---|---|---:|---:|",
    ]
    for e in entries:
        cell = e.get("best_matched_two_sided_interface_cell")
        gain = "—" if not cell else f"{100*cell['protein_gain']:+.2f} / {100*cell['rna_gain']:+.2f} / {100*cell['worst_side_gain']:+.2f} pp"
        lines.append(f"| {e['grade']} | `{e['path']}` | {e.get('n_complexes') or '—'} | {gain} |")
    lines += ["", "## Reading rule", "", "Only a pre-specified, sufficiently sized Val evaluation with fixed split/task/mask/decode and free-running generation can nominate a checkpoint. Test remains locked until model selection is finished."]
    args.output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
