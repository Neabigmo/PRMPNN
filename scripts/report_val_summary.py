"""Print compact, non-fabricated summaries from a merged Val report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from collections import defaultdict


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    payload = json.loads(args.report.read_text(encoding="utf-8"))
    print({key: payload.get(key) for key in (
        "status", "split", "test_accessed", "n_complexes", "n_plan_entries",
        "n_valid_plan_entries", "n_skipped_plan_entries", "n_metric_records")})
    canonical = {
        "task_type": "joint", "mask_mode": "interface_block",
        "partner_condition": "partial_partner", "decode_policy": "interface_first",
        "region": "interface", "metric": "recovery",
    }
    print("canonical teacher_forced interface recovery")
    for baseline in ("proteinmpnn_official", "rna_only_mpnn_prior", "direct_dual_prior"):
        rows = [row for row in payload["paired_comparisons"]
                if row["baseline_model"] == baseline
                and all(row.get(key) == value for key, value in canonical.items())]
        print(baseline, rows)

    print("canonical teacher_forced overall recovery")
    for baseline in ("proteinmpnn_official", "rna_only_mpnn_prior", "direct_dual_prior"):
        for side in ("protein", "rna"):
            rows = [row for row in payload["paired_comparisons"]
                    if row["baseline_model"] == baseline and row["side"] == side
                    and row["task_type"] == "joint"
                    and row["mask_mode"] == "interface_block"
                    and row["partner_condition"] == "partial_partner"
                    and row["decode_policy"] == "interface_first"
                    and row["region"] == "overall" and row["metric"] == "recovery"]
            print(baseline, side, rows)

    # Protocol-average recovery is descriptive only: conditions reuse the
    # same complexes, so this is not advertised as an independent CI.
    grouped = defaultdict(lambda: [0, 0.0])
    for row in payload["paired_comparisons"]:
        if row["metric"] != "recovery" or row["region"] != "overall":
            continue
        key = (row["baseline_model"], row["side"])
        grouped[key][0] += row["n_complexes"]
        grouped[key][1] += row["n_complexes"] * row["mean_improvement"]
    print("descriptive protocol-average recovery improvement (overlapping conditions)")
    for key, (n, total) in sorted(grouped.items()):
        print(key, "n_condition_complex_pairs", n, "mean", total / n if n else None)


if __name__ == "__main__":
    main()
