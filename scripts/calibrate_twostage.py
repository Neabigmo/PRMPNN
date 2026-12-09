"""Calibrate independent Protein/RNA detector thresholds and correction scales.

Input is a JSONL export with one row per designed site.  This command never
opens Test and never changes the split or task plan.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from prmpnn_benchmark.calibration import calibrate_side


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in Path(args.input).read_text(encoding="utf-8").splitlines()
            if line.strip()]
    by_side = {side: [row for row in rows if row.get("side") == side]
               for side in ("protein", "rna")}
    report = {side: calibrate_side(values) for side, values in by_side.items()}
    report["test_accessed"] = False
    report["input"] = str(Path(args.input))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
