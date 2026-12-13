"""Summarize a completed validation or formal benchmark."""
import argparse
import json
from pathlib import Path


def render(result):
    lines = [f"# PRMPNN · {result['split'].capitalize()} benchmark", "",
             "| Condition | Region | Prior (%) | PRMPNN (%) | Gain (pp) | Cluster 95% CI (pp) | Complexes | Repairs | Regressions | McNemar p |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for condition, regions in result["summary"].items():
        for region, row in regions.items():
            lower, upper = row["ci95_pp"]
            name = condition.replace("|", "\\|")
            lines.append(f"| {name} | {region} | {100 * row['prior_recovery']:.2f} | {100 * row['model_recovery']:.2f} | {row['delta_pp']:+.3f} | [{lower:+.3f}, {upper:+.3f}] | "
                         f"{row['complexes']} | {row['repairs']} | {row['regressions']} | {row['seed1_mcnemar']:.3g} |")
    if not any("base_readout_4A" in rows for rows in result["summary"].values()):
        lines.extend(["", "The 4 Å base-readout metric requires separately supplied contact labels."])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = json.loads(args.input.read_text())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render(result), encoding="utf-8")


if __name__ == "__main__":
    main()
