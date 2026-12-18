"""Homology-sensitivity re-evaluation for the corrected (sealed) pipeline.

Excludes test complexes flagged by direct sequence searches (results/audit/
sensitivity.json hit lists) and recomputes the headline joint-random interface
evaluation from the canonical sealed-benchmark records. Mirrors the protocol of
evaluation/reanalyse.py; writes results/audit/sensitivity_corrected.json.

Exclusion logic (population counts verified: protein n=161, rna n=162):
  protein: protein alignment hits UNION informative RNA-chain matches
  rna:     informative RNA-chain matches only
"""
import csv
import json
from pathlib import Path

from evaluation.metrics import summary

ROOT = Path(__file__).resolve().parents[1]


def main():
    ts = json.loads((ROOT / "results/benchmark/TEST_SUMMARY.json").read_text(encoding="utf-8"))
    sn = json.loads((ROOT / "results/audit/sensitivity.json").read_text(encoding="utf-8"))
    records = ts["records"]

    with open(ROOT / "data/splits/component_manifest.csv") as f:
        entries = list(csv.DictReader(f))
    components = {r["complex_id"]: r["component_id"] for r in entries}

    ph = set(sn["protein_hits"].keys())
    icm = set(sn["informative_chain_matches"])

    out = {}
    for polymer, excl_extra in (("protein", ph | icm), ("rna", icm)):
        cond = f"interface_region|joint|joint_random/{polymer}"
        rows = [r for r in records if r["condition"] == cond and r["region"] == "interface_5A"]
        pop = sorted({r["complex_id"] for r in rows})
        excluded = sorted(set(excl_extra) & set(pop))
        kept = [r for r in rows if r["complex_id"] not in set(excluded)]
        res = summary(kept, components)[cond]["interface_5A"]
        out[polymer] = {
            "condition": cond,
            "excluded_complexes": excluded,
            "n_excluded": len(excluded),
            "n_remaining": res["complexes"],
            "prior_recovery": res["prior_recovery"],
            "model_recovery": res["model_recovery"],
            "delta_pp": res["delta_pp"],
            "ci95_pp": res["ci95_pp"],
            "repairs": res["repairs"],
            "regressions": res["regressions"],
        }
        print(f"{polymer}: excl {len(excluded)} -> n={res['complexes']}  "
              f"delta {res['delta_pp']:+.2f} pp [{res['ci95_pp'][0]:+.2f},{res['ci95_pp'][1]:+.2f}]  "
              f"rep/reg {res['repairs']}/{res['regressions']}")

    payload = {
        "status": "corrected-pipeline homology sensitivity; sealed benchmark records; no new predictions",
        "reference_full_population": {"protein_delta_pp": 8.861, "rna_delta_pp": 1.511},
        **out,
    }
    dest = ROOT / "results/audit/sensitivity_corrected.json"
    dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("wrote", dest)


if __name__ == "__main__":
    main()
