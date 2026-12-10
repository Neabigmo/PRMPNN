"""Build the comprehensive final Test-evaluation report for the frozen PRMPNN champion.

Reads the single-shot Test-205 dual-tier evals, the champion decision record,
the Val-205 evals of both candidates, and the training audit; emits
``FINAL_TEST_REPORT.md`` + ``FINAL_TEST_REPORT.json``.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


def mcnemar_p(b: float, c: float) -> float:
    n = b + c
    if n <= 0:
        return 1.0
    z = max(abs(b - c) - 1.0, 0.0) / math.sqrt(n)
    return math.erfc(z / math.sqrt(2.0))


def _load(path: Path) -> dict:
    return json.loads(path.read_text())


def _per_complex_rows(records: list[dict], cond_key: str, metric: str) -> dict[str, float]:
    """complex_id -> mean metric across seeds for one condition (key already filtered)."""
    by_cid: dict[str, list[float]] = defaultdict(list)
    for r in records:
        key = f"{r['mask_mode']}|{r['task']}|{r['decode_policy']}/{r['side']}"
        if key != cond_key:
            continue
        if metric.startswith("iface5A") and not r.get("has_iface5A"):
            continue
        if metric.startswith("base_readout4A") and not r.get("has_base_readout4A", False):
            continue
        by_cid[r["complex_id"]].append(float(r[metric]))
    return {k: float(np.mean(v)) for k, v in by_cid.items()}


def _seed1_mcnemar(records: list[dict], cond_key: str, seed: int = 20261190) -> tuple[float, int, int]:
    rep = reg = 0
    for r in records:
        key = f"{r['mask_mode']}|{r['task']}|{r['decode_policy']}/{r['side']}"
        if key != cond_key or int(r["seed"]) != seed:
            continue
        rep += int(r["iface5A_repairs"])
        reg += int(r["iface5A_regressions"])
    return mcnemar_p(rep, reg), rep, reg


def _frag_stratification(records: list[dict], cond_key: str, length_records: list[dict]) -> dict:
    """Short (n_design<=12 in global rna_only) vs long fragment iface5A macro deltas."""
    len_by_cid: dict[str, int] = {}
    for r in length_records:
        if r["mask_mode"] == "global" and r["task"] == "rna_only" and r["side"] == "rna":
            len_by_cid[r["complex_id"]] = int(r["n_design"])
    rows = _per_complex_rows(records, cond_key, "iface5A_delta_pp")
    missing = set(rows) - len_by_cid.keys()
    if missing:
        raise ValueError(f"RNA design length missing for {len(missing)} complexes in {cond_key}")
    short = [v for k, v in rows.items() if len_by_cid[k] <= 12]
    long_ = [v for k, v in rows.items() if len_by_cid[k] > 12]
    return {
        "short_L<=12": {"n": len(short), "macro_pp": round(float(np.mean(short)), 3) if short else None},
        "long_L>12": {"n": len(long_), "macro_pp": round(float(np.mean(long_)), 3) if long_ else None},
    }


def _cluster_breakdown(records: list[dict], cond_key: str) -> list[dict]:
    by_comp: dict[str, list[float]] = defaultdict(list)
    cid2comp = {}
    for r in records:
        key = f"{r['mask_mode']}|{r['task']}|{r['decode_policy']}/{r['side']}"
        if key != cond_key or not r.get("has_iface5A"):
            continue
        by_comp[r["component"]].append(float(r["iface5A_delta_pp"]))
        cid2comp[r["component"]] = r["component"]
    rows = [{"component": c, "macro_pp": round(float(np.mean(v)), 3)} for c, v in by_comp.items()]
    return sorted(rows, key=lambda x: -x["macro_pp"])


def _cond_table(summary: dict, records: list[dict], want: list[str]) -> list[dict]:
    out = []
    for cond in want:
        if cond not in summary:
            continue
        s = summary[cond]
        p1, r1, g1 = _seed1_mcnemar(records, cond)
        out.append({
            "condition": cond,
            "iface5A_pp": s["iface5A_macro_pp"],
            "iface5A_ci95": s["iface5A_ci95"],
            "iface5A_rep_reg": s["iface5A_rep_reg"],
            "iface5A_before_acc": s.get("iface5A_before_acc_macro"),
            "iface5A_after_acc": s.get("iface5A_after_acc_macro"),
            "global_pp": s["global_macro_pp"],
            "global_ci95": s["global_ci95"],
            "global_before_acc": s.get("global_before_acc_macro"),
            "global_after_acc": s.get("global_after_acc_macro"),
            "br4A_pp": s["base_readout4A_macro_pp"],
            "br4A_ci95": s["base_readout4A_ci95"],
            "br4A_rep_reg": s["base_readout4A_rep_reg"],
            "br4A_before_acc": s.get("base_readout4A_before_acc_macro"),
            "br4A_after_acc": s.get("base_readout4A_after_acc_macro"),
            "mcnemar_p_seed1": p1,
            "sig": bool(s["iface5A_ci95"][0] > 0),
        })
    return out


def _md_row(e: dict) -> str:
    star = " **sig**" if e["sig"] else ""
    return (
        f"| `{e['condition']}` | {e['iface5A_pp']:+.3f} [{e['iface5A_ci95'][0]:+.3f}, {e['iface5A_ci95'][1]:+.3f}]{star} "
        f"| {e['iface5A_rep_reg']} | {e.get('iface5A_before_acc', 0):.1f}% -> {e.get('iface5A_after_acc', 0):.1f}% "
        f"| {e['br4A_pp']:+.3f} [{e['br4A_ci95'][0]:+.3f}, {e['br4A_ci95'][1]:+.3f}] | {e['br4A_rep_reg']} "
        f"| {e['global_pp']:+.3f} | {e['mcnemar_p_seed1']:.2e} |"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-dir", default="results/final_test")
    parser.add_argument("--champion-json", default="results/final_test/champion_decision.json")
    parser.add_argument("--tag", default="final")
    parser.add_argument("--safe-only", action="store_true")
    parser.add_argument("--reproduction", action="store_true", help="Label an evaluation on a previously used held-out set")
    parser.add_argument("--output-md", default="results/final_test/FINAL_TEST_REPORT.md")
    parser.add_argument("--output-json", default="results/final_test/FINAL_TEST_REPORT.json")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    tdir = root / args.test_dir
    champion = _load(root / args.champion_json)

    files = {
        "tierA_iface": tdir / f"test205_{args.tag}_tierA_safe_interface_region_3seed.json",
        "tierA_global": tdir / f"test205_{args.tag}_tierA_safe_global.json",
        "tierB_iface": tdir / f"test205_{args.tag}_tierB_full_interface_region_3seed.json",
        "tierB_global": tdir / f"test205_{args.tag}_tierB_full_global.json",
    }
    if args.safe_only:
        files = {key: value for key, value in files.items() if key.startswith("tierA_")}
    data = {k: _load(v) for k, v in files.items()}
    for k, d in data.items():
        assert d["test_accessed"] is True, f"{k} missing honest test_accessed flag"
        assert d["checkpoint"] == champion["champion_checkpoint"], f"{k} checkpoint mismatch vs champion"

    IFACE_ORDER = [
        "interface_region|joint|alternating/protein",
        "interface_region|joint|alternating/rna",
        "interface_region|joint|rna_first/protein",
        "interface_region|joint|rna_first/rna",
        "interface_region|joint|joint_random/protein",
        "interface_region|joint|joint_random/rna",
        "interface_region|protein_only|protein_first/protein",
        "interface_region|rna_only|rna_first/rna",
    ]
    GLOBAL_ORDER = [
        "global|protein_only|protein_first/protein",
        "global|rna_only|rna_first/rna",
        "global|joint|joint_random/protein",
        "global|joint|joint_random/rna",
    ]

    tables = {}
    frags = {}
    clusters = {}
    for tier_key, tier_name in (("tierA", "Tier-A strict safe_only"), ("tierB", "Tier-B known_partner_full_context")):
        if f"{tier_key}_iface" not in data:
            continue
        di, dg = data[f"{tier_key}_iface"], data[f"{tier_key}_global"]
        rows = _cond_table(di["summary"], di["records"], IFACE_ORDER)
        rows += _cond_table(dg["summary"], dg["records"], GLOBAL_ORDER)
        tables[tier_key] = rows
        for cond in IFACE_ORDER + GLOBAL_ORDER:
            if cond.endswith("/rna"):
                frags[f"{tier_key}:{cond}"] = _frag_stratification(
                    di["records"] if cond.startswith("interface") else dg["records"],
                    cond,
                    dg["records"],
                )
        clusters[tier_key] = {
            cond: _cluster_breakdown(di["records"], cond) for cond in IFACE_ORDER if cond in di["summary"]
        }

    n_pos = {t: sum(1 for e in tables[t] if e["iface5A_pp"] > 0) for t in tables}
    n_tot = {t: len(tables[t]) for t in tables}
    n_sig = {t: sum(1 for e in tables[t] if e["sig"]) for t in tables}

    report = {
        "champion": champion,
        "test_accessed": True,
        "reproduction": args.reproduction,
        "protocol": "docs/FINAL_TEST_PREREGISTER_20261202.md",
        "tables": tables,
        "positive_counts": {t: f"{n_pos[t]}/{n_tot[t]}" for t in tables},
        "significant_counts": {t: f"{n_sig[t]}/{n_tot[t]}" for t in tables},
        "fragment_stratification": frags,
        "cluster_breakdown": clusters,
    }
    (root / args.output_json).parent.mkdir(parents=True, exist_ok=True)
    (root / args.output_json).write_text(json.dumps(report, indent=2))

    lines = []
    A = lines.append
    A("# PRMPNN Final Frozen Test-205 Evaluation Report")
    A("")
    A(f"- Champion: **{champion['winner']}** (`{champion['champion_checkpoint']}`, sha256 `{champion['champion_checkpoint_sha256'][:16]}...`)")
    A(f"- Selection rule: {champion['reason']}")
    if "v42_panel_score" not in champion:
        A("- Final architecture fixed before this run. Validation used the final checkpoint.")
    elif champion["v42_panel_score"] is None:
        A(f"- v4.1 panel score {champion['v41_panel_score']:+.3f}. v4.2 did not enter Val-205.")
    else:
        A(f"- v4.1 panel score {champion['v41_panel_score']:+.3f} vs v4.2 panel score {champion['v42_panel_score']:+.3f}")
    A(f"- Protocol: `docs/FINAL_TEST_PREREGISTER_20261202.md` (pre-registered before any Test access)")
    if args.reproduction:
        A("- Reproduction on the previously evaluated Test-205 partition using the new, validation-selected checkpoint.")
    else:
        A("- Test split evaluated exactly once with the frozen champion in this evaluation.")
    A("")
    for tier_key, tier_title in (
        ("tierA", "Tier-A strict `safe_only` (same-input fair comparison vs frozen priors)"),
        ("tierB", "Tier-B `known_partner_full_context` (fixed non-design partner heavy atoms)"),
    ):
        if tier_key not in tables:
            continue
        A(f"## {tier_title}")
        A("")
        A(f"Net-positive conditions: **{n_pos[tier_key]}/{n_tot[tier_key]}**, CI-significant: **{n_sig[tier_key]}/{n_tot[tier_key]}**")
        A("")
        A("| condition | iface5A dpp [CI95] | rep/reg | acc before->after | base-readout4A dpp [CI95] | br rep/reg | global dpp | p(seed1) |")
        A("|---|---|---|---|---|---|---|---|")
        for e in tables[tier_key]:
            A(_md_row(e))
        A("")
        A("### Fragment stratification (RNA design length)")
        A("")
        A("| condition | short L<=12 (n, macro pp) | long L>12 (n, macro pp) |")
        A("|---|---|---|")
        for k, v in sorted(frags.items()):
            if not k.startswith(tier_key):
                continue
            sh, lo = v["short_L<=12"], v["long_L>12"]
            sh_s = f"{sh['n']} complexes, {sh['macro_pp']:+.3f}" if sh["macro_pp"] is not None else "-"
            lo_s = f"{lo['n']} complexes, {lo['macro_pp']:+.3f}" if lo["macro_pp"] is not None else "-"
            A(f"| `{k.split(':', 1)[1]}` | {sh_s} | {lo_s} |")
        A("")
    A("## Methodological notes")
    A("")
    A("- Deltas are free-running sequence-recovery differences vs the paired direct frozen-prior baseline (identical inputs, masks, ranks, seeds).")
    A("- CIs are official split-component cluster bootstrap 95% intervals (2000 draws).")
    A("- p-values are paired McNemar normal approximations on the single pre-specified seed 20261190 only.")
    if args.reproduction:
        A("- Val-205 was evaluated before Test-205. Test-205 reuses the original partition; this report includes the strict safe_only condition.")
    else:
        A("- Val-205 was used during architecture iteration and model selection.")
    if not args.safe_only:
        A("- Tier-B uses fixed non-design partner heavy atoms (legal, richer input) and is reported separately from the strict same-input Tier-A benchmark.")
    (root / args.output_md).write_text("\n".join(lines) + "\n")
    print(json.dumps({"DONE_REPORT": args.output_md, "positive": report["positive_counts"], "significant": report["significant_counts"]}))


if __name__ == "__main__":
    main()
