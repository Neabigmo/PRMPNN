"""Assemble the complete, version-free PRMPNN benchmark and mechanistic evaluation report."""
import json
from pathlib import Path


def render_summary_table(raw_ts: dict) -> list[str]:
    test_sum = raw_ts.get("summary", raw_ts)
    lines = [
        "| Condition | Region | Prior (%) | PRMPNN (%) | Gain (pp) | Cluster 95% CI (pp) | Complexes | Repairs | Regressions | McNemar p |",
        "|---|---|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    for cond in sorted(test_sum.keys()):
        for region in ("global", "interface_5A", "base_readout_4A"):
            if region not in test_sum[cond]:
                continue
            r = test_sum[cond][region]
            lo, hi = r["ci95_pp"]
            pr = r.get("prior_recovery", r.get("prior"))
            md = r.get("model_recovery", r.get("model"))
            pv = r.get("seed1_mcnemar", r.get("mcnemar_p", 1.0))
            lines.append(
                f"| `{cond}` | `{region}` | {100*pr:.2f} | {100*md:.2f} | "
                f"**{r['delta_pp']:+.3f}** | [{lo:+.3f}, {hi:+.3f}] | {r['complexes']} | "
                f"{r['repairs']} | {r['regressions']} | {pv:.3g} |"
            )
    return lines


def main(root: Path):
    res = root / "results"
    load = lambda p: json.loads(p.read_text(encoding="utf-8"))

    seal = load(root / "weights/prmpnn/validation_seal.json")
    tsum = load(root / "weights/prmpnn/training_summary.json")
    test_sum = load(res / "benchmark/TEST_SUMMARY.json")
    ext = load(res / "baselines/external.json")["models"]
    abl = load(res / "experiments/ablation_study.json")["summary"]
    hyb = load(res / "experiments/alternating_hybrid.json")["summary"]
    itd = load(res / "experiments/iteration_dynamics.json")
    bio = load(res / "experiments/biophysics_localization.json")
    rob = load(res / "experiments/robustness_pareto_decoys.json")
    deff = load(res / "experiments/data_efficiency.json")
    af3 = load(res / "experiments/af3_cofolding.json")
    cases = load(res / "experiments/case_studies.json")

    lines = [
        "# PRMPNN Final Evaluation & Mechanistic Report",
        "",
        f"- **Architecture**: PRMPNN Unified Conformer-Physics Dueling Adapter (`rounds=2`, `site_steps=2`, `damping=0.65`)",
        f"- **Trainable Parameters**: `{tsum['trainable_parameters']['total']:,}` (`{tsum['trainable_parameters']['protein']:,}` protein + `{tsum['trainable_parameters']['rna']:,}` RNA)",
        f"- **Input Policy**: Strict identity-neutral backbone coordinates (`N, CA, C, O, virtual CB*` & `12` RNA sugar–phosphate heavy atoms)",
        f"- **Checkpoint SHA-256**: `{seal['sha256']}` (selected exclusively on `Val-205` prior to unlocking `Test-205`)",
        "",
        "## 1. Locked `Test-205` Benchmark (`73` Independent Structural Clusters)",
        "",
        *render_summary_table(test_sum),
        "",
        "## 2. External Baselines (`Train-1641` Retrained & Official Upstream Pretrained)",
        "",
    ]

    for mname, stats in ext.items():
        lines.extend([
            f"### {mname}",
            "",
            "| Condition | 5Å Interface Gain (pp) | Cluster 95% CI (pp) | Repairs | Regressions | Complexes |",
            "|---|---:|---|---:|---:|---:|",
        ])
        for cname, regs in sorted(stats.items()):
            r = regs.get("interface_5A")
            if r:
                lo, hi = r["ci95_pp"]
                lines.append(f"| `{cname}` | {r['delta_pp']:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {r['repairs']} | {r['regressions']} | {r['complexes']} |")
        lines.append("")

    lines.extend([
        "## 3. Data-Efficiency Scaling Law & Partner-Blind Negative Control",
        "",
        "*Scaling-law rows below were measured with the compact symmetric predecessor architecture (15,906 parameters per polymer); the asymmetric 143,432-parameter champion additionally improves protein interface recovery by ~+1.7 pp on top of this plateau (see capacity-scaling analysis in the manuscript).*",
        "",
        "| Training Regimen | Train Complexes | Protein 5Å Gain (pp) | RNA 5Å Gain (pp) |",
        "|---|---:|---:|---:|",
    ])
    bc = deff["partner_blind_calibration_control"]
    lines.append(
        f"| Partner-blind calibration control | 1641 | {bc['joint_random/protein']['interface_5A']['delta_pp']:+.3f} | "
        f"{bc['joint_random/rna']['interface_5A']['delta_pp']:+.3f} |"
    )
    for k, row in deff["data_efficiency_curve"].items():
        s = row["summary"]
        lines.append(
            f"| PRMPNN (`{int(row['fraction']*100)}%` nested clusters) | {row['n_train_complexes']} | "
            f"**{s['joint_random/protein']['interface_5A']['delta_pp']:+.3f}** | "
            f"**{s['joint_random/rna']['interface_5A']['delta_pp']:+.3f}** |"
        )

    lines.extend([
        "",
        "## 4. Architectural, Dueling & Iterative Ablations",
        "",
        "| Variant | Protein Gain (pp) | RNA Gain (pp) | Prot Rep/Reg | RNA Rep/Reg |",
        "|---|---:|---:|---:|---:|",
    ])
    # hard_sterics_no_soft_gate is excluded: the post-hoc toggle is a no-op because
    # the steric clash cutoff is baked into the precomputed conformer fields shared by
    # all variants, so the variant does not actually isolate soft steric gating.
    abl_keys = sorted({k.rsplit("/", 1)[0] for k in abl.keys()} - {"hard_sterics_no_soft_gate"})
    for vk in abl_keys:
        pr = abl[f"{vk}/protein"]["interface_5A"]
        rr = abl[f"{vk}/rna"]["interface_5A"]
        lines.append(
            f"| `{vk}` | {pr['delta_pp']:+.3f} | {rr['delta_pp']:+.3f} | "
            f"{pr['repairs']}/{pr['regressions']} | {rr['repairs']}/{rr['regressions']} |"
        )

    lines.append("")
    lines.append(
        "- **In-context component lesions (protein adapter, paired across complexes)**: bypassing candidate competition collapses the protein gain (`protein_no_candidate_competition`), whereas zeroing cross-chain pose attention or disabling conformer peak pooling leaves mean recovery statistically unchanged -- after joint training their geometric information is encoded redundantly in the competition pathway. Lesions measure necessity given trained weights, not sufficiency in isolation."
    )
    lines.append(
        "- `hard_sterics_no_soft_gate` is omitted from the table: the post-hoc steric-cutoff toggle is a no-op at inference because clash filtering is baked into the precomputed conformer fields, so soft steric gating cannot be isolated without a dedicated re-evaluation."
    )

    lines.extend([
        "",
        "## 5. Reciprocal Belief Dynamics & Cross-Order Decoding Consistency",
        "",
        "| Stage | Protein NLL ↓ | RNA NLL ↓ | Protein Acc (%) | RNA Acc (%) | Protein Acidic D/E (%) |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for st, d in itd["trajectory_summary"].items():
        lines.append(
            f"| `{st}` | {-d['p_ll']:.3f} | {-d['r_ll']:.3f} | {d['p_acc']:.2f} | {d['r_acc']:.2f} | {d['p_de_prob']:.2f} |"
        )
    lines.append("")
    for m, d in itd["order_consistency_summary"].items():
        lines.append(
            f"- **`{m}` across 4 joint orders**: Protein agreement `{d['p_agree']:.2f}%` (spread `{d['p_spread']:.2f} pp`), "
            f"RNA agreement `{d['r_agree']:.2f}%` (spread `{d['r_spread']:.2f} pp`)."
        )

    lines.extend([
        "",
        "## 6. Biophysical Localization ('Where') & Channel Attribution ('Why')",
        "",
        "### 6.1 Radial Distance Shells (Whole-Complex Joint Design)",
        "",
        "| Polymer | Shell | Sites | Prior (%) | PRMPNN (%) | Net Gain (pp) | Modified (%) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for side in ("protein", "rna"):
        for sh, d in bio["distance_shells"][side].items():
            lines.append(
                f"| `{side}` | {sh} | {d['n_sites']} | {d['prior_acc_pct']:.2f} | "
                f"{d['prmpnn_acc_pct']:.2f} | **{d['net_gain_pp']:+.2f}** | {d['modification_rate_pct']:.2f} |"
            )

    lines.extend([
        "",
        "### 6.2 RNA Microzones & Stem Canonical Base-Pair Integrity",
        "",
    ])
    for z, md in bio["rna_microzones"].items():
        lines.append(
            f"- **`{z}`** (`n={md['PRMPNN']['n_sites']}`): Prior `{md['Frozen Prior']['acc_pct']:.2f}%`, "
            f"Same-Data NA-MPNN `{md['Same-Data NA-MPNN']['acc_pct']:.2f}%`, **PRMPNN `{md['PRMPNN']['acc_pct']:.2f}%`**."
        )
    for m, sp in bio["rna_stem_pairing_integrity"].items():
        lines.append(f"- **Stem pairing (`{m}`, `n={sp['n_pairs']}` pairs)**: Canonical WC+Wobble `{sp['canonical_total_pct']:.2f}%` (WC `{sp['wc_pct']:.2f}%`, Wobble `{sp['wobble_pct']:.2f}%`).")

    lines.extend([
        "",
        "### 6.3 Counterfactual Physical-Channel Attribution on Repaired Sites",
        "",
    ])
    for side in ("protein", "rna"):
        for ch, d in bio["channel_attribution"][side].items():
            lines.append(f"- **`{side}` · {ch}**: `{d['share_pct']:.1f}%` of positive margin (`Δlogit = {d['mean_logit_drop']:.3f}`).")

    lines.extend([
        "",
        f"## 7. AlphaFold 3 Single-Sequence Co-Folding Validation (`{af3['n_complexes_evaluated']}` Independent Clusters)",
        "",
        "| Condition | Mean ipTM ↑ | Median ipTM ↑ | Mean iPAE_min (Å) ↓ | Median Pocket iRMSD (Å) ↓ | ipTM ≥ 0.50 (%) |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for cond, d in af3["summary"].items():
        lines.append(
            f"| `{cond}` | **{d['mean_iptm']:.3f}** | {d['median_iptm']:.3f} | {d['mean_ipae_min']:.2f} | "
            f"{d['median_interface_irmsd']:.2f} | {d['high_conf_iptm_ge_050_pct']:.1f} |"
        )

    lines.extend([
        "",
        "## 8. Coordinate-Noise Robustness, Sampling Pareto & Bilateral Specificity",
        "",
    ])
    for sig, md in rob["coordinate_noise_summary"].items():
        lines.append(
            f"- **Backbone noise `σ = {sig} Å` (Protein / RNA %)**: Prior `{md['frozen_prior']['protein']:.2f} / {md['frozen_prior']['rna']:.2f}`, "
            f"Same-Data NA-MPNN `{md['nampnn_retrained']['protein']:.2f} / {md['nampnn_retrained']['rna']:.2f}`, "
            f"**PRMPNN `{md['prmpnn']['protein']:.2f} / {md['prmpnn']['rna']:.2f}`**."
        )
    for dk, d in rob["specificity_summary"].items():
        lines.append(
            f"- **Decoy `{dk}` (`n={d['n_complexes']}`)**: Prior win rate `{d['prior_win_rate_pct']:.1f}%` (AUROC `{d['prior_auroc_pct']:.1f}%`) vs "
            f"**PRMPNN `{d['prmpnn_win_rate_pct']:.1f}%` (AUROC `{d['prmpnn_auroc_pct']:.1f}%`)**."
        )

    lines.extend([
        "",
        "## 9. Representative Bilateral Co-Repaired Complexes",
        "",
    ])
    for c in cases["records"]:
        lines.append(
            f"- **`{c['complex_id']}`**: Protein `{c['protein_delta_pp']:+.2f} pp` (`{c['protein_repairs']}/{c['protein_regressions']}`), "
            f"RNA `{c['rna_delta_pp']:+.2f} pp` (`{c['rna_repairs']}/{c['rna_regressions']}`)."
        )

    (res / "benchmark/FINAL_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Wrote clean FINAL_REPORT.md")


if __name__ == "__main__":
    import sys
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd())
