"""Assemble the complete, version-free PRMPNN benchmark and mechanistic evaluation report."""
import json
from pathlib import Path


def verify_shared_rows(main, control, variant, policy):
    """A full-model control must be the paired benchmark prediction for its exact task.

    Comparison is by content fingerprint: identical scalar counts can arise from
    disjoint scored positions, so masks and predictions are compared by hash."""
    expected = {}
    for name, values in main.items():
        if name.startswith(f"interface_region|joint|{policy}/"):
            for (cid,seed),row in values.items():
                if seed==20261190:
                    expected[(cid,name.split("/")[-1],seed)] = row
    seen = set()
    for r in control["records"]:
        if not r["condition"].startswith(variant+"/") or r["region"]!="interface_5A":
            continue
        key = (r["complex_id"],r["condition"].split("/")[-1],r["seed"])
        fp_fields = ("mask_fp","prior_fp","model_fp")
        if key in seen or key not in expected:
            raise ValueError(f"Unmatched {variant} control at {key}")
        ref = expected[key]
        if any(k not in r or k not in ref for k in fp_fields):
            raise ValueError("Control rows lack scoring fingerprints; regenerate evaluation")
        if any(r[k]!=ref[k] for k in ("prior","model","delta_pp","sites","repairs","regressions")+fp_fields):
            raise ValueError(f"Unmatched {variant} control at {key}")
        from evaluation.metrics import validate_row_internals
        validate_row_internals(r)
        seen.add(key)
    if not expected or seen != set(expected):
        raise ValueError(f"Incomplete {variant} controls")


def verify_provenance(payload, name, sha256, expect_split="test"):
    """Every input to the formal report must originate from the sealed checkpoint.

    Files generated before provenance tracking was introduced simply lack the
    field and are rejected here, which forces regeneration under the current
    checkpoint instead of silently mixing model versions into one report. The
    declared measurement population is checked as well: a validation-split
    measurement must not serve as test-split evidence no matter which
    checkpoint produced it."""
    if payload.get("checkpoint_sha256") != sha256:
        raise ValueError(
            f"{name} does not carry checkpoint_sha256 matching the sealed checkpoint; "
            "regenerate it from the sealed model before reporting"
        )
    if payload.get("split") != expect_split:
        raise ValueError(
            f"{name} declares split {payload.get('split')!r}; the report requires {expect_split}"
        )


def cell(text) -> str:
    """Escape a dynamic table cell: condition names carry literal pipes which
    split columns in most Markdown renderers even inside backticks."""
    return str(text).replace("|", "\\|")


def render_summary_table(raw_ts: dict) -> list[str]:
    test_sum = raw_ts.get("summary", raw_ts)
    lines = [
        "| Condition | Region | Prior (%) | PRMPNN (%) | Gain (pp) | Cluster 95% CI (pp) | Complexes | Repairs | Regressions | Cluster sign p (Holm, 12 endpoints) |",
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
            pv = format(r["p_holm"], ".4g") if "p_holm" in r else "—"
            lines.append(
                f"| `{cell(cond)}` | `{region}` | {100*pr:.2f} | {100*md:.2f} | "
                f"**{r['delta_pp']:+.3f}** | [{lo:+.3f}, {hi:+.3f}] | {r['complexes']} | "
                f"{r['repairs']} | {r['regressions']} | {pv} |"
            )
    return lines


def main(root: Path):
    res = root / "results"
    load = lambda p: json.loads(p.read_text(encoding="utf-8"))

    seal = load(root / "weights/prmpnn/validation_seal.json")
    tsum = load(root / "weights/prmpnn/training_summary.json")
    test_sum = load(res / "benchmark/TEST_SUMMARY.json")
    from evaluation.reanalyse import main_statistics
    from evaluation.metrics import unique_predictions
    import csv
    with (root / "data/splits/component_manifest.csv").open() as stream:
        groups = {r["complex_id"]: r["component_id"] for r in csv.DictReader(stream) if r["split"]=="test"}
    if test_sum["split"]!="test" or seal["sha256"]!=tsum["checkpoint_sha256"]:
        raise ValueError("Wrong split or checkpoint metadata")
    sha = seal["sha256"]
    verify_provenance(test_sum, "TEST_SUMMARY", sha)
    hyb_payload = load(res / "experiments/alternating_hybrid.json")
    abl_payload = load(res / "experiments/ablation_study.json")
    itd = load(res / "experiments/iteration_dynamics.json")
    bio = load(res / "experiments/biophysics_localization.json")
    rob = load(res / "experiments/robustness_pareto_decoys.json")
    deff = load(res / "experiments/data_efficiency.json")
    af3_path = res / "experiments/af3_cofolding.json"
    af3 = load(af3_path) if af3_path.exists() else None
    cases = load(res / "experiments/case_studies.json")
    external = load(res / "baselines/external.json")
    for name, payload in (
        ("alternating_hybrid", hyb_payload), ("ablation_study", abl_payload),
        ("iteration_dynamics", itd), ("biophysics_localization", bio),
        ("robustness_pareto_decoys", rob), ("data_efficiency", deff),
        ("af3_cofolding", af3), ("case_studies", cases),
    ):
        if payload is None:
            continue
        verify_provenance(payload, name, sha)
    if external.get("benchmark_checkpoint_sha256") != sha:
        raise ValueError("External baselines were not aligned against the sealed checkpoint")
    test_sum, main_rows = main_statistics(unique_predictions(test_sum["records"]),groups)
    verify_shared_rows(main_rows, hyb_payload, "prmpnn", "alternating")
    verify_shared_rows(main_rows, abl_payload, "full_prmpnn", "joint_random")
    from evaluation.evaluate_baselines import verify_comparators
    from evaluation.metrics import summary
    actual_mode = verify_comparators(load(res / "benchmark/TEST_SUMMARY.json"),external.get("paired_records",{}))
    ext = {model:summary(records,groups) for model,records in external["paired_records"].items()}
    pairing_mode = external.get("pairing_verification")
    if pairing_mode is None:
        raise ValueError("Baseline comparison lacks a pairing-verification declaration; regenerate it")
    if pairing_mode != actual_mode:
        raise ValueError(
            f"Declared pairing evidence ({pairing_mode}) disagrees with the independently "
            f"verified level ({actual_mode}); the file's self-description cannot be trusted"
        )
    # Display tables are re-derived from the verified records themselves rather
    # than trusting payload summaries that could in principle disagree with them.
    abl = summary(abl_payload["records"], groups)
    hyb = summary(hyb_payload["records"], groups)

    opts = tsum.get("options", {})
    n_components = len(set(groups.values()))
    lines = [
        "# PRMPNN Final Evaluation & Mechanistic Report",
        "",
        f"- **Architecture**: PRMPNN asymmetric adapters (`rounds={opts.get('rounds')}`, `site_steps={opts.get('site_steps')}`, `damping={opts.get('damping')}`)",
        f"- **Trainable Parameters**: `{tsum['trainable_parameters']['total']:,}` (`{tsum['trainable_parameters']['protein']:,}` protein + `{tsum['trainable_parameters']['rna']:,}` RNA)",
        f"- **Input Policy**: Strict identity-neutral backbone coordinates (`N, CA, C, O, virtual CB*` & `12` RNA sugar–phosphate heavy atoms)",
        f"- **Checkpoint SHA-256**: `{seal['sha256']}` (selected on Val-205. Earlier models used the same Test-205)",
        "",
        f"## 1. Historical Test-205 benchmark ({n_components} manifest components)",
        "",
        "Complexes are weighted equally after averaging over orders. Counts pool actual predictions. "
        "Only interface joint-random uses three orders. Intervals are pointwise cluster bootstrap intervals.",
        "",
        *render_summary_table(test_sum),
        "",
        "## 2. External Baselines (`Train-1641` Retrained & Official Upstream Pretrained)",
        "",
    ]
    if pairing_mode == "scalar_legacy":
        lines.extend([
            "> **Pairing evidence level: scalar-only.** These comparisons were imported "
            "from archived scalar summaries. Population keys and scalar protocol consistency "
            "are verified, but per-position pairing with the benchmark cannot be proven for "
            "them; treat exact small-margin differences with caution.",
            "",
        ])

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
                lines.append(f"| `{cell(cname)}` | {r['delta_pp']:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {r['repairs']} | {r['regressions']} | {r['complexes']} |")
        lines.append("")

    lines.extend([
        "## 3. Nested data fractions and a control conditional on design masks and ranks",
        "",
        "Each fraction arm is an independently trained model with its own templates and "
        "calibration fitted on its own subset; the checkpoint reference carried by this "
        "file identifies the sealed benchmark the arms are aligned against, not a shared "
        "model. Predictions across arms are matched by content fingerprint.",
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
    abl_keys = sorted({k.rsplit("/", 1)[0] for k in abl.keys()})
    for vk in abl_keys:
        pr = abl[f"{vk}/protein"]["interface_5A"]
        rr = abl[f"{vk}/rna"]["interface_5A"]
        lines.append(
            f"| `{vk}` | {pr['delta_pp']:+.3f} | {rr['delta_pp']:+.3f} | "
            f"{pr['repairs']}/{pr['regressions']} | {rr['repairs']}/{rr['regressions']} |"
        )

    lines.extend([
        "",
        "## 4b. Alternating-Schedule Hybrid Comparison",
        "",
        "Full-model alternating rows are verified row-by-row against the paired benchmark predictions above.",
        "",
        "| Variant | Protein Gain (pp) | RNA Gain (pp) | Prot Rep/Reg | RNA Rep/Reg |",
        "|---|---:|---:|---:|---:|",
    ])
    hyb_keys = sorted({k.rsplit("/", 1)[0] for k in hyb.keys()})
    for vk in hyb_keys:
        prow = hyb.get(f"{vk}/protein", {}).get("interface_5A")
        rrow = hyb.get(f"{vk}/rna", {}).get("interface_5A")
        if prow is None:
            continue
        rna_delta = f"{rrow['delta_pp']:+.3f}" if rrow else "—"
        rna_rr = f"{rrow['repairs']}/{rrow['regressions']}" if rrow else "—"
        lines.append(
            f"| `{vk}` | {prow['delta_pp']:+.3f} | {rna_delta} | "
            f"{prow['repairs']}/{prow['regressions']} | {rna_rr} |"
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

    # Aggregate per-complex paired transitions at identical proxy pairs. Compatible-pair
    # totals alone cannot establish retention; only these four-way counts can.
    transitions = {}
    complexes_with_pairs = 0
    complexes_total = 0
    complexes_missing = 0
    for record in bio.get("records", []):
        complexes_total += 1
        pt = record.get("pair_transitions") or {}
        if not pt:
            complexes_missing += 1
            continue
        complexes_with_pairs += 1
        for title, counts in pt.items():
            acc = transitions.setdefault(title, {"retained": 0, "lost": 0, "gained": 0, "neither": 0})
            for k in acc:
                missing = [kk for kk in acc if kk not in counts]
                if missing:
                    raise ValueError(f"Pair-transition record missing classes {missing}; regenerate the analysis")
                acc[k] += counts.get(k, 0)
    if transitions:
        lines.extend([
            "",
            "### 6.2b Paired stem base-pair transitions at identical proxy pairs",
            "",
            f"Aggregated over `{complexes_with_pairs}` of `{complexes_total}` analysed complexes "
            f"with designed stem pairs (`{complexes_missing}` contribute no pairs and are excluded). "
            "`retained` = canonical before and after, `lost` = canonical only before, "
            "`gained` = canonical only after, `neither` = non-canonical in both.",
            "",
            "| Definition | Retained | Lost | Gained | Neither |",
            "|---|---:|---:|---:|---:|",
        ])
        for title in ("wc", "wc_or_wobble"):
            if title in transitions:
                t = transitions[title]
                lines.append(f"| `{title}` | {t['retained']} | {t['lost']} | {t['gained']} | {t['neither']} |")
    else:
        lines.append("")
        lines.append("_Paired stem base-pair transition records are absent from this input; regenerate the biophysical analysis to populate them._")

    cert = bio.get("attribution_certification") or {}
    if not cert:
        raise ValueError(
            "Biophysical input lacks attribution-certification accounting; regenerate it "
            "against the sealed benchmark so the attributed population is explicit"
        )
    excl = cert.get("exclusions", {})
    lines.extend([
        "",
        "### 6.3 Decision-time channel interventions on repaired sites",
        "",
        "At each repaired interface site the exact greedy trajectory is replayed and one "
        "channel group is masked at the causal decision moment (only earlier positions "
        "visible). Positive signed margin drops mean the group helped the native identity "
        "win; negative values mean it argued against the repair. A complex contributes "
        "only when its replayed sequence is bit-identical to the sealed benchmark's "
        "certified model fingerprint for the same task; complexes diverging internally "
        "or against the benchmark are excluded and counted here, not silently dropped.",
        "",
        f"**Certified complexes**: `{cert.get('certified_complexes')}`; "
        f"excluded for internal divergence: `{excl.get('internal_divergence', 0)}`, "
        f"for benchmark divergence: `{excl.get('benchmark_divergence', 0)}`.",
        "",
        "| Side | Channel group | Sites | Mean signed drop | Median signed drop | Fraction positive |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for side in ("protein", "rna"):
        for ch, d in bio["channel_attribution"][side].items():
            if d.get("n_sites"):
                lines.append(
                    f"| `{side}` | {cell(ch)} | {d['n_sites']} | {d['mean_signed_logit_drop']:+.3f} | "
                    f"{d['median_signed_logit_drop']:+.3f} | {d['frac_positive']:.2f} |"
                )
            else:
                lines.append(f"| `{side}` | {cell(ch)} | 0 | — | — | — |")

    if af3 is None:
        lines.extend([
            "",
            "## 7. AlphaFold 3 Single-Sequence Co-Folding Validation — NOT EXECUTED",
            "",
            "**This validation was not executed in the current run.** AlphaFold 3 co-folding",
            "requires external structure-prediction inference (AF3 model weights and a separate",
            "folding pipeline) which was not available in the execution environment. No panel",
            "was folded and no co-folding metrics exist. This section is reported as absent",
            "rather than fabricated; the validation remains open for a future environment",
            "with AF3 access.",
            "",
        ])
    else:
        lines.extend([
            "",
            f"## 7. AlphaFold 3 Single-Sequence Co-Folding Validation (`{af3['n_complexes_evaluated']}` complexes; cluster independence not verified here)",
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
    pareto = rob.get("temperature_pareto_summary")
    if pareto:
        lines.extend([
            "",
            "**Sampling temperature Pareto** (mean interface accuracy / sequence diversity trade-off):",
            "",
            "| Temperature | Method | Prot Mean Acc (%) | Prot Diversity (%) | RNA Mean Acc (%) | RNA Diversity (%) |",
            "|---:|---|---:|---:|---:|---:|",
        ])
        for temp, methods in sorted(pareto.items(), key=lambda kv: float(kv[0])):
            for method in sorted(methods):
                d = methods[method]
                lines.append(
                    f"| `{temp}` | `{cell(method)}` | {d['protein']['mean_acc']:.2f} | {d['protein']['diversity']:.2f} | "
                    f"{d['rna']['mean_acc']:.2f} | {d['rna']['diversity']:.2f} |"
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

    cohort_path = res / "benchmark/EXTERNAL_SUMMARY.json"
    if cohort_path.exists():
        cohort = load(cohort_path)
        verify_provenance(cohort, "EXTERNAL_SUMMARY", sha, expect_split="external")
        lines.extend([
            "",
            "## 10. Prospective Temporal-Holdout Cohort",
            "",
            "Complexes released after the benchmark construction cutoff, never touched during "
            "model selection. Small cohort; intervals are wide by construction.",
            "",
        ])
        sens = cohort.get("complete_anchor_sensitivity")
        for label, block in (("full cohort", cohort.get("summary")), ("complete-anchor sensitivity", sens)):
            if not block:
                continue
            lines.append(f"**{label}**:")
            lines.append("")
            lines.append("| Condition | Region | Prior (%) | PRMPNN (%) | Gain (pp) | Cluster 95% CI (pp) | Complexes |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for cond in sorted(block):
                r = block[cond].get("interface_5A")
                if not r or not cond.startswith("interface_region|joint|joint_random"):
                    continue
                lo, hi = r["ci95_pp"]
                lines.append(
                    f"| `{cell(cond)}` | interface_5A | {100*r['prior_recovery']:.2f} | {100*r['model_recovery']:.2f} | "
                    f"**{r['delta_pp']:+.3f}** | [{lo:+.3f}, {hi:+.3f}] | {r['complexes']} |"
                )
            lines.append("")
    else:
        lines.extend([
            "",
            "## 10. Prospective Temporal-Holdout Cohort",
            "",
            "_Not yet evaluated. The cohort pipeline is prepared; results are added here once "
            "the sealed corrected model has been evaluated against it._",
        ])

    (res / "benchmark/FINAL_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Wrote clean FINAL_REPORT.md")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Render the final report from sealed, provenance-verified inputs.")
    parser.add_argument("root", type=Path, nargs="?", default=Path.cwd())
    main(parser.parse_args().root)
