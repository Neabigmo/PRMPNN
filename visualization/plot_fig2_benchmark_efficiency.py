"""Generate Figure 2: Test-205 12-Condition Forest Plot, Controlled Same-Data Baselines & Data-Efficiency Scaling Law."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "stixsans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def build_fig2():
    raw_ts = json.loads((ROOT / "results/benchmark/TEST_SUMMARY.json").read_text(encoding="utf-8"))
    test_sum = raw_ts.get("summary", raw_ts)
    ext = json.loads((ROOT / "results/baselines/external.json").read_text(encoding="utf-8"))["models"]
    hyb = json.loads((ROOT / "results/experiments/alternating_hybrid.json").read_text(encoding="utf-8"))["summary"]
    deff = json.loads((ROOT / "results/experiments/data_efficiency.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(14.2, 7.6), dpi=300)
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.22, 1.0], height_ratios=[1.0, 1.05], wspace=0.28, hspace=0.36)

    # =========================================================================
    # PANEL A (Left full height): 12-Condition Forest Plot on Test-205
    # =========================================================================
    ax_a = fig.add_subplot(gs[:, 0])
    cond_order = [
        ("interface_region|joint|joint_random/protein", "Interface · Joint (random)"),
        ("interface_region|joint|rna_first/protein", "Interface · Joint (RNA-first)"),
        ("interface_region|joint|alternating/protein", "Interface · Joint (alternating)"),
        ("interface_region|protein_only|protein_first/protein", "Interface · Protein-only"),
        ("global|protein_only|protein_first/protein", "Whole-chain · Protein-only"),
        ("global|joint|joint_random/protein", "Whole-chain · Joint (random)"),
        ("global|joint|joint_random/rna", "Whole-chain · Joint (random)"),
        ("interface_region|joint|joint_random/rna", "Interface · Joint (random)"),
        ("interface_region|joint|alternating/rna", "Interface · Joint (alternating)"),
        ("interface_region|joint|rna_first/rna", "Interface · Joint (RNA-first)"),
        ("interface_region|rna_only|rna_first/rna", "Interface · RNA-only"),
        ("global|rna_only|rna_first/rna", "Whole-chain · RNA-only"),
    ]

    # data-driven 4Å base-readout annotations on RNA rows (corrected pipeline:
    # values differ materially from the pre-correction release, incl. significance)
    def annot4(ckey):
        blk = test_sum[ckey].get("base_readout_4A") or test_sum[ckey].get("interface_4A")
        if not blk:
            return ""
        d4, lo4 = blk["delta_pp"], blk["ci95_pp"][0]
        star = "*" if lo4 > 0 else ""
        return f"  [{d4:+.2f}{star} 4Å]"
    cond_order = [(k, lbl + (annot4(k) if k.endswith("/rna") and "joint" in k or k.endswith("rna_first/rna") else ""))
                  for k, lbl in cond_order]
    ys = np.arange(len(cond_order))[::-1]
    ax_a.axvline(0, color="#64748B", lw=1.1, ls="--", zorder=1)
    ax_a.axhspan(5.5, 11.6, color="#EFF6FF", alpha=0.55, zorder=0)
    ax_a.axhspan(-0.6, 5.5, color="#FEF2F2", alpha=0.50, zorder=0)
    ax_a.axhline(5.5, color="#94A3B8", lw=0.9, ls=":")

    for y, (ckey, label) in zip(ys, cond_order):
        r = test_sum[ckey]["interface_5A"]
        d, lo, hi = r["delta_pp"], r["ci95_pp"][0], r["ci95_pp"][1]
        is_prot = ckey.endswith("/protein")
        sig = lo > 0
        col = ("#1D4ED8" if is_prot else "#B91C1C") if sig else "#94A3B8"
        ax_a.errorbar(
            d, y, xerr=[[d - lo], [hi - d]],
            fmt="o" if sig else "s", color=col, ecolor=col,
            elinewidth=1.8, capsize=3.5, markersize=6.2,
            markerfacecolor=col if sig else "#FFFFFF", markeredgewidth=1.6, zorder=4,
        )
        rep, reg = r["repairs"], r["regressions"]
        txt = f"{d:+.2f} pp  ({rep}/{reg})"
        ax_a.text(max(hi, d) + 0.25, y, txt, va="center", ha="left", fontsize=7.2,
                  color="#0F172A" if sig else "#475569", fontweight="bold" if sig else "normal")

    ax_a.set_yticks(ys)
    ax_a.set_yticklabels([lbl for _, lbl in cond_order], fontsize=7.9, color="#1E293B")
    ax_a.set_xlim(-1.4, 13.8)
    ax_a.set_ylim(-0.7, 11.7)
    ax_a.set_xlabel("5 Å Interface Recovery Gain over Frozen Prior (percentage points, 95% component CI)", fontsize=8.6, fontweight="bold")
    ax_a.text(13.5, 11.25, "PROTEIN (6/6 sig., Holm-adj.)", ha="right", va="center", fontsize=8.0, fontweight="bold", color="#1E40AF")
    ax_a.text(13.5, 5.05, "RNA (2/6 Holm-adj. sig. at 5Å)", ha="right", va="center", fontsize=8.0, fontweight="bold", color="#991B1B")
    ax_a.set_title("a   Test-205 retrospective benchmark across 12 task/order conditions (73 components)",
                   loc="left", fontsize=9.8, fontweight="bold", pad=8)

    # =========================================================================
    # PANEL B (Top Right): Controlled Same-Data Baseline Comparison
    # =========================================================================
    ax_b = fig.add_subplot(gs[0, 1])
    _pr = lambda d: d.get("prior_recovery", d.get("prior"))
    _md = lambda d: d.get("model_recovery", d.get("model"))
    p_prior = 100.0 * _pr(test_sum["interface_region|joint|joint_random/protein"]["interface_5A"])
    r_prior = 100.0 * _pr(test_sum["interface_region|joint|joint_random/rna"]["interface_5A"])
    p_prmpnn = 100.0 * _md(test_sum["interface_region|joint|joint_random/protein"]["interface_5A"])
    r_prmpnn = 100.0 * _md(test_sum["interface_region|joint|joint_random/rna"]["interface_5A"])

    na_same_key = "NA-MPNN_retrained" if "NA-MPNN_retrained" in ext else "na_mpnn_retrained_same_data"
    lig_same_key = "LigandMPNN_retrained" if "LigandMPNN_retrained" in ext else "ligandmpnn_retrained_same_data"
    na_off_key = "NA-MPNN_official" if "NA-MPNN_official" in ext else "na_mpnn_official_pretrained"

    p_na_same = p_prior + ext[na_same_key]["interface_region|joint|joint_random/protein"]["interface_5A"]["delta_pp"]
    r_na_same = r_prior + ext[na_same_key]["interface_region|joint|joint_random/rna"]["interface_5A"]["delta_pp"]
    p_lig_same = p_prior + ext[lig_same_key]["interface_region|joint|joint_random/protein"]["interface_5A"]["delta_pp"]
    p_hyb = 100.0 * _pr(test_sum["interface_region|joint|alternating/protein"]["interface_5A"]) + hyb["alternating_same_data/protein"]["interface_5A"]["delta_pp"]
    r_hyb = 100.0 * _pr(test_sum["interface_region|joint|alternating/rna"]["interface_5A"]) + hyb["alternating_same_data/rna"]["interface_5A"]["delta_pp"]
    r_na_off = r_prior + ext[na_off_key]["interface_region|joint|joint_random/rna"]["interface_5A"]["delta_pp"]

    models = ["Frozen\nPriors\n(0)", "NA-MPNN\nSame-Data\n(2.29M)", "LigandMPNN\nSame-Data\n(2.62M)",
              "Alternating\nHybrid\n(4.91M)", "PRMPNN\n(Ours)\n(143k)"]
    p_vals = [p_prior, p_na_same, p_lig_same, p_hyb, p_prmpnn]
    r_vals = [r_prior, r_na_same, np.nan, r_hyb, r_prmpnn]

    x = np.arange(len(models))
    w = 0.36
    for i in range(len(models)):
        is_ours = (i == 4)
        if not np.isnan(p_vals[i]):
            ax_b.bar(x[i] - w / 2, p_vals[i], w, color="#2563EB" if is_ours else "#93C5FD",
                     edgecolor="#1E3A8A", lw=1.05 if is_ours else 0.9)
            ax_b.text(x[i] - w / 2, p_vals[i] + 1.0, f"{p_vals[i]:.1f}", ha="center", va="bottom",
                      fontsize=7.0, fontweight="bold" if is_ours else "normal", color="#1E3A8A")
        if not np.isnan(r_vals[i]):
            ax_b.bar(x[i] + w / 2, r_vals[i], w, color="#DC2626" if is_ours else "#FCA5A5",
                     edgecolor="#7F1D1D", lw=1.05 if is_ours else 0.9)
            ax_b.text(x[i] + w / 2, r_vals[i] + 1.0, f"{r_vals[i]:.1f}", ha="center", va="bottom",
                      fontsize=7.0, fontweight="bold" if is_ours else "normal", color="#7F1D1D")

    ax_b.plot([], [], "s", color="#2563EB", label="Protein 5Å interface (%)")
    ax_b.plot([], [], "s", color="#DC2626", label="RNA 5Å interface (%)")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(models, fontsize=7.4)
    ax_b.set_ylim(20, 78)
    ax_b.set_ylabel("Interface Recovery (%)", fontsize=8.4, fontweight="bold")
    ax_b.legend(frameon=False, fontsize=7.5, loc="upper left", ncol=2)
    ax_b.set_title("b   Outperforming 2.3M–4.9M models on identical Train-1641 data",
                   loc="left", fontsize=9.5, fontweight="bold", pad=8)

    # =========================================================================
    # PANEL C (Bottom Right): Stacked Protein Plateau & Monotonic RNA Scaling
    # =========================================================================
    gs_c = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 1], height_ratios=[1.08, 1.0], hspace=0.16)
    ax_cp = fig.add_subplot(gs_c[0])
    ax_cr = fig.add_subplot(gs_c[1], sharex=ax_cp)

    curve = deff["data_efficiency_curve"]
    blind = deff["partner_blind_calibration_control"]
    xs = np.arange(4)
    keys_f = ["train_10pct", "train_25pct", "train_50pct", "train_100pct"]
    fracs = [10, 25, 50, 100]
    p_gains = np.array([curve[k]["summary"]["joint_random/protein"]["interface_5A"]["delta_pp"] for k in keys_f])
    p_los = np.array([curve[k]["summary"]["joint_random/protein"]["interface_5A"]["ci95_pp"][0] for k in keys_f])
    p_his = np.array([curve[k]["summary"]["joint_random/protein"]["interface_5A"]["ci95_pp"][1] for k in keys_f])
    r_gains = np.array([curve[k]["summary"]["joint_random/rna"]["interface_5A"]["delta_pp"] for k in keys_f])
    r_los = np.array([curve[k]["summary"]["joint_random/rna"]["interface_5A"]["ci95_pp"][0] for k in keys_f])
    r_his = np.array([curve[k]["summary"]["joint_random/rna"]["interface_5A"]["ci95_pp"][1] for k in keys_f])

    blind_p = blind["joint_random/protein"]["interface_5A"]["delta_pp"]
    blind_r = blind["joint_random/rna"]["interface_5A"]["delta_pp"]
    lig_100 = ext[lig_same_key]["interface_region|joint|joint_random/protein"]["interface_5A"]["delta_pp"]

    # Top track: Protein (10% beats full-data scratch models; saturates by 25%)
    ax_cp.axhline(0, color="#94A3B8", lw=0.9, ls="--", zorder=1)
    ax_cp.axhline(lig_100, color="#059669", lw=1.25, ls="-.", zorder=2,
                  label=f"LigandMPNN 100% data (+{lig_100:.2f} pp)")
    ax_cp.axhline(blind_p, color="#64748B", lw=1.1, ls=":", zorder=2,
                  label=f"Partner-blind 100% ({blind_p:+.2f} pp)")
    ax_cp.fill_between(xs, p_los, p_his, color="#BFDBFE", alpha=0.42, zorder=2)
    ax_cp.errorbar(xs, p_gains, yerr=[p_gains - p_los, p_his - p_gains],
                   fmt="-o", color="#1D4ED8", lw=2.0, capsize=3.2, markersize=5.6, zorder=4)
    for xi, pg, plo in zip(xs, p_gains, p_los):
        dx = 0.09 if xi < 3 else -0.09
        ha = "left" if xi < 3 else "right"
        ptag = f"{pg:+.2f}*" if plo > 0 else f"{pg:+.2f}"
        ax_cp.text(xi + dx, pg + 0.45, ptag, ha=ha, va="bottom",
                   fontsize=6.9, fontweight="bold", color="#1E3A8A",
                   bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.82))
    ax_cp.set_ylim(-0.8, 11.8)
    ax_cp.set_ylabel("Protein (pp)", fontsize=7.9, fontweight="bold", color="#1E3A8A")
    ax_cp.tick_params(axis="x", labelbottom=False)
    ax_cp.tick_params(axis="y", labelsize=7.2)
    ax_cp.legend(frameon=True, facecolor="white", framealpha=0.88, edgecolor="none",
                 fontsize=6.4, loc="lower right", ncol=1, handlelength=1.8)
    ax_cp.set_title("c   Sample efficiency: 10% data beats 100% scratch-trained baselines",
                    loc="left", fontsize=9.3, fontweight="bold", pad=7)

    # Bottom track: RNA scaling across nested fractions (stars data-driven by CI)
    ax_cr.axhline(0, color="#94A3B8", lw=0.9, ls="--", zorder=1)
    ax_cr.axhline(blind_r, color="#64748B", lw=1.1, ls=":", zorder=2,
                  label=f"Partner-blind 100% ({blind_r:+.2f} pp)")
    ax_cr.fill_between(xs, r_los, r_his, color="#FECACA", alpha=0.45, zorder=2)
    ax_cr.plot(xs, r_gains, "-", color="#DC2626", lw=2.0, zorder=3)
    for xi, rg, lo, hi in zip(xs, r_gains, r_los, r_his):
        sig = lo > 0
        ax_cr.errorbar([xi], [rg], yerr=[[rg - lo], [hi - rg]],
                       fmt="o" if sig else "s", color="#DC2626", ecolor="#DC2626",
                       elinewidth=1.6, capsize=3.2, markersize=5.4,
                       markerfacecolor="#DC2626" if sig else "#FFFFFF", markeredgewidth=1.5, zorder=4)
        tag = f"{rg:+.2f}*" if sig else f"{rg:+.2f}"
        dx = 0.09 if xi < 3 else -0.09
        ha = "left" if xi < 3 else "right"
        ax_cr.text(xi + dx, rg + 0.16, tag,
                   ha=ha, va="bottom", fontsize=6.9,
                   fontweight="bold" if sig else "normal", color="#991B1B",
                   bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.82))

    n_cnts = [curve[k]["n_train_complexes"] for k in keys_f]
    ax_cr.set_xticks(xs)
    ax_cr.set_xticklabels([f"{f}%\n({n:,})" for f, n in zip(fracs, n_cnts)], fontsize=7.5)
    ax_cr.set_xlim(-0.35, 3.35)
    ax_cr.set_ylim(-0.55, 3.15)
    ax_cr.set_ylabel("RNA (pp)", fontsize=7.9, fontweight="bold", color="#991B1B")
    ax_cr.set_xlabel("Nested Homology-Cluster Training Budget (% of Train-1641 complexes)", fontsize=8.2, fontweight="bold")
    ax_cr.tick_params(axis="y", labelsize=7.2)
    ax_cr.legend(frameon=True, facecolor="white", framealpha=0.88, edgecolor="none",
                 fontsize=6.4, loc="lower right", handlelength=1.8)

    fig.savefig(OUT_DIR / "fig2_benchmark_efficiency.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig2_benchmark_efficiency.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig2_benchmark_efficiency.pdf & .png")


if __name__ == "__main__":
    build_fig2()
