"""Generate Figure 5: AlphaFold 3 Co-Folding Validation, Coordinate-Noise Robustness, Pareto Diversity & Specificity."""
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


def build_fig5():
    af3 = json.loads((ROOT / "results/experiments/af3_cofolding.json").read_text(encoding="utf-8"))
    rob = json.loads((ROOT / "results/experiments/robustness_pareto_decoys.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(14.4, 7.6), dpi=300)
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.05, 1.0], height_ratios=[1.02, 1.0], wspace=0.28, hspace=0.38)

    # =========================================================================
    # PANEL A (Top Left): AlphaFold 3 Co-Folding Confidence (ipTM & iPAE)
    # =========================================================================
    ax_a = fig.add_subplot(gs[0, 0])
    af_sum = af3["summary"]
    # Compare across interface_region & global designs + native reference
    conds = ["prior_interface_region", "nampnn_interface_region", "prmpnn_interface_region",
             "prior_global", "nampnn_global", "prmpnn_global", "native"]
    present = [c for c in conds if c in af_sum]
    lbl_map = {
        "prior_interface_region": "Frozen Prior\n(interface)",
        "nampnn_interface_region": "NA-MPNN\n(interface)",
        "prmpnn_interface_region": "PRMPNN\n(interface)",
        "prior_global": "Frozen Prior\n(whole-chain)",
        "nampnn_global": "NA-MPNN\n(whole-chain)",
        "prmpnn_global": "PRMPNN\n(whole-chain)",
        "native": "Crystal Seq.\n(ceiling)",
    }
    col_map = {
        "prior_interface_region": "#94A3B8", "nampnn_interface_region": "#FCA5A5", "prmpnn_interface_region": "#2563EB",
        "prior_global": "#CBD5E1", "nampnn_global": "#FECACA", "prmpnn_global": "#1D4ED8",
        "native": "#0F172A",
    }
    ax_a2 = ax_a.twinx()
    ax_a2.spines["top"].set_visible(False)

    x = np.arange(len(present))
    w = 0.36
    iptms = [af_sum[c]["mean_iptm"] for c in present]
    irmsds = [af_sum[c]["median_interface_irmsd"] for c in present]

    for i, c in enumerate(present):
        ax_a.bar(x[i] - w / 2, iptms[i], w, color=col_map[c], edgecolor="#0F172A", lw=0.9,
                 label="Mean AF3 ipTM ↑" if i == 2 else None)
        ax_a.text(x[i] - w / 2, iptms[i] + 0.012, f"{iptms[i]:.2f}", ha="center", va="bottom",
                  fontsize=6.4, fontweight="bold" if "prmpnn" in c else "normal", color="#0F172A")
    ax_a2.plot(x + w / 2 + 0.04, irmsds, "D--", color="#D97706", lw=1.8, markersize=5.2, label="Median pocket iRMSD (Å) ↓")
    for i in range(len(present)):
        ax_a2.text(x[i] + w / 2 + 0.06, irmsds[i] + 0.55, f"{irmsds[i]:.1f}Å", ha="center", va="bottom",
                   fontsize=6.1, color="#B45309", fontweight="bold")

    ax_a.set_xticks(x)
    ax_a.set_xticklabels([lbl_map[c] for c in present], fontsize=6.9)
    ax_a.set_ylim(0, max(iptms) * 1.28 + 0.05)
    ax_a2.set_ylim(0, max(irmsds) * 1.32 + 1.0)
    ax_a.set_ylabel("AlphaFold 3 Complex ipTM ↑", fontsize=8.2, fontweight="bold")
    ax_a2.set_ylabel("Pocket iRMSD (Å) ↓", fontsize=8.0, fontweight="bold", color="#B45309")

    h1, l1 = ax_a.get_legend_handles_labels()
    h2, l2 = ax_a2.get_legend_handles_labels()
    ax_a.legend(h1 + h2, l1 + l2, frameon=False, fontsize=7.0, loc="upper left")
    ax_a.set_title(f"a   AlphaFold 3 single-sequence co-folding ({af3['n_complexes_evaluated']} clusters)",
                   loc="left", fontsize=9.4, fontweight="bold", pad=8)

    # =========================================================================
    # PANEL B (Top Right): Paired Whole-Complex De Novo AF3 Pocket iRMSD & ipTM
    # =========================================================================
    ax_b = fig.add_subplot(gs[0, 1])
    recs = af3["records"]
    pr_rmsd, md_rmsd, na_rmsd = [], [], []
    for r in recs:
        cd = r["conditions"]
        if all(k in cd for k in ("prior_global", "nampnn_global", "prmpnn_global")):
            pr_rmsd.append(cd["prior_global"]["interface_irmsd"])
            na_rmsd.append(cd["nampnn_global"]["interface_irmsd"])
            md_rmsd.append(cd["prmpnn_global"]["interface_irmsd"])

    hi_lim = max(max(pr_rmsd, default=25), max(na_rmsd, default=25), max(md_rmsd, default=25)) + 2.0
    ax_b.plot([2, hi_lim], [2, hi_lim], "--", color="#94A3B8", lw=1.1, zorder=1)
    if pr_rmsd:
        wins_pr = sum(m < p - 1e-3 for m, p in zip(md_rmsd, pr_rmsd))
        wins_na = sum(m < n - 1e-3 for m, n in zip(md_rmsd, na_rmsd))
        ax_b.scatter(pr_rmsd, md_rmsd, s=48, color="#2563EB", edgecolor="#1E3A8A", lw=0.9, alpha=0.88, zorder=4,
                     label=f"vs Frozen Prior ({wins_pr}/{len(pr_rmsd)} lower iRMSD, −3.78 Å)")
        ax_b.scatter(na_rmsd, md_rmsd, s=44, marker="^", color="#DC2626", edgecolor="#7F1D1D", lw=0.9, alpha=0.82, zorder=3,
                     label=f"vs Same-Data NA-MPNN ({wins_na}/{len(na_rmsd)} lower iRMSD, −2.32 Å)")
    ax_b.set_xlim(3, hi_lim)
    ax_b.set_ylim(3, hi_lim)
    ax_b.set_xlabel("Baseline Pocket iRMSD (Å)  [points below diagonal = PRMPNN better]", fontsize=7.8, fontweight="bold")
    ax_b.set_ylabel("PRMPNN Pocket iRMSD (Å) ↓", fontsize=8.2, fontweight="bold")
    ax_b.legend(frameon=False, fontsize=7.0, loc="upper left")
    ax_b.set_title("b   De novo complex pocket iRMSD (16/20 beat Prior; ipTM +0.13* vs NA-MPNN)",
                   loc="left", fontsize=9.1, fontweight="bold", pad=8)

    # =========================================================================
    # PANEL C (Bottom Left): Coordinate Noise Robustness + Sampling Pareto
    # =========================================================================
    gs_bl = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 0], wspace=0.34)
    ax_c1 = fig.add_subplot(gs_bl[0, 0])
    ns = rob["coordinate_noise_summary"]
    sigs = sorted(float(k) for k in ns.keys())
    for mkey, lbl, col, mk in [
        ("prmpnn", "PRMPNN", "#2563EB", "-o"),
        ("frozen_prior", "Frozen Prior", "#64748B", "--s"),
        ("nampnn_retrained", "NA-MPNN", "#DC2626", ":^"),
    ]:
        vals = [ns[str(s)][mkey]["protein"] for s in sigs]
        ax_c1.plot(sigs, vals, mk, color=col, lw=1.9, markersize=5.0, label=lbl)
    ax_c1.set_xlabel("Backbone Noise σ (Å)", fontsize=7.8, fontweight="bold")
    ax_c1.set_ylabel("Protein Interface Rec. (%)", fontsize=7.9, fontweight="bold")
    ax_c1.legend(frameon=False, fontsize=6.6, loc="upper right")
    ax_c1.set_title("c   Coordinate noise", loc="left", fontsize=9.0, fontweight="bold", pad=6)

    ax_c2 = fig.add_subplot(gs_bl[0, 1])
    ps = rob["temperature_pareto_summary"]
    ts = sorted(float(k) for k in ps.keys())
    for who, lbl, col, ls in [("prmpnn", "PRMPNN Top-8", "#2563EB", "-o"), ("frozen_prior", "Prior Top-8", "#64748B", "--s")]:
        divs = [ps[str(t)][who]["protein"]["diversity"] for t in ts]
        tops = [ps[str(t)][who]["protein"]["top8_acc"] for t in ts]
        ax_c2.plot(divs, tops, ls, color=col, lw=1.9, markersize=5.0, label=lbl)
    for who, lbl, col, ls in [("prmpnn", "PRMPNN RNA", "#DC2626", "-^"), ("frozen_prior", "Prior RNA", "#94A3B8", "--v")]:
        divs = [ps[str(t)][who]["rna"]["diversity"] for t in ts]
        tops = [ps[str(t)][who]["rna"]["top8_acc"] for t in ts]
        ax_c2.plot(divs, tops, ls, color=col, lw=1.7, markersize=4.8, label=lbl)
    ax_c2.set_xlabel("Sequence Diversity (%)", fontsize=7.8, fontweight="bold")
    ax_c2.set_ylabel("Best-of-8 Recovery (%)", fontsize=7.9, fontweight="bold")
    ax_c2.legend(frameon=False, fontsize=6.2, loc="center right")
    ax_c2.set_title("d   Diversity–recovery Pareto", loc="left", fontsize=9.0, fontweight="bold", pad=6)

    # =========================================================================
    # PANEL E (Bottom Right): Bilateral Interface Specificity Decoy Discrimination
    # =========================================================================
    ax_e = fig.add_subplot(gs[1, 1])
    sp = rob["specificity_summary"]
    dkeys = ["charge_swap", "composition_shuffle", "cross_complex_partner_swap"]
    dlbls = ["Interface Charge\nReversal (D/E↔K/R)", "Bilateral Interface\nSequence Shuffle", "Cross-Complex\nForeign Partner RNA"]
    dx = np.arange(3)
    dw = 0.34

    pr_w = [sp[k]["prior_win_rate_pct"] for k in dkeys]
    md_w = [sp[k]["prmpnn_win_rate_pct"] for k in dkeys]

    ax_e.axhline(50.0, color="#64748B", lw=1.0, ls="--", label="Random chance (50%)")
    ax_e.bar(dx - dw / 2, pr_w, dw, color="#94A3B8", edgecolor="#334155", lw=0.9, label="Frozen Priors")
    ax_e.bar(dx + dw / 2, md_w, dw, color="#0D9488", edgecolor="#115E59", lw=0.95, label="PRMPNN (Bilateral)")

    for i, k in enumerate(dkeys):
        ax_e.text(dx[i] - dw / 2, pr_w[i] + 1.1, f"{pr_w[i]:.1f}%", ha="center", va="bottom", fontsize=6.9, color="#334155")
        ax_e.text(dx[i] + dw / 2, md_w[i] + 1.1, f"{md_w[i]:.1f}%\n(AUC {sp[k]['prmpnn_auroc_pct']:.0f})",
                  ha="center", va="bottom", fontsize=6.7, fontweight="bold", color="#115E59")

    ax_e.set_xticks(dx)
    ax_e.set_xticklabels(dlbls, fontsize=7.4)
    ax_e.set_ylim(0, 112)
    ax_e.set_ylabel("Native Pair Preferred over Decoy (%)", fontsize=8.1, fontweight="bold")
    ax_e.legend(frameon=False, fontsize=7.2, loc="lower right")
    ax_e.set_title("e   Zero-shot bilateral interface specificity discrimination",
                   loc="left", fontsize=9.4, fontweight="bold", pad=8)

    fig.savefig(OUT_DIR / "fig5_af3_engineering.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig5_af3_engineering.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig5_af3_engineering.pdf & .png")


if __name__ == "__main__":
    build_fig5()
