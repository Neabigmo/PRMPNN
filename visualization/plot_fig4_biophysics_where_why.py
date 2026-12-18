"""Generate Figure 4: Biophysical Localization ('Where Repairs Happen') & Attribution ('Why Repairs Happen')."""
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


def build_fig4():
    bio = json.loads((ROOT / "results/experiments/biophysics_localization.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(15.0, 8.8), dpi=300)
    gs = gridspec.GridSpec(2, 3, height_ratios=[1.0, 1.06], width_ratios=[1.02, 1.04, 1.10], wspace=0.42, hspace=0.42)

    # =========================================================================
    # PANEL A (Top Left): Distance Shells — Surgical Localization & Far Silence
    # =========================================================================
    ax_a = fig.add_subplot(gs[0, 0])
    sh_keys = ["<3.5 A (core contact)", "3.5-5.0 A (interface rim)", "5.0-7.5 A (proximal shell)", ">7.5 A (non-interface)"]
    sh_lbls = ["< 3.5 Å\n(core)", "3.5–5.0 Å\n(rim)", "5.0–7.5 Å\n(proximal)", "> 7.5 Å\n(non-iface)"]
    sx = np.arange(4)
    w = 0.34

    p_gain = [bio["distance_shells"]["protein"][k]["net_gain_pp"] for k in sh_keys]
    r_gain = [bio["distance_shells"]["rna"][k]["net_gain_pp"] for k in sh_keys]
    r_mod = [bio["distance_shells"]["rna"][k]["modification_rate_pct"] for k in sh_keys]

    ax_a2 = ax_a.twinx()
    ax_a2.spines["top"].set_visible(False)

    ax_a.axhline(0, color="#64748B", lw=0.9, ls="--")
    ax_a.bar(sx - w / 2, p_gain, w, color="#2563EB", edgecolor="#1E3A8A", lw=0.9, label="Protein net gain (pp)")
    ax_a.bar(sx + w / 2, r_gain, w, color="#DC2626", edgecolor="#7F1D1D", lw=0.9, label="RNA net gain (pp)")
    ax_a2.plot(sx, r_mod, "--o", color="#D97706", lw=1.9, markersize=5.5, label="RNA modified sites (%)")

    for i in range(4):
        ax_a.text(sx[i] - w / 2, max(r_gain[i], p_gain[i], 0) + 0.25 if i == 3 else max(p_gain[i], 0) + 0.25,
                  f"{p_gain[i]:+.1f}", ha="center", va="bottom", fontsize=6.6, color="#1E3A8A", fontweight="bold")
        ax_a2.text(sx[i] + 0.12, r_mod[i] + 0.45, f"{r_mod[i]:.1f}%", ha="left", va="bottom", fontsize=6.5, color="#B45309", fontweight="bold")

    ax_a.set_xticks(sx)
    ax_a.set_xticklabels(sh_lbls, fontsize=7.4)
    ax_a.set_ylabel("Net Recovery Gain (pp)", fontsize=8.1, fontweight="bold")
    ax_a2.set_ylabel("Sequence Modified (%)", fontsize=7.9, fontweight="bold", color="#B45309")
    ax_a.set_ylim(-1.0, max(p_gain) + 2.4)
    ax_a2.set_ylim(0, max(r_mod) * 1.45 + 1.2)

    h1, l1 = ax_a.get_legend_handles_labels()
    h2, l2 = ax_a2.get_legend_handles_labels()
    ax_a.legend(h1 + h2, l1 + l2, frameon=False, fontsize=6.6, loc="upper right")
    ax_a.set_title("a   Where: radial distance shells & non-interface silence",
                   loc="left", fontsize=9.1, fontweight="bold", pad=8)

    # =========================================================================
    # PANEL B (Top Middle): Protein 2D Groove Orientation x PO4 Field Map
    # =========================================================================
    ax_b = fig.add_subplot(gs[0, 1])
    grid_info = bio["protein_groove_2d_grid"]
    cells = grid_info["cells"]
    # Pool non-groove (away + side, cos <= 0.25) vs oblique (0.25..0.65) vs into-groove (>0.65) for >=200 sites/cell
    mat = np.zeros((3, 3))
    annot = [["" for _ in range(3)] for _ in range(3)]
    col_groups = [(0, 1), (2,), (3,)]
    for pi in range(3):
        for gi, c_idxs in enumerate(col_groups):
            n = sum(cells[pi][ci]["n"] for ci in c_idxs)
            rep = sum(cells[pi][ci]["rep"] for ci in c_idxs)
            reg = sum(cells[pi][ci]["reg"] for ci in c_idxs)
            dpp = 100.0 * (rep - reg) / max(n, 1)
            mat[pi, gi] = dpp
            annot[pi][gi] = f"{dpp:+.1f} pp\n(n={n})"

    im = ax_b.imshow(mat, cmap="YlOrRd", aspect="auto", origin="lower", vmin=0.0, vmax=max(12.0, float(mat.max())))
    for pi in range(3):
        for gi in range(3):
            val = mat[pi, gi]
            tc = "#FFFFFF" if val > 0.58 * mat.max() else "#0F172A"
            ax_b.text(gi, pi, annot[pi][gi], ha="center", va="center", fontsize=7.2,
                      fontweight="bold" if val > 4.0 else "normal", color=tc)

    ax_b.set_xticks(range(3))
    ax_b.set_xticklabels(["Non-groove\n(cos ≤ 0.25)", "Oblique\n(0.25..0.65)", "Into groove\n(cos > 0.65)"], fontsize=7.2)
    ax_b.set_yticks(range(3))
    ax_b.set_yticklabels(["Low PO4", "Med PO4", "Deep PO4\ngroove"], fontsize=7.3)
    ax_b.set_xlabel("Sidechain Launch Alignment  $\\cos\\angle(\\mathrm{C}_\\alpha{\\to}\\mathrm{C}_\\beta^*,\\, \\mathrm{RNA})$", fontsize=7.8, fontweight="bold")
    cb = fig.colorbar(im, ax=ax_b, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=6.8)
    cb.set_label("Net Gain (pp)", fontsize=7.2)
    ax_b.set_title("b   Where: Cβ* groove alignment × PO4 field",
                   loc="left", fontsize=8.8, fontweight="bold", pad=8)

    # =========================================================================
    # PANEL C (Top Right): RNA 3-Microzone Law & Canonical Stem Pair Integrity
    # =========================================================================
    ax_c = fig.add_subplot(gs[0, 2])
    mz = bio["rna_microzones"]
    sp = bio["rna_stem_pairing_integrity"]
    zones = ["ssRNA_base_hotspot_4A", "paired_dsRNA_stem", "phosphate_only_contact"]
    z_lbls = [
        f"4Å Base Hotspot\n(ssRNA, n={mz['ssRNA_base_hotspot_4A']['PRMPNN']['n_sites']})",
        f"Paired dsRNA\nStem (n={mz['paired_dsRNA_stem']['PRMPNN']['n_sites']})",
        f"PO4-Only Contact\n(n={mz['phosphate_only_contact']['PRMPNN']['n_sites']})",
        f"Stem WC+Wobble\nIntegrity (n={sp['PRMPNN']['n_pairs']}p)",
    ]
    zx = np.arange(4)
    w3 = 0.25
    pr_v = [mz[z]["Frozen Prior"]["acc_pct"] for z in zones] + [sp["Frozen Prior"]["canonical_total_pct"]]
    na_v = [mz[z]["Same-Data NA-MPNN"]["acc_pct"] for z in zones] + [sp["Same-Data NA-MPNN"]["canonical_total_pct"]]
    md_v = [mz[z]["PRMPNN"]["acc_pct"] for z in zones] + [sp["PRMPNN"]["canonical_total_pct"]]

    ax_c.bar(zx - w3, pr_v, w3, color="#94A3B8", edgecolor="#334155", lw=0.85, label="Frozen Prior")
    ax_c.bar(zx, na_v, w3, color="#FCA5A5", edgecolor="#991B1B", lw=0.85, label="Same-Data NA-MPNN")
    ax_c.bar(zx + w3, md_v, w3, color="#DC2626", edgecolor="#7F1D1D", lw=0.95, label="PRMPNN (Ours)")

    for i in range(4):
        diff = md_v[i] - pr_v[i]
        ax_c.text(zx[i] + w3, md_v[i] + 1.0, f"{md_v[i]:.1f}\n({diff:+.1f})", ha="center", va="bottom",
                  fontsize=6.2, fontweight="bold", color="#7F1D1D")

    ax_c.set_xticks(zx)
    ax_c.set_xticklabels(["4Å Base\nHotspot\n(n=590)", "Paired\ndsRNA Stem\n(n=701)", "PO4-Only\nContact\n(n=324)", "Stem Pair\nIntegrity\n(n=157p)"], fontsize=6.6)
    ax_c.set_ylim(25, 103)
    ax_c.set_ylabel("Recovery / Canonical Pair (%)", fontsize=8.0, fontweight="bold")
    ax_c.legend(frameon=False, fontsize=6.8, loc="lower right")
    ax_c.set_title("c   Where: RNA microzones & stem protection",
                   loc="left", fontsize=8.8, fontweight="bold", pad=8)

    # =========================================================================
    # PANEL D, E, F (Bottom Row)
    # =========================================================================
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[1, :], width_ratios=[1.05, 0.90, 1.15], wspace=0.56)

    ax_d1 = fig.add_subplot(gs_bot[0, 0])
    g_names = ["Basic\n(K/R/H)", "Acidic\n(D/E)", "Polar\n(N/Q/S/T/C)", "Aromatic\n(F/Y/W)", "Aliphatic\n(A/G/I/L/M/P/V)"]
    gc = bio["protein_group_counts"]
    gx = np.arange(5)
    gw = 0.25
    for mi, (mkey, col, edg) in enumerate([
        ("Native", "#0F172A", "#0F172A"),
        ("Frozen Prior", "#94A3B8", "#475569"),
        ("PRMPNN", "#2563EB", "#1E3A8A"),
    ]):
        tot = max(sum(gc[mkey]), 1)
        pcts = [100.0 * v / tot for v in gc[mkey]]
        ax_d1.bar(gx + (mi - 1) * gw, pcts, gw, color=col, edgecolor=edg, lw=0.85, label=mkey)
        if mkey in ("Frozen Prior", "PRMPNN"):
            for k_i in (0, 1):
                ax_d1.text(gx[k_i] + (mi - 1) * gw, pcts[k_i] + 0.7, f"{pcts[k_i]:.1f}%",
                           ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=edg)

    ax_d1.set_xticks(gx)
    ax_d1.set_xticklabels(g_names, fontsize=7.0)
    ax_d1.set_ylim(0, 44)
    ax_d1.set_ylabel("Interface Composition (%)", fontsize=8.1, fontweight="bold")
    ax_d1.legend(frameon=False, fontsize=7.0, loc="upper right")
    ax_d1.set_title("d   Why: elimination of acidic D/E groove hallucination",
                    loc="left", fontsize=9.1, fontweight="bold", pad=8)

    # Panel D2: 5x5 Repair Substitution Transition Matrix (Prior wrong -> PRMPNN native repair)
    ax_d2 = fig.add_subplot(gs_bot[0, 1])
    flow = np.asarray(bio["protein_repair_flow_5x5"], dtype=float)
    short_g = ["Basic", "Acidic", "Polar", "Arom.", "Aliph."]
    im2 = ax_d2.imshow(flow, cmap="Blues", aspect="auto")
    for r_i in range(5):
        for c_i in range(5):
            v = int(flow[r_i, c_i])
            if v > 0:
                tc = "#FFFFFF" if v > 0.55 * flow.max() else "#0F172A"
                ax_d2.text(c_i, r_i, str(v), ha="center", va="center", fontsize=7.0,
                           fontweight="bold" if v >= 30 else "normal", color=tc)
    ax_d2.set_xticks(range(5))
    ax_d2.set_xticklabels(short_g, fontsize=7.1, rotation=20)
    ax_d2.set_yticks(range(5))
    ax_d2.set_yticklabels(short_g, fontsize=7.1)
    ax_d2.set_xlabel("PRMPNN Repaired Native Class →", fontsize=7.8, fontweight="bold")
    ax_d2.set_ylabel("← Prior Wrong Prediction", fontsize=7.8, fontweight="bold")
    ax_d2.set_title("e   Why: site-repair transition counts (Test-205)",
                    loc="left", fontsize=9.1, fontweight="bold", pad=8)

    # =========================================================================
    # PANEL F (Bottom Right): Counterfactual Physical Channel Attribution
    # =========================================================================
    ax_f = fig.add_subplot(gs_bot[0, 2])
    pa = bio["channel_attribution"]["protein"]
    ra = bio["channel_attribution"]["rna"]
    # corrected-pipeline schema: compute share_pct from mean_signed_logit_drop
    # (same normalization as build_macros.py shares())
    for attr in (pa, ra):
        tot = sum(v["mean_signed_logit_drop"] for v in attr.values())
        for v in attr.values():
            v["share_pct"] = 100.0 * v["mean_signed_logit_drop"] / tot

    p_order = sorted(pa.items(), key=lambda kv: kv[1]["share_pct"])
    r_order = sorted(ra.items(), key=lambda kv: kv[1]["share_pct"])

    short_map = {
        "Directional H-Bond & Bidentate": "RNA: Dir. H-Bond & Bidentate",
        "Electrostatic Dipoles": "RNA: Electrostatic Dipoles",
        "Steric Pocket Fit": "RNA: Steric Pocket Fit",
        "Coplanar Pi & Cation-Pi Stacking": "RNA: Coplanar π Stacking",
        "Intra-RNA Base-Pair Compatibility": "RNA: Intra-RNA Pairing",
        "Steric Fit & Conformer Volume": "Prot: Steric & Rotamer Fit",
        "Electrostatics & PO4 Potential": "Prot: Electrostatics & PO4",
        "Directional H-Bonding": "Prot: Directional H-Bond",
        "Coplanar Aromatic & Cation-Pi": "Prot: Cation-π & Aromatic",
    }
    all_rows = [(short_map.get(k, k), v["share_pct"], "#DC2626") for k, v in r_order] + [
                (short_map.get(k, k), v["share_pct"], "#2563EB") for k, v in p_order]

    fy = np.arange(len(all_rows))
    ax_f.axhline(len(r_order) - 0.5, color="#94A3B8", lw=0.9, ls=":")
    for yi, (lbl, pct, col) in enumerate(all_rows):
        ax_f.barh(yi, pct, height=0.66, color=col, alpha=0.86, edgecolor="#0F172A", lw=0.8)
        ax_f.text(pct + 0.8, yi, f"{pct:.1f}%", va="center", ha="left", fontsize=6.9, fontweight="bold", color="#0F172A")

    ax_f.set_yticks(fy)
    ax_f.set_yticklabels([r[0] for r in all_rows], fontsize=6.9)
    ax_f.set_xlim(0, max(r[1] for r in all_rows) + 11.0)
    ax_f.set_xlabel("Share of Positive Repair Logit Margin (%)", fontsize=7.9, fontweight="bold")
    ax_f.set_title("f   Why: counterfactual physical-channel attribution",
                   loc="left", fontsize=9.1, fontweight="bold", pad=8)

    fig.savefig(OUT_DIR / "fig4_biophysics_where_why.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig4_biophysics_where_why.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig4_biophysics_where_why.pdf & .png")


if __name__ == "__main__":
    build_fig4()
