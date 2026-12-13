"""Generate Figure 6: Atomic-Level 3D Bilateral Co-Repair Case Studies & Iterative Belief Readouts."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "stixsans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def pca_project_2d(pts_list: list[np.ndarray]) -> list[np.ndarray]:
    all_pts = np.concatenate(pts_list, axis=0)
    mu = all_pts.mean(axis=0, keepdims=True)
    centered = all_pts - mu
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    basis = vt[:2].T
    return [(p - mu) @ basis for p in pts_list]


def draw_case_row(fig, gs_row, case: dict, af3_traces: dict, panel_label: str):
    gs_sub = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_row, width_ratios=[1.18, 1.32, 0.85], wspace=0.25)

    # 1. Left: 2D PCA Structural Projection of Interface Pocket (+ AF3 overlay if available)
    ax_3d = fig.add_subplot(gs_sub[0, 0])
    cid = case["complex_id"]
    p_ca = np.asarray(case["protein_backbone_ca"], dtype=float)
    r_c1 = np.asarray(case["rna_backbone_c1"], dtype=float)
    p_if_idx = set(case["protein_iface_indices"])
    r_if_idx = set(case["rna_iface_indices"])

    # Focus camera around interface centroid (+/- 18 A)
    if_pts = np.concatenate([p_ca[list(p_if_idx)], r_c1[list(r_if_idx)]], axis=0)
    center = if_pts.mean(axis=0)
    p_near = np.linalg.norm(p_ca - center, axis=-1) < 22.0
    r_near = np.linalg.norm(r_c1 - center, axis=-1) < 22.0

    extra = []
    has_af3 = cid in af3_traces
    if has_af3:
        extra = [np.asarray(af3_traces[cid]["p_ca_aligned"]), np.asarray(af3_traces[cid]["r_c1_aligned"])]

    proj = pca_project_2d([if_pts, p_ca, r_c1] + extra)
    _, p2, r2 = proj[0], proj[1], proj[2]

    # Plot backbone ribbons
    ax_3d.plot(p2[p_near, 0], p2[p_near, 1], "-", color="#93C5FD", lw=2.6, alpha=0.85, zorder=2, label="Crystal Protein Cα")
    ax_3d.plot(r2[r_near, 0], r2[r_near, 1], "-", color="#FCA5A5", lw=3.0, alpha=0.90, zorder=3, label="Crystal RNA C1'")

    if has_af3:
        af_p2, af_r2 = proj[3], proj[4]
        ax_3d.plot(af_p2[:, 0], af_p2[:, 1], "--", color="#1E3A8A", lw=1.3, alpha=0.65, zorder=2, label="AF3 Co-folded PRMPNN")
        ax_3d.plot(af_r2[:, 0], af_r2[:, 1], "--", color="#7F1D1D", lw=1.3, alpha=0.65, zorder=3)

    # Highlight true repaired Protein & RNA sites (prior != native and prmpnn == native)
    rep_p = [s for s in case["protein_changed_sites"] if s["prior"] != s["native"] and s["prmpnn"] == s["native"]]
    rep_r = [s for s in case["rna_iface_sites"] if s["prior"] != s["native"] and s["prmpnn"] == s["native"]]

    p_offsets = [(-62, 24), (24, 28), (-62, -28), (24, -30)]
    for k_i, s in enumerate(rep_p[:4]):
        idx = s["residue_index"]
        pt = p2[idx]
        ax_3d.scatter([pt[0]], [pt[1]], s=68, color="#1D4ED8", edgecolor="#FFFFFF", lw=1.1, zorder=6)
        dists_3d = np.linalg.norm(r_c1 - p_ca[idx], axis=-1)
        rj = int(np.argmin(dists_3d))
        if dists_3d[rj] < 9.5:
            ax_3d.plot([pt[0], r2[rj, 0]], [pt[1], r2[rj, 1]], ":", color="#059669", lw=1.5, zorder=5)
        dx, dy = p_offsets[k_i % len(p_offsets)]
        ax_3d.annotate(
            f"P{idx+1}: {s['prior']}→{s['prmpnn']}*\n({s['d_cb_to_rna_po4_A']:.1f}Å PO4)",
            xy=(pt[0], pt[1]), xytext=(dx, dy), textcoords="offset points",
            fontsize=6.0, fontweight="bold", color="#1E3A8A",
            bbox=dict(boxstyle="round,pad=0.18", fc="#EFF6FF", ec="#3B82F6", lw=0.7, alpha=0.94),
            arrowprops=dict(arrowstyle="-", color="#3B82F6", lw=0.75), zorder=8,
        )

    r_offsets = [(26, -24), (-52, -26), (26, 20)]
    for k_i, s in enumerate(rep_r[:3]):
        idx = s["nucleotide_index"]
        pt = r2[idx]
        ax_3d.scatter([pt[0]], [pt[1]], s=76, marker="D", color="#DC2626", edgecolor="#FFFFFF", lw=1.1, zorder=7)
        dx, dy = r_offsets[k_i % len(r_offsets)]
        ax_3d.annotate(
            f"R{idx+1}: {s['prior']}→{s['prmpnn']}*",
            xy=(pt[0], pt[1]), xytext=(dx, dy), textcoords="offset points",
            fontsize=6.2, fontweight="bold", color="#991B1B",
            bbox=dict(boxstyle="round,pad=0.18", fc="#FEF2F2", ec="#DC2626", lw=0.7, alpha=0.94),
            arrowprops=dict(arrowstyle="-", color="#DC2626", lw=0.75), zorder=8,
        )

    ax_3d.set_aspect("equal", adjustable="datalim")
    ax_3d.set_xticks([]); ax_3d.set_yticks([])
    for sp in ax_3d.spines.values():
        sp.set_visible(True); sp.set_color("#CBD5E1")
    ax_3d.legend(frameon=True, facecolor="#FFFFFF", edgecolor="none", fontsize=6.1, loc="lower left")
    ax_3d.set_title(
        f"{panel_label}   {cid}  (Prot {case['protein_delta_pp']:+.1f} pp [{case['protein_repairs']}/{case['protein_regressions']}], "
        f"RNA {case['rna_delta_pp']:+.1f} pp [{case['rna_repairs']}/{case['rna_regressions']}])",
        loc="left", fontsize=9.0, fontweight="bold", pad=6,
    )

    # 2. Middle: Aligned Interface Sequence Strips (Protein top block + RNA bottom block)
    ax_seq = fig.add_subplot(gs_sub[0, 1])
    ax_seq.axis("off")

    p_seqs = case["protein_iface_seqs"]
    r_seqs = case["rna_iface_seqs"]
    max_p_cols = min(22, len(p_seqs["native"]))
    max_r_cols = min(18, len(r_seqs["native"]))

    # Select columns prioritizing changed/repaired positions if > 22
    p_all_idx = list(range(len(p_seqs["native"])))
    if len(p_all_idx) > max_p_cols:
        changed = [i for i in p_all_idx if p_seqs["prior"][i] != p_seqs["prmpnn"][i]]
        unchanged = [i for i in p_all_idx if i not in changed]
        show_p = sorted((changed + unchanged)[:max_p_cols])
    else:
        show_p = p_all_idx
    show_r = list(range(min(max_r_cols, len(r_seqs["native"]))))

    ax_seq.set_xlim(0, max(len(show_p), len(show_r), 14) + 4.8)
    ax_seq.set_ylim(0, 11.2)

    row_defs = [
        ("Native", "native", 9.4, 4.2),
        ("Frozen Prior", "prior", 8.1, 2.9),
        ("NA-MPNN", "nampnn", 6.8, 1.6),
        ("PRMPNN", "prmpnn", 5.5, 0.3),
    ]
    ax_seq.text(0.0, 10.6, f"Protein 5Å interface sites (showing {len(show_p)}/{len(p_seqs['native'])})",
                fontsize=7.6, fontweight="bold", color="#1E3A8A")
    ax_seq.text(0.0, 4.95, f"RNA 5Å interface nucleotides (showing {len(show_r)}/{len(r_seqs['native'])})",
                fontsize=7.6, fontweight="bold", color="#991B1B")

    for rlabel, rkey, yp, yr in row_defs:
        fw = "bold" if rkey in ("native", "prmpnn") else "normal"
        ax_seq.text(4.3, yp + 0.42, rlabel, ha="right", va="center", fontsize=7.0, fontweight=fw, color="#0F172A")
        ax_seq.text(4.3, yr + 0.42, rlabel, ha="right", va="center", fontsize=7.0, fontweight=fw, color="#0F172A")

        for col_i, pos_i in enumerate(show_p):
            ch = p_seqs[rkey][pos_i]
            nat = p_seqs["native"][pos_i]
            pri = p_seqs["prior"][pos_i]
            if rkey == "native":
                fc, tc = "#E2E8F0", "#0F172A"
            elif ch == nat and rkey == "prmpnn" and pri != nat:
                fc, tc = "#16A34A", "#FFFFFF"  # Repaired!
            elif ch == nat:
                fc, tc = "#DBEAFE", "#1E3A8A"
            elif ch in "DE" and nat not in "DE":
                fc, tc = "#FEE2E2", "#991B1B"  # Acidic hallucination!
            else:
                fc, tc = "#F8FAFC", "#64748B"
            ax_seq.add_patch(FancyBboxPatch((4.6 + col_i * 0.92, yp), 0.82, 0.84,
                                            boxstyle="round,pad=0.02,rounding_size=0.15", fc=fc, ec="#CBD5E1", lw=0.6))
            ax_seq.text(4.6 + col_i * 0.92 + 0.41, yp + 0.42, ch, ha="center", va="center",
                        fontsize=6.8, fontweight="bold", color=tc)

        for col_i, pos_i in enumerate(show_r):
            ch = r_seqs[rkey][pos_i]
            nat = r_seqs["native"][pos_i]
            pri = r_seqs["prior"][pos_i]
            if rkey == "native":
                fc, tc = "#E2E8F0", "#0F172A"
            elif ch == nat and rkey == "prmpnn" and pri != nat:
                fc, tc = "#DC2626", "#FFFFFF"  # RNA Repaired!
            elif ch == nat:
                fc, tc = "#FCE7F3", "#831843"
            else:
                fc, tc = "#F8FAFC", "#64748B"
            ax_seq.add_patch(FancyBboxPatch((4.6 + col_i * 1.05, yr), 0.92, 0.84,
                                            boxstyle="round,pad=0.02,rounding_size=0.15", fc=fc, ec="#CBD5E1", lw=0.6))
            ax_seq.text(4.6 + col_i * 1.05 + 0.46, yr + 0.42, ch, ha="center", va="center",
                        fontsize=7.0, fontweight="bold", color=tc)

    # 3. Right: Round-by-Round Native Probability Evolution at Repaired Hotspots
    ax_pr = fig.add_subplot(gs_sub[0, 2])
    ax_pr.spines["top"].set_visible(False)
    ax_pr.spines["right"].set_visible(False)
    sx = np.arange(4)
    for s in rep_p[:3]:
        probs = [100.0 * x for x in s["native_prob_by_stage"][:4]]
        ax_pr.plot(sx[: len(probs)], probs, "-o", lw=1.8, markersize=4.8,
                   label=f"Prot {s['prior']}→{s['native']} (pos {s['residue_index']+1})")
    for s in rep_r[:2]:
        probs = [100.0 * x for x in s["native_prob_by_stage"][:4]]
        ax_pr.plot(sx[: len(probs)], probs, "--s", lw=1.9, markersize=5.0,
                   label=f"RNA {s['prior']}→{s['native']} (nt {s['nucleotide_index']+1})")

    ax_pr.set_xticks(sx)
    ax_pr.set_xticklabels(["Prior", "Init\n(r=0)", "Round 1", "Round 2"], fontsize=7.2)
    ax_pr.set_ylim(0, 102)
    ax_pr.set_ylabel("Native Residue Prob (%)", fontsize=7.9, fontweight="bold")
    ax_pr.legend(frameon=False, fontsize=6.4, loc="best")
    ax_pr.set_title("Reciprocal round belief trajectory", loc="left", fontsize=8.6, fontweight="bold", pad=6)


def build_fig6():
    cs = json.loads((ROOT / "results/experiments/case_studies.json").read_text(encoding="utf-8"))["records"]
    af3_path = ROOT / "results/experiments/af3_cofolding.json"
    af3_traces = json.loads(af3_path.read_text(encoding="utf-8")).get("aligned_prmpnn_traces", {}) if af3_path.exists() else {}

    # Prefer top bilateral co-repaired cases that also have AF3 3D co-folded traces (e.g., 7ACT, 1P6V)
    af3_cases = [c for c in cs if c["complex_id"] in af3_traces and c["protein_regressions"] == 0 and c["rna_regressions"] == 0]
    if len(af3_cases) >= 2:
        chosen = af3_cases[:2]
    elif len(af3_cases) == 1:
        others = [c for c in cs if c["complex_id"] != af3_cases[0]["complex_id"]]
        chosen = [af3_cases[0], others[0]]
    else:
        chosen = cs[:2]

    fig = plt.figure(figsize=(14.6, 7.8), dpi=300)
    gs = gridspec.GridSpec(2, 1, hspace=0.32)
    draw_case_row(fig, gs[0], chosen[0], af3_traces, "a")
    draw_case_row(fig, gs[1], chosen[1], af3_traces, "b")

    fig.savefig(OUT_DIR / "fig6_atomic_cases.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig6_atomic_cases.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig6_atomic_cases.pdf & .png")


if __name__ == "__main__":
    build_fig6()
