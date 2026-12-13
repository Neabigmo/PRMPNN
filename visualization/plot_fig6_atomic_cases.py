"""Generate Figure 6: Ray-traced PyMOL 3D bilateral co-repair case studies, sequence strips & belief sharpening."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "figures"
RENDERS = OUT_DIR / "renders"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "stixsans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def draw_case_row(fig, gs_row, case: dict, global_png: Path, zoom_png: Path,
                  panel_label: str, zoom_caption: str, res_badges: list[tuple[str, str]]):
    gs_sub = gridspec.GridSpecFromSubplotSpec(
        1, 4, subplot_spec=gs_row, width_ratios=[0.92, 1.12, 1.16, 0.80], wspace=0.18
    )
    cid = case["complex_id"]

    # 1. Col 1: PyMOL Ray-Traced Global Complex + AF3 Co-Folded Overlay
    ax_gl = fig.add_subplot(gs_sub[0, 0])
    ax_gl.imshow(mpimg.imread(str(global_png)))
    ax_gl.set_xticks([]); ax_gl.set_yticks([])
    for sp in ax_gl.spines.values():
        sp.set_visible(True); sp.set_color("#CBD5E1"); sp.set_linewidth(0.9)
    ax_gl.set_xlabel("Crystal (pale) + AF3 PRMPNN (solid)", fontsize=7.0, color="#334155", labelpad=4)
    ax_gl.set_title(
        f"{panel_label}   {cid.split('-')[0]}  (+{case['protein_delta_pp']:.1f}P, +{case['rna_delta_pp']:.1f}R pp)",
        loc="left", fontsize=8.8, fontweight="bold", pad=6,
    )

    # 2. Col 2: PyMOL Ray-Traced Atomic Pocket Zoom (Salt Bridges & H-Bonds)
    ax_zm = fig.add_subplot(gs_sub[0, 1])
    ax_zm.imshow(mpimg.imread(str(zoom_png)))
    ax_zm.set_xticks([]); ax_zm.set_yticks([])
    for sp in ax_zm.spines.values():
        sp.set_visible(True); sp.set_color("#94A3B8"); sp.set_linewidth(1.0)
    ax_zm.set_xlabel(zoom_caption, fontsize=7.0, fontweight="bold", color="#0F172A", labelpad=4)
    ax_zm.set_title("PyMOL atomic interface close-up (<3.8 Å contacts)", loc="left", fontsize=8.3, fontweight="bold", pad=6)

    # Clean non-overlapping residue callout badges along top/bottom corners of zoom view
    positions = [(0.03, 0.94, "top", "left"), (0.97, 0.94, "top", "right"), (0.97, 0.06, "bottom", "right")]
    for (txt, kind), (bx, by, va, ha) in zip(res_badges, positions):
        fc = "#EFF6FF" if kind == "prot" else "#FEF2F2"
        ec = "#2563EB" if kind == "prot" else "#DC2626"
        tc = "#1E3A8A" if kind == "prot" else "#991B1B"
        ax_zm.text(
            bx, by, txt, transform=ax_zm.transAxes, va=va, ha=ha,
            fontsize=6.5, fontweight="bold", color=tc,
            bbox=dict(boxstyle="round,pad=0.22,rounding_size=0.35", fc=fc, ec=ec, lw=0.85, alpha=0.93),
        )

    # 3. Col 3: Aligned 5A Interface Sequence Tiles
    ax_seq = fig.add_subplot(gs_sub[0, 2])
    ax_seq.axis("off")
    p_seqs = case["protein_iface_seqs"]
    r_seqs = case["rna_iface_seqs"]
    n_p = len(p_seqs["native"])
    n_r = len(r_seqs["native"])
    ax_seq.set_xlim(0, max(n_p, n_r, 8) + 3.8)
    ax_seq.set_ylim(0, 11.2)

    row_defs = [
        ("Native", "native", 9.3, 4.1),
        ("Prior", "prior", 8.0, 2.8),
        ("NA-MPNN", "nampnn", 6.7, 1.5),
        ("PRMPNN", "prmpnn", 5.4, 0.2),
    ]
    ax_seq.text(0.0, 10.55, f"Protein 5Å interface ({case['protein_repairs']} repaired, 0 regressed)",
                fontsize=7.5, fontweight="bold", color="#1E3A8A")
    ax_seq.text(0.0, 4.95, f"RNA 5Å interface ({case['rna_repairs']} repaired, 0 regressed)",
                fontsize=7.5, fontweight="bold", color="#991B1B")

    for rlabel, rkey, yp, yr in row_defs:
        fw = "bold" if rkey in ("native", "prmpnn") else "normal"
        ax_seq.text(3.1, yp + 0.42, rlabel, ha="right", va="center", fontsize=6.9, fontweight=fw, color="#0F172A")
        ax_seq.text(3.1, yr + 0.42, rlabel, ha="right", va="center", fontsize=6.9, fontweight=fw, color="#0F172A")

        for col_i in range(n_p):
            ch = p_seqs[rkey][col_i]
            nat = p_seqs["native"][col_i]
            pri = p_seqs["prior"][col_i]
            if rkey == "native":
                fc, tc = "#E2E8F0", "#0F172A"
            elif ch == nat and rkey == "prmpnn" and pri != nat:
                fc, tc = "#16A34A", "#FFFFFF"
            elif ch == nat:
                fc, tc = "#DBEAFE", "#1E3A8A"
            elif ch in "DE" and nat not in "DE":
                fc, tc = "#FEE2E2", "#991B1B"
            else:
                fc, tc = "#F8FAFC", "#64748B"
            ax_seq.add_patch(FancyBboxPatch((3.35 + col_i * 0.96, yp), 0.86, 0.84,
                                            boxstyle="round,pad=0.02,rounding_size=0.15", fc=fc, ec="#CBD5E1", lw=0.6))
            ax_seq.text(3.35 + col_i * 0.96 + 0.43, yp + 0.42, ch, ha="center", va="center",
                        fontsize=7.0, fontweight="bold", color=tc)

        for col_i in range(n_r):
            ch = r_seqs[rkey][col_i]
            nat = r_seqs["native"][col_i]
            pri = r_seqs["prior"][col_i]
            if rkey == "native":
                fc, tc = "#E2E8F0", "#0F172A"
            elif ch == nat and rkey == "prmpnn" and pri != nat:
                fc, tc = "#DC2626", "#FFFFFF"
            elif ch == nat:
                fc, tc = "#FCE7F3", "#831843"
            else:
                fc, tc = "#F8FAFC", "#64748B"
            ax_seq.add_patch(FancyBboxPatch((3.35 + col_i * 1.05, yr), 0.92, 0.84,
                                            boxstyle="round,pad=0.02,rounding_size=0.15", fc=fc, ec="#CBD5E1", lw=0.6))
            ax_seq.text(3.35 + col_i * 1.05 + 0.46, yr + 0.42, ch, ha="center", va="center",
                        fontsize=7.1, fontweight="bold", color=tc)

    # 4. Col 4: Round-by-Round Belief Trajectory
    ax_pr = fig.add_subplot(gs_sub[0, 3])
    ax_pr.spines["top"].set_visible(False)
    ax_pr.spines["right"].set_visible(False)
    rep_p = [s for s in case["protein_changed_sites"] if s["prior"] != s["native"] and s["prmpnn"] == s["native"]]
    rep_r = [s for s in case["rna_iface_sites"] if s["prior"] != s["native"] and s["prmpnn"] == s["native"]]
    sx = np.arange(4)
    for s in rep_p[:3]:
        probs = [100.0 * x for x in s["native_prob_by_stage"][:4]]
        ax_pr.plot(sx[: len(probs)], probs, "-o", lw=1.9, markersize=4.8,
                   label=f"Prot {s['prior']}→{s['native']}")
    for s in rep_r[:2]:
        probs = [100.0 * x for x in s["native_prob_by_stage"][:4]]
        ax_pr.plot(sx[: len(probs)], probs, "--s", lw=2.0, markersize=5.0,
                   label=f"RNA {s['prior']}→{s['native']}")

    ax_pr.set_xticks(sx)
    ax_pr.set_xticklabels(["Prior", "Init", "Rnd 1", "Rnd 2"], fontsize=7.0)
    ax_pr.set_ylim(0, 82)
    ax_pr.set_ylabel("Native Prob (%)", fontsize=7.8, fontweight="bold")
    ax_pr.legend(frameon=False, fontsize=6.6, loc="upper left")
    ax_pr.set_title("Belief sharpening", loc="left", fontsize=8.4, fontweight="bold", pad=6)


def build_fig6():
    cs = {c["complex_id"]: c for c in json.loads((ROOT / "results/experiments/case_studies.json").read_text(encoding="utf-8"))["records"]}

    fig = plt.figure(figsize=(14.8, 7.6), dpi=300)
    gs = gridspec.GridSpec(2, 1, hspace=0.34)

    draw_case_row(
        fig, gs[0], cs["7ACT-ASSEMBLY1"],
        RENDERS / "case_7act_global.png", RENDERS / "case_7act_zoom.png",
        "a", "Arg92 clasps RNA PO4−; Arg93 H-bonds repaired U3",
        [("Arg92 (Q→R*)", "prot"), ("Arg93 (T→R*)", "prot"), ("U3 (A→U*)", "rna")],
    )
    draw_case_row(
        fig, gs[1], cs["1P6V-ASSEMBLY1"],
        RENDERS / "case_1p6v_global.png", RENDERS / "case_1p6v_zoom.png",
        "b", "Gly33 clears 2.4 Å PO4− pinch; Leu31 + C40 pack pocket",
        [("Leu31 (F→L*)", "prot"), ("Gly33 (K→G*)", "prot"), ("C40 (A→C*)", "rna")],
    )

    fig.savefig(OUT_DIR / "fig6_atomic_cases.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig6_atomic_cases.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved PyMOL-integrated fig6_atomic_cases.pdf & .png")


if __name__ == "__main__":
    build_fig6()
