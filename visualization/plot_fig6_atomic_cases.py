"""Generate Figure 6: Ray-traced PyMOL 3D bilateral co-repair case studies with pinpoint vector callouts."""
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


def callout(ax, target_uv: tuple[float, float], text_uv: tuple[float, float], label: str,
            kind: str = "prot", fs: float = 6.35):
    styles = {
        "prot": ("#ECFDF5", "#0D9488", "#065F46"),
        "rna":  ("#FFF7ED", "#EA580C", "#7C2D12"),
        "bond": ("#FFFBEB", "#D97706", "#92400E"),
    }
    fc, ec, tc = styles[kind]
    ax.annotate(
        label,
        xy=target_uv, xycoords="axes fraction",
        xytext=text_uv, textcoords="axes fraction",
        ha="center", va="center", fontsize=fs, fontweight="bold", color=tc,
        bbox=dict(boxstyle="round,pad=0.22,rounding_size=0.35", fc=fc, ec=ec, lw=0.85, alpha=0.95),
        arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.35", color=ec, lw=0.95, shrinkA=0, shrinkB=2),
        zorder=10,
    )


def draw_case_row(fig, gs_row, case: dict, global_png: Path, zoom_png: Path,
                  box_uv: tuple[float, float], zoom_callouts: list[tuple],
                  panel_label: str, zoom_subtitle: str):
    gs_sub = gridspec.GridSpecFromSubplotSpec(
        1, 4, subplot_spec=gs_row, width_ratios=[0.88, 1.24, 1.10, 0.78], wspace=0.17
    )
    cid = case["complex_id"].split("-")[0]

    # 1. Col 1: Frosted-Glass Global Complex + Dashed Pocket Callout Frame
    ax_gl = fig.add_subplot(gs_sub[0, 0])
    ax_gl.imshow(mpimg.imread(str(global_png)))
    ax_gl.set_xticks([]); ax_gl.set_yticks([])
    for sp in ax_gl.spines.values():
        sp.set_visible(True); sp.set_color("#CBD5E1"); sp.set_linewidth(0.9)

    bx, by = box_uv
    ax_gl.add_patch(FancyBboxPatch(
        (bx - 0.14, by - 0.14), 0.28, 0.28, transform=ax_gl.transAxes,
        boxstyle="round,pad=0.0,rounding_size=0.03",
        fc="none", ec="#0F172A", lw=1.25, ls="--", zorder=8,
    ))
    ax_gl.text(bx, min(0.95, by + 0.17), "Repaired cleft", transform=ax_gl.transAxes,
               ha="center", va="bottom", fontsize=6.3, fontweight="bold", color="#0F172A",
               bbox=dict(boxstyle="round,pad=0.15", fc="#FFFFFF", ec="#94A3B8", lw=0.7, alpha=0.9))
    ax_gl.set_xlabel("Protein surface + RNA ribbon", fontsize=7.0, color="#334155", labelpad=4)
    ax_gl.set_title(
        f"{panel_label}   {cid}  (+{case['protein_delta_pp']:.1f}P, +{case['rna_delta_pp']:.1f}R pp)",
        loc="left", fontsize=8.9, fontweight="bold", pad=6,
    )

    # 2. Col 2: Uncluttered Atomic Pocket Close-Up + Pinpoint Vector Callouts
    ax_zm = fig.add_subplot(gs_sub[0, 1])
    ax_zm.imshow(mpimg.imread(str(zoom_png)))
    ax_zm.set_xticks([]); ax_zm.set_yticks([])
    for sp in ax_zm.spines.values():
        sp.set_visible(True); sp.set_color("#94A3B8"); sp.set_linewidth(1.0)

    for tgt_uv, txt_uv, lbl, kind in zoom_callouts:
        callout(ax_zm, tgt_uv, txt_uv, lbl, kind=kind)

    ax_zm.set_xlabel(zoom_subtitle, fontsize=7.0, fontweight="bold", color="#0F172A", labelpad=4)
    ax_zm.set_title("Atomic interface contacts (PyMOL ray-traced)", loc="left", fontsize=8.4, fontweight="bold", pad=6)

    # 3. Col 3: Aligned 5A Interface Sequence Tiles
    ax_seq = fig.add_subplot(gs_sub[0, 2])
    ax_seq.axis("off")
    p_seqs = case["protein_iface_seqs"]
    r_seqs = case["rna_iface_seqs"]
    n_p = len(p_seqs["native"])
    n_r = len(r_seqs["native"])
    ax_seq.set_xlim(0, max(n_p, n_r, 8) + 3.6)
    ax_seq.set_ylim(0, 11.2)

    row_defs = [
        ("Native", "native", 9.3, 4.1),
        ("Prior", "prior", 8.0, 2.8),
        ("NA-MPNN", "nampnn", 6.7, 1.5),
        ("PRMPNN", "prmpnn", 5.4, 0.2),
    ]
    ax_seq.text(0.0, 10.55, f"Protein 5Å interface ({case['protein_repairs']} repaired, 0 regressed)",
                fontsize=7.4, fontweight="bold", color="#065F46")
    ax_seq.text(0.0, 4.95, f"RNA 5Å interface ({case['rna_repairs']} repaired, 0 regressed)",
                fontsize=7.4, fontweight="bold", color="#9A3412")

    for rlabel, rkey, yp, yr in row_defs:
        fw = "bold" if rkey in ("native", "prmpnn") else "normal"
        ax_seq.text(3.0, yp + 0.42, rlabel, ha="right", va="center", fontsize=6.9, fontweight=fw, color="#0F172A")
        ax_seq.text(3.0, yr + 0.42, rlabel, ha="right", va="center", fontsize=6.9, fontweight=fw, color="#0F172A")

        for col_i in range(n_p):
            ch = p_seqs[rkey][col_i]
            nat = p_seqs["native"][col_i]
            pri = p_seqs["prior"][col_i]
            if rkey == "native":
                fc, tc = "#E2E8F0", "#0F172A"
            elif ch == nat and rkey == "prmpnn" and pri != nat:
                fc, tc = "#0D9488", "#FFFFFF"
            elif ch == nat:
                fc, tc = "#DBEAFE", "#1E3A8A"
            elif ch in "DE" and nat not in "DE":
                fc, tc = "#FEE2E2", "#991B1B"
            else:
                fc, tc = "#F8FAFC", "#64748B"
            ax_seq.add_patch(FancyBboxPatch((3.25 + col_i * 0.95, yp), 0.85, 0.84,
                                            boxstyle="round,pad=0.02,rounding_size=0.15", fc=fc, ec="#CBD5E1", lw=0.6))
            ax_seq.text(3.25 + col_i * 0.95 + 0.425, yp + 0.42, ch, ha="center", va="center",
                        fontsize=7.0, fontweight="bold", color=tc)

        for col_i in range(n_r):
            ch = r_seqs[rkey][col_i]
            nat = r_seqs["native"][col_i]
            pri = r_seqs["prior"][col_i]
            if rkey == "native":
                fc, tc = "#E2E8F0", "#0F172A"
            elif ch == nat and rkey == "prmpnn" and pri != nat:
                fc, tc = "#EA580C", "#FFFFFF"
            elif ch == nat:
                fc, tc = "#FFEDD5", "#9A3412"
            else:
                fc, tc = "#F8FAFC", "#64748B"
            ax_seq.add_patch(FancyBboxPatch((3.25 + col_i * 1.04, yr), 0.91, 0.84,
                                            boxstyle="round,pad=0.02,rounding_size=0.15", fc=fc, ec="#CBD5E1", lw=0.6))
            ax_seq.text(3.25 + col_i * 1.04 + 0.455, yr + 0.42, ch, ha="center", va="center",
                        fontsize=7.1, fontweight="bold", color=tc)

    # 4. Col 4: Round-by-Round Belief Sharpening
    ax_pr = fig.add_subplot(gs_sub[0, 3])
    ax_pr.spines["top"].set_visible(False)
    ax_pr.spines["right"].set_visible(False)
    rep_p = [s for s in case["protein_changed_sites"] if s["prior"] != s["native"] and s["prmpnn"] == s["native"]]
    rep_r = [s for s in case["rna_iface_sites"] if s["prior"] != s["native"] and s["prmpnn"] == s["native"]]
    sx = np.arange(4)
    p_cols = ["#0D9488", "#2563EB"]
    for idx_s, s in enumerate(rep_p[:2]):
        probs = [100.0 * x for x in s["native_prob_by_stage"][:4]]
        ax_pr.plot(sx[: len(probs)], probs, "-o", color=p_cols[idx_s % 2], lw=1.9, markersize=4.8,
                   label=f"Prot {s['prior']}→{s['native']}")
    for s in rep_r[:1]:
        probs = [100.0 * x for x in s["native_prob_by_stage"][:4]]
        ax_pr.plot(sx[: len(probs)], probs, "--s", color="#EA580C", lw=2.0, markersize=5.0,
                   label=f"RNA {s['prior']}→{s['native']}")

    ax_pr.set_xticks(sx)
    ax_pr.set_xticklabels(["Prior", "Init", "Rnd 1", "Rnd 2"], fontsize=7.0)
    ax_pr.set_ylim(0, 82)
    ax_pr.set_ylabel("Native Prob (%)", fontsize=7.8, fontweight="bold")
    ax_pr.legend(frameon=False, fontsize=6.6, loc="upper left")
    ax_pr.set_title("Belief sharpening", loc="left", fontsize=8.4, fontweight="bold", pad=6)


def build_fig6():
    cs = {c["complex_id"]: c for c in json.loads((ROOT / "results/experiments/case_studies.json").read_text(encoding="utf-8"))["records"]}
    proj = json.loads((RENDERS / "projection_coords.json").read_text(encoding="utf-8"))

    z7 = proj["7act_zoom"]
    callouts_7act = [
        (z7["arg92"], (0.24, 0.89), "Arg92  (Prior: Gln)", "prot"),
        (z7["sb_mid"], (0.19, 0.13), "2.7 / 3.4 Å salt bridge\nto A6–A7 PO4−", "bond"),
        (z7["arg93"], (0.74, 0.89), "Arg93  (Prior: Thr)", "prot"),
        (z7["u3"],    (0.79, 0.13), "U3  (Prior: A)\n3.0 / 3.2 Å bidentate H-bond", "rna"),
    ]

    z1 = proj["1p6v_zoom"]
    callouts_1p6v = [
        (z1["gly33"], (0.23, 0.86), "Gly33  (Prior: Lys clashes\nwith 2.4 Å RNA PO4−)", "prot"),
        (z1["leu31"], (0.17, 0.15), "Leu31  (Prior: Phe)", "prot"),
        (z1["c40"],   (0.82, 0.85), "C40  (Prior: A)", "rna"),
        (z1["hb_arg"], (0.83, 0.14), "2.4–3.3 Å H-bonds\nto Arg40 & Asn116", "bond"),
    ]

    fig = plt.figure(figsize=(15.0, 7.8), dpi=300)
    gs = gridspec.GridSpec(2, 1, hspace=0.35)

    draw_case_row(
        fig, gs[0], cs["7ACT-ASSEMBLY1"],
        RENDERS / "case_7act_global.png", RENDERS / "case_7act_zoom.png",
        proj["7act_global_box"], callouts_7act,
        "a", "Arg92 clasps RNA phosphates; U3 forms bidentate H-bonds",
    )
    draw_case_row(
        fig, gs[1], cs["1P6V-ASSEMBLY1"],
        RENDERS / "case_1p6v_global.png", RENDERS / "case_1p6v_zoom.png",
        proj["1p6v_global_box"], callouts_1p6v,
        "b", "Gly33 clears tight PO4− turn; C40 H-bonds Arg40 & Asn116",
    )

    fig.savefig(OUT_DIR / "fig6_atomic_cases.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig6_atomic_cases.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved pinpoint-annotated PyMOL fig6_atomic_cases.pdf & .png")


if __name__ == "__main__":
    build_fig6()
