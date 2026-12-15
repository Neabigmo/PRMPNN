"""Generate Figure 1: Clean, visual, PyMOL-integrated overview of PRMPNN."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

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


def box(ax, x, y, w, h, fc="#FFFFFF", ec="#CBD5E1", lw=1.25, r=1.4, z=2, shadow=True):
    if shadow:
        ax.add_patch(FancyBboxPatch(
            (x + 0.22, y - 0.25), w, h,
            boxstyle=f"round,pad=0.0,rounding_size={r}",
            fc="#E2E8F0", ec="none", alpha=0.6, zorder=z - 1,
        ))
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        fc=fc, ec=ec, lw=lw, zorder=z,
    )
    ax.add_patch(p)
    return p


def badge(ax, x, y, text, fc="#F1F5F9", ec="#94A3B8", tc="#0F172A", fs=7.4, weight="bold", z=6, pad=0.30):
    ax.text(
        x, y, text, ha="center", va="center", fontsize=fs, color=tc, fontweight=weight, zorder=z,
        bbox=dict(boxstyle=f"round,pad={pad},rounding_size=0.55", fc=fc, ec=ec, lw=0.9),
    )


def arrow(ax, x1, y1, x2, y2, color="#334155", lw=1.8, rad=0.0, ms=13, z=5):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2),
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>", mutation_scale=ms,
        color=color, lw=lw, zorder=z,
    ))


def place_image(fig, ax, img_path: Path, x, y, w, h):
    """Place a rendered image inside data coordinates (x, y, w, h) of main axis."""
    disp_ll = ax.transData.transform((x, y))
    disp_ur = ax.transData.transform((x + w, y + h))
    fig_ll = fig.transFigure.inverted().transform(disp_ll)
    fig_ur = fig.transFigure.inverted().transform(disp_ur)
    sub = fig.add_axes([fig_ll[0], fig_ll[1], fig_ur[0] - fig_ll[0], fig_ur[1] - fig_ll[1]], zorder=4)
    sub.imshow(mpimg.imread(str(img_path)))
    sub.axis("off")
    return sub


def build_fig1():
    fig, ax = plt.subplots(figsize=(14.4, 8.2), dpi=300)
    ax.set_xlim(0, 144)
    ax.set_ylim(0, 82)
    ax.axis("off")
    fig.canvas.draw()

    # =========================================================================
    # PANEL A (Top Left: x = 1.5 .. 46.5, y = 30 .. 80): THE LEVERAGE IDEA
    # =========================================================================
    ax.text(1.8, 79.6, "a   Coupling frozen monomer priors", fontsize=10.8, fontweight="bold", color="#0F172A", va="center")
    box(ax, 1.5, 29.8, 44.5, 47.6, fc="#FFFFFF", ec="#CBD5E1", lw=1.2)

    # PyMOL 3D Complex Render at top of Panel A
    place_image(fig, ax, RENDERS / "fig1_complex_overview.png", 5.0, 50.8, 37.5, 25.0)
    badge(ax, 23.75, 48.6, "PyMOL 3D complex: Protein (blue) + RNA (coral)",
          fc="#F8FAFC", ec="#CBD5E1", tc="#334155", fs=6.5, weight="normal", z=10)

    # Clean 3-row visual comparison below 3D render
    box(ax, 3.0, 41.2, 41.5, 5.2, fc="#FEF2F2", ec="#FCA5A5", lw=0.95, r=0.9, shadow=False)
    ax.text(23.75, 43.8, "Monomer priors alone:\nblind to partner (2.6× repulsive Asp/Glu)",
            fontsize=6.7, fontweight="bold", color="#991B1B", ha="center", va="center", linespacing=1.22)

    box(ax, 3.0, 35.2, 41.5, 5.2, fc="#FFFBEB", ec="#FCD34D", lw=0.95, r=0.9, shadow=False)
    ax.text(23.75, 37.8, "Scratch 2.5M GNNs:\noverfit ~1.6k complexes & break RNA stems",
            fontsize=6.7, fontweight="bold", color="#92400E", ha="center", va="center", linespacing=1.22)

    box(ax, 3.0, 30.6, 41.5, 3.9, fc="#ECFDF5", ec="#34D399", lw=1.15, r=0.8, shadow=False)
    ax.text(23.75, 32.55, "PRMPNN:  100% Frozen Priors + 143k Asymmetric Physical Layer",
            fontsize=6.95, fontweight="bold", color="#065F46", ha="center", va="center")

    # =========================================================================
    # PANEL B (Top Right: x = 48.5 .. 142.5, y = 30 .. 80): 4-STEP ARCHITECTURE
    # =========================================================================
    ax.text(48.8, 79.6, "b   Asymmetric physical adapters  (127,526 protein + 15,906 RNA; zero sidechain/base input)",
            fontsize=10.8, fontweight="bold", color="#0F172A", va="center")
    box(ax, 48.5, 29.8, 94.0, 47.6, fc="#FFFFFF", ec="#CBD5E1", lw=1.2)

    # Step 1: Bare Backbone Input (with PyMOL bare-backbone 3D render!)
    box(ax, 50.3, 32.0, 21.2, 43.2, fc="#EFF6FF", ec="#60A5FA", lw=1.2)
    badge(ax, 60.9, 72.6, "1. Bare Backbone", fc="#DBEAFE", ec="#2563EB", tc="#1E3A8A", fs=7.8)
    place_image(fig, ax, RENDERS / "fig1_backbone_only.png", 51.4, 48.0, 19.0, 21.8)
    ax.text(60.9, 42.5,
            "Protein: N, Cα, C, O + Cβ*\n"
            "RNA: 12 sugar–PO4 atoms\n\n"
            "Local $SO(3)$ frame $(\\mathbf{o}_i, \\mathbf{R}_i)$",
            ha="center", va="center", fontsize=7.1, color="#1E3A8A", linespacing=1.35)
    badge(ax, 60.9, 34.4, "Zero identity leakage", fc="#FFFFFF", ec="#3B82F6", tc="#1D4ED8", fs=6.8)

    # Step 2: 3D Conformer Trial & Physical Field
    box(ax, 74.5, 32.0, 22.5, 43.2, fc="#FFF7ED", ec="#FB923C", lw=1.2)
    badge(ax, 85.75, 72.6, "2. 3D Trial Field", fc="#FFEDD5", ec="#EA580C", tc="#7C2D12", fs=7.8)
    ax.text(85.75, 65.5,
            "Place templates in $(\\mathbf{o}_i, \\mathbf{R}_i)$\n"
            "$20{\\times}8$ rotamers  |  $4{\\times}3$ bases\n"
            "Soft sterics 2.12–2.35 Å margin",
            ha="center", va="center", fontsize=7.0, color="#7C2D12", linespacing=1.35)

    for fy, ft in [
        (56.8, "Electrostatics & $\\mathrm{PO}_4^-$ field"),
        (51.8, "Directional / bidentate H-bonds"),
        (46.8, "Coplanar $\\pi$ / cation–$\\pi$ stack"),
        (41.8, "Pocket geometry $\\mathbf{g}_i \\in \\mathbb{R}^{31}$"),
    ]:
        box(ax, 75.7, fy - 1.9, 20.1, 3.8, fc="#FFFFFF", ec="#FDBA74", lw=0.85, r=0.7, shadow=False)
        ax.text(85.75, fy, ft, ha="center", va="center", fontsize=6.25, color="#9A3412", fontweight="bold")
    badge(ax, 85.75, 34.4, "24-ch $\\mathbf{Z}_{i,c,m}$ (shared RMS)", fc="#FFFFFF", ec="#EA580C", tc="#9A3412", fs=6.7)

    # Step 3: Asymmetric Encoders (protein pose-attention path + compact RNA core)
    box(ax, 100.0, 32.0, 16.2, 43.2, fc="#FAF5FF", ec="#C084FC", lw=1.2)
    badge(ax, 108.1, 72.6, "3. Asymmetric Encoder", fc="#F3E8FF", ec="#9333EA", tc="#581C87", fs=6.6)
    ax.text(108.1, 69.6, "Protein  (127.5k)", ha="center", va="center", fontsize=6.6, fontweight="bold", color="#6B21A8")
    box(ax, 101.2, 59.6, 13.8, 8.6, fc="#FFFFFF", ec="#A855F7", lw=0.95, r=0.8, shadow=False)
    ax.text(108.1, 63.9, "$SE(3)$ Pose Attention\n$K{=}12$ RNA clouds+poses",
            ha="center", va="center", fontsize=5.9, fontweight="bold", color="#6B21A8", linespacing=1.3)
    box(ax, 101.2, 50.6, 13.8, 7.6, fc="#FFFFFF", ec="#A855F7", lw=0.95, r=0.8, shadow=False)
    ax.text(108.1, 54.4, "Trunk $147\\to96\\to64$\n+ Candidate Competition",
            ha="center", va="center", fontsize=5.9, fontweight="bold", color="#6B21A8", linespacing=1.3)
    badge(ax, 108.1, 47.6, "$\\mathbf{u}_{i,c} \\in \\mathbb{R}^{64}$",
          fc="#F3E8FF", ec="#9333EA", tc="#581C87", fs=6.6)
    ax.text(108.1, 44.4, "RNA  (15.9k)", ha="center", va="center", fontsize=6.6, fontweight="bold", color="#6B21A8")
    box(ax, 101.2, 36.6, 13.8, 6.6, fc="#FFFFFF", ec="#C084FC", lw=0.95, r=0.8, shadow=False)
    ax.text(108.1, 39.9, "Pool + MLP $83\\to24\\to32$",
            ha="center", va="center", fontsize=5.9, fontweight="bold", color="#6B21A8", linespacing=1.3)
    badge(ax, 108.1, 33.9, "$\\mathbf{u}_{i,c} \\in \\mathbb{R}^{32}$",
          fc="#F3E8FF", ec="#9333EA", tc="#581C87", fs=6.6)

    # Step 4: Two-Way Split (Site Context Delta h  +  Candidate Fit Delta l)
    box(ax, 119.2, 55.2, 21.6, 20.0, fc="#FEF2F2", ec="#EF4444", lw=1.3)
    badge(ax, 130.0, 72.6, "4a. Site Shift $\\Delta\\mathbf{h}_i$", fc="#FEE2E2", ec="#DC2626", tc="#991B1B", fs=7.5)
    ax.text(130.0, 65.2,
            "Belief-weighted pool\n$\\sum_c q_{i,c}\\mathbf{u}_{i,c} \\to \\Delta\\mathbf{h}_i \\in \\mathbb{R}^{128}$",
            ha="center", va="center", fontsize=6.9, color="#7F1D1D", linespacing=1.35)
    badge(ax, 130.0, 58.0, "→ Frozen MPNN GNN", fc="#FFFFFF", ec="#DC2626", tc="#991B1B", fs=6.9)

    box(ax, 119.2, 32.0, 21.6, 19.6, fc="#ECFEFF", ec="#06B6D4", lw=1.3)
    badge(ax, 130.0, 49.0, "4b. Candidate Fit $\\Delta\\boldsymbol{\\ell}_{i,c}$", fc="#CFFAFE", ec="#0891B2", tc="#155E75", fs=7.4)
    ax.text(130.0, 41.8,
            "Zero-mean contrast\n$\\mathbf{u}_{i,c} - \\bar{\\mathbf{u}}_i \\to \\Delta\\boldsymbol{\\ell}_{i,c}$",
            ha="center", va="center", fontsize=6.9, color="#164E63", linespacing=1.35)
    badge(ax, 130.0, 34.8, "$\\boldsymbol{\\ell}_i = \\boldsymbol{\\ell}_i^{\\mathrm{prior}}(\\Delta\\mathbf{h}) + \\Delta\\boldsymbol{\\ell}_i$",
          fc="#FFFFFF", ec="#0891B2", tc="#155E75", fs=6.9)

    arrow(ax, 71.7, 53.5, 74.3, 53.5, color="#2563EB")
    arrow(ax, 97.2, 53.5, 99.8, 53.5, color="#EA580C")
    arrow(ax, 116.4, 57.5, 119.0, 64.0, color="#9333EA", rad=-0.12)
    arrow(ax, 116.4, 48.0, 119.0, 42.0, color="#9333EA", rad=0.12)
    arrow(ax, 130.0, 55.0, 130.0, 51.8, color="#DC2626")

    # =========================================================================
    # PANEL C (Bottom Full Strip: y = 1.8 .. 26.8): TWO-ROUND RECIPROCAL LOOP
    # =========================================================================
    ax.text(1.8, 26.2, "c   Two-round soft probability exchange resolves cross-chain decoding-order bias",
            fontsize=10.8, fontweight="bold", color="#0F172A", va="center")
    box(ax, 1.5, 1.8, 141.0, 22.0, fc="#F8FAFC", ec="#CBD5E1", lw=1.15, shadow=False)

    # C1: Groove De-Biasing
    box(ax, 3.5, 3.8, 37.5, 18.0, fc="#FFFFFF", ec="#94A3B8", lw=1.15)
    badge(ax, 22.25, 19.3, "Stage 1: Groove De-Biasing (r = 0)", fc="#E2E8F0", ec="#64748B", tc="#0F172A", fs=7.5)
    ax.text(22.25, 11.4,
            "Protein reads bare RNA $\\mathrm{PO}_4^-$ backbone first,\n"
            "clearing repulsive Asp/Glu bias ($16.3\\% \\to 8.0\\%$)\n"
            "before RNA forms its initial belief $\\mathbf{q}_R^{(0)}$.",
            ha="center", va="center", fontsize=7.2, color="#334155", linespacing=1.38)

    # C2: 2-Round Reciprocal Soft Mean-Field
    box(ax, 45.5, 3.8, 51.5, 18.0, fc="#FFFBEB", ec="#D97706", lw=1.35)
    badge(ax, 71.25, 19.3, "Stage 2: Synchronous Soft-Cloud Exchange (2 Rounds)",
          fc="#FDE68A", ec="#B45309", tc="#78350F", fs=7.5)

    box(ax, 48.2, 8.2, 18.8, 6.8, fc="#EFF6FF", ec="#2563EB", lw=1.05, r=0.9, shadow=False)
    ax.text(57.6, 11.6, "Protein Cloud $\\mathbf{q}_P^{(r)}$\n(soft rotamers)",
            ha="center", va="center", fontsize=7.2, fontweight="bold", color="#1E3A8A")

    box(ax, 75.5, 8.2, 18.8, 6.8, fc="#FEF2F2", ec="#DC2626", lw=1.05, r=0.9, shadow=False)
    ax.text(84.9, 11.6, "RNA Cloud $\\mathbf{q}_R^{(r)}$\n(soft bases + stems)",
            ha="center", va="center", fontsize=7.2, fontweight="bold", color="#991B1B")

    arrow(ax, 67.3, 13.0, 75.2, 13.0, color="#2563EB", lw=1.6, rad=-0.22)
    arrow(ax, 75.2, 10.2, 67.3, 10.2, color="#DC2626", lw=1.6, rad=-0.22)
    ax.text(71.25, 5.5, "Damped update ($\\alpha{=}0.65$) aligns both chains before locking in any letter",
            ha="center", va="center", fontsize=6.35, color="#78350F", fontweight="bold")

    # C3: Step-by-Step Autoregressive Rollout + Local Polish
    box(ax, 101.5, 3.8, 39.0, 18.0, fc="#F0FDF4", ec="#16A34A", lw=1.35)
    badge(ax, 121.0, 19.3, "Stage 3: Causal Design + Local Polish",
          fc="#BBF7D0", ec="#15803D", tc="#14532D", fs=7.5)
    ax.text(121.0, 11.4,
            "Decode step by step in any causal order:\n"
            "earlier sites use committed letters, future sites keep $\\mathbf{q}^{(2)}$,\n"
            "and each site runs 2 self-consistent steps before sampling.",
            ha="center", va="center", fontsize=7.1, color="#14532D", linespacing=1.38)

    arrow(ax, 41.3, 12.8, 45.2, 12.8, color="#475569", lw=1.9)
    arrow(ax, 97.3, 12.8, 101.2, 12.8, color="#B45309", lw=1.9)

    fig.savefig(OUT_DIR / "fig1_architecture.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig1_architecture.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved redesigned clean fig1_architecture.pdf & .png")


if __name__ == "__main__":
    build_fig1()
