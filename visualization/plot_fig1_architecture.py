"""Generate Figure 1: Publication-grade PRMPNN Paradigm, Unified Dueling Architecture & Reciprocal Iteration Diagram."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_DIR = Path(__file__).resolve().parents[1] / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "stixsans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def card(ax, x, y, w, h, fc="#FFFFFF", ec="#CBD5E1", lw=1.2, r=1.4, z=2, shadow=True):
    if shadow:
        ax.add_patch(FancyBboxPatch(
            (x + 0.25, y - 0.28), w, h,
            boxstyle=f"round,pad=0.0,rounding_size={r}",
            fc="#E2E8F0", ec="none", alpha=0.65, zorder=z - 1,
        ))
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        fc=fc, ec=ec, lw=lw, zorder=z,
    )
    ax.add_patch(p)
    return p


def pill(ax, x, y, text, fc="#F1F5F9", ec="#94A3B8", tc="#1E293B", fs=7.2, weight="bold", z=6, pad=0.30, ha="center"):
    ax.text(
        x, y, text, ha=ha, va="center", fontsize=fs, color=tc, fontweight=weight, zorder=z,
        bbox=dict(boxstyle=f"round,pad={pad},rounding_size=0.55", fc=fc, ec=ec, lw=0.85),
    )


def arrow(ax, x1, y1, x2, y2, color="#334155", lw=1.55, rad=0.0, style="-|>", ms=11.5, ls="-", z=5):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2),
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle=style, mutation_scale=ms,
        color=color, lw=lw, linestyle=ls, zorder=z,
    ))


def build_fig1():
    fig, ax = plt.subplots(figsize=(14.6, 9.8), dpi=300)
    ax.set_xlim(0, 146)
    ax.set_ylim(0, 98)
    ax.axis("off")

    # =========================================================================
    # BAND A (y = 75.5 .. 96.5): PARADIGM COMPARISON
    # =========================================================================
    ax.text(1.5, 95.6, "a   Paradigm shift for data-scarce cross-molecular inverse folding",
            fontsize=11.0, fontweight="bold", color="#0F172A", ha="left", va="center")

    # Card A1: Blind Single-Chain Priors
    card(ax, 1.5, 76.2, 45.0, 17.4, fc="#F8FAFC", ec="#94A3B8", lw=1.15)
    pill(ax, 24.0, 91.5, "1. Independent Frozen Priors", fc="#E2E8F0", ec="#64748B", tc="#1E293B", fs=7.5)
    ax.text(24.0, 87.7, "ProteinMPNN  +  RNA-MPNN  (partner-blind)", ha="center", va="center",
            fontsize=8.0, fontweight="bold", color="#334155")
    ax.text(24.0, 82.7,
            "• Preserves single-chain fold & RNA stem grammar\n"
            "• Treats polyanionic RNA groove as bulk water:\n"
            "   2.6× acidic D/E hallucination  &  order-blind guesses",
            ha="center", va="center", fontsize=7.3, color="#475569", linespacing=1.36)
    pill(ax, 24.0, 78.1, "Zero cross-interface physics", fc="#FEE2E2", ec="#EF4444", tc="#991B1B", fs=7.0)

    # Card A2: Scratch-Retrained Monoliths
    card(ax, 49.0, 76.2, 45.0, 17.4, fc="#F8FAFC", ec="#94A3B8", lw=1.15)
    pill(ax, 71.5, 91.5, "2. Scratch-Retrained Monoliths", fc="#E2E8F0", ec="#64748B", tc="#1E293B", fs=7.5)
    ax.text(71.5, 87.7, "NA-MPNN (2.29M) / LigandMPNN (2.62M)", ha="center", va="center",
            fontsize=8.0, fontweight="bold", color="#334155")
    ax.text(71.5, 82.7,
            "• Discards mature priors; trains millions of weights\n"
            "• Starved on ~1.6k non-redundant protein–RNA complexes:\n"
            "   overfits pockets & degrades RNA recovery (−10.8 pp)",
            ha="center", va="center", fontsize=7.3, color="#475569", linespacing=1.36)
    pill(ax, 71.5, 78.1, "Severe small-data prior forgetting", fc="#FEF3C7", ec="#D97706", tc="#92400E", fs=7.0)

    # Card A3: PRMPNN Unified Reciprocal Adapter
    card(ax, 96.5, 76.2, 48.0, 17.4, fc="#FFFBEB", ec="#D97706", lw=1.6)
    pill(ax, 120.5, 91.5, "3. PRMPNN (Ours — 31,812 params)", fc="#FDE68A", ec="#B45309", tc="#78350F", fs=7.6)
    ax.text(120.5, 87.7, "100% Frozen Priors + Unified Reciprocal Field", ha="center", va="center",
            fontsize=8.1, fontweight="bold", color="#7C2D12")
    ax.text(120.5, 82.7,
            "• Identity-neutral backbone only (zero atom leakage)\n"
            "• Single conformer-physics trunk → Dueling (Δh, Δℓ)\n"
            "• Two-level soft mean-field + local self-consistency",
            ha="center", va="center", fontsize=7.3, color="#451A03", linespacing=1.36)
    pill(ax, 120.5, 78.1, "11/12 Test conditions sig.  |  Order-invariant", fc="#DCFCE7", ec="#16A34A", tc="#14532D", fs=7.0)

    # =========================================================================
    # BAND B (y = 30.2 .. 73.2): UNIFIED DUELING ARCHITECTURE (EXACT DATAFLOW)
    # =========================================================================
    ax.text(1.5, 72.8,
            "b   Unified conformer-physics encoder & Dueling readout  (symmetric per polymer: 15,906 params × 2 = 31,812 trainable params)",
            fontsize=10.8, fontweight="bold", color="#0F172A", ha="left", va="center")

    card(ax, 1.5, 30.2, 143.0, 40.6, fc="#FFFFFF", ec="#CBD5E1", lw=1.1, shadow=False)

    # --- Column 1: Identity-Neutral Frames & Conformer Placement (x = 3.0 .. 30.5) ---
    card(ax, 3.0, 50.8, 27.5, 18.0, fc="#EFF6FF", ec="#3B82F6", lw=1.2)
    ax.text(16.75, 66.7, "① Identity-Neutral Input", ha="center", va="center",
            fontsize=8.2, fontweight="bold", color="#1E3A8A")
    ax.text(16.75, 63.0, "Protein: {N, Cα, C, O} + virtual Cβ*\nFrame $(\\mathbf{o}_i^P, \\mathbf{R}_i^P) \\in SO(3)$",
            ha="center", va="center", fontsize=7.1, color="#1E40AF", linespacing=1.30)
    ax.text(16.75, 57.8, "RNA: 12 sugar–phosphate atoms\nRibose frame $(\\mathbf{o}_j^R, \\mathbf{R}_j^R)$, stem $w_{\\mathrm{pair}}$",
            ha="center", va="center", fontsize=7.1, color="#991B1B", linespacing=1.30)
    pill(ax, 16.75, 53.0, "No sidechain / base-ring coords", fc="#DBEAFE", ec="#2563EB", tc="#1E3A8A", fs=6.7)

    card(ax, 3.0, 32.0, 27.5, 16.4, fc="#F0FDF4", ec="#22C55E", lw=1.2)
    ax.text(16.75, 46.3, "② Multi-Conformer Placement", ha="center", va="center",
            fontsize=8.2, fontweight="bold", color="#14532D")
    ax.text(16.75, 41.6,
            "$\\mathbf{x}_{i,c,m,a} = \\mathbf{o}_i + \\mathbf{R}_i \\,\\boldsymbol{\\xi}_{c,m,a}$\n"
            "Protein: $V{=}20 \\times M{=}8$ rotamers\n"
            "RNA: $V{=}4 \\times M{=}3$ base templates",
            ha="center", va="center", fontsize=7.1, color="#166534", linespacing=1.32)
    pill(ax, 16.75, 34.3, "Steric sieve < 2.35 Å → valid $\\mathcal{V}_{i,c}$", fc="#DCFCE7", ec="#16A34A", tc="#14532D", fs=6.7)

    arrow(ax, 16.75, 50.6, 16.75, 48.6, color="#2563EB", lw=1.5)

    # --- Column 2: Unified Physical-Geometric Tensors (x = 34.0 .. 68.5) ---
    card(ax, 34.0, 32.0, 34.5, 36.8, fc="#FFF7ED", ec="#EA580C", lw=1.3)
    ax.text(51.25, 66.7, "③ Reciprocal Physical Field", ha="center", va="center",
            fontsize=8.4, fontweight="bold", color="#7C2D12")
    ax.text(51.25, 64.1, "(active interface sites $g_i^{\\mathrm{iface}} > 0.05$)",
            ha="center", va="center", fontsize=6.9, color="#9A3412")

    # Sub-box: 24-dim Z
    card(ax, 35.4, 44.8, 31.7, 17.4, fc="#FFFFFF", ec="#FB923C", lw=1.0, r=1.0, shadow=False)
    ax.text(51.25, 60.3, "Candidate × Conformer $\\tilde{\\mathbf{Z}}_{i,c,m} \\in \\mathbb{R}^{24}$",
            ha="center", va="center", fontsize=7.4, fontweight="bold", color="#9A3412")
    ax.text(36.4, 53.3,
            "• Ch 0–8: Partner neutral-backbone physics\n"
            "   (contact$/\\sqrt{S_c}$, clash, Coulomb, ESP, dir. H-bond)\n"
            "• Ch 9–17: Belief-weighted partner cloud $\\mathbf{q}^{\\mathrm{partner}}$\n"
            "   ($\\Phi_{\\mathrm{PO}_4}{\\cdot}Q_{\\mathrm{formal}}$ on Prot; bidentate H-bond on RNA)\n"
            "• Ch 18–23: Coplanar $\\pi$/cation–$\\pi$, certainty, WC",
            ha="left", va="center", fontsize=6.35, color="#334155", linespacing=1.30)
    pill(ax, 51.25, 46.3, "Shared RMS scale [1, 24] (zero class bias)", fc="#FFEDD5", ec="#EA580C", tc="#7C2D12", fs=6.45)

    # Sub-box: 31-dim g_i
    card(ax, 35.4, 33.3, 31.7, 10.0, fc="#FFFFFF", ec="#FB923C", lw=1.0, r=1.0, shadow=False)
    ax.text(51.25, 41.5, "Pocket Geometry $\\tilde{\\mathbf{g}}_i \\in \\mathbb{R}^{31}$",
            ha="center", va="center", fontsize=7.4, fontweight="bold", color="#9A3412")
    ax.text(51.25, 36.9,
            "5-center RBFs + 3D frame cosines $(\\mathbf{e}_{1..3}, \\mathbf{u}^{\\mathrm{cb}})$\n"
            "to partner $\\mathrm{PO}_4$/ribose/mainchain + burial + $e_i^{\\mathrm{stem}}$",
            ha="center", va="center", fontsize=6.4, color="#334155", linespacing=1.30)

    arrow(ax, 30.7, 58.5, 33.8, 40.5, color="#475569", lw=1.4, rad=-0.10)
    arrow(ax, 30.7, 40.2, 33.8, 53.0, color="#16A34A", lw=1.5, rad=0.10)

    # --- Column 3: Conformer Attention & Shared Candidate Trunk (x = 72.0 .. 103.0) ---
    card(ax, 72.0, 32.0, 31.0, 36.8, fc="#FAF5FF", ec="#9333EA", lw=1.3)
    ax.text(87.5, 66.7, "④ Shared Candidate Trunk", ha="center", va="center",
            fontsize=8.4, fontweight="bold", color="#581C87")

    card(ax, 73.4, 54.4, 28.2, 9.8, fc="#FFFFFF", ec="#C084FC", lw=1.0, r=1.0, shadow=False)
    ax.text(87.5, 62.2, "ConformerPool  (626 params)", ha="center", va="center",
            fontsize=7.3, fontweight="bold", color="#6B21A8")
    ax.text(87.5, 57.9,
            "$\\alpha_{i,c,m} = \\mathrm{softmax}_{\\mathcal{V}}(s_\\theta(\\tilde{\\mathbf{Z}})/\\tau)$\n"
            "Attn + peak pool → $\\overline{\\mathbf{z}}_{i,c} \\in \\mathbb{R}^{24}$",
            ha="center", va="center", fontsize=6.8, color="#334155", linespacing=1.30)

    card(ax, 73.4, 33.6, 28.2, 18.6, fc="#FFFFFF", ec="#C084FC", lw=1.0, r=1.0, shadow=False)
    ax.text(87.5, 50.1, "Unified MLP Trunk (2,816 params)", ha="center", va="center",
            fontsize=7.2, fontweight="bold", color="#6B21A8")
    ax.text(87.5, 43.9,
            "Concat $\\mathbb{R}^{83}$ per candidate $c$:\n"
            "$[\\,\\overline{\\mathbf{z}}_{i,c}\\;;\\; \\overline{\\mathbf{z}}_{i,c}{-}\\bar{\\mathbf{z}}_i\\;;\\; "
            "\\mathbf{c}_{i,c}^{\\mathrm{prior}}(4)\\;;\\; \\tilde{\\mathbf{g}}_i(31)\\,]$\n"
            "$83 \\;\\longrightarrow\\; 24 \\;\\longrightarrow\\; 32$  (SiLU)",
            ha="center", va="center", fontsize=6.75, color="#334155", linespacing=1.36)
    pill(ax, 87.5, 36.1, "Unified state $\\mathbf{u}_{i,c} \\in \\mathbb{R}^{32}$", fc="#F3E8FF", ec="#9333EA", tc="#581C87", fs=7.0)

    arrow(ax, 68.7, 54.5, 73.2, 59.0, color="#EA580C", lw=1.5)
    arrow(ax, 68.7, 38.0, 73.2, 42.5, color="#EA580C", lw=1.4)
    arrow(ax, 87.5, 54.2, 87.5, 52.4, color="#9333EA", lw=1.5)

    # --- Column 4: Dueling Readouts + Frozen MPNN Injection (x = 106.8 .. 143.0) ---
    card(ax, 106.8, 51.2, 36.0, 17.6, fc="#FEF2F2", ec="#DC2626", lw=1.35)
    ax.text(124.8, 66.7, "⑤a  Dueling Node-State Head", ha="center", va="center",
            fontsize=8.1, fontweight="bold", color="#991B1B")
    ax.text(124.8, 64.1, "(2,064 + 10,368 = 12,432 params, zero-init)",
            ha="center", va="center", fontsize=6.65, color="#B91C1C")
    ax.text(124.8, 58.9,
            "$\\overline{\\mathbf{u}}_i = [\\sum_c q_{i,c}\\mathbf{u}_{i,c}\\;;\\; \\mathrm{mean}_c\\,\\mathbf{u}_{i,c}\\;;\\; W_n\\mathrm{LN}(\\mathbf{h}_i^{(0)})]$\n"
            "$\\Delta\\mathbf{h}_i = m_i^{(h)}\\, c_i \\tanh(W_h\\overline{\\mathbf{u}}_i / c_i) \\in \\mathbb{R}^{128}$",
            ha="center", va="center", fontsize=6.85, color="#1E293B", linespacing=1.35)
    pill(ax, 124.8, 53.3, "Injects $\\mathbf{h}^{(0)} + \\Delta\\mathbf{h}$ into Frozen 3-Layer GNN",
         fc="#FEE2E2", ec="#DC2626", tc="#7F1D1D", fs=6.65)

    card(ax, 106.8, 32.0, 36.0, 16.8, fc="#ECFEFF", ec="#0891B2", lw=1.35)
    ax.text(124.8, 46.8, "⑤b  Dueling Candidate-Contrast Head", ha="center", va="center",
            fontsize=8.1, fontweight="bold", color="#155E75")
    ax.text(124.8, 44.3, "(32 params, zero-init, zero-mean across $c$)",
            ha="center", va="center", fontsize=6.65, color="#0E7490")
    ax.text(124.8, 39.3,
            "$r_{i,c} = \\mathbf{w}_\\ell^\\top (\\mathbf{u}_{i,c} - \\frac{1}{V}\\sum_{c'}\\mathbf{u}_{i,c'})$\n"
            "$\\Delta\\boldsymbol{\\ell}_{i,c} = m_i^{(\\ell)}\\, b_\\ell \\tanh((r_{i,c} - \\bar{r}_i)/b_\\ell)$",
            ha="center", va="center", fontsize=6.85, color="#1E293B", linespacing=1.35)
    pill(ax, 124.8, 34.0, "Fuses $\\boldsymbol{\\ell}_i = \\boldsymbol{\\ell}_i^{\\mathrm{prior}}(\\Delta\\mathbf{h}) + \\Delta\\boldsymbol{\\ell}_i$",
         fc="#CFFAFE", ec="#0891B2", tc="#164E63", fs=6.75)

    arrow(ax, 101.8, 38.5, 106.6, 58.5, color="#9333EA", lw=1.55, rad=-0.10)
    arrow(ax, 101.8, 36.1, 106.6, 39.2, color="#9333EA", lw=1.55, rad=0.05)
    arrow(ax, 136.5, 51.0, 136.5, 49.0, color="#DC2626", lw=1.6)
    pill(ax, 123.5, 50.0, "intra-chain GNN propagation → $\\boldsymbol{\\ell}^{\\mathrm{prior}}(\\Delta\\mathbf{h})$",
         fc="#FFF1F2", ec="#F43F5E", tc="#881337", fs=6.25, pad=0.20)

    # =========================================================================
    # BAND C (y = 1.6 .. 27.6): TWO-LEVEL RECIPROCAL BELIEF ITERATION
    # =========================================================================
    ax.text(1.5, 27.0,
            "c   Two-level reciprocal inference & aligned unrolled training  (resolving cross-chain chicken-and-egg order bias)",
            fontsize=10.8, fontweight="bold", color="#0F172A", ha="left", va="center")

    card(ax, 1.5, 1.8, 143.0, 23.4, fc="#F8FAFC", ec="#94A3B8", lw=1.1, shadow=False)

    # Stage C1: Step 0 Initialization
    card(ax, 3.0, 3.6, 27.5, 19.8, fc="#FFFFFF", ec="#64748B", lw=1.15)
    pill(ax, 16.75, 21.3, "Init: Groove De-Hallucination", fc="#E2E8F0", ec="#475569", tc="#0F172A", fs=6.9)
    ax.text(16.75, 13.4,
            "1. Frozen priors give $\\mathbf{q}_P^{\\mathrm{init}}, \\mathbf{q}_R^{\\mathrm{init}}$\n"
            "2. Protein reads neutral RNA $\\mathrm{PO}_4^-$\n"
            "   → $\\mathbf{q}_P^{(0)}$ suppresses D/E hallucination\n"
            "3. RNA reads adapted $\\mathbf{q}_P^{(0)} \\to \\mathbf{q}_R^{(0)}$",
            ha="center", va="center", fontsize=6.75, color="#334155", linespacing=1.35)
    pill(ax, 16.75, 5.6, "Eliminates acidic groove bias", fc="#F1F5F9", ec="#64748B", tc="#334155", fs=6.5)

    # Stage C2: Global Soft Mean-Field Co-Refinement (R = 2 rounds)
    card(ax, 34.0, 3.6, 51.0, 19.8, fc="#FFFBEB", ec="#D97706", lw=1.35)
    pill(ax, 59.5, 21.3, "Level 1: Global Soft Mean-Field (R = 2 Synchronous Rounds)",
         fc="#FDE68A", ec="#B45309", tc="#78350F", fs=6.9)

    card(ax, 36.0, 12.2, 19.5, 6.0, fc="#EFF6FF", ec="#2563EB", lw=1.0, r=0.9, shadow=False)
    ax.text(45.75, 15.2, "Protein Soft Belief $\\mathbf{q}_P^{(r)}$\n3D rotamer cloud",
            ha="center", va="center", fontsize=6.75, fontweight="bold", color="#1E3A8A")

    card(ax, 63.5, 12.2, 19.5, 6.0, fc="#FEF2F2", ec="#DC2626", lw=1.0, r=0.9, shadow=False)
    ax.text(73.25, 15.2, "RNA Soft Belief $\\mathbf{q}_R^{(r)}$\n3D base + WC cloud",
            ha="center", va="center", fontsize=6.75, fontweight="bold", color="#991B1B")

    arrow(ax, 55.8, 16.4, 63.2, 16.4, color="#2563EB", lw=1.45, rad=-0.20)
    arrow(ax, 63.2, 14.0, 55.8, 14.0, color="#DC2626", lw=1.45, rad=-0.20)
    ax.text(59.5, 18.4, "$\\mathbf{q}_P^{(r-1)}$", ha="center", va="center", fontsize=6.8, color="#1D4ED8", fontweight="bold")
    ax.text(59.5, 11.9, "$\\mathbf{q}_R^{(r-1)}$", ha="center", va="center", fontsize=6.8, color="#B91C1C", fontweight="bold")

    ax.text(59.5, 7.2,
            "Damped update ($\\alpha{=}0.65$, annealed $\\tau_r$):  "
            "$\\mathbf{q}^{(r)} = (1{-}\\alpha)\\mathbf{q}^{(r-1)} + \\alpha\\,\\mathrm{softmax}((\\boldsymbol{\\ell}^{\\mathrm{prior}}(\\Delta\\mathbf{h}^{(r)}) + \\Delta\\boldsymbol{\\ell}^{(r)})/\\tau_r)$\n"
            "MPNN forward edges stay sequence-free → zero cyclic echo & order-invariant beliefs",
            ha="center", va="center", fontsize=5.95, color="#451A03", linespacing=1.34)

    # Stage C3: Rank-Causal Rollout + Local Self-Consistency (K = 2 steps)
    card(ax, 88.5, 3.6, 54.3, 19.8, fc="#F0FDF4", ec="#16A34A", lw=1.35)
    pill(ax, 115.65, 21.3, "Level 2: Causal Rollout + Local Self-Consistency (K = 2 Steps/Site)",
         fc="#BBF7D0", ec="#15803D", tc="#14532D", fs=6.85)
    ax.text(90.3, 13.5,
            "At causal decode rank $t$ (active site $i$):\n"
            "• Earlier positions ($<t$): pinned to committed $\\mathrm{onehot}(\\hat{s}_{<t})$\n"
            "• Future positions ($>t$): retain global soft beliefs $\\mathbf{q}^{(2)}$ (zero future leakage)\n"
            "• Local loop ($k{=}1,2$): $\\mathbf{q}_i^{(k-1)} \\mapsto (\\Delta\\mathbf{h}_i^{(k)}, \\Delta\\boldsymbol{\\ell}_i^{(k)}) "
            "\\mapsto \\boldsymbol{\\ell}_i^{(k)} \\mapsto \\mathbf{q}_i^{(k)} \\to$ commit $\\hat{s}_i$",
            ha="left", va="center", fontsize=6.45, color="#14532D", linespacing=1.36)
    pill(ax, 115.65, 5.6, "Unrolled identically in training (exact causal prefix + round monotonicity)",
         fc="#DCFCE7", ec="#16A34A", tc="#14532D", fs=6.35)

    arrow(ax, 30.7, 13.5, 33.8, 13.5, color="#475569", lw=1.65)
    arrow(ax, 85.2, 13.5, 88.3, 13.5, color="#B45309", lw=1.65)

    fig.savefig(OUT_DIR / "fig1_architecture.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig1_architecture.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved polished fig1_architecture.pdf & .png")


if __name__ == "__main__":
    build_fig1()
