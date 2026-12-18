"""Generate Figure 3: Dueling Orthogonal Synergy, Reciprocal Iteration Trajectory & Decoding-Order Invariance."""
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


def build_fig3():
    abl = json.loads((ROOT / "results/experiments/ablation_study.json").read_text(encoding="utf-8"))["summary"]
    itd = json.loads((ROOT / "results/experiments/iteration_dynamics.json").read_text(encoding="utf-8"))
    raw_ts = json.loads((ROOT / "results/benchmark/TEST_SUMMARY.json").read_text(encoding="utf-8"))
    tsum = raw_ts.get("summary", raw_ts)

    fig = plt.figure(figsize=(14.2, 7.5), dpi=300)
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.14, 1.0], height_ratios=[1.05, 0.98], wspace=0.28, hspace=0.40)

    # =========================================================================
    # PANEL A (Left full height): Single-Checkpoint Mechanism Ablations
    # =========================================================================
    ax_a = fig.add_subplot(gs[:, 0])
    items = [
        ("full_prmpnn", "Full PRMPNN  (Site Δh + Candidate Δℓ + 2-level iter.)"),
        ("protein_no_cross_pose_attention", "− Cross-chain pose attention  (in-context lesion)"),
        ("single_pass_no_iter", "− Two-level iteration  (combined single-pass)"),
        ("no_conformer_peak_pool", "− Conformer peak pooling"),
        ("hard_sterics_no_soft_gate", "− Soft steric gating  (hard clash cutoffs)"),
        ("dueling_logit_only", "Candidate fit Δℓ only  (no chain-wide Δh)"),
        ("dueling_node_only", "Site context Δh only  (no candidate contrast Δℓ)"),
        ("protein_no_candidate_competition", "− Candidate competition  (in-context lesion)"),
    ]
    y = np.arange(len(items))[::-1]
    h = 0.36
    p_vals = [abl[f"{k}/protein"]["interface_5A"]["delta_pp"] for k, _ in items]
    r_vals = [abl[f"{k}/rna"]["interface_5A"]["delta_pp"] for k, _ in items]

    ax_a.axvline(0, color="#64748B", lw=1.0, ls="--")
    ax_a.barh(y + h / 2, p_vals, h, color=["#1D4ED8" if i == 0 else "#60A5FA" for i in range(len(items))],
              edgecolor="#1E3A8A", lw=0.9, label="Protein 5Å gain (pp)")
    ax_a.barh(y - h / 2, r_vals, h, color=["#DC2626" if i == 0 else "#F87171" for i in range(len(items))],
              edgecolor="#7F1D1D", lw=0.9, label="RNA 5Å gain (pp)")

    for yi, pv, rv in zip(y, p_vals, r_vals):
        ax_a.text(max(pv, 0) + 0.14, yi + h / 2, f"{pv:+.2f}", va="center", ha="left", fontsize=6.9, color="#1E3A8A", fontweight="bold")
        ax_a.text(max(rv, 0) + 0.14, yi - h / 2, f"{rv:+.2f}", va="center", ha="left", fontsize=6.9, color="#991B1B", fontweight="bold")

    ax_a.set_yticks(y)
    ax_a.set_yticklabels([lbl for _, lbl in items], fontsize=7.8)
    ax_a.set_xlim(-0.8, max(p_vals) + 1.8)
    ax_a.set_xlabel("Test-205 Interface Gain over Frozen Prior (pp)", fontsize=8.5, fontweight="bold")
    ax_a.legend(frameon=False, fontsize=7.8, loc="lower right")
    ax_a.set_title("a   Component lesions & orthogonal Dueling decomposition",
                   loc="left", fontsize=9.8, fontweight="bold", pad=8)

    # =========================================================================
    # PANEL B (Top Right): Round-by-Round NLL & Charge De-Hallucination Trajectory
    # =========================================================================
    ax_b = fig.add_subplot(gs[0, 1])
    traj = itd["trajectory_summary"]
    nat_pct = itd["native_protein_interface_pct"]
    stages = ["frozen_prior", "round_0", "round_1", "round_2", "final_rollout"]
    s_labels = ["Frozen\nPrior", "Init\n(r=0)", "Global\nRound 1", "Global\nRound 2", "Causal +\nLocal (K=2)"]
    sx = np.arange(len(stages))

    de_prob = [traj[s]["p_de_prob"] for s in stages]
    krh_prob = [traj[s]["p_krh_prob"] for s in stages]
    p_nll = [-traj[s]["p_ll"] for s in stages]

    ax_b2 = ax_b.twinx()
    ax_b2.spines["top"].set_visible(False)

    l1 = ax_b.plot(sx, krh_prob, "-o", color="#1D4ED8", lw=2.1, markersize=5.8, label="Predicted Basic K/R/H (%)")
    l2 = ax_b.plot(sx, de_prob, "-s", color="#DC2626", lw=2.1, markersize=5.8, label="Predicted Acidic D/E (%)")
    ax_b.axhline(nat_pct["basic_KRH_pct"], color="#1D4ED8", lw=0.95, ls=":")
    ax_b.axhline(nat_pct["acidic_DE_pct"], color="#DC2626", lw=0.95, ls=":")
    ax_b.text(4.02, nat_pct["basic_KRH_pct"] + 0.5, f"Native K/R/H ({nat_pct['basic_KRH_pct']:.1f}%)",
              fontsize=6.4, color="#1E3A8A", ha="right")
    ax_b.text(4.02, nat_pct["acidic_DE_pct"] - 1.3, f"Native D/E ({nat_pct['acidic_DE_pct']:.1f}%)",
              fontsize=6.4, color="#991B1B", ha="right")

    l3 = ax_b2.plot(sx, p_nll, "--^", color="#059669", lw=1.9, markersize=5.6, label="Interface NLL (nats) ↓")

    ax_b.set_xticks(sx)
    ax_b.set_xticklabels(s_labels, fontsize=7.5)
    ax_b.set_ylim(3.5, 24.5)
    ax_b2.set_ylim(1.75, 2.18)
    ax_b.set_ylabel("Interface Marginal Prob (%)", fontsize=8.1, fontweight="bold")
    ax_b2.set_ylabel("Interface NLL (nats) ↓", fontsize=8.0, fontweight="bold", color="#065F46")

    lines = l1 + l2 + l3
    ax_b.legend(lines, [l.get_label() for l in lines], frameon=False, fontsize=6.8, loc="center right")
    ax_b.set_title("b   Groove de-hallucination & likelihood trajectory across stages",
                   loc="left", fontsize=9.4, fontweight="bold", pad=8)

    # =========================================================================
    # PANEL C (Bottom Right): Decoding-Order Invariance Across All 4 Interface Orders
    # =========================================================================
    ax_c = fig.add_subplot(gs[1, 1])
    orders = [
        ("Joint\nRandom", "interface_region|joint|joint_random/protein", "interface_region|joint|joint_random/rna"),
        ("Joint\nAlternating", "interface_region|joint|alternating/protein", "interface_region|joint|alternating/rna"),
        ("Joint\nRNA-First", "interface_region|joint|rna_first/protein", "interface_region|joint|rna_first/rna"),
        ("Single-Chain\nPartner-Fixed", "interface_region|protein_only|protein_first/protein", "interface_region|rna_only|rna_first/rna"),
    ]
    ox = np.arange(len(orders))
    w = 0.25

    pg = [tsum[pk]["interface_5A"]["delta_pp"] for _, pk, _ in orders]
    rg_5a = [tsum[rk]["interface_5A"]["delta_pp"] for _, _, rk in orders]
    rg_4a = [tsum[rk]["base_readout_4A"]["delta_pp"] for _, _, rk in orders]

    ax_c.bar(ox - w, pg, w, color="#2563EB", edgecolor="#1E3A8A", lw=0.9, label="Protein 5Å gain (pp)")
    ax_c.bar(ox, rg_5a, w, color="#EF4444", edgecolor="#7F1D1D", lw=0.9, label="RNA 5Å gain (pp)")
    ax_c.bar(ox + w, rg_4a, w, color="#F59E0B", edgecolor="#78350F", lw=0.9, label="RNA 4Å hotspot gain (pp)")

    # data-driven significance stars: 95% CI excludes zero (corrected pipeline:
    # several RNA schedules are non-significant and must not be starred)
    sig_p = [tsum[pk]["interface_5A"]["ci95_pp"][0] > 0 for _, pk, _ in orders]
    sig_r5 = [tsum[rk]["interface_5A"]["ci95_pp"][0] > 0 for _, _, rk in orders]
    sig_r4 = [tsum[rk]["base_readout_4A"]["ci95_pp"][0] > 0 for _, _, rk in orders]
    for i in range(4):
        sp = "*" if sig_p[i] else ""
        s5 = "*" if sig_r5[i] else ""
        s4 = "*" if sig_r4[i] else ""
        ax_c.text(ox[i] - w, pg[i] + 0.18, f"+{pg[i]:.2f}{sp}", ha="center", va="bottom", fontsize=6.5, color="#1E3A8A", fontweight="bold")
        ax_c.text(ox[i], rg_5a[i] + 0.18, f"+{rg_5a[i]:.2f}{s5}", ha="center", va="bottom", fontsize=6.5, color="#991B1B", fontweight="bold")
        ax_c.text(ox[i] + w, rg_4a[i] + 0.18, f"+{rg_4a[i]:.2f}{s4}", ha="center", va="bottom", fontsize=6.5, color="#92400E", fontweight="bold")

    ax_c.set_xticks(ox)
    ax_c.set_xticklabels([lbl for lbl, _, _ in orders], fontsize=7.5)
    ax_c.set_ylim(0, 11.4)
    ax_c.set_ylabel("Paired Test-205 Gain (pp)", fontsize=8.1, fontweight="bold")
    ax_c.legend(frameon=False, fontsize=6.7, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.02))
    ax_c.set_title("c   Protein order-invariance across causal schedules (*95% CI excl. 0)",
                   loc="left", fontsize=9.4, fontweight="bold", pad=8)

    fig.savefig(OUT_DIR / "fig3_mechanism_iteration.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig3_mechanism_iteration.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig3_mechanism_iteration.pdf & .png")


if __name__ == "__main__":
    build_fig3()
