"""Biophysical localization ('where repairs happen') and decision-time counterfactual
channel attribution ('which interaction channels the repaired decisions causally depend on')."""
from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

from baselines.safe_rollout import ExternalBaselines
from data_pipeline.splits import SplitManifests
from data_pipeline.structures import read_complex
from data_pipeline.tasks import benchmark_seed, seed_for, task_for
from evaluation.readout_labels import load_labels
from prmpnn import design_complex
from prmpnn.chemistry import PROTEIN_ALPHABET, RNA_ALPHABET
from prmpnn.frames import virtual_cb
from prmpnn.inference import _one_site, batch_site_logits, decode, direct_prior, initialize, pin, prepare
from prmpnn.physics import ACTIVE_GATE, features
from . import contexts, setup, write

GROUP_NAMES = ["Basic (K/R/H)", "Acidic (D/E)", "Polar (N/Q/S/T/C)", "Aromatic (F/Y/W)", "Aliphatic (A/G/I/L/M/P/V)"]
AA_TO_GROUP = {}
for gi, (gname, letters) in enumerate([
    ("Basic (K/R/H)", "KRH"),
    ("Acidic (D/E)", "DE"),
    ("Polar (N/Q/S/T/C)", "NQSTC"),
    ("Aromatic (F/Y/W)", "FYW"),
    ("Aliphatic (A/G/I/L/M/P/V)", "AGILMPV"),
]):
    for ch in letters:
        AA_TO_GROUP[PROTEIN_ALPHABET.index(ch)] = gi

# Feature channel groups in PRMPNN's 24-dim interaction vector:
# Protein:
#   Electrostatics: ch 2 (bk coulomb), ch 3 (bk esp), ch 11 (exp coulomb), ch 12 (exp esp), ch 17 (PO4 pot * formal_q)
#   H-Bonding:      ch 4, 5, 6 (bk hd/ha/mm), ch 13, 14, 15 (exp hd/ha/mm)
#   Stacking/Arom:  ch 7 (bk arom), ch 16 (exp arom), ch 18 (coplanar ring/guanidinium stacking)
#   Steric/Volume:  ch 0, 1, 8 (bk soft/clash/feasible), ch 9, 10 (exp soft/clash), ch 21 (burial*rel_vol)
PROT_CHANNEL_GROUPS = {
    "Electrostatics & PO4 Potential": [2, 3, 11, 12, 17],
    "Directional H-Bonding": [4, 5, 6, 13, 14, 15],
    "Coplanar Aromatic & Cation-Pi": [7, 16, 18],
    "Steric Fit & Conformer Volume": [0, 1, 8, 9, 10, 21],
}
RNA_CHANNEL_GROUPS = {
    "Directional H-Bond & Bidentate": [4, 5, 6, 8, 13, 14, 15, 17],
    "Electrostatic Dipoles": [2, 3, 11, 12],
    "Coplanar Pi & Cation-Pi Stacking": [7, 16, 18],
    "Steric Pocket Fit": [0, 1, 9, 10],
    "Intra-RNA Base-Pair Compatibility": [21, 22],
}


def _ca_secondary_structure(ca: torch.Tensor, valid: torch.Tensor) -> list[str]:
    """Classify residue local backbone geometry into Helix / Extended-Sheet / Loop from CA trace."""
    n = len(ca)
    ss = ["Loop"] * n
    if n < 5:
        return ss
    ca_np = ca.detach().cpu().numpy()
    ok = valid.detach().cpu().numpy()
    for i in range(2, n - 2):
        if not (ok[i - 2 : i + 3].all()):
            continue
        d_i_i3 = float(np.linalg.norm(ca_np[i + 2] - ca_np[i - 1]))
        d_i_i4 = float(np.linalg.norm(ca_np[i + 2] - ca_np[i - 2]))
        if 4.7 <= d_i_i3 <= 5.8 and 5.4 <= d_i_i4 <= 6.8:
            ss[i] = "Helix"
        elif d_i_i4 >= 10.2:
            ss[i] = "Sheet"
    return ss


@torch.no_grad()
def main():
    args, model, priors, _ = setup(__doc__, extra=(
        ("--benchmark", dict(type=Path, required=True,
                             help="merged benchmark evaluation certifying the attribution trajectories")),
    ))
    benchmark = json.loads(args.benchmark.read_text())
    if benchmark.get("checkpoint_sha256") != args.checkpoint_sha256:
        raise ValueError("Benchmark does not originate from the same checkpoint")
    # Index the benchmark's first-seed interface joint_random global-scope rows:
    # their model fingerprints cover every designed position of the exact task
    # replayed below, so bitwise identity with the sealed trajectory is checkable
    # without storing sequences.
    from evaluation.metrics import unique_predictions
    certified = {}
    for row in unique_predictions(benchmark["records"]):
        if (row["region"] == "global" and row["seed"] == 20261190
                and row["condition"].startswith("interface_region|joint|joint_random/")):
            certified[(row["complex_id"], row["condition"].rsplit("/", 1)[-1])] = row["model_fp"]
    if not certified:
        raise ValueError("Benchmark carries no certifying interface joint_random rows")
    manifests = SplitManifests(args.root, args.checkpoint if args.split == "test" else None)
    labels = manifests.interface_labels(args.split)
    readout_map = load_labels(manifests, args.split)
    device = next(model.parameters()).device
    ext = ExternalBaselines(args.root, device, official=False)

    # 1. Distance shell localization (evaluated on global|joint|joint_random so non-interface is designed too!)
    shell_names = ("<3.5 A (core contact)", "3.5-5.0 A (interface rim)", "5.0-7.5 A (proximal shell)", ">7.5 A (non-interface)")
    shells = {
        side: {sh: {"n": 0, "prior_ok": 0, "model_ok": 0, "modified": 0, "repairs": 0, "regressions": 0} for sh in shell_names}
        for side in ("protein", "rna")
    }

    # 2. Protein 2D groove map: cos(CA->CB*, PO4) in 4 bins x PO4 potential in 3 bins, plus SS stratification
    cos_edges = [-1.01, -0.25, 0.25, 0.65, 1.01]
    pot_edges = [0.0, 0.35, 1.0, 999.0]
    groove_grid = [[{"n": 0, "rep": 0, "reg": 0, "prior_de": 0, "model_de": 0, "nat_de": 0} for _ in range(4)] for _ in range(3)]
    ss_stats = {k: {"n": 0, "prior_ok": 0, "model_ok": 0, "rep": 0, "reg": 0} for k in ("Helix", "Sheet", "Loop")}

    # 3. Amino acid composition & 5x5 repair flow matrix (on interface_region|joint|joint_random)
    aa_counts = {m: [0] * 20 for m in ("Native", "Frozen Prior", "Same-Data NA-MPNN", "PRMPNN")}
    group_counts = {m: [0] * 5 for m in ("Native", "Frozen Prior", "Same-Data NA-MPNN", "PRMPNN")}
    repair_flow_5x5 = [[0] * 5 for _ in range(5)]  # [prior_wrong_group][prmpnn_repaired_native_group]
    rna_pocket_flow = {pk: {"n": 0, "prior_ok": 0, "model_ok": 0, "native_ACGU": [0]*4, "model_ACGU": [0]*4}
                       for pk in ("Basic_KR_pocket", "Polar_NQST_pocket", "Aromatic_FYWH_pocket", "Other_pocket")}

    # 4. RNA 3 microzones & stem base-pair integrity & RNA length stratification
    microzones = {
        z: {m: {"n": 0, "ok": 0} for m in ("Frozen Prior", "Same-Data NA-MPNN", "PRMPNN")}
        for z in ("ssRNA_base_hotspot_4A", "paired_dsRNA_stem", "phosphate_only_contact")
    }
    stem_pairs = {m: {"total": 0, "wc": 0, "wobble": 0} for m in ("Native", "Frozen Prior", "Same-Data NA-MPNN", "PRMPNN")}
    rna_len_strata = {
        k: {"complexes": 0, "prior_pp": [], "prmpnn_pp": [], "delta_pp": []}
        for k in ("Short oligo (<=15 nt)", "Medium structured (16-50 nt)", "Large RNP (>50 nt)")
    }

    # 5. Counterfactual channel attribution on repaired interface sites
    prot_attr = {k: [] for k in PROT_CHANNEL_GROUPS}
    rna_attr = {k: [] for k in RNA_CHANNEL_GROUPS}

    wc_exact = torch.tensor([[0,0,0,1],[0,0,1,0],[0,1,0,0],[1,0,0,0]], device=device)
    wobble_exact = torch.tensor([[0,0,0,0],[0,0,0,0],[0,0,0,1],[0,0,1,0]], device=device)

    records = []
    attribution_exclusions = {"internal_divergence": 0, "benchmark_divergence": 0}
    attribution_certified = []
    for cid in manifests.rows(args.split):
        st = read_complex(manifests.path(args.split, cid))
        iface, _ = labels[cid]
        st = replace(st, interface=iface).to(device)
        br4 = readout_map[cid].to(device).bool()
        ctx = contexts(priors, st)
        fields = model.fields(st)
        ext_feat = ext.features(st)

        # --- A. Global joint run for distance-shell silence & localization ---
        t_glob = task_for(st, "global", "joint", "joint_random",
                          benchmark_seed(20261190, cid, "joint", "global", "joint_random"))
        if t_glob is not None:
            b_gl = direct_prior(priors, st, t_glob, ctx)
            m_gl = design_complex(model, priors, st, t_glob, contexts=ctx, fields=fields)
            p_bb = fields[0].coords[fields[0].mask]
            r_bb = fields[1].coords[fields[1].mask]
            if len(p_bb) > 0 and len(r_bb) > 0:
                # Per-residue min neutral-backbone distance to partner
                for side, own_f, other_pts in ((0, fields[0], r_bb), (1, fields[1], p_bb)):
                    sname = "protein" if side == 0 else "rna"
                    dmat = torch.cdist(own_f.coords.flatten(0, 1), other_pts).view(own_f.coords.shape[0], own_f.coords.shape[1], -1)
                    dmin = dmat.masked_fill(~own_f.mask[..., None], 999.0).amin(dim=(1, 2))
                    des = t_glob.design[side]
                    for idx in torch.where(des)[0].tolist():
                        dv = float(dmin[idx])
                        sh = (shell_names[0] if dv < 3.5 else shell_names[1] if dv < 5.0
                              else shell_names[2] if dv < 7.5 else shell_names[3])
                        bucket = shells[sname][sh]
                        y, yb, ym = int(st.targets[side][idx]), int(b_gl[side][idx]), int(m_gl[side][idx])
                        bucket["n"] += 1
                        bucket["prior_ok"] += int(yb == y)
                        bucket["model_ok"] += int(ym == y)
                        bucket["modified"] += int(ym != yb)
                        bucket["repairs"] += int(yb != y and ym == y)
                        bucket["regressions"] += int(yb == y and ym != y)

        # --- B. Interface joint run for composition, microzones, groove map & attribution ---
        t_if = task_for(st, "interface_region", "joint", "joint_random",
                        benchmark_seed(20261190, cid, "joint", "interface_region", "joint_random"))
        if t_if is None:
            continue
        b_if = direct_prior(priors, st, t_if, ctx)
        m_if = design_complex(model, priors, st, t_if, contexts=ctx, fields=fields)
        na_if, _ = ext.predict(st, t_if, ext_feat, "retrained")

        pm = t_if.design[0] & st.interface[0]
        rm = t_if.design[1] & st.interface[1]

        # Protein composition, SS & 2D groove map
        ss_labels = _ca_secondary_structure(st.protein.coords[:, 1], st.protein.atom_mask[:, 1])
        cb, _ = virtual_cb(st.protein.as_mapping())
        ca = st.protein.coords[:, 1]
        u_cb = (cb - ca) / (cb - ca).norm(dim=-1, keepdim=True).clamp_min(1e-6)
        r_po4_pts = fields[1].coords[:, :3][fields[1].mask[:, :3]]

        if pm.any():
            for mname, seq in (("Native", st.targets[0]), ("Frozen Prior", b_if[0]),
                               ("Same-Data NA-MPNN", na_if[0]), ("PRMPNN", m_if[0])):
                for tok in seq[pm].tolist():
                    aa_counts[mname][tok] += 1
                    group_counts[mname][AA_TO_GROUP[tok]] += 1

            for idx in torch.where(pm)[0].tolist():
                y, yb, ym = int(st.targets[0][idx]), int(b_if[0][idx]), int(m_if[0][idx])
                if yb != y and ym == y:
                    repair_flow_5x5[AA_TO_GROUP[yb]][AA_TO_GROUP[y]] += 1
                ss_b = ss_stats[ss_labels[idx]]
                ss_b["n"] += 1
                ss_b["prior_ok"] += int(yb == y)
                ss_b["model_ok"] += int(ym == y)
                ss_b["rep"] += int(yb != y and ym == y)
                ss_b["reg"] += int(yb == y and ym != y)

                if len(r_po4_pts) > 0:
                    diff = r_po4_pts - cb[idx][None, :]
                    dist = diff.norm(dim=-1).clamp_min(1e-4)
                    pot = float(torch.exp(-((dist - 4.0) / 2.4) ** 2).sum()) * 0.5
                    w_d = torch.exp(-dist / 4.0)
                    mean_dir = (diff / dist[:, None] * w_d[:, None]).sum(0)
                    mean_dir = mean_dir / mean_dir.norm().clamp_min(1e-6)
                    cos_v = float((mean_dir * u_cb[idx]).sum())
                    ci = min(3, max(0, int(np.searchsorted(cos_edges, cos_v)) - 1))
                    pi = min(2, max(0, int(np.searchsorted(pot_edges, pot)) - 1))
                    cell = groove_grid[pi][ci]
                    cell["n"] += 1
                    cell["rep"] += int(yb != y and ym == y)
                    cell["reg"] += int(yb == y and ym != y)
                    cell["nat_de"] += int(AA_TO_GROUP[y] == 1)
                    cell["prior_de"] += int(AA_TO_GROUP[yb] == 1)
                    cell["model_de"] += int(AA_TO_GROUP[ym] == 1)

        # RNA microzones, pocket conditioning, stem pairing & length strata
        rf = fields[1]
        r_pos = torch.arange(st.rna.n, device=device)
        is_paired = (rf.pair[rf.pair] == r_pos) & (rf.pair_weight > 0.40)

        if rm.any():
            r_len = st.rna.n
            lkey = ("Short oligo (<=15 nt)" if r_len <= 15
                    else "Medium structured (16-50 nt)" if r_len <= 50
                    else "Large RNP (>50 nt)")
            p_acc_r = 100.0 * float((b_if[1][rm] == st.targets[1][rm]).float().mean())
            m_acc_r = 100.0 * float((m_if[1][rm] == st.targets[1][rm]).float().mean())
            rna_len_strata[lkey]["complexes"] += 1
            rna_len_strata[lkey]["prior_pp"].append(p_acc_r)
            rna_len_strata[lkey]["prmpnn_pp"].append(m_acc_r)
            rna_len_strata[lkey]["delta_pp"].append(m_acc_r - p_acc_r)

            for j in torch.where(rm)[0].tolist():
                zname = ("paired_dsRNA_stem" if bool(is_paired[j])
                         else "ssRNA_base_hotspot_4A" if bool(br4[j])
                         else "phosphate_only_contact")
                y = int(st.targets[1][j])
                for mname, seq in (("Frozen Prior", b_if[1]), ("Same-Data NA-MPNN", na_if[1]), ("PRMPNN", m_if[1])):
                    microzones[zname][mname]["n"] += 1
                    microzones[zname][mname]["ok"] += int(int(seq[j]) == y)

                # Pocket conditioning on unpaired direct base hotspots
                if zname == "ssRNA_base_hotspot_4A":
                    near_p = rf.opposing[j, :3].tolist()
                    near_aas = [PROTEIN_ALPHABET[int(st.targets[0][pi])] for pi in near_p if pi < st.protein.n]
                    pk = ("Basic_KR_pocket" if any(a in "KR" for a in near_aas)
                          else "Aromatic_FYWH_pocket" if any(a in "FYWH" for a in near_aas)
                          else "Polar_NQST_pocket" if any(a in "NQSTDE" for a in near_aas)
                          else "Other_pocket")
                    rna_pocket_flow[pk]["n"] += 1
                    rna_pocket_flow[pk]["prior_ok"] += int(int(b_if[1][j]) == y)
                    rna_pocket_flow[pk]["model_ok"] += int(int(m_if[1][j]) == y)
                    rna_pocket_flow[pk]["native_ACGU"][y] += 1
                    rna_pocket_flow[pk]["model_ACGU"][int(m_if[1][j])] += 1

        # Paired transitions, at the exact same proxy pair under each predictor.
        transitions = {}
        # Stem base-pair integrity
        left = torch.where(is_paired & t_if.design[1] & t_if.design[1][rf.pair] & (r_pos < rf.pair))[0]
        if len(left) > 0:
            right = rf.pair[left]
            for title, valid in (("wc", wc_exact), ("wc_or_wobble", wc_exact | wobble_exact)):
                before = valid[b_if[1][left], b_if[1][right]].bool()
                after = valid[m_if[1][left], m_if[1][right]].bool()
                transitions[title] = dict(retained=int((before & after).sum()),
                                          lost=int((before & ~after).sum()),
                                          gained=int((~before & after).sum()),
                                          neither=int((~before & ~after).sum()))
            for mname, seq in (("Native", st.targets[1]), ("Frozen Prior", b_if[1]),
                               ("Same-Data NA-MPNN", na_if[1]), ("PRMPNN", m_if[1])):
                stem_pairs[mname]["total"] += len(left)
                stem_pairs[mname]["wc"] += int(wc_exact[seq[left], seq[right]].sum())
                stem_pairs[mname]["wobble"] += int(wobble_exact[seq[left], seq[right]].sum())

        # Decision-time counterfactual channel attribution on repaired sites.
        # The exact greedy trajectory is replayed; at each repaired interface site
        # the causal pre-commitment state (only earlier positions visible, exact
        # prefix decoding, self-consistency steps, partner context) is used to
        # recompute the decision with full versus channel-group-masked interaction
        # features. The replayed trajectory must reproduce the designed sequence
        # bit-exactly, otherwise the measured states were not the real decision
        # states and the complex raises rather than silently mis-attributing.
        prep = prepare(model, priors, st, t_if, ctx, fields)
        state = initialize(model, prep)
        rep = {}
        for side, ch_groups, store, mask_s in (
            (0, PROT_CHANNEL_GROUPS, prot_attr, pm),
            (1, RNA_CHANNEL_GROUPS, rna_attr, rm),
        ):
            sites = torch.where(mask_s & (b_if[side] != st.targets[side]) & (m_if[side] == st.targets[side]))[0]
            rep[side] = (set(sites.tolist()), ch_groups, store)
        if any(rep[side][0] for side in (0, 1)):
            for side in (0, 1):
                rep[side] = (rep[side][0], rep[side][1], rep[side][2], {g: 0 for g in rep[side][1]})
            tokens = tuple(t.clone() for t in prep.tokens)
            visible = tuple(v.clone() for v in prep.visible)
            rollouts = tuple(
                w.start_rollout(c, t, v, rank, design_mask=design, delta_h_struct=shift)
                for w, c, t, v, rank, design, shift in zip(
                    prep.wrappers, prep.contexts, tokens, visible,
                    prep.task.ranks, prep.task.design, state.shift,
                )
            )
            for side, i in prep.task.order:
                wrapper, rollout = prep.wrappers[side], rollouts[side]
                prior = wrapper.advance_site(rollout, i)
                if i in rep[side][0] and fields[side].gate[i] > ACTIVE_GATE:
                    belief = tuple(pin(t, v, p) for t, v, p in zip(tokens, visible, state.belief))
                    ids = torch.tensor([i], device=device)
                    base = decode(prep, side, tokens[side], visible[side], state.shift[side])[i][None]
                    kw = dict(tokens=tokens[side][None], visible=visible[side][None], shift=state.shift[side])
                    f_side, p_side = fields[side], fields[1 - side]
                    data_full = features(f_side, p_side, belief[side], belief[1 - side], ids)
                    steps = model.options.site_steps
                    full = batch_site_logits(model, prep, side, ids, base, belief, steps, **kw)[0]
                    y_nat, y_wrong = int(st.targets[side][i]), int(b_if[side][i])
                    full_margin = float(full[y_nat] - full[y_wrong])
                    for gname, ch_idx in rep[side][1].items():
                        masked = data_full.clone()
                        masked[..., ch_idx] = 0.0
                        m_out = batch_site_logits(model, prep, side, ids, base, belief, steps,
                                                  feature_override=masked, **kw)[0]
                        # Signed drop: positive means the channel group helped the
                        # native identity win at the actual decision moment; negative
                        # means it argued against the repair. No truncation.
                        rep[side][2][gname].append(
                            full_margin - float(m_out[y_nat] - m_out[y_wrong]))
                        rep[side][3][gname] += 1
                logits = _one_site(model, prep, state, side, i, tokens, visible, model.options.site_steps, prior)
                value = logits.argmax()
                tokens[side][i] = value
                visible[side][i] = True
                wrapper.commit_site(rollout, i, value)
            if not all(torch.equal(tokens[sd], m_if[sd]) for sd in (0, 1)):
                # This run's own regeneration failed to reproduce: the measured
                # states are inconsistent even internally. Nothing can be certified
                # for this complex; exclude it rather than mis-attribute.
                attribution_exclusions["internal_divergence"] += 1
                # roll back this complex's attribution contributions
                for side in (0, 1):
                    store = rep[side][2]
                    for gname in store:
                        del store[gname][len(store[gname]) - rep[side][3][gname]:]
            # Cross-run certification: the replayed final sequence must hash to the
            # sealed benchmark's model fingerprint at the same task, otherwise the
            # attributed states belong to a different trajectory than the one the
            # benchmark reports.
            from evaluation.metrics import _fingerprint
            internally_exact = all(torch.equal(tokens[sd], m_if[sd]) for sd in (0, 1))
            certified_match = internally_exact
            for sd, side_name in ((0, "protein"), (1, "rna")):
                row_fp = certified.get((cid, side_name))
                if row_fp is None:
                    certified_match = False
                    break
                mask = t_if.design[sd].reshape(-1)
                positions = torch.nonzero(mask).flatten().cpu()
                replay_fp = _fingerprint(positions.tolist(), tokens[sd].reshape(-1).cpu()[positions].tolist())
                if replay_fp != row_fp:
                    certified_match = False
                    break
            if internally_exact and not certified_match:
                attribution_exclusions["benchmark_divergence"] += 1
                for side in (0, 1):
                    store = rep[side][2]
                    for gname in store:
                        del store[gname][len(store[gname]) - rep[side][3][gname]:]
            if certified_match:
                attribution_certified.append(cid)

        records.append({"complex_id": cid, "pair_transitions": transitions})

    shell_summary = {}
    for side, sdict in shells.items():
        shell_summary[side] = {}
        for sh, b in sdict.items():
            n = max(b["n"], 1)
            shell_summary[side][sh] = {
                "n_sites": b["n"],
                "prior_acc_pct": round(100.0 * b["prior_ok"] / n, 2),
                "prmpnn_acc_pct": round(100.0 * b["model_ok"] / n, 2),
                "net_gain_pp": round(100.0 * (b["model_ok"] - b["prior_ok"]) / n, 2),
                "modification_rate_pct": round(100.0 * b["modified"] / n, 2),
                "repairs": b["repairs"],
                "regressions": b["regressions"],
            }

    microzone_summary = {
        z: {
            m: {"n_sites": d["n"], "acc_pct": round(100.0 * d["ok"] / max(d["n"], 1), 2)}
            for m, d in md.items()
        }
        for z, md in microzones.items()
    }
    stem_summary = {
        m: {
            "n_pairs": d["total"],
            "wc_pct": round(100.0 * d["wc"] / max(d["total"], 1), 2),
            "wobble_pct": round(100.0 * d["wobble"] / max(d["total"], 1), 2),
            "canonical_total_pct": round(100.0 * (d["wc"] + d["wobble"]) / max(d["total"], 1), 2),
        }
        for m, d in stem_pairs.items()
    }
    ss_summary = {
        k: {
            "n_sites": d["n"],
            "prior_acc_pct": round(100.0 * d["prior_ok"] / max(d["n"], 1), 2),
            "prmpnn_acc_pct": round(100.0 * d["model_ok"] / max(d["n"], 1), 2),
            "net_gain_pp": round(100.0 * (d["model_ok"] - d["prior_ok"]) / max(d["n"], 1), 2),
            "repairs": d["rep"], "regressions": d["reg"],
        }
        for k, d in ss_stats.items()
    }
    len_summary = {
        k: {
            "complexes": d["complexes"],
            "prior_acc_pct": round(float(np.mean(d["prior_pp"])) if d["prior_pp"] else 0.0, 2),
            "prmpnn_acc_pct": round(float(np.mean(d["prmpnn_pp"])) if d["prmpnn_pp"] else 0.0, 2),
            "delta_pp": round(float(np.mean(d["delta_pp"])) if d["delta_pp"] else 0.0, 2),
        }
        for k, d in rna_len_strata.items()
    }

    def norm_attr(store):
        out = {}
        for k, v in store.items():
            if not v:
                out[k] = {"mean_signed_logit_drop": None, "median_signed_logit_drop": None,
                          "frac_positive": None, "n_sites": 0}
                continue
            arr = np.asarray(v)
            out[k] = {
                "mean_signed_logit_drop": round(float(arr.mean()), 4),
                "median_signed_logit_drop": round(float(np.median(arr)), 4),
                "frac_positive": round(float((arr > 0).mean()), 3),
                "n_sites": len(v),
            }
        return out

    write(
        args, records,
        distance_shells=shell_summary,
        protein_groove_2d_grid={
            "cos_bin_labels": ["<-0.25 (away)", "-0.25..0.25 (side)", "0.25..0.65 (oblique)", ">0.65 (into groove)"],
            "pot_bin_labels": ["Low PO4", "Medium PO4", "High PO4 groove"],
            "cells": groove_grid,
        },
        protein_secondary_structure=ss_summary,
        protein_group_names=GROUP_NAMES,
        protein_group_counts=group_counts,
        protein_aa_20_counts=aa_counts,
        protein_repair_flow_5x5=repair_flow_5x5,
        rna_microzones=microzone_summary,
        rna_stem_pairing_integrity=stem_summary,
        rna_length_stratification=len_summary,
        rna_pocket_conditioned=rna_pocket_flow,
        channel_attribution={"protein": norm_attr(prot_attr), "rna": norm_attr(rna_attr)},
        attribution_certification={
            "certified_complexes": len(attribution_certified),
            "exclusions": dict(attribution_exclusions),
            # Attribution describes only complexes whose replayed trajectory is
            # bit-identical to the sealed benchmark's model fingerprint for the
            # same task. Excluded complexes contribute nothing to the statistics.
            "meaning": "attribution statistics cover only trajectory-certified complexes",
        },
    )


if __name__ == "__main__":
    main()
