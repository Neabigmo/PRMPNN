"""Extract atomic-level 3D bilateral sequence-repair case studies with coordinates and contacts."""
from dataclasses import replace

import torch

from baselines.safe_rollout import ExternalBaselines
from data_pipeline.splits import SplitManifests
from data_pipeline.structures import read_complex
from data_pipeline.tasks import benchmark_seed, seed_for, task_for
from prmpnn import design_complex
from prmpnn.chemistry import PROTEIN_ALPHABET, RNA_ALPHABET
from prmpnn.inference import decode, direct_prior, initialize, prepare
from . import contexts, setup, write


@torch.no_grad()
def main():
    args, model, priors, _ = setup(__doc__)
    manifests = SplitManifests(args.root, args.checkpoint if args.split == "test" else None)
    labels = manifests.interface_labels(args.split)
    device = next(model.parameters()).device
    ext = ExternalBaselines(args.root, device, official=False)

    candidates = []
    for cid in manifests.rows(args.split):
        st = read_complex(manifests.path(args.split, cid))
        iface, _ = labels[cid]
        st = replace(st, interface=iface).to(device)
        task = task_for(st, "interface_region", "joint", "joint_random",
                        benchmark_seed(20261190, cid, "joint", "interface_region", "joint_random"))
        if task is None:
            continue
        pm = task.design[0] & st.interface[0]
        rm = task.design[1] & st.interface[1]
        if int(pm.sum()) < 6 or int(rm.sum()) < 4:
            continue
        ctx = contexts(priors, st)
        fields = model.fields(st)
        ext_f = ext.features(st)
        b_seq = direct_prior(priors, st, task, ctx)
        m_seq = design_complex(model, priors, st, task, contexts=ctx, fields=fields)
        na_seq, _ = ext.predict(st, task, ext_f, "retrained")

        p_rep = int(((b_seq[0] != st.targets[0]) & (m_seq[0] == st.targets[0]) & pm).sum())
        p_reg = int(((b_seq[0] == st.targets[0]) & (m_seq[0] != st.targets[0]) & pm).sum())
        r_rep = int(((b_seq[1] != st.targets[1]) & (m_seq[1] == st.targets[1]) & rm).sum())
        r_reg = int(((b_seq[1] == st.targets[1]) & (m_seq[1] != st.targets[1]) & rm).sum())
        p_net, r_net = p_rep - p_reg, r_rep - r_reg
        p_dpp = 100.0 * (p_net / int(pm.sum()))
        r_dpp = 100.0 * (r_net / int(rm.sum()))

        candidates.append((
            min(p_net, r_net) * 10 + (p_net + r_net),
            p_dpp + r_dpp,
            cid, st, task, ctx, fields, b_seq, na_seq, m_seq,
            p_rep, p_reg, r_rep, r_reg, p_dpp, r_dpp,
        ))

    candidates.sort(key=lambda x: (-x[0], -x[1], x[2]))
    chosen = candidates[:6]

    records = []
    for _, _, cid, st, task, ctx, fields, b_seq, na_seq, m_seq, p_rep, p_reg, r_rep, r_reg, p_dpp, r_dpp in chosen:
        pm = torch.where(task.design[0] & st.interface[0])[0]
        rm = torch.where(task.design[1] & st.interface[1])[0]

        def subseq(seq, idx, alpha):
            return "".join(alpha[int(seq[i])] for i in idx.tolist())

        # Capture round-by-round probabilities for repaired interface sites
        prep = prepare(model, priors, st, task, ctx, fields)
        pr_lg = tuple(decode(prep, i, prep.tokens[i], prep.visible[i]) for i in (0, 1))
        obs = []
        initialize(model, prep, iterations=2, observer=lambda s: obs.append(s))

        p_sites = []
        for idx in pm.tolist():
            y, yb, ym = int(st.targets[0][idx]), int(b_seq[0][idx]), int(m_seq[0][idx])
            if yb != ym:
                probs_rounds = [pr_lg[0][idx].softmax(-1)[y].item()] + [
                    o.logits[0][idx].softmax(-1)[y].item() for o in obs
                ]
                # Min distance from this protein residue's CB* to RNA phosphate OP1/OP2/P
                cb_pt = fields[0].coords[idx, 4]
                r_po4 = fields[1].coords[:, :3][fields[1].mask[:, :3]]
                d_po4 = float((r_po4 - cb_pt[None, :]).norm(dim=-1).min()) if len(r_po4) else 99.0
                p_sites.append({
                    "residue_index": idx,
                    "native": PROTEIN_ALPHABET[y],
                    "prior": PROTEIN_ALPHABET[yb],
                    "nampnn": PROTEIN_ALPHABET[int(na_seq[0][idx])],
                    "prmpnn": PROTEIN_ALPHABET[ym],
                    "outcome": "repair" if ym == y else ("regression" if yb == y else "other"),
                    "d_cb_to_rna_po4_A": round(d_po4, 2),
                    "native_prob_by_stage": [round(x, 4) for x in probs_rounds],
                    "ca_xyz": [round(float(x), 3) for x in st.protein.coords[idx, 1].tolist()],
                    "cb_xyz": [round(float(x), 3) for x in cb_pt.tolist()],
                })

        r_sites = []
        for idx in rm.tolist():
            y, yb, ym = int(st.targets[1][idx]), int(b_seq[1][idx]), int(m_seq[1][idx])
            if yb != ym or True:
                probs_rounds = [pr_lg[1][idx].softmax(-1)[y].item()] + [
                    o.logits[1][idx].softmax(-1)[y].item() for o in obs
                ]
                c1_pt = st.rna.coords[idx, 15]
                r_sites.append({
                    "nucleotide_index": idx,
                    "native": RNA_ALPHABET[y],
                    "prior": RNA_ALPHABET[yb],
                    "nampnn": RNA_ALPHABET[int(na_seq[1][idx])],
                    "prmpnn": RNA_ALPHABET[ym],
                    "outcome": "repair" if (yb != y and ym == y) else ("regression" if (yb == y and ym != y) else ("preserved" if ym == y else "other")),
                    "native_prob_by_stage": [round(x, 4) for x in probs_rounds],
                    "c1_xyz": [round(float(x), 3) for x in c1_pt.tolist()],
                })

        records.append({
            "complex_id": cid,
            "n_protein_iface": len(pm),
            "n_rna_iface": len(rm),
            "protein_repairs": p_rep, "protein_regressions": p_reg, "protein_delta_pp": round(p_dpp, 2),
            "rna_repairs": r_rep, "rna_regressions": r_reg, "rna_delta_pp": round(r_dpp, 2),
            "protein_iface_seqs": {
                "native": subseq(st.targets[0], pm, PROTEIN_ALPHABET),
                "prior": subseq(b_seq[0], pm, PROTEIN_ALPHABET),
                "nampnn": subseq(na_seq[0], pm, PROTEIN_ALPHABET),
                "prmpnn": subseq(m_seq[0], pm, PROTEIN_ALPHABET),
            },
            "rna_iface_seqs": {
                "native": subseq(st.targets[1], rm, RNA_ALPHABET),
                "prior": subseq(b_seq[1], rm, RNA_ALPHABET),
                "nampnn": subseq(na_seq[1], rm, RNA_ALPHABET),
                "prmpnn": subseq(m_seq[1], rm, RNA_ALPHABET),
            },
            "protein_backbone_ca": [[round(float(c), 3) for c in pt] for pt in st.protein.coords[:, 1].cpu().tolist()],
            "rna_backbone_c1": [[round(float(c), 3) for c in pt] for pt in st.rna.coords[:, 15].cpu().tolist()],
            "protein_iface_indices": pm.cpu().tolist(),
            "rna_iface_indices": rm.cpu().tolist(),
            "protein_changed_sites": p_sites,
            "rna_iface_sites": r_sites,
        })

    write(args, records, selection="Top bilateral co-repaired Test-205 complexes")


if __name__ == "__main__":
    main()
