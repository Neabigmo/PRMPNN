"""Track round-by-round reciprocal field dynamics and across-order decoding consistency."""
from collections import defaultdict
from dataclasses import replace
from itertools import combinations

import numpy as np
import torch
import torch.nn.functional as F

from data_pipeline.splits import SplitManifests
from data_pipeline.structures import read_complex
from data_pipeline.tasks import benchmark_seed, seed_for, task_for
from prmpnn import design_complex
from prmpnn.chemistry import PROTEIN_ALPHABET
from prmpnn.inference import direct_prior, decode, initialize, prepare
from . import contexts, setup, write

AA_GROUPS = {
    "Basic (K/R/H)": [PROTEIN_ALPHABET.index(x) for x in "KRH"],
    "Acidic (D/E)": [PROTEIN_ALPHABET.index(x) for x in "DE"],
    "Polar (N/Q/S/T/C)": [PROTEIN_ALPHABET.index(x) for x in "NQSTC"],
    "Aromatic (F/Y/W)": [PROTEIN_ALPHABET.index(x) for x in "FYW"],
    "Aliphatic (A/G/I/L/M/P/V)": [PROTEIN_ALPHABET.index(x) for x in "AGILMPV"],
}


@torch.no_grad()
def main():
    args, model, priors, _ = setup(__doc__)
    manifests = SplitManifests(args.root, args.checkpoint if args.split == "test" else None)
    labels = manifests.interface_labels(args.split)
    device = next(model.parameters()).device

    single_pass_model = replace_options = deepcopy_opts = None
    from copy import deepcopy
    no_iter_model = deepcopy(model)
    no_iter_model.options = replace(model.options, rounds=0, site_steps=0)

    stage_names = ("frozen_prior", "round_0", "round_1", "round_2", "final_rollout")
    stage_stats = {st: {"p_ll": [], "r_ll": [], "p_acc": [], "r_acc": [], "p_de_prob": [], "p_krh_prob": []}
                   for st in stage_names}
    native_de_frac, native_krh_frac = [], []

    order_policies = ("joint_random", "alternating", "rna_first", "protein_first")
    order_consistency = {
        "prior": {"p_agree": [], "r_agree": [], "p_spread": [], "r_spread": []},
        "single_pass": {"p_agree": [], "r_agree": [], "p_spread": [], "r_spread": []},
        "prmpnn": {"p_agree": [], "r_agree": [], "p_spread": [], "r_spread": []},
    }
    records = []

    de_idx = torch.tensor(AA_GROUPS["Acidic (D/E)"], device=device)
    krh_idx = torch.tensor(AA_GROUPS["Basic (K/R/H)"], device=device)

    for cid in manifests.rows(args.split):
        st = read_complex(manifests.path(args.split, cid))
        iface, _ = labels[cid]
        st = replace(st, interface=iface).to(device)
        task = task_for(st, "interface_region", "joint", "joint_random",
                        benchmark_seed(20261190, cid, "joint", "interface_region", "joint_random"))
        if task is None:
            continue
        ctx = contexts(priors, st)
        fields = model.fields(st)
        prep = prepare(model, priors, st, task, ctx, fields)

        pm = task.design[0] & st.interface[0]
        rm = task.design[1] & st.interface[1]
        if not (pm.any() and rm.any()):
            continue

        pt, rt = st.targets[0][pm], st.targets[1][rm]
        native_de_frac.append(float(torch.isin(pt, de_idx).float().mean()))
        native_krh_frac.append(float(torch.isin(pt, krh_idx).float().mean()))

        # Stage 0: Frozen prior initial logits
        pr_logits = tuple(decode(prep, i, prep.tokens[i], prep.visible[i]) for i in (0, 1))

        observed_states = []
        # the dynamics must reflect the checkpoint being analysed, not a hardcoded schedule
        initialize(model, prep, iterations=model.options.rounds, observer=lambda s: observed_states.append(s))

        # Record prior, round_0, round_1, round_2
        all_stage_logits = [("frozen_prior", pr_logits)] + [
            (f"round_{r_i}", observed_states[r_i].logits) for r_i in range(len(observed_states))
        ]
        for sname, (lp, lr) in all_stage_logits:
            lp_m, lr_m = lp[pm], lr[rm]
            pp = lp_m.softmax(-1)
            stage_stats[sname]["p_ll"].append(float(F.log_softmax(lp_m, -1).gather(1, pt[:, None]).mean()))
            stage_stats[sname]["r_ll"].append(float(F.log_softmax(lr_m, -1).gather(1, rt[:, None]).mean()))
            stage_stats[sname]["p_acc"].append(100.0 * float((lp_m.argmax(-1) == pt).float().mean()))
            stage_stats[sname]["r_acc"].append(100.0 * float((lr_m.argmax(-1) == rt).float().mean()))
            stage_stats[sname]["p_de_prob"].append(100.0 * float(pp[:, de_idx].sum(-1).mean()))
            stage_stats[sname]["p_krh_prob"].append(100.0 * float(pp[:, krh_idx].sum(-1).mean()))

        # Final causal rollout with local self-consistency
        from prmpnn.inference import _rollout
        fin_tok, _, trace = _rollout(model, prep, observed_states[-1])
        # Extract final step logits at interface design sites
        fin_lp = pr_logits[0].clone()
        fin_lr = pr_logits[1].clone()
        for side, idx, lg, _ in trace:
            if side == 0:
                fin_lp[idx] = lg
            else:
                fin_lr[idx] = lg
        pp_f = fin_lp[pm].softmax(-1)
        stage_stats["final_rollout"]["p_ll"].append(float(F.log_softmax(fin_lp[pm], -1).gather(1, pt[:, None]).mean()))
        stage_stats["final_rollout"]["r_ll"].append(float(F.log_softmax(fin_lr[rm], -1).gather(1, rt[:, None]).mean()))
        stage_stats["final_rollout"]["p_acc"].append(100.0 * float((fin_tok[0][pm] == pt).float().mean()))
        stage_stats["final_rollout"]["r_acc"].append(100.0 * float((fin_tok[1][rm] == rt).float().mean()))
        stage_stats["final_rollout"]["p_de_prob"].append(100.0 * float(pp_f[:, de_idx].sum(-1).mean()))
        stage_stats["final_rollout"]["p_krh_prob"].append(100.0 * float(pp_f[:, krh_idx].sum(-1).mean()))

        # Order consistency across 4 joint decoding policies
        seqs_by_mode = {"prior": [], "single_pass": [], "prmpnn": []}
        for pol in order_policies:
            t_pol = task_for(st, "interface_region", "joint", pol,
                             benchmark_seed(20261190, cid, "joint", "interface_region", pol))
            if t_pol is None:
                continue
            seqs_by_mode["prior"].append(direct_prior(priors, st, t_pol, ctx))
            seqs_by_mode["single_pass"].append(design_complex(no_iter_model, priors, st, t_pol, contexts=ctx, fields=fields))
            seqs_by_mode["prmpnn"].append(design_complex(model, priors, st, t_pol, contexts=ctx, fields=fields))

        if len(seqs_by_mode["prmpnn"]) == 4:
            for mkey, slist in seqs_by_mode.items():
                p_ag = [100.0 * float((a[0][pm] == b[0][pm]).float().mean()) for a, b in combinations(slist, 2)]
                r_ag = [100.0 * float((a[1][rm] == b[1][rm]).float().mean()) for a, b in combinations(slist, 2)]
                p_accs = [100.0 * float((a[0][pm] == pt).float().mean()) for a in slist]
                r_accs = [100.0 * float((a[1][rm] == rt).float().mean()) for a in slist]
                order_consistency[mkey]["p_agree"].append(float(np.mean(p_ag)))
                order_consistency[mkey]["r_agree"].append(float(np.mean(r_ag)))
                order_consistency[mkey]["p_spread"].append(float(max(p_accs) - min(p_accs)))
                order_consistency[mkey]["r_spread"].append(float(max(r_accs) - min(r_accs)))

        records.append({
            "complex_id": cid,
            "final_protein_acc": stage_stats["final_rollout"]["p_acc"][-1],
            "final_rna_acc": stage_stats["final_rollout"]["r_acc"][-1],
        })

    traj_summary = {
        st_name: {k: round(float(np.mean(v)), 4) for k, v in vals.items()}
        for st_name, vals in stage_stats.items()
    }
    order_summary = {
        mkey: {k: round(float(np.mean(v)), 3) for k, v in vals.items()}
        for mkey, vals in order_consistency.items()
    }
    write(
        args, records,
        trajectory_summary=traj_summary,
        native_protein_interface_pct={
            "acidic_DE_pct": round(100.0 * float(np.mean(native_de_frac)), 2),
            "basic_KRH_pct": round(100.0 * float(np.mean(native_krh_frac)), 2),
        },
        order_consistency_summary=order_summary,
    )


if __name__ == "__main__":
    main()
