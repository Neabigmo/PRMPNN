"""Coordinate-noise robustness, paired temperature-diversity Pareto frontier, and bilateral specificity decoys."""
from dataclasses import replace
from itertools import combinations

import numpy as np
import torch
import torch.nn.functional as F

from baselines.safe_rollout import ExternalBaselines
from data_pipeline.splits import SplitManifests
from data_pipeline.structures import read_complex
from data_pipeline.tasks import benchmark_seed, seed_for, task_for
from evaluation.metrics import paired_metrics
from prmpnn import design_complex
from prmpnn.chemistry import PROTEIN_ALPHABET
from prmpnn.inference import direct_prior, decode, initialize, prepare
from . import contexts, setup, write


def _jitter(polymer, sigma: float, generator: torch.Generator):
    noise = torch.randn(polymer.coords.shape, device=polymer.coords.device, generator=generator)
    return replace(polymer, coords=torch.where(polymer.atom_mask[..., None], polymer.coords + sigma * noise, 0.0))


@torch.no_grad()
def _sample_prior(priors, structure, task, ctx, temperature: float, seed: int):
    wrappers = priors.protein, priors.rna
    tokens = tuple(t.masked_fill(m, 0) for t, m in zip(structure.targets, task.design))
    gen = torch.Generator(device=tokens[0].device).manual_seed(seed)
    rollouts = [
        w.start_rollout(c, t, ~m, r, design_mask=m)
        for w, c, t, m, r in zip(wrappers, ctx, tokens, task.design, task.ranks)
    ]
    for side, idx in task.order:
        w = wrappers[side]
        lg = w.advance_site(rollouts[side], idx)
        val = lg.argmax() if temperature == 0 else (lg / temperature).softmax(-1).multinomial(1, generator=gen)[0]
        tokens[side][idx] = val
        w.commit_site(rollouts[side], idx, val)
    return tokens


def _auroc(pos_scores: list[float], neg_scores: list[float]) -> float:
    if not pos_scores or not neg_scores:
        return 0.5
    pos = np.asarray(pos_scores)[:, None]
    neg = np.asarray(neg_scores)[None, :]
    return float((pos > neg).mean() + 0.5 * (pos == neg).mean())


@torch.no_grad()
def main():
    args, model, priors, _ = setup(__doc__)
    manifests = SplitManifests(args.root, args.checkpoint if args.split == "test" else None)
    labels = manifests.interface_labels(args.split)
    device = next(model.parameters()).device
    ext = ExternalBaselines(args.root, device, official=False)

    sigmas = (0.0, 0.15, 0.30, 0.50, 0.80)
    temps = (0.1, 0.2, 0.4, 0.7, 1.0)
    n_draws = 8

    noise_acc = {
        s: {m: {"protein": [], "rna": []} for m in ("frozen_prior", "nampnn_retrained", "prmpnn")}
        for s in sigmas
    }
    pareto_raw = {
        t: {
            who: {side: {"mean_acc": [], "top8_acc": [], "diversity": []} for side in ("protein", "rna")}
            for who in ("frozen_prior", "prmpnn")
        }
        for t in temps
    }

    # Pre-collect native RNA interface sequences across complexes for cross-complex partner-swap decoy
    cids = manifests.rows(args.split)
    rna_iface_pool = []
    for cid in cids:
        st0 = read_complex(manifests.path(args.split, cid))
        if0, _ = labels[cid]
        if int(if0[1].sum()) >= 4:
            rna_iface_pool.append((cid, st0.targets[1][if0[1]].clone()))

    swap_map = torch.tensor(
        [PROTEIN_ALPHABET.index({"D": "K", "E": "R", "K": "D", "R": "E"}.get(x, x)) for x in PROTEIN_ALPHABET],
        device=device,
    )
    decoy_types = ("charge_swap", "composition_shuffle", "cross_complex_partner_swap")
    decoy_stats = {
        d: {"prior_margins": [], "prmpnn_margins": [], "prior_nat": [], "prior_dec": [], "prmpnn_nat": [], "prmpnn_dec": []}
        for d in decoy_types
    }

    records = []
    components = manifests.components()
    for c_i, cid in enumerate(cids):
        st = read_complex(manifests.path(args.split, cid))
        iface, _ = labels[cid]
        st = replace(st, interface=iface).to(device)
        task = task_for(st, "interface_region", "joint", "joint_random",
                        benchmark_seed(20261190, cid, "joint", "interface_region", "joint_random"))
        if task is None:
            continue
        ctx = contexts(priors, st)
        fields = model.fields(st)
        pm = task.design[0] & st.interface[0]
        rm = task.design[1] & st.interface[1]

        record = dict(complex_id=cid, noise={}, temperature={}, decoys={})
        records.append(record)
        # 1. Coordinate noise robustness
        gen = torch.Generator(device=device).manual_seed(seed_for(cid, "coord-noise"))
        for sig in sigmas:
            st_n = st if sig == 0.0 else replace(
                st, protein=_jitter(st.protein, sig, gen), rna=_jitter(st.rna, sig, gen)
            )
            ctx_n = ctx if sig == 0.0 else contexts(priors, st_n)
            f_n = fields if sig == 0.0 else model.fields(st_n)
            ext_n = ext.features(st_n)
            b_n = direct_prior(priors, st_n, task, ctx_n)
            m_n = design_complex(model, priors, st_n, task, contexts=ctx_n, fields=f_n)
            na_n, _ = ext.predict(st_n, task, ext_n, "retrained")
            for s_idx, s_name, msk in ((0, "protein", pm), (1, "rna", rm)):
                if msk.any():
                    tgt = st.targets[s_idx][msk]
                    record["noise"].setdefault(str(sig), {})[s_name] = {
                        name: float((seq[s_idx][msk] == tgt).float().mean())
                        for name, seq in (("frozen_prior",b_n),("nampnn_retrained",na_n),("prmpnn",m_n))
                    }
                    noise_acc[sig]["frozen_prior"][s_name].append(100.0 * float((b_n[s_idx][msk] == tgt).float().mean()))
                    noise_acc[sig]["nampnn_retrained"][s_name].append(100.0 * float((na_n[s_idx][msk] == tgt).float().mean()))
                    noise_acc[sig]["prmpnn"][s_name].append(100.0 * float((m_n[s_idx][msk] == tgt).float().mean()))

        # 2. Temperature-Diversity Pareto (even indices in the ordered source list)
        if c_i % 2 == 0:
            for temp in temps:
                pr_draws = [_sample_prior(priors, st, task, ctx, temp, seed_for(cid, "p", k)) for k in range(n_draws)]
                md_draws = [design_complex(model, priors, st, task, temperature=temp, seed=seed_for(cid, "m", k),
                                           contexts=ctx, fields=fields) for k in range(n_draws)]
                for who, draws in (("frozen_prior", pr_draws), ("prmpnn", md_draws)):
                    for s_idx, s_name, msk in ((0, "protein", pm), (1, "rna", rm)):
                        if not msk.any():
                            continue
                        tgt = st.targets[s_idx][msk]
                        accs = [100.0 * float((d[s_idx][msk] == tgt).float().mean()) for d in draws]
                        divs = [100.0 * float((a[s_idx][msk] != b[s_idx][msk]).float().mean())
                                for a, b in combinations(draws, 2)]
                        record["temperature"].setdefault(str(temp), {}).setdefault(who, {})[s_name] = dict(
                            accuracy_pct=accs, diversity_pct=divs)
                        pareto_raw[temp][who][s_name]["mean_acc"].append(float(np.mean(accs)))
                        pareto_raw[temp][who][s_name]["top8_acc"].append(float(max(accs)))
                        pareto_raw[temp][who][s_name]["diversity"].append(float(np.mean(divs)))

        # 3. Bilateral Interface Specificity Decoys (scoring joint bilateral interface pseudo-log-likelihood)
        t_po = task_for(st, "interface_region", "protein_only", "protein_first",
                        benchmark_seed(20261190, cid, "protein_only", "interface_region", "protein_first"))
        t_ro = task_for(st, "interface_region", "rna_only", "rna_first",
                        benchmark_seed(20261190, cid, "rna_only", "interface_region", "rna_first"))
        if t_po is None or t_ro is None:
            continue
        p_inds = torch.where(st.interface[0] & t_po.design[0])[0]
        r_inds = torch.where(st.interface[1] & t_ro.design[1])[0]
        if len(p_inds) >= 4 and len(r_inds) >= 3:
            record["sites"] = [len(p_inds), len(r_inds)]
            p_nat, r_nat = st.targets

            def score_pair(p_seq, r_seq):
                st_pair = replace(st, targets=(p_seq, r_seq))
                # Protein interface conditional log-likelihood given fixed partner r_seq + RNA given fixed p_seq
                prep_p = prepare(model, priors, st_pair, t_po, ctx, fields)
                prep_r = prepare(model, priors, st_pair, t_ro, ctx, fields)
                pr_lp = decode(prep_p, 0, prep_p.tokens[0], prep_p.visible[0])
                pr_lr = decode(prep_r, 1, prep_r.tokens[1], prep_r.visible[1])
                md_lp = initialize(model, prep_p).logits[0]
                md_lr = initialize(model, prep_r).logits[1]
                ll_pr = 0.5 * (
                    float(F.log_softmax(pr_lp[p_inds], -1).gather(1, p_seq[p_inds, None]).mean())
                    + float(F.log_softmax(pr_lr[r_inds], -1).gather(1, r_seq[r_inds, None]).mean())
                )
                ll_md = 0.5 * (
                    float(F.log_softmax(md_lp[p_inds], -1).gather(1, p_seq[p_inds, None]).mean())
                    + float(F.log_softmax(md_lr[r_inds], -1).gather(1, r_seq[r_inds, None]).mean())
                )
                return ll_pr, ll_md

            nat_pr, nat_md = score_pair(p_nat, r_nat)

            # (a) Charge swap on protein interface
            p_chg = p_nat.clone()
            p_chg[p_inds] = swap_map[p_nat[p_inds]]
            if not torch.equal(p_chg, p_nat):
                d_pr, d_md = score_pair(p_chg, r_nat)
                record["decoys"]["charge_swap"] = [nat_pr, d_pr, nat_md, d_md]
                s_d = decoy_stats["charge_swap"]
                s_d["prior_margins"].append(nat_pr - d_pr)
                s_d["prmpnn_margins"].append(nat_md - d_md)
                s_d["prior_nat"].append(nat_pr); s_d["prior_dec"].append(d_pr)
                s_d["prmpnn_nat"].append(nat_md); s_d["prmpnn_dec"].append(d_md)

            # (b) Interface sequence composition shuffle (both chains)
            rng_s = torch.Generator(device=device).manual_seed(seed_for(cid, "shuffle"))
            p_shf = p_nat.clone()
            p_shf[p_inds] = p_nat[p_inds[torch.randperm(len(p_inds), device=device, generator=rng_s)]]
            r_shf = r_nat.clone()
            r_shf[r_inds] = r_nat[r_inds[torch.randperm(len(r_inds), device=device, generator=rng_s)]]
            if not (torch.equal(p_shf, p_nat) and torch.equal(r_shf, r_nat)):
                d_pr, d_md = score_pair(p_shf, r_shf)
                record["decoys"]["composition_shuffle"] = [nat_pr, d_pr, nat_md, d_md]
                s_d = decoy_stats["composition_shuffle"]
                s_d["prior_margins"].append(nat_pr - d_pr)
                s_d["prmpnn_margins"].append(nat_md - d_md)
                s_d["prior_nat"].append(nat_pr); s_d["prior_dec"].append(d_pr)
                s_d["prmpnn_nat"].append(nat_md); s_d["prmpnn_dec"].append(d_md)

            # (c) Cross-complex mismatched partner swap (grafting foreign native RNA interface tokens)
            other_pool = [(ocid, seq) for ocid, seq in rna_iface_pool if components[ocid] != components[cid]]
            if other_pool:
                donor_id, donor = other_pool[c_i % len(other_pool)]
                donor = donor.to(device)
                repeats = (len(r_inds) + len(donor) - 1) // len(donor)
                r_foreign = r_nat.clone()
                r_foreign[r_inds] = donor.repeat(repeats)[: len(r_inds)]
                if not torch.equal(r_foreign, r_nat):
                    d_pr, d_md = score_pair(p_nat, r_foreign)
                    record["donor"] = donor_id
                    record["decoys"]["cross_complex_partner_swap"] = [nat_pr, d_pr, nat_md, d_md]
                    s_d = decoy_stats["cross_complex_partner_swap"]
                    s_d["prior_margins"].append(nat_pr - d_pr)
                    s_d["prmpnn_margins"].append(nat_md - d_md)
                    s_d["prior_nat"].append(nat_pr); s_d["prior_dec"].append(d_pr)
                    s_d["prmpnn_nat"].append(nat_md); s_d["prmpnn_dec"].append(d_md)



    noise_summary = {
        str(sig): {
            m: {
                side: round(float(np.mean(vals)), 3) if vals else 0.0
                for side, vals in sdict.items()
            }
            for m, sdict in mdict.items()
        }
        for sig, mdict in noise_acc.items()
    }

    pareto_summary = {
        str(temp): {
            who: {
                side: {k: round(float(np.mean(v)), 3) if v else 0.0 for k, v in kdict.items()}
                for side, kdict in sdict.items()
            }
            for who, sdict in wdict.items()
        }
        for temp, wdict in pareto_raw.items()
    }

    specificity_summary = {}
    for dname, ds in decoy_stats.items():
        pm_arr = np.asarray(ds["prior_margins"])
        mm_arr = np.asarray(ds["prmpnn_margins"])
        specificity_summary[dname] = {
            "n_complexes": int(len(mm_arr)),
            "prior_win_rate_pct": round(100.0 * float((pm_arr > 0).mean()), 2) if len(pm_arr) else 0.0,
            "prmpnn_win_rate_pct": round(100.0 * float((mm_arr > 0).mean()), 2) if len(mm_arr) else 0.0,
            "prior_auroc_pct": round(100.0 * _auroc(ds["prior_nat"], ds["prior_dec"]), 2),
            "prmpnn_auroc_pct": round(100.0 * _auroc(ds["prmpnn_nat"], ds["prmpnn_dec"]), 2),
            "prior_mean_margin": round(float(pm_arr.mean()), 4) if len(pm_arr) else 0.0,
            "prmpnn_mean_margin": round(float(mm_arr.mean()), 4) if len(mm_arr) else 0.0,
        }

    write(
        args, records,
        coordinate_noise_summary=noise_summary,
        temperature_pareto_summary=pareto_summary,
        specificity_summary=specificity_summary,
    )


if __name__ == "__main__":
    main()
