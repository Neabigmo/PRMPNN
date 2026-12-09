"""Train DeepPhys v4 Unified Bilateral Adapter (Task-Aware Full-Atom + Safe Cone).

Trains a single decoupled bilateral model on 189 fit components (selected on 20
inner components, evaluated on 40 held components across ``global`` and
``interface_region``) using stochastic partner-sidechain dropout (25% ``safe_only``
dropout on fixed-partner records) so one frozen checkpoint supports BOTH:
  - Tier-B ``task_aware_full`` (``known_partner_full_context``: exact crystal
    heavy atoms on fixed partners, strictly ``safe_only`` on all designed sites),
  - Tier-A ``safe_only`` (zero crystal sidechain/base heavy atoms anywhere).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
import yaml

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "scripts"), str(root)]

from train_deep_phys_v3 import _ctx_to, _hash, _summarize_rows_v3


def _side_loss_v4(
    model,
    side: str,
    rec: dict,
    cx: dict,
    wrapper,
    device: torch.device,
    rng: np.random.Generator,
    use_full_atoms: bool = True,
    preserve_weight: float = 1.25,
    kl_weight: float = 0.55,
    cascade_kl_weight: float = 1.25,
) -> torch.Tensor | None:
    design = rec[f"{side}_design"].bool().to(device)
    if not design.any():
        return None
    mode_tag = "full" if (use_full_atoms and f"{side}_v4_full_phys" in rec) else "safe"
    phys_ev = rec[f"{side}_v4_{mode_tag}_phys_ev"].to(device)
    env_ev = rec[f"{side}_v4_{mode_tag}_env_ev"].to(device)
    active_iface = torch.where(design & phys_ev)[0]
    if len(active_iface) == 0:
        return None

    raw_ctx = cx["p_ctx"] if side == "protein" else cx["r_ctx"]
    n_len = int(raw_ctx.n)
    max_iface_q = min(16, max(2, 2600 // max(n_len, 1)))
    if len(active_iface) > max_iface_q:
        perm = rng.choice(len(active_iface), size=max_iface_q, replace=False)
        q_iface = active_iface[torch.as_tensor(perm, device=device, dtype=torch.long)]
    else:
        q_iface = active_iface

    non_iface_design = torch.where(design & ~env_ev)[0]
    if len(non_iface_design) > 0:
        max_non_q = min(4, len(non_iface_design))
        perm_n = rng.choice(len(non_iface_design), size=max_non_q, replace=False)
        q_non = non_iface_design[torch.as_tensor(perm_n, device=device, dtype=torch.long)]
        query_pos = torch.cat([q_iface, q_non], dim=0)
    else:
        q_non = active_iface[:0]
        query_pos = q_iface

    n_if = len(q_iface)
    prior_step_all = rec[f"{side}_prior_logits"].to(device)
    unshifted_prior_q = prior_step_all[query_pos].detach()

    ctx = _ctx_to(raw_ctx, device)
    env_mod = model.protein_env if side == "protein" else model.rna_env
    phys_mod = model.protein_phys if side == "protein" else model.rna_phys
    env_feat = rec[f"{side}_v4_{mode_tag}_env"].to(device)

    if side == "rna":
        r_stem_exp = cx["rna_stem_exp"].to(device)
        n_r_des = int(design.sum())
        ex_init = (env_feat[:, 56:].abs().sum(-1) > 1e-4).float() if mode_tag == "full" else torch.zeros_like(r_stem_exp)
        r_env_sc = model.rna_site_scale(r_stem_exp, n_r_des, rho=env_feat[:, 54], exact_frac=ex_init)
        dh = env_mod(ctx.h[0], env_feat, env_ev) * r_env_sc[:, None]
    else:
        r_stem_exp = None
        n_r_des = 0
        dh = env_mod(ctx.h[0], env_feat, env_ev)

    ranks = rec[f"{side}_rank"].to(device).long()
    fixed_base = rec[f"{side}_fixed"].bool().to(device) & ~design
    rollout_tokens = rec[f"{side}_tokens"].to(device).long()
    q_ranks = ranks[query_pos]
    processed_batch = fixed_base[None, :] | (
        design[None, :] & (ranks[None, :] >= 0) & (ranks[None, :] < q_ranks[:, None])
    )
    tokens_batch = rollout_tokens[None, :].expand(len(query_pos), -1)
    with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=torch.float16):
        logits_batch, _ = wrapper.forward_exact_prefixes_differentiable(
            ctx, tokens_batch, processed_batch, delta_h_struct=dh
        )
    base_logits_q = logits_batch[torch.arange(len(query_pos), device=device), query_pos].float()

    phys_q = rec[f"{side}_v4_{mode_tag}_phys"].to(device)[q_iface]
    ev_q = phys_ev[q_iface]
    rho_q = rec[f"{side}_v4_{mode_tag}_rho"].to(device)[q_iface]
    ex_q = rec[f"{side}_v4_{mode_tag}_ex"].to(device)[q_iface]

    if side == "rna":
        stem_q = r_stem_exp[q_iface]
        _, raw_d = phys_mod(base_logits_q[:n_if], phys_q, ev_q, rho_q, ex_q, stem_q)
        dyn_sc = model.rna_site_scale(stem_q, n_r_des, rho=rho_q, exact_frac=ex_q)
        delta_phys = raw_d * dyn_sc[:, None].to(raw_d.dtype)
        iface_logits = base_logits_q[:n_if] + delta_phys
    else:
        ones_st = torch.ones_like(rho_q)
        iface_logits, delta_phys = phys_mod(base_logits_q[:n_if], phys_q, ev_q, rho_q, ex_q, ones_st)

    tgt = rec[f"{side}_target"].to(device).long()[q_iface]
    pr_if = unshifted_prior_q[:n_if]
    native = iface_logits.gather(1, tgt[:, None]).squeeze(1)
    comp = torch.logsumexp(iface_logits.scatter(1, tgt[:, None], -1e4), dim=-1)
    preserve = pr_if.argmax(-1) == tgt
    margin_m = 0.25 if side == "rna" else 0.30
    rank_loss = (
        F.softplus((comp - native + margin_m) / 0.7) * torch.where(preserve, preserve_weight, 1.0)
    ).mean()

    macro_w = min(1.75, max(0.6, 18.0 / math.sqrt(max(int(design.sum()), 4)))) if side == "rna" else 1.0
    loss = macro_w * (rank_loss + 0.012 * (delta_phys ** 2).mean())
    if preserve.any() and kl_weight > 0:
        kl = F.kl_div(
            F.log_softmax(iface_logits[preserve], dim=-1),
            F.softmax(pr_if[preserve], dim=-1),
            reduction="batchmean",
        )
        loss = loss + macro_w * kl_weight * kl

    if len(q_non) > 0 and cascade_kl_weight > 0:
        cas_kl = F.kl_div(
            F.log_softmax(base_logits_q[n_if:], dim=-1),
            F.softmax(unshifted_prior_q[n_if:], dim=-1),
            reduction="batchmean",
        )
        loss = loss + cascade_kl_weight * cas_kl
    return loss


@torch.no_grad()
def _evaluate_free_v4(
    model,
    records: list[dict],
    complex_bank: dict[str, dict],
    p_wrapper,
    r_wrapper,
    device: torch.device,
    eval_sides: tuple[str, ...] = ("protein", "rna"),
    allow_partner_full_atoms: bool = True,
) -> tuple[dict, list[dict]]:
    from prmpnn_benchmark.deep_phys_v4 import generate_deep_phys_v4_autoregressive

    model.eval()
    rows = []
    want_set = set(eval_sides)
    for rec in records:
        task = rec["task"]
        if task == "protein_only" and "protein" not in want_set:
            continue
        if task == "rna_only" and "rna" not in want_set:
            continue
        cid = rec["complex_id"]
        cx = complex_bank[cid]
        p_fix = rec["protein_fixed"].bool().to(device) & ~rec["protein_design"].bool().to(device)
        r_fix = rec["rna_fixed"].bool().to(device) & ~rec["rna_design"].bool().to(device)
        batch = {
            "protein_wrapper": p_wrapper, "rna_wrapper": r_wrapper,
            "protein_context": _ctx_to(cx["p_ctx"], device),
            "rna_context": _ctx_to(cx["r_ctx"], device),
            "protein_structure_only_logits": cx["p_struct_logits"].to(device),
            "protein_target": rec["protein_target"].to(device),
            "rna_target": rec["rna_target"].to(device),
            "protein_design": rec["protein_design"].to(device),
            "rna_design": rec["rna_design"].to(device),
            "protein_visible": p_fix,
            "rna_visible": r_fix,
            "protein_prior_visible": p_fix,
            "rna_prior_visible": r_fix,
            "protein_rank": rec["protein_rank"].to(device),
            "rna_rank": rec["rna_rank"].to(device),
        }
        gen = generate_deep_phys_v4_autoregressive(
            model, batch, protein_poly=cx["p_poly"], rna_poly=cx["r_poly"],
            protein_full_atoms=cx["p_atoms"], rna_full_atoms=cx["r_atoms"],
            allow_partner_full_atoms=allow_partner_full_atoms, temperature=0.0,
        )
        for side in ("protein", "rna"):
            if side not in want_set:
                continue
            design = batch[f"{side}_design"].bool()
            if not design.any():
                continue
            truth = batch[f"{side}_target"]
            before_ok = rec[f"{side}_tokens"].to(device) == truth
            after_ok = (gen.protein_sequence if side == "protein" else gen.rna_sequence) == truth
            imask = (cx["p_imask"] if side == "protein" else cx["r_imask"]).to(device)
            d_if = design & imask
            rows.append({
                "component": rec["component"],
                "complex_id": cid,
                "mask_mode": rec.get("mask_mode", "global"),
                "task": task,
                "side": side,
                "global_design": int(design.sum()),
                "global_repairs": int((~before_ok[design] & after_ok[design]).sum()),
                "global_regressions": int((before_ok[design] & ~after_ok[design]).sum()),
                "global_delta_pp": 100.0 * float(after_ok[design].float().mean() - before_ok[design].float().mean()),
                "iface_5A_design": int(d_if.sum()),
                "iface_5A_repairs": int((~before_ok[d_if] & after_ok[d_if]).sum()) if d_if.any() else 0,
                "iface_5A_regressions": int((before_ok[d_if] & ~after_ok[d_if]).sum()) if d_if.any() else 0,
                "iface_5A_delta_pp": (
                    100.0 * float(after_ok[d_if].float().mean() - before_ok[d_if].float().mean())
                    if d_if.any() else 0.0
                ),
            })
    return _summarize_rows_v3(rows), rows


def _featurize_record_v4(rec: dict, cx: dict, lib, device: torch.device, full_mode: bool) -> None:
    from prmpnn_benchmark.deep_phys_v4 import (
        compute_protein_v4_candidate_physics,
        compute_rna_v4_candidate_physics,
        encode_protein_v4_env,
        encode_rna_v4_env,
    )

    tag = "full" if full_mode else "safe"
    p_poly_d = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in cx["p_poly"].items()}
    r_poly_d = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in cx["r_poly"].items()}
    p_fix = rec["protein_fixed"].bool().to(device) & ~rec["protein_design"].bool().to(device)
    r_fix = rec["rna_fixed"].bool().to(device) & ~rec["rna_design"].bool().to(device)
    p_des = rec["protein_design"].bool().to(device)
    r_des = rec["rna_design"].bool().to(device)
    p_tok = rec["protein_tokens"].to(device)
    r_tok = rec["rna_tokens"].to(device)
    p_slg = cx["p_struct_logits"].to(device)

    pa = cx["p_atoms"] if (full_mode and bool(p_fix.any())) else None
    ra = cx["r_atoms"] if (full_mode and bool(r_fix.any())) else None

    if p_des.any():
        pe, pe_ev = encode_protein_v4_env(
            p_poly_d, r_poly_d, lib,
            protein_fixed=p_fix, rna_fixed=r_fix, rna_design=r_des,
            protein_tokens=p_tok, rna_tokens=r_tok, rna_full_atoms=ra,
        )
        pf, pf_ev, p_rho, p_ex = compute_protein_v4_candidate_physics(
            p_poly_d, r_poly_d, lib,
            protein_rank=rec["protein_rank"].to(device), rna_tokens=r_tok,
            rna_fixed=r_fix, rna_design=r_des, rna_visible=rec["rna_visible"].bool().to(device),
            rna_rank=rec["rna_rank"].to(device), rna_full_atoms=ra,
        )
        rec[f"protein_v4_{tag}_env"], rec[f"protein_v4_{tag}_env_ev"] = pe.cpu(), pe_ev.cpu()
        rec[f"protein_v4_{tag}_phys"], rec[f"protein_v4_{tag}_phys_ev"] = pf.cpu(), pf_ev.cpu()
        rec[f"protein_v4_{tag}_rho"], rec[f"protein_v4_{tag}_ex"] = p_rho.cpu(), p_ex.cpu()

    if r_des.any():
        re, re_ev = encode_rna_v4_env(
            r_poly_d, p_poly_d,
            protein_fixed=p_fix, protein_design=p_des, protein_tokens=p_tok,
            protein_struct_logits=p_slg, protein_full_atoms=pa,
        )
        rf, rf_ev, r_rho, r_ex = compute_rna_v4_candidate_physics(
            r_poly_d, p_poly_d, lib,
            rna_rank=rec["rna_rank"].to(device), protein_tokens=p_tok,
            protein_fixed=p_fix, protein_design=p_des,
            protein_visible=rec["protein_visible"].bool().to(device),
            protein_rank=rec["protein_rank"].to(device),
            protein_struct_logits=p_slg, protein_full_atoms=pa,
        )
        rec[f"rna_v4_{tag}_env"], rec[f"rna_v4_{tag}_env_ev"] = re.cpu(), re_ev.cpu()
        rec[f"rna_v4_{tag}_phys"], rec[f"rna_v4_{tag}_phys_ev"] = rf.cpu(), rf_ev.cpu()
        rec[f"rna_v4_{tag}_rho"], rec[f"rna_v4_{tag}_ex"] = r_rho.cpu(), r_ex.cpu()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v1-feat-cache", default="artifacts/cache/deep_phys_feat_v1.pt")
    parser.add_argument("--v3-multimask-cache", default="artifacts/cache/deep_phys_v3_multimask.pt")
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs-protein", type=int, default=16)
    parser.add_argument("--epochs-rna", type=int, default=18)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--lr-protein", type=float, default=1.1e-3)
    parser.add_argument("--lr-rna", type=float, default=8.5e-4)
    parser.add_argument("--max-complexes", type=int, default=0, help=">0 for rapid smoke test")
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args()

    t0 = time.time()
    from train_prmpnn import _install_pri_root
    from prmpnn_benchmark.deep_phys_v4 import DeepPhysV4Adapter
    from prmpnn_benchmark.physical_field_v2 import (
        build_conformer_library_v2,
        compute_rna_stem_pairing_exposure,
    )
    from prmpnn_benchmark.prior import FrozenMPNNWrapper

    config = yaml.safe_load((root / "configs/benchmark_normalized_geometry_v1.yaml").read_text())
    _install_pri_root(config)
    from pri import priors

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    pp, rp = priors.load(str(device))
    p_wrapper, r_wrapper = FrozenMPNNWrapper(pp), FrozenMPNNWrapper(rp)
    p_sha_before = p_wrapper.parameter_sha256()
    r_sha_before = r_wrapper.parameter_sha256()

    saved_v1 = torch.load(root / args.v1_feat_cache, map_location="cpu", weights_only=False)
    global_ds = saved_v1["datasets"]
    complex_bank = saved_v1["complex_bank"]
    for split in ("fit", "inner", "held"):
        for rec in global_ds[split]:
            rec["mask_mode"] = "global"

    iface_ds = torch.load(root / args.v3_multimask_cache, map_location="cpu", weights_only=False)["iface_datasets"]
    datasets = {split: global_ds[split] + iface_ds[split] for split in ("fit", "inner", "held")}

    if args.max_complexes > 0:
        for split in ("fit", "inner", "held"):
            keep_cids = list(dict.fromkeys(r["complex_id"] for r in datasets[split]))[: args.max_complexes]
            keep_set = set(keep_cids)
            datasets[split] = [r for r in datasets[split] if r["complex_id"] in keep_set]
        active_cids = {r["complex_id"] for sp in ("fit", "inner", "held") for r in datasets[sp]}
        complex_bank = {cid: cx for cid, cx in complex_bank.items() if cid in active_cids}

    fit_cids = sorted({r["complex_id"] for r in datasets["fit"] if r["complex_id"] in complex_bank})
    lib = build_conformer_library_v2([complex_bank[cid]["pay"] for cid in fit_cids], m_protein=8, m_rna=3).to(device)

    with torch.no_grad():
        for cid, cx in complex_bank.items():
            pay = cx.pop("pay")
            cx["p_atoms"] = pay["atoms"]["protein"]
            cx["r_atoms"] = pay["atoms"]["rna"]
            cx["rna_stem_exp"] = compute_rna_stem_pairing_exposure(cx["r_poly"]).cpu()
            p_ctx_d = _ctx_to(cx["p_ctx"], device)
            n_p = int(p_ctx_d.n)
            cx["p_struct_logits"] = p_wrapper.forward_teacher_forced(
                p_ctx_d,
                torch.zeros(n_p, dtype=torch.long, device=device),
                torch.zeros(n_p, dtype=torch.bool, device=device),
                torch.arange(n_p, dtype=torch.long, device=device),
                design_mask=torch.ones(n_p, dtype=torch.bool, device=device),
                use_rank_causal=False,
            ).logits.cpu()

    p_env_s, r_env_s, p_phys_s, r_phys_s = [], [], [], []
    with torch.no_grad():
        for split in ("fit", "inner", "held"):
            for rec in datasets[split]:
                cid = rec["complex_id"]
                if cid not in complex_bank:
                    continue
                cx = complex_bank[cid]
                _featurize_record_v4(rec, cx, lib, device, full_mode=False)
                has_any_fix = bool(
                    (rec["protein_fixed"].bool() & ~rec["protein_design"].bool()).any()
                    or (rec["rna_fixed"].bool() & ~rec["rna_design"].bool()).any()
                )
                if has_any_fix:
                    _featurize_record_v4(rec, cx, lib, device, full_mode=True)
                if split == "fit":
                    mtag = "full" if (has_any_fix and "protein_v4_full_env" in rec) else "safe"
                    if f"protein_v4_{mtag}_env" in rec and rec[f"protein_v4_{mtag}_env_ev"].any():
                        p_env_s.append(rec[f"protein_v4_{mtag}_env"][rec[f"protein_v4_{mtag}_env_ev"]])
                    if f"protein_v4_{mtag}_phys" in rec and rec[f"protein_v4_{mtag}_phys_ev"].any():
                        p_phys_s.append(rec[f"protein_v4_{mtag}_phys"][rec[f"protein_v4_{mtag}_phys_ev"]])
                    rtag = "full" if (has_any_fix and "rna_v4_full_env" in rec) else "safe"
                    if f"rna_v4_{rtag}_env" in rec and rec[f"rna_v4_{rtag}_env_ev"].any():
                        r_env_s.append(rec[f"rna_v4_{rtag}_env"][rec[f"rna_v4_{rtag}_env_ev"]])
                    if f"rna_v4_{rtag}_phys" in rec and rec[f"rna_v4_{rtag}_phys_ev"].any():
                        r_phys_s.append(rec[f"rna_v4_{rtag}_phys"][rec[f"rna_v4_{rtag}_phys_ev"]])

    model = DeepPhysV4Adapter(lib).to(device)
    p_cat, r_cat = torch.cat(p_phys_s, 0), torch.cat(r_phys_s, 0)
    with torch.no_grad():
        model.protein_env.env_std.copy_(torch.cat(p_env_s, 0).std(0).clamp_min(0.05).to(device))
        model.rna_env.env_std.copy_(torch.cat(r_env_s, 0).std(0).clamp_min(0.05).to(device))
        model.protein_phys.phys_mean.copy_(p_cat.mean(0).to(device))
        model.protein_phys.phys_std.copy_(p_cat.std(0).clamp_min(0.05).to(device))
        model.rna_phys.phys_mean.copy_(r_cat.mean(0).to(device))
        model.rna_phys.phys_std.copy_(r_cat.std(0).clamp_min(0.05).to(device))

    print(json.dumps({
        "v4_ready_sec": round(time.time() - t0, 2),
        "params_protein": sum(p.numel() for p in list(model.protein_env.parameters()) + list(model.protein_phys.parameters())),
        "params_rna": sum(p.numel() for p in list(model.rna_env.parameters()) + list(model.rna_phys.parameters())),
    }), flush=True)

    fit_by_comp = defaultdict(list)
    for rec in datasets["fit"]:
        if rec["complex_id"] in complex_bank:
            fit_by_comp[rec["component"]].append(rec)
    fit_comp_ids = list(fit_by_comp)

    selected_epochs = {}
    inner_history = {"protein": [], "rna": []}

    for side, n_epochs, lr, preserve_w, kl_w, cas_w, checks in (
        ("protein", args.epochs_protein, args.lr_protein, 1.00, 0.35, 1.10,
         ("global|protein_only/protein", "global|joint/protein",
          "interface_region|protein_only/protein", "interface_region|joint/protein")),
        ("rna", args.epochs_rna, args.lr_rna, 1.35, 0.60, 1.35,
         ("global|rna_only/rna", "global|joint/rna",
          "interface_region|rna_only/rna", "interface_region|joint/rna")),
    ):
        wrapper = p_wrapper if side == "protein" else r_wrapper
        env_mod = model.protein_env if side == "protein" else model.rna_env
        phys_mod = model.protein_phys if side == "protein" else model.rna_phys
        params = list(env_mod.parameters()) + list(phys_mod.parameters())
        opt = torch.optim.AdamW([
            {"params": list(env_mod.parameters()), "lr": lr * 0.55, "weight_decay": 3.0e-2},
            {"params": list(phys_mod.parameters()), "lr": lr * 1.35, "weight_decay": 2.0e-2},
        ])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(n_epochs, 1), eta_min=lr * 0.08)

        best_ep, best_score = 0, 0.0
        best_state = {
            "env": {k: v.detach().cpu().clone() for k, v in env_mod.state_dict().items()},
            "phys": {k: v.detach().cpu().clone() for k, v in phys_mod.state_dict().items()},
        }

        for ep in range(1, n_epochs + 1):
            model.train()
            ep_rng = np.random.default_rng(args.seed + (5000 if side == "protein" else 7000) + ep)
            ep_losses = []
            for comp in ep_rng.permutation(fit_comp_ids):
                recs = [r for r in fit_by_comp[comp] if r[f"{side}_design"].bool().any()]
                if not recs:
                    continue
                opt.zero_grad(set_to_none=True)
                valid_terms = 0
                for rec in recs:
                    # 75% task-aware full partner atoms, 25% safe_only dropout!
                    use_full = bool(ep_rng.random() < 0.75)
                    loss = _side_loss_v4(
                        model, side, rec, complex_bank[rec["complex_id"]], wrapper,
                        device, ep_rng, use_full_atoms=use_full,
                        preserve_weight=preserve_w, kl_weight=kl_w, cascade_kl_weight=cas_w,
                    )
                    if loss is not None:
                        (loss / len(recs)).backward()
                        ep_losses.append(float(loss.detach()))
                        valid_terms += 1
                if valid_terms > 0:
                    torch.nn.utils.clip_grad_norm_(params, 1.5)
                    opt.step()
            sched.step()

            if ep % args.eval_every == 0 or ep == n_epochs:
                inner_sum, _ = _evaluate_free_v4(
                    model, datasets["inner"], complex_bank, p_wrapper, r_wrapper,
                    device, eval_sides=(side,), allow_partner_full_atoms=True,
                )
                vals = [inner_sum.get(k, {}).get("macro_delta_pp", 0.0) for k in checks]
                tot_rep = sum(inner_sum.get(k, {}).get("repairs", 0) for k in checks)
                tot_reg = sum(inner_sum.get(k, {}).get("regressions", 0) for k in checks)
                prec = tot_rep / max(tot_rep + tot_reg, 1)
                if side == "protein":
                    ok = min(vals) > -0.25 and tot_rep > tot_reg
                    comp_score = prec * (4.0 * float(np.mean(vals[:2])) + 1.5 * float(np.mean(vals[2:]))) if ok else -999.0
                else:
                    g_m, if_m = float(np.mean(vals[:2])), float(np.mean(vals[2:]))
                    ok = g_m > 0.0 and if_m > 0.0 and tot_rep > tot_reg
                    comp_score = (prec ** 2) * (1.0 + 0.55 * g_m + 0.55 * if_m + 0.25 * max(min(vals), -1.5)) if ok else -999.0

                inner_history[side].append({"epoch": ep, "inner_summary": inner_sum, "composite": comp_score})
                print(json.dumps({
                    "v4_side": side, "ep": ep,
                    "loss": round(float(np.mean(ep_losses)) if ep_losses else 0.0, 4),
                    "inner_pp": {k: round(inner_sum.get(k, {}).get("macro_delta_pp", 0.0), 3) for k in checks},
                    "rep_reg": {k: f"{inner_sum.get(k, {}).get('repairs', 0)}/{inner_sum.get(k, {}).get('regressions', 0)}" for k in checks},
                    "prec": round(prec, 3), "comp": round(comp_score, 4),
                }), flush=True)
                if comp_score > best_score:
                    best_score, best_ep = comp_score, ep
                    best_state = {
                        "env": {k: v.detach().cpu().clone() for k, v in env_mod.state_dict().items()},
                        "phys": {k: v.detach().cpu().clone() for k, v in phys_mod.state_dict().items()},
                    }

        env_mod.load_state_dict({k: v.to(device) for k, v in best_state["env"].items()})
        phys_mod.load_state_dict({k: v.to(device) for k, v in best_state["phys"].items()})
        for p in params:
            p.requires_grad_(False)
        selected_epochs[side] = best_ep
        print(json.dumps({"v4_side_frozen": side, "selected_epoch": best_ep, "score": round(best_score, 4)}), flush=True)

    assert p_wrapper.parameter_sha256() == p_sha_before
    assert r_wrapper.parameter_sha256() == r_sha_before

    held_full, held_full_rows = _evaluate_free_v4(
        model, datasets["held"], complex_bank, p_wrapper, r_wrapper,
        device, eval_sides=("protein", "rna"), allow_partner_full_atoms=True,
    )
    held_safe, held_safe_rows = _evaluate_free_v4(
        model, datasets["held"], complex_bank, p_wrapper, r_wrapper,
        device, eval_sides=("protein", "rna"), allow_partner_full_atoms=False,
    )

    out_path = root / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "architecture": model.architecture_tag,
        "atom_policy": "dual_tier_task_aware_and_safe",
        "model": model.state_dict(),
        "selected_epochs": selected_epochs,
        "training_script_sha256": _hash(Path(__file__)),
    }, out_path.with_suffix(".pt"))
    out_path.write_text(json.dumps({
        "architecture": model.architecture_tag,
        "selected_epochs": selected_epochs,
        "inner_history": inner_history,
        "held_task_aware_full": held_full,
        "held_safe_only": held_safe,
        "test_accessed": False, "val_accessed": False,
        "elapsed_sec": round(time.time() - t0, 2),
        "held_full_rows": held_full_rows,
        "held_safe_rows": held_safe_rows,
    }, indent=2))
    print(json.dumps({
        "DONE_V4": str(out_path),
        "selected_epochs": selected_epochs,
        "held_task_aware_full": {
            k: {
                "macro_pp": round(v["macro_delta_pp"], 3),
                "ci95": [round(x, 3) for x in v["component_bootstrap_95ci_pp"]],
                "rep_reg": f"{v['repairs']}/{v['regressions']}",
                "iface5A_pp": round(v["iface_5A_macro_delta_pp"], 3),
                "iface5A_rep_reg": f"{v['iface_5A_repairs']}/{v['iface_5A_regressions']}",
            }
            for k, v in sorted(held_full.items())
        },
        "held_safe_only": {
            k: {
                "macro_pp": round(v["macro_delta_pp"], 3),
                "ci95": [round(x, 3) for x in v["component_bootstrap_95ci_pp"]],
                "rep_reg": f"{v['repairs']}/{v['regressions']}",
            }
            for k, v in sorted(held_safe.items())
        },
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
