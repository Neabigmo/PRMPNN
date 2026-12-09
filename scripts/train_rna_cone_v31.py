"""Train v3.1 Rotamer-Free Launch-Cone RNA branch paired with frozen v3 Protein branch.

100% strict ``safe_only`` (never reads ``pay["atoms"]`` at featurization, training,
inner selection, or held evaluation).  Reuses v3's frozen Protein weights and
multi-mask (``global`` + ``interface_region``) rollout cache, training only the
rotamer-free sidechain launch-cone RNA branch (16 epochs, ~12 min) and evaluating
all 8 Held-40 bilateral x mask directions.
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


def _rna_loss_v31(
    model,
    rec: dict,
    cx: dict,
    r_wrapper,
    device: torch.device,
    rng: np.random.Generator,
    preserve_weight: float = 1.45,
    kl_weight: float = 0.70,
    cascade_kl_weight: float = 1.40,
) -> torch.Tensor | None:
    design = rec["rna_design"].bool().to(device)
    if not design.any():
        return None
    phys_ev = rec["rna_cone_phys_ev"].to(device)
    env_ev = rec["rna_cone_env_ev"].to(device)
    active_iface = torch.where(design & phys_ev)[0]
    if len(active_iface) == 0:
        return None

    raw_ctx = cx["r_ctx"]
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
    prior_step_all = rec["rna_prior_logits"].to(device)
    unshifted_prior_q = prior_step_all[query_pos].detach()

    ctx = _ctx_to(raw_ctx, device)
    env_feat = rec["rna_cone_env"].to(device)
    r_stem_exp = cx["rna_stem_exp"].to(device)
    n_r_des = int(design.sum())
    r_env_sc = model.rna_site_scale(r_stem_exp, n_r_des, rho=env_feat[:, -2])
    dh = model.rna_env(ctx.h[0], env_feat, env_ev) * r_env_sc[:, None]

    ranks = rec["rna_rank"].to(device).long()
    fixed_base = rec["rna_fixed"].bool().to(device) & ~design
    rollout_tokens = rec["rna_tokens"].to(device).long()
    q_ranks = ranks[query_pos]
    processed_batch = fixed_base[None, :] | (
        design[None, :] & (ranks[None, :] >= 0) & (ranks[None, :] < q_ranks[:, None])
    )
    tokens_batch = rollout_tokens[None, :].expand(len(query_pos), -1)
    with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=torch.float16):
        logits_batch, _ = r_wrapper.forward_exact_prefixes_differentiable(
            ctx, tokens_batch, processed_batch, delta_h_struct=dh
        )
    base_logits_q = logits_batch[torch.arange(len(query_pos), device=device), query_pos].float()

    phys_q = rec["rna_cone_phys"].to(device)[q_iface]
    ev_q = phys_ev[q_iface]
    rho_q = rec["rna_cone_rho"].to(device)[q_iface]
    _, raw_d = model.rna_phys(base_logits_q[:n_if], phys_q, ev_q, rho_q)
    dyn_sc = model.rna_site_scale(r_stem_exp[q_iface], n_r_des, rho=rho_q)
    delta_phys = raw_d * dyn_sc[:, None].to(raw_d.dtype)
    iface_logits = base_logits_q[:n_if] + delta_phys

    tgt = rec["rna_target"].to(device).long()[q_iface]
    pr_if = unshifted_prior_q[:n_if]
    native = iface_logits.gather(1, tgt[:, None]).squeeze(1)
    comp = torch.logsumexp(iface_logits.scatter(1, tgt[:, None], -1e4), dim=-1)
    preserve = pr_if.argmax(-1) == tgt
    rank_loss = (
        F.softplus((comp - native + 0.25) / 0.7) * torch.where(preserve, preserve_weight, 1.0)
    ).mean()

    macro_w = min(1.8, max(0.6, 18.0 / math.sqrt(max(n_r_des, 4))))
    loss = macro_w * (rank_loss + 0.015 * (delta_phys ** 2).mean())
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
def _evaluate_free_v31(
    model,
    records: list[dict],
    complex_bank: dict[str, dict],
    p_wrapper,
    r_wrapper,
    device: torch.device,
    eval_sides: tuple[str, ...] = ("protein", "rna"),
) -> tuple[dict, list[dict]]:
    from prmpnn_benchmark.rna_cone_field import generate_deep_phys_v31_autoregressive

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
        gen = generate_deep_phys_v31_autoregressive(
            model, batch, protein_poly=cx["p_poly"], rna_poly=cx["r_poly"], temperature=0.0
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v1-feat-cache", default="artifacts/cache/deep_phys_feat_v1.pt")
    parser.add_argument("--v3-multimask-cache", default="artifacts/cache/deep_phys_v3_multimask.pt")
    parser.add_argument("--v3-protein-ckpt", default="artifacts/audit/deep_phys_v3_full249_train_only_20261129.pt")
    parser.add_argument("--output", default="artifacts/audit/deep_phys_v31_full249_train_only_20261130.json")
    parser.add_argument("--epochs-rna", type=int, default=18)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--lr-rna", type=float, default=9.0e-4)
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args()

    t0 = time.time()
    from train_prmpnn import _install_pri_root
    from prmpnn_benchmark.physical_field_v2 import (
        ConformerLibraryV2,
        compute_rna_stem_pairing_exposure,
    )
    from prmpnn_benchmark.prior import FrozenMPNNWrapper
    from prmpnn_benchmark.rna_cone_field import (
        DeepPhysV31Adapter,
        compute_rna_cone_candidate_physics,
        encode_rna_cone_env,
    )

    config = yaml.safe_load((root / "configs/benchmark_normalized_geometry_v1.yaml").read_text())
    _install_pri_root(config)
    from pri import priors

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    pp, rp = priors.load(str(device))
    p_wrapper, r_wrapper = FrozenMPNNWrapper(pp), FrozenMPNNWrapper(rp)

    saved_v1 = torch.load(root / args.v1_feat_cache, map_location="cpu", weights_only=False)
    global_ds = saved_v1["datasets"]
    complex_bank = saved_v1["complex_bank"]
    for split in ("fit", "inner", "held"):
        for rec in global_ds[split]:
            rec["mask_mode"] = "global"

    iface_ds = torch.load(root / args.v3_multimask_cache, map_location="cpu", weights_only=False)["iface_datasets"]
    datasets = {split: global_ds[split] + iface_ds[split] for split in ("fit", "inner", "held")}

    v3_ckpt = torch.load(root / args.v3_protein_ckpt, map_location="cpu", weights_only=False)
    v3_sd = v3_ckpt["model"]
    lib = ConformerLibraryV2(
        v3_sd["lib_p_coords"], v3_sd["lib_p_mask"], v3_sd["lib_p_props"],
        v3_sd["lib_r_coords"], v3_sd["lib_r_mask"], v3_sd["lib_r_props"],
    ).to(device)

    # Strip native full-atom dicts & precompute structure-only protein logits per complex (100% safe_only!)
    with torch.no_grad():
        for cid, cx in complex_bank.items():
            cx.pop("pay", None)
            cx["rna_stem_exp"] = compute_rna_stem_pairing_exposure(cx["r_poly"]).cpu()
            p_ctx_d = _ctx_to(cx["p_ctx"], device)
            n_p = int(p_ctx_d.n)
            p_struct_lg = p_wrapper.forward_teacher_forced(
                p_ctx_d,
                torch.zeros(n_p, dtype=torch.long, device=device),
                torch.zeros(n_p, dtype=torch.bool, device=device),
                torch.arange(n_p, dtype=torch.long, device=device),
                design_mask=torch.ones(n_p, dtype=torch.bool, device=device),
                use_rank_causal=False,
            ).logits.cpu()
            cx["p_struct_logits"] = p_struct_lg

    r_env_s, r_phys_s = [], []
    with torch.no_grad():
        for split in ("fit", "inner", "held"):
            for rec in datasets[split]:
                cid = rec["complex_id"]
                if cid not in complex_bank or not rec["rna_design"].bool().any():
                    continue
                cx = complex_bank[cid]
                p_poly_d = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in cx["p_poly"].items()}
                r_poly_d = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in cx["r_poly"].items()}
                p_fix = rec["protein_fixed"].bool().to(device) & ~rec["protein_design"].bool().to(device)
                p_tok = rec["protein_tokens"].to(device)
                p_slg = cx["p_struct_logits"].to(device)

                re, re_ev = encode_rna_cone_env(
                    r_poly_d, p_poly_d,
                    protein_fixed=p_fix, protein_tokens=p_tok, protein_struct_logits=p_slg,
                )
                rf, rf_ev, r_rho = compute_rna_cone_candidate_physics(
                    r_poly_d, p_poly_d, lib,
                    rna_rank=rec["rna_rank"].to(device),
                    protein_tokens=p_tok, protein_fixed=p_fix,
                    protein_design=rec["protein_design"].bool().to(device),
                    protein_visible=rec["protein_visible"].bool().to(device),
                    protein_rank=rec["protein_rank"].to(device),
                    protein_struct_logits=p_slg,
                )
                rec["rna_cone_env"], rec["rna_cone_env_ev"] = re.cpu(), re_ev.cpu()
                rec["rna_cone_phys"], rec["rna_cone_phys_ev"], rec["rna_cone_rho"] = rf.cpu(), rf_ev.cpu(), r_rho.cpu()
                if split == "fit":
                    if re_ev.any():
                        r_env_s.append(re[re_ev].cpu())
                    if rf_ev.any():
                        r_phys_s.append(rf[rf_ev].cpu())

    model = DeepPhysV31Adapter(lib).to(device)
    model.protein_env.load_state_dict({k.removeprefix("protein_env."): v for k, v in v3_sd.items() if k.startswith("protein_env.")})
    model.protein_phys.load_state_dict({k.removeprefix("protein_phys."): v for k, v in v3_sd.items() if k.startswith("protein_phys.")})
    for p in model.protein_env.parameters():
        p.requires_grad_(False)
    for p in model.protein_phys.parameters():
        p.requires_grad_(False)

    r_cat = torch.cat(r_phys_s, 0)
    with torch.no_grad():
        model.rna_env.env_std.copy_(torch.cat(r_env_s, 0).std(0).clamp_min(0.05).to(device))
        model.rna_phys.phys_mean.copy_(r_cat.mean(0).to(device))
        model.rna_phys.phys_std.copy_(r_cat.std(0).clamp_min(0.05).to(device))

    print(json.dumps({
        "v31_cone_ready_sec": round(time.time() - t0, 2),
        "rna_params": sum(p.numel() for p in list(model.rna_env.parameters()) + list(model.rna_phys.parameters())),
    }), flush=True)

    fit_by_comp = defaultdict(list)
    for rec in datasets["fit"]:
        if rec["complex_id"] in complex_bank and rec["rna_design"].bool().any():
            fit_by_comp[rec["component"]].append(rec)
    fit_comp_ids = list(fit_by_comp)

    env_mod, phys_mod = model.rna_env, model.rna_phys
    params = list(env_mod.parameters()) + list(phys_mod.parameters())
    opt = torch.optim.AdamW([
        {"params": list(env_mod.parameters()), "lr": args.lr_rna * 0.5, "weight_decay": 3.5e-2},
        {"params": list(phys_mod.parameters()), "lr": args.lr_rna * 1.4, "weight_decay": 2.5e-2},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs_rna, eta_min=args.lr_rna * 0.08)
    checks = (
        "global|rna_only/rna",
        "global|joint/rna",
        "interface_region|rna_only/rna",
        "interface_region|joint/rna",
    )

    best_ep, best_score = 0, 0.0
    best_state = {
        "env": {k: v.detach().cpu().clone() for k, v in env_mod.state_dict().items()},
        "phys": {k: v.detach().cpu().clone() for k, v in phys_mod.state_dict().items()},
    }
    inner_hist = []

    for ep in range(1, args.epochs_rna + 1):
        model.train()
        ep_rng = np.random.default_rng(args.seed + 4000 + ep)
        ep_losses = []
        for comp in ep_rng.permutation(fit_comp_ids):
            recs = fit_by_comp[comp]
            opt.zero_grad(set_to_none=True)
            valid_terms = 0
            for rec in recs:
                loss = _rna_loss_v31(model, rec, complex_bank[rec["complex_id"]], r_wrapper, device, ep_rng)
                if loss is not None:
                    (loss / len(recs)).backward()
                    ep_losses.append(float(loss.detach()))
                    valid_terms += 1
            if valid_terms > 0:
                torch.nn.utils.clip_grad_norm_(params, 1.4)
                opt.step()
        sched.step()

        if ep % args.eval_every == 0 or ep == args.epochs_rna:
            inner_summary, _ = _evaluate_free_v31(
                model, datasets["inner"], complex_bank, p_wrapper, r_wrapper, device, eval_sides=("rna",)
            )
            vals = [inner_summary[k]["macro_delta_pp"] for k in checks]
            tot_rep = sum(inner_summary[k]["repairs"] for k in checks)
            tot_reg = sum(inner_summary[k]["regressions"] for k in checks)
            prec = tot_rep / max(tot_rep + tot_reg, 1)
            g_mean, if_mean = float(np.mean(vals[:2])), float(np.mean(vals[2:]))
            comp_score = (
                (prec ** 2) * (1.0 + 0.50 * g_mean + 0.50 * if_mean + 0.30 * max(min(vals), -1.5))
                if (g_mean > 0.0 and if_mean > 0.0 and tot_rep > tot_reg) else -999.0
            )
            inner_hist.append({"epoch": ep, "inner_summary": inner_summary, "composite": comp_score})
            print(json.dumps({
                "v31_rna_ep": ep,
                "loss": round(float(np.mean(ep_losses)) if ep_losses else 0.0, 4),
                "inner_pp": {k: round(inner_summary[k]["macro_delta_pp"], 3) for k in checks},
                "rep_reg": {k: f"{inner_summary[k]['repairs']}/{inner_summary[k]['regressions']}" for k in checks},
                "prec": round(prec, 3),
                "comp": round(comp_score, 4),
            }), flush=True)
            if comp_score > best_score:
                best_score, best_ep = comp_score, ep
                best_state = {
                    "env": {k: v.detach().cpu().clone() for k, v in env_mod.state_dict().items()},
                    "phys": {k: v.detach().cpu().clone() for k, v in phys_mod.state_dict().items()},
                }

    env_mod.load_state_dict({k: v.to(device) for k, v in best_state["env"].items()})
    phys_mod.load_state_dict({k: v.to(device) for k, v in best_state["phys"].items()})
    print(json.dumps({"v31_rna_frozen_ep": best_ep, "score": round(best_score, 4)}), flush=True)

    held_free, held_rows = _evaluate_free_v31(
        model, datasets["held"], complex_bank, p_wrapper, r_wrapper, device, eval_sides=("protein", "rna")
    )
    out_path = root / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    selected_epochs = {"protein": v3_ckpt["selected_epochs"]["protein"], "rna": best_ep}
    torch.save({
        "architecture": model.architecture_tag,
        "atom_policy": "safe_only",
        "model": model.state_dict(),
        "selected_epochs": selected_epochs,
        "training_script_sha256": _hash(Path(__file__)),
    }, out_path.with_suffix(".pt"))
    out_path.write_text(json.dumps({
        "architecture": model.architecture_tag,
        "atom_policy": "safe_only",
        "selected_epochs": selected_epochs,
        "inner_rna_history": inner_hist,
        "held_free": held_free,
        "test_accessed": False, "val_accessed": False,
        "elapsed_sec": round(time.time() - t0, 2),
        "held_rows": held_rows,
    }, indent=2))
    print(json.dumps({
        "DONE_V31": str(out_path),
        "selected_epochs": selected_epochs,
        "held_summary": {
            k: {
                "macro_pp": round(v["macro_delta_pp"], 3),
                "ci95": [round(x, 3) for x in v["component_bootstrap_95ci_pp"]],
                "rep_reg": f"{v['repairs']}/{v['regressions']}",
                "iface5A_pp": round(v["iface_5A_macro_delta_pp"], 3),
                "iface5A_rep_reg": f"{v['iface_5A_repairs']}/{v['iface_5A_regressions']}",
            }
            for k, v in sorted(held_free.items())
        },
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
