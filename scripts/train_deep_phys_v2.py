"""AMP-accelerated trainer for PRMPNN-vNext v2 (ESP Dipoles + Cation-Pi + Stem Shield)."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
import yaml


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _ctx_to(ctx, device: torch.device | str):
    return SimpleNamespace(
        h=ctx.h.to(device), e=ctx.e.to(device), idx=ctx.idx.to(device),
        mask=ctx.mask.to(device), order=ctx.order.to(device),
        n=int(ctx.n), device=torch.device(device),
    )


def _bootstrap_ci(values: list[float]) -> list[float]:
    if not values:
        return [0.0, 0.0]
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(20261125)
    sample = rng.integers(len(arr), size=(3000, len(arr)))
    return [float(x) for x in np.quantile(arr[sample].mean(1), [0.025, 0.975])]


def _summarize_eval_rows(rows: list[dict]) -> dict:
    groups = defaultdict(list)
    for row in rows:
        groups[f"{row['task']}/{row['side']}"].append(row)
    summary = {}
    for cond, recs in sorted(groups.items()):
        g_deltas = [r["global_delta_pp"] for r in recs]
        i_deltas = [r["iface_5A_delta_pp"] for r in recs if r["iface_5A_design"] > 0]
        summary[cond] = {
            "components": len(recs),
            "macro_delta_pp": float(np.mean(g_deltas)),
            "component_bootstrap_95ci_pp": _bootstrap_ci(g_deltas),
            "repairs": sum(r["global_repairs"] for r in recs),
            "regressions": sum(r["global_regressions"] for r in recs),
            "iface_5A_components": len(i_deltas),
            "iface_5A_macro_delta_pp": float(np.mean(i_deltas)) if i_deltas else 0.0,
            "iface_5A_bootstrap_95ci_pp": _bootstrap_ci(i_deltas),
            "iface_5A_repairs": sum(r["iface_5A_repairs"] for r in recs),
            "iface_5A_regressions": sum(r["iface_5A_regressions"] for r in recs),
            "direct_env_repairs": sum(r["direct_env_repairs"] for r in recs),
            "direct_env_regressions": sum(r["direct_env_regressions"] for r in recs),
            "cascade_no_env_repairs": sum(r["cascade_repairs"] for r in recs),
            "cascade_no_env_regressions": sum(r["cascade_regressions"] for r in recs),
        }
    return summary


def _side_loss_v2(
    model,
    side: str,
    rec: dict,
    cx: dict,
    wrapper,
    device: torch.device,
    rng: np.random.Generator,
    preserve_weight: float = 0.85,
    kl_weight: float = 0.30,
    cascade_kl_weight: float = 1.0,
) -> torch.Tensor | None:
    design = rec[f"{side}_design"].bool().to(device)
    if not design.any():
        return None
    phys_ev = rec[f"{side}_phys_v2_ev"].to(device)
    env_ev = rec[f"{side}_env_ev"].to(device)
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
    max_non_q = min(4, max(1, 800 // max(n_len, 1))) if model.use_env_shift else 0
    if max_non_q > 0 and len(non_iface_design) > 0:
        if len(non_iface_design) > max_non_q:
            perm_n = rng.choice(len(non_iface_design), size=max_non_q, replace=False)
            q_non = non_iface_design[torch.as_tensor(perm_n, device=device, dtype=torch.long)]
        else:
            q_non = non_iface_design
        query_pos = torch.cat([q_iface, q_non], dim=0)
    else:
        q_non = active_iface[:0]
        query_pos = q_iface

    n_if = len(q_iface)
    prior_step_all = rec[f"{side}_prior_logits"].to(device)
    unshifted_prior_q = prior_step_all[query_pos].detach()

    if model.use_env_shift:
        ctx = _ctx_to(raw_ctx, device)
        env_mod = model.protein_env if side == "protein" else model.rna_env
        dh = env_mod(ctx.h[0], rec[f"{side}_env"].to(device), env_ev)
        if side == "rna" and "rna_stem_exp" in cx:
            dh = dh * cx["rna_stem_exp"].to(device=device, dtype=dh.dtype)[:, None]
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
    else:
        base_logits_q = unshifted_prior_q

    phys_mod = model.protein_phys if side == "protein" else model.rna_phys
    if model.use_phys_head:
        phys_q = rec[f"{side}_phys_v2"].to(device)[q_iface]
        ev_q = phys_ev[q_iface]
        _, delta_phys = phys_mod(base_logits_q[:n_if], phys_q, ev_q)
        if side == "rna" and "rna_stem_exp" in cx:
            delta_phys = delta_phys * cx["rna_stem_exp"].to(device=device, dtype=delta_phys.dtype)[q_iface, None]
        iface_logits = base_logits_q[:n_if] + delta_phys
    else:
        iface_logits = base_logits_q[:n_if]
        delta_phys = torch.zeros_like(iface_logits)

    tgt = rec[f"{side}_target"].to(device).long()[q_iface]
    pr_if = unshifted_prior_q[:n_if]
    native = iface_logits.gather(1, tgt[:, None]).squeeze(1)
    comp = torch.logsumexp(iface_logits.scatter(1, tgt[:, None], -1e4), dim=-1)
    preserve = pr_if.argmax(-1) == tgt
    rank_loss = (
        F.softplus((comp - native + 0.25) / 0.7) * torch.where(preserve, preserve_weight, 1.0)
    ).mean()

    loss = rank_loss + 0.015 * (delta_phys ** 2).mean()
    if preserve.any() and kl_weight > 0:
        kl = F.kl_div(
            F.log_softmax(iface_logits[preserve], dim=-1),
            F.softmax(pr_if[preserve], dim=-1),
            reduction="batchmean",
        )
        loss = loss + kl_weight * kl

    if len(q_non) > 0 and cascade_kl_weight > 0:
        cas_kl = F.kl_div(
            F.log_softmax(base_logits_q[n_if:], dim=-1),
            F.softmax(unshifted_prior_q[n_if:], dim=-1),
            reduction="batchmean",
        )
        loss = loss + cascade_kl_weight * cas_kl
    return loss


@torch.no_grad()
def _evaluate_free_v2(
    model, records: list[dict], complex_bank: dict[str, dict],
    p_wrapper, r_wrapper, device: torch.device,
    eval_sides: tuple[str, ...] = ("protein", "rna"),
) -> tuple[dict, list[dict]]:
    from prmpnn_benchmark.deep_phys_v2 import generate_deep_phys_v2_autoregressive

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
        batch = {
            "protein_wrapper": p_wrapper, "rna_wrapper": r_wrapper,
            "protein_context": _ctx_to(cx["p_ctx"], device),
            "rna_context": _ctx_to(cx["r_ctx"], device),
            "protein_target": rec["protein_target"].to(device),
            "rna_target": rec["rna_target"].to(device),
            "protein_design": rec["protein_design"].to(device),
            "rna_design": rec["rna_design"].to(device),
            "protein_visible": rec["protein_fixed"].to(device),
            "rna_visible": rec["rna_fixed"].to(device),
            "protein_prior_visible": rec["protein_fixed"].to(device),
            "rna_prior_visible": rec["rna_fixed"].to(device),
            "protein_rank": rec["protein_rank"].to(device),
            "rna_rank": rec["rna_rank"].to(device),
        }
        gen = generate_deep_phys_v2_autoregressive(
            model, batch,
            protein_poly=cx["p_poly"], rna_poly=cx["r_poly"],
            protein_full_atoms=cx["pay"]["atoms"]["protein"],
            rna_full_atoms=cx["pay"]["atoms"]["rna"],
            temperature=0.0,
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
            env_ev = rec[f"{side}_env_ev"].to(device)
            d_direct = design & env_ev
            d_cascade = design & ~env_ev
            rows.append({
                "component": rec["component"], "complex_id": cid, "task": task, "side": side,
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
                "direct_env_repairs": int((~before_ok[d_direct] & after_ok[d_direct]).sum()) if d_direct.any() else 0,
                "direct_env_regressions": int((before_ok[d_direct] & ~after_ok[d_direct]).sum()) if d_direct.any() else 0,
                "cascade_repairs": int((~before_ok[d_cascade] & after_ok[d_cascade]).sum()) if d_cascade.any() else 0,
                "cascade_regressions": int((before_ok[d_cascade] & ~after_ok[d_cascade]).sum()) if d_cascade.any() else 0,
            })
    return _summarize_eval_rows(rows), rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v1-feat-cache", default="artifacts/cache/deep_phys_feat_v1.pt")
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs-protein", type=int, default=12)
    parser.add_argument("--epochs-rna", type=int, default=16)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--lr-protein", type=float, default=1.2e-3)
    parser.add_argument("--lr-rna", type=float, default=8.0e-4)
    parser.add_argument("--no-env-shift", action="store_true")
    parser.add_argument("--seed", type=int, default=20261129)
    args = parser.parse_args()

    t0 = time.time()
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root / "scripts"), str(root)]
    from train_prmpnn import _install_pri_root
    from prmpnn_benchmark.deep_phys_v2 import DeepPhysV2Adapter
    from prmpnn_benchmark.physical_field_v2 import (
        build_conformer_library_v2,
        compute_causal_candidate_physics_v2,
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
    p_sha0, r_sha0 = p_wrapper.parameter_sha256(), r_wrapper.parameter_sha256()

    saved = torch.load(root / args.v1_feat_cache, map_location="cpu", weights_only=False)
    datasets = saved["datasets"]
    complex_bank = saved["complex_bank"]
    norms_v1 = saved["norms"]

    fit_cids = sorted({r["complex_id"] for r in datasets["fit"] if r["complex_id"] in complex_bank})
    lib = build_conformer_library_v2([complex_bank[c]["pay"] for c in fit_cids], m_protein=8, m_rna=3).to(device)
    for cid, cx in complex_bank.items():
        cx["rna_stem_exp"] = compute_rna_stem_pairing_exposure(cx["r_poly"]).cpu()

    p_phys_samples, r_phys_samples = [], []
    with torch.no_grad():
        for split in ("fit", "inner", "held"):
            for rec in datasets[split]:
                cid = rec["complex_id"]
                if cid not in complex_bank:
                    continue
                cx = complex_bank[cid]
                p_poly_d = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in cx["p_poly"].items()}
                r_poly_d = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in cx["r_poly"].items()}
                p_fixed = rec["protein_fixed"].bool().to(device) & ~rec["protein_design"].bool().to(device)
                r_fixed = rec["rna_fixed"].bool().to(device) & ~rec["rna_design"].bool().to(device)
                p_tok, r_tok = rec["protein_tokens"].to(device), rec["rna_tokens"].to(device)

                pf, pev = compute_causal_candidate_physics_v2(
                    p_poly_d, r_poly_d, "protein", lib,
                    target_rank=rec["protein_rank"].to(device), partner_tokens=r_tok,
                    partner_fixed=r_fixed, partner_design=rec["rna_design"].bool().to(device),
                    partner_visible=rec["rna_visible"].bool().to(device), partner_rank=rec["rna_rank"].to(device),
                    partner_full_atoms=cx["pay"]["atoms"]["rna"] if bool(r_fixed.any()) else None,
                )
                rf, rev = compute_causal_candidate_physics_v2(
                    r_poly_d, p_poly_d, "rna", lib,
                    target_rank=rec["rna_rank"].to(device), partner_tokens=p_tok,
                    partner_fixed=p_fixed, partner_design=rec["protein_design"].bool().to(device),
                    partner_visible=rec["protein_visible"].bool().to(device), partner_rank=rec["protein_rank"].to(device),
                    partner_full_atoms=cx["pay"]["atoms"]["protein"] if bool(p_fixed.any()) else None,
                )
                rec["protein_phys_v2"], rec["protein_phys_v2_ev"] = pf.cpu(), pev.cpu()
                rec["rna_phys_v2"], rec["rna_phys_v2_ev"] = rf.cpu(), rev.cpu()
                if split == "fit":
                    if pev.any():
                        p_phys_samples.append(pf[pev].cpu())  # [N_ev, 20, 15]
                    if rev.any():
                        r_phys_samples.append(rf[rev].cpu())  # [N_ev, 4, 15]

    p_cat = torch.cat(p_phys_samples, 0)
    r_cat = torch.cat(r_phys_samples, 0)
    model = DeepPhysV2Adapter(lib, use_env_shift=not args.no_env_shift).to(device)
    model.set_normalizers(
        p_env_std=norms_v1["p_env_std"],
        r_env_std=norms_v1["r_env_std"],
        p_phys_mean=p_cat.mean(dim=0),
        p_phys_std=p_cat.std(dim=0).clamp_min(0.05),
        r_phys_mean=r_cat.mean(dim=0),
        r_phys_std=r_cat.std(dim=0).clamp_min(0.05),
    )
    print(json.dumps({"v2_ready_sec": round(time.time() - t0, 2)}), flush=True)

    fit_by_comp = defaultdict(list)
    for rec in datasets["fit"]:
        if rec["complex_id"] in complex_bank:
            fit_by_comp[rec["component"]].append(rec)
    fit_comp_ids = list(fit_by_comp)

    best_epochs = {"protein": 0, "rna": 0}
    inner_histories = {"protein": [], "rna": []}

    for side, max_ep, lr_env, lr_phys in (
        ("protein", args.epochs_protein, args.lr_protein * 0.5, args.lr_protein * 1.5),
        ("rna", args.epochs_rna, args.lr_rna * 0.5, args.lr_rna * 1.5),
    ):
        env_mod = model.protein_env if side == "protein" else model.rna_env
        phys_mod = model.protein_phys if side == "protein" else model.rna_phys
        params = list(env_mod.parameters()) + list(phys_mod.parameters())
        opt = torch.optim.AdamW([
            {"params": list(env_mod.parameters()), "lr": lr_env, "weight_decay": 3e-2},
            {"params": list(phys_mod.parameters()), "lr": lr_phys, "weight_decay": 2e-2},
        ])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_ep, eta_min=lr_env * 0.1)
        wrapper = p_wrapper if side == "protein" else r_wrapper
        checks = (f"{side}_only/{side}", f"joint/{side}")

        pres_w = 0.85 if side == "protein" else 1.65
        kl_w = 0.30 if side == "protein" else 0.85
        cas_w = 1.00 if side == "protein" else 1.50
        best_state = {
            "env": {k: v.detach().cpu().clone() for k, v in env_mod.state_dict().items()},
            "phys": {k: v.detach().cpu().clone() for k, v in phys_mod.state_dict().items()},
        }
        best_score = 0.0
        for ep in range(1, max_ep + 1):
            model.train()
            ep_rng = np.random.default_rng(args.seed + (1000 if side == "rna" else 0) + ep)
            ep_losses = []
            for comp in ep_rng.permutation(fit_comp_ids):
                recs = fit_by_comp[comp]
                opt.zero_grad(set_to_none=True)
                valid_terms = 0
                for rec in recs:
                    loss = _side_loss_v2(
                        model, side, rec, complex_bank[rec["complex_id"]], wrapper, device, ep_rng,
                        preserve_weight=pres_w, kl_weight=kl_w, cascade_kl_weight=cas_w,
                    )
                    if loss is not None:
                        (loss / len(recs)).backward()
                        ep_losses.append(float(loss.detach()))
                        valid_terms += 1
                if valid_terms > 0:
                    torch.nn.utils.clip_grad_norm_(params, 1.5)
                    opt.step()
            sched.step()

            if ep % args.eval_every == 0 or ep == max_ep:
                inner_summary, _ = _evaluate_free_v2(
                    model, datasets["inner"], complex_bank, p_wrapper, r_wrapper, device, eval_sides=(side,)
                )
                g_vals = [inner_summary[k]["macro_delta_pp"] for k in checks]
                i_vals = [inner_summary[k]["iface_5A_macro_delta_pp"] for k in checks]
                lcb_vals = [inner_summary[k]["component_bootstrap_95ci_pp"][0] for k in checks]
                min_g, mean_g, mean_i = min(g_vals), float(np.mean(g_vals)), float(np.mean(i_vals))
                if side == "protein":
                    comp_score = (mean_g + 0.20 * mean_i) if (min_g > -0.15 and mean_g > 0.0) else -999.0
                else:
                    # Precision-weighted RNA selection: strictly >0 when min_g > 0 & net repairs > 0,
                    # strongly favoring high repair/(repair+regression) precision to cut short-chain outliers!
                    tot_rep = sum(inner_summary[k]["repairs"] for k in checks)
                    tot_reg = sum(inner_summary[k]["regressions"] for k in checks)
                    precision = tot_rep / max(tot_rep + tot_reg, 1)
                    comp_score = (
                        (precision ** 2) * (min_g + 0.50 * mean_g + 0.15 * max(mean_i, 0.0))
                        if (min_g > 0.0 and tot_rep > tot_reg) else -999.0
                    )
                inner_histories[side].append({
                    "epoch": ep, "fit_loss": float(np.mean(ep_losses)) if ep_losses else 0.0,
                    "inner_summary": inner_summary, "composite_score": comp_score,
                })
                print(json.dumps({
                    "v2_side": side, "epoch": ep,
                    "fit_loss": round(float(np.mean(ep_losses)) if ep_losses else 0.0, 4),
                    "inner_global_pp": {k: round(inner_summary[k]["macro_delta_pp"], 3) for k in checks},
                    "inner_iface5A_pp": {k: round(inner_summary[k]["iface_5A_macro_delta_pp"], 3) for k in checks},
                    "composite": round(comp_score, 4),
                }), flush=True)
                if comp_score > best_score:
                    best_score = comp_score
                    best_epochs[side] = ep
                    best_state = {
                        "env": {k: v.detach().cpu().clone() for k, v in env_mod.state_dict().items()},
                        "phys": {k: v.detach().cpu().clone() for k, v in phys_mod.state_dict().items()},
                    }

        env_mod.load_state_dict({k: v.to(device) for k, v in best_state["env"].items()})
        phys_mod.load_state_dict({k: v.to(device) for k, v in best_state["phys"].items()})
        print(json.dumps({"v2_side_frozen": side, "selected_epoch": best_epochs[side]}), flush=True)

    if p_wrapper.parameter_sha256() != p_sha0 or r_wrapper.parameter_sha256() != r_sha0:
        raise RuntimeError("frozen prior parameter hash changed!")

    held_free, held_rows = _evaluate_free_v2(
        model, datasets["held"], complex_bank, p_wrapper, r_wrapper, device, eval_sides=("protein", "rna")
    )
    checks_all = ("protein_only/protein", "rna_only/rna", "joint/protein", "joint/rna")
    out_path = root / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "architecture": model.architecture_tag,
        "use_env_shift": model.use_env_shift,
        "use_phys_head": model.use_phys_head,
        "model": model.state_dict(),
        "selected_epochs": best_epochs,
        "training_script_sha256": _hash(Path(__file__)),
    }, out_path.with_suffix(".pt"))
    report = {
        "architecture": model.architecture_tag,
        "args": vars(args),
        "selected_epochs": best_epochs,
        "inner_histories": inner_histories,
        "held_free": held_free,
        "bilateral_global_ci_gate_passed": bool(all(held_free[k]["component_bootstrap_95ci_pp"][0] > 0 for k in checks_all)),
        "bilateral_iface5A_ci_gate_passed": bool(all(held_free[k]["iface_5A_bootstrap_95ci_pp"][0] > 0 for k in checks_all)),
        "test_accessed": False, "val_accessed": False,
        "elapsed_sec": round(time.time() - t0, 2),
        "held_rows": held_rows,
    }
    out_path.write_text(json.dumps(report, indent=2))
    print(json.dumps({"DONE_V2": str(out_path), "selected_epochs": best_epochs}), flush=True)


if __name__ == "__main__":
    main()
