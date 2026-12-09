"""Train & evaluate PRMPNN-vNext v3 (100% Strict-Safe-Only Multi-Mask Bilateral Coupling).

Key fairness & performance design:
1. 100% Tier-A ``safe_only`` input parity with DirectDualPrior: native sidechain/
   base coordinates (``pay["atoms"]``) are NEVER read at featurization, training
   rollout, inner selection, or held evaluation!  Only ``ConformerLibraryV2``
   medoids estimated from ``fit``-Train are stored as model buffers.
2. Trains & selects jointly across BOTH ``global`` and ``interface_region``
   masks on the exact ``full249`` split (189 fit / 20 inner / 40 held), aligning
   local scaffold-conditioned decoding and global full-chain decoding.
3. Combines 4-probe Leontis-Westhof RNA base-edge environment, induced-fit
   sterically-filtered protein rotamer ensembles, per-site causal partner
   visibility ``rho_i``, and dsRNA stem-pairing exposure shielding.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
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


def _summarize_rows_v3(rows: list[dict]) -> dict:
    groups = defaultdict(list)
    for row in rows:
        groups[f"{row['mask_mode']}|{row['task']}/{row['side']}"].append(row)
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
        }
    return summary


def _build_interface_region_records(
    split_global_records: list[dict],
    data_rows: dict[str, dict],
    config: dict,
    pp,
    rp,
    device: torch.device,
    modules: dict,
) -> list[dict]:
    """Generate exact DirectPrior rollouts on ``interface_region`` for each component."""
    from prmpnn_benchmark.inference import generate_autoregressive
    from prmpnn_benchmark.tasks import UndefinedEvaluationTask, stable_seed
    from train_prmpnn import _prepare

    class DirectPrior:
        def __call__(self, **inputs):
            return {
                "protein_logits": inputs["protein_prior_logits"],
                "rna_logits": inputs["rna_prior_logits"],
            }

    seen_comp_cids = []
    seen = set()
    for rec in split_global_records:
        key = (rec["component"], rec["complex_id"])
        if key not in seen and rec["complex_id"] in data_rows:
            seen.add(key)
            seen_comp_cids.append(key)

    out_records = []
    task_specs = (
        ("protein_only", "interface_region", "known_partner", "protein_first"),
        ("rna_only", "interface_region", "known_partner", "rna_first"),
        ("joint", "interface_region", "partial_partner", "joint_random"),
    )
    for comp, cid in seen_comp_cids:
        base_cache: dict = {}
        for task_type, mask_mode, partner_cond, decode_pol in task_specs:
            seed = stable_seed("v3-iface-train", cid, task_type, mask_mode, decode_pol)
            try:
                batch = _prepare(
                    data_rows[cid], task_type, mask_mode, partner_cond, decode_pol,
                    seed, config, pp, rp, device, modules, base_cache=base_cache,
                )
            except UndefinedEvaluationTask:
                continue
            baseline = generate_autoregressive(DirectPrior(), batch, temperature=0.0)
            rec = {
                "complex_id": cid,
                "component": comp,
                "task": task_type,
                "mask_mode": "interface_region",
                "protein_design": batch["protein_design"].detach().cpu(),
                "rna_design": batch["rna_design"].detach().cpu(),
                "protein_fixed": (batch["protein_visible"].bool() & ~batch["protein_design"].bool()).detach().cpu(),
                "rna_fixed": (batch["rna_visible"].bool() & ~batch["rna_design"].bool()).detach().cpu(),
                "protein_visible": (batch["protein_visible"].bool() | batch["protein_design"].bool()).detach().cpu(),
                "rna_visible": (batch["rna_visible"].bool() | batch["rna_design"].bool()).detach().cpu(),
                "protein_rank": batch["protein_rank"].detach().cpu(),
                "rna_rank": batch["rna_rank"].detach().cpu(),
                "protein_target": batch["protein_target"].detach().cpu(),
                "rna_target": batch["rna_target"].detach().cpu(),
                "protein_prior_logits": baseline.protein_prior_step_logits.detach().cpu(),
                "rna_prior_logits": baseline.rna_prior_step_logits.detach().cpu(),
                "protein_tokens": baseline.protein_sequence.detach().cpu(),
                "rna_tokens": baseline.rna_sequence.detach().cpu(),
            }
            out_records.append(rec)
    return out_records


def _side_loss_v3(
    model,
    side: str,
    rec: dict,
    cx: dict,
    wrapper,
    device: torch.device,
    rng: np.random.Generator,
    preserve_weight: float,
    kl_weight: float,
    cascade_kl_weight: float,
) -> torch.Tensor | None:
    design = rec[f"{side}_design"].bool().to(device)
    if not design.any():
        return None
    phys_ev = rec[f"{side}_phys_v3_ev"].to(device)
    env_ev = rec[f"{side}_env_v3_ev"].to(device)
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
    max_non_q = min(4, max(1, 800 // max(n_len, 1)))
    if len(non_iface_design) > 0:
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

    ctx = _ctx_to(raw_ctx, device)
    env_feat = rec[f"{side}_env_v3"].to(device)
    if side == "protein":
        dh = model.protein_env(ctx.h[0], env_feat, env_ev)
    else:
        r_stem_exp = cx["rna_stem_exp"].to(device)
        n_r_des = int(design.sum())
        r_init_sc = model.rna_site_scale(r_stem_exp, env_feat[:, -1], n_r_des)
        dh = model.rna_env(ctx.h[0], env_feat, env_ev) * r_init_sc[:, None]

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

    phys_q = rec[f"{side}_phys_v3"].to(device)[q_iface]
    ev_q = phys_ev[q_iface]
    rho_q = rec[f"{side}_rho_v3"].to(device)[q_iface]
    if side == "protein":
        iface_logits, delta_phys = model.protein_phys(base_logits_q[:n_if], phys_q, ev_q, rho_q)
    else:
        _, raw_d = model.rna_phys(base_logits_q[:n_if], phys_q, ev_q, rho_q)
        dyn_sc = model.rna_site_scale(cx["rna_stem_exp"].to(device)[q_iface], rho_q, int(design.sum()))
        delta_phys = raw_d * dyn_sc[:, None].to(raw_d.dtype)
        iface_logits = base_logits_q[:n_if] + delta_phys

    tgt = rec[f"{side}_target"].to(device).long()[q_iface]
    pr_if = unshifted_prior_q[:n_if]
    native = iface_logits.gather(1, tgt[:, None]).squeeze(1)
    comp = torch.logsumexp(iface_logits.scatter(1, tgt[:, None], -1e4), dim=-1)
    preserve = pr_if.argmax(-1) == tgt
    rank_loss = (
        F.softplus((comp - native + 0.25) / 0.7) * torch.where(preserve, preserve_weight, 1.0)
    ).mean()

    # Inverse chain-design-count weighting on RNA so short oligos get macro-matched gradient protection!
    macro_w = 1.0
    if side == "rna":
        macro_w = min(1.8, max(0.6, 18.0 / math.sqrt(max(int(design.sum()), 4))))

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
def _evaluate_free_v3(
    model,
    records: list[dict],
    complex_bank: dict[str, dict],
    p_wrapper,
    r_wrapper,
    device: torch.device,
    eval_sides: tuple[str, ...] = ("protein", "rna"),
) -> tuple[dict, list[dict]]:
    from prmpnn_benchmark.deep_phys_v3 import generate_deep_phys_v3_autoregressive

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
        gen = generate_deep_phys_v3_autoregressive(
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
    parser.add_argument("--output", default="artifacts/audit/deep_phys_v3_full249_train_only_20261129.json")
    parser.add_argument("--epochs-protein", type=int, default=10)
    parser.add_argument("--epochs-rna", type=int, default=16)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--lr-protein", type=float, default=1.2e-3)
    parser.add_argument("--lr-rna", type=float, default=8.0e-4)
    parser.add_argument("--seed", type=int, default=20261129)
    args = parser.parse_args()

    t0 = time.time()
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root / "scripts"), str(root)]
    from train_prmpnn import _install_pri_root, _load_jsonl, _prepare
    if Path(_prepare.__code__.co_filename).resolve() != (root / "scripts/train_prmpnn.py").resolve():
        raise RuntimeError("loaded obsolete training task builder")

    from prmpnn_benchmark.audit import interface_contact_pairs_from_payload, interface_masks_from_payload
    from prmpnn_benchmark.data import backbone_from_payload, load_payload
    from prmpnn_benchmark.deep_phys_v3 import (
        DeepPhysV3Adapter,
        compute_causal_candidate_physics_v3,
        encode_interface_env_v3,
    )
    from prmpnn_benchmark.geometry import build_safe_graph
    from prmpnn_benchmark.physical_field_v2 import (
        build_conformer_library_v2,
        compute_rna_stem_pairing_exposure,
    )
    from prmpnn_benchmark.prior import FrozenMPNNWrapper
    from prmpnn_benchmark.tasks import (
        make_design_masks,
        make_global_decode_ranks,
        make_hierarchical_decode_ranks,
        make_paired_hierarchical_decode_ranks,
        stable_seed,
    )
    from prmpnn_benchmark.v3 import graph_shells, neighbor_adjacency

    config = yaml.safe_load((root / "configs/benchmark_normalized_geometry_v1.yaml").read_text())
    config["model"]["protein_contact_geometry"] = False
    config["geometry"]["atom_policy"] = "safe_only"
    _install_pri_root(config)
    from pri import priors

    modules = locals()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    pp, rp = priors.load(str(device))
    p_wrapper, r_wrapper = FrozenMPNNWrapper(pp), FrozenMPNNWrapper(rp)
    p_sha0, r_sha0 = p_wrapper.parameter_sha256(), r_wrapper.parameter_sha256()

    saved_v1 = torch.load(root / args.v1_feat_cache, map_location="cpu", weights_only=False)
    global_ds = saved_v1["datasets"]
    complex_bank = saved_v1["complex_bank"]
    data_rows = {r["complex_id"]: r for r in _load_jsonl(root / "baselines/common/train.jsonl")}

    for split in ("fit", "inner", "held"):
        for rec in global_ds[split]:
            rec["mask_mode"] = "global"

    mm_cache_path = root / args.v3_multimask_cache
    if mm_cache_path.exists():
        iface_ds = torch.load(mm_cache_path, map_location="cpu", weights_only=False)["iface_datasets"]
        print(json.dumps({"loaded_v3_multimask_cache": str(mm_cache_path)}), flush=True)
    else:
        t_mm = time.time()
        iface_ds = {}
        for split in ("fit", "inner", "held"):
            iface_ds[split] = _build_interface_region_records(
                global_ds[split], data_rows, config, pp, rp, device, modules
            )
        mm_cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"iface_datasets": iface_ds}, mm_cache_path)
        print(json.dumps({"built_v3_multimask_sec": round(time.time() - t_mm, 2),
                          "counts": {k: len(v) for k, v in iface_ds.items()}}), flush=True)

    datasets = {split: global_ds[split] + iface_ds[split] for split in ("fit", "inner", "held")}

    # Offline fit-Train conformer library (the ONLY place fit payloads' sidechain/base conformers are summarized!)
    fit_cids = sorted({r["complex_id"] for r in global_ds["fit"] if r["complex_id"] in complex_bank})
    lib = build_conformer_library_v2([complex_bank[c]["pay"] for c in fit_cids], m_protein=8, m_rna=3).to(device)
    # Strip native full-atom dicts from complex_bank before featurization/training/eval so leakage is impossible!
    for cid, cx in complex_bank.items():
        cx.pop("pay", None)
        cx["rna_stem_exp"] = compute_rna_stem_pairing_exposure(cx["r_poly"]).cpu()

    t_f3 = time.time()
    p_env_s, r_env_s, p_phys_s, r_phys_s = [], [], [], []
    with torch.no_grad():
        for split in ("fit", "inner", "held"):
            for rec in datasets[split]:
                cid = rec["complex_id"]
                if cid not in complex_bank:
                    continue
                cx = complex_bank[cid]
                p_poly_d = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in cx["p_poly"].items()}
                r_poly_d = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in cx["r_poly"].items()}
                p_fix = rec["protein_fixed"].bool().to(device) & ~rec["protein_design"].bool().to(device)
                r_fix = rec["rna_fixed"].bool().to(device) & ~rec["rna_design"].bool().to(device)
                p_tok, r_tok = rec["protein_tokens"].to(device), rec["rna_tokens"].to(device)

                pe, re, pe_ev, re_ev = encode_interface_env_v3(
                    p_poly_d, r_poly_d, lib,
                    protein_fixed=p_fix, rna_fixed=r_fix,
                    protein_tokens=p_tok, rna_tokens=r_tok,
                )
                pf, pf_ev, p_rho = compute_causal_candidate_physics_v3(
                    p_poly_d, r_poly_d, "protein", lib,
                    target_rank=rec["protein_rank"].to(device), partner_tokens=r_tok,
                    partner_fixed=r_fix, partner_design=rec["rna_design"].bool().to(device),
                    partner_visible=rec["rna_visible"].bool().to(device), partner_rank=rec["rna_rank"].to(device),
                )
                rf, rf_ev, r_rho = compute_causal_candidate_physics_v3(
                    r_poly_d, p_poly_d, "rna", lib,
                    target_rank=rec["rna_rank"].to(device), partner_tokens=p_tok,
                    partner_fixed=p_fix, partner_design=rec["protein_design"].bool().to(device),
                    partner_visible=rec["protein_visible"].bool().to(device), partner_rank=rec["protein_rank"].to(device),
                )
                rec["protein_env_v3"], rec["protein_env_v3_ev"] = pe.cpu(), pe_ev.cpu()
                rec["rna_env_v3"], rec["rna_env_v3_ev"] = re.cpu(), re_ev.cpu()
                rec["protein_phys_v3"], rec["protein_phys_v3_ev"], rec["protein_rho_v3"] = pf.cpu(), pf_ev.cpu(), p_rho.cpu()
                rec["rna_phys_v3"], rec["rna_phys_v3_ev"], rec["rna_rho_v3"] = rf.cpu(), rf_ev.cpu(), r_rho.cpu()

                if split == "fit":
                    if pe_ev.any():
                        p_env_s.append(pe[pe_ev].cpu())
                    if re_ev.any():
                        r_env_s.append(re[re_ev].cpu())
                    if pf_ev.any():
                        p_phys_s.append(pf[pf_ev].cpu())
                    if rf_ev.any():
                        r_phys_s.append(rf[rf_ev].cpu())

    model = DeepPhysV3Adapter(lib).to(device)
    p_cat, r_cat = torch.cat(p_phys_s, 0), torch.cat(r_phys_s, 0)
    with torch.no_grad():
        model.protein_env.env_std.copy_(torch.cat(p_env_s, 0).std(0).clamp_min(0.05).to(device))
        model.rna_env.env_std.copy_(torch.cat(r_env_s, 0).std(0).clamp_min(0.05).to(device))
        model.protein_phys.phys_mean.copy_(p_cat.mean(0).to(device))
        model.protein_phys.phys_std.copy_(p_cat.std(0).clamp_min(0.05).to(device))
        model.rna_phys.phys_mean.copy_(r_cat.mean(0).to(device))
        model.rna_phys.phys_std.copy_(r_cat.std(0).clamp_min(0.05).to(device))

    print(json.dumps({
        "v3_featurized_sec": round(time.time() - t_f3, 2),
        "params_protein": sum(p.numel() for p in list(model.protein_env.parameters()) + list(model.protein_phys.parameters())),
        "params_rna": sum(p.numel() for p in list(model.rna_env.parameters()) + list(model.rna_phys.parameters())),
    }), flush=True)

    fit_by_comp = defaultdict(list)
    for rec in datasets["fit"]:
        if rec["complex_id"] in complex_bank:
            fit_by_comp[rec["component"]].append(rec)
    fit_comp_ids = list(fit_by_comp)

    best_epochs = {"protein": 0, "rna": 0}
    inner_histories = {"protein": [], "rna": []}

    for side, max_ep, lr_base, pres_w, kl_w, cas_w in (
        ("protein", args.epochs_protein, args.lr_protein, 0.85, 0.30, 1.00),
        ("rna", args.epochs_rna, args.lr_rna, 1.65, 0.85, 1.50),
    ):
        env_mod = model.protein_env if side == "protein" else model.rna_env
        phys_mod = model.protein_phys if side == "protein" else model.rna_phys
        params = list(env_mod.parameters()) + list(phys_mod.parameters())
        opt = torch.optim.AdamW([
            {"params": list(env_mod.parameters()), "lr": lr_base * 0.5, "weight_decay": 3.5e-2},
            {"params": list(phys_mod.parameters()), "lr": lr_base * 1.4, "weight_decay": 2.5e-2},
        ])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_ep, eta_min=lr_base * 0.08)
        wrapper = p_wrapper if side == "protein" else r_wrapper
        checks = (
            f"global|{side}_only/{side}",
            f"global|joint/{side}",
            f"interface_region|{side}_only/{side}",
            f"interface_region|joint/{side}",
        )

        best_state = {
            "env": {k: v.detach().cpu().clone() for k, v in env_mod.state_dict().items()},
            "phys": {k: v.detach().cpu().clone() for k, v in phys_mod.state_dict().items()},
        }
        best_score = 0.0
        for ep in range(1, max_ep + 1):
            model.train()
            ep_rng = np.random.default_rng(args.seed + (3000 if side == "rna" else 0) + ep)
            ep_losses = []
            for comp in ep_rng.permutation(fit_comp_ids):
                recs = fit_by_comp[comp]
                opt.zero_grad(set_to_none=True)
                valid_terms = 0
                for rec in recs:
                    loss = _side_loss_v3(
                        model, side, rec, complex_bank[rec["complex_id"]], wrapper, device, ep_rng,
                        preserve_weight=pres_w, kl_weight=kl_w, cascade_kl_weight=cas_w,
                    )
                    if loss is not None:
                        (loss / len(recs)).backward()
                        ep_losses.append(float(loss.detach()))
                        valid_terms += 1
                if valid_terms > 0:
                    torch.nn.utils.clip_grad_norm_(params, 1.4)
                    opt.step()
            sched.step()

            if ep % args.eval_every == 0 or ep == max_ep:
                inner_summary, _ = _evaluate_free_v3(
                    model, datasets["inner"], complex_bank, p_wrapper, r_wrapper, device, eval_sides=(side,)
                )
                vals = [inner_summary[k]["macro_delta_pp"] for k in checks]
                tot_rep = sum(inner_summary[k]["repairs"] for k in checks)
                tot_reg = sum(inner_summary[k]["regressions"] for k in checks)
                prec = tot_rep / max(tot_rep + tot_reg, 1)
                g_mean = float(np.mean(vals[:2]))
                if_mean = float(np.mean(vals[2:]))
                if side == "protein":
                    comp_score = (1.0 + g_mean + 0.35 * if_mean) if (min(vals[:2]) > -0.15 and min(vals[2:]) > 0.0) else -999.0
                else:
                    comp_score = (
                        (prec ** 2) * (1.0 + 0.50 * g_mean + 0.50 * if_mean + 0.25 * max(min(vals), -2.0))
                        if (g_mean > 0.0 and if_mean > 0.0 and tot_rep > tot_reg) else -999.0
                    )
                inner_histories[side].append({"epoch": ep, "inner_summary": inner_summary, "composite": comp_score})
                print(json.dumps({
                    "v3_side": side,
                    "ep": ep,
                    "loss": round(float(np.mean(ep_losses)) if ep_losses else 0.0, 4),
                    "inner_pp": {k: round(inner_summary[k]["macro_delta_pp"], 3) for k in checks},
                    "prec": round(prec, 3),
                    "comp": round(comp_score, 4),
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
        print(json.dumps({"v3_side_frozen": side, "selected_epoch": best_epochs[side], "score": round(best_score, 4)}), flush=True)

    if p_wrapper.parameter_sha256() != p_sha0 or r_wrapper.parameter_sha256() != r_sha0:
        raise RuntimeError("frozen prior parameter hash changed!")

    held_free, held_rows = _evaluate_free_v3(
        model, datasets["held"], complex_bank, p_wrapper, r_wrapper, device, eval_sides=("protein", "rna")
    )
    out_path = root / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "architecture": model.architecture_tag,
        "atom_policy": "safe_only",
        "model": model.state_dict(),
        "selected_epochs": best_epochs,
        "training_script_sha256": _hash(Path(__file__)),
    }, out_path.with_suffix(".pt"))

    report = {
        "architecture": model.architecture_tag,
        "atom_policy": "safe_only",
        "selected_epochs": best_epochs,
        "inner_histories": inner_histories,
        "held_free": held_free,
        "test_accessed": False,
        "val_accessed": False,
        "elapsed_sec": round(time.time() - t0, 2),
        "held_rows": held_rows,
    }
    out_path.write_text(json.dumps(report, indent=2))
    print(json.dumps({
        "DONE_V3": str(out_path),
        "selected_epochs": best_epochs,
        "held_summary": {
            k: {
                "macro_pp": round(v["macro_delta_pp"], 3),
                "ci95": [round(x, 3) for x in v["component_bootstrap_95ci_pp"]],
                "rep_reg": f"{v['repairs']}/{v['regressions']}",
                "iface5A_pp": round(v["iface_5A_macro_delta_pp"], 3),
                "iface5A_ci95": [round(x, 3) for x in v["iface_5A_bootstrap_95ci_pp"]],
                "iface5A_rep_reg": f"{v['iface_5A_repairs']}/{v['iface_5A_regressions']}",
            }
            for k, v in sorted(held_free.items())
        },
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
