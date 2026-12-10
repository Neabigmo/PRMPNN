"""Train & evaluate PRMPNN-vNext (DeepPhysBilateralAdapter) on disjoint Train splits.

Key architectural advances over bilateral_pair_v1:
1. Restores all 16 safe backbone / sugar-phosphate heavy atoms (OP1, OP2, P, O2')
   plus legally gated fixed-partner crystal atoms and decoded rigid-base / soft-
   sidechain conformers.
2. Two-point coupling:
   - Point 1 (LatentEnvAdapter): injects bounded ``delta_h_struct`` into the
     frozen 3-layer ``DecLayer`` stack via differentiable exact-prefix decoding,
     with an explicit non-interface neighbor KL-invariance regularizer to
     suppress downstream cascade regressions.
   - Point 2 (SharedCandidatePhysicsHead): weight-shared across candidates so it
     cannot memorize training-cluster family fingerprints.
3. Disjoint per-side optimization & inner-split checkpoint selection: Protein
   (60k sites, 20 classes) and RNA (2.5k sites, 4 classes) select their optimal
   stopping epochs independently on ``inner`` Train before freezing one combined
   bilateral checkpoint for the single ``held`` Train free-running evaluation.
4. Reports BOTH 5A true physical interface recovery (``I_eval``) AND full-chain
   ``global`` recovery, plus direct-vs-cascade flip provenance.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml

TASKS = (
    ("protein_only", "global", "known_partner", "protein_first"),
    ("rna_only", "global", "known_partner", "rna_first"),
    ("joint", "global", "partial_partner", "joint_random"),
)


from types import SimpleNamespace


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _ctx_to(ctx, device: torch.device | str):
    return SimpleNamespace(
        h=ctx.h.to(device),
        e=ctx.e.to(device),
        idx=ctx.idx.to(device),
        mask=ctx.mask.to(device),
        order=ctx.order.to(device),
        n=int(ctx.n),
        device=torch.device(device),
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


def _side_loss_on_record(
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
    phys_ev = rec[f"{side}_phys_ev"].to(device)
    env_ev = rec[f"{side}_env_ev"].to(device)
    active_iface = torch.where(design & phys_ev)[0]
    if len(active_iface) == 0:
        return None

    raw_ctx = cx["p_ctx"] if side == "protein" else cx["r_ctx"]
    n_len = int(raw_ctx.n)
    max_iface_q = min(16, max(2, 2400 // max(n_len, 1)))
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
        dh = env_mod(
            ctx.h[0],
            rec[f"{side}_env"].to(device),
            env_ev,
        )
        ranks = rec[f"{side}_rank"].to(device).long()
        fixed_base = rec[f"{side}_fixed"].bool().to(device) & ~design
        rollout_tokens = rec[f"{side}_tokens"].to(device).long()
        q_ranks = ranks[query_pos]
        processed_batch = fixed_base[None, :] | (
            design[None, :] & (ranks[None, :] >= 0) & (ranks[None, :] < q_ranks[:, None])
        )
        tokens_batch = rollout_tokens[None, :].expand(len(query_pos), -1)
        logits_batch, _ = wrapper.forward_exact_prefixes_differentiable(
            ctx, tokens_batch, processed_batch, delta_h_struct=dh
        )
        base_logits_q = logits_batch[torch.arange(len(query_pos), device=device), query_pos]
    else:
        base_logits_q = unshifted_prior_q

    phys_mod = model.protein_phys if side == "protein" else model.rna_phys
    if model.use_phys_head:
        phys_q = rec[f"{side}_phys"].to(device)[q_iface]
        ev_q = phys_ev[q_iface]
        iface_logits, delta_phys = phys_mod(base_logits_q[:n_if], phys_q, ev_q)
    else:
        iface_logits = base_logits_q[:n_if]
        delta_phys = torch.zeros_like(iface_logits)

    tgt = rec[f"{side}_target"].to(device).long()[q_iface]
    pr_if = unshifted_prior_q[:n_if]
    native = iface_logits.gather(1, tgt[:, None]).squeeze(1)
    comp = torch.logsumexp(iface_logits.scatter(1, tgt[:, None], -1e4), dim=-1)
    preserve = pr_if.argmax(-1) == tgt
    rank_loss = (
        F.softplus((comp - native + 0.25) / 0.7)
        * torch.where(preserve, preserve_weight, 1.0)
    ).mean()

    loss = rank_loss + 0.015 * (delta_phys ** 2).mean()
    if preserve.any() and kl_weight > 0:
        kl = F.kl_div(
            F.log_softmax(iface_logits[preserve], dim=-1),
            F.softmax(pr_if[preserve], dim=-1),
            reduction="batchmean",
        )
        loss = loss + kl_weight * kl

    # Non-interface cascade suppression: shifted DecLayer must keep non-interface prior intact!
    if len(q_non) > 0 and cascade_kl_weight > 0:
        non_shifted = base_logits_q[n_if:]
        non_orig = unshifted_prior_q[n_if:]
        cas_kl = F.kl_div(
            F.log_softmax(non_shifted, dim=-1),
            F.softmax(non_orig, dim=-1),
            reduction="batchmean",
        )
        loss = loss + cascade_kl_weight * cas_kl

    return loss


@torch.no_grad()
def _evaluate_free_running(
    model,
    records: list[dict],
    complex_bank: dict[str, dict],
    p_wrapper,
    r_wrapper,
    device: torch.device,
    eval_sides: tuple[str, ...] = ("protein", "rna"),
) -> tuple[dict, list[dict]]:
    from prmpnn_benchmark.deep_phys_adapter import generate_deep_phys_autoregressive

    model.eval()
    rows = []
    want_set = set(eval_sides)
    for idx, rec in enumerate(records):
        task = rec["task"]
        if task == "protein_only" and "protein" not in want_set:
            continue
        if task == "rna_only" and "rna" not in want_set:
            continue
        cid = rec["complex_id"]
        cx = complex_bank[cid]
        batch = {
            "protein_wrapper": p_wrapper,
            "rna_wrapper": r_wrapper,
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
        gen = generate_deep_phys_autoregressive(
            model,
            batch,
            protein_poly=cx["p_poly"],
            rna_poly=cx["r_poly"],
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
            before_seq = rec[f"{side}_tokens"].to(device)
            after_seq = gen.protein_sequence if side == "protein" else gen.rna_sequence
            before_ok = before_seq == truth
            after_ok = after_seq == truth

            d_before = before_ok[design]
            d_after = after_ok[design]

            imask = (cx["p_imask"] if side == "protein" else cx["r_imask"]).to(device)
            d_if = design & imask
            env_ev = rec[f"{side}_env_ev"].to(device)
            d_direct = design & env_ev
            d_cascade = design & ~env_ev

            rows.append({
                "component": rec["component"],
                "complex_id": cid,
                "task": task,
                "side": side,
                "global_design": int(design.sum()),
                "global_repairs": int((~d_before & d_after).sum()),
                "global_regressions": int((d_before & ~d_after).sum()),
                "global_delta_pp": 100.0 * float(d_after.float().mean() - d_before.float().mean()),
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
    parser.add_argument("--cache-input", default="artifacts/cache/bilateral_pair_v1_full249_v5h.pt")
    parser.add_argument("--featurized-cache", default="artifacts/cache/deep_phys_feat_v1.pt")
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs-protein", type=int, default=24)
    parser.add_argument("--epochs-rna", type=int, default=20)
    parser.add_argument("--eval-every", type=int, default=4)
    parser.add_argument("--lr-protein", type=float, default=1.5e-3)
    parser.add_argument("--lr-rna", type=float, default=1.0e-3)
    parser.add_argument("--no-env-shift", action="store_true")
    parser.add_argument("--no-phys-head", action="store_true")
    parser.add_argument("--seed", type=int, default=20261129)
    args = parser.parse_args()

    t_start = time.time()
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root / "training"), str(root)]
    from train_prmpnn import _install_pri_root, _load_jsonl
    if Path(_load_jsonl.__code__.co_filename).resolve() != (root / "training/train_prmpnn.py").resolve():
        raise RuntimeError("loaded obsolete training task builder")

    from prmpnn_benchmark.audit import interface_masks_from_payload
    from prmpnn_benchmark.data import backbone_from_payload, load_payload
    from prmpnn_benchmark.deep_phys_adapter import DeepPhysBilateralAdapter
    from prmpnn_benchmark.physical_field import (
        build_conformer_library,
        compute_causal_candidate_physics,
        encode_interface_env,
    )
    from prmpnn_benchmark.prior import FrozenMPNNWrapper

    config = yaml.safe_load((root / "configs/benchmark_normalized_geometry_v1.yaml").read_text())
    _install_pri_root(config)
    from pri import priors

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    pp, rp = priors.load(str(device))
    p_wrapper = FrozenMPNNWrapper(pp)
    r_wrapper = FrozenMPNNWrapper(rp)
    p_sha_before = p_wrapper.parameter_sha256()
    r_sha_before = r_wrapper.parameter_sha256()

    data_rows = {r["complex_id"]: r for r in _load_jsonl(root / "baselines/common/train.jsonl")}
    feat_cache_path = root / args.featurized_cache if args.featurized_cache else None
    phys_mod_hash = _hash(root / "prmpnn/physical_field.py")
    if feat_cache_path is not None and feat_cache_path.exists():
        saved = torch.load(feat_cache_path, map_location="cpu", weights_only=False)
        if saved.get("physical_field_sha256") == phys_mod_hash:
            datasets = saved["datasets"]
            complex_bank = saved["complex_bank"]
            lib = saved["lib"].to(device)
            norms = saved["norms"]
            p_env_std, r_env_std = norms["p_env_std"], norms["r_env_std"]
            p_phys_std, r_phys_std = norms["p_phys_std"], norms["r_phys_std"]
            print(json.dumps({"loaded_featurized_cache": str(feat_cache_path),
                              "load_sec": round(time.time() - t_start, 2)}), flush=True)
        else:
            feat_cache_path_hit = False
            saved = None
    else:
        saved = None

    if saved is None:
        cache = torch.load(root / args.cache_input, map_location="cpu", weights_only=False)
        datasets = cache["datasets"]
        # Strip bulky old pair_candidate_geometry graph tensors from RAM before saving
        for split in ("fit", "inner", "held"):
            for rec in datasets[split]:
                rec.pop("graph", None)

        all_cids = sorted({rec["complex_id"] for split in ("fit", "inner", "held") for rec in datasets[split]
                           if rec["complex_id"] in data_rows})
        fit_cids = sorted({rec["complex_id"] for rec in datasets["fit"] if rec["complex_id"] in data_rows})

        complex_bank = {}
        for cid in all_cids:
            pay = load_payload(data_rows[cid]["payload_path"])
            p_im, r_im = interface_masks_from_payload(pay, 5.0)
            p_bb = backbone_from_payload(pay, "protein")
            r_bb = backbone_from_payload(pay, "rna")
            p_ctx = _ctx_to(p_wrapper.encode(p_bb, cid), "cpu")
            r_ctx = _ctx_to(r_wrapper.encode(r_bb, cid), "cpu")
            p_poly = {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in pay["sample"]["protein"].items()}
            r_poly = {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in pay["sample"]["rna"].items()}
            complex_bank[cid] = {
                "pay": pay,
                "p_ctx": p_ctx,
                "r_ctx": r_ctx,
                "p_poly": p_poly,
                "r_poly": r_poly,
                "p_imask": p_im.cpu(),
                "r_imask": r_im.cpu(),
            }
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        lib = build_conformer_library([complex_bank[cid]["pay"] for cid in fit_cids], m_protein=8, m_rna=3).to(device)
        print(json.dumps({
            "encoded_complexes": len(complex_bank),
            "fit_complexes": len(fit_cids),
            "prep_complex_sec": round(time.time() - t_start, 2),
        }), flush=True)

        t_feat = time.time()
        p_env_samples, r_env_samples, p_phys_samples, r_phys_samples = [], [], [], []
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
                    p_tok = rec["protein_tokens"].to(device)
                    r_tok = rec["rna_tokens"].to(device)

                    p_env, r_env, p_env_ev, r_env_ev = encode_interface_env(
                        p_poly_d, r_poly_d,
                        protein_fixed=p_fixed, rna_fixed=r_fixed,
                        protein_tokens=p_tok, rna_tokens=r_tok,
                        protein_full_atoms=cx["pay"]["atoms"]["protein"] if bool(p_fixed.any()) else None,
                        rna_full_atoms=cx["pay"]["atoms"]["rna"] if bool(r_fixed.any()) else None,
                    )
                    p_phys, p_phys_ev = compute_causal_candidate_physics(
                        p_poly_d, r_poly_d, "protein", lib,
                        target_rank=rec["protein_rank"].to(device),
                        partner_tokens=r_tok,
                        partner_fixed=r_fixed,
                        partner_design=rec["rna_design"].bool().to(device),
                        partner_visible=rec["rna_visible"].bool().to(device),
                        partner_rank=rec["rna_rank"].to(device),
                        partner_full_atoms=cx["pay"]["atoms"]["rna"] if bool(r_fixed.any()) else None,
                    )
                    r_phys, r_phys_ev = compute_causal_candidate_physics(
                        r_poly_d, p_poly_d, "rna", lib,
                        target_rank=rec["rna_rank"].to(device),
                        partner_tokens=p_tok,
                        partner_fixed=p_fixed,
                        partner_design=rec["protein_design"].bool().to(device),
                        partner_visible=rec["protein_visible"].bool().to(device),
                        partner_rank=rec["protein_rank"].to(device),
                        partner_full_atoms=cx["pay"]["atoms"]["protein"] if bool(p_fixed.any()) else None,
                    )
                    rec["protein_env"] = p_env.cpu()
                    rec["rna_env"] = r_env.cpu()
                    rec["protein_env_ev"] = p_env_ev.cpu()
                    rec["rna_env_ev"] = r_env_ev.cpu()
                    rec["protein_phys"] = p_phys.cpu()
                    rec["rna_phys"] = r_phys.cpu()
                    rec["protein_phys_ev"] = p_phys_ev.cpu()
                    rec["rna_phys_ev"] = r_phys_ev.cpu()

                    if split == "fit":
                        if p_env_ev.any():
                            p_env_samples.append(p_env[p_env_ev].cpu())
                        if r_env_ev.any():
                            r_env_samples.append(r_env[r_env_ev].cpu())
                        if p_phys_ev.any():
                            p_phys_samples.append(p_phys[p_phys_ev].reshape(-1, p_phys.shape[-1]).cpu())
                        if r_phys_ev.any():
                            r_phys_samples.append(r_phys[r_phys_ev].reshape(-1, r_phys_ev_dim := r_phys.shape[-1]).cpu())

        p_env_std = torch.cat(p_env_samples, 0).std(0).clamp_min(0.05)
        r_env_std = torch.cat(r_env_samples, 0).std(0).clamp_min(0.05)
        p_phys_std = torch.cat(p_phys_samples, 0).std(0).clamp_min(0.05)
        r_phys_std = torch.cat(r_phys_samples, 0).std(0).clamp_min(0.05)
        if feat_cache_path is not None:
            feat_cache_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "physical_field_sha256": phys_mod_hash,
                "datasets": datasets,
                "complex_bank": complex_bank,
                "lib": lib.to("cpu"),
                "norms": {
                    "p_env_std": p_env_std, "r_env_std": r_env_std,
                    "p_phys_std": p_phys_std, "r_phys_std": r_phys_std,
                },
            }, feat_cache_path)
    if args.epochs_protein == args.epochs_rna == 0:
        return

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(json.dumps({"featurized_sec": round(time.time() - t_feat, 2)}), flush=True)

    model = DeepPhysBilateralAdapter(
        lib,
        use_env_shift=not args.no_env_shift,
        use_phys_head=not args.no_phys_head,
    ).to(device)
    model.set_normalizers(
        p_env_std=p_env_std,
        r_env_std=r_env_std,
        p_phys_std=p_phys_std,
        r_phys_std=r_phys_std,
    )
    print(json.dumps({
        "trainable_params_protein": sum(p.numel() for p in list(model.protein_env.parameters()) + list(model.protein_phys.parameters())),
        "trainable_params_rna": sum(p.numel() for p in list(model.rna_env.parameters()) + list(model.rna_phys.parameters())),
        "use_env_shift": model.use_env_shift,
        "use_phys_head": model.use_phys_head,
    }), flush=True)

    fit_by_comp = defaultdict(list)
    for rec in datasets["fit"]:
        if rec["complex_id"] in complex_bank:
            fit_by_comp[rec["component"]].append(rec)
    fit_comp_ids = list(fit_by_comp)

    # Disjoint per-side training & independent inner-split checkpoint selection!
    best_epochs = {"protein": 0, "rna": 0}
    inner_histories = {"protein": [], "rna": []}

    for side, max_ep, lr_env, lr_phys in (
        ("protein", args.epochs_protein, args.lr_protein * 0.5, args.lr_protein * 1.5),
        ("rna", args.epochs_rna, args.lr_rna * 0.5, args.lr_rna * 1.5),
    ):
        env_mod = model.protein_env if side == "protein" else model.rna_env
        phys_mod = model.protein_phys if side == "protein" else model.rna_phys
        params = list(env_mod.parameters()) + list(phys_mod.parameters())
        opt = torch.optim.AdamW(
            [
                {"params": list(env_mod.parameters()), "lr": lr_env, "weight_decay": 3e-2},
                {"params": list(phys_mod.parameters()), "lr": lr_phys, "weight_decay": 2e-2},
            ]
        )
        wrapper = p_wrapper if side == "protein" else r_wrapper
        checks = (f"{side}_only/{side}", f"joint/{side}")

        best_state = {
            "env": {k: v.detach().cpu().clone() for k, v in env_mod.state_dict().items()},
            "phys": {k: v.detach().cpu().clone() for k, v in phys_mod.state_dict().items()},
        }
        best_score = 0.0
        for ep in range(1, max_ep + 1):
            model.train()
            ep_rng = np.random.default_rng(args.seed + (1000 if side == "rna" else 0) + ep)
            order = ep_rng.permutation(fit_comp_ids)
            ep_losses = []
            for comp in order:
                recs = fit_by_comp[comp]
                opt.zero_grad(set_to_none=True)
                valid_terms = 0
                for rec in recs:
                    loss = _side_loss_on_record(
                        model, side, rec, complex_bank[rec["complex_id"]], wrapper, device, ep_rng
                    )
                    if loss is not None:
                        (loss / len(recs)).backward()
                        ep_losses.append(float(loss.detach()))
                        valid_terms += 1
                if valid_terms > 0:
                    torch.nn.utils.clip_grad_norm_(params, 1.5)
                    opt.step()

            if ep % args.eval_every == 0 or ep == max_ep:
                inner_summary, _ = _evaluate_free_running(
                    model, datasets["inner"], complex_bank, p_wrapper, r_wrapper,
                    device, eval_sides=(side,)
                )
                g_vals = [inner_summary[k]["macro_delta_pp"] for k in checks]
                i_vals = [inner_summary[k]["iface_5A_macro_delta_pp"] for k in checks]
                min_g = min(g_vals)
                mean_g = float(np.mean(g_vals))
                mean_i = float(np.mean(i_vals))
                # Composite score prioritizes true global gain + interface signal while preventing severe regression
                tol = -0.15 if side == "protein" else -0.35
                comp_score = (mean_g + 0.20 * mean_i) if (min_g > tol and (mean_g > 0.0 or mean_i > 0.5)) else -999.0
                inner_histories[side].append({
                    "epoch": ep,
                    "fit_loss": float(np.mean(ep_losses)) if ep_losses else 0.0,
                    "inner_summary": inner_summary,
                    "composite_score": comp_score,
                })
                print(json.dumps({
                    "side": side,
                    "epoch": ep,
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

        # Freeze this side at its inner-selected best epoch BEFORE moving on!
        env_mod.load_state_dict({k: v.to(device) for k, v in best_state["env"].items()})
        phys_mod.load_state_dict({k: v.to(device) for k, v in best_state["phys"].items()})
        print(json.dumps({"side_frozen": side, "selected_epoch": best_epochs[side], "best_inner_composite": round(best_score, 4)}), flush=True)

    # Verify frozen prior hashes untouched
    if p_wrapper.parameter_sha256() != p_sha_before or r_wrapper.parameter_sha256() != r_sha_before:
        raise RuntimeError("frozen prior parameter hash changed during training!")

    # Single held-Train free-running evaluation across all 4 directions!
    held_free, held_rows = _evaluate_free_running(
        model, datasets["held"], complex_bank, p_wrapper, r_wrapper, device, eval_sides=("protein", "rna")
    )
    checks_all = ("protein_only/protein", "rna_only/rna", "joint/protein", "joint/rna")
    gate_global_passed = all(held_free[k]["component_bootstrap_95ci_pp"][0] > 0 for k in checks_all)
    gate_iface_passed = all(held_free[k]["iface_5A_bootstrap_95ci_pp"][0] > 0 for k in checks_all)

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
        "bilateral_global_ci_gate_passed": bool(gate_global_passed),
        "bilateral_iface5A_ci_gate_passed": bool(gate_iface_passed),
        "test_accessed": False,
        "val_accessed": False,
        "elapsed_sec": round(time.time() - t_start, 2),
        "held_rows": held_rows,
    }
    out_path.write_text(json.dumps(report, indent=2))
    print(json.dumps({
        "DONE": str(out_path),
        "selected_epochs": best_epochs,
        "gate_global_ci_passed": gate_global_passed,
        "gate_iface5A_ci_passed": gate_iface_passed,
        "held_summary": {
            k: {
                "global_pp": round(held_free[k]["macro_delta_pp"], 3),
                "global_ci": [round(x, 3) for x in held_free[k]["component_bootstrap_95ci_pp"]],
                "global_rep_reg": f"{held_free[k]['repairs']}/{held_free[k]['regressions']}",
                "iface5A_pp": round(held_free[k]["iface_5A_macro_delta_pp"], 3),
                "iface5A_ci": [round(x, 3) for x in held_free[k]["iface_5A_bootstrap_95ci_pp"]],
                "iface5A_rep_reg": f"{held_free[k]['iface_5A_repairs']}/{held_free[k]['iface_5A_regressions']}",
                "direct_rep_reg": f"{held_free[k]['direct_env_repairs']}/{held_free[k]['direct_env_regressions']}",
                "cascade_rep_reg": f"{held_free[k]['cascade_no_env_repairs']}/{held_free[k]['cascade_no_env_regressions']}",
            }
            for k in checks_all
        },
    }), flush=True)


if __name__ == "__main__":
    main()
