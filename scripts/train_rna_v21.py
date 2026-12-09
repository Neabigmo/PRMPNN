"""Train compact Bayesian-Precision RNA v2.1 branch paired with frozen v2 Protein branch.

Protein parameters are loaded directly from the inner-selected v2 checkpoint
(never re-selecting on held!), while RNA uses:
  - compact bottleneck=8 LatentEnvAdapter (1,672 params vs 9,424, matching RNA sample size),
  - Bayesian unfixed-partner damping (0.35x in joint where protein sidechains are unknown),
  - conservative Watson-Crick / prior-confidence shield (pivot=0.60, bound=0.85, h_ratio=0.10)
    to eliminate short-chain 1-2 nt gamble outliers while preserving genuine loop repairs.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
import yaml

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "scripts"), str(root)]

from train_deep_phys_v2 import (
    _ctx_to,
    _evaluate_free_v2,
    _hash,
    _side_loss_v2,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v1-feat-cache", default="artifacts/cache/deep_phys_feat_v1.pt")
    parser.add_argument("--v2-protein-ckpt", default="artifacts/audit/deep_phys_v2_full249_train_only_20261129.pt")
    parser.add_argument("--output", default="artifacts/audit/deep_phys_v21_full249_train_only_20261129.json")
    parser.add_argument("--epochs-rna", type=int, default=16)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--lr-rna", type=float, default=7.5e-4)
    parser.add_argument("--seed", type=int, default=20261129)
    args = parser.parse_args()

    t0 = time.time()
    from train_prmpnn import _install_pri_root
    from prmpnn_benchmark.deep_phys_v2 import DeepPhysV2Adapter
    from prmpnn_benchmark.physical_field_v2 import (
        ConformerLibraryV2,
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

    saved = torch.load(root / args.v1_feat_cache, map_location="cpu", weights_only=False)
    datasets = saved["datasets"]
    complex_bank = saved["complex_bank"]
    norms_v1 = saved["norms"]

    v2_ckpt = torch.load(root / args.v2_protein_ckpt, map_location="cpu", weights_only=False)
    v2_sd = v2_ckpt["model"]
    lib = ConformerLibraryV2(
        v2_sd["lib_p_coords"], v2_sd["lib_p_mask"], v2_sd["lib_p_props"],
        v2_sd["lib_r_coords"], v2_sd["lib_r_mask"], v2_sd["lib_r_props"],
    ).to(device)

    for cid, cx in complex_bank.items():
        cx["rna_stem_exp"] = compute_rna_stem_pairing_exposure(cx["r_poly"]).cpu()

    r_phys_samples = []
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
                p_tok = rec["protein_tokens"].to(device)
                rf, rev = compute_causal_candidate_physics_v2(
                    r_poly_d, p_poly_d, "rna", lib,
                    target_rank=rec["rna_rank"].to(device), partner_tokens=p_tok,
                    partner_fixed=p_fixed, partner_design=rec["protein_design"].bool().to(device),
                    partner_visible=rec["protein_visible"].bool().to(device), partner_rank=rec["protein_rank"].to(device),
                    partner_full_atoms=cx["pay"]["atoms"]["protein"] if bool(p_fixed.any()) else None,
                )
                rec["rna_phys_v2"], rec["rna_phys_v2_ev"] = rf.cpu(), rev.cpu()
                if split == "fit" and rev.any():
                    r_phys_samples.append(rf[rev].cpu())

    model_kwargs = {
        "rna_env_bottleneck": 8,
        "rna_h_ratio": 0.10,
        "rna_logit_bound": 0.85,
        "rna_shield_pivot": 0.60,
        "rna_unfixed_partner_scale": 0.35,
    }
    model = DeepPhysV2Adapter(lib, **model_kwargs).to(device)

    # Load frozen v2 Protein branch directly!
    p_env_sd = {k.removeprefix("protein_env."): v for k, v in v2_sd.items() if k.startswith("protein_env.")}
    p_phys_sd = {k.removeprefix("protein_phys."): v for k, v in v2_sd.items() if k.startswith("protein_phys.")}
    model.protein_env.load_state_dict(p_env_sd)
    model.protein_phys.load_state_dict(p_phys_sd)
    for p in model.protein_env.parameters():
        p.requires_grad_(False)
    for p in model.protein_phys.parameters():
        p.requires_grad_(False)

    r_cat = torch.cat(r_phys_samples, 0)
    model.rna_env.env_std.copy_(norms_v1["r_env_std"].to(device))
    model.rna_phys.phys_mean.copy_(r_cat.mean(0).to(device))
    model.rna_phys.phys_std.copy_(r_cat.std(0).clamp_min(0.05).to(device))

    print(json.dumps({
        "v21_rna_ready_sec": round(time.time() - t0, 2),
        "rna_trainable_params": sum(p.numel() for p in list(model.rna_env.parameters()) + list(model.rna_phys.parameters())),
    }), flush=True)

    fit_by_comp = defaultdict(list)
    for rec in datasets["fit"]:
        if rec["complex_id"] in complex_bank:
            fit_by_comp[rec["component"]].append(rec)
    fit_comp_ids = list(fit_by_comp)

    env_mod, phys_mod = model.rna_env, model.rna_phys
    params = list(env_mod.parameters()) + list(phys_mod.parameters())
    opt = torch.optim.AdamW([
        {"params": list(env_mod.parameters()), "lr": args.lr_rna * 0.5, "weight_decay": 4e-2},
        {"params": list(phys_mod.parameters()), "lr": args.lr_rna * 1.4, "weight_decay": 3e-2},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs_rna, eta_min=args.lr_rna * 0.08)
    checks = ("rna_only/rna", "joint/rna")

    best_ep, best_score = 0, 0.0
    best_state = {
        "env": {k: v.detach().cpu().clone() for k, v in env_mod.state_dict().items()},
        "phys": {k: v.detach().cpu().clone() for k, v in phys_mod.state_dict().items()},
    }
    inner_hist = []

    for ep in range(1, args.epochs_rna + 1):
        model.train()
        ep_rng = np.random.default_rng(args.seed + 2000 + ep)
        ep_losses = []
        for comp in ep_rng.permutation(fit_comp_ids):
            recs = fit_by_comp[comp]
            opt.zero_grad(set_to_none=True)
            valid_terms = 0
            for rec in recs:
                # Apply Bayesian unfixed-partner scale in training forward too so train == deploy!
                p_is_fixed = bool((rec["protein_fixed"].bool() & ~rec["protein_design"].bool()).any())
                cx = dict(complex_bank[rec["complex_id"]])
                if not p_is_fixed:
                    cx["rna_stem_exp"] = cx["rna_stem_exp"] * model.rna_unfixed_partner_scale
                loss = _side_loss_v2(
                    model, "rna", rec, cx, r_wrapper, device, ep_rng,
                    preserve_weight=1.85, kl_weight=1.0, cascade_kl_weight=1.6,
                )
                if loss is not None:
                    (loss / len(recs)).backward()
                    ep_losses.append(float(loss.detach()))
                    valid_terms += 1
            if valid_terms > 0:
                torch.nn.utils.clip_grad_norm_(params, 1.2)
                opt.step()
        sched.step()

        if ep % args.eval_every == 0 or ep == args.epochs_rna:
            inner_summary, _ = _evaluate_free_v2(
                model, datasets["inner"], complex_bank, p_wrapper, r_wrapper, device, eval_sides=("rna",)
            )
            g_vals = [inner_summary[k]["macro_delta_pp"] for k in checks]
            i_vals = [inner_summary[k]["iface_5A_macro_delta_pp"] for k in checks]
            min_g, mean_g, mean_i = min(g_vals), float(np.mean(g_vals)), float(np.mean(i_vals))
            tot_rep = sum(inner_summary[k]["repairs"] for k in checks)
            tot_reg = sum(inner_summary[k]["regressions"] for k in checks)
            prec = tot_rep / max(tot_rep + tot_reg, 1)
            comp_score = (
                (prec ** 2) * (min_g + 0.50 * mean_g + 0.15 * max(mean_i, 0.0))
                if (min_g > 0.0 and tot_rep > tot_reg) else -999.0
            )
            inner_hist.append({"epoch": ep, "inner_summary": inner_summary, "composite": comp_score})
            print(json.dumps({
                "v21_rna_ep": ep,
                "loss": round(float(np.mean(ep_losses)) if ep_losses else 0.0, 4),
                "inner_global_pp": {k: round(inner_summary[k]["macro_delta_pp"], 3) for k in checks},
                "inner_rep_reg": {k: f"{inner_summary[k]['repairs']}/{inner_summary[k]['regressions']}" for k in checks},
                "prec": round(prec, 3),
                "composite": round(comp_score, 4),
            }), flush=True)
            if comp_score > best_score:
                best_score, best_ep = comp_score, ep
                best_state = {
                    "env": {k: v.detach().cpu().clone() for k, v in env_mod.state_dict().items()},
                    "phys": {k: v.detach().cpu().clone() for k, v in phys_mod.state_dict().items()},
                }

    env_mod.load_state_dict({k: v.to(device) for k, v in best_state["env"].items()})
    phys_mod.load_state_dict({k: v.to(device) for k, v in best_state["phys"].items()})
    print(json.dumps({"v21_rna_frozen_ep": best_ep, "best_inner_composite": round(best_score, 4)}), flush=True)

    held_free, held_rows = _evaluate_free_v2(
        model, datasets["held"], complex_bank, p_wrapper, r_wrapper, device, eval_sides=("protein", "rna")
    )
    checks_all = ("protein_only/protein", "rna_only/rna", "joint/protein", "joint/rna")
    out_path = root / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    selected_epochs = {"protein": v2_ckpt["selected_epochs"]["protein"], "rna": best_ep}
    torch.save({
        "architecture": model.architecture_tag,
        "use_env_shift": True,
        "use_phys_head": True,
        "model_kwargs": model_kwargs,
        "model": model.state_dict(),
        "selected_epochs": selected_epochs,
        "training_script_sha256": _hash(Path(__file__)),
    }, out_path.with_suffix(".pt"))
    report = {
        "architecture": "deep_phys_bilateral_v2.1",
        "model_kwargs": model_kwargs,
        "selected_epochs": selected_epochs,
        "inner_rna_history": inner_hist,
        "held_free": held_free,
        "bilateral_global_ci_gate_passed": bool(all(held_free[k]["component_bootstrap_95ci_pp"][0] > 0 for k in checks_all)),
        "bilateral_iface5A_ci_gate_passed": bool(all(held_free[k]["iface_5A_bootstrap_95ci_pp"][0] > 0 for k in checks_all)),
        "test_accessed": False, "val_accessed": False,
        "elapsed_sec": round(time.time() - t0, 2),
        "held_rows": held_rows,
    }
    out_path.write_text(json.dumps(report, indent=2))
    print(json.dumps({"DONE_V21": str(out_path), "selected_epochs": selected_epochs}), flush=True)


if __name__ == "__main__":
    main()
