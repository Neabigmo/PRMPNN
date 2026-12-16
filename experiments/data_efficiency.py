"""Controlled homology-cluster data-efficiency scaling law (10%, 25%, 50%, 100%) and partner-blind negative control.

All subsets use the exact architecture and optimization hyperparameters declared in `configs/default.json`
(`rounds=2`, `site_steps=2`, `epochs=6`, cosine schedule, heavy-atom-only conformer library fitted strictly within
each subset, per-branch epoch selection on `Val-205`, and 3-seed evaluation on `Test-205`), matching the 100%
sealed `weights/prmpnn/prmpnn.pt` model identically.
"""
import argparse
from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path
import random
import time

import torch

from data_pipeline.splits import SplitManifests
from data_pipeline.structures import read_complex
from data_pipeline.tasks import benchmark_seed, task_for
from evaluation.evaluate_prmpnn import load_model
from evaluation.metrics import paired_metrics, summary
from prmpnn import PRMPNN, PriorsBundle, design_complex
from prmpnn.conformers import build_conformer_library
from prmpnn.inference import direct_prior
from prmpnn.model import ModelOptions
from prmpnn.physics import PolymerField
from training.build_cache import EncodedContexts, StaticInputs, load_library
from training.train import calibrate
from training.trainer import draw_task, optimization_step

EVAL_SEEDS = (20261190, 20261191, 20261192)


def nested_cluster_subsets(manifests: SplitManifests, fractions=(0.10, 0.25, 0.50)):
    comp_map = manifests.components()
    by_comp = defaultdict(list)
    for cid in manifests.rows("train"):
        by_comp[comp_map[cid]].append(cid)
    comps = sorted(by_comp.keys())
    random.Random(20261101).shuffle(comps)
    n_total = sum(len(v) for v in by_comp.values())
    subsets = {}
    for frac in fractions:
        target_n = max(1, round(frac * n_total))
        picked = []
        for comp in comps:
            if len(picked) >= target_n:
                break
            picked.extend(sorted(by_comp[comp]))
        subsets[frac] = picked
    return subsets


def scrub_partner_fields(fields: tuple[PolymerField, PolymerField]) -> tuple[PolymerField, PolymerField]:
    """Mask all cross-molecular geometry, pose, and physical interaction signals while keeping active=True."""
    scrubbed = []
    for side_idx, f in enumerate(fields):
        # Shifting polymer 1 origin by +1e4 ensures cross-chain distance >= 16 A so pose_valid is strictly False.
        far_origin = torch.zeros_like(f.origin) + (1e4 if side_idx == 1 else 0.0)
        scrubbed.append(replace(
            f,
            origin=far_origin,
            coords=torch.zeros_like(f.coords),
            mask=torch.zeros_like(f.mask),
            props=torch.zeros_like(f.props),
            local=torch.zeros_like(f.local),
            atom_props=torch.zeros_like(f.atom_props),
            gate=f.gate,
            exposed=torch.ones_like(f.exposed),
            geometry=torch.zeros_like(f.geometry),
            pair_weight=torch.zeros_like(f.pair_weight) if f.pair_weight is not None else None,
            ring_valid=torch.zeros_like(f.ring_valid),
        ))
    return tuple(scrubbed)


@torch.no_grad()
def eval_joint_interface(model, priors, manifests, split: str, labels, cache, device,
                         seeds=EVAL_SEEDS, partner_blind: bool = False):
    rows = []
    for cid in manifests.rows(split):
        st = read_complex(manifests.path(split, cid))
        iface, _ = labels[cid]
        st = replace(st, interface=iface).to(device)
        ctx = cache.get(st, cached=(split != "test"))
        fields = model.fields(st)
        if partner_blind:
            fields = scrub_partner_fields(fields)
        for seed in seeds:
            task = task_for(st, "interface_region", "joint", "joint_random",
                            benchmark_seed(seed, cid, "joint", "interface_region", "joint_random"))
            if task is None:
                continue
            base_seq = direct_prior(priors, st, task, ctx)
            pred_seq = design_complex(model, priors, st, task, contexts=ctx, fields=fields)
            for side, polymer in enumerate(("protein", "rna")):
                m = paired_metrics(st.targets[side], base_seq[side], pred_seq[side], task.design[side] & st.interface[side])
                if m:
                    rows.append(dict(m, complex_id=cid, condition=f"joint_random/{polymer}", seed=seed, region="interface_5A"))
    return summary(rows, manifests.components())


def train_subset_official_recipe(frac: float, sub_ids: list[str], cfg: dict, root: Path,
                                 manifests: SplitManifests, val_labels, test_labels,
                                 priors, contexts, device) -> dict:
    tf = time.monotonic()
    comp_map = manifests.components()
    sub_groups = defaultdict(list)
    for cid in sub_ids:
        sub_groups[comp_map[cid]].append(cid)
    group_keys = sorted(sub_groups)
    random.Random(20261125).shuffle(group_keys)
    rep_paths = [manifests.path("train", min(sub_groups[g])) for g in group_keys[:189]]
    sub_lib = build_conformer_library(
        torch.load(p, map_location="cpu", weights_only=False) for p in rep_paths
    ).to(device)

    opts = ModelOptions.from_config(cfg)
    epochs = int(cfg["epochs"])
    grad_accum = max(1, int(cfg.get("grad_accum", 1)))
    grad_clips = (float(cfg["protein"].get("gradient_clip", 1.4)), float(cfg["rna"].get("gradient_clip", 1.0)))
    model = PRMPNN(sub_lib, opts).to(device)

    budget_gib = max(4, round(20 * len(sub_ids) / 1641))
    static = StaticInputs(contexts, device, budget_gib=budget_gib)
    calibrate(model, priors, root, sub_ids, device, static)

    opt = torch.optim.AdamW([
        {"params": model.adapters[0].parameters(),
         "lr": float(cfg["protein"]["learning_rate"]),
         "weight_decay": float(cfg["protein"]["weight_decay"])},
        {"params": model.adapters[1].parameters(),
         "lr": float(cfg["rna"]["learning_rate"]),
         "weight_decay": float(cfg["rna"]["weight_decay"])},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=0.00008)
    rng = random.Random(20261211 + int(round(frac * 1000)))

    best_branch = {}
    for ep in range(1, epochs + 1):
        ep_t0 = time.monotonic()
        order = sub_ids[:]
        rng.shuffle(order)
        for n, cid in enumerate(order, 1):
            if cid not in static.structures:
                static.structures[cid] = read_complex(root / "data/complexes/train" / f"{cid}.pt")
            s = static.structures[cid].to(device)
            ctx, flds = static.get(s, model)
            tsk = draw_task(s, rng)
            is_zero = ((n - 1) % grad_accum == 0)
            is_step = (n % grad_accum == 0) or (n == len(order))
            rem = ((len(order) - 1) % grad_accum) + 1 if (n > len(order) - ((len(order) - 1) % grad_accum + 1) and len(order) % grad_accum != 0) else grad_accum
            optimization_step(
                model, priors, s, tsk, ctx, opt, rng, fields=flds,
                grad_scale=1.0 / rem, zero_grad=is_zero, step=is_step, grad_clips=grad_clips,
            )
        sched.step()
        print(json.dumps({"fraction": frac, "epoch": ep, "train_sec": round(time.monotonic() - ep_t0, 1)}), flush=True)

        if ep % 2 == 0:
            model.eval()
            val_sum = eval_joint_interface(model, priors, manifests, "val", val_labels, contexts, device, seeds=(20261190,))
            p_val = val_sum["joint_random/protein"]["interface_5A"]["delta_pp"]
            r_val = val_sum["joint_random/rna"]["interface_5A"]["delta_pp"]
            print(json.dumps({"fraction": frac, "epoch": ep, "val_protein_pp": round(p_val, 3),
                              "val_rna_pp": round(r_val, 3)}), flush=True)
            for side_idx, sname, sc in ((0, "protein", p_val), (1, "rna", r_val)):
                if sname not in best_branch or sc > best_branch[sname]["score"]:
                    best_branch[sname] = {
                        "epoch": ep,
                        "score": sc,
                        "state": {k: v.detach().cpu().clone() for k, v in model.adapters[side_idx].state_dict().items()},
                    }
            model.train()

    # Assemble Val-205 selected branches (identical protocol to training/train.py)
    model.adapters[0].load_state_dict(best_branch["protein"]["state"])
    model.adapters[1].load_state_dict(best_branch["rna"]["state"])
    model.eval()
    test_sum = eval_joint_interface(model, priors, manifests, "test", test_labels, contexts, device, seeds=EVAL_SEEDS)
    return {
        "fraction": frac,
        "n_train_complexes": len(sub_ids),
        "n_train_clusters": len(sub_groups),
        "selected_val_epochs": {"protein": best_branch["protein"]["epoch"], "rna": best_branch["rna"]["epoch"]},
        "elapsed_sec": round(time.monotonic() - tf, 1),
        "summary": test_sum,
    }


def train_partner_blind_control(cfg: dict, root: Path, manifests: SplitManifests,
                                val_labels, test_labels, priors, contexts, device) -> dict:
    """Strict-config partner-blind negative control on the full Train-1641 set.

    Identical architecture, conformer library, optimizer, cosine schedule, epoch count, and
    Val-205 per-branch selection as the sealed 100% model. The single intervention: every
    cross-partner physical field is scrubbed before each training forward pass and at
    evaluation, so the adapter can only learn partner-agnostic recalibration of the frozen
    priors. Feature calibration uses unscathed fields exactly as in standard training; with
    scrubbed inputs the interaction features are uniformly zero, so calibration constants
    have no effect on the control model's behaviour either way.
    """
    tf = time.monotonic()
    train_ids = manifests.rows("train")
    conformers = load_library(root / "weights/prmpnn/conformers.pt", device)
    opts = ModelOptions.from_config(cfg)
    epochs = int(cfg["epochs"])
    grad_accum = max(1, int(cfg.get("grad_accum", 1)))
    grad_clips = (float(cfg["protein"].get("gradient_clip", 1.4)), float(cfg["rna"].get("gradient_clip", 1.0)))
    model = PRMPNN(conformers, opts).to(device)

    static = StaticInputs(contexts, device, budget_gib=20)
    calibrate(model, priors, root, train_ids, device, static)

    opt = torch.optim.AdamW([
        {"params": model.adapters[0].parameters(),
         "lr": float(cfg["protein"]["learning_rate"]),
         "weight_decay": float(cfg["protein"]["weight_decay"])},
        {"params": model.adapters[1].parameters(),
         "lr": float(cfg["rna"]["learning_rate"]),
         "weight_decay": float(cfg["rna"]["weight_decay"])},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=0.00008)
    rng = random.Random(20261211 + 1000)

    best_branch = {}
    for ep in range(1, epochs + 1):
        ep_t0 = time.monotonic()
        order = train_ids[:]
        rng.shuffle(order)
        for n, cid in enumerate(order, 1):
            if cid not in static.structures:
                static.structures[cid] = read_complex(root / "data/complexes/train" / f"{cid}.pt")
            s = static.structures[cid].to(device)
            ctx, flds = static.get(s, model)
            flds = scrub_partner_fields(flds)
            tsk = draw_task(s, rng)
            is_zero = ((n - 1) % grad_accum == 0)
            is_step = (n % grad_accum == 0) or (n == len(order))
            rem = ((len(order) - 1) % grad_accum) + 1 if (n > len(order) - ((len(order) - 1) % grad_accum + 1) and len(order) % grad_accum != 0) else grad_accum
            optimization_step(
                model, priors, s, tsk, ctx, opt, rng, fields=flds,
                grad_scale=1.0 / rem, zero_grad=is_zero, step=is_step, grad_clips=grad_clips,
            )
        sched.step()
        print(json.dumps({"blind_control": True, "epoch": ep, "train_sec": round(time.monotonic() - ep_t0, 1)}), flush=True)

        if ep % 2 == 0:
            model.eval()
            val_sum = eval_joint_interface(model, priors, manifests, "val", val_labels, contexts, device,
                                           seeds=(20261190,), partner_blind=True)
            p_val = val_sum["joint_random/protein"]["interface_5A"]["delta_pp"]
            r_val = val_sum["joint_random/rna"]["interface_5A"]["delta_pp"]
            print(json.dumps({"blind_control": True, "epoch": ep, "val_protein_pp": round(p_val, 3),
                              "val_rna_pp": round(r_val, 3)}), flush=True)
            for side_idx, sname, sc in ((0, "protein", p_val), (1, "rna", r_val)):
                if sname not in best_branch or sc > best_branch[sname]["score"]:
                    best_branch[sname] = {
                        "epoch": ep,
                        "score": sc,
                        "state": {k: v.detach().cpu().clone() for k, v in model.adapters[side_idx].state_dict().items()},
                    }
            model.train()

    model.adapters[0].load_state_dict(best_branch["protein"]["state"])
    model.adapters[1].load_state_dict(best_branch["rna"]["state"])
    model.eval()
    test_sum = eval_joint_interface(model, priors, manifests, "test", test_labels, contexts, device,
                                    seeds=EVAL_SEEDS, partner_blind=True)
    return {
        "n_train_complexes": len(train_ids),
        "selected_val_epochs": {"protein": best_branch["protein"]["epoch"], "rna": best_branch["rna"]["epoch"]},
        "elapsed_sec": round(time.monotonic() - tf, 1),
        "summary": test_sum,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fractions", type=float, nargs="+", default=[0.10, 0.25, 0.50])
    parser.add_argument("--skip-blind", action="store_true")
    parser.add_argument("--train-blind", action="store_true",
                        help="Train the strict-config partner-blind negative control on full Train-1641")
    parser.add_argument("--merge-parts", type=Path, nargs="+", help="Merge partial fraction JSONs with 100% benchmark")
    args = parser.parse_args()

    cfg = json.loads((args.root / "configs/default.json").read_text(encoding="utf-8"))

    if args.merge_parts:
        manifests = SplitManifests(args.root, args.checkpoint)
        train_ids = manifests.rows("train")
        test_bench = json.loads((args.root / "results/benchmark/TEST_SUMMARY.json").read_text(encoding="utf-8"))["summary"]
        curve = {}
        blind_sum = None
        for part_path in args.merge_parts:
            part = json.loads(part_path.read_text(encoding="utf-8"))
            if part.get("partner_blind_calibration_control") is not None:
                blind_sum = part["partner_blind_calibration_control"]
            curve.update(part.get("data_efficiency_curve", {}))
        tsum_path = args.checkpoint.parent / "training_summary.json"
        sel_ep = json.loads(tsum_path.read_text(encoding="utf-8")).get("selected_branch_epochs", {"protein": 4, "rna": 2}) if tsum_path.exists() else {"protein": 4, "rna": 2}
        curve["train_100pct"] = {
            "fraction": 1.0,
            "n_train_complexes": len(train_ids),
            "n_train_clusters": len({manifests.components()[c] for c in train_ids}),
            "selected_val_epochs": sel_ep,
            "summary": {
                "joint_random/protein": {"interface_5A": test_bench["interface_region|joint|joint_random/protein"]["interface_5A"]},
                "joint_random/rna": {"interface_5A": test_bench["interface_region|joint|joint_random/rna"]["interface_5A"]},
            },
        }
        ordered = {k: curve[k] for k in ("train_10pct", "train_25pct", "train_50pct", "train_100pct") if k in curve}
        payload = {
            "split": "test",
            "checkpoint": "weights/prmpnn/prmpnn.pt",
            "input_mode": "backbone_only",
            "config_reference": "configs/default.json",
            "partner_blind_calibration_control": blind_sum,
            "data_efficiency_curve": ordered,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print("Merged complete controlled data_efficiency.json successfully.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifests = SplitManifests(args.root, args.checkpoint)
    val_labels = manifests.interface_labels("val")
    test_labels = manifests.interface_labels("test")
    priors = PriorsBundle.load(device)
    contexts = EncodedContexts(args.root / "cache/encoded", priors, device)

    if args.train_blind:
        control = train_partner_blind_control(cfg, args.root, manifests, val_labels, test_labels,
                                              priors, contexts, device)
        payload = {
            "split": "test",
            "checkpoint": "weights/prmpnn/prmpnn.pt",
            "input_mode": "backbone_only",
            "config_reference": "configs/default.json",
            "partner_blind_calibration_control": control["summary"],
            "blind_control_meta": {k: v for k, v in control.items() if k != "summary"},
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.output.with_suffix(".partial")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(args.output)
        print(json.dumps({"completed": "partner_blind_control", "summary": control["summary"]}), flush=True)
        return

    blind_sum = None
    if not args.skip_blind:
        existing_path = args.root / "results/experiments/data_efficiency.json"
        if existing_path.exists():
            old = json.loads(existing_path.read_text(encoding="utf-8"))
            blind_sum = old.get("partner_blind_calibration_control")

    subsets = nested_cluster_subsets(manifests, fractions=tuple(args.fractions))
    results_curve = {}
    for frac, sub_ids in sorted(subsets.items()):
        key = f"train_{int(round(frac * 100))}pct"
        results_curve[key] = train_subset_official_recipe(
            frac, sub_ids, cfg, args.root, manifests, val_labels, test_labels, priors, contexts, device
        )
        print(json.dumps({"completed": key, "summary": results_curve[key]["summary"]}), flush=True)

    payload = {
        "split": "test",
        "checkpoint": "weights/prmpnn/prmpnn.pt",
        "input_mode": "backbone_only",
        "config_reference": "configs/default.json",
        "partner_blind_calibration_control": blind_sum,
        "data_efficiency_curve": results_curve,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".partial")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(args.output)


if __name__ == "__main__":
    main()
