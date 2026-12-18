"""Matched nested subsets and control conditional on the same design masks and ranks."""
import argparse
import hashlib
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
from evaluation.metrics import paired_metrics, summary
from prmpnn import PRMPNN, PriorsBundle, design_complex
from prmpnn.conformers import build_conformer_library
from prmpnn.inference import direct_prior
from prmpnn.model import ModelOptions
from prmpnn.physics import PolymerField
from training.build_cache import EncodedContexts, StaticInputs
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
    """Remove partner inputs at fixed task masks, including calibration."""
    return tuple(replace(
        f, partner_blind=True, gate=torch.ones_like(f.gate),
        exposed=torch.ones_like(f.exposed), geometry=torch.zeros_like(f.geometry),
        conformer_ok=torch.ones_like(f.conformer_ok), opposing=torch.zeros_like(f.opposing),
        pair=None, pair_weight=None,
    ) for f in fields)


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
    result = summary(rows, manifests.components())
    return result, rows


def train_subset_official_recipe(frac: float, sub_ids: list[str], cfg: dict, root: Path,
                                 manifests: SplitManifests, val_labels, test_labels,
                                 priors, contexts, device, partner_blind=False) -> dict:
    tf = time.monotonic()
    torch.manual_seed(20261211)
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

    # Cache budget is a pure memoization parameter (encoding is deterministic in
    # the inputs) — it trades RAM for wall-clock, never training math. The 10 GiB
    # cap lets two full-data lanes coexist inside the 45 GiB container limit.
    budget_gib = max(4, min(10, round(20 * len(sub_ids) / 1641)))
    static = StaticInputs(contexts, device, budget_gib=budget_gib)
    calibrate(model, priors, root, sub_ids, device, static,
              field_transform=scrub_partner_fields if partner_blind else None)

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
            if partner_blind:
                flds = scrub_partner_fields(flds)
            # Control-specific prefix sampling must not change later task assignments.
            tsk = draw_task(s, random.Random(f"20261211/{ep}/{cid}"))
            is_zero = ((n - 1) % grad_accum == 0)
            is_step = (n % grad_accum == 0) or (n == len(order))
            rem = ((len(order) - 1) % grad_accum) + 1 if (n > len(order) - ((len(order) - 1) % grad_accum + 1) and len(order) % grad_accum != 0) else grad_accum
            optimization_step(
                model, priors, s, tsk, ctx, opt, random.Random(f"prefix/{ep}/{cid}"), fields=flds,
                grad_scale=1.0 / rem, zero_grad=is_zero, step=is_step, grad_clips=grad_clips,
            )
        sched.step()
        print(json.dumps({"fraction": frac, "epoch": ep, "train_sec": round(time.monotonic() - ep_t0, 1)}), flush=True)

        if ep % 2 == 0:
            model.eval()
            val_sum, _ = eval_joint_interface(model, priors, manifests, "val", val_labels, contexts, device, seeds=(20261190,), partner_blind=partner_blind)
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

    # All curve points and the control select using the same Val joint task.
    model.adapters[0].load_state_dict(best_branch["protein"]["state"])
    model.adapters[1].load_state_dict(best_branch["rna"]["state"])
    model.eval()
    test_sum, test_rows = eval_joint_interface(model, priors, manifests, "test", test_labels, contexts, device, seeds=EVAL_SEEDS, partner_blind=partner_blind)
    return {
        "fraction": frac,
        "train_ids": sub_ids,
        "n_train_complexes": len(sub_ids),
        "n_train_clusters": len(sub_groups),
        "selected_val_epochs": {"protein": best_branch["protein"]["epoch"], "rna": best_branch["rna"]["epoch"]},
        "elapsed_sec": round(time.monotonic() - tf, 1),
        "records": test_rows,
        "summary": test_sum,
    }


def check_matched_predictions(studies):
    """Compare scored positions and priors by content fingerprint, not scalar summaries.

    Identical site counts and recovery rates can arise from disjoint residue sets;
    only position-aware fingerprints prove the same residues were scored against
    the same reference predictions."""
    first = None
    for predictions in studies:
        observed = {}
        for r in predictions:
            key = r["complex_id"],r["condition"],r["seed"]
            if (key in observed or r["region"]!="interface_5A" or r["seed"] not in EVAL_SEEDS
                    or r["condition"] not in ("joint_random/protein","joint_random/rna")):
                raise ValueError("Invalid data-efficiency prediction")
            if "mask_fp" not in r or "prior_fp" not in r:
                raise ValueError("Records lack scoring fingerprints; regenerate evaluation")
            observed[key] = r["mask_fp"],r["prior_fp"]
        if not observed or len(observed) != 3*len({key[:2] for key in observed}):
            raise ValueError("Missing random orders")
        if first is None:
            first = observed
        elif observed != first:
            raise ValueError("Unmatched data-efficiency evaluation masks or priors")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fractions", type=float, nargs="+", default=[0.10, 0.25, 0.50, 1.0])
    parser.add_argument("--train-blind", action="store_true",
                        help="Train the strict-config partner-blind negative control on full Train-1641")
    parser.add_argument("--merge-parts", type=Path, nargs="+", help="Merge independent matched runs")
    args = parser.parse_args()

    cfg = json.loads((args.root / "configs/default.json").read_text(encoding="utf-8"))

    if args.merge_parts:
        manifests = SplitManifests(args.root, args.checkpoint)
        expected = nested_cluster_subsets(manifests, (.1,.25,.5,1.))
        test_ids = set(manifests.rows("test"))
        bench_path = args.root / "results/benchmark/TEST_SUMMARY.json"
        if not bench_path.exists():
            raise ValueError("Merged scaling evidence requires the completed Test benchmark as reference population")
        bench = json.loads(bench_path.read_text(encoding="utf-8"))
        if bench.get("checkpoint_sha256") != hashlib.sha256(args.checkpoint.read_bytes()).hexdigest():
            raise ValueError("Reference benchmark does not originate from the same checkpoint")
        def normalized(condition):
            # Benchmark rows use full "scope|task|policy/side"; curve rows use the
            # compact "policy/side". Compare populations in normalized form.
            tail = condition.rsplit("|", 1)[-1] if "|" in condition else condition
            return tail

        reference_keys = {
            (r["complex_id"], normalized(r["condition"]), r["seed"])
            for r in bench["records"]
            if r["region"] == "interface_5A" and r["seed"] in EVAL_SEEDS
            and normalized(r["condition"]) in ("joint_random/protein", "joint_random/rna")
            and (r["condition"].startswith("interface_region|") or "|" not in r["condition"])
        }
        if not reference_keys:
            raise ValueError("Reference benchmark has no joint-random interface population")
        curve = {}
        control = None
        for path in args.merge_parts:
            part = json.loads(path.read_text(encoding="utf-8"))
            if part.get("recipe") != cfg or part.get("split") != "test" or part.get("checkpoint") != str(args.checkpoint):
                raise ValueError("Incompatible or historical experiment")
            incoming = part.get("data_efficiency_curve", {})
            if curve.keys() & incoming.keys():
                raise ValueError("Duplicate fraction")
            for key, point in incoming.items():
                fraction = point["fraction"]
                if fraction not in expected or key != f"train_{round(fraction*100)}pct":
                    raise ValueError("Fraction label differs from training run")
                if point.get("train_ids") != expected[fraction]:
                    raise ValueError("Different nested subset")
                if not point["records"] or any(r["complex_id"] not in test_ids for r in point["records"]):
                    raise ValueError("Incorrect evaluation membership")
                point["summary"] = summary(point["records"], manifests.components())
            curve.update(incoming)
            if part.get("partner_blind_calibration_control") is not None:
                if control is not None:
                    raise ValueError("Duplicate control")
                meta = part["blind_control_meta"]
                if meta.get("train_ids") != expected[1.] or not meta["records"] or any(
                        r["complex_id"] not in test_ids for r in meta["records"]):
                    raise ValueError("Unmatched control training or evaluation membership")
                part["partner_blind_calibration_control"] = summary(meta["records"], manifests.components())
                control = part
        expected_sha = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
        for path in args.merge_parts:
            part = json.loads(path.read_text(encoding="utf-8"))
            if part.get("checkpoint_sha256") != expected_sha:
                raise ValueError("Merge input does not originate from the same checkpoint")
        if set(curve) != {"train_10pct", "train_25pct", "train_50pct", "train_100pct"} or control is None:
            raise ValueError("Missing matched fraction or control")
        control["checkpoint_sha256"] = expected_sha
        check_matched_predictions([control["blind_control_meta"]["records"]] +
                                  [p["records"] for p in curve.values()])
        # Cross-arm consistency alone cannot detect samples missing from every arm;
        # each arm's population must match the reference benchmark exactly.
        for label, point in list(curve.items()) + [("control", {"records": control["blind_control_meta"]["records"]})]:
            keys = {
                (r["complex_id"], normalized(r["condition"]), r["seed"])
                for r in point["records"]
                if r["region"] == "interface_5A" and r["seed"] in EVAL_SEEDS
                and normalized(r["condition"]) in ("joint_random/protein", "joint_random/rna")
            }
            if keys != reference_keys:
                raise ValueError(f"Evaluation population of {label} differs from the reference benchmark")
        control["data_efficiency_curve"] = dict(sorted(curve.items(), key=lambda item: item[1]["fraction"]))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        partial = args.output.with_suffix(".partial")
        partial.write_text(json.dumps(control, indent=2), encoding="utf-8")
        partial.replace(args.output)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifests = SplitManifests(args.root, args.checkpoint)
    val_labels = manifests.interface_labels("val")
    test_labels = manifests.interface_labels("test")
    priors = PriorsBundle.load(device)
    contexts = EncodedContexts(args.root / "cache/encoded", priors, device)

    if args.train_blind:
        ids = nested_cluster_subsets(manifests, (1.0,))[1.0]
        control = train_subset_official_recipe(1.0, ids, cfg, args.root, manifests, val_labels,
                                              test_labels, priors, contexts, device, partner_blind=True)
        payload = {
            "split": "test",
            "checkpoint": str(args.checkpoint), "recipe": cfg,
            "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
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
    if len(set(args.fractions)) != len(args.fractions) or not set(args.fractions) <= {.1, .25, .5, 1.}:
        raise ValueError("Expected unique fractions from 0.1, 0.25, 0.5, 1.0")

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
        "checkpoint": str(args.checkpoint), "recipe": cfg,
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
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
