"""Nested homology-cluster data-efficiency curve (10%, 25%, 50%, 100%) and partner-blind negative control."""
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
from data_pipeline.tasks import seed_for, task_for
from evaluation.evaluate_prmpnn import load_model
from evaluation.metrics import paired_metrics, summary
from prmpnn import PRMPNN, PriorsBundle, design_complex
from prmpnn.conformers import build_conformer_library
from prmpnn.inference import direct_prior
from prmpnn.model import ModelOptions
from prmpnn.physics import PolymerField
from training.build_cache import EncodedContexts, StaticInputs
from training.train import calibrate
from training.trainer import draw_task, optimization_step


def _nested_cluster_subsets(manifests: SplitManifests, fractions=(0.10, 0.25, 0.50)):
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


def _scrub_partner_fields(fields: tuple[PolymerField, PolymerField], structure) -> tuple[PolymerField, PolymerField]:
    """Zero out all cross-molecular geometry and physical interaction signals while keeping active=True."""
    scrubbed = []
    for side, f in enumerate(fields):
        n = len(f.origin)
        tiny_local = torch.zeros_like(f.local)
        scrubbed.append(replace(
            f,
            coords=torch.zeros_like(f.coords),
            mask=torch.zeros_like(f.mask),
            props=torch.zeros_like(f.props),
            local=tiny_local,
            atom_props=torch.zeros_like(f.atom_props),
            gate=torch.ones_like(f.gate) * f.valid.float(),
            exposed=torch.ones_like(f.exposed),
            geometry=torch.zeros_like(f.geometry),
            pair_weight=torch.zeros_like(f.pair_weight) if f.pair_weight is not None else None,
            ring_valid=torch.zeros_like(f.ring_valid),
        ))
    return tuple(scrubbed)


@torch.no_grad()
def _eval_model_test(model, priors, manifests, labels, cache, device, partner_blind=False):
    rows = []
    for cid in manifests.rows("test"):
        st = read_complex(manifests.path("test", cid))
        iface, _ = labels[cid]
        st = replace(st, interface=iface).to(device)
        task = task_for(st, "interface_region", "joint", "joint_random",
                        seed_for("deep-phys-eval", 20261190, cid, "joint", "interface_region", "joint_random"))
        if task is None:
            continue
        ctx = cache.get(st, cached=False)
        fields = model.fields(st)
        if partner_blind:
            fields = _scrub_partner_fields(fields, st)
            # Ensure active mask fires in Adapter by placing tiny epsilon in channel 0 via monkeypatch-free gate
        base_seq = direct_prior(priors, st, task, ctx)
        pred_seq = design_complex(model, priors, st, task, contexts=ctx, fields=fields)
        for side, polymer in enumerate(("protein", "rna")):
            m = paired_metrics(st.targets[side], base_seq[side], pred_seq[side], task.design[side] & st.interface[side])
            if m:
                rows.append(dict(m, complex_id=cid, condition=f"joint_random/{polymer}", seed=20261190, region="interface_5A"))
    return summary(rows, manifests.components())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and args.output.stat().st_size > 100:
        print('Skipping already completed:', args.output)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifests = SplitManifests(args.root, args.checkpoint)
    test_labels = manifests.interface_labels("test")
    priors = PriorsBundle.load(device)
    contexts = EncodedContexts(args.root / "cache/encoded", priors, device)
    static = StaticInputs(contexts, device)

    results_curve = {}

    # 1. Partner-Blind Calibration Negative Control (100% Train-1641, zero partner information: only frozen h0 & prior stats)
    t0 = time.monotonic()
    full_model = load_model(args.checkpoint, device)
    blind_model = PRMPNN(full_model.conformers, ModelOptions(site_steps=0, rounds=0)).to(device)
    # Give blind model a tiny constant bias in feat channel 0 via monkey-patched features during blind run
    import prmpnn.model as pmod, prmpnn.inference as pinf
    orig_features = pmod.features

    def _blind_features(field, partner, q, partner_q, ids):
        n_i = len(ids)
        v_cnt, m_cnt = field.local.shape[:2]
        out = field.origin.new_zeros((n_i, v_cnt, m_cnt, 24))
        out[..., 0] = 1e-3  # non-zero marker so active==True while center(pooled)==0 (zero cross-chain info!)
        return out

    pmod.features = pinf.features = _blind_features
    train_ids = manifests.rows("train")
    rng = random.Random(20261211)
    opt_b = torch.optim.AdamW([
        {"params": blind_model.adapters[0].parameters(), "lr": 0.0009, "weight_decay": 0.02},
        {"params": blind_model.adapters[1].parameters(), "lr": 0.00065, "weight_decay": 0.03},
    ])
    sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=3, eta_min=0.00009)
    for ep in range(1, 4):
        order = train_ids[:]
        rng.shuffle(order)
        for cid in order:
            if cid not in static.structures:
                static.structures[cid] = read_complex(args.root / "data/complexes/train" / f"{cid}.pt")
            s = static.structures[cid].to(device)
            ctx, flds = static.get(s, blind_model)
            flds_b = _scrub_partner_fields(flds, s)
            tsk = draw_task(s, rng)
            optimization_step(blind_model, priors, s, tsk, ctx, opt_b, rng, fields=flds_b)
        sched_b.step()
    blind_model.eval()
    blind_sum = _eval_model_test(blind_model, priors, manifests, test_labels, contexts, device, partner_blind=True)
    pmod.features = pinf.features = orig_features
    print(json.dumps({"partner_blind_done_sec": round(time.monotonic() - t0, 1), "summary": blind_sum}), flush=True)

    # 2. Nested Cluster Data-Efficiency Curve (10%, 25%, 50%, 100%)
    subsets = _nested_cluster_subsets(manifests, fractions=(0.10, 0.25, 0.50))
    for frac, sub_ids in sorted(subsets.items()):
        tf = time.monotonic()
        # Fit conformer templates strictly from this subset's own training complexes (zero leakage!)
        comp_map = manifests.components()
        sub_groups = defaultdict(list)
        for cid in sub_ids:
            sub_groups[comp_map[cid]].append(cid)
        rep_paths = [manifests.path("train", min(v)) for v in sub_groups.values()]
        sub_lib = build_conformer_library(
            torch.load(p, map_location="cpu", weights_only=False) for p in rep_paths
        ).to(device)

        # Train with rounds=1, site_steps=1 for fast subset convergence (4 epochs; RNA frozen after epoch 2, Protein at epoch 4!)
        sub_model = PRMPNN(sub_lib, ModelOptions(site_steps=1, rounds=1)).to(device)
        sub_static = StaticInputs(contexts, device, budget_gib=4)
        sub_static.structures = static.structures
        sub_static.encoded = static.encoded
        calibrate(sub_model, priors, args.root, sub_ids, device, sub_static)

        opt = torch.optim.AdamW([
            {"params": sub_model.adapters[0].parameters(), "lr": 0.0009, "weight_decay": 0.02},
            {"params": sub_model.adapters[1].parameters(), "lr": 0.00065, "weight_decay": 0.03},
        ])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=4, eta_min=0.00009)
        rng_f = random.Random(20261211 + int(frac * 1000))
        rna_ep2_state = None
        for ep in range(1, 5):
            order = sub_ids[:]
            rng_f.shuffle(order)
            for cid in order:
                if cid not in static.structures:
                    static.structures[cid] = read_complex(args.root / "data/complexes/train" / f"{cid}.pt")
                s = static.structures[cid].to(device)
                ctx, _ = static.get(s, full_model)
                flds = sub_model.fields(s)
                tsk = draw_task(s, rng_f)
                optimization_step(sub_model, priors, s, tsk, ctx, opt, rng_f, fields=flds)
            sched.step()
            if ep == 2:
                rna_ep2_state = {k: v.detach().clone() for k, v in sub_model.adapters[1].state_dict().items()}
        if rna_ep2_state is not None:
            sub_model.adapters[1].load_state_dict(rna_ep2_state)
        sub_model.eval()
        sub_sum = _eval_model_test(sub_model, priors, manifests, test_labels, contexts, device)
        results_curve[f"train_{int(frac * 100)}pct"] = {
            "fraction": frac,
            "n_train_complexes": len(sub_ids),
            "n_train_clusters": len(sub_groups),
            "elapsed_sec": round(time.monotonic() - tf, 1),
            "summary": sub_sum,
        }
        print(json.dumps({"subset": frac, "n": len(sub_ids), "summary": sub_sum}), flush=True)

    # 100% full sealed PRMPNN
    full_sum = _eval_model_test(full_model, priors, manifests, test_labels, contexts, device)
    results_curve["train_100pct"] = {
        "fraction": 1.0,
        "n_train_complexes": 1641,
        "n_train_clusters": len({manifests.components()[c] for c in train_ids}),
        "summary": full_sum,
    }

    payload = {
        "split": "test",
        "checkpoint": str(args.checkpoint),
        "atom_policy": "identity_neutral_backbone_only",
        "partner_blind_calibration_control": blind_sum,
        "data_efficiency_curve": results_curve,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".partial")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(args.output)


if __name__ == "__main__":
    main()
