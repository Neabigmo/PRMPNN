"""Paired free-running evaluator for DeepPhysBilateralAdapter across tasks, masks & splits.

Supports:
1. Train-held diagnostics (``--split train_held``): tests ``global``,
   ``interface_region``, ``interface_first``, ``rna_first`` joint decoding, and
   order-preserving two-pass block-coordinate joint refinement WITHOUT touching
   Val or Test.
2. Pre-registered Val-205 multi-seed evaluation (``--split val``): runs only
   when explicitly invoked after freezing a Train-validated checkpoint, using
   component-clustered bootstrap 95% CIs over ``component_manifest.csv``.
   Test split is structurally forbidden in this script.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import yaml


def _cluster_bootstrap_ci(
    per_complex_deltas: dict[str, float],
    comp_map: dict[str, str],
    n_boot: int = 2000,
    seed: int = 20261111,
) -> tuple[float, list[float], int]:
    """Exact official split-component cluster bootstrap matching evaluate_prmpnn.py."""
    if not per_complex_deltas:
        return 0.0, [0.0, 0.0], 0
    ids = sorted(per_complex_deltas)
    array = np.asarray([per_complex_deltas[cid] for cid in ids], dtype=np.float64)
    clusters: dict[str, list[int]] = defaultdict(list)
    for index, cid in enumerate(ids):
        clusters[comp_map.get(cid, cid)].append(index)
    members = [np.asarray(indices) for indices in clusters.values()]
    rng = np.random.default_rng(seed)
    draw = rng.integers(len(members), size=(n_boot, len(members)))
    boot = np.asarray([
        array[np.concatenate([members[index] for index in sample])].mean()
        for sample in draw
    ])
    return float(array.mean()), [float(x) for x in np.percentile(boot, [2.5, 97.5])], len(members)


def _preserve_relative_ranks(ranks: torch.Tensor, design: torch.Tensor) -> torch.Tensor:
    """Re-index ``ranks[design]`` to ``0 .. k-1`` preserving exact relative decode order."""
    out = torch.full_like(ranks, -1)
    d_pos = torch.where(design.bool())[0]
    if len(d_pos) == 0:
        return out
    order = torch.argsort(ranks[d_pos], stable=True)
    out[d_pos[order]] = torch.arange(len(d_pos), device=ranks.device, dtype=ranks.dtype)
    return out


@torch.no_grad()
def _run_two_pass_joint(
    model,
    gen_fn,
    batch: dict,
    p_poly: dict,
    r_poly: dict,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Order-preserving block-coordinate second pass for joint decoding."""
    pass1 = gen_fn(
        model, batch, protein_poly=p_poly, rna_poly=r_poly,
        protein_full_atoms=None, rna_full_atoms=None, temperature=0.0,
    )
    p_design = batch["protein_design"].bool()
    r_design = batch["rna_design"].bool()

    p_ranks_0 = _preserve_relative_ranks(batch["protein_rank"], p_design)
    batch_p2 = dict(batch)
    batch_p2["rna_design"] = torch.zeros_like(r_design)
    batch_p2["rna_rank"] = torch.full_like(batch["rna_rank"], -1)
    batch_p2["protein_rank"] = p_ranks_0
    batch_p2["rna_target"] = pass1.rna_sequence.clone()
    batch_p2["rna_visible"] = torch.ones_like(r_design)
    gen_p2 = gen_fn(
        model, batch_p2, protein_poly=p_poly, rna_poly=r_poly,
        protein_full_atoms=None, rna_full_atoms=None, temperature=0.0,
    )

    r_ranks_0 = _preserve_relative_ranks(batch["rna_rank"], r_design)
    batch_r2 = dict(batch)
    batch_r2["protein_design"] = torch.zeros_like(p_design)
    batch_r2["protein_rank"] = torch.full_like(batch["protein_rank"], -1)
    batch_r2["rna_rank"] = r_ranks_0
    batch_r2["protein_target"] = pass1.protein_sequence.clone()
    batch_r2["protein_visible"] = torch.ones_like(p_design)
    gen_r2 = gen_fn(
        model, batch_r2, protein_poly=p_poly, rna_poly=r_poly,
        protein_full_atoms=None, rna_full_atoms=None, temperature=0.0,
    )
    return gen_p2.protein_sequence, gen_r2.rna_sequence


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--split", choices=("train_held", "val", "test"), default="train_held")
    parser.add_argument("--unlock-test-final", action="store_true",
                        help="Required for --split test: single-use final frozen evaluation only")
    parser.add_argument("--mask-modes", default="global,interface_region")
    parser.add_argument("--decode-set", choices=("primary", "extended"), default="primary")
    parser.add_argument("--seeds", default="20261190")
    parser.add_argument("--atom-policy", choices=("task_aware_full", "safe_only"), default="safe_only")
    parser.add_argument("--two-pass-joint", action="store_true")
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--merge-inputs", default="")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    t0 = time.time()
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root / "training"), str(root)]
    from train_prmpnn import _install_pri_root, _load_jsonl, _prepare
    if Path(_prepare.__code__.co_filename).resolve() != (root / "training/train_prmpnn.py").resolve():
        raise RuntimeError("loaded obsolete training task builder")

    comp_map: dict[str, str] = {}
    by_train_comp: dict[str, list[str]] = defaultdict(list)
    train_rows = {r["complex_id"]: r for r in _load_jsonl(root / "baselines/common/train.jsonl")}
    with (root / "data/split/component_manifest.csv").open(newline="") as h:
        for r in csv.DictReader(h):
            comp_map[r["complex_id"]] = r["component_id"]
            if r["split"] == "train" and r["complex_id"] in train_rows:
                by_train_comp[r["component_id"]].append(r["complex_id"])

    if args.merge_inputs:
        from shards import merge_source_ids

        records_out = []
        skipped = 0
        ckpt_name = ""
        split_name = args.split
        atom_pol = args.atom_policy
        parts = [json.loads((root / p.strip()).read_text()) for p in args.merge_inputs.split(",") if p.strip()]
        source_ids = merge_source_ids(parts)
        fields = ("checkpoint", "split", "atom_policy", "two_pass_joint", "mask_modes", "seeds", "decode_set")
        reference = {k: parts[0][k] for k in fields}
        for part in parts:
            if {k: part[k] for k in fields} != reference:
                raise ValueError("evaluation options differ across shards")
            shard = part["shard"]
            assigned = set(source_ids[shard["index"] :: shard["count"]])
            row_keys = set()
            for row in part["records"]:
                key = tuple(row[k] for k in ("complex_id", "seed", "mask_mode", "task", "decode_policy", "side"))
                if row["complex_id"] not in assigned or key in row_keys:
                    raise ValueError(f"misassigned or duplicate evaluation row: {key}")
                row_keys.add(key)
            records_out.extend(part["records"])
            skipped += int(part.get("skipped_undefined", 0))
            ckpt_name = part.get("checkpoint", ckpt_name)
            split_name = part.get("split", split_name)
            atom_pol = part.get("atom_policy", atom_pol)
        args.checkpoint = ckpt_name
        args.split = split_name
        args.atom_policy = atom_pol
        args.two_pass_joint = reference["two_pass_joint"]
        mask_modes, seeds, args.decode_set = reference["mask_modes"], reference["seeds"], reference["decode_set"]
    else:
        if not args.checkpoint:
            raise ValueError("--checkpoint required when not merging")
        from prmpnn.audit import (
            interface_contact_pairs_from_payload,
            interface_masks_from_payload,
        )
        from prmpnn.data import backbone_from_payload, load_payload
        from prmpnn.deep_phys_adapter import (
            DeepPhysBilateralAdapter,
            generate_deep_phys_autoregressive,
        )
        from prmpnn.deep_phys_v2 import (
            DeepPhysV2Adapter,
            generate_deep_phys_v2_autoregressive,
        )
        from prmpnn.env_adapter import (
            DeepPhysV3Adapter,
            generate_env_adapter_autoregressive,
        )
        from prmpnn.phys_scorer import (
            DeepPhysV4Adapter,
            generate_phys_scorer_autoregressive,
        )
        from prmpnn.rna_pairing import (
            DeepPhysV41Adapter,
            generate_rna_pairing_autoregressive,
        )
        from prmpnn.model_final import (
            DeepPhysV42Adapter,
            generate_model_final_autoregressive,
        )
        from prmpnn.physical_field import RNA_SAFE_NAMES
        from prmpnn.rna_cone_field import (
            DeepPhysV31Adapter,
            generate_env_adapter1_autoregressive,
        )
        from prmpnn.geometry import build_safe_graph
        from prmpnn.inference import generate_autoregressive
        from prmpnn.physical_field import ConformerLibrary
        from prmpnn.physical_field_v2 import ConformerLibraryV2
        from prmpnn.prior import FrozenMPNNWrapper
        from prmpnn.tasks import (
            UndefinedEvaluationTask,
            make_design_masks,
            make_global_decode_ranks,
            make_hierarchical_decode_ranks,
            make_paired_hierarchical_decode_ranks,
            stable_seed,
        )
        from prmpnn.v3 import graph_shells, neighbor_adjacency

        class DirectPrior:
            def __call__(self, **inputs):
                return {
                    "protein_logits": inputs["protein_prior_logits"],
                    "rna_logits": inputs["rna_prior_logits"],
                }

        config = yaml.safe_load((root / "configs/benchmark_normalized_geometry_v1.yaml").read_text())
        config["model"]["protein_contact_geometry"] = False
        config["geometry"]["atom_policy"] = "safe_only"
        _install_pri_root(config)
        from pri import priors

        modules = locals()
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        pp, rp = priors.load(str(device))

        ckpt = torch.load(root / args.checkpoint, map_location="cpu", weights_only=False)
        sd = ckpt["model"]
        arch = ckpt.get("architecture", "deep_phys_bilateral_v1")
        is_v3_safe_only = False
        allow_full = args.atom_policy == "task_aware_full"
        if arch == "deep_phys_bilateral_v42":
            dummy_lib = ConformerLibraryV2(
                sd["lib_p_coords"], sd["lib_p_mask"], sd["lib_p_props"],
                sd["lib_r_coords"], sd["lib_r_mask"], sd["lib_r_props"],
            )
            model = DeepPhysV42Adapter(dummy_lib).to(device)

            def gen_fn(m, b, *, protein_poly, rna_poly, protein_full_atoms=None, rna_full_atoms=None, temperature=0.0):
                return generate_model_final_autoregressive(
                    m, b, protein_poly=protein_poly, rna_poly=rna_poly,
                    protein_full_atoms=protein_full_atoms, rna_full_atoms=rna_full_atoms,
                    allow_partner_full_atoms=allow_full, temperature=temperature,
                )
        elif arch == "deep_phys_bilateral_v41":
            dummy_lib = ConformerLibraryV2(
                sd["lib_p_coords"], sd["lib_p_mask"], sd["lib_p_props"],
                sd["lib_r_coords"], sd["lib_r_mask"], sd["lib_r_props"],
            )
            model = DeepPhysV41Adapter(dummy_lib).to(device)

            def gen_fn(m, b, *, protein_poly, rna_poly, protein_full_atoms=None, rna_full_atoms=None, temperature=0.0):
                return generate_rna_pairing_autoregressive(
                    m, b, protein_poly=protein_poly, rna_poly=rna_poly,
                    protein_full_atoms=protein_full_atoms, rna_full_atoms=rna_full_atoms,
                    allow_partner_full_atoms=allow_full, temperature=temperature,
                )
        elif arch == "deep_phys_bilateral_v4":
            dummy_lib = ConformerLibraryV2(
                sd["lib_p_coords"], sd["lib_p_mask"], sd["lib_p_props"],
                sd["lib_r_coords"], sd["lib_r_mask"], sd["lib_r_props"],
            )
            model = DeepPhysV4Adapter(dummy_lib).to(device)

            def gen_fn(m, b, *, protein_poly, rna_poly, protein_full_atoms=None, rna_full_atoms=None, temperature=0.0):
                return generate_phys_scorer_autoregressive(
                    m, b, protein_poly=protein_poly, rna_poly=rna_poly,
                    protein_full_atoms=protein_full_atoms, rna_full_atoms=rna_full_atoms,
                    allow_partner_full_atoms=allow_full, temperature=temperature,
                )
        elif arch == "deep_phys_bilateral_v31":
            dummy_lib = ConformerLibraryV2(
                sd["lib_p_coords"], sd["lib_p_mask"], sd["lib_p_props"],
                sd["lib_r_coords"], sd["lib_r_mask"], sd["lib_r_props"],
            )
            model = DeepPhysV31Adapter(dummy_lib).to(device)

            def gen_fn(m, b, *, protein_poly, rna_poly, temperature=0.0, **unused):
                return generate_env_adapter1_autoregressive(
                    m, b, protein_poly=protein_poly, rna_poly=rna_poly, temperature=temperature
                )
        elif arch == "deep_phys_bilateral_v3":
            dummy_lib = ConformerLibraryV2(
                sd["lib_p_coords"], sd["lib_p_mask"], sd["lib_p_props"],
                sd["lib_r_coords"], sd["lib_r_mask"], sd["lib_r_props"],
            )
            model = DeepPhysV3Adapter(dummy_lib).to(device)
            is_v3_safe_only = True

            def gen_fn(m, b, *, protein_poly, rna_poly, temperature=0.0, **unused):
                return generate_env_adapter_autoregressive(
                    m, b, protein_poly=protein_poly, rna_poly=rna_poly, temperature=temperature
                )
        elif arch == "deep_phys_bilateral_v2":
            dummy_lib = ConformerLibraryV2(
                sd["lib_p_coords"], sd["lib_p_mask"], sd["lib_p_props"],
                sd["lib_r_coords"], sd["lib_r_mask"], sd["lib_r_props"],
            )
            kw = ckpt.get("model_kwargs", {})
            model = DeepPhysV2Adapter(
                dummy_lib,
                use_env_shift=bool(ckpt.get("use_env_shift", True)),
                use_phys_head=bool(ckpt.get("use_phys_head", True)),
                **kw,
            ).to(device)
            gen_fn = generate_deep_phys_v2_autoregressive
        else:
            dummy_lib = ConformerLibrary(
                sd["lib_p_coords"], sd["lib_p_mask"], sd["lib_p_props"],
                sd["lib_r_coords"], sd["lib_r_mask"], sd["lib_r_props"],
            )
            model = DeepPhysBilateralAdapter(
                dummy_lib,
                use_env_shift=bool(ckpt.get("use_env_shift", True)),
                use_phys_head=bool(ckpt.get("use_phys_head", True)),
            ).to(device)
            gen_fn = generate_deep_phys_autoregressive
        model.load_state_dict(sd)
        model.eval()

        if args.split == "train_held":
            comps = list(by_train_comp)
            np.random.default_rng(20261125).shuffle(comps)
            held_comps = comps[209:249]
            eval_rows = [train_rows[sorted(by_train_comp[c])[0]] for c in held_comps]
        elif args.split == "val":
            eval_rows = _load_jsonl(root / "baselines/common/val.jsonl")
        elif args.split == "test":
            if not args.unlock_test_final:
                raise ValueError(
                    "Test split is locked: pass --unlock-test-final ONLY for the single "
                    "final evaluation of the frozen champion checkpoint"
                )
            eval_rows = _load_jsonl(root / "baselines/common/test.jsonl")
        else:
            raise ValueError("unknown split")
        source_ids = [r["complex_id"] for r in eval_rows]
        eval_rows = eval_rows[args.shard_id :: args.num_shards]

        mask_modes = [m.strip() for m in args.mask_modes.split(",") if m.strip()]
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        if args.decode_set == "primary":
            task_specs = (
                ("protein_only", "known_partner", "protein_first"),
                ("rna_only", "known_partner", "rna_first"),
                ("joint", "partial_partner", "joint_random"),
            )
        else:
            task_specs = (
                ("protein_only", "known_partner", "protein_first"),
                ("rna_only", "known_partner", "rna_first"),
                ("joint", "partial_partner", "joint_random"),
                ("joint", "partial_partner", "alternating"),
                ("joint", "partial_partner", "rna_first"),
            )

        records_out = []
        skipped = 0
        for c_idx, row in enumerate(eval_rows, 1):
            cid = row["complex_id"]
            base_cache: dict = {}
            for seed in seeds:
                for mask_mode in mask_modes:
                    for task_type, partner_cond, decode_pol in task_specs:
                        plan_seed = stable_seed("deep-phys-eval", seed, cid, task_type, mask_mode, decode_pol)
                        try:
                            batch = _prepare(
                                row, task_type, mask_mode, partner_cond, decode_pol,
                                plan_seed, config, pp, rp, device, modules, base_cache=base_cache
                            )
                        except UndefinedEvaluationTask:
                            skipped += 1
                            continue
                        pay = base_cache["payload"]
                        p_im, r_im = base_cache["interface_masks"]
                        p_im = p_im.reshape(-1).to(device)
                        r_im = r_im.reshape(-1).to(device)
                        if "r_base_readout_4A" not in base_cache:
                            p_pts_l = [torch.as_tensor(res["xyz"], dtype=torch.float32).reshape(-1, 3) for res in pay["atoms"]["protein"] if len(res["xyz"]) > 0]
                            p_xyz_all = torch.cat(p_pts_l, 0) if p_pts_l else torch.zeros((0, 3))
                            rb_mask = torch.zeros(len(pay["atoms"]["rna"]), dtype=torch.bool)
                            if len(p_xyz_all) > 0:
                                for r_j, r_res in enumerate(pay["atoms"]["rna"]):
                                    r_xyz = torch.as_tensor(r_res["xyz"], dtype=torch.float32).reshape(-1, 3)
                                    b_idx = [k for k, nm in enumerate(r_res["names"]) if nm not in RNA_SAFE_NAMES and nm != "OP3"]
                                    if b_idx and float(torch.cdist(r_xyz[b_idx], p_xyz_all).min()) <= 4.0:
                                        rb_mask[r_j] = True
                            base_cache["r_base_readout_4A"] = rb_mask
                        r_br4 = base_cache["r_base_readout_4A"].to(device)
                        p_poly = pay["sample"]["protein"]
                        r_poly = pay["sample"]["rna"]

                        prior_res = generate_autoregressive(DirectPrior(), batch, temperature=0.0)
                        if args.two_pass_joint and task_type == "joint":
                            p_after_seq, r_after_seq = _run_two_pass_joint(model, gen_fn, batch, p_poly, r_poly)
                        else:
                            adapt_res = gen_fn(
                                model, batch,
                                protein_poly=p_poly, rna_poly=r_poly,
                                protein_full_atoms=pay["atoms"]["protein"],
                                rna_full_atoms=pay["atoms"]["rna"],
                                temperature=0.0,
                            )
                            p_after_seq, r_after_seq = adapt_res.protein_sequence, adapt_res.rna_sequence

                        for side, bef_seq, aft_seq, imask in (
                            ("protein", prior_res.protein_sequence, p_after_seq, p_im),
                            ("rna", prior_res.rna_sequence, r_after_seq, r_im),
                        ):
                            design = batch[f"{side}_design"].bool()
                            if not design.any():
                                continue
                            truth = batch[f"{side}_target"]
                            b_ok = bef_seq == truth
                            a_ok = aft_seq == truth
                            d_if = design & imask
                            d_br = (design & r_br4) if side == "rna" else (design & imask)
                            records_out.append({
                                "complex_id": cid,
                                "component": comp_map.get(cid, cid),
                                "seed": seed,
                                "mask_mode": mask_mode,
                                "task": task_type,
                                "decode_policy": decode_pol,
                                "side": side,
                                "n_design": int(design.sum()),
                                "global_before_acc": float(b_ok[design].float().mean()),
                                "global_after_acc": float(a_ok[design].float().mean()),
                                "global_delta_pp": 100.0 * float(a_ok[design].float().mean() - b_ok[design].float().mean()),
                                "global_repairs": int((~b_ok[design] & a_ok[design]).sum()),
                                "global_regressions": int((b_ok[design] & ~a_ok[design]).sum()),
                                "has_iface5A": bool(d_if.any()),
                                "n_iface5A": int(d_if.sum()),
                                "iface5A_before_acc": float(b_ok[d_if].float().mean()) if d_if.any() else 0.0,
                                "iface5A_after_acc": float(a_ok[d_if].float().mean()) if d_if.any() else 0.0,
                                "iface5A_delta_pp": (
                                    100.0 * float(a_ok[d_if].float().mean() - b_ok[d_if].float().mean())
                                    if d_if.any() else 0.0
                                ),
                                "iface5A_repairs": int((~b_ok[d_if] & a_ok[d_if]).sum()) if d_if.any() else 0,
                                "iface5A_regressions": int((b_ok[d_if] & ~a_ok[d_if]).sum()) if d_if.any() else 0,
                                "has_base_readout4A": bool(d_br.any()),
                                "n_base_readout4A": int(d_br.sum()),
                                "base_readout4A_before_acc": float(b_ok[d_br].float().mean()) if d_br.any() else 0.0,
                                "base_readout4A_after_acc": float(a_ok[d_br].float().mean()) if d_br.any() else 0.0,
                                "base_readout4A_delta_pp": (
                                    100.0 * float(a_ok[d_br].float().mean() - b_ok[d_br].float().mean())
                                    if d_br.any() else 0.0
                                ),
                                "base_readout4A_repairs": int((~b_ok[d_br] & a_ok[d_br]).sum()) if d_br.any() else 0,
                                "base_readout4A_regressions": int((b_ok[d_br] & ~a_ok[d_br]).sum()) if d_br.any() else 0,
                            })
            if c_idx % 10 == 0 or c_idx == len(eval_rows):
                print(json.dumps({"shard": args.shard_id, "eval_done": c_idx, "total": len(eval_rows), "elapsed_sec": round(time.time() - t0, 1)}), flush=True)

    grouped = defaultdict(list)
    for r in records_out:
        cond = f"{r['mask_mode']}|{r['task']}|{r['decode_policy']}/{r['side']}"
        grouped[cond].append(r)

    summary = {}
    for cond, rlist in sorted(grouped.items()):
        by_cid_g = defaultdict(list)
        by_cid_i = defaultdict(list)
        by_cid_br = defaultdict(list)
        for r in rlist:
            by_cid_g[r["complex_id"]].append(r["global_delta_pp"])
            if r["has_iface5A"]:
                by_cid_i[r["complex_id"]].append(r["iface5A_delta_pp"])
            if r.get("has_base_readout4A", False):
                by_cid_br[r["complex_id"]].append(r["base_readout4A_delta_pp"])
        g_mean, g_ci, n_comp = _cluster_bootstrap_ci({k: float(np.mean(v)) for k, v in by_cid_g.items()}, comp_map)
        i_mean, i_ci, n_icomp = _cluster_bootstrap_ci({k: float(np.mean(v)) for k, v in by_cid_i.items()}, comp_map)
        br_mean, br_ci, n_brcomp = _cluster_bootstrap_ci({k: float(np.mean(v)) for k, v in by_cid_br.items()}, comp_map) if by_cid_br else (0.0, [0.0, 0.0], 0)
        def _acc_macro(key: str, subset: str | None = None) -> float:
            by_complex = defaultdict(list)
            for r in rlist:
                if subset == "iface" and not r.get("has_iface5A"):
                    continue
                if subset == "br" and not r.get("has_base_readout4A", False):
                    continue
                value = r.get(key)
                if value is not None:
                    by_complex[r["complex_id"]].append(float(value))
            per_complex = [np.mean(values) for values in by_complex.values()]
            return round(100.0 * float(np.mean(per_complex)), 3) if per_complex else 0.0

        summary[cond] = {
            "clusters": n_comp,
            "global_macro_pp": round(g_mean, 3),
            "global_ci95": [round(x, 3) for x in g_ci],
            "global_rep_reg": f"{sum(r['global_repairs'] for r in rlist)}/{sum(r['global_regressions'] for r in rlist)}",
            "global_before_acc_macro": _acc_macro("global_before_acc"),
            "global_after_acc_macro": _acc_macro("global_after_acc"),
            "n_design_total": sum(r.get("n_design", 0) for r in rlist),
            "iface5A_clusters": n_icomp,
            "iface5A_macro_pp": round(i_mean, 3),
            "iface5A_ci95": [round(x, 3) for x in i_ci],
            "iface5A_rep_reg": f"{sum(r['iface5A_repairs'] for r in rlist)}/{sum(r['iface5A_regressions'] for r in rlist)}",
            "iface5A_before_acc_macro": _acc_macro("iface5A_before_acc", "iface"),
            "iface5A_after_acc_macro": _acc_macro("iface5A_after_acc", "iface"),
            "n_iface5A_total": sum(r.get("n_iface5A", 0) for r in rlist),
            "base_readout4A_clusters": n_brcomp,
            "base_readout4A_macro_pp": round(br_mean, 3),
            "base_readout4A_ci95": [round(x, 3) for x in br_ci],
            "base_readout4A_rep_reg": f"{sum(r.get('base_readout4A_repairs', 0) for r in rlist)}/{sum(r.get('base_readout4A_regressions', 0) for r in rlist)}",
            "base_readout4A_before_acc_macro": _acc_macro("base_readout4A_before_acc", "br"),
            "base_readout4A_after_acc_macro": _acc_macro("base_readout4A_after_acc", "br"),
            "n_base_readout4A_total": sum(r.get("n_base_readout4A", 0) for r in rlist),
        }

    out_file = root / args.output
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps({
        "split": args.split,
        "checkpoint": args.checkpoint,
        "atom_policy": args.atom_policy,
        "two_pass_joint": args.two_pass_joint,
        "mask_modes": mask_modes,
        "seeds": seeds,
        "decode_set": args.decode_set,
        "shard": None if args.merge_inputs else {"index": args.shard_id, "count": args.num_shards, "source_ids": source_ids},
        "skipped_undefined": skipped,
        "elapsed_sec": round(time.time() - t0, 2),
        "test_accessed": bool(args.split == "test"),
        "summary": summary,
        "records": records_out,
    }, indent=2))
    print(json.dumps({"DONE": str(out_file), "summary": summary}, indent=2), flush=True)


if __name__ == "__main__":
    main()
