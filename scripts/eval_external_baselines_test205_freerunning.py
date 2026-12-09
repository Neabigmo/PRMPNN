"""Multi-task same-protocol FREE-RUNNING evaluation of external MPNN baselines on Test-205.

Evaluates on the EXACT same Test-205 split (73 clusters), EXACT same task masks
(``interface_region`` 3-seed extended decode set + ``global`` primary decode set),
EXACT same deterministic decode orders (``stable_seed("deep-phys-eval", ...)``),
and EXACT same greedy free-running autoregressive generation (``T=0``) as
``FINAL_TEST_REPORT.json``:

1. ``na_mpnn_retrained_same_data`` (2.29M params, trained from scratch on
   ``baselines/common/train.jsonl`` 1,641 complexes; 100% Tier-A ``safe_only``
   4 protein + 12 RNA backbone atoms; evaluates BOTH Protein and RNA across ALL
   12 conditions).
2. ``ligandmpnn_retrained_same_data_tierB`` (2.62M params, trained from scratch
   on ``baselines/common/train.jsonl`` 1,641 complexes; full non-protein RNA
   heavy-atom context ``Y``; evaluates Protein tasks).
3. ``ligandmpnn_retrained_same_data_tierA_safe`` (same retrained checkpoint,
   strict Tier-A ``safe_only`` context where ``Y`` contains ONLY the 12
   identity-neutral RNA sugar-phosphate backbone atoms).
4. Optional clearly-labeled Full-PDB Pretrained references
   (``na_mpnn_official_pretrained_ref`` and ``ligandmpnn_official_pretrained_ref``,
   explicitly flagged ``pdb_overlap_uncontrolled=True``).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
import yaml


def _mcnemar_p(b: float, c: float) -> float:
    n = b + c
    if n <= 0:
        return 1.0
    z = max(abs(b - c) - 1.0, 0.0) / math.sqrt(n)
    return math.erfc(z / math.sqrt(2.0))


@torch.no_grad()
def _na_mpnn_freerunning_greedy(
    model,
    feature: dict,
    p_len: int,
    r_len: int,
    p_design: torch.Tensor,
    r_design: torch.Tensor,
    p_rank: torch.Tensor,
    r_rank: torch.Tensor,
    bench_to_na: torch.Tensor,
    na_to_bench: torch.Tensor,
    rna_na_cols: torch.Tensor,
    mask_partner: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact step-by-step causal free-running greedy rollout for NA-MPNN."""
    from na_model_utils import cat_neighbors_nodes, gather_nodes

    device = feature["S"].device
    S_true = feature["S"].clone()
    if mask_partner is not None and mask_partner.any():
        S_true[0, mask_partner] = model.mask_token

    full_mask = feature["mask"].float()  # [1, L]
    B, L = S_true.shape
    assert B == 1 and L == p_len + r_len

    V, E, E_idx = model.features(feature)
    h_V = model.W_v(V)
    h_E = model.W_e(E)
    mask_attend_enc = gather_nodes(full_mask.unsqueeze(-1), E_idx).squeeze(-1)
    mask_attend_enc = full_mask.unsqueeze(-1) * mask_attend_enc
    for layer in model.encoder_layers:
        h_V, h_E = layer(h_V, h_E, E_idx, full_mask, mask_attend_enc)

    design_all = torch.cat([p_design.bool().to(device), r_design.bool().to(device)])
    ranks_all = torch.cat([p_rank.long().to(device), r_rank.long().to(device)])

    # Fixed context residues decode first (order_value=0, stable order), followed by
    # designed residues in exact combined rank order (1 .. N_design).
    order_value = torch.where(
        design_all,
        ranks_all.float() + 1.0,
        torch.zeros_like(ranks_all, dtype=torch.float32),
    )[None, :]  # [1, L]
    decoding_order = torch.argsort(order_value, dim=-1, stable=True)  # [1, L]

    perm = torch.nn.functional.one_hot(decoding_order, num_classes=L).float()
    order_mask_bw = torch.einsum(
        "ij,biq,bjp->bqp",
        1.0 - torch.triu(torch.ones((L, L), device=device)),
        perm,
        perm,
    )
    mask_attend = torch.gather(order_mask_bw, 2, E_idx).unsqueeze(-1)
    mask_1d = full_mask.view(1, L, 1, 1)
    mask_bw = mask_1d * mask_attend
    mask_fw = mask_1d * (1.0 - mask_attend)

    h_S = torch.zeros_like(h_V)
    S = torch.full((1, L), int(model.mask_token), dtype=torch.long, device=device)
    h_V_stack = [h_V] + [torch.zeros_like(h_V) for _ in range(len(model.decoder_layers))]

    h_EX_enc = cat_neighbors_nodes(torch.zeros_like(h_S), h_E, E_idx)
    h_EXV_enc_fw = mask_fw * cat_neighbors_nodes(h_V, h_EX_enc, E_idx)

    p_cols = bench_to_na[:20].to(device)
    n_fixed = int((~design_all).sum().item())

    # Vectorized exact prefix pass for all fixed (~design) context residues simultaneously!
    if n_fixed > 0:
        fix_idx = decoding_order[0, :n_fixed]  # [n_fixed]
        S[0, fix_idx] = S_true[0, fix_idx]
        h_S[:, fix_idx, :] = model.W_s(S_true[:, fix_idx])
        E_idx_f = E_idx[:, fix_idx, :]
        h_E_f = h_E[:, fix_idx, :, :]
        h_ES_f = cat_neighbors_nodes(h_S, h_E_f, E_idx_f)
        h_EXV_enc_f = h_EXV_enc_fw[:, fix_idx, :, :]
        mask_bw_f = mask_bw[:, fix_idx, :, :]
        mask_f = full_mask[:, fix_idx]
        for l_idx, layer in enumerate(model.decoder_layers):
            h_ESV_dec_f = cat_neighbors_nodes(h_V_stack[l_idx], h_ES_f, E_idx_f)
            h_V_f = h_V_stack[l_idx][:, fix_idx, :]
            h_ESV_f = mask_bw_f * h_ESV_dec_f + h_EXV_enc_f
            h_V_stack[l_idx + 1][:, fix_idx, :] = layer(h_V_f, h_ESV_f, mask_V=mask_f)

    # Stepwise free-running rollout ONLY over designed positions (n_fixed .. L-1)!
    for t_step in range(n_fixed, L):
        pos = int(decoding_order[0, t_step].item())
        mask_t = full_mask[:, pos]  # [1]

        E_idx_t = E_idx[:, pos : pos + 1, :]
        h_E_t = h_E[:, pos : pos + 1, :, :]
        h_ES_t = cat_neighbors_nodes(h_S, h_E_t, E_idx_t)
        h_EXV_enc_t = h_EXV_enc_fw[:, pos : pos + 1, :, :]
        mask_bw_t = mask_bw[:, pos : pos + 1, :, :]

        for l_idx, layer in enumerate(model.decoder_layers):
            h_ESV_dec_t = cat_neighbors_nodes(h_V_stack[l_idx], h_ES_t, E_idx_t)
            h_V_t = h_V_stack[l_idx][:, pos : pos + 1, :]
            h_ESV_t = mask_bw_t * h_ESV_dec_t + h_EXV_enc_t
            out_t = layer(h_V_t, h_ESV_t, mask_V=mask_t)
            h_V_stack[l_idx + 1][:, pos : pos + 1, :] = out_t

        logits_t = model.W_out(h_V_stack[-1][:, pos, :])[0]  # [33]
        if pos < p_len:
            sub_lg = logits_t.index_select(0, p_cols)  # [20] in benchmark order
            pred_bench = int(sub_lg.argmax().item())
            s_tok = int(p_cols[pred_bench].item())
        else:
            sub_lg = logits_t.index_select(0, rna_na_cols)  # [4] in A,C,G,U order
            pred_rna = int(sub_lg.argmax().item())
            s_tok = int(rna_na_cols[pred_rna].item())

        S[0, pos] = s_tok
        s_tok_t = torch.tensor([s_tok], dtype=torch.long, device=device)
        h_S[:, pos, :] = model.W_s(s_tok_t)

    pred_p_na = S[0, :p_len]
    pred_r_na = S[0, p_len:]
    pred_p_bench = na_to_bench.to(device)[pred_p_na].clamp(0, 19)
    # rna_na_cols = [21, 22, 23, 24] -> 0, 1, 2, 3
    pred_r_bench = (pred_r_na - int(rna_na_cols[0].item())).clamp(0, 3)
    return pred_p_bench, pred_r_bench


@torch.no_grad()
def _ligandmpnn_freerunning_greedy(
    model,
    features: dict,
    p_design: torch.Tensor,
    p_rank: torch.Tensor,
    cat_neighbors_nodes_fn,
) -> torch.Tensor:
    """Exact step-by-step causal free-running greedy rollout (T=0) for LigandMPNN."""
    cat_neighbors_nodes = cat_neighbors_nodes_fn

    S_true = features["S"].long()  # [1, L]
    mask = features["mask"].float()  # [1, L]
    B, L = S_true.shape
    device = S_true.device
    des = p_design.bool().to(device)
    rk = p_rank.long().to(device)

    h_V, h_E, E_idx = model.encode(features)

    order_val = torch.where(
        des,
        rk.float() + 1.0,
        torch.zeros_like(rk, dtype=torch.float32),
    )[None, :]
    decoding_order = torch.argsort(order_val, dim=-1, stable=True)  # [1, L]

    perm = torch.nn.functional.one_hot(decoding_order, num_classes=L).float()
    order_mask_bw = torch.einsum(
        "ij,biq,bjp->bqp",
        1.0 - torch.triu(torch.ones((L, L), device=device)),
        perm,
        perm,
    )
    mask_attend = torch.gather(order_mask_bw, 2, E_idx).unsqueeze(-1)
    mask_1d = mask.view(1, L, 1, 1)
    mask_bw = mask_1d * mask_attend
    mask_fw = mask_1d * (1.0 - mask_attend)

    h_S = torch.zeros_like(h_V)
    S = torch.full((1, L), 20, dtype=torch.long, device=device)
    h_V_stack = [h_V] + [torch.zeros_like(h_V) for _ in range(len(model.decoder_layers))]

    h_EX_enc = cat_neighbors_nodes(torch.zeros_like(h_S), h_E, E_idx)
    h_EXV_enc_fw = mask_fw * cat_neighbors_nodes(h_V, h_EX_enc, E_idx)

    n_fixed = int((~des).sum().item())
    if n_fixed > 0:
        fix_idx = decoding_order[0, :n_fixed]
        S[0, fix_idx] = S_true[0, fix_idx]
        h_S[:, fix_idx, :] = model.W_s(S_true[:, fix_idx])
        E_idx_f = E_idx[:, fix_idx, :]
        h_E_f = h_E[:, fix_idx, :, :]
        h_ES_f = cat_neighbors_nodes(h_S, h_E_f, E_idx_f)
        h_EXV_enc_f = h_EXV_enc_fw[:, fix_idx, :, :]
        mask_bw_f = mask_bw[:, fix_idx, :, :]
        mask_f = mask[:, fix_idx]
        for l_idx, layer in enumerate(model.decoder_layers):
            h_ESV_dec_f = cat_neighbors_nodes(h_V_stack[l_idx], h_ES_f, E_idx_f)
            h_V_f = h_V_stack[l_idx][:, fix_idx, :]
            h_ESV_f = mask_bw_f * h_ESV_dec_f + h_EXV_enc_f
            h_V_stack[l_idx + 1][:, fix_idx, :] = layer(h_V_f, h_ESV_f, mask_V=mask_f)

    for t_step in range(n_fixed, L):
        pos = int(decoding_order[0, t_step].item())
        mask_t = mask[:, pos]

        E_idx_t = E_idx[:, pos : pos + 1, :]
        h_E_t = h_E[:, pos : pos + 1, :, :]
        h_ES_t = cat_neighbors_nodes(h_S, h_E_t, E_idx_t)
        h_EXV_enc_t = h_EXV_enc_fw[:, pos : pos + 1, :, :]
        mask_bw_t = mask_bw[:, pos : pos + 1, :, :]

        for l_idx, layer in enumerate(model.decoder_layers):
            h_ESV_dec_t = cat_neighbors_nodes(h_V_stack[l_idx], h_ES_t, E_idx_t)
            h_V_t = h_V_stack[l_idx][:, pos : pos + 1, :]
            h_ESV_t = mask_bw_t * h_ESV_dec_t + h_EXV_enc_t
            h_V_stack[l_idx + 1][:, pos : pos + 1, :] = layer(h_V_t, h_ESV_t, mask_V=mask_t)

        logits_t = model.W_out(h_V_stack[-1][:, pos, :])[0, :20]  # omit X(20)
        s_tok = int(logits_t.argmax().item())

        S[0, pos] = s_tok
        s_tok_t = torch.tensor([s_tok], dtype=torch.long, device=device)
        h_S[:, pos, :] = model.W_s(s_tok_t)

    return S[0].clamp(0, 19)


def _build_safe_rna_ligand_context(pay: dict, element_list: list[str], device: torch.device, RNA_SAFE_NAMES: set[str]):
    """Construct strict Tier-A safe_only RNA sugar-phosphate context (Y, Y_t, Y_m) for LigandMPNN."""
    el_map = {sym.upper(): idx + 1 for idx, sym in enumerate(element_list)}
    pts, els = [], []
    for r_res in pay["atoms"]["rna"]:
        xyz = np.asarray(r_res["xyz"], dtype=np.float32).reshape(-1, 3)
        for k, nm in enumerate(r_res["names"]):
            if nm in RNA_SAFE_NAMES:
                # first char of P, OP1, OP2, O5', C5', ... is exact element symbol (P, O, C)!
                el_sym = nm[0].upper()
                el_id = el_map.get(el_sym, 0)
                if el_id > 1:
                    pts.append(xyz[k])
                    els.append(el_id)
    if not pts:
        y = torch.zeros((1, 3), dtype=torch.float32, device=device)
        y_t = torch.zeros((1,), dtype=torch.int32, device=device)
        y_m = torch.zeros((1,), dtype=torch.int32, device=device)
    else:
        y = torch.as_tensor(np.stack(pts, axis=0), dtype=torch.float32, device=device)
        y_t = torch.as_tensor(els, dtype=torch.int32, device=device)
        y_m = torch.ones((len(pts),), dtype=torch.int32, device=device)
    return y, y_t, y_m


def _summarize_model_records(records_out: list[dict], comp_map: dict[str, str], _cluster_bootstrap_ci) -> dict:
    grouped = defaultdict(list)
    for r in records_out:
        cond = f"{r['mask_mode']}|{r['task']}|{r['decode_policy']}/{r['side']}"
        grouped[cond].append(r)

    summary = {}
    for cond, rlist in sorted(grouped.items()):
        by_cid_g, by_cid_i, by_cid_br = defaultdict(list), defaultdict(list), defaultdict(list)
        by_cid_abs_i, by_cid_abs_g, by_cid_abs_br = defaultdict(list), defaultdict(list), defaultdict(list)
        by_cid_pr_i, by_cid_pr_g, by_cid_pr_br = defaultdict(list), defaultdict(list), defaultdict(list)
        for r in rlist:
            by_cid_g[r["complex_id"]].append(r["global_delta_pp"])
            by_cid_abs_g[r["complex_id"]].append(100.0 * r["global_after_acc"])
            by_cid_pr_g[r["complex_id"]].append(100.0 * r["global_before_acc"])
            if r["has_iface5A"]:
                by_cid_i[r["complex_id"]].append(r["iface5A_delta_pp"])
                by_cid_abs_i[r["complex_id"]].append(100.0 * r["iface5A_after_acc"])
                by_cid_pr_i[r["complex_id"]].append(100.0 * r["iface5A_before_acc"])
            if r.get("has_base_readout4A", False):
                by_cid_br[r["complex_id"]].append(r["base_readout4A_delta_pp"])
                by_cid_abs_br[r["complex_id"]].append(100.0 * r["base_readout4A_after_acc"])
                by_cid_pr_br[r["complex_id"]].append(100.0 * r["base_readout4A_before_acc"])

        g_mean, g_ci, n_comp = _cluster_bootstrap_ci({k: float(np.mean(v)) for k, v in by_cid_g.items()}, comp_map)
        i_mean, i_ci, n_icomp = _cluster_bootstrap_ci({k: float(np.mean(v)) for k, v in by_cid_i.items()}, comp_map)
        br_mean, br_ci, n_brcomp = (
            _cluster_bootstrap_ci({k: float(np.mean(v)) for k, v in by_cid_br.items()}, comp_map)
            if by_cid_br else (0.0, [0.0, 0.0], 0)
        )
        abs_i_mean, abs_i_ci, _ = _cluster_bootstrap_ci({k: float(np.mean(v)) for k, v in by_cid_abs_i.items()}, comp_map)
        abs_g_mean, abs_g_ci, _ = _cluster_bootstrap_ci({k: float(np.mean(v)) for k, v in by_cid_abs_g.items()}, comp_map)
        abs_br_mean, abs_br_ci, _ = (
            _cluster_bootstrap_ci({k: float(np.mean(v)) for k, v in by_cid_abs_br.items()}, comp_map)
            if by_cid_abs_br else (0.0, [0.0, 0.0], 0)
        )
        pr_i_mean = float(np.mean([np.mean(v) for v in by_cid_pr_i.values()])) if by_cid_pr_i else 0.0
        pr_g_mean = float(np.mean([np.mean(v) for v in by_cid_pr_g.values()])) if by_cid_pr_g else 0.0
        pr_br_mean = float(np.mean([np.mean(v) for v in by_cid_pr_br.values()])) if by_cid_pr_br else 0.0

        s1_rep = sum(r["iface5A_repairs"] for r in rlist if r["seed"] == 20261190)
        s1_reg = sum(r["iface5A_regressions"] for r in rlist if r["seed"] == 20261190)

        summary[cond] = {
            "clusters": n_comp,
            "global_prior_acc_macro": round(pr_g_mean, 3),
            "global_model_acc_macro": round(abs_g_mean, 3),
            "global_model_acc_ci95": [round(x, 3) for x in abs_g_ci],
            "global_delta_vs_prior_pp": round(g_mean, 3),
            "global_delta_ci95": [round(x, 3) for x in g_ci],
            "global_rep_reg": f"{sum(r['global_repairs'] for r in rlist)}/{sum(r['global_regressions'] for r in rlist)}",
            "iface5A_clusters": n_icomp,
            "iface5A_prior_acc_macro": round(pr_i_mean, 3),
            "iface5A_model_acc_macro": round(abs_i_mean, 3),
            "iface5A_model_acc_ci95": [round(x, 3) for x in abs_i_ci],
            "iface5A_delta_vs_prior_pp": round(i_mean, 3),
            "iface5A_delta_ci95": [round(x, 3) for x in i_ci],
            "iface5A_rep_reg": f"{sum(r['iface5A_repairs'] for r in rlist)}/{sum(r['iface5A_regressions'] for r in rlist)}",
            "iface5A_mcnemar_p_seed1": round(_mcnemar_p(s1_rep, s1_reg), 6),
            "base_readout4A_clusters": n_brcomp,
            "base_readout4A_prior_acc_macro": round(pr_br_mean, 3),
            "base_readout4A_model_acc_macro": round(abs_br_mean, 3),
            "base_readout4A_model_acc_ci95": [round(x, 3) for x in abs_br_ci],
            "base_readout4A_delta_vs_prior_pp": round(br_mean, 3),
            "base_readout4A_delta_ci95": [round(x, 3) for x in br_ci],
            "base_readout4A_rep_reg": f"{sum(r['base_readout4A_repairs'] for r in rlist)}/{sum(r['base_readout4A_regressions'] for r in rlist)}",
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--count", type=int, default=0)
    parser.add_argument("--na-ckpt", default="baselines/na_mpnn/run_seed0/best.pt")
    parser.add_argument("--lig-ckpt", default="baselines/ligandmpnn/run_seed0/best.pt")
    parser.add_argument(
        "--na-official-ckpt",
        default="/root/autodl-tmp/na_mpnn_prif2k_20261020/package_staging_20251025_positive/inputs/official/NA-MPNN_design_model_s_19137.pt",
    )
    parser.add_argument(
        "--lig-official-ckpt",
        default="/root/autodl-tmp/prif_external_baselines_20261022/package/staging_final/LigandMPNN/model_params/ligandmpnn_v_32_010_25.pt",
    )
    parser.add_argument("--include-official-pretrained", action="store_true")
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--merge-inputs", default="")
    parser.add_argument("--output", default="artifacts/eval/final_test/external_baselines_test205_freerunning.json")
    args = parser.parse_args()

    t0 = time.time()
    import importlib.util

    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [
        str(root / "scripts"),
        str(root),
    ]

    from eval_deep_phys_modes import _cluster_bootstrap_ci

    comp_map: dict[str, str] = {}
    with (root / "data/split/component_manifest.csv").open(newline="") as h:
        for r in csv.DictReader(h):
            comp_map[r["complex_id"]] = r["component_id"]

    if args.merge_inputs:
        merged_records: dict[str, list[dict]] = defaultdict(list)
        total_n = 0
        total_skip = 0
        meta_ref = {}
        for p_str in [x.strip() for x in args.merge_inputs.split(",") if x.strip()]:
            part = json.loads((root / p_str).read_text())
            total_n += int(part.get("n_complexes", 0))
            total_skip += int(part.get("skipped_undefined", 0))
            meta_ref = part.get("models_metadata", meta_ref)
            for mk, rlist in part["raw_records"].items():
                merged_records[mk].extend(rlist)
        summaries = {
            mk: _summarize_model_records(recs, comp_map, _cluster_bootstrap_ci)
            for mk, recs in sorted(merged_records.items())
        }
        out_path = root / args.output
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({
            "split": args.split,
            "n_complexes": total_n,
            "skipped_undefined": total_skip,
            "test_accessed": args.split == "test",
            "protocol": "Exact free-running greedy autoregressive (T=0) matching FINAL_TEST_REPORT.json",
            "models_metadata": meta_ref,
            "summaries": summaries,
        }, indent=2))
        print(json.dumps({"MERGED_EXTERNAL_BASELINES": str(out_path), "n_complexes": total_n, "models": list(summaries.keys())}, indent=2), flush=True)
        return
    from train_prmpnn import _install_pri_root, _load_jsonl, _prepare
    from canonical_structure import apply_canonical_protein_mapping, build_canonical_protein_mapping
    from ligand_parser import parse_ligand_structure

    from prmpnn_benchmark.audit import interface_contact_pairs_from_payload, interface_masks_from_payload
    from prmpnn_benchmark.data import backbone_from_payload, load_payload
    from prmpnn_benchmark.geometry import build_safe_graph
    from prmpnn_benchmark.inference import generate_autoregressive
    from prmpnn_benchmark.physical_field import RNA_SAFE_NAMES
    from prmpnn_benchmark.prior import FrozenMPNNWrapper
    from prmpnn_benchmark.tasks import (
        UndefinedEvaluationTask,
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

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    # Load frozen priors FIRST before adding third_party/NA-MPNN or LigandMPNN to sys.path!
    pp, rp = priors.load(str(device))

    for mod_clash in ("na_data_utils", "na_model_utils", "cifutils", "pdbutils", "obutils", "geometry"):
        sys.modules.pop(mod_clash, None)
    sys.path.insert(0, str(root / "third_party/NA-MPNN"))
    import cifutils, na_data_utils, na_model_utils, pdbutils
    na_data_utils.cifutils, na_data_utils.pdbutils = cifutils, pdbutils
    from train_na_mpnn import CanonicalDataset, _BENCH_TO_NA, _NA_TO_BENCH

    def _load_file_module(mod_name: str, file_path: Path):
        spec = importlib.util.spec_from_file_location(mod_name, file_path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        return mod

    sys.path.insert(0, str(root / "third_party/LigandMPNN"))
    lig_du = _load_file_module("_lig_data_utils", root / "third_party/LigandMPNN/data_utils.py")
    lig_mu = _load_file_module("_lig_model_utils", root / "third_party/LigandMPNN/model_utils.py")
    element_list = lig_du.element_list
    lig_featurize = lig_du.featurize
    lig_parse_PDB = lig_du.parse_PDB
    LigandProteinMPNN = lig_mu.ProteinMPNN
    lig_cat_neighbors = lig_mu.cat_neighbors_nodes

    class DirectPrior:
        def __call__(self, **inputs):
            return {
                "protein_logits": inputs["protein_prior_logits"],
                "rna_logits": inputs["rna_prior_logits"],
            }

    comp_map: dict[str, str] = {}
    with (root / "data/split/component_manifest.csv").open(newline="") as h:
        for r in csv.DictReader(h):
            comp_map[r["complex_id"]] = r["component_id"]

    # 1. Load Same-Dataset Retrained NA-MPNN
    na_source = CanonicalDataset(na_data_utils)
    na_d = na_source.dataset

    def _load_na_model(ckpt_p: Path):
        ck = torch.load(ckpt_p, map_location=device, weights_only=False)
        m = na_model_utils.ProteinMPNN(
            node_features=128, edge_features=128, hidden_dim=128,
            num_encoder_layers=3, num_decoder_layers=3, k_neighbors=32,
            dropout=0.1, atom_dict=na_d.atom_dict, restype_to_int=na_d.restype_to_int,
            polytype_to_int=na_d.polytype_to_int, protein_augment_eps=0.0,
            dna_augment_eps=0.0, rna_augment_eps=0.0, decode_protein_first=0,
            na_ref_atom="C1'", include_pred_na_N=1, device=device,
            vocab=33, num_letters=33,
        ).to(device)
        m.load_state_dict(ck["model_state_dict"])
        m.eval()
        return m, ck

    def _load_lig_model(ckpt_p: Path):
        ck = torch.load(ckpt_p, map_location=device, weights_only=False)
        m = LigandProteinMPNN(
            node_features=128, edge_features=128, hidden_dim=128,
            num_encoder_layers=3, num_decoder_layers=3,
            k_neighbors=32, device=device, atom_context_num=16,
            model_type="ligand_mpnn",
        ).to(device)
        m.load_state_dict(ck["model_state_dict"])
        m.eval()
        return m, ck

    na_retrained, na_ret_ck = _load_na_model(root / args.na_ckpt)
    lig_retrained, lig_ret_ck = _load_lig_model(root / args.lig_ckpt)

    na_off = lig_off = None
    if args.include_official_pretrained:
        if Path(args.na_official_ckpt).exists():
            na_off, _ = _load_na_model(Path(args.na_official_ckpt))
        if Path(args.lig_official_ckpt).exists():
            lig_off, _ = _load_lig_model(Path(args.lig_official_ckpt))

    rna_na_cols = torch.tensor(
        [na_d.restype_to_int["A"], na_d.restype_to_int["C"],
         na_d.restype_to_int["G"], na_d.restype_to_int["U"]],
        dtype=torch.long, device=device,
    )

    eval_rows = _load_jsonl(root / f"baselines/common/{args.split}.jsonl")
    if args.count > 0:
        eval_rows = eval_rows[: args.count]
    eval_rows = eval_rows[args.shard_id :: args.num_shards]

    modules = {
        "load_payload": load_payload,
        "backbone_from_payload": backbone_from_payload,
        "make_design_masks": make_design_masks,
        "make_global_decode_ranks": make_global_decode_ranks,
        "make_hierarchical_decode_ranks": make_hierarchical_decode_ranks,
        "make_paired_hierarchical_decode_ranks": make_paired_hierarchical_decode_ranks,
        "build_safe_graph": build_safe_graph,
        "FrozenMPNNWrapper": FrozenMPNNWrapper,
        "interface_masks_from_payload": interface_masks_from_payload,
        "interface_contact_pairs_from_payload": interface_contact_pairs_from_payload,
        "graph_shells": graph_shells,
        "neighbor_adjacency": neighbor_adjacency,
        "UndefinedEvaluationTask": UndefinedEvaluationTask,
        "stable_seed": stable_seed,
    }

    # Exact same evaluation grid as FINAL_TEST_REPORT.json!
    mode_grid = [
        (
            "interface_region",
            [20261190, 20261191, 20261192],
            (
                ("protein_only", "known_partner", "protein_first"),
                ("rna_only", "known_partner", "rna_first"),
                ("joint", "partial_partner", "joint_random"),
                ("joint", "partial_partner", "alternating"),
                ("joint", "partial_partner", "rna_first"),
            ),
        ),
        (
            "global",
            [20261190],
            (
                ("protein_only", "known_partner", "protein_first"),
                ("rna_only", "known_partner", "rna_first"),
                ("joint", "partial_partner", "joint_random"),
            ),
        ),
    ]

    model_records: dict[str, list[dict]] = defaultdict(list)
    skipped = 0

    for c_idx, row in enumerate(eval_rows, 1):
        cid = row["complex_id"]
        base_cache: dict = {}

        # Pre-parse NA-MPNN & LigandMPNN canonical structures ONCE per complex!
        na_loaded = na_source.load(row)
        na_feat = na_model_utils.featurize(
            [na_loaded], na_d.polytype_to_int, na_d.restype_to_int, na_d.atom_dict, device
        )

        payload_raw = load_payload(row["payload_path"])
        lig_parsed_raw, lig_pinfo = parse_ligand_structure(
            lig_parse_PDB, row["structure_path"], payload_raw, device, element_list
        )
        lig_map = build_canonical_protein_mapping(payload_raw, lig_parsed_raw)
        pay_apply = (
            payload_raw
            if lig_pinfo["mode"] != "official_parse_PDB"
            or any(a.missing_source_residues for a in lig_map.assignments)
            else None
        )
        lig_parsed_full = apply_canonical_protein_mapping(lig_parsed_raw, lig_map, pay_apply)
        y_safe, yt_safe, ym_safe = _build_safe_rna_ligand_context(
            payload_raw, element_list, device, set(RNA_SAFE_NAMES)
        )
        lig_parsed_safe = dict(lig_parsed_full)
        lig_parsed_safe["Y"] = y_safe
        lig_parsed_safe["Y_t"] = yt_safe
        lig_parsed_safe["Y_m"] = ym_safe

        # Pre-featurize LigandMPNN once for full-RNA-atoms (Tier-B) and once for safe-RNA-atoms (Tier-A)!
        lig_parsed_full_c = dict(lig_parsed_full)
        lig_parsed_full_c["chain_mask"] = lig_parsed_full["mask"].clone().float()
        lig_feat_full_base = lig_featurize(
            lig_parsed_full_c, cutoff_for_score=8.0, use_atom_context=True,
            number_of_ligand_atoms=16, model_type="ligand_mpnn",
        )
        lig_parsed_safe_c = dict(lig_parsed_safe)
        lig_parsed_safe_c["chain_mask"] = lig_parsed_safe["mask"].clone().float()
        lig_feat_safe_base = lig_featurize(
            lig_parsed_safe_c, cutoff_for_score=8.0, use_atom_context=True,
            number_of_ligand_atoms=16, model_type="ligand_mpnn",
        )

        # Base readout <=4.0A mask (identical to eval_deep_phys_modes.py)
        p_pts_l = [
            torch.as_tensor(res["xyz"], dtype=torch.float32).reshape(-1, 3)
            for res in payload_raw["atoms"]["protein"] if len(res["xyz"]) > 0
        ]
        p_xyz_all = torch.cat(p_pts_l, 0) if p_pts_l else torch.zeros((0, 3))
        rb_mask = torch.zeros(len(payload_raw["atoms"]["rna"]), dtype=torch.bool)
        if len(p_xyz_all) > 0:
            for r_j, r_res in enumerate(payload_raw["atoms"]["rna"]):
                r_xyz = torch.as_tensor(r_res["xyz"], dtype=torch.float32).reshape(-1, 3)
                b_idx = [k for k, nm in enumerate(r_res["names"]) if nm not in RNA_SAFE_NAMES and nm != "OP3"]
                if b_idx and float(torch.cdist(r_xyz[b_idx], p_xyz_all).min()) <= 4.0:
                    rb_mask[r_j] = True
        r_br4 = rb_mask.to(device)

        for mask_mode, seeds, task_specs in mode_grid:
            for seed in seeds:
                for task_type, partner_cond, decode_pol in task_specs:
                    plan_seed = stable_seed("deep-phys-eval", seed, cid, task_type, mask_mode, decode_pol)
                    try:
                        batch = _prepare(
                            row, task_type, mask_mode, partner_cond, decode_pol,
                            plan_seed, config, pp, rp, device, modules, base_cache=base_cache,
                        )
                    except UndefinedEvaluationTask:
                        skipped += 1
                        continue

                    p_im, r_im = base_cache["interface_masks"]
                    p_im = p_im.reshape(-1).to(device)
                    r_im = r_im.reshape(-1).to(device)
                    p_len = len(batch["protein_target"])
                    r_len = len(batch["rna_target"])
                    p_des = batch["protein_design"].bool()
                    r_des = batch["rna_design"].bool()

                    prior_res = generate_autoregressive(DirectPrior(), batch, temperature=0.0)

                    def _record_prediction(m_key: str, side: str, pred_seq: torch.Tensor):
                        design = p_des if side == "protein" else r_des
                        if not design.any():
                            return
                        truth = batch[f"{side}_target"]
                        bef_seq = prior_res.protein_sequence if side == "protein" else prior_res.rna_sequence
                        imask = p_im if side == "protein" else r_im
                        b_ok = bef_seq == truth
                        a_ok = pred_seq == truth
                        d_if = design & imask
                        d_br = (design & r_br4) if side == "rna" else d_if
                        model_records[m_key].append({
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

                    # 1. Same-Dataset Retrained NA-MPNN (all tasks, both sides, Tier-A safe_only)
                    na_p, na_r = _na_mpnn_freerunning_greedy(
                        na_retrained, na_feat, p_len, r_len,
                        p_des, r_des, batch["protein_rank"], batch["rna_rank"],
                        _BENCH_TO_NA, _NA_TO_BENCH, rna_na_cols,
                    )
                    _record_prediction("na_mpnn_retrained_same_data", "protein", na_p)
                    _record_prediction("na_mpnn_retrained_same_data", "rna", na_r)

                    if na_off is not None:
                        na_op, na_or = _na_mpnn_freerunning_greedy(
                            na_off, na_feat, p_len, r_len,
                            p_des, r_des, batch["protein_rank"], batch["rna_rank"],
                            _BENCH_TO_NA, _NA_TO_BENCH, rna_na_cols,
                        )
                        _record_prediction("na_mpnn_official_pretrained_ref", "protein", na_op)
                        _record_prediction("na_mpnn_official_pretrained_ref", "rna", na_or)

                    # 2. Same-Dataset Retrained LigandMPNN (protein-design tasks; deduplicate identical protein ranks in joint)
                    if p_des.any():
                        # Tier-A safe_only (RNA sugar-phosphate atoms only -> legal on BOTH protein_only and joint!)
                        lig_p_safe = _ligandmpnn_freerunning_greedy(
                            lig_retrained, lig_feat_safe_base, p_des, batch["protein_rank"], lig_cat_neighbors
                        )
                        _record_prediction("ligandmpnn_retrained_same_data_tierA_safe", "protein", lig_p_safe)

                        # Tier-B full RNA atoms (strictly legal when RNA is fixed, i.e., protein_only;
                        # for joint interface_region, strip designed interface RNA base atoms and keep fixed non-design RNA full atoms!)
                        if not r_des.any():
                            lig_p_tierB = _ligandmpnn_freerunning_greedy(
                                lig_retrained, lig_feat_full_base, p_des, batch["protein_rank"], lig_cat_neighbors
                            )
                        else:
                            # Exact non-leaking Tier-B for joint: fixed RNA keeps full atoms, designed RNA keeps ONLY safe sugar-phosphate!
                            el_map = {sym.upper(): idx + 1 for idx, sym in enumerate(element_list)}
                            r_des_cpu = r_des.detach().cpu().tolist()
                            pts_b, els_b = [], []
                            for r_j, r_res in enumerate(payload_raw["atoms"]["rna"]):
                                xyz = np.asarray(r_res["xyz"], dtype=np.float32).reshape(-1, 3)
                                is_r_designed = bool(r_des_cpu[r_j])
                                for k, nm in enumerate(r_res["names"]):
                                    if is_r_designed and nm not in RNA_SAFE_NAMES:
                                        continue
                                    el_id = el_map.get(nm[0].upper(), 0)
                                    if el_id > 1:
                                        pts_b.append(xyz[k])
                                        els_b.append(el_id)
                            lig_jb = dict(lig_parsed_full)
                            lig_jb["chain_mask"] = lig_parsed_full["mask"].clone().float()
                            if pts_b:
                                lig_jb["Y"] = torch.as_tensor(np.stack(pts_b, 0), dtype=torch.float32, device=device)
                                lig_jb["Y_t"] = torch.as_tensor(els_b, dtype=torch.int32, device=device)
                                lig_jb["Y_m"] = torch.ones((len(pts_b),), dtype=torch.int32, device=device)
                            lig_feat_jb = lig_featurize(
                                lig_jb, cutoff_for_score=8.0, use_atom_context=True,
                                number_of_ligand_atoms=16, model_type="ligand_mpnn",
                            )
                            lig_p_tierB = _ligandmpnn_freerunning_greedy(
                                lig_retrained, lig_feat_jb, p_des, batch["protein_rank"], lig_cat_neighbors
                            )
                        _record_prediction("ligandmpnn_retrained_same_data_tierB", "protein", lig_p_tierB)

                        if lig_off is not None:
                            lig_op_safe = _ligandmpnn_freerunning_greedy(
                                lig_off, lig_feat_safe_base, p_des, batch["protein_rank"], lig_cat_neighbors
                            )
                            _record_prediction("ligandmpnn_official_pretrained_tierA_ref", "protein", lig_op_safe)
                            if not r_des.any():
                                lig_op_b = _ligandmpnn_freerunning_greedy(
                                    lig_off, lig_feat_full_base, p_des, batch["protein_rank"], lig_cat_neighbors
                                )
                            else:
                                lig_op_b = _ligandmpnn_freerunning_greedy(
                                    lig_off, lig_feat_jb, p_des, batch["protein_rank"], lig_cat_neighbors
                                )
                            _record_prediction("ligandmpnn_official_pretrained_tierB_ref", "protein", lig_op_b)

        if c_idx % 5 == 0 or c_idx == len(eval_rows):
            print(json.dumps({"shard": args.shard_id, "ext_eval_done": c_idx, "total": len(eval_rows), "elapsed_sec": round(time.time() - t0, 1)}), flush=True)

    summaries = {
        m_key: _summarize_model_records(recs, comp_map, _cluster_bootstrap_ci)
        for m_key, recs in sorted(model_records.items())
    }
    out_obj = {
        "split": args.split,
        "n_complexes": len(eval_rows),
        "skipped_undefined": skipped,
        "elapsed_sec": round(time.time() - t0, 2),
        "test_accessed": args.split == "test",
        "protocol": "Exact free-running greedy autoregressive (T=0) matching FINAL_TEST_REPORT.json",
        "models_metadata": {
            "na_mpnn_retrained_same_data": {
                "trainable_params": 2293457,
                "train_split": "baselines/common/train.jsonl (1,641 complexes, random init)",
                "selected_step": na_ret_ck.get("step"),
                "atom_tier": "Tier-A strict safe_only (4 protein + 12 RNA backbone atoms)",
                "pdb_overlap_uncontrolled": False,
            },
            "ligandmpnn_retrained_same_data_tierA_safe": {
                "trainable_params": 2618693,
                "train_split": "baselines/common/train.jsonl (1,641 complexes, random init)",
                "selected_step": lig_ret_ck.get("step"),
                "atom_tier": "Tier-A strict safe_only (12 RNA sugar-phosphate atoms only in Y)",
                "pdb_overlap_uncontrolled": False,
            },
            "ligandmpnn_retrained_same_data_tierB": {
                "trainable_params": 2618693,
                "train_split": "baselines/common/train.jsonl (1,641 complexes, random init)",
                "selected_step": lig_ret_ck.get("step"),
                "atom_tier": "Tier-B known_partner_full_context (fixed non-design RNA full heavy atoms; designed RNA safe-only)",
                "pdb_overlap_uncontrolled": False,
            },
            "na_mpnn_official_pretrained_ref": {
                "trainable_params": 2293457,
                "train_split": "Baker Lab official PDB-wide nucleic-acid corpus (15,633 structures)",
                "atom_tier": "Tier-A safe_only (uncontrolled PDB overlap reference)",
                "pdb_overlap_uncontrolled": True,
            },
            "ligandmpnn_official_pretrained_tierA_ref": {
                "trainable_params": 2618693,
                "train_split": "Baker Lab official PDB-wide LigandMPNN corpus",
                "atom_tier": "Tier-A safe_only (uncontrolled PDB overlap reference)",
                "pdb_overlap_uncontrolled": True,
            },
            "ligandmpnn_official_pretrained_tierB_ref": {
                "trainable_params": 2618693,
                "train_split": "Baker Lab official PDB-wide LigandMPNN corpus",
                "atom_tier": "Tier-B full fixed RNA context (uncontrolled PDB overlap reference)",
                "pdb_overlap_uncontrolled": True,
            },
        },
        "summaries": summaries,
        "raw_records": dict(model_records) if args.num_shards > 1 else {},
    }
    out_path = root / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_obj, indent=2))
    print(json.dumps({"DONE_EXTERNAL_BASELINES": str(out_path), "models": list(summaries.keys())}, indent=2), flush=True)


if __name__ == "__main__":
    main()
