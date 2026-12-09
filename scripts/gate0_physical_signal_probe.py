"""Gate 0 v2: Vectorized physical-field & shared-weight scorer probe on full249 split.

Tests ``prmpnn_benchmark.physical_field`` (including Donor-Donor / Acceptor-Acceptor
polar mismatch repulsion, unsatisfied buried polar penalty, size-normalized aromatic
packing, OP1/OP2/O2' safe RNA fields, fixed-partner real atoms, and causally
reconstructed decoded conformers) across ALL 4 directions on the exact full249
split (189 fit / 20 inner / 40 held) before launching full deep-coupled training.
"""
from __future__ import annotations

from collections import defaultdict
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "scripts"), str(root)]

from train_prmpnn import _load_jsonl
from prmpnn_benchmark.audit import interface_masks_from_payload
from prmpnn_benchmark.data import load_payload
from prmpnn_benchmark.physical_field import (
    CANDIDATE_PHYSICS_DIM,
    build_conformer_library,
    compute_causal_candidate_physics,
)


class SharedPhysicalScorer(nn.Module):
    """Weight-shared candidate physical scorer (<350 parameters!)."""

    def __init__(self, in_dim: int = CANDIDATE_PHYSICS_DIM + 3, hidden: int = 20, bound: float = 2.0):
        super().__init__()
        self.bound = bound
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, prior_logits: torch.Tensor, phys_feats: torch.Tensor, has_ev: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(prior_logits, dim=-1)
        logp = F.log_softmax(prior_logits, dim=-1)
        top1 = prior_logits.max(dim=-1, keepdim=True).values
        margin = (prior_logits - top1).clamp(min=-8.0)
        centered_phys = phys_feats - phys_feats.mean(dim=-2, keepdim=True)
        x = torch.cat([centered_phys, probs.unsqueeze(-1), logp.unsqueeze(-1), margin.unsqueeze(-1)], dim=-1)
        raw = self.net(x).squeeze(-1)
        raw = raw - raw.mean(dim=-1, keepdim=True)
        delta = self.bound * torch.tanh(raw / self.bound)
        return prior_logits + delta * has_ev.unsqueeze(-1).float()


def bootstrap_ci(deltas: list[float]) -> list[float]:
    arr = np.asarray(deltas, dtype=np.float64)
    rng = np.random.default_rng(20261125)
    sample = rng.integers(len(arr), size=(3000, len(arr)))
    return [round(float(x), 3) for x in np.quantile(arr[sample].mean(1), [0.025, 0.975])]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    rows = {r["complex_id"]: r for r in _load_jsonl(root / "baselines/common/train.jsonl")}
    by_comp = defaultdict(list)
    with (root / "data/split/component_manifest.csv").open(newline="") as h:
        for r in csv.DictReader(h):
            if r["split"] == "train" and r["complex_id"] in rows:
                by_comp[r["component_id"]].append(r["complex_id"])
    comps = list(by_comp)
    np.random.default_rng(20261125).shuffle(comps)
    fit_set = set(comps[:189])

    payload_cache: dict[str, dict] = {}
    imask_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    def get_pay(cid: str) -> dict:
        if cid not in payload_cache:
            payload_cache[cid] = load_payload(rows[cid]["payload_path"])
            imask_cache[cid] = interface_masks_from_payload(payload_cache[cid], 5.0)
        return payload_cache[cid]

    fit_pays = [get_pay(sorted(by_comp[c])[0]) for c in comps[:189]]
    lib = build_conformer_library(fit_pays, m_protein=8, m_rna=3).to(device)
    print(json.dumps({"library_built_sec": round(time.time() - t0, 2),
                      "p_shape": list(lib.p_coords.shape),
                      "r_shape": list(lib.r_coords.shape)}), flush=True)

    # 1. Zero-parameter pure physical ranking on held-40 5A true interface sites
    held_cids = [sorted(by_comp[c])[0] for c in comps[209:249]]
    for side, vocab in (("protein", 20), ("rna", 4)):
        s_idx = 0 if side == "protein" else 1
        other = "rna" if side == "protein" else "protein"
        for known in (False, True):
            rks = []
            for cid in held_cids:
                pay = get_pay(cid)
                t_poly = {k: v.to(device) if torch.is_tensor(v) else v for k, v in pay["sample"][side].items()}
                p_poly = {k: v.to(device) if torch.is_tensor(v) else v for k, v in pay["sample"][other].items()}
                n_t = len(t_poly["coords"])
                n_p = len(p_poly["coords"])
                p_tok = pay["sample"]["p_seq" if other == "protein" else "r_seq"].to(device)
                feats, has_ev = compute_causal_candidate_physics(
                    t_poly, p_poly, side, lib,
                    target_rank=torch.arange(n_t, device=device),
                    partner_tokens=p_tok,
                    partner_fixed=torch.full((n_p,), known, dtype=torch.bool, device=device),
                    partner_design=torch.full((n_p,), not known, dtype=torch.bool, device=device),
                    partner_visible=torch.full((n_p,), known, dtype=torch.bool, device=device),
                    partner_rank=torch.full((n_p,), -1 if known else 999999, dtype=torch.long, device=device),
                    partner_full_atoms=pay["atoms"][other] if known else None,
                )
                # Zero-param physical energy sum across the 12 physical channels
                weights = feats.new_tensor([1.0, 1.0, 1.5, 1.5, 1.3, 1.5, 1.2, 0.6, 0.8, 0.5, 0.3, 0.4])
                zp = (feats * weights).sum(-1)
                im = imask_cache[cid][s_idx].to(device) & has_ev
                seq = pay["sample"]["p_seq" if side == "protein" else "r_seq"].to(device)
                for pos in torch.where(im)[0].tolist():
                    tr = int(seq[pos])
                    if 0 <= tr < vocab:
                        order = torch.argsort(zp[pos], descending=True)
                        rks.append(int((order == tr).nonzero()[0]))
            arr = np.asarray(rks)
            print(json.dumps({
                "zero_param_v2": f"{side}/{'known_partner' if known else 'safe_only'}",
                "sites": int(len(arr)),
                "rank1": round(float((arr == 0).mean()), 4),
                "random": round(1.0 / vocab, 4),
                "top_half": round(float((arr < vocab // 2).mean()), 4),
                "mean_rank": round(float(arr.mean()), 3),
            }), flush=True)

    # 2. Load exact frozen-prior rollout states from full249 cache and test SharedPhysicalScorer!
    cache = torch.load(root / "artifacts/cache/bilateral_pair_v1_full249_v5h.pt",
                       map_location="cpu", weights_only=False)
    ds = cache["datasets"]

    prepared = {"fit": defaultdict(list), "inner": defaultdict(list), "held": defaultdict(list)}
    t1 = time.time()
    with torch.no_grad():
        for split in ("fit", "inner", "held"):
            for rec in ds[split]:
                cid = rec["complex_id"]
                if cid not in rows:
                    continue
                pay = get_pay(cid)
                task = rec["task"]
                p_poly = {k: v.to(device) if torch.is_tensor(v) else v for k, v in pay["sample"]["protein"].items()}
                r_poly = {k: v.to(device) if torch.is_tensor(v) else v for k, v in pay["sample"]["rna"].items()}
                for side in ("protein", "rna"):
                    design = rec[f"{side}_design"].bool().to(device)
                    if not design.any():
                        continue
                    other = "rna" if side == "protein" else "protein"
                    t_poly = p_poly if side == "protein" else r_poly
                    o_poly = r_poly if side == "protein" else p_poly
                    o_fixed = rec[f"{other}_fixed"].bool().to(device)
                    o_design = rec[f"{other}_design"].bool().to(device)
                    # Note: in cache, other_tokens holds fixed native OR frozen-prior generated tokens!
                    o_vis = rec[f"{other}_visible"].bool().to(device)
                    feats, has_ev = compute_causal_candidate_physics(
                        t_poly, o_poly, side, lib,
                        target_rank=rec[f"{side}_rank"].to(device),
                        partner_tokens=rec[f"{other}_tokens"].to(device),
                        partner_fixed=o_fixed,
                        partner_design=o_design,
                        partner_visible=o_vis,
                        partner_rank=rec[f"{other}_rank"].to(device),
                        partner_full_atoms=pay["atoms"][other] if bool((o_fixed & ~o_design).any()) else None,
                    )
                    im = imask_cache[cid][0 if side == "protein" else 1].to(device)
                    prepared[split][side].append({
                        "task": task,
                        "comp": rec["component"],
                        "cid": cid,
                        "prior": rec[f"{side}_prior_logits"].to(device),
                        "target": rec[f"{side}_target"].to(device),
                        "design": design,
                        "phys": feats,
                        "has_ev": has_ev,
                        "imask": im,
                    })
    print(json.dumps({"physics_featurized_all_splits_sec": round(time.time() - t1, 2)}), flush=True)

    # Train one SharedPhysicalScorer per side (<350 params each!), select epoch on inner, report held!
    for side, bound in (("protein", 2.0), ("rna", 1.5)):
        torch.manual_seed(20261129)
        scorer = SharedPhysicalScorer(bound=bound).to(device)
        n_params = sum(p.numel() for p in scorer.parameters())
        # Fit feature channel scale from fit split only
        fit_ev_feats = torch.cat([x["phys"][x["design"] & x["has_ev"]] for x in prepared["fit"][side]
                                  if (x["design"] & x["has_ev"]).any()], dim=0)
        f_std = fit_ev_feats.std(dim=(0, 1), keepdim=True).clamp_min(0.1)

        opt = torch.optim.AdamW(scorer.parameters(), lr=3e-3, weight_decay=2e-2)
        best_ep, best_inner_score, best_state = 0, -1e9, None
        for ep in range(1, 61):
            scorer.train()
            for item in prepared["fit"][side]:
                active = item["design"] & item["has_ev"]
                if not active.any():
                    continue
                norm_phys = (item["phys"] / f_std).clamp(-6.0, 6.0)
                logits = scorer(item["prior"], norm_phys, item["has_ev"])
                lg = logits[active]
                pr = item["prior"][active]
                tgt = item["target"][active].long()
                native = lg.gather(1, tgt[:, None]).squeeze(1)
                comp = torch.logsumexp(lg.scatter(1, tgt[:, None], -1e4), dim=-1)
                preserve = pr.argmax(-1) == tgt
                rank_loss = (F.softplus((comp - native + 0.2) / 0.7)
                             * torch.where(preserve, 0.85, 1.0)).mean()
                kl = (F.kl_div(F.log_softmax(lg[preserve], -1), F.softmax(pr[preserve], -1), reduction="batchmean")
                      if preserve.any() else lg.new_tensor(0.0))
                loss = rank_loss + 0.3 * kl
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

            if ep % 5 == 0:
                scorer.eval()
                with torch.no_grad():
                    inner_iface = []
                    for item in prepared["inner"][side]:
                        norm_phys = (item["phys"] / f_std).clamp(-6.0, 6.0)
                        lg = scorer(item["prior"], norm_phys, item["has_ev"])
                        d_im = item["design"] & item["imask"]
                        if d_im.any():
                            b = item["prior"][d_im].argmax(-1) == item["target"][d_im]
                            a = lg[d_im].argmax(-1) == item["target"][d_im]
                            inner_iface.append(100.0 * float(a.float().mean() - b.float().mean()))
                    sc = float(np.mean(inner_iface))
                    if sc > best_inner_score and sc > 0.0:
                        best_inner_score = sc
                        best_ep = ep
                        best_state = {k: v.detach().clone() for k, v in scorer.state_dict().items()}

        if best_state is not None:
            scorer.load_state_dict(best_state)
        scorer.eval()
        by_task = defaultdict(lambda: {"iface": [], "global": [], "ri": 0, "gi": 0, "rg": 0, "gg": 0})
        with torch.no_grad():
            for item in prepared["held"][side]:
                norm_phys = (item["phys"] / f_std).clamp(-6.0, 6.0)
                lg = scorer(item["prior"], norm_phys, item["has_ev"])
                key = f"{item['task']}/{side}"
                d = item["design"]
                b = item["prior"][d].argmax(-1) == item["target"][d]
                a = lg[d].argmax(-1) == item["target"][d]
                by_task[key]["global"].append(100.0 * float(a.float().mean() - b.float().mean()))
                by_task[key]["rg"] += int((~b & a).sum())
                by_task[key]["gg"] += int((b & ~a).sum())
                d_im = item["design"] & item["imask"]
                if d_im.any():
                    bi = item["prior"][d_im].argmax(-1) == item["target"][d_im]
                    ai = lg[d_im].argmax(-1) == item["target"][d_im]
                    by_task[key]["iface"].append(100.0 * float(ai.float().mean() - bi.float().mean()))
                    by_task[key]["ri"] += int((~bi & ai).sum())
                    by_task[key]["gi"] += int((bi & ~ai).sum())
        for key, bucket in sorted(by_task.items()):
            print(json.dumps({
                "gate0_held_static": key,
                "params": n_params,
                "selected_ep": best_ep,
                "iface_5A_macro_pp": round(float(np.mean(bucket["iface"])), 3),
                "iface_5A_ci95": bootstrap_ci(bucket["iface"]),
                "iface_rep_reg": f"{bucket['ri']}/{bucket['gi']}",
                "global_macro_pp": round(float(np.mean(bucket["global"])), 3),
                "global_ci95": bootstrap_ci(bucket["global"]),
                "global_rep_reg": f"{bucket['rg']}/{bucket['gg']}",
            }), flush=True)


if __name__ == "__main__":
    main()
