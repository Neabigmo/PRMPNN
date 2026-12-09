"""CPU-only static benchmark comparing Physical Field v2 (ESP+Cation-Pi+Reach) on full249."""
from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "scripts"), str(root)]

from prmpnn_benchmark.physical_field_v2 import (
    CANDIDATE_PHYSICS_V2_DIM,
    build_conformer_library_v2,
    compute_causal_candidate_physics_v2,
)


class SharedScorerV2(nn.Module):
    def __init__(self, hidden: int = 24, bound: float = 2.0, chem_axes: torch.Tensor | None = None):
        super().__init__()
        self.bound = bound
        if chem_axes is not None:
            self.register_buffer("chem_axes", chem_axes.float().clone())
            cdim = int(chem_axes.shape[-1])
        else:
            self.chem_axes = None
            cdim = 0
        # 15 centered + 5 abs (clash_safe, clash_spec, mm, unsat, self_feas) + 4 prior + 1 spec + cdim
        self.net = nn.Sequential(
            nn.Linear(CANDIDATE_PHYSICS_V2_DIM + 5 + 4 + 1 + cdim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, prior_logits: torch.Tensor, phys: torch.Tensor, has_ev: torch.Tensor) -> torch.Tensor:
        vocab = prior_logits.shape[-1]
        centered = phys - phys.mean(-2, keepdim=True)
        abs_p = phys[:, :, [0, 1, 8, 9, 12]]
        probs = F.softmax(prior_logits, -1)
        logp = F.log_softmax(prior_logits, -1)
        margin = (prior_logits - prior_logits.max(-1, keepdim=True).values).clamp(min=-8.0)
        ent = -(probs * logp).sum(-1, keepdim=True).expand(-1, vocab) / math.log(max(vocab, 2))
        has_spec = (phys[:, :, [1, 4, 7]].abs().amax((-1, -2), keepdim=True) > 1e-5).float().expand(-1, vocab, 1)
        p_ctx = torch.stack([probs, logp.clamp(min=-8.0) / 4.0, margin / 4.0, ent], -1)
        parts = [centered, abs_p, p_ctx, has_spec]
        if self.chem_axes is not None:
            ca = self.chem_axes - self.chem_axes.mean(0, keepdim=True)
            parts.append(ca[None].expand(len(prior_logits), -1, -1))
        raw = self.net(torch.cat(parts, -1)).squeeze(-1)
        raw = raw - raw.mean(-1, keepdim=True)
        # Stem/core high-confidence protection: smoothly damp residual when prior is >90% certain
        pmax = probs.max(-1, keepdim=True).values
        stem_shield = (1.0 - 0.65 * (F.relu(pmax - 0.75) / 0.25).pow(2)).clamp(0.35, 1.0)
        delta = self.bound * torch.tanh(raw / self.bound) * stem_shield
        return prior_logits + delta * has_ev[:, None].float()


def bootstrap_ci(deltas: list[float]) -> list[float]:
    arr = np.asarray(deltas, dtype=np.float64)
    rng = np.random.default_rng(20261125)
    s = rng.integers(len(arr), size=(3000, len(arr)))
    return [round(float(x), 3) for x in np.quantile(arr[s].mean(1), [0.025, 0.975])]


def main():
    t0 = time.time()
    torch.set_num_threads(8)
    saved = torch.load(root / "artifacts/cache/deep_phys_feat_v1.pt", map_location="cpu", weights_only=False)
    ds = saved["datasets"]
    bank = saved["complex_bank"]
    fit_cids = sorted({r["complex_id"] for r in ds["fit"] if r["complex_id"] in bank})
    lib = build_conformer_library_v2([bank[c]["pay"] for c in fit_cids], m_protein=8, m_rna=3)

    prep = {"fit": defaultdict(list), "inner": defaultdict(list), "held": defaultdict(list)}
    with torch.no_grad():
        for split in ("fit", "inner", "held"):
            for rec in ds[split]:
                cid = rec["complex_id"]
                if cid not in bank:
                    continue
                cx = bank[cid]
                for side in ("protein", "rna"):
                    design = rec[f"{side}_design"].bool()
                    if not design.any():
                        continue
                    other = "rna" if side == "protein" else "protein"
                    o_fixed = rec[f"{other}_fixed"].bool() & ~rec[f"{other}_design"].bool()
                    feats, ev = compute_causal_candidate_physics_v2(
                        cx["p_poly" if side == "protein" else "r_poly"],
                        cx["r_poly" if side == "protein" else "p_poly"],
                        side, lib,
                        target_rank=rec[f"{side}_rank"],
                        partner_tokens=rec[f"{other}_tokens"],
                        partner_fixed=o_fixed,
                        partner_design=rec[f"{other}_design"].bool(),
                        partner_visible=rec[f"{other}_visible"].bool(),
                        partner_rank=rec[f"{other}_rank"],
                        partner_full_atoms=cx["pay"]["atoms"][other] if bool(o_fixed.any()) else None,
                    )
                    prep[split][side].append({
                        "task": rec["task"],
                        "prior": rec[f"{side}_prior_logits"].float(),
                        "target": rec[f"{side}_target"].long(),
                        "design": design,
                        "phys": feats,
                        "ev": ev,
                        "imask": cx["p_imask" if side == "protein" else "r_imask"].bool(),
                    })
    print(json.dumps({"cpu_v2_featurized_sec": round(time.time() - t0, 2)}), flush=True)

    rna_axes = torch.tensor([[1.0, 0.0, 1.0], [0.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 0.0]])
    for side, bound, axes in (("protein", 2.0, None), ("rna", 1.5, rna_axes)):
        torch.manual_seed(20261129)
        scorer = SharedScorerV2(hidden=24, bound=bound, chem_axes=axes)
        fit_cat = torch.cat([x["phys"][x["design"] & x["ev"]] for x in prep["fit"][side] if (x["design"] & x["ev"]).any()], 0)
        fstd = fit_cat.std((0, 1), keepdim=True).clamp_min(0.05)
        opt = torch.optim.AdamW(scorer.parameters(), lr=2.5e-3, weight_decay=2.5e-2)
        best_ep, best_sc, best_sd = 0, 0.0, {k: v.clone() for k, v in scorer.state_dict().items()}
        for ep in range(1, 51):
            scorer.train()
            for item in prep["fit"][side]:
                act = item["design"] & item["ev"]
                if not act.any():
                    continue
                np_f = (item["phys"] / fstd).clamp(-6.0, 6.0)
                lg = scorer(item["prior"], np_f, item["ev"])[act]
                pr = item["prior"][act]
                tgt = item["target"][act]
                nat = lg.gather(1, tgt[:, None]).squeeze(1)
                comp = torch.logsumexp(lg.scatter(1, tgt[:, None], -1e4), -1)
                pres = pr.argmax(-1) == tgt
                loss = (F.softplus((comp - nat + 0.25) / 0.7) * torch.where(pres, 0.85, 1.0)).mean()
                if pres.any():
                    loss = loss + 0.30 * F.kl_div(F.log_softmax(lg[pres], -1), F.softmax(pr[pres], -1), reduction="batchmean")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            if ep % 5 == 0:
                scorer.eval()
                with torch.no_grad():
                    ig, gl = [], []
                    for item in prep["inner"][side]:
                        np_f = (item["phys"] / fstd).clamp(-6.0, 6.0)
                        lg = scorer(item["prior"], np_f, item["ev"])
                        d = item["design"]
                        gl.append(100.0 * float((lg[d].argmax(-1) == item["target"][d]).float().mean() - (item["prior"][d].argmax(-1) == item["target"][d]).float().mean()))
                        dim = d & item["imask"]
                        if dim.any():
                            ig.append(100.0 * float((lg[dim].argmax(-1) == item["target"][dim]).float().mean() - (item["prior"][dim].argmax(-1) == item["target"][dim]).float().mean()))
                    sc = float(np.mean(gl)) + 0.20 * float(np.mean(ig))
                    if sc > best_sc and float(np.mean(gl)) >= 0.0:
                        best_sc, best_ep = sc, ep
                        best_sd = {k: v.clone() for k, v in scorer.state_dict().items()}
        scorer.load_state_dict(best_sd)
        scorer.eval()
        by_t = defaultdict(lambda: {"if": [], "gl": [], "ri": 0, "gi": 0, "rg": 0, "gg": 0})
        with torch.no_grad():
            for item in prep["held"][side]:
                np_f = (item["phys"] / fstd).clamp(-6.0, 6.0)
                lg = scorer(item["prior"], np_f, item["ev"])
                k = f"{item['task']}/{side}"
                d = item["design"]
                b = item["prior"][d].argmax(-1) == item["target"][d]
                a = lg[d].argmax(-1) == item["target"][d]
                by_t[k]["gl"].append(100.0 * float(a.float().mean() - b.float().mean()))
                by_t[k]["rg"] += int((~b & a).sum())
                by_t[k]["gg"] += int((b & ~a).sum())
                dim = d & item["imask"]
                if dim.any():
                    bi = item["prior"][dim].argmax(-1) == item["target"][dim]
                    ai = lg[dim].argmax(-1) == item["target"][dim]
                    by_t[k]["if"].append(100.0 * float(ai.float().mean() - bi.float().mean()))
                    by_t[k]["ri"] += int((~bi & ai).sum())
                    by_t[k]["gi"] += int((bi & ~ai).sum())
        for k, b in sorted(by_t.items()):
            print(json.dumps({
                "v2_cpu_static_held": k,
                "ep": best_ep,
                "params": sum(p.numel() for p in scorer.parameters()),
                "iface5A_pp": round(float(np.mean(b["if"])), 3),
                "iface5A_ci": bootstrap_ci(b["if"]),
                "iface_rep_reg": f"{b['ri']}/{b['gi']}",
                "global_pp": round(float(np.mean(b["gl"])), 3),
                "global_ci": bootstrap_ci(b["gl"]),
                "global_rep_reg": f"{b['rg']}/{b['gg']}",
            }), flush=True)


if __name__ == "__main__":
    main()
