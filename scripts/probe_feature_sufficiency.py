"""Decisive feature-sufficiency diagnostic for bilateral_pair_v1 (Train cache only).

Two measurements, no protocol deviation:
1. Input variance structure: can the 6-channel pair-geometry input physically
   discriminate the 20 amino-acid candidates at the same edge? Reports the
   across-candidate vs across-edge variance ratio of the full network input
   (geometry channels only; chemistry channels are candidate constants).
2. Overfit test: can the model fit a handful of fixed records at all (high lr,
   many steps)? If even memorization fails, the input carries no fittable
   signal; if it succeeds, optimization is not the binding constraint.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import torch

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "scripts"), str(root)]


def variance_probe(records, n_edges=2000):
    rows = []
    for record in records:
        geom = record["graph"].pair_candidate_geometry
        if geom is None or not len(geom):
            continue
        rows.append(geom)
        if sum(len(r) for r in rows) >= n_edges:
            break
    g = torch.cat(rows, 0)[:n_edges].float()  # [E,20,4,C]
    channels = int(g.shape[-1])
    # Across-candidate variance (mean over edges,bases,channels) of geometry
    ac = g.var(dim=1).mean().item()  # variance over the 20 AA axis
    # Across-edge variance of the same features (candidate-averaged first)
    ae = g.mean(dim=(1, 2)).var(dim=0).mean().item()
    # Nearest-distance channel spread across candidates per edge.
    # v1 layout: nearest scalar at channel 4; geomv2: nearest at channel 48.
    nearest_idx = 4 if channels == 6 else (48 if channels == 50 else channels - 2)
    nearest = g[:, :, :, nearest_idx]  # [E,20,4]
    span = (nearest.amax(dim=1) - nearest.amin(dim=1)).mean().item()
    mean_abs = nearest.abs().mean().item()
    # What fraction of (edge,base) rows have all-20-candidates nearly identical
    # nearest distances (span < 0.05 of the /12-normalized scale)?
    flat = ((nearest.amax(dim=1) - nearest.amin(dim=1)) < 0.05).float().mean().item()
    out = {"across_candidate_var": ac, "across_edge_var": ae,
           "var_ratio_candidate_over_edge": ac / max(ae, 1e-12),
           "nearest_span_across_candidates_mean": span,
           "nearest_channel_abs_mean": mean_abs,
           "fraction_rows_candidates_indistinguishable": flat,
           "edges_sampled": int(g.shape[0]),
           "feature_channels": channels}
    if channels == 50:
        # geomv2 matrix-level distinguishability: per (edge,base), the mean
        # pairwise L2 distance between the 20 candidates' 48-dim typed-bump
        # vectors, vs the across-edge mean scale of those vectors.
        bump = g[..., :48]  # [E,20,4,48]
        bm = bump.mean(dim=2)  # average over 4 bases -> [E,20,48]
        e, v, c = bm.shape
        diff = bm[:, :, None, :] - bm[:, None, :, :]  # [E,20,20,48]
        pw = diff.norm(dim=-1).mean(dim=(1, 2)).mean().item()
        scale = bm.norm(dim=-1).mean().item()
        # fraction of rows where even the closest distinct candidate pair is
        # nearly identical in typed-bump space
        eye = torch.eye(v, dtype=torch.bool)[None].expand(e, v, v)
        offdiag = diff.norm(dim=-1).masked_fill(eye, float("inf"))
        minpair = offdiag.amin(dim=(1, 2))  # [E]
        indist = (minpair < 0.05).float().mean().item()
        out.update({
            "typed_bump_pairwise_l2_mean": pw,
            "typed_bump_scale_mean": scale,
            "typed_bump_pairwise_over_scale": pw / max(scale, 1e-12),
            "fraction_rows_matrix_indistinguishable": indist,
        })
    return out


def overfit_probe(records, device, steps=1500, lr=3e-3, n_records=6):
    from train_bilateral_pair_v1 import _loss, _device, _static_score
    from prmpnn_benchmark.bilateral_pair_v1 import BilateralPairV1

    torch.manual_seed(0)
    model = BilateralPairV1().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.)
    sample = records[:n_records]
    losses = []
    for step in range(1, steps + 1):
        record = _device(sample[step % len(sample)], device)
        loss = _loss(model, record)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    static = _static_score(model, sample, device)
    # delta magnitude actually reached
    record = _device(sample[0], device)
    out = model(**record)
    return {"loss_first100": sum(losses[:100]) / 100,
            "loss_last100": sum(losses[-100:]) / 100,
            "fit_static_after_overfit": static,
            "protein_delta_absmax": float(out["protein_delta"].abs().max()),
            "rna_delta_absmax": float(out["rna_delta"].abs().max())}


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    fit = payload["datasets"]["fit"]
    # contributing records only, same semantics as training
    def contributing(record):
        graph = record["graph"]
        return any((record[f"{side}_design"].bool() & (
            graph.p_has_edge if side == "protein" else graph.r_has_edge
        ).bool()).any() for side in ("protein", "rna"))
    fit = [r for r in fit if contributing(r)]
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    out = {
        "variance": variance_probe(fit),
        "overfit": overfit_probe(fit, device),
    }
    Path(args.output).write_text(json.dumps(out, indent=1))
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    sys.exit(main())
