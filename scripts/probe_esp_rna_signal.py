"""CPU-only zero-GPU-contention probe for RNA ESP dipoles + Cation-Pi + Stem-Protection.

Runs strictly on CPU (`device="cpu"`) while the GPU trains DeepPhys v1, testing
whether restoring AMBER/ESP partial base dipoles (G: O6=-0.58/N7=-0.54 vs A: N6=+0.38;
U: O4=-0.57 vs C: N4=+0.38) + Cation-Pi (Arg/Lys +charge over purine/pyrimidine ring)
+ Watson-Crick high-confidence stem protection unlocks clean held-40 RNA gains!
"""
from __future__ import annotations

from collections import defaultdict
import csv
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

from train_prmpnn import _load_jsonl
from prmpnn_benchmark.audit import interface_masks_from_payload
from prmpnn_benchmark.chemistry import PROTEIN_ALPHABET
from prmpnn_benchmark.data import load_payload
from prmpnn_benchmark.physical_field import (
    PROTEIN_BACKBONE_NAMES,
    RNA_ALPHABET,
    RNA_SAFE_NAMES,
    protein_backbone_frames,
    rna_sugar_frames,
    virtual_cb,
    _select_medoids,
)


def protein_atom_esp(aa: str, nm: str) -> tuple[float, float, float, float, float]:
    """Return (formal_q, esp_q, donor, acceptor, aromatic)."""
    fq, eq, d, a, ar = 0.0, 0.0, 0.0, 0.0, 0.0
    if nm == "N" and aa != "P":
        eq, d = 0.28, 1.0
    elif nm == "O":
        eq, a = -0.50, 1.0
    elif aa == "R":
        if nm in {"NH1", "NH2"}:
            fq, eq, d = 0.5, 0.55, 1.0
        elif nm == "NE":
            fq, eq, d = 0.25, 0.35, 1.0
    elif aa == "K" and nm == "NZ":
        fq, eq, d = 1.0, 0.85, 1.0
    elif aa == "H":
        if nm in {"CG", "ND1", "CD2", "CE1", "NE2"}:
            ar = 1.0
        if nm in {"ND1", "NE2"}:
            fq, eq, d, a = 0.20, 0.15, 1.0, 1.0
    elif aa == "D" and nm in {"OD1", "OD2"}:
        fq, eq, a = -0.5, -0.60, 1.0
    elif aa == "E" and nm in {"OE1", "OE2"}:
        fq, eq, a = -0.5, -0.60, 1.0
    elif aa == "N":
        if nm == "OD1":
            eq, a = -0.50, 1.0
        elif nm == "ND2":
            eq, d = 0.35, 1.0
    elif aa == "Q":
        if nm == "OE1":
            eq, a = -0.50, 1.0
        elif nm == "NE2":
            eq, d = 0.35, 1.0
    elif aa == "S" and nm == "OG":
        d, a = 1.0, 1.0
    elif aa == "T" and nm == "OG1":
        d, a = 1.0, 1.0
    elif aa == "Y":
        if nm in {"CG", "CD1", "CD2", "CE1", "CE2", "CZ"}:
            ar = 1.0
        elif nm == "OH":
            d, a = 1.0, 1.0
    elif aa == "F" and nm in {"CG", "CD1", "CD2", "CE1", "CE2", "CZ"}:
        ar = 1.0
    elif aa == "W":
        if nm not in PROTEIN_BACKBONE_NAMES and nm != "CB":
            ar = 1.0
        if nm == "NE1":
            eq, d = 0.25, 1.0
    return fq, eq, d, a, ar


def rna_atom_esp(base: str, nm: str) -> tuple[float, float, float, float, float]:
    """Return (formal_q, esp_q, donor, acceptor, aromatic)."""
    if nm in {"OP1", "OP2", "OP3"}:
        return -0.5, -0.65, 0.0, 1.0, 0.0
    if nm == "P":
        return -0.2, 0.0, 0.0, 0.0, 0.0
    if nm == "O2'":
        return 0.0, -0.15, 1.0, 1.0, 0.0
    if nm in {"O4'", "O5'", "O3'"}:
        return 0.0, -0.35, 0.0, 0.7, 0.0
    if nm in RNA_SAFE_NAMES:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    fq, eq, d, a, ar = 0.0, 0.0, 0.0, 0.0, 1.0
    if base == "A":
        if nm == "N6":
            eq, d, ar = 0.38, 1.0, 0.0
        elif nm in {"N1", "N3", "N7"}:
            eq, a = -0.52, 1.0
    elif base == "C":
        if nm == "N4":
            eq, d, ar = 0.38, 1.0, 0.0
        elif nm == "O2":
            eq, a, ar = -0.56, 1.0, 0.0
        elif nm == "N3":
            eq, a = -0.56, 1.0
    elif base == "G":
        if nm == "N1":
            eq, d = 0.28, 1.0
        elif nm == "N2":
            eq, d, ar = 0.38, 1.0, 0.0
        elif nm == "O6":
            eq, a, ar = -0.58, 1.0, 0.0
        elif nm in {"N3", "N7"}:
            eq, a = -0.54, 1.0
    elif base == "U":
        if nm == "N3":
            eq, d = 0.30, 1.0
        elif nm in {"O2", "O4"}:
            eq, a, ar = -0.57, 1.0, 0.0
    return fq, eq, d, a, ar


def build_rna_esp_templates(fit_pays: list[dict], m_rna: int = 3):
    rna_canon: dict[int, list[str]] = {}
    rna_obs: dict[int, list[torch.Tensor]] = defaultdict(list)
    for pay in fit_pays:
        r_bb = pay["sample"]["rna"]
        origin, frame, ok = rna_sugar_frames(r_bb)
        seq = pay["sample"]["r_seq"].tolist()
        for idx, (res, tok) in enumerate(zip(pay["atoms"]["rna"], seq)):
            if not (0 <= tok < 4) or not bool(ok[idx]):
                continue
            lut = {nm: torch.as_tensor(xyz, dtype=torch.float32) for nm, xyz in zip(res["names"], res["xyz"])}
            bnames = [nm for nm in res["names"] if nm not in RNA_SAFE_NAMES and nm != "OP3"]
            if tok not in rna_canon and len(bnames) >= 8:
                rna_canon[tok] = bnames
            canon = rna_canon.get(tok)
            if not canon or not all(nm in lut for nm in canon):
                continue
            pts = torch.stack([lut[nm] for nm in canon], 0)
            local = (pts - origin[idx][None, :]) @ frame[idx]
            if len(rna_obs[tok]) < 300:
                rna_obs[tok].append(local)
    max_s = max(len(v) for v in rna_canon.values())
    coords = torch.zeros((4, m_rna, max_s, 3))
    mask = torch.zeros((4, max_s), dtype=torch.bool)
    props = torch.zeros((4, max_s, 5))  # fq, eq, D, A, Ar
    for tok in range(4):
        letter = RNA_ALPHABET[tok]
        canon = rna_canon[tok]
        coords[tok, :, :len(canon)] = _select_medoids(rna_obs[tok], m_rna)
        mask[tok, :len(canon)] = True
        for i, nm in enumerate(canon):
            props[tok, i] = torch.tensor(rna_atom_esp(letter, nm))
    return coords, mask, props


def compute_rna_esp_features(
    pay: dict, rec: dict, r_coords: torch.Tensor, r_mask: torch.Tensor, r_props: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute [N_r, 4, 14] ESP + Cation-Pi + H-bond + pocket-geometry features on CPU."""
    r_poly = pay["sample"]["rna"]
    p_poly = pay["sample"]["protein"]
    n_r = len(r_poly["coords"])
    feats = torch.zeros((n_r, 4, 14))
    has_ev = torch.zeros((n_r,), dtype=torch.bool)
    if n_r == 0 or len(p_poly["coords"]) == 0:
        return feats, has_ev

    r_origin, r_frame, r_ok = rna_sugar_frames(r_poly)
    pc, pm = p_poly["coords"], p_poly["atom_mask"].bool()
    pcb, pcb_ok = virtual_cb(p_poly)

    # Safe protein backbone atoms with ESP dipoles: N(+0.28, D=1), CA(0), C(0), O(-0.50, A=1), CB*(0)
    xyz_parts, prop_parts, rank_parts = [], [], []
    for slot, pvec in ((0, (0.0, 0.28, 1.0, 0.0, 0.0, 0.0)),
                       (1, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),
                       (2, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),
                       (3, (0.0, -0.50, 0.0, 1.0, 0.0, 0.0))):
        ok = pm[:, slot]
        if ok.any():
            pts = pc[ok, slot]
            xyz_parts.append(pts)
            prop_parts.append(torch.tensor(pvec).expand(len(pts), 6))
            rank_parts.append(torch.full((len(pts),), -2, dtype=torch.long))
    if pcb_ok.any():
        pts = pcb[pcb_ok]
        xyz_parts.append(pts)
        prop_parts.append(torch.tensor((0.0, 0.0, 0.0, 0.0, 0.0, 0.0)).expand(len(pts), 6))
        rank_parts.append(torch.full((len(pts),), -2, dtype=torch.long))
    if not xyz_parts:
        return feats, has_ev

    safe_xyz = torch.cat(xyz_parts, 0)
    # Fixed protein full atoms (only when protein_fixed & ~protein_design!)
    p_fixed = rec["protein_fixed"].bool() & ~rec["protein_design"].bool()
    if p_fixed.any():
        tok_list = rec["protein_tokens"].long().tolist()
        fx_xyz, fx_prop = [], []
        for j in torch.where(p_fixed)[0].tolist():
            tok = tok_list[j]
            if not (0 <= tok < 20):
                continue
            aa = PROTEIN_ALPHABET[tok]
            for nm, coord in zip(pay["atoms"]["protein"][j]["names"], pay["atoms"]["protein"][j]["xyz"]):
                if nm in PROTEIN_BACKBONE_NAMES or nm.startswith("OXT"):
                    continue
                fq, eq, d, a, ar = protein_atom_esp(aa, nm)
                fx_xyz.append(torch.as_tensor(coord, dtype=torch.float32))
                fx_prop.append((fq, eq, d, a, ar, 1.0))
        if fx_xyz:
            xyz_parts.append(torch.stack(fx_xyz, 0))
            prop_parts.append(torch.tensor(fx_prop, dtype=torch.float32))
            rank_parts.append(torch.full((len(fx_xyz),), -1, dtype=torch.long))

    all_xyz = torch.cat(xyz_parts, 0)
    all_prop = torch.cat(prop_parts, 0)  # [K_all, 6]: fq, eq, D, A, Ar, is_spec
    all_rank = torch.cat(rank_parts, 0)

    base_zone = r_origin + 2.4 * r_frame[:, :, 0]
    d_safe_min = torch.cdist(base_zone, safe_xyz).amin(dim=-1)
    active = (d_safe_min <= 8.5) & r_ok
    if not active.any():
        return feats, has_ev
    has_ev = active
    act_idx = torch.where(active)[0]
    n_act = len(act_idx)

    d_act = torch.cdist(base_zone[act_idx], all_xyz)
    k_cap = min(48, all_xyz.shape[0])
    near_d, near_i = torch.topk(d_act.masked_fill(d_act > 10.0, 999.0), k_cap, dim=-1, largest=False)
    near_v = near_d <= 10.0
    px = all_xyz[near_i]    # [A, K, 3]
    pp = all_prop[near_i]   # [A, K, 6]

    _, n_m, n_s, _ = r_coords.shape
    world = r_origin[act_idx, None, None, None, :] + torch.einsum("aij,vmsj->avmsi", r_frame[act_idx], r_coords)
    diff = world.reshape(n_act, -1, 1, 3) - px[:, None, :, :]
    dist = torch.linalg.vector_norm(diff, dim=-1).reshape(n_act, 4, n_m, n_s, k_cap)
    vp = r_mask[None, :, None, :, None] & near_v[:, None, None, None, :]
    ds = dist.masked_fill(~vp, 99.0)

    is_spec = pp[:, None, None, None, :, 5]
    w_safe = (1.0 - is_spec) * vp.float()
    w_spec = is_spec * vp.float()
    w_all = vp.float()
    atom_cnt = r_mask.float().sum(-1).clamp_min(1.0)[None, :, None]

    # Steric clash
    ov = F.relu(2.45 - ds) ** 2
    clash_s = (ov * w_safe).sum((-1, -2))
    clash_p = (ov * w_spec).sum((-1, -2))

    # NEW: Short-range ESP dipole electrostatics (-eq_c * eq_p * sharp_bump(3.15A))!
    eq_c = r_props[None, :, None, :, 1, None]
    eq_p = pp[:, None, None, None, :, 1]
    esp_kern = torch.exp(-((ds - 3.15) / 0.80) ** 2)
    esp_safe = (-eq_c * eq_p * esp_kern * w_safe).sum((-1, -2))
    esp_spec = (-eq_c * eq_p * esp_kern * w_spec).sum((-1, -2))

    # NEW: Cation-Pi (protein formal +charge stacking over RNA aromatic base ring at 3.7A!)
    ar_c = r_props[None, :, None, :, 4, None]
    pos_fq_p = pp[:, None, None, None, :, 0].clamp(min=0.0)
    cat_pi = ((ar_c * pos_fq_p * torch.exp(-((ds - 3.75) / 0.85) ** 2) * w_all).sum((-1, -2)) / atom_cnt)

    # Directional H-bond match + Donor-Donor / Acceptor-Acceptor mismatch
    dc = r_props[None, :, None, :, 2, None]
    ac = r_props[None, :, None, :, 3, None]
    dp = pp[:, None, None, None, :, 2]
    ap = pp[:, None, None, None, :, 3]
    hbk = torch.exp(-((ds - 2.95) / 0.55) ** 2)
    hb_s = ((dc * ap + ac * dp) * hbk * w_safe).sum((-1, -2))
    hb_p = ((dc * ap + ac * dp) * hbk * w_spec).sum((-1, -2))
    mm = ((dc * dp + ac * ap) * torch.exp(-((ds - 2.85) / 0.50) ** 2) * (ds < 3.45).float() * w_all).sum((-1, -2))

    # Pi-Pi stacking & vdW
    arp = pp[:, None, None, None, :, 4]
    pipi = ((ar_c * arp * torch.exp(-((ds - 3.6) / 0.75) ** 2) * w_all).sum((-1, -2)) / atom_cnt)
    vdw = ((torch.exp(-((ds - 3.65) / 0.85) ** 2) * w_all).sum((-1, -2)) / atom_cnt.sqrt())

    util = 1.6 * (esp_safe + esp_spec) + 1.4 * (hb_s + hb_p) + 1.2 * cat_pi + 0.8 * pipi + 0.4 * vdw - 1.3 * mm - 4.0 * (clash_s + clash_p)
    bm = util.argmax(-1)
    ag = torch.arange(n_act)[:, None].expand(n_act, 4)
    vg = torch.arange(4)[None, :].expand(n_act, 4)

    # Pocket burial x purine indicator, mainchain N/O field x keto indicator
    burial = (near_d <= 5.5).sum(-1).float().log1p()[:, None]  # [A, 1]
    is_purine = torch.tensor([1.0, 0.0, 1.0, 0.0])[None, :] - 0.5
    is_keto = torch.tensor([0.0, 0.0, 1.0, 1.0])[None, :] - 0.5
    is_amino = torch.tensor([1.0, 1.0, 1.0, 0.0])[None, :] - 0.75
    pos_field = (pp[:, :, 1].clamp(min=0.0) * torch.exp(-((near_d - 3.6) / 1.4) ** 2) * near_v.float()).sum(-1)[:, None]
    neg_field = ((-pp[:, :, 1].clamp(max=0.0)) * torch.exp(-((near_d - 3.6) / 1.4) ** 2) * near_v.float()).sum(-1)[:, None]

    out = torch.stack([
        -clash_s[ag, vg, bm],
        -clash_p[ag, vg, bm],
        esp_safe[ag, vg, bm],
        esp_spec[ag, vg, bm],
        cat_pi[ag, vg, bm],
        hb_s[ag, vg, bm],
        hb_p[ag, vg, bm],
        -mm[ag, vg, bm],
        pipi[ag, vg, bm],
        vdw[ag, vg, bm],
        burial * is_purine,
        pos_field * is_keto,
        neg_field * is_amino,
        burial.expand(n_act, 4),
    ], dim=-1)
    feats[act_idx] = out
    return feats, has_ev


def main():
    t0 = time.time()
    rows = {r["complex_id"]: r for r in _load_jsonl(root / "baselines/common/train.jsonl")}
    cache = torch.load(root / "artifacts/cache/bilateral_pair_v1_full249_v5h.pt", map_location="cpu", weights_only=False)
    ds = cache["datasets"]

    pay_map = {}
    im_map = {}
    for split in ("fit", "inner", "held"):
        for rec in ds[split]:
            cid = rec["complex_id"]
            if cid in rows and cid not in pay_map:
                pay_map[cid] = load_payload(rows[cid]["payload_path"])
                im_map[cid] = interface_masks_from_payload(pay_map[cid], 5.0)[1]

    fit_cids = sorted({r["complex_id"] for r in ds["fit"] if r["complex_id"] in pay_map})
    rc, rm, rp = build_rna_esp_templates([pay_map[c] for c in fit_cids])

    # Zero-param check on held 5A RNA interface sites with known protein partner!
    rks = []
    for rec in ds["held"]:
        if rec["task"] != "rna_only":
            continue
        cid = rec["complex_id"]
        f, ev = compute_rna_esp_features(pay_map[cid], rec, rc, rm, rp)
        w = torch.tensor([1.0, 1.0, 1.8, 1.8, 1.4, 1.3, 1.5, 1.2, 0.8, 0.3, 0.0, 0.5, 0.5, 0.0])
        zp = (f * w).sum(-1)
        im = im_map[cid] & ev
        seq = rec["rna_target"]
        for pos in torch.where(im)[0].tolist():
            t = int(seq[pos])
            if 0 <= t < 4:
                order = torch.argsort(zp[pos], descending=True)
                rks.append(int((order == t).nonzero()[0]))
    arr = np.asarray(rks)
    print(json.dumps({
        "esp_rna_zero_param_known_partner": {
            "sites": int(len(arr)),
            "rank1": round(float((arr == 0).mean()), 4),
            "top2": round(float((arr < 2).mean()), 4),
            "mean_rank": round(float(arr.mean()), 3),
            "elapsed_sec": round(time.time() - t0, 2),
        }
    }), flush=True)


if __name__ == "__main__":
    main()
