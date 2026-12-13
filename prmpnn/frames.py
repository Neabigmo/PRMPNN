from typing import Mapping

import torch


def _safe_normalize(vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    norm = torch.linalg.vector_norm(vec, dim=-1, keepdim=True)
    ok = norm.squeeze(-1) > 1e-6
    return torch.where(ok.unsqueeze(-1), vec / norm.clamp_min(1e-6), torch.zeros_like(vec)), ok


def protein_backbone_frames(protein: Mapping[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build SE(3) frames [N_p, 3, 3] from safe backbone N(0), CA(1), C(2)."""
    c, m = protein["coords"], protein["atom_mask"].bool()
    origin = c[:, 1]
    e1, v1 = _safe_normalize(c[:, 2] - origin)
    raw2 = c[:, 0] - origin
    e2, v2 = _safe_normalize(raw2 - (raw2 * e1).sum(-1, keepdim=True) * e1)
    e3 = torch.linalg.cross(e1, e2, dim=-1)
    valid = m[:, 0] & m[:, 1] & m[:, 2] & v1 & v2
    frame = torch.stack([e1, e2, e3], dim=-1)
    frame = torch.where(valid[:, None, None], frame, torch.zeros_like(frame))
    return origin, frame, valid


def rna_sugar_frames(rna: Mapping[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build SE(3) frames [N_r, 3, 3] from safe sugar atoms O4'(10), C2'(13), C1'(15).

    Fallback to C4'(9), P(6), C1'(15) when O4' or C2' is missing so partial
    crystal riboses retain a valid frame.
    """
    c, m = rna["coords"], rna["atom_mask"].bool()
    origin = c[:, 15]
    sugar_ok = m[:, 15] & m[:, 10] & m[:, 13]
    e1_s, v1_s = _safe_normalize(origin - 0.5 * (c[:, 10] + c[:, 13]))
    lat_s = c[:, 13] - c[:, 10]
    e2_s, v2_s = _safe_normalize(lat_s - (lat_s * e1_s).sum(-1, keepdim=True) * e1_s)
    ok_s = sugar_ok & v1_s & v2_s

    fb_ok = m[:, 15] & m[:, 9] & m[:, 6]
    e1_f, v1_f = _safe_normalize(origin - c[:, 9])
    lat_f = c[:, 6] - origin
    e2_f, v2_f = _safe_normalize(lat_f - (lat_f * e1_f).sum(-1, keepdim=True) * e1_f)
    ok_f = fb_ok & v1_f & v2_f

    e1 = torch.where(ok_s[:, None], e1_s, e1_f)
    e2 = torch.where(ok_s[:, None], e2_s, e2_f)
    valid = ok_s | ok_f
    e3 = torch.linalg.cross(e1, e2, dim=-1)
    frame = torch.stack([e1, e2, e3], dim=-1)
    frame = torch.where(valid[:, None, None], frame, torch.zeros_like(frame))
    return origin, frame, valid


def virtual_cb(protein: Mapping[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    c, m = protein["coords"], protein["atom_mask"].bool()
    n, ca, co = c[:, 0], c[:, 1], c[:, 2]
    b = ca - n
    d = co - ca
    a = torch.linalg.cross(b, d, dim=-1)
    cb = -0.58273431 * a + 0.56802827 * b - 0.54067466 * d + ca
    return cb, m[:, 0] & m[:, 1] & m[:, 2]


