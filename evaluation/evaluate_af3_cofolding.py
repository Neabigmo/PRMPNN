"""Evaluate AlphaFold 3 single-sequence co-folding metrics (ipTM, iPAE, complex & interface scRMSD)."""
import argparse
import json
from pathlib import Path
import numpy as np


def parse_cif_backbone(cif_path: Path) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Extract Chain A (protein CA) and Chain B (RNA C1') 1-based residue coordinates from AF3 ModelCIF."""
    prot_ca, rna_c1 = {}, {}
    lines = cif_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    col_names = []
    in_atom_loop = False
    for i, line in enumerate(lines):
        s = line.strip()
        if s == "loop_":
            col_names = []
            in_atom_loop = False
            continue
        if s.startswith("_atom_site."):
            col_names.append(s.split(".", 1)[1].strip())
            in_atom_loop = True
            continue
        if in_atom_loop and col_names:
            if not s or s.startswith("#") or s.startswith("_") or s == "loop_":
                in_atom_loop = False
                continue
            parts = s.split()
            if len(parts) < len(col_names):
                continue
            rec = dict(zip(col_names, parts))
            chain = rec.get("auth_asym_id") or rec.get("label_asym_id")
            atom = rec.get("auth_atom_id", "").strip('"') or rec.get("label_atom_id", "").strip('"')
            seq_id = int(rec.get("label_seq_id") or rec.get("auth_seq_id"))
            xyz = np.array([float(rec["Cartn_x"]), float(rec["Cartn_y"]), float(rec["Cartn_z"])], dtype=np.float64)
            if chain == "A" and atom == "CA":
                prot_ca[seq_id - 1] = xyz
            elif chain == "B" and atom == "C1'":
                rna_c1[seq_id - 1] = xyz
    return prot_ca, rna_c1


def kabsch_rmsd(P: np.ndarray, Q: np.ndarray) -> float:
    """Optimal rigid-body superposition RMSD (Angstrom) between point sets P and Q [N, 3]."""
    if len(P) < 3:
        return float("nan")
    Pc = P - P.mean(axis=0, keepdims=True)
    Qc = Q - Q.mean(axis=0, keepdims=True)
    H = Pc.T @ Qc
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(U @ Vt))
    R = U @ np.diag([1.0, 1.0, d]) @ Vt
    diff = (Pc @ R) - Qc
    return float(np.sqrt((diff * diff).sum(axis=-1).mean()))


def kabsch_align(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Superimpose P onto Q and return aligned coordinates."""
    p_mu, q_mu = P.mean(axis=0, keepdims=True), Q.mean(axis=0, keepdims=True)
    Pc, Qc = P - p_mu, Q - q_mu
    U, _, Vt = np.linalg.svd(Pc.T @ Qc)
    d = np.sign(np.linalg.det(U @ Vt))
    R = U @ np.diag([1.0, 1.0, d]) @ Vt
    return Pc @ R + q_mu


def evaluate_af3_directory(panel_path: Path, outputs_root: Path, out_json: Path, checkpoint: Path | None = None) -> dict:
    panel = json.loads(panel_path.read_text(encoding="utf-8"))
    by_name = {}
    for summary_file in outputs_root.rglob("*_summary_confidences.json"):
        if "seed-" in str(summary_file.parent.name):
            continue
        stem = summary_file.name[: -len("_summary_confidences.json")]
        cif_file = summary_file.parent / f"{stem}_model.cif"
        if cif_file.exists():
            by_name[stem] = (summary_file, cif_file)

    conditions = [
        "native",
        "prior_interface_region", "nampnn_interface_region", "prmpnn_interface_region",
        "prior_global", "nampnn_global", "prmpnn_global",
    ]
    records = []
    aligned_traces = {}

    for entry in panel:
        cid = entry["complex_id"]
        slug = cid.lower().replace("-", "_")
        p_xyz_ref = np.asarray(entry["p_ca_xyz"], dtype=np.float64)
        p_ok = np.asarray(entry["p_ca_valid"], dtype=bool)
        r_xyz_ref = np.asarray(entry["r_c1_xyz"], dtype=np.float64)
        r_ok = np.asarray(entry["r_c1_valid"], dtype=bool)
        p_if = np.asarray(entry["p_iface_mask"], dtype=bool)
        r_if = np.asarray(entry["r_iface_mask"], dtype=bool)

        comp_res = {"complex_id": cid, "component_id": entry["component_id"],
                    "L_protein": entry["L_protein"], "L_rna": entry["L_rna"], "conditions": {}}
        for cond in conditions:
            key = f"{slug}__{cond}"
            if key not in by_name:
                continue
            sum_f, cif_f = by_name[key]
            conf = json.loads(sum_f.read_text(encoding="utf-8"))
            p_pred_map, r_pred_map = parse_cif_backbone(cif_f)

            p_idx = [i for i in range(len(p_xyz_ref)) if p_ok[i] and i in p_pred_map]
            r_idx = [j for j in range(len(r_xyz_ref)) if r_ok[j] and j in r_pred_map]
            if len(p_idx) < 5 or len(r_idx) < 3:
                continue

            P_prot = np.stack([p_pred_map[i] for i in p_idx])
            Q_prot = p_xyz_ref[p_idx]
            P_rna = np.stack([r_pred_map[j] for j in r_idx])
            Q_rna = r_xyz_ref[r_idx]

            P_all = np.concatenate([P_prot, P_rna], axis=0)
            Q_all = np.concatenate([Q_prot, Q_rna], axis=0)
            complex_rmsd = kabsch_rmsd(P_all, Q_all)
            prot_rmsd = kabsch_rmsd(P_prot, Q_prot)
            rna_rmsd = kabsch_rmsd(P_rna, Q_rna)

            p_if_idx = [i for i in p_idx if p_if[i]]
            r_if_idx = [j for j in r_idx if r_if[j]]
            P_if = np.concatenate([np.stack([p_pred_map[i] for i in p_if_idx]),
                                   np.stack([r_pred_map[j] for j in r_if_idx])], axis=0)
            Q_if = np.concatenate([p_xyz_ref[p_if_idx], r_xyz_ref[r_if_idx]], axis=0)
            iface_rmsd = kabsch_rmsd(P_if, Q_if)

            pae_mat = conf.get("chain_pair_pae_min", [[0.0, 30.0], [30.0, 0.0]])
            ipae_min = 0.5 * (float(pae_mat[0][1]) + float(pae_mat[1][0]))

            comp_res["conditions"][cond] = {
                "iptm": float(conf["iptm"]),
                "ptm": float(conf["ptm"]),
                "ranking_score": float(conf["ranking_score"]),
                "ipae_min": round(ipae_min, 3),
                "has_clash": float(conf.get("has_clash", 0.0)),
                "complex_scrmsd": round(complex_rmsd, 3),
                "interface_irmsd": round(iface_rmsd, 3),
                "protein_rmsd": round(prot_rmsd, 3),
                "rna_rmsd": round(rna_rmsd, 3),
            }
            if cond == "prmpnn_interface_region":
                aligned = kabsch_align(P_all, Q_all)
                aligned_traces[cid] = {
                    "p_ca_aligned": np.round(aligned[: len(P_prot)], 3).tolist(),
                    "r_c1_aligned": np.round(aligned[len(P_prot) :], 3).tolist(),
                    "p_indices": p_idx,
                    "r_indices": r_idx,
                }
        if comp_res["conditions"]:
            records.append(comp_res)

    # Compute paired summary across complete complexes
    rng = np.random.default_rng(20261213)
    summary = {}
    for cond in conditions:
        vals = [r["conditions"][cond] for r in records if cond in r["conditions"]]
        if not vals:
            continue
        summary[cond] = {
            "n_complexes": len(vals),
            "mean_iptm": round(float(np.mean([v["iptm"] for v in vals])), 4),
            "median_iptm": round(float(np.median([v["iptm"] for v in vals])), 4),
            "mean_ranking_score": round(float(np.mean([v["ranking_score"] for v in vals])), 4),
            "mean_ipae_min": round(float(np.mean([v["ipae_min"] for v in vals])), 3),
            "mean_interface_irmsd": round(float(np.mean([v["interface_irmsd"] for v in vals])), 3),
            "median_interface_irmsd": round(float(np.median([v["interface_irmsd"] for v in vals])), 3),
            "mean_complex_scrmsd": round(float(np.mean([v["complex_scrmsd"] for v in vals])), 3),
            "high_conf_iptm_ge_050_pct": round(100.0 * float(np.mean([v["iptm"] >= 0.50 for v in vals])), 2),
            "irmsd_le_25A_pct": round(100.0 * float(np.mean([v["interface_irmsd"] <= 2.50 for v in vals])), 2),
        }

    # Paired bootstrap deltas for PRMPNN vs Prior and vs NA-MPNN
    paired_comparisons = {}
    for scope in ("interface_region", "global"):
        c_pr = f"prior_{scope}"
        c_na = f"nampnn_{scope}"
        c_md = f"prmpnn_{scope}"
        common = [r for r in records if all(k in r["conditions"] for k in (c_pr, c_na, c_md))]
        if common:
            for ref_name, ref_key in (("vs_frozen_prior", c_pr), ("vs_nampnn_same_data", c_na)):
                d_iptm = np.array([r["conditions"][c_md]["iptm"] - r["conditions"][ref_key]["iptm"] for r in common])
                d_ipae = np.array([r["conditions"][c_md]["ipae_min"] - r["conditions"][ref_key]["ipae_min"] for r in common])
                d_irmsd = np.array([r["conditions"][c_md]["interface_irmsd"] - r["conditions"][ref_key]["interface_irmsd"] for r in common])
                idx = rng.integers(0, len(common), size=(2000, len(common)))
                paired_comparisons[f"{scope}_{ref_name}"] = {
                    "n_paired": len(common),
                    "delta_iptm": round(float(d_iptm.mean()), 4),
                    "delta_iptm_ci95": [round(float(x), 4) for x in np.quantile(d_iptm[idx].mean(1), [0.025, 0.975])],
                    "iptm_wins": int((d_iptm > 1e-4).sum()),
                    "iptm_losses": int((d_iptm < -1e-4).sum()),
                    "delta_ipae_min": round(float(d_ipae.mean()), 3),
                    "delta_interface_irmsd": round(float(d_irmsd.mean()), 3),
                    "irmsd_wins": int((d_irmsd < -1e-3).sum()),
                    "irmsd_losses": int((d_irmsd > 1e-3).sum()),
                }

    out_payload = {
        "split": "test",
        "split": "test",
        "protocol": "AlphaFold 3 single-sequence template-free co-folding across 20 independent Test clusters",
        "n_complexes_evaluated": len(records),
        "summary": summary,
        "paired_comparisons": paired_comparisons,
        "records": records,
        "aligned_prmpnn_traces": aligned_traces,
    }
    if checkpoint is not None:
        import hashlib
        out_payload["checkpoint"] = str(checkpoint)
        out_payload["checkpoint_sha256"] = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    return out_payload


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel", type=Path, required=True)
    p.add_argument("--outputs-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, default=None,
                   help="Checkpoint whose designed sequences were folded; recorded as provenance")
    a = p.parse_args()
    res = evaluate_af3_directory(a.panel, a.outputs_root, a.output, a.checkpoint)
    print(json.dumps({"evaluated": res["n_complexes_evaluated"], "summary": res["summary"],
                      "paired": res["paired_comparisons"]}, indent=2))
