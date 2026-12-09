"""Comprehensive provenance, outlier, and benchmark-comparison analyzer for DeepPhys reports."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np

V5_REF = {
    "protein_only/protein": (0.13, [-0.28, 0.59]),
    "rna_only/rna": (1.26, [-0.18, 3.15]),
    "joint/protein": (0.57, [0.22, 1.09]),
    "joint/rna": (2.63, [-0.56, 7.82]),
}


def analyze(report_path: str) -> None:
    d = json.loads(Path(report_path).read_text())
    print(f"=== REPORT: {report_path} ===")
    print("selected_epochs:", d.get("selected_epochs"))
    print("gate_global_ci_passed:", d.get("bilateral_global_ci_gate_passed"),
          "| gate_iface5A_ci_passed:", d.get("bilateral_iface5A_ci_gate_passed"))

    hf = d["held_free"]
    rows = d["held_rows"]
    for cond in ("protein_only/protein", "rna_only/rna", "joint/protein", "joint/rna"):
        v = hf[cond]
        c_rows = [r for r in rows if f"{r['task']}/{r['side']}" == cond]
        g_arr = np.array([r["global_delta_pp"] for r in c_rows])
        i_arr = np.array([r["iface_5A_delta_pp"] for r in c_rows if r["iface_5A_design"] > 0])
        pos_c = int((g_arr > 0).sum())
        neg_c = int((g_arr < 0).sum())
        worst3 = np.sort(g_arr)[:3].round(2).tolist()
        best3 = np.sort(g_arr)[-3:][::-1].round(2).tolist()
        ref_m, ref_ci = V5_REF[cond]
        print(
            f"\n[{cond}]\n"
            f"  5A Interface : {v['iface_5A_macro_delta_pp']:+.3f} pp "
            f"CI [{v['iface_5A_bootstrap_95ci_pp'][0]:+.3f}, {v['iface_5A_bootstrap_95ci_pp'][1]:+.3f}] "
            f"| rep/reg {v['iface_5A_repairs']}/{v['iface_5A_regressions']} "
            f"| median {float(np.median(i_arr)):+.2f} pp\n"
            f"  Global Chain : {v['macro_delta_pp']:+.3f} pp "
            f"CI [{v['component_bootstrap_95ci_pp'][0]:+.3f}, {v['component_bootstrap_95ci_pp'][1]:+.3f}] "
            f"| rep/reg {v['repairs']}/{v['regressions']} (v5 ref {ref_m:+.2f} {ref_ci})\n"
            f"  Provenance   : direct_env {v['direct_env_repairs']}/{v['direct_env_regressions']} "
            f"| cascade_non_iface {v['cascade_no_env_repairs']}/{v['cascade_no_env_regressions']}\n"
            f"  Components   : +{pos_c} / -{neg_c} / ={len(g_arr)-pos_c-neg_c} "
            f"| worst3 {worst3} | best3 {best3}"
        )


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        if Path(arg).exists():
            analyze(arg)
