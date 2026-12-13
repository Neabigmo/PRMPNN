"""Render ray-traced 3D molecular views with PyMOL for Figure 1 and Figure 6.

Usage:
    pymol -cq visualization/render_pymol_structures.py -- --crystal-dir path/to/cifs --af3-dir path/to/af3_cifs
"""
import argparse
import math
from pathlib import Path


def apply_publication_style(cmd):
    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 1)
    cmd.set("ray_trace_mode", 1)
    cmd.set("ray_trace_gain", 0.08)
    cmd.set("ray_trace_color", "gray20")
    cmd.set("antialias", 2)
    cmd.set("ambient", 0.38)
    cmd.set("direct", 0.65)
    cmd.set("reflect", 0.35)
    cmd.set("spec_reflect", 0.30)
    cmd.set("spec_power", 80)
    cmd.set("ray_shadows", 0)
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("cartoon_smooth_loops", 1)
    cmd.set("cartoon_nucleic_acid_mode", 4)
    cmd.set("stick_radius", 0.19)
    cmd.set("dash_gap", 0.28)
    cmd.set("dash_length", 0.22)
    cmd.set("dash_radius", 0.08)
    cmd.set("dash_color", "tv_orange")
    cmd.set("depth_cue", 0)
    cmd.set_color("prot_slate", [0.27, 0.48, 0.78])
    cmd.set_color("prot_light", [0.68, 0.81, 0.96])
    cmd.set_color("rna_coral", [0.86, 0.33, 0.29])
    cmd.set_color("rna_light", [0.96, 0.69, 0.65])
    cmd.set_color("af3_teal", [0.08, 0.62, 0.55])
    cmd.set_color("rep_blue", [0.11, 0.34, 0.82])
    cmd.set_color("rep_red", [0.82, 0.14, 0.18])
    cmd.set_color("po4_gold", [0.90, 0.58, 0.08])


def match_atom(cmd, obj_name: str, atom_name: str, xyz: tuple[float, float, float]):
    model = cmd.get_model(f"{obj_name} and name {atom_name}")
    best = min(model.atom, key=lambda a: math.dist(a.coord, xyz))
    return best.chain, best.resi, best.resn


def render_all(crystal_dir: Path, af3_dir: Path, out_dir: Path):
    from pymol import cmd
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Complex overview & bare-backbone input for Figure 1
    cmd.reinitialize()
    apply_publication_style(cmd)
    cmd.load(str(crystal_dir / "7ACT-assembly1.cif"), "cx")
    cmd.remove("solvent or hetatm")
    cmd.hide("everything")
    cmd.show("cartoon", "cx")
    cmd.color("prot_slate", "cx and polymer.protein")
    cmd.color("rna_coral", "cx and polymer.nucleic")
    cmd.select("iface", "byres ((cx and polymer.protein within 4.5 of polymer.nucleic) or (cx and polymer.nucleic within 4.5 of polymer.protein))")
    cmd.show("sticks", "iface and not name H*")
    cmd.orient("iface")
    cmd.zoom("cx", buffer=1.5)
    cmd.turn("y", 18); cmd.turn("x", -10)
    cmd.ray(1500, 1200)
    cmd.png(str(out_dir / "fig1_complex_overview.png"))

    cmd.reinitialize()
    apply_publication_style(cmd)
    cmd.load(str(crystal_dir / "7ACT-assembly1.cif"), "cx")
    cmd.remove("solvent or hetatm")
    c_a, r_i, _ = match_atom(cmd, "cx", "CA", (25.724, 39.493, 22.471))
    cmd.remove(f"not (byres (cx within 10.0 of (chain {c_a} and resi {r_i})))")
    cmd.remove("polymer.protein and not name N+CA+C+O")
    cmd.remove("polymer.nucleic and not name P+OP1+OP2+O5'+C5'+C4'+O4'+C3'+O3'+C2'+O2'+C1'")
    cmd.show("cartoon", "polymer.protein")
    cmd.show("sticks", "all")
    cmd.orient("all"); cmd.zoom("all", buffer=0.8); cmd.turn("y", 15)
    cmd.ray(1200, 950)
    cmd.png(str(out_dir / "fig1_backbone_only.png"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--crystal-dir", type=Path, required=True)
    p.add_argument("--af3-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parents[1] / "figures/renders")
    args = p.parse_args()
    render_all(args.crystal_dir, args.af3_dir, args.out_dir)
