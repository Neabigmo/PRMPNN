"""Best-practice structural biology PyMOL renderer:
- Translucent molecular surface + clean ribbon for global views (zero stick clutter)
- Continuous single-segment bare-backbone view for Figure 1b
- Ruthlessly decluttered ball-and-stick pocket close-ups (only the 4-5 interacting actors + exact pairwise H-bonds)
- Exports exact 3D->2D projected normalized image coordinates via cmd.get_view() for pinpoint vector callouts.
"""
import json
import math
from pathlib import Path
import numpy as np
import pymol
from pymol import cmd

ROOT = Path(__file__).resolve().parents[1]
CRYSTAL = ROOT / "data/raw_structures"
OUT = ROOT / "figures/renders"
OUT.mkdir(parents=True, exist_ok=True)


def setup_clean_style():
    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 1)
    cmd.set("ray_trace_mode", 1)           # Subtle cel contour + smooth shading
    cmd.set("ray_trace_gain", 0.03)        # Very gentle outline, never heavy black ink
    cmd.set("ray_trace_color", "gray35")
    cmd.set("antialias", 2)
    cmd.set("ambient", 0.44)
    cmd.set("direct", 0.60)
    cmd.set("reflect", 0.30)
    cmd.set("spec_reflect", 0.22)
    cmd.set("spec_power", 90)
    cmd.set("ray_shadows", 0)
    cmd.set("depth_cue", 0)
    cmd.set("orthoscopic", 1)              # Orthographic camera: clean geometry & exact linear 2D projection!

    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("cartoon_smooth_loops", 1)
    cmd.set("cartoon_oval_length", 1.05)
    cmd.set("cartoon_oval_width", 0.22)
    cmd.set("cartoon_loop_radius", 0.17)
    cmd.set("cartoon_tube_radius", 0.34)
    cmd.set("cartoon_nucleic_acid_mode", 4)
    cmd.set("surface_quality", 1)

    # Standard structural biology CPK + chain palette
    cmd.set_color("prot_surf", [0.85, 0.91, 0.98])
    cmd.set_color("prot_ribbon", [0.32, 0.53, 0.78])
    cmd.set_color("prot_ghost", [0.78, 0.85, 0.93])
    cmd.set_color("rna_ribbon", [0.87, 0.38, 0.27])
    cmd.set_color("rna_ghost", [0.93, 0.78, 0.73])

    # Focal repaired carbon colors (distinct from N=blue and O=red!)
    cmd.set_color("c_repaired_prot", [0.09, 0.62, 0.54])   # Crisp emerald-teal carbons for repaired protein
    cmd.set_color("c_partner_prot", [0.62, 0.70, 0.80])    # Muted slate-gray carbons for context sidechains
    cmd.set_color("c_repaired_rna", [0.93, 0.55, 0.12])    # Warm amber-gold carbons for repaired RNA base
    cmd.set_color("c_backbone_rna", [0.86, 0.76, 0.68])    # Soft warm tan for ribose carbons
    cmd.set_color("n_cobalt", [0.14, 0.36, 0.86])          # Cobalt blue N
    cmd.set_color("o_crimson", [0.86, 0.18, 0.24])         # Crimson red O
    cmd.set_color("p_amber", [0.95, 0.62, 0.05])           # Golden orange P
    cmd.set_color("hbond_gold", [0.88, 0.45, 0.02])


def color_cpk_custom(sel: str, carbon_color: str):
    cmd.color(carbon_color, f"({sel}) and elem C")
    cmd.color("n_cobalt", f"({sel}) and elem N")
    cmd.color("o_crimson", f"({sel}) and elem O")
    cmd.color("p_amber", f"({sel}) and elem P")
    cmd.color("yellow", f"({sel}) and elem S")


def show_ball_and_stick(sel: str, stick_r: float = 0.19, sphere_s: float = 0.23):
    cmd.show("sticks", f"({sel}) and not name H*")
    cmd.show("spheres", f"({sel}) and not name H*")
    cmd.set("stick_radius", stick_r, sel)
    cmd.set("sphere_scale", sphere_s, sel)


def atom_xyz(sel: str) -> np.ndarray:
    m = cmd.get_model(sel)
    pts = np.array([a.coord for a in m.atom], dtype=float)
    return pts.mean(axis=0)


def project_3d_to_norm_uv(xyz: np.ndarray, width: int, height: int) -> tuple[float, float]:
    """Project 3D world coord to normalized [0, 1] x [0, 1] image coords (origin bottom-left) in orthoscopic mode."""
    v = cmd.get_view()
    R = np.array([[v[0], v[1], v[2]],
                  [v[3], v[4], v[5]],
                  [v[6], v[7], v[8]]], dtype=float)
    cam_pos = np.array([v[9], v[10], v[11]], dtype=float)
    origin = np.array([v[12], v[13], v[14]], dtype=float)
    fov = float(v[17]) if len(v) > 17 and v[17] > 0 else 20.0
    # In PyMOL view matrix: p_cam = R.T @ (xyz - origin) + cam_pos  (wait: R columns or rows? Let's test on origin!)
    # Note: PyMOL transforms world x -> R_view * (x - origin) + cam_pos where R_view = R.T
    p_cam = R.T @ (xyz - origin) + cam_pos
    dist = abs(cam_pos[2])
    half_h = dist * math.tan(math.radians(fov / 2.0))
    half_w = half_h * (width / height)
    u = 0.5 + (p_cam[0] / (2.0 * half_w))
    v_norm = 0.5 + (p_cam[1] / (2.0 * half_h))
    return round(float(u), 4), round(float(v_norm), 4)


def match_res(obj: str, aname: str, target_xyz: tuple[float, float, float]) -> tuple[str, str, str]:
    m = cmd.get_model(f"{obj} and name {aname}")
    b = min(m.atom, key=lambda a: math.dist(a.coord, target_xyz))
    return b.chain, b.resi, b.resn


def set_plane_camera(p_center: np.ndarray, p_left: np.ndarray, p_right: np.ndarray, zoom_span: float):
    """Align camera so p_left is on the left, p_right is on the right, and the triangle lies flat in screen plane!"""
    ex = p_right - p_left
    ex = ex / (np.linalg.norm(ex) + 1e-8)
    v_up_hint = (p_center - 0.5 * (p_left + p_right))
    if np.linalg.norm(v_up_hint - np.dot(v_up_hint, ex) * ex) < 0.5:
        v_up_hint = np.array([0.0, 1.0, 0.0])
    ez = np.cross(ex, v_up_hint)
    if np.linalg.norm(ez) < 1e-6:
        ez = np.cross(ex, np.array([0.0, 0.0, 1.0]))
    ez = ez / np.linalg.norm(ez)
    ey = np.cross(ez, ex)
    ey = ey / np.linalg.norm(ey)

    # PyMOL get_view() stores R where columns of R are camera X, Y, Z axes in world coordinates!
    R = np.column_stack([ex, ey, ez])
    fov = 20.0
    dist = zoom_span / (2.0 * math.tan(math.radians(fov / 2.0)))
    view = (
        float(R[0, 0]), float(R[0, 1]), float(R[0, 2]),
        float(R[1, 0]), float(R[1, 1]), float(R[1, 2]),
        float(R[2, 0]), float(R[2, 1]), float(R[2, 2]),
        0.0, 0.0, -float(dist),
        float(p_center[0]), float(p_center[1]), float(p_center[2]),
        float(dist - 16.0), float(dist + 16.0), -float(fov),
    )
    cmd.set_view(view)


def render_all():
    meta = {}

    # =========================================================================
    # 1. FIGURE 1A: Clean Translucent Protein Pocket Surface + Smooth RNA Ribbon
    #    (Separate closed protein object -> zero cut holes or gray patches!)
    # =========================================================================
    cmd.reinitialize()
    setup_clean_style()
    cmd.set("ray_trace_mode", 0)
    cmd.set("two_sided_lighting", 1)
    cmd.set("transparency_mode", 2)
    cmd.load(str(CRYSTAL / "7ACT-assembly1.cif"), "cx")
    cmd.remove("solvent or hetatm")
    cmd.create("prot_obj", "cx and polymer.protein")
    cmd.create("rna_obj", "cx and polymer.nucleic")
    cmd.delete("cx")
    cmd.hide("everything")

    cmd.show("cartoon", "prot_obj")
    cmd.color("prot_ribbon", "prot_obj")
    cmd.show("surface", "prot_obj")
    cmd.set("surface_color", "prot_surf", "prot_obj")
    cmd.set("transparency", 0.62, "prot_obj")

    cmd.show("cartoon", "rna_obj")
    cmd.set("cartoon_ring_mode", 3, "rna_obj")
    cmd.color("rna_ribbon", "rna_obj")

    cmd.orient("prot_obj or rna_obj")
    cmd.turn("y", 25)
    cmd.turn("x", -12)
    cmd.zoom("prot_obj or rna_obj", buffer=2.2)
    cmd.clip("slab", 100)
    cmd.ray(1500, 1150)
    cmd.png(str(OUT / "fig1_complex_overview.png"))

    # =========================================================================
    # 2. FIGURE 1B: Continuous Single-Segment Bare Backbone Input
    #    (One smooth 5-res beta-strand facing one smooth 4-nt sugar-PO4 strand!)
    # =========================================================================
    cmd.reinitialize()
    setup_clean_style()
    cmd.load(str(CRYSTAL / "7ACT-assembly1.cif"), "cx")
    cmd.remove("solvent or hetatm")
    c_p, r_p, _ = match_res("cx", "CA", (25.724, 39.493, 22.471))   # A 92
    c_r, r_r, _ = match_res("cx", "C1'", (29.533, 42.249, 27.852))  # B 3

    ri_p, ri_r = int(r_p), int(r_r)
    keep_sel = f"(chain {c_p} and resi {ri_p-1}-{ri_p+3}) or (chain {c_r} and resi {ri_r}-{ri_r+3})"
    cmd.remove(f"not ({keep_sel})")
    # Strip all sidechains (keep CB only as virtual CB* direction stub!) & strip all nucleobase rings!
    cmd.remove("polymer.protein and not name N+CA+C+O+CB")
    cmd.remove("polymer.nucleic and not name P+OP1+OP2+O5'+C5'+C4'+O4'+C3'+O3'+C2'+O2'+C1'")

    cmd.hide("everything")
    cmd.show("cartoon", "polymer.protein")
    cmd.set("cartoon_transparency", 0.55, "polymer.protein")
    cmd.color("prot_ghost", "polymer.protein")

    show_ball_and_stick("polymer.protein and name N+CA+C+O+CB", stick_r=0.17, sphere_s=0.21)
    show_ball_and_stick("polymer.nucleic", stick_r=0.18, sphere_s=0.22)
    color_cpk_custom("polymer.protein", "prot_ribbon")
    cmd.color("deepteal", "polymer.protein and name CB")
    cmd.set("sphere_scale", 0.28, "polymer.protein and name CB")
    color_cpk_custom("polymer.nucleic", "c_backbone_rna")
    cmd.set("sphere_scale", 0.30, "elem P")

    p_left = atom_xyz(f"chain {c_p} and resi {ri_p+1} and name CA")
    p_right = atom_xyz(f"chain {c_r} and resi {ri_r+1} and name C1'")
    p_mid = 0.5 * (p_left + p_right)
    set_plane_camera(p_mid, p_left, p_right, zoom_span=17.5)
    cmd.ray(1350, 1000)
    cmd.png(str(OUT / "fig1_backbone_only.png"))

    # =========================================================================
    # 3. CASE A (7ACT): Global Cleft Overview + Flat-Plane Atomic Close-Up
    # =========================================================================
    cmd.reinitialize()
    setup_clean_style()
    cmd.set("ray_trace_mode", 0)
    cmd.set("two_sided_lighting", 1)
    cmd.set("transparency_mode", 2)
    cmd.load(str(CRYSTAL / "7ACT-assembly1.cif"), "m")
    cmd.remove("solvent or hetatm")
    cmd.create("prot_s", "m and polymer.protein")
    cmd.hide("everything")

    cmd.show("cartoon", "m and polymer.protein")
    cmd.color("prot_ghost", "m and polymer.protein")
    cmd.show("surface", "prot_s")
    cmd.set("surface_color", "prot_surf", "prot_s")
    cmd.set("transparency", 0.64, "prot_s")

    cmd.show("cartoon", "m and polymer.nucleic")
    cmd.set("cartoon_ring_mode", 0, "m and polymer.nucleic")
    cmd.color("rna_ribbon", "m and polymer.nucleic")

    focal_7act = "m and ((chain A and resi 92+93) or (chain B and resi 3))"
    show_ball_and_stick(focal_7act, stick_r=0.26, sphere_s=0.36)
    color_cpk_custom("m and chain A and resi 92+93", "c_repaired_prot")
    color_cpk_custom("m and chain B and resi 3", "c_repaired_rna")

    cmd.orient("m")
    cmd.turn("y", 22)
    cmd.turn("x", -10)
    cmd.zoom("m", buffer=2.2)
    cmd.clip("slab", 100)
    W_gl, H_gl = 1350, 1100
    meta["7act_global_box"] = project_3d_to_norm_uv(atom_xyz(focal_7act), W_gl, H_gl)
    cmd.ray(W_gl, H_gl)
    cmd.png(str(OUT / "case_7act_global.png"))

    # --- 7ACT Atomic Pocket Close-Up (ONLY Arg92, Arg93, Ile94-mainchain, U3, A6-A7 PO4!) ---
    cmd.reinitialize()
    setup_clean_style()
    cmd.load(str(CRYSTAL / "7ACT-assembly1.cif"), "m")
    cmd.remove("solvent or hetatm")
    cmd.hide("everything")

    # Faint translucent ribbon context ONLY within local segment so zero background clutter!
    cmd.show("cartoon", "m and ((chain A and resi 89-96) or (chain B and resi 2-8))")
    cmd.set("cartoon_ring_mode", 0)
    cmd.color("prot_ghost", "m and polymer.protein")
    cmd.color("rna_ghost", "m and polymer.nucleic")
    cmd.set("cartoon_transparency", 0.62)

    # Show ONLY the exact interacting atoms:
    # 1. Repaired Arg92 & Arg93 (emerald-teal C, cobalt N, crimson O)
    show_ball_and_stick("m and chain A and resi 92+93", stick_r=0.20, sphere_s=0.24)
    color_cpk_custom("m and chain A and resi 92+93", "c_repaired_prot")

    # 2. Adjacent Ile94 mainchain N-CA-C-O (accepts/donates bidentate WC H-bond with U3!)
    show_ball_and_stick("m and chain A and resi 94 and name N+CA+C+O", stick_r=0.15, sphere_s=0.18)
    color_cpk_custom("m and chain A and resi 94 and name N+CA+C+O", "c_partner_prot")

    # 3. Repaired U3 nucleotide (warm amber-gold C, cobalt N, crimson O)
    show_ball_and_stick("m and chain B and resi 3", stick_r=0.21, sphere_s=0.25)
    color_cpk_custom("m and chain B and resi 3", "c_repaired_rna")

    # 4. A6-A7 sugar-phosphate group clasped by Arg92 (no base rings -> zero clutter!)
    po4_sel = "m and chain B and resi 6+7 and name P+OP1+OP2+O5'+C5'+O3'"
    show_ball_and_stick(po4_sel, stick_r=0.17, sphere_s=0.22)
    color_cpk_custom(po4_sel, "c_backbone_rna")
    cmd.set("sphere_scale", 0.30, f"({po4_sel}) and elem P")

    # Exact curated pairwise salt-bridges & bidentate H-bonds (4 clean dashes total!)
    bonds_7act = [
        ("sb1", "m and chain A and resi 92 and name NH1", "m and chain B and resi 7 and name OP2"),
        ("sb2", "m and chain A and resi 92 and name NH1", "m and chain B and resi 6 and name OP1"),
        ("hb1", "m and chain B and resi 3 and name N3", "m and chain A and resi 94 and name O"),
        ("hb2", "m and chain B and resi 3 and name O2", "m and chain A and resi 94 and name N"),
    ]
    for bname, s1, s2 in bonds_7act:
        cmd.distance(bname, s1, s2)
    cmd.hide("labels")
    cmd.set("dash_color", "hbond_gold")
    cmd.set("dash_radius", 0.085)
    cmd.set("dash_gap", 0.24)
    cmd.set("dash_length", 0.22)

    p_po4 = atom_xyz("m and chain B and resi 7 and name P")
    p_u3 = atom_xyz("m and chain B and resi 3 and name C4")
    p_mid = 0.5 * (p_po4 + p_u3) + np.array([0.0, 0.3, 0.0])
    set_plane_camera(p_mid, p_po4, p_u3, zoom_span=22.5)

    W_zm, H_zm = 1500, 1125
    meta["7act_zoom"] = {
        "arg92": project_3d_to_norm_uv(atom_xyz("m and chain A and resi 92 and name CZ"), W_zm, H_zm),
        "arg93": project_3d_to_norm_uv(atom_xyz("m and chain A and resi 93 and name CZ"), W_zm, H_zm),
        "u3": project_3d_to_norm_uv(atom_xyz("m and chain B and resi 3 and name C5"), W_zm, H_zm),
        "po4": project_3d_to_norm_uv(atom_xyz("m and chain B and resi 7 and name OP2"), W_zm, H_zm),
        "sb_mid": project_3d_to_norm_uv(0.5 * (atom_xyz("m and chain A and resi 92 and name NH1") + atom_xyz("m and chain B and resi 7 and name OP2")), W_zm, H_zm),
        "hb_mid": project_3d_to_norm_uv(0.5 * (atom_xyz("m and chain B and resi 3 and name N3") + atom_xyz("m and chain A and resi 94 and name O")), W_zm, H_zm),
    }
    cmd.ray(W_zm, H_zm)
    cmd.png(str(OUT / "case_7act_zoom.png"))

    # =========================================================================
    # 4. CASE B (1P6V): Global Cleft Overview + Flat-Plane Atomic Close-Up
    # =========================================================================
    cmd.reinitialize()
    setup_clean_style()
    cmd.set("ray_trace_mode", 0)
    cmd.set("two_sided_lighting", 1)
    cmd.set("transparency_mode", 2)
    cmd.load(str(CRYSTAL / "1P6V-assembly1.cif"), "m")
    cmd.remove("solvent or hetatm")
    cmd.create("prot_s", "m and polymer.protein")
    cmd.hide("everything")

    cmd.show("cartoon", "m and polymer.protein")
    cmd.color("prot_ghost", "m and polymer.protein")
    cmd.show("surface", "prot_s")
    cmd.set("surface_color", "prot_surf", "prot_s")
    cmd.set("transparency", 0.64, "prot_s")

    cmd.show("cartoon", "m and polymer.nucleic")
    cmd.set("cartoon_ring_mode", 0, "m and polymer.nucleic")
    cmd.color("rna_ribbon", "m and polymer.nucleic")

    focal_1p6v = "m and ((chain A and resi 31+33) or (chain B and resi 40))"
    show_ball_and_stick(focal_1p6v, stick_r=0.26, sphere_s=0.36)
    color_cpk_custom("m and chain A and resi 31+33", "c_repaired_prot")
    color_cpk_custom("m and chain B and resi 40", "c_repaired_rna")

    cmd.orient("m")
    cmd.turn("y", -28)
    cmd.zoom("m", buffer=2.2)
    cmd.clip("slab", 100)
    meta["1p6v_global_box"] = project_3d_to_norm_uv(atom_xyz(focal_1p6v), W_gl, H_gl)
    cmd.ray(W_gl, H_gl)
    cmd.png(str(OUT / "case_1p6v_global.png"))

    # --- 1P6V Atomic Pocket Close-Up (ONLY Leu31, Gly33, C40, Arg40, Asn116, C42-PO4!) ---
    cmd.reinitialize()
    setup_clean_style()
    cmd.load(str(CRYSTAL / "1P6V-assembly1.cif"), "m")
    cmd.remove("solvent or hetatm")
    cmd.hide("everything")

    cmd.show("cartoon", "m and ((chain A and resi 29-42) or (chain B and resi 38-43))")
    cmd.set("cartoon_ring_mode", 0)
    cmd.color("prot_ghost", "m and polymer.protein")
    cmd.color("rna_ghost", "m and polymer.nucleic")
    cmd.set("cartoon_transparency", 0.65)

    # 1. Repaired Leu31 & Gly33 (emerald-teal C; highlight Gly33 CA sphere at 2.4 A PO4 turn!)
    show_ball_and_stick("m and chain A and resi 31+33", stick_r=0.20, sphere_s=0.24)
    color_cpk_custom("m and chain A and resi 31+33", "c_repaired_prot")
    cmd.set("sphere_scale", 0.36, "m and chain A and resi 33 and name CA")

    # 2. Repaired Cytosine C40 (warm amber-gold C)
    show_ball_and_stick("m and chain B and resi 40", stick_r=0.21, sphere_s=0.25)
    color_cpk_custom("m and chain B and resi 40", "c_repaired_rna")

    # 3. Context H-bond partners of C40: Arg40 sidechain + Asn116 mainchain O + C42 PO4
    ctx_prot = "(m and chain A and resi 40 and not name H*) or (m and chain A and resi 116 and name C+O+CA)"
    show_ball_and_stick(ctx_prot, stick_r=0.15, sphere_s=0.18)
    color_cpk_custom(ctx_prot, "c_partner_prot")

    ctx_rna = "m and chain B and resi 42 and name P+OP1+OP2+O5'+C5'"
    show_ball_and_stick(ctx_rna, stick_r=0.16, sphere_s=0.21)
    color_cpk_custom(ctx_rna, "c_backbone_rna")
    cmd.set("sphere_scale", 0.29, f"({ctx_rna}) and elem P")

    # Exact curated pairwise contacts (tri-dentate C40 recognition + Gly33-PO4 close approach!)
    bonds_1p6v = [
        ("hb_c1", "m and chain B and resi 40 and name O2", "m and chain A and resi 40 and name NE"),
        ("hb_c2", "m and chain B and resi 40 and name N3", "m and chain A and resi 40 and name NH2"),
        ("hb_c3", "m and chain B and resi 40 and name N4", "m and chain A and resi 116 and name O"),
        ("pinch_g", "m and chain A and resi 33 and name N", "m and chain B and resi 42 and name OP1"),
    ]
    for bname, s1, s2 in bonds_1p6v:
        cmd.distance(bname, s1, s2)
    cmd.hide("labels")
    cmd.set("dash_color", "hbond_gold")
    cmd.set("dash_radius", 0.085)
    cmd.set("dash_gap", 0.24)
    cmd.set("dash_length", 0.22)

    p_l31 = atom_xyz("m and chain A and resi 31 and name CG")
    p_c40 = atom_xyz("m and chain B and resi 40 and name C4")
    p_g33 = atom_xyz("m and chain A and resi 33 and name CA")
    p_mid2 = (p_l31 + p_c40 + p_g33) / 3.0
    set_plane_camera(p_mid2, p_l31, p_c40, zoom_span=22.0)
    cmd.turn("y", 36)
    cmd.turn("x", -10)

    meta["1p6v_zoom"] = {
        "leu31": project_3d_to_norm_uv(atom_xyz("m and chain A and resi 31 and name CD1"), W_zm, H_zm),
        "gly33": project_3d_to_norm_uv(p_g33, W_zm, H_zm),
        "c40": project_3d_to_norm_uv(atom_xyz("m and chain B and resi 40 and name C5"), W_zm, H_zm),
        "arg40": project_3d_to_norm_uv(atom_xyz("m and chain A and resi 40 and name CZ"), W_zm, H_zm),
        "c42_po4": project_3d_to_norm_uv(atom_xyz("m and chain B and resi 42 and name P"), W_zm, H_zm),
        "hb_arg": project_3d_to_norm_uv(0.5 * (atom_xyz("m and chain B and resi 40 and name O2") + atom_xyz("m and chain A and resi 40 and name NE")), W_zm, H_zm),
        "hb_asn": project_3d_to_norm_uv(0.5 * (atom_xyz("m and chain B and resi 40 and name N4") + atom_xyz("m and chain A and resi 116 and name O")), W_zm, H_zm),
    }
    cmd.ray(W_zm, H_zm)
    cmd.png(str(OUT / "case_1p6v_zoom.png"))

    (OUT / "projection_coords.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Saved all 6 clean PyMOL renders + exact 2D projection coordinates!")


if __name__ == "__main__":
    pymol.finish_launching(["pymol", "-cq"])
    render_all()
    cmd.quit()
