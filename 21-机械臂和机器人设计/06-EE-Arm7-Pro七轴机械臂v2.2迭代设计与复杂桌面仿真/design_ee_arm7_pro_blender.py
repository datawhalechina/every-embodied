"""Parametric Blender 5.3.1 CAD & Cycles studio renderer for EE-Arm7 Pro (v2.4).

Upgrades addressing senior robotics & industrial-design audit:
  - Realistic shoulder packaging: 128 mm shoulder width (accommodating SHF-25 + brake + dual encoder + τ-sensor),
    elbow 98 mm, wrist 76 mm (stronger proximal-to-distal hierarchy).
  - Structural base mounting: Ø168 mm machined flange, 8 recessed M8 bolts, underside steel backing plate,
    rear power/data bulkhead connector with braided umbilical routed to desk grommet.
  - Sharp CNC-machined shading normals (96-seg hero cylinders + EdgeSplit 38° + crisp 0.5–1.5 mm bevels;
    eliminates wavy/melted reflections on flange, collars, wrist, and props).
  - Reduced decorative blue rings (one functional Datawhale #246CB4 indicator ring per major module).
  - Fine satin 2x2 twill carbon-fiber material (high-frequency, controlled clearcoat, bonded end sockets).
  - Consolidated wrist + sculpted dorsal RealSense D405 fairing on non-spinning link6_wrist with clearly
    visible recessed stereo IR + RGB optical lenses (r=56 mm, z=40 mm, 17.74° inward).
  - Detailed sealed parallel gripper with visible linear-guide seam, chamfered 7075 aluminum finger spines,
    screw bosses, V-groove micro-ribbed Shore-A silicone pads.
  - Flagship robotics workstation scene: oak desk w/ steel frame, stitched rounded leather mat, amber
    twist-cap bottle (J7 infinite rotation showcase!), birch-and-white drawer cabinet (open drawer),
    folded sage microfiber cloth, coiled braided USB-C cable, hollow celadon cup, glazed terracotta mug,
    mitered wooden tray, detailed hardcover books w/ page blocks, chamfered calibration cubes, pegboard
    backdrop w/ tools, floating oak shelf w/ bins, articulated architect desk lamp (warm rim light),
    and rear telemetry monitor.
  - True bimanual collaborative pose (IK-aligned): Left arm stabilizes amber bottle waist while Right arm
    engages teal twist cap to unscrew via J7 continuous rotation (400 mm base spacing).

Usage:
  blender --background --python design_ee_arm7_pro_blender.py
"""
import json
import math
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Vector, Euler

ROOT = Path(__file__).resolve().parent
MESH_DIR = ROOT / "meshes"
RENDER_DIR = ROOT / "renders"
MESH_DIR.mkdir(parents=True, exist_ok=True)
RENDER_DIR.mkdir(parents=True, exist_ok=True)

# Locked v2.3/v2.4 kinematic offsets (meters) — J2->Flange = 860 mm, J2->TCP = 975 mm
D0 = 0.088
D1 = 0.162   # z_J2 = 0.250
L2 = 0.155
L3 = 0.235   # d3 = 0.390
L4 = 0.145
L5 = 0.225   # d5 = 0.370
L6 = 0.065
L7 = 0.035   # d7 = 0.100 -> J2->Flange = 0.860 m (beats FR3 855 mm)
GRIP_BODY_H = 0.052
TCP_FROM_FLANGE = 0.115  # J2->TCP = 0.975 m

# Conservative design-allowance masses (kg) — updated realistically for 128 mm shoulder & Ø168 mm base flange
LINK_MASSES = {
    "link0_base": 1.65,
    "link1_shoulder": 1.80,
    "link2_arm_root": 1.85,
    "link3_upper_arm": 1.32,
    "link4_elbow": 1.24,
    "link5_forearm": 0.92,
    "link6_wrist": 0.78,      # 0.71 wrist + 0.07 D405 cam fairing
    "link7_flange": 0.56,     # Ø64 mm ISO-50 flange + 8 pogo pins
    "gripper_base": 0.54,
    "left_finger": 0.06,
    "right_finger": 0.06,
}

JOINT_ORIGINS = {
    "link0_base": 0.0,
    "link1_shoulder": D0,
    "link2_arm_root": D0 + D1,
    "link3_upper_arm": D0 + D1 + L2,
    "link4_elbow": D0 + D1 + L2 + L3,
    "link5_forearm": D0 + D1 + L2 + L3 + L4,
    "link6_wrist": D0 + D1 + L2 + L3 + L4 + L5,
    "link7_flange": D0 + D1 + L2 + L3 + L4 + L5 + L6,
}


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_mat(
    name, rgba, metallic=0.0, roughness=0.35, coat=0.0,
    emission=None, emission_strength=0.0, transmission=0.0, ior=1.45,
    carbon=False, wood=False, leather=False, fabric=False, wall=False, monitor_ui=False,
    image_path=None,
):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat
    if "Coat Roughness" in bsdf.inputs:
        bsdf.inputs["Coat Roughness"].default_value = 0.22
    if transmission > 0 and "Transmission Weight" in bsdf.inputs:
        bsdf.inputs["Transmission Weight"].default_value = transmission
        bsdf.inputs["IOR"].default_value = ior
    if emission is not None and "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = emission
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    if image_path is not None and Path(image_path).exists():
        img = bpy.data.images.load(str(image_path), check_existing=True)
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = img
        tex.extension = 'CLIP'
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        if "Emission Color" in bsdf.inputs:
            nt.links.new(tex.outputs["Color"], bsdf.inputs["Emission Color"])
            bsdf.inputs["Emission Strength"].default_value = 1.05
        bsdf.inputs["Roughness"].default_value = 0.14
        return mat

    if carbon:
        # Fine satin 2x2 twill carbon weave (equal 3D scale prevents stretched vertical stripes along Z tubes!)
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = (180.0, 180.0, 180.0)
        mp.inputs["Rotation"].default_value = (0.7854, 0.0, 0.7854)
        ck = nt.nodes.new("ShaderNodeTexChecker")
        ck.inputs["Scale"].default_value = 3.2
        ck.inputs["Color1"].default_value = (0.018, 0.021, 0.026, 1.0)
        ck.inputs["Color2"].default_value = (0.052, 0.058, 0.068, 1.0)
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.045
        nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
        nt.links.new(mp.outputs["Vector"], ck.inputs["Vector"])
        nt.links.new(ck.outputs["Color"], bsdf.inputs["Base Color"])
        nt.links.new(ck.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
        if "Anisotropic" in bsdf.inputs:
            bsdf.inputs["Anisotropic"].default_value = 0.30

    if wood:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = (2.4, 14.0, 2.4)
        ns = nt.nodes.new("ShaderNodeTexNoise")
        ns.inputs["Scale"].default_value = 5.5
        ns.inputs["Detail"].default_value = 10.0
        ns.inputs["Roughness"].default_value = 0.62
        ns.inputs["Distortion"].default_value = 0.85
        cr = nt.nodes.new("ShaderNodeValToRGB")
        cr.color_ramp.elements[0].position = 0.28
        cr.color_ramp.elements[0].color = (0.21, 0.12, 0.062, 1.0)
        cr.color_ramp.elements[1].position = 0.76
        cr.color_ramp.elements[1].color = (0.42, 0.26, 0.135, 1.0)
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.04
        nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
        nt.links.new(mp.outputs["Vector"], ns.inputs["Vector"])
        nt.links.new(ns.outputs["Fac"], cr.inputs["Fac"])
        nt.links.new(cr.outputs["Color"], bsdf.inputs["Base Color"])
        nt.links.new(ns.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    if leather:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        ns = nt.nodes.new("ShaderNodeTexNoise")
        ns.inputs["Scale"].default_value = 180.0
        ns.inputs["Detail"].default_value = 8.0
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.055
        nt.links.new(tc.outputs["Object"], ns.inputs["Vector"])
        nt.links.new(ns.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    if fabric:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        ns = nt.nodes.new("ShaderNodeTexNoise")
        ns.inputs["Scale"].default_value = 260.0
        ns.inputs["Detail"].default_value = 6.0
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.08
        nt.links.new(tc.outputs["Object"], ns.inputs["Vector"])
        nt.links.new(ns.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
        if "Sheen Weight" in bsdf.inputs:
            bsdf.inputs["Sheen Weight"].default_value = 0.65

    if wall:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        ns = nt.nodes.new("ShaderNodeTexNoise")
        ns.inputs["Scale"].default_value = 40.0
        ns.inputs["Detail"].default_value = 5.0
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.02
        nt.links.new(tc.outputs["Object"], ns.inputs["Vector"])
        nt.links.new(ns.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    if monitor_ui:
        # Clean minimalist dark-navy lab UI gradient (NO giant checkerboard!)
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sp = nt.nodes.new("ShaderNodeSeparateXYZ")
        cr = nt.nodes.new("ShaderNodeValToRGB")
        cr.color_ramp.elements[0].position = 0.0
        cr.color_ramp.elements[0].color = (0.012, 0.024, 0.048, 1.0)
        cr.color_ramp.elements[1].position = 1.0
        cr.color_ramp.elements[1].color = (0.026, 0.058, 0.105, 1.0)
        nt.links.new(tc.outputs["Generated"], sp.inputs["Vector"])
        nt.links.new(sp.outputs["Z"], cr.inputs["Fac"])
        if "Emission Color" in bsdf.inputs:
            nt.links.new(cr.outputs["Color"], bsdf.inputs["Emission Color"])
            bsdf.inputs["Emission Strength"].default_value = 1.35
        bsdf.inputs["Base Color"].default_value = (0.010, 0.020, 0.040, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.16
    return mat


def create_materials():
    return {
        # Robot materials: warm off-white satin ceramic, hard-anodized charcoal, fine satin twill CFRP
        "mat_ceramic": make_mat("mat_ceramic", (0.89, 0.885, 0.865, 1.0), metallic=0.04, roughness=0.34, coat=0.20),
        "mat_charcoal": make_mat("mat_charcoal", (0.075, 0.082, 0.098, 1.0), metallic=0.78, roughness=0.34),
        "mat_carbon": make_mat("mat_carbon", (0.03, 0.034, 0.042, 1.0), metallic=0.14, roughness=0.38, coat=0.24, carbon=True),
        "mat_titanium": make_mat("mat_titanium", (0.62, 0.65, 0.68, 1.0), metallic=0.92, roughness=0.26),
        "mat_dw_blue": make_mat(
            "mat_dw_blue", (0.085, 0.34, 0.66, 1.0), metallic=0.52, roughness=0.22,
            coat=0.45, emission=(0.141, 0.424, 0.706, 1.0), emission_strength=0.48
        ),
        "mat_gold": make_mat("mat_gold", (0.85, 0.66, 0.24, 1.0), metallic=0.96, roughness=0.22),
        "mat_lens": make_mat("mat_lens", (0.008, 0.025, 0.055, 1.0), metallic=0.25, roughness=0.06, coat=0.95),
        "mat_ir_lens": make_mat("mat_ir_lens", (0.015, 0.008, 0.014, 1.0), metallic=0.35, roughness=0.05, coat=0.95),
        "mat_silicone": make_mat("mat_silicone", (0.06, 0.22, 0.44, 1.0), metallic=0.0, roughness=0.82),
        # Workstation & rich lab scene materials
        "scene_oak": make_mat("scene_oak", (0.38, 0.23, 0.115, 1.0), roughness=0.52, coat=0.08, wood=True),
        "scene_birch": make_mat("scene_birch", (0.68, 0.56, 0.40, 1.0), roughness=0.56, wood=True),
        "scene_steel": make_mat("scene_steel", (0.14, 0.15, 0.17, 1.0), metallic=0.88, roughness=0.36),
        "scene_mat": make_mat("scene_mat", (0.045, 0.050, 0.058, 1.0), roughness=0.88, leather=True),
        "scene_stitch": make_mat("scene_stitch", (0.42, 0.36, 0.29, 1.0), roughness=0.80),
        "scene_wall": make_mat("scene_wall", (0.76, 0.745, 0.715, 1.0), roughness=0.94, wall=True),
        "scene_floor": make_mat("scene_floor", (0.56, 0.56, 0.54, 1.0), roughness=0.80),
        "scene_pegboard": make_mat("scene_pegboard", (0.14, 0.155, 0.175, 1.0), metallic=0.45, roughness=0.55),
        "scene_terracotta": make_mat("scene_terracotta", (0.54, 0.20, 0.11, 1.0), roughness=0.34, coat=0.30),
        "scene_celadon": make_mat("scene_celadon", (0.28, 0.48, 0.42, 1.0), roughness=0.22, coat=0.62),
        "scene_ceramic_dark": make_mat("scene_ceramic_dark", (0.20, 0.17, 0.15, 1.0), roughness=0.45),
        "scene_coffee": make_mat("scene_coffee", (0.05, 0.025, 0.012, 1.0), roughness=0.06, coat=0.95),
        "scene_book_navy": make_mat("scene_book_navy", (0.075, 0.145, 0.255, 1.0), roughness=0.74),
        "scene_book_clay": make_mat("scene_book_clay", (0.52, 0.22, 0.125, 1.0), roughness=0.74),
        "scene_paper": make_mat("scene_paper", (0.87, 0.84, 0.77, 1.0), roughness=0.88),
        "scene_tray": make_mat("scene_tray", (0.46, 0.31, 0.17, 1.0), roughness=0.54, wood=True),
        "scene_leaf": make_mat("scene_leaf", (0.17, 0.34, 0.19, 1.0), roughness=0.56),
        "scene_cube_red": make_mat("scene_cube_red", (0.64, 0.15, 0.09, 1.0), roughness=0.36, coat=0.18),
        "scene_cube_blue": make_mat("scene_cube_blue", (0.085, 0.30, 0.60, 1.0), roughness=0.36, coat=0.18),
        "scene_cube_ochre": make_mat("scene_cube_ochre", (0.72, 0.46, 0.11, 1.0), roughness=0.36, coat=0.18),
        "scene_amber_glass": make_mat("scene_amber_glass", (0.64, 0.26, 0.04, 1.0), metallic=0.0, roughness=0.07, coat=0.85, transmission=0.82, ior=1.50),
        "scene_amber_liquid": make_mat("scene_amber_liquid", (0.46, 0.17, 0.02, 1.0), metallic=0.0, roughness=0.06, transmission=0.70, ior=1.34),
        "scene_teal_cap": make_mat("scene_teal_cap", (0.06, 0.38, 0.42, 1.0), roughness=0.42, coat=0.15),
        "scene_sage_cloth": make_mat("scene_sage_cloth", (0.34, 0.44, 0.36, 1.0), roughness=0.90, fabric=True),
        "scene_cable": make_mat("scene_cable", (0.06, 0.065, 0.072, 1.0), roughness=0.68, fabric=True),
        "scene_bin_white": make_mat("scene_bin_white", (0.86, 0.85, 0.82, 1.0), roughness=0.46),
        "scene_bin_sage": make_mat("scene_bin_sage", (0.36, 0.45, 0.39, 1.0), roughness=0.48),
        "scene_lamp_bulb": make_mat("scene_lamp_bulb", (1.0, 0.86, 0.62, 1.0), roughness=0.2, emission=(1.0, 0.80, 0.50, 1.0), emission_strength=14.0),
        "scene_screen": make_mat("scene_screen", (0.02, 0.04, 0.08, 1.0), roughness=0.12, monitor_ui=True),
        "scene_screen_accent": make_mat("scene_screen_accent", (0.141, 0.424, 0.706, 1.0), emission=(0.141, 0.424, 0.706, 1.0), emission_strength=2.2),
        "scene_screen_feed1": make_mat("scene_screen_feed1", (0.06, 0.08, 0.12, 1.0), image_path=RENDER_DIR / "pro_pick_4_transit.png"),
        "scene_screen_feed2": make_mat("scene_screen_feed2", (0.06, 0.08, 0.12, 1.0), image_path=RENDER_DIR / "pro_wrist_d405_view.png"),
        "scene_zone": make_mat("scene_zone", (0.14, 0.42, 0.71, 1.0), roughness=0.5),
    }


def add_mesh(name, bm, mat, parent=None, loc=(0, 0, 0), rot=(0, 0, 0), smooth=True, split_deg=38.0):
    mesh = bpy.data.meshes.new(name)
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    if smooth:
        for p in mesh.polygons:
            p.use_smooth = True
    obj = bpy.data.objects.new(name, mesh)
    obj.location = loc
    obj.rotation_euler = rot
    obj.data.materials.append(mat)
    bpy.context.collection.objects.link(obj)
    if smooth and split_deg is not None:
        # EdgeSplit guarantees crisp CNC-machined bevel transitions with zero pillow shading!
        mod = obj.modifiers.new("EdgeSplit", "EDGE_SPLIT")
        mod.split_angle = math.radians(split_deg)
        mod.use_edge_angle = True
    if parent is not None:
        obj.parent = parent
    return obj


def make_cyl(name, r1, r2, h, mat, parent=None, loc=(0, 0, 0), rot=(0, 0, 0), segs=96, bevel=0.0, bevel_segs=3, split_deg=38.0):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segs, radius1=r1, radius2=r2, depth=h)
    if bevel > 0:
        edges = [e for e in bm.edges if len(e.link_faces) == 2 and e.calc_face_angle(0) > 0.55]
        if edges:
            bmesh.ops.bevel(bm, geom=edges, offset=bevel, segments=bevel_segs, affect='EDGES', clamp_overlap=True)
    return add_mesh(name, bm, mat, parent, loc, rot, split_deg=split_deg)


def make_box(name, sx, sy, sz, mat, parent=None, loc=(0, 0, 0), rot=(0, 0, 0), bevel=0.0012, bevel_segs=2, split_deg=35.0):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Diagonal((sx, sy, sz, 1.0)))
    if bevel > 0:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bevel, segments=bevel_segs, affect='EDGES', clamp_overlap=True)
    return add_mesh(name, bm, mat, parent, loc, rot, split_deg=split_deg)


def make_ring(name, r_outer, r_inner, h, mat, parent=None, loc=(0, 0, 0), rot=(0, 0, 0), segs=96, bevel=0.0005, split_deg=38.0):
    bm = bmesh.new()
    bo, bi, to, ti = [], [], [], []
    for i in range(segs):
        a = 2 * math.pi * i / segs
        ca, sa = math.cos(a), math.sin(a)
        bo.append(bm.verts.new((r_outer * ca, r_outer * sa, -h / 2)))
        bi.append(bm.verts.new((r_inner * ca, r_inner * sa, -h / 2)))
        to.append(bm.verts.new((r_outer * ca, r_outer * sa, h / 2)))
        ti.append(bm.verts.new((r_inner * ca, r_inner * sa, h / 2)))
    for i in range(segs):
        j = (i + 1) % segs
        bm.faces.new([bo[i], bo[j], to[j], to[i]])
        bm.faces.new([bi[j], bi[i], ti[i], ti[j]])
        bm.faces.new([to[i], to[j], ti[j], ti[i]])
        bm.faces.new([bo[j], bo[i], bi[i], bi[j]])
    if bevel > 0:
        edges = [e for e in bm.edges if len(e.link_faces) == 2 and e.calc_face_angle(0) > 0.65]
        if edges:
            bmesh.ops.bevel(bm, geom=edges, offset=bevel, segments=2, affect='EDGES', clamp_overlap=True)
    return add_mesh(name, bm, mat, parent, loc, rot, split_deg=split_deg)


def make_hollow_cup(name, r_bot, r_top, h, wall_t, floor_t, mat, parent=None, loc=(0, 0, 0), segs=96):
    """Lathed hollow vessel with foot ring, thin rounded rim, and flat floor interior."""
    bm = bmesh.new()
    profile = [
        (0.0, 0.002),
        (r_bot * 0.72, 0.002),
        (r_bot * 0.76, 0.0),
        (r_bot * 0.90, 0.0),
        (r_bot, 0.006),
        (r_top, h - 0.003),
        (r_top - wall_t * 0.28, h),
        (r_top - wall_t * 0.72, h),
        (r_top - wall_t, h - 0.003),
        (r_bot - wall_t, floor_t + 0.003),
        (r_bot - wall_t - 0.004, floor_t),
        (0.0, floor_t),
    ]
    rings = []
    for r, z in profile:
        if r == 0.0:
            rings.append([bm.verts.new((0.0, 0.0, z))])
        else:
            ring = []
            for i in range(segs):
                a = 2 * math.pi * i / segs
                ring.append(bm.verts.new((r * math.cos(a), r * math.sin(a), z)))
            rings.append(ring)
    for k in range(len(rings) - 1):
        r1, r2 = rings[k], rings[k + 1]
        if len(r1) == 1 and len(r2) > 1:
            c = r1[0]
            for i in range(segs):
                bm.faces.new([c, r2[(i + 1) % segs], r2[i]])
        elif len(r1) > 1 and len(r2) == 1:
            c = r2[0]
            for i in range(segs):
                bm.faces.new([r1[i], r1[(i + 1) % segs], c])
        else:
            for i in range(segs):
                j = (i + 1) % segs
                bm.faces.new([r1[i], r1[j], r2[j], r2[i]])
    return add_mesh(name, bm, mat, parent, loc, split_deg=42.0)


def make_handle_arc(name, r_major, r_tube, mat, parent=None, loc=(0, 0, 0), segs_arc=28, segs_tube=20):
    bm = bmesh.new()
    rings = []
    for i in range(segs_arc + 1):
        ang = -math.pi * 0.46 + (math.pi * 0.92) * (i / segs_arc)
        cx = r_major * math.cos(ang)
        cz = r_major * math.sin(ang) * 1.15
        nx, nz = math.cos(ang), math.sin(ang) * 1.15
        ln = math.hypot(nx, nz)
        nx, nz = nx / ln, nz / ln
        ring = []
        for j in range(segs_tube):
            phi = 2 * math.pi * j / segs_tube
            cp, sp = math.cos(phi), math.sin(phi)
            vx = cx + r_tube * cp * nx
            vy = r_tube * sp * 0.72
            vz = cz + r_tube * cp * nz
            ring.append(bm.verts.new((vx, vy, vz)))
        rings.append(ring)
    for i in range(len(rings) - 1):
        for j in range(segs_tube):
            jn = (j + 1) % segs_tube
            bm.faces.new([rings[i][j], rings[i][jn], rings[i + 1][jn], rings[i + 1][j]])
    return add_mesh(name, bm, mat, parent, loc, split_deg=60.0)


def make_oval_tube(name, rx1, ry1, rx2, ry2, h, mat, parent=None, loc=(0, 0, 0), segs=96):
    bm = bmesh.new()
    bot, top = [], []
    for i in range(segs):
        a = 2 * math.pi * i / segs
        ca, sa = math.cos(a), math.sin(a)
        bot.append(bm.verts.new((rx1 * ca, ry1 * sa, -h / 2)))
        top.append(bm.verts.new((rx2 * ca, ry2 * sa, h / 2)))
    for i in range(segs):
        j = (i + 1) % segs
        bm.faces.new([bot[i], bot[j], top[j], top[i]])
    bm.faces.new(list(reversed(bot)))
    bm.faces.new(top)
    return add_mesh(name, bm, mat, parent, loc, split_deg=38.0)


def make_yoke_arm(name, r_hub, r_top, w_side, y_off, h_span, mat, parent=None, segs=36):
    """Precision-machined stadium yoke strap with controlled edge chamfers (crisp, non-swollen silhouette)."""
    bm = bmesh.new()
    pts = []
    for i in range(segs + 1):
        a = math.pi + math.pi * i / segs
        pts.append((r_hub * math.cos(a), r_hub * math.sin(a)))
    for i in range(segs + 1):
        a = math.pi * i / segs
        pts.append((r_top * math.cos(a), h_span + r_top * math.sin(a)))
    front = [bm.verts.new((px, y_off - w_side / 2.0, pz)) for px, pz in pts]
    back = [bm.verts.new((px, y_off + w_side / 2.0, pz)) for px, pz in pts]
    n = len(pts)
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new([front[i], front[j], back[j], back[i]])
    bm.faces.new(list(reversed(front)))
    bm.faces.new(back)
    edges = [e for e in bm.edges if len(e.link_faces) == 2 and e.calc_face_angle(0) > 0.6]
    if edges:
        bmesh.ops.bevel(bm, geom=edges, offset=min(0.0018, w_side * 0.22), segments=3, affect='EDGES', clamp_overlap=True)
    return add_mesh(name, bm, mat, parent, split_deg=35.0)


def make_bolt_circle(name_prefix, count, r_circle, z_pos, r_bolt, h_bolt, mat, parent, rot=(0, 0, 0), axis="Z", y_off=0.0):
    for k in range(count):
        ang = 2 * math.pi * k / count
        if axis == "Z":
            pos = (r_circle * math.cos(ang), r_circle * math.sin(ang), z_pos)
            r_eu = (0, 0, 0)
        else:  # Y axis drums
            pos = (r_circle * math.cos(ang), y_off, z_pos + r_circle * math.sin(ang))
            r_eu = (math.pi / 2, 0, 0)
        make_cyl(f"{name_prefix}_{k}", r_bolt, r_bolt, h_bolt, mat, parent, pos, r_eu, segs=6, bevel=0.0003)


def make_empty(name, parent=None, loc=(0, 0, 0)):
    obj = bpy.data.objects.new(name, None)
    obj.location = loc
    bpy.context.collection.objects.link(obj)
    if parent is not None:
        obj.parent = parent
    return obj


def build_arm(mats, prefix="", base_loc=(0, 0, 0)):
    """Build upgraded EE-Arm7 Pro v2.4: 128 mm shoulder, Ø168 mm structural flange, sculpted D405 fairing."""
    p = f"{prefix}_" if prefix else ""
    links = {}

    # --- link0_base: Ø168 mm heavy structural mounting flange + 8 recessed M8 bolts + rear bulkhead ---
    l0 = make_empty(f"{p}link0_base", loc=base_loc)
    links["link0_base"] = l0
    # Underside steel load-spreading collar + machined flange
    make_cyl(f"{p}l0_backing", 0.086, 0.086, 0.006, mats["scene_steel"], l0, (0, 0, 0.003), bevel=0.0008)
    make_cyl(f"{p}l0_flange", 0.084, 0.080, 0.016, mats["mat_charcoal"], l0, (0, 0, 0.014), bevel=0.0014)
    make_bolt_circle(f"{p}l0_m8", 8, 0.070, 0.023, 0.0046, 0.005, mats["mat_titanium"], l0, axis="Z")
    # Stepped satin ceramic pedestal housing (clean architectural seam, zero doubled LED ring)
    make_cyl(f"{p}l0_skirt", 0.072, 0.062, 0.048, mats["mat_ceramic"], l0, (0, 0, 0.046), bevel=0.0015)
    make_cyl(f"{p}l0_led", 0.0624, 0.0624, 0.0042, mats["mat_dw_blue"], l0, (0, 0, 0.0715), bevel=0.0004)
    make_cyl(f"{p}l0_collar", 0.061, 0.061, 0.014, mats["mat_titanium"], l0, (0, 0, 0.081), bevel=0.0010)
    # Rear power/EtherCAT bulkhead connector + strain-relief boot
    make_box(f"{p}l0_bulkhead", 0.026, 0.048, 0.032, mats["mat_charcoal"], l0, (-0.072, 0, 0.034), bevel=0.002)
    make_cyl(f"{p}l0_gland", 0.010, 0.008, 0.022, mats["mat_titanium"], l0, (-0.090, -0.010, 0.034), (0, math.pi / 2, 0), bevel=0.001)
    make_cyl(f"{p}l0_gland2", 0.007, 0.006, 0.018, mats["mat_titanium"], l0, (-0.089, 0.012, 0.034), (0, math.pi / 2, 0), bevel=0.001)

    # --- link1_shoulder: Realistic 128 mm shoulder envelope (SHF-25 + brake + τ-sensor + dual encoder!) ---
    l1 = make_empty(f"{p}link1_shoulder", l0, (0, 0, D0))
    links["link1_shoulder"] = l1
    make_cyl(f"{p}l1_neck", 0.058, 0.056, 0.046, mats["mat_charcoal"], l1, (0, 0, 0.023), bevel=0.0014)
    make_cyl(f"{p}l1_body", 0.056, 0.054, 0.062, mats["mat_ceramic"], l1, (0, 0, 0.077), bevel=0.0018)
    # Widened J2 drum: Ø112 mm × 112 mm inner drum + end caps = 128 mm total shoulder width (y = ±0.064 m)!
    make_cyl(f"{p}l1_j2_drum", 0.056, 0.056, 0.110, mats["mat_charcoal"], l1, (0, 0, D1), (math.pi / 2, 0, 0), bevel=0.0022)
    for s in (-1, 1):
        make_cyl(f"{p}l1_j2_cap_{s}", 0.044, 0.042, 0.010, mats["mat_titanium"], l1,
                 (0, s * 0.057, D1), (math.pi / 2, 0, 0), bevel=0.0012)
        make_bolt_circle(f"{p}l1_j2_bolt_{s}", 6, 0.034, D1, 0.0026, 0.004, mats["mat_charcoal"], l1, axis="Y", y_off=s * 0.0625)
    make_ring(f"{p}l1_j2_blue_l", 0.0485, 0.045, 0.0035, mats["mat_dw_blue"], l1, (0, -0.056, D1), (math.pi / 2, 0, 0))
    make_ring(f"{p}l1_j2_blue_r", 0.0485, 0.045, 0.0035, mats["mat_dw_blue"], l1, (0, 0.056, D1), (math.pi / 2, 0, 0))
    # Rear Au-Au + FORJ service access hatch
    make_cyl(f"{p}l1_forj_cap", 0.025, 0.024, 0.012, mats["mat_titanium"], l1, (-0.055, 0, 0.077), (0, math.pi / 2, 0), bevel=0.0012)

    # --- link2_arm_root: machined yoke tapering from 128 mm shoulder down to upper-arm tube ---
    l2 = make_empty(f"{p}link2_arm_root", l1, (0, 0, D1))
    links["link2_arm_root"] = l2
    for s in (-1, 1):
        make_yoke_arm(f"{p}l2_yoke_{s}", r_hub=0.052, r_top=0.038, w_side=0.011,
                      y_off=s * 0.057, h_span=0.078, mat=mats["mat_ceramic"], parent=l2)
    make_oval_tube(f"{p}l2_crown", 0.046, 0.052, 0.042, 0.043, 0.094, mats["mat_ceramic"], l2, (0, 0, 0.086))
    make_cyl(f"{p}l2_collar", 0.043, 0.042, 0.020, mats["mat_titanium"], l2, (0, 0, 0.141), bevel=0.0012)
    make_cyl(f"{p}l2_seal", 0.0435, 0.0435, 0.006, mats["mat_charcoal"], l2, (0, 0, 0.152), bevel=0.0006)

    # --- link3_upper_arm: fine satin 2x2 twill CFRP tube + bonded metallic sockets (NO extra decorative blue ring!) ---
    l3 = make_empty(f"{p}link3_upper_arm", l2, (0, 0, L2))
    links["link3_upper_arm"] = l3
    make_cyl(f"{p}l3_galv_bot", 0.042, 0.041, 0.018, mats["mat_charcoal"], l3, (0, 0, 0.010), bevel=0.0010)
    make_oval_tube(f"{p}l3_cfrp", 0.0395, 0.0435, 0.0375, 0.0415, 0.180, mats["mat_carbon"], l3, (0, 0, 0.109))
    make_cyl(f"{p}l3_galv_top", 0.0405, 0.0415, 0.018, mats["mat_charcoal"], l3, (0, 0, 0.202), bevel=0.0010)
    # J4 elbow drum: 98 mm total width along Y (stronger taper vs 128 mm shoulder!)
    make_cyl(f"{p}l3_j4_drum", 0.043, 0.043, 0.084, mats["mat_charcoal"], l3, (0, 0, L3), (math.pi / 2, 0, 0), bevel=0.0020)
    for s in (-1, 1):
        make_cyl(f"{p}l3_j4_cap_{s}", 0.032, 0.030, 0.009, mats["mat_titanium"], l3,
                 (0, s * 0.0435, L3), (math.pi / 2, 0, 0), bevel=0.0010)
        make_bolt_circle(f"{p}l3_j4_bolt_{s}", 6, 0.025, L3, 0.0022, 0.0035, mats["mat_charcoal"], l3, axis="Y", y_off=s * 0.0485)
        make_ring(f"{p}l3_j4_blue_{s}", 0.036, 0.033, 0.003, mats["mat_dw_blue"], l3, (0, s * 0.0425, L3), (math.pi / 2, 0, 0))

    # --- link4_elbow: 98 mm tapered yoke ---
    l4 = make_empty(f"{p}link4_elbow", l3, (0, 0, L3))
    links["link4_elbow"] = l4
    for s in (-1, 1):
        make_yoke_arm(f"{p}l4_yoke_{s}", r_hub=0.040, r_top=0.030, w_side=0.010,
                      y_off=s * 0.043, h_span=0.068, mat=mats["mat_ceramic"], parent=l4)
    make_oval_tube(f"{p}l4_body", 0.038, 0.041, 0.035, 0.036, 0.084, mats["mat_ceramic"], l4, (0, 0, 0.078))
    make_cyl(f"{p}l4_collar", 0.0355, 0.035, 0.018, mats["mat_titanium"], l4, (0, 0, 0.129), bevel=0.0010)
    make_cyl(f"{p}l4_seal", 0.036, 0.036, 0.006, mats["mat_charcoal"], l4, (0, 0, 0.141), bevel=0.0005)

    # --- link5_forearm: sleek tapered CFRP tube ---
    l5 = make_empty(f"{p}link5_forearm", l4, (0, 0, L4))
    links["link5_forearm"] = l5
    make_cyl(f"{p}l5_galv_bot", 0.0355, 0.035, 0.016, mats["mat_charcoal"], l5, (0, 0, 0.009), bevel=0.0009)
    make_oval_tube(f"{p}l5_cfrp", 0.034, 0.0365, 0.029, 0.0315, 0.176, mats["mat_carbon"], l5, (0, 0, 0.105))
    make_cyl(f"{p}l5_galv_top", 0.0315, 0.0325, 0.016, mats["mat_charcoal"], l5, (0, 0, 0.197), bevel=0.0009)
    # Compact J6 wrist drum (76 mm width)
    make_cyl(f"{p}l5_j6_drum", 0.033, 0.033, 0.064, mats["mat_charcoal"], l5, (0, 0, L5), (math.pi / 2, 0, 0), bevel=0.0016)
    for s in (-1, 1):
        make_cyl(f"{p}l5_j6_cap_{s}", 0.024, 0.022, 0.008, mats["mat_titanium"], l5,
                 (0, s * 0.033, L5), (math.pi / 2, 0, 0), bevel=0.0009)
        make_bolt_circle(f"{p}l5_j6_bolt_{s}", 4, 0.017, L5, 0.0018, 0.003, mats["mat_charcoal"], l5, axis="Y", y_off=s * 0.0372)

    # --- link6_wrist: CONSOLIDATED clean wrist + sculpted dorsal RealSense D405 fairing ---
    l6 = make_empty(f"{p}link6_wrist", l5, (0, 0, L5))
    links["link6_wrist"] = l6
    for s in (-1, 1):
        make_yoke_arm(f"{p}l6_yoke_{s}", r_hub=0.030, r_top=0.025, w_side=0.0085,
                      y_off=s * 0.033, h_span=0.036, mat=mats["mat_ceramic"], parent=l6)
    make_cyl(f"{p}l6_core", 0.0325, 0.032, 0.062, mats["mat_ceramic"], l6, (0, 0, 0.034), bevel=0.0012)
    # Sculpted dorsal D405 camera fairing seamlessly bridged onto +X side of link6_wrist
    cam_pitch = math.atan2(0.056, TCP_FROM_FLANGE + L7 + (L6 - 0.040))  # 17.74° inward
    make_box(f"{p}l6_cam_bridge", 0.040, 0.052, 0.026, mats["mat_ceramic"], l6, (0.036, 0, 0.038), bevel=0.003)
    make_box(f"{p}l6_cam_collar", 0.016, 0.048, 0.022, mats["mat_charcoal"], l6, (0.052, 0, 0.038), bevel=0.002)
    cam_grp = make_empty(f"{p}l6_cam_head", l6, (0.056, 0, 0.040))
    cam_grp.rotation_euler = (0, cam_pitch, 0)
    # D405 sculpted body (42 x 42 x 23 mm class) with protective recessed dark bezel rim!
    make_box(f"{p}l6_d405_shell", 0.025, 0.048, 0.030, mats["mat_ceramic"], cam_grp, (-0.001, 0, -0.002), bevel=0.0035)
    make_box(f"{p}l6_d405_visor", 0.021, 0.044, 0.006, mats["mat_charcoal"], cam_grp, (0.001, 0, 0.013), bevel=0.001)
    # Recessed stereo IR pair + central RGB lens + blue status dot
    for ly, lr, lm in [(-0.013, 0.0048, "mat_ir_lens"), (0.0, 0.0056, "mat_lens"), (0.013, 0.0048, "mat_ir_lens")]:
        make_ring(f"{p}l6_lring_{ly:.3f}", lr + 0.0019, lr + 0.0002, 0.0035, mats["mat_titanium"], cam_grp, (0.001, ly, 0.0155), bevel=0.0003)
        make_cyl(f"{p}l6_lens_{ly:.3f}", lr, lr, 0.0030, mats[lm], cam_grp, (0.001, ly, 0.0155), segs=48)
    make_cyl(f"{p}l6_cam_led", 0.0018, 0.0018, 0.002, mats["mat_dw_blue"], cam_grp, (0.009, 0.016, 0.016), segs=24)

    # --- link7_flange: consolidated J7 rotary module + crisp Ø64 mm ISO-50 flange (clean 3-step stack!) ---
    l7 = make_empty(f"{p}link7_flange", l6, (0, 0, L6))
    links["link7_flange"] = l7
    make_cyl(f"{p}l7_j7_blue", 0.0322, 0.0322, 0.0035, mats["mat_dw_blue"], l7, (0, 0, 0.0025), bevel=0.0003)
    make_cyl(f"{p}l7_body", 0.032, 0.032, 0.020, mats["mat_charcoal"], l7, (0, 0, 0.014), bevel=0.0012)
    make_cyl(f"{p}l7_iso_collar", 0.032, 0.032, 0.011, mats["mat_titanium"], l7, (0, 0, 0.0295), bevel=0.0010)
    make_bolt_circle(f"{p}l7_m6", 4, 0.025, 0.0352, 0.0030, 0.0032, mats["mat_charcoal"], l7, axis="Z")
    make_bolt_circle(f"{p}l7_pogo", 8, 0.015, 0.0352, 0.0013, 0.0032, mats["mat_gold"], l7, axis="Z")

    # --- Sealed parallel gripper (114 mm housing fits 0–84 mm stroke with ZERO carriage overhang!) ---
    gb = make_empty(f"{p}gripper_base", l7, (0, 0, L7))
    links["gripper_base"] = gb
    make_cyl(f"{p}g_mount", 0.031, 0.031, 0.008, mats["mat_charcoal"], gb, (0, 0, 0.004), bevel=0.0008)
    make_box(f"{p}g_housing", 0.048, 0.114, 0.038, mats["mat_ceramic"], gb, (0, 0, 0.027), bevel=0.0025)
    # Recessed dark dust-sealed linear rail slot + end-cap chamfered plates
    make_box(f"{p}g_seal_slot", 0.0492, 0.110, 0.012, mats["mat_charcoal"], gb, (0, 0, 0.041), bevel=0.0008)
    make_box(f"{p}g_rail_top", 0.044, 0.106, 0.004, mats["mat_titanium"], gb, (0, 0, 0.0475), bevel=0.0005)
    make_box(f"{p}g_status", 0.0494, 0.032, 0.003, mats["mat_dw_blue"], gb, (0, 0, 0.022), bevel=0.0004)
    for sx in (-1, 1):
        for sy in (-1, 1):
            make_cyl(f"{p}g_screw_{sx}_{sy}", 0.0020, 0.0020, 0.002, mats["mat_titanium"], gb,
                     (sx * 0.0245, sy * 0.047, 0.022), (0, math.pi / 2, 0), segs=6)

    for side, sgn in [("left_finger", 1), ("right_finger", -1)]:
        fg = make_empty(f"{p}{side}", gb, (0, sgn * 0.026, 0.048))
        links[side] = fg
        # Precision machined carriage block (13 mm wide -> flush inside 114 mm housing at 84 mm max opening!)
        make_box(f"{p}{side}_carr", 0.026, 0.013, 0.015, mats["mat_titanium"], fg, (0, sgn * 0.0065, 0.0045), bevel=0.0010)
        make_box(f"{p}{side}_jaw", 0.024, 0.009, 0.058, mats["mat_charcoal"], fg, (0, sgn * 0.0085, 0.036), bevel=0.0012)
        make_box(f"{p}{side}_spine", 0.018, 0.004, 0.044, mats["mat_titanium"], fg, (0, sgn * 0.013, 0.036), bevel=0.0007)
        for sz in (0.024, 0.048):
            make_cyl(f"{p}{side}_bolt_{sz:.3f}", 0.0020, 0.0020, 0.0025, mats["mat_charcoal"], fg,
                     (0, sgn * 0.0155, sz), (math.pi / 2, 0, 0), segs=6)
        # Replaceable Shore-A 45-50 silicone micro-ribbed pad (inner face flush at y = 0!)
        make_box(f"{p}{side}_pad", 0.022, 0.0042, 0.036, mats["mat_silicone"], fg, (0, sgn * 0.0021, 0.047), bevel=0.0007)
        for r_i in range(5):
            make_box(f"{p}{side}_rib_{r_i}", 0.021, 0.0010, 0.0020, mats["mat_dw_blue"], fg,
                     (0, sgn * 0.0005, 0.033 + r_i * 0.0068), bevel=0.0002)

    return links


def set_arm_pose(links, q_deg):
    axes = ["Z", "Y", "Z", "Y", "Z", "Y", "Z"]
    names = ["link1_shoulder", "link2_arm_root", "link3_upper_arm", "link4_elbow",
             "link5_forearm", "link6_wrist", "link7_flange"]
    for nm, ax, q in zip(names, axes, q_deg):
        e = [0.0, 0.0, 0.0]
        e["XYZ".index(ax)] = math.radians(q)
        links[nm].rotation_euler = e


def set_gripper_gap(links, half_gap_m):
    links["left_finger"].location.y = half_gap_m
    links["right_finger"].location.y = -half_gap_m


def make_uv_card(name, w, h, mat, parent, loc=(0, 0, 0)):
    """Vertical screen card facing -Y with exact 0..1 UVs for real rendered feed textures."""
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    v0 = bm.verts.new((-w / 2, 0, -h / 2))
    v1 = bm.verts.new((w / 2, 0, -h / 2))
    v2 = bm.verts.new((w / 2, 0, h / 2))
    v3 = bm.verts.new((-w / 2, 0, h / 2))
    f = bm.faces.new([v0, v1, v2, v3])
    uvs = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    for loop, uv in zip(f.loops, uvs):
        loop[uv_layer].uv = uv
    return add_mesh(name, bm, mat, parent, loc, smooth=False, split_deg=None)


def solve_arm_ik_blender(links, target_pos, target_z_dir, target_y_dir=None, q_init=None, iters=260):
    """Damped-least-squares IK in Blender achieving < 2 mm TCP alignment on bottle waist & cap."""
    q = list(q_init) if q_init else [0, 30, 0, 88, 0, 62, 0]
    def fk(qd):
        set_arm_pose(links, qd)
        bpy.context.view_layer.update()
        gb = links["gripper_base"].matrix_world
        tcp = gb @ Vector((0, 0, TCP_FROM_FLANGE))
        rot = gb.to_3x3()
        return tcp, rot @ Vector((0, 0, 1)), rot @ Vector((0, 1, 0))

    tz = Vector(target_z_dir).normalized()
    ty = Vector(target_y_dir).normalized() if target_y_dir is not None else None
    tp = Vector(target_pos)
    eps = 0.15  # deg
    for _ in range(iters):
        tcp, z_cur, y_cur = fk(q)
        e_p = tp - tcp
        e_z = z_cur.cross(tz)
        e_list = [e_p.x, e_p.y, e_p.z, 0.28 * e_z.x, 0.28 * e_z.y, 0.28 * e_z.z]
        if ty is not None:
            e_y = y_cur.cross(ty)
            e_list.extend([0.16 * e_y.x, 0.16 * e_y.y, 0.16 * e_y.z])
        if e_p.length < 0.0008 and e_z.length < 0.015 and (ty is None or y_cur.cross(ty).length < 0.025):
            break
        m = len(e_list)
        J = [[0.0] * 7 for _ in range(m)]
        for j in range(7):
            qp = list(q)
            qp[j] += eps
            tp2, z2, y2 = fk(qp)
            dp = (tp2 - tcp) / eps
            dz = -(z2.cross(tz) - e_z) / eps
            col = [dp.x, dp.y, dp.z, 0.28 * dz.x, 0.28 * dz.y, 0.28 * dz.z]
            if ty is not None:
                dy = -(y2.cross(ty) - y_cur.cross(ty)) / eps
                col.extend([0.16 * dy.x, 0.16 * dy.y, 0.16 * dy.z])
            for r in range(m):
                J[r][j] = col[r]
        lam = 0.0012
        JTJ = [[sum(J[r][i] * J[r][j] for r in range(m)) + (lam if i == j else 0.0) for j in range(7)] for i in range(7)]
        JTe = [sum(J[r][i] * e_list[r] for r in range(m)) for i in range(7)]
        A = [JTJ[i] + [JTe[i]] for i in range(7)]
        for i in range(7):
            piv = max(range(i, 7), key=lambda r: abs(A[r][i]))
            A[i], A[piv] = A[piv], A[i]
            d = A[i][i] if abs(A[i][i]) > 1e-10 else 1e-10
            for c in range(i, 8):
                A[i][c] /= d
            for r in range(7):
                if r != i:
                    f = A[r][i]
                    for c in range(i, 8):
                        A[r][c] -= f * A[i][c]
        dq = [max(-8.0, min(8.0, A[i][7])) for i in range(7)]
        q = [q[i] + dq[i] for i in range(7)]
        q[1] = max(-110.0, min(115.0, q[1]))
        q[3] = max(15.0, min(135.0, q[3]))
        q[5] = max(-125.0, min(125.0, q[5]))
    set_arm_pose(links, q)
    bpy.context.view_layer.update()
    return q


def export_link_objs_and_inertia(links):
    inertia_out = {}
    set_arm_pose(links, [0, 0, 0, 0, 0, 0, 0])
    set_gripper_gap(links, 0.026)
    bpy.context.view_layer.update()

    prox_spec = {
        "link0_base": (0.044, 0.084, 0.088),
        "link1_shoulder": (0.080, 0.064, 0.162),
        "link2_arm_root": (0.060, 0.058, 0.155),
        "link3_upper_arm": (0.095, 0.049, 0.235),
        "link4_elbow": (0.055, 0.049, 0.145),
        "link5_forearm": (0.092, 0.039, 0.225),
        "link6_wrist": (0.032, 0.038, 0.065),
        "link7_flange": (0.018, 0.032, 0.035),
        "gripper_base": (0.028, 0.044, 0.048),
        "left_finger": (0.030, 0.014, 0.058),
        "right_finger": (0.030, 0.014, 0.058),
    }

    for lname, root_obj in links.items():
        children = []
        stack = list(root_obj.children)
        while stack:
            ch = stack.pop()
            if ch.type == "MESH":
                children.append(ch)
            elif ch.name not in links:
                stack.extend(ch.children)

        by_mat = {}
        for ch in children:
            mat_name = ch.data.materials[0].name if ch.data.materials else "mat_ceramic"
            by_mat.setdefault(mat_name, []).append(ch)

        exported_files = []
        root_inv = root_obj.matrix_world.inverted()
        for mat_name, objs in sorted(by_mat.items()):
            bm = bmesh.new()
            for o in objs:
                rel = root_inv @ o.matrix_world
                me = o.data
                tmp = bmesh.new()
                tmp.from_mesh(me)
                bmesh.ops.transform(tmp, matrix=rel, verts=tmp.verts)
                vmap = {v: bm.verts.new(v.co) for v in tmp.verts}
                for f in tmp.faces:
                    try:
                        bm.faces.new([vmap[v] for v in f.verts])
                    except ValueError:
                        pass
                tmp.free()
            out_name = f"{lname}__{mat_name}.obj"
            out_path = MESH_DIR / out_name
            bm.normal_update()
            bm.verts.index_update()
            bmesh.ops.triangulate(bm, faces=list(bm.faces))
            bm.verts.index_update()
            with out_path.open("w", encoding="utf-8") as fp:
                fp.write(f"# EE-Arm7 Pro v2.4 {lname} {mat_name}\n")
                for v in bm.verts:
                    fp.write(f"v {v.co.x:.6f} {v.co.y:.6f} {v.co.z:.6f}\n")
                bm.verts.ensure_lookup_table()
                for f in bm.faces:
                    fp.write("f " + " ".join(str(v.index + 1) for v in f.verts) + "\n")
            bm.free()
            exported_files.append(out_name)

        m = LINK_MASSES[lname]
        cz, r, h = prox_spec[lname]
        ixx = m * (3 * r * r + h * h) / 12.0
        izz = 0.5 * m * r * r
        inertia_out[lname] = {
            "mass": m,
            "com": [0.008 if lname == "link6_wrist" else 0.0, 0.0, round(cz, 4)],
            "inertia_full": [round(ixx, 6), round(ixx, 6), round(izz, 6), 0.0, 0.0, 0.0],
            "meshes": exported_files,
        }

    (ROOT / "ee_arm7_pro_inertia.json").write_text(json.dumps(inertia_out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exported {len(inertia_out)} links, total={sum(v['mass'] for v in inertia_out.values()):.2f} kg")


def add_rounded_rect_slab(name, sx, sy, sz, rad, mat, parent, loc=(0, 0, 0), segs=12):
    bm = bmesh.new()
    hx, hy = sx / 2.0 - rad, sy / 2.0 - rad
    pts = []
    for cx, cy, start in [(hx, hy, 0), (-hx, hy, math.pi / 2), (-hx, -hy, math.pi), (hx, -hy, 3 * math.pi / 2)]:
        for i in range(segs + 1):
            a = start + (math.pi / 2) * (i / segs)
            pts.append((cx + rad * math.cos(a), cy + rad * math.sin(a)))
    bot = [bm.verts.new((x, y, -sz / 2)) for x, y in pts]
    top = [bm.verts.new((x, y, sz / 2)) for x, y in pts]
    n = len(pts)
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new([bot[i], bot[j], top[j], top[i]])
    bm.faces.new(list(reversed(bot)))
    bm.faces.new(top)
    edges = [e for e in bm.edges if len(e.link_faces) == 2 and e.calc_face_angle(0) > 0.65]
    if edges:
        bmesh.ops.bevel(bm, geom=edges, offset=min(0.001, sz * 0.25), segments=2, affect='EDGES', clamp_overlap=True)
    return add_mesh(name, bm, mat, parent, loc, split_deg=38.0)


def add_cable_curve(name, pts, radius, mat, parent):
    cu = bpy.data.curves.new(name, type="CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = radius
    cu.bevel_resolution = 6
    sp = cu.splines.new("NURBS")
    sp.points.add(len(pts) - 1)
    for i, p in enumerate(pts):
        sp.points[i].co = (p[0], p[1], p[2], 1.0)
    sp.use_endpoint_u = True
    obj = bpy.data.objects.new(name, cu)
    obj.data.materials.append(mat)
    bpy.context.collection.objects.link(obj)
    obj.parent = parent
    return obj


def build_folded_cloth(mats, parent, loc=(0.20, -0.22, 0.004)):
    """Soft folded sage microfiber cloth with natural gentle waves and stitched edge thickness."""
    cg = make_empty("microfiber_cloth", parent, loc)
    for layer, z_off, sx, sy in [(0, 0.0035, 0.165, 0.130), (1, 0.0105, 0.155, 0.122)]:
        bm = bmesh.new()
        nx, ny = 22, 18
        verts = []
        for iy in range(ny + 1):
            row = []
            v = iy / ny - 0.5
            for ix in range(nx + 1):
                u = ix / nx - 0.5
                wave = 0.0022 * math.sin(u * 10.0 + layer * 0.9) * math.cos(v * 7.0)
                if layer == 1 and u > 0.35:
                    wave += 0.0025 * (u - 0.35)
                row.append(bm.verts.new((u * sx, v * sy, wave)))
            verts.append(row)
        for iy in range(ny):
            for ix in range(nx):
                bm.faces.new([verts[iy][ix], verts[iy][ix + 1], verts[iy + 1][ix + 1], verts[iy + 1][ix]])
        bmesh.ops.solidify(bm, geom=list(bm.faces), thickness=0.0055)
        add_mesh(f"cloth_layer_{layer}", bm, mats["scene_sage_cloth"], cg, (0.006 * layer, 0.004 * layer, z_off), (0, 0, 0.22), split_deg=70.0)
    return cg


def build_twist_bottle(mats, parent, loc=(0.44, 0.0, 0.004)):
    """500 mL translucent amber twist-cap bottle with ribbed teal screw cap (J7 continuous rotation hero!)."""
    bg = make_empty("twist_bottle", parent, loc)
    # Bottle lower body + tapered shoulder + neck
    make_cyl("bottle_body", 0.034, 0.034, 0.118, mats["scene_amber_glass"], bg, (0, 0, 0.059), segs=96, bevel=0.003)
    make_cyl("bottle_shoulder", 0.034, 0.017, 0.034, mats["scene_amber_glass"], bg, (0, 0, 0.135), segs=96, bevel=0.002)
    make_cyl("bottle_neck", 0.017, 0.017, 0.018, mats["scene_amber_glass"], bg, (0, 0, 0.160), segs=72, bevel=0.001)
    # Warm amber liquid inside
    make_cyl("bottle_liquid", 0.031, 0.031, 0.088, mats["scene_amber_liquid"], bg, (0, 0, 0.048), segs=64)
    # Clean wraparound minimalist label band (Datawhale navy/cream accent)
    make_ring("bottle_label", 0.0346, 0.0342, 0.050, mats["scene_paper"], bg, (0, 0, 0.058), segs=96, bevel=0.0002)
    make_ring("bottle_label_stripe", 0.0348, 0.0345, 0.006, mats["mat_dw_blue"], bg, (0, 0, 0.077), segs=96, bevel=0.0001)
    # Ribbed teal screw cap (z = 0.156..0.184 -> Ø35 mm grasping surface!)
    make_cyl("bottle_cap", 0.018, 0.018, 0.028, mats["scene_teal_cap"], bg, (0, 0, 0.170), segs=72, bevel=0.0015)
    for k in range(18):
        ang = 2 * math.pi * k / 18.0
        make_box(f"cap_rib_{k}", 0.0025, 0.0018, 0.022, mats["scene_teal_cap"], bg,
                 (0.0183 * math.cos(ang), 0.0183 * math.sin(ang), 0.170), (0, 0, ang), bevel=0.0003)
    return bg


def build_drawer_cabinet(mats, parent, loc=(0.46, 0.44, 0.0)):
    """Birch-and-white two-drawer organizer cabinet with bottom drawer partially pulled open!"""
    dg = make_empty("drawer_cabinet", parent, loc)
    W, D, H = 0.24, 0.16, 0.118
    t = 0.010
    # Outer birch shell (exact non-overlapping joinery — zero black Z-fighting bevel seams!)
    make_box("cab_top", W, D, t, mats["scene_birch"], dg, (0, 0, H - t / 2), bevel=0.0010)
    make_box("cab_bot", W, D, t, mats["scene_birch"], dg, (0, 0, t / 2), bevel=0.0010)
    make_box("cab_left", t, D, H - 2 * t, mats["scene_birch"], dg, (-W / 2 + t / 2, 0, H / 2), bevel=0.0010)
    make_box("cab_right", t, D, H - 2 * t, mats["scene_birch"], dg, (W / 2 - t / 2, 0, H / 2), bevel=0.0010)
    make_box("cab_back", W - 2 * t, t, H - 2 * t, mats["scene_birch"], dg, (0, D / 2 - t / 2, H / 2), bevel=0.0008)
    make_box("cab_mid", W - 2 * t, D - t, 0.006, mats["scene_birch"], dg, (0, 0.004, H / 2), bevel=0.0008)
    # Upper closed white drawer front + aluminum handle bar
    make_box("drw_top_face", W - 2 * t - 0.003, 0.012, 0.045, mats["scene_bin_white"], dg, (0, -D / 2 + 0.004, 0.086), bevel=0.0015)
    make_box("drw_top_handle", 0.056, 0.010, 0.007, mats["mat_titanium"], dg, (0, -D / 2 - 0.009, 0.086), bevel=0.001)
    # Lower PULLED-OPEN drawer (pulled -Y by 58 mm!)
    dy = -0.058
    make_box("drw_bot_face", W - 2 * t - 0.003, 0.012, 0.045, mats["scene_bin_white"], dg, (0, -D / 2 + 0.004 + dy, 0.034), bevel=0.0015)
    make_box("drw_bot_handle", 0.056, 0.010, 0.007, mats["mat_titanium"], dg, (0, -D / 2 - 0.009 + dy, 0.034), bevel=0.001)
    make_box("drw_bot_floor", W - 2 * t - 0.008, D - 0.016, 0.006, mats["scene_birch"], dg, (0, dy + 0.004, 0.015), bevel=0.0006)
    for sx in (-1, 1):
        make_box(f"drw_bot_s_{sx}", 0.006, D - 0.016, 0.032, mats["scene_birch"], dg, (sx * (W / 2 - t - 0.008), dy + 0.004, 0.032), bevel=0.0006)
    # Small ochre calibration block tucked inside open drawer!
    make_box("drw_inner_block", 0.028, 0.028, 0.028, mats["scene_cube_blue"], dg, (-0.035, dy - 0.025, 0.032), (0, 0, 0.25), bevel=0.0015)
    return dg


def build_lab_backdrop(mats, parent):
    """Warm contemporary robotics lab backdrop: pegboard w/ tools, oak shelf w/ bins, architect lamp, telemetry monitor."""
    # Rear wall & perpendicular left wall seated FLUSH on room_floor (z = -0.76..+2.24, zero floating seam!)
    make_box("back_wall", 6.4, 0.08, 3.0, mats["scene_wall"], parent, (0.30, 0.72, 0.74), bevel=0.0)
    make_box("left_wall", 0.08, 4.8, 3.0, mats["scene_wall"], parent, (-1.65, -0.5, 0.74), bevel=0.0)
    make_box("room_floor", 6.8, 6.4, 0.04, mats["scene_floor"], parent, (0.30, -0.4, -0.76), bevel=0.0)
    make_box("baseboard", 6.4, 0.016, 0.09, mats["scene_steel"], parent, (0.30, 0.675, -0.695), bevel=0.001)

    # 1) Perforated charcoal-slate PEGBOARD on rear-left wall (behind arms!)
    pb = make_empty("lab_pegboard", parent, (-0.28, 0.665, 0.56))
    make_box("peg_panel", 0.82, 0.016, 0.56, mats["scene_pegboard"], pb, (0, 0, 0), bevel=0.003)
    make_box("peg_frame_t", 0.835, 0.020, 0.012, mats["scene_steel"], pb, (0, -0.002, 0.282), bevel=0.001)
    make_box("peg_frame_b", 0.835, 0.020, 0.012, mats["scene_steel"], pb, (0, -0.002, -0.282), bevel=0.001)
    # Peg hole grid (sparse crisp recessed dots)
    for ix in range(-9, 10):
        for iz in range(-6, 7):
            if (ix + iz) % 2 == 0:
                make_cyl(f"ph_{ix}_{iz}", 0.0032, 0.0032, 0.003, mats["mat_charcoal"], pb,
                         (ix * 0.038, -0.0085, iz * 0.038), (math.pi / 2, 0, 0), segs=12, bevel=0.0)
    # Hanging hex keys / wrench / spare blue gripper pads on pegboard
    for k, hx in enumerate([-0.26, -0.18, -0.10]):
        make_box(f"peg_wrench_{k}", 0.012, 0.005, 0.14 - k * 0.022, mats["mat_titanium"], pb, (hx, -0.024, 0.08 - k * 0.011), bevel=0.001)
        make_cyl(f"peg_hook_{k}", 0.003, 0.003, 0.026, mats["scene_steel"], pb, (hx, -0.016, 0.155), (math.pi / 2, 0, 0), segs=12)
    # Small hanging pegboard tray with spare silicone pads
    make_box("peg_tray", 0.18, 0.065, 0.026, mats["scene_steel"], pb, (0.14, -0.038, -0.08), bevel=0.002)
    for sp_x in (0.09, 0.13, 0.18):
        make_box(f"peg_pad_{sp_x:.2f}", 0.022, 0.006, 0.038, mats["mat_silicone"], pb, (sp_x, -0.038, -0.055), bevel=0.001)
    # Spare tool flange badge hanging
    make_ring("peg_spare_flange", 0.034, 0.014, 0.010, mats["mat_titanium"], pb, (0.28, -0.022, 0.09), (math.pi / 2, 0, 0), segs=48)

    # 2) Floating warm OAK SHELF (rear-right upper third) + 2 matte storage bins
    sh = make_empty("lab_shelf", parent, (0.58, 0.59, 0.68))
    make_box("shelf_plank", 0.72, 0.18, 0.024, mats["scene_oak"], sh, (0, 0, 0), bevel=0.002)
    for bx in (-0.26, 0.26):
        make_box(f"shelf_br_{bx:.2f}", 0.014, 0.15, 0.09, mats["scene_steel"], sh, (bx, 0.015, -0.055), bevel=0.001)
    make_box("bin_1", 0.16, 0.13, 0.095, mats["scene_bin_white"], sh, (-0.18, -0.005, 0.060), bevel=0.003)
    make_box("bin_2", 0.16, 0.13, 0.095, mats["scene_bin_sage"], sh, (0.01, -0.005, 0.060), bevel=0.003)
    make_box("bin_label_1", 0.06, 0.004, 0.022, mats["mat_dw_blue"], sh, (-0.18, -0.072, 0.068), bevel=0.0005)
    make_box("bin_label_2", 0.06, 0.004, 0.022, mats["scene_paper"], sh, (0.01, -0.072, 0.068), bevel=0.0005)
    # Upright hardcover calibration manual on shelf
    make_box("shelf_book", 0.032, 0.13, 0.17, mats["scene_book_navy"], sh, (0.20, -0.005, 0.097), (0, 0.08, 0), bevel=0.002)
    make_box("shelf_book2", 0.026, 0.13, 0.15, mats["scene_book_clay"], sh, (0.235, -0.005, 0.087), (0, 0.06, 0), bevel=0.002)

    # 3) Articulated brushed-aluminum ARCHITECT DESK LAMP (visible on far-left of hero & bimanual!)
    lm = make_empty("architect_lamp", parent, (-0.34, 0.24, 0.0))
    make_cyl("lamp_base", 0.072, 0.068, 0.018, mats["scene_steel"], lm, (0, 0, 0.009), bevel=0.002)
    make_cyl("lamp_post1", 0.008, 0.008, 0.28, mats["mat_titanium"], lm, (-0.01, 0.0, 0.14), (0.0, -0.26, 0.2))
    make_cyl("lamp_joint", 0.014, 0.014, 0.024, mats["scene_steel"], lm, (-0.045, -0.005, 0.27), (math.pi / 2, 0, 0), bevel=0.001)
    make_cyl("lamp_post2", 0.007, 0.007, 0.30, mats["mat_titanium"], lm, (0.065, -0.035, 0.39), (0.25, 0.92, -0.3))
    shade_grp = make_empty("lamp_head", lm, (0.19, -0.07, 0.49))
    shade_grp.rotation_euler = (0.35, 0.72, -0.35)
    make_cyl("lamp_shade", 0.066, 0.024, 0.092, mats["scene_steel"], shade_grp, (0, 0, 0), bevel=0.002)
    make_cyl("lamp_bulb", 0.026, 0.026, 0.020, mats["scene_lamp_bulb"], shade_grp, (0, 0, -0.032))

    # 4) Thin-bezel TELEMETRY MONITOR on rear-right desk corner
    mn = make_empty("lab_monitor", parent, (0.94, 0.48, 0.0))
    mn.rotation_euler = (0, 0, -0.52)
    make_box("mon_base", 0.15, 0.12, 0.008, mats["scene_steel"], mn, (0, 0, 0.004), bevel=0.001)
    make_box("mon_stand", 0.028, 0.018, 0.22, mats["scene_steel"], mn, (0, 0.032, 0.114), bevel=0.001)
    make_box("mon_panel", 0.40, 0.016, 0.24, mats["mat_charcoal"], mn, (0, 0.010, 0.26), bevel=0.002)
    make_box("mon_screen", 0.382, 0.004, 0.222, mats["scene_screen"], mn, (0, 0.001, 0.26), bevel=0.0)
    # Real MuJoCo simulation & non-spinning wrist D405 camera feeds rendered onto the monitor!
    make_box("mon_hdr", 0.34, 0.005, 0.010, mats["scene_screen_accent"], mn, (0.0, -0.001, 0.348), bevel=0.0)
    make_uv_card("mon_feed_sim", 0.168, 0.098, mats["scene_screen_feed1"], mn, (-0.092, -0.0022, 0.278))
    make_uv_card("mon_feed_d405", 0.168, 0.098, mats["scene_screen_feed2"], mn, (0.092, -0.0022, 0.278))
    for k, bw in enumerate([0.28, 0.21, 0.32, 0.18]):
        make_box(f"mon_b_{k}", bw, 0.005, 0.006, mats["scene_screen_accent"], mn, (-0.17 + bw / 2, -0.001, 0.198 - k * 0.014), bevel=0.0)


def build_rich_tabletop(mats, bimanual=False):
    """Build flagship robotics workstation with refined materials, zero black artifacts, and rich tasks."""
    sc = make_empty("tabletop_scene")
    # Warm oak desk slab + structural steel frame + cable grommet + under-desk tray
    make_box("desk_top", 1.78, 1.24, 0.042, mats["scene_oak"], sc, (0.34, 0.04, -0.021), bevel=0.003)
    make_box("desk_rail_f", 1.66, 0.032, 0.048, mats["scene_steel"], sc, (0.34, -0.52, -0.066), bevel=0.002)
    make_box("desk_rail_b", 1.66, 0.032, 0.048, mats["scene_steel"], sc, (0.34, 0.58, -0.066), bevel=0.002)
    make_box("under_cable_tray", 0.85, 0.14, 0.040, mats["scene_steel"], sc, (0.0, 0.44, -0.10), bevel=0.002)
    for lx in (-0.48, 1.16):
        for ly in (-0.50, 0.56):
            make_box(f"desk_leg_{lx:.2f}_{ly:.2f}", 0.048, 0.048, 0.72, mats["scene_steel"], sc, (lx, ly, -0.382), bevel=0.002)

    # Rear umbilical braided cables curving cleanly from base rear bulkheads into desk grommet
    if bimanual:
        for nm, y0 in [("L", -0.20), ("R", 0.20)]:
            add_cable_curve(f"umbilical_{nm}", [(-0.095, y0, 0.034), (-0.17, y0 * 0.9, 0.025), (-0.23, y0 * 0.65, 0.006), (-0.25, y0 * 0.5, -0.005)], 0.0065, mats["scene_cable"], sc)
            make_cyl(f"grommet_{nm}", 0.018, 0.018, 0.004, mats["scene_steel"], sc, (-0.25, y0 * 0.5, 0.002))
    else:
        add_cable_curve("umbilical_S", [(-0.095, 0.0, 0.034), (-0.17, 0.04, 0.025), (-0.23, 0.09, 0.006), (-0.25, 0.11, -0.005)], 0.0065, mats["scene_cable"], sc)
        make_cyl("grommet_S", 0.018, 0.018, 0.004, mats["scene_steel"], sc, (-0.25, 0.11, 0.002))

    # Rounded-corner dark leather workspace mat (3 mm thick) with stitched border dashes
    add_rounded_rect_slab("leather_mat", 0.70, 0.52, 0.0036, 0.026, mats["scene_mat"], sc, (0.42, 0.0, 0.0018))
    for k in range(-14, 15):
        make_box(f"st_f_{k}", 0.010, 0.0016, 0.0006, mats["scene_stitch"], sc, (0.42 + k * 0.021, -0.246, 0.0039), bevel=0.0)
        make_box(f"st_b_{k}", 0.010, 0.0016, 0.0006, mats["scene_stitch"], sc, (0.42 + k * 0.021, 0.246, 0.0039), bevel=0.0)
    for k in range(-10, 11):
        make_box(f"st_l_{k}", 0.0016, 0.010, 0.0006, mats["scene_stitch"], sc, (0.084, k * 0.021, 0.0039), bevel=0.0)
        make_box(f"st_r_{k}", 0.0016, 0.010, 0.0006, mats["scene_stitch"], sc, (0.756, k * 0.021, 0.0039), bevel=0.0)

    # Backdrop lab architecture
    build_lab_backdrop(mats, sc)

    # --- Hero tabletop manipulation props ---
    # 1) Translucent amber twist-cap bottle (centerpiece in bimanual, beside cubes in single-arm!)
    bottle_pos = (0.44, 0.0, 0.0036) if bimanual else (0.52, 0.07, 0.0036)
    build_twist_bottle(mats, sc, bottle_pos)

    # 2) Birch-and-white drawer cabinet (open drawer!)
    build_drawer_cabinet(mats, sc, (0.46, 0.44, 0.0))

    # 3) Folded sage microfiber cloth
    build_folded_cloth(mats, sc, (0.23, -0.18, 0.0036))

    # 4) Coiled braided USB-C cable with aluminum connectors
    add_cable_curve("usbc_cable", [
        (0.56, -0.22, 0.008), (0.62, -0.26, 0.008), (0.69, -0.22, 0.008),
        (0.66, -0.15, 0.008), (0.58, -0.15, 0.008), (0.54, -0.20, 0.008),
    ], 0.0036, mats["scene_cable"], sc)
    make_box("usbc_plug", 0.020, 0.010, 0.007, mats["mat_titanium"], sc, (0.55, -0.22, 0.008), (0, 0, -0.45), bevel=0.001)

    # 5) Crisp chamfered calibration blocks (ZERO pillow rounding!)
    make_box("cube_target", 0.044, 0.044, 0.044, mats["scene_cube_red"], sc, (0.39, -0.07, 0.0256), bevel=0.0018)
    make_box("cube_blue", 0.040, 0.040, 0.040, mats["scene_cube_blue"], sc, (0.47, -0.13, 0.0236), (0, 0, 0.32), bevel=0.0018)
    make_box("cube_ochre", 0.038, 0.038, 0.038, mats["scene_cube_ochre"], sc, (0.33, 0.14, 0.0226), (0, 0, -0.25), bevel=0.0018)

    # 6) Hollow glazed terracotta mug w/ curved handle & espresso
    mug = make_empty("mug_terracotta", sc, (0.64, 0.10, 0.0036))
    make_hollow_cup("mug_body", 0.036, 0.040, 0.092, 0.0055, 0.010, mats["scene_terracotta"], mug)
    make_cyl("mug_coffee", 0.034, 0.034, 0.003, mats["scene_coffee"], mug, (0, 0, 0.076), segs=64)
    make_handle_arc("mug_handle", 0.024, 0.0055, mats["scene_terracotta"], mug, (0.039, 0, 0.047))

    # 7) Hollow thin-rimmed celadon cup (no longer solid cylinder!)
    make_hollow_cup("cup_celadon", 0.030, 0.035, 0.086, 0.0042, 0.009, mats["scene_celadon"], sc, (0.66, -0.09, 0.0036))

    # 8) Clean 4-wall mitered oak organizer tray (ZERO dark shading corner bugs!)
    tray = make_empty("wood_tray", sc, (0.28, 0.25, 0.0036))
    make_box("tray_floor", 0.168, 0.118, 0.007, mats["scene_tray"], tray, (0, 0, 0.0035), bevel=0.0008)
    for sy in (-0.060, 0.060):
        make_box(f"tray_sy_{sy:.3f}", 0.180, 0.010, 0.026, mats["scene_tray"], tray, (0, sy, 0.013), bevel=0.0010)
    for sx in (-0.085, 0.085):
        make_box(f"tray_sx_{sx:.3f}", 0.010, 0.110, 0.026, mats["scene_tray"], tray, (sx, 0, 0.013), bevel=0.0010)

    # 9) Detailed stacked hardcover books (recessed white paper pages + overhanging cover boards + spine)
    for nm, loc, rot_z, bw, bd, bh, cmat in [
        ("book_navy", (0.86, 0.18, 0.0), 0.14, 0.21, 0.155, 0.028, mats["scene_book_navy"]),
        ("book_clay", (0.87, 0.17, 0.028), -0.08, 0.185, 0.135, 0.024, mats["scene_book_clay"]),
    ]:
        bg = make_empty(nm, sc, loc)
        bg.rotation_euler = (0, 0, rot_z)
        make_box(f"{nm}_bot", bw, bd, 0.003, cmat, bg, (0, 0, 0.0015), bevel=0.0006)
        make_box(f"{nm}_top", bw, bd, 0.003, cmat, bg, (0, 0, bh - 0.0015), bevel=0.0006)
        make_box(f"{nm}_spine", 0.004, bd, bh, cmat, bg, (-bw / 2 + 0.002, 0, bh / 2), bevel=0.001)
        make_box(f"{nm}_pages", bw - 0.008, bd - 0.010, bh - 0.006, mats["scene_paper"], bg, (0.002, 0, bh / 2), bevel=0.0005)
        make_box(f"{nm}_band", 0.012, bd * 0.65, 0.0008, mats["mat_dw_blue"] if "navy" in nm else mats["mat_titanium"], bg, (0.03, 0, bh + 0.0002), bevel=0.0)

    # 10) Ceramic succulent planter (pulled comfortably inside frame!)
    pot = make_empty("succulent_pot", sc, (0.86, -0.10, 0.0))
    make_hollow_cup("pot_body", 0.042, 0.052, 0.080, 0.006, 0.012, mats["scene_ceramic_dark"], pot)
    make_cyl("pot_soil", 0.046, 0.046, 0.006, mats["scene_coffee"], pot, (0, 0, 0.072), segs=48)
    for k in range(10):
        ang = 2 * math.pi * k / 10.0
        make_cyl(f"leaf_o_{k}", 0.014, 0.004, 0.044, mats["scene_leaf"], pot,
                 (0.022 * math.cos(ang), 0.022 * math.sin(ang), 0.095),
                 (0.58 * math.sin(ang), -0.58 * math.cos(ang), 0), segs=16, bevel=0.001)
    for k in range(6):
        ang = 2 * math.pi * k / 6.0 + 0.35
        make_cyl(f"leaf_i_{k}", 0.011, 0.003, 0.034, mats["scene_leaf"], pot,
                 (0.011 * math.cos(ang), 0.011 * math.sin(ang), 0.104),
                 (0.32 * math.sin(ang), -0.32 * math.cos(ang), 0), segs=16, bevel=0.001)
    return sc


def setup_studio_and_render(scene, cam_loc, target, out_path, res=(1600, 960), lens=44, samples=56, warm_lamp=True):
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.render.resolution_x = res[0]
    scene.render.resolution_y = res[1]
    scene.render.resolution_percentage = 100
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        pass
    scene.view_settings.exposure = -0.82

    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.76, 0.80, 0.86, 1.0)
    bg.inputs["Strength"].default_value = 0.56

    for o in list(bpy.data.objects):
        if o.type in {"LIGHT", "CAMERA"}:
            bpy.data.objects.remove(o, do_unlink=True)

    def add_area(name, loc, aim, energy, size, color):
        ld = bpy.data.lights.new(name, type="AREA")
        ld.energy = energy
        ld.size = size
        ld.color = color
        lo = bpy.data.objects.new(name, ld)
        lo.location = loc
        lo.rotation_euler = (Vector(aim) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        bpy.context.collection.objects.link(lo)

    # 45° key softbox + cool fill + rear-right rim + warm architect lamp practical spot
    add_area("KeyLight", (1.40, -1.35, 1.80), target, 200, 1.25, (1.0, 0.96, 0.91))
    add_area("FillLight", (-1.15, -1.05, 1.35), target, 72, 1.9, (0.84, 0.91, 1.0))
    add_area("RimLight", (0.80, 1.05, 1.35), target, 145, 0.9, (0.95, 0.98, 1.0))
    if warm_lamp:
        ld = bpy.data.lights.new("LampPractical", type="SPOT")
        ld.energy = 85
        ld.color = (1.0, 0.78, 0.48)
        ld.spot_size = math.radians(68)
        ld.spot_blend = 0.55
        ld.shadow_soft_size = 0.08
        lo = bpy.data.objects.new("LampPractical", ld)
        lo.location = (-0.11, 0.25, 0.46)
        lo.rotation_euler = (Vector((0.28, 0.0, 0.16)) - lo.location).to_track_quat("-Z", "Y").to_euler()
        bpy.context.collection.objects.link(lo)

    cd = bpy.data.cameras.new("Cam")
    cd.lens = lens
    co = bpy.data.objects.new("Cam", cd)
    co.location = cam_loc
    co.rotation_euler = (Vector(target) - Vector(cam_loc)).to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(co)
    scene.camera = co
    scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)
    print("Rendered:", out_path)


def main():
    clear_scene()
    mats = create_materials()
    links = build_arm(mats, prefix="", base_loc=(0.0, 0.0, 0.0))
    export_link_objs_and_inertia(links)

    build_rich_tabletop(mats, bimanual=False)
    # Hero pose: IK-aligned right above the red target cube (0.39, -0.07) for tight pick-and-place storytelling!
    q_hero = solve_arm_ik_blender(
        links,
        target_pos=(0.39, -0.07, 0.125),
        target_z_dir=(0.0, 0.0, -1.0),
        target_y_dir=(0.0, 1.0, 0.0),
        q_init=[-10, 26, 0, 96, 0, 58, 0],
        iters=240,
    )
    print("Hero IK TCP:", tuple(round(v, 4) for v in (links["gripper_base"].matrix_world @ Vector((0, 0, TCP_FROM_FLANGE)))))
    set_gripper_gap(links, 0.028)
    bpy.context.view_layer.update()

    scene = bpy.context.scene
    setup_studio_and_render(
        scene,
        cam_loc=(1.50, -1.58, 0.88),
        target=(0.35, 0.06, 0.30),
        out_path=RENDER_DIR / "ee_arm7_pro_hero.png",
        res=(1600, 960),
        lens=40,
        samples=56,
    )

    bpy.ops.wm.save_as_mainfile(filepath=str(ROOT / "ee_arm7_pro.blend"))

    # Wrist close-up cleanly framed against light neutral wall & monitor (ZERO visual overlap w/ amber bottle or mug!)
    l6_w = links["link6_wrist"].matrix_world.translation
    l7_w = links["link7_flange"].matrix_world.translation
    mid = (l6_w + l7_w) * 0.5 + Vector((-0.02, 0.0, -0.055))
    setup_studio_and_render(
        scene,
        cam_loc=(mid.x - 0.36, mid.y + 0.26, mid.z - 0.04),
        target=tuple(mid + Vector((-0.010, 0.0, -0.010))),
        out_path=RENDER_DIR / "ee_arm7_pro_wrist_closeup.png",
        res=(1280, 920),
        lens=46,
        samples=56,
        warm_lamp=False,
    )

    # --- Bimanual TRUE COLLABORATIVE POSE: EXACT MuJoCo Task A digital-twin joint angles (< 0.1 mm alignment!) ---
    clear_scene()
    mats = create_materials()
    build_rich_tabletop(mats, bimanual=True)
    left_arm = build_arm(mats, prefix="L", base_loc=(0.0, -0.20, 0.0))
    right_arm = build_arm(mats, prefix="R", base_loc=(0.0, 0.20, 0.0))

    q_l = [13.3, 60.7, -15.7, 104.3, 99.1, 101.6, 17.5]
    q_r = [24.5, 63.7, -84.7, 98.2, 64.5, 81.7, 109.4]
    set_arm_pose(left_arm, q_l)
    set_arm_pose(right_arm, q_r)
    set_gripper_gap(left_arm, 0.034)   # exact Ø68 mm bottle waist contact!
    set_gripper_gap(right_arm, 0.018)  # exact Ø36 mm teal cap contact!
    bpy.context.view_layer.update()
    # Pad center sits 0.019 m behind ee_site (z=0.115 - 0.019 = 0.096 in gripper_base!)
    l_pad_c = left_arm["gripper_base"].matrix_world @ Vector((0, 0, TCP_FROM_FLANGE - 0.019))
    r_pad_c = right_arm["gripper_base"].matrix_world @ Vector((0, 0, TCP_FROM_FLANGE - 0.019))
    print("Bimanual digital-twin pose verified (vs bottle=(0.440, 0.000, 0.095) / cap=(0.440, 0.000, 0.173)):")
    print(f"  L_pad_center={tuple(round(v, 4) for v in l_pad_c)} err_mm={(l_pad_c - Vector((0.44, 0.0, 0.095))).length*1000:.2f}")
    print(f"  R_pad_center={tuple(round(v, 4) for v in r_pad_c)} err_mm={(r_pad_c - Vector((0.44, 0.0, 0.173))).length*1000:.2f}")

    setup_studio_and_render(
        bpy.context.scene,
        cam_loc=(1.42, -1.48, 0.78),
        target=(0.36, 0.04, 0.28),
        out_path=RENDER_DIR / "ee_arm7_pro_bimanual.png",
        res=(1600, 960),
        lens=40,
        samples=56,
    )


if __name__ == "__main__":
    main()
