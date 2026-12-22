"""Parametric AI-designed 7-DOF collaborative robot arm (EE-Arm7) in Blender 5.3.1.

Generates:
  1. Per-link visual OBJ+MTL meshes (meters, Z-up, in each link's local joint frame)
     with multi-material industrial styling:
       - Pearl ceramic matte white shells
       - Anodized charcoal harmonic-drive joint housings
       - Brushed titanium end caps & rail hardware
       - Signature Every-Embodied teal (#087E74) LED status rings
       - Soft dark-teal ribbed silicone finger pads
  2. Exact mass, center-of-mass, and principal inertia tensor audit (checking
     symmetry, positive definiteness, and triangle inequality I1 + I2 > I3).
  3. Studio-lit hero render (ee_arm7_hero.png) & gripper close-up
     (ee_arm7_gripper_closeup.png) via Blender Cycles.

Usage:
  /snap/bin/blender --background --python design_ee_arm7_blender.py
"""
import json
import math
import os
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

OUT_DIR = Path(__file__).resolve().parent
MESH_DIR = OUT_DIR / "meshes"
RENDER_DIR = OUT_DIR / "renders"
MESH_DIR.mkdir(parents=True, exist_ok=True)
RENDER_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Exact 7-DOF kinematics (matches ee_arm7.xml 1:1!)
#    S-R-S industrial layout: Z - Y - Z - Y - Z - Y - Z
# ---------------------------------------------------------------------------
KINEMATICS = {
    "base_h": 0.110,        # world z -> j1 origin
    "l1_shoulder": 0.150,   # j1 -> j2
    "l2_collar": 0.160,     # j2 -> j3
    "l3_upper": 0.180,      # j3 -> j4
    "l4_elbow": 0.140,      # j4 -> j5
    "l5_forearm": 0.160,    # j5 -> j6
    "l6_wrist": 0.080,      # j6 -> j7
    "l7_flange": 0.044,     # j7 -> gripper_base mounting plane
    "gripper_h": 0.062,     # gripper_base height down to rail center
    "finger_len": 0.072,    # finger body length from rail center to tip
    "pad_center_z": 0.044,  # pad center z relative to rail center
    "pad_half_thick": 0.006,# pad half thickness along Y
}
# Distance from j7 to ee_site (center between finger pads) when gripper points +Z_local
EE_OFFSET_FROM_J7 = KINEMATICS["l7_flange"] + KINEMATICS["gripper_h"] + KINEMATICS["pad_center_z"]

# ---------------------------------------------------------------------------
# 2. Scene reset & PBR Material library
# ---------------------------------------------------------------------------
def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    return scene


def make_mat(name, rgba, metallic=0.0, roughness=0.35, emission=None, emission_strength=0.0):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if emission is not None and "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = emission
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    # Also set viewport diffuse for exporters
    mat.diffuse_color = rgba
    return mat


def build_materials():
    return {
        "ceramic": make_mat("mat_ceramic", (0.895, 0.905, 0.918, 1.0), metallic=0.0, roughness=0.20),
        "charcoal": make_mat("mat_charcoal", (0.042, 0.048, 0.058, 1.0), metallic=0.45, roughness=0.34),
        "titanium": make_mat("mat_titanium", (0.580, 0.610, 0.655, 1.0), metallic=0.94, roughness=0.22),
        "teal_led": make_mat(
            "mat_dw_blue",
            (0.025, 0.180, 0.560, 1.0),
            metallic=0.12,
            roughness=0.16,
            emission=(0.14, 0.45, 0.90, 1.0),
            emission_strength=3.2,
        ),
        "silicone": make_mat("mat_silicone", (0.022, 0.120, 0.340, 1.0), metallic=0.0, roughness=0.78),
        "cube_wood": make_mat("mat_cube", (0.640, 0.205, 0.095, 1.0), metallic=0.0, roughness=0.40),
    }


# ---------------------------------------------------------------------------
# 3. Sleek bmesh modeling helpers
# ---------------------------------------------------------------------------
def add_obj_from_bm(name, bm, mat, parent=None, bevel_width=0.0, smooth=True):
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    if bevel_width > 0.0:
        edges = [e for e in bm.edges if e.calc_face_angle(0.0) > math.radians(28)]
        if edges:
            bmesh.ops.bevel(
                bm,
                geom=edges,
                offset=bevel_width,
                segments=3,
                affect="EDGES",
                clamp_overlap=True,
            )
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    if smooth:
        for poly in mesh.polygons:
            poly.use_smooth = True
    mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    if parent is not None:
        obj.parent = parent
    return obj


def loft_profile(name, rings, mat, parent=None, segs=48, cap_bottom=True, cap_top=True):
    """Loft a smooth surface through rings = [(z, rx, ry, cx, cy), ...]."""
    bm = bmesh.new()
    verts_rings = []
    for z, rx, ry, cx, cy in rings:
        ring = []
        for i in range(segs):
            a = 2.0 * math.pi * i / segs
            v = bm.verts.new((cx + rx * math.cos(a), cy + ry * math.sin(a), z))
            ring.append(v)
        verts_rings.append(ring)
    for r0, r1 in zip(verts_rings[:-1], verts_rings[1:]):
        for i in range(segs):
            j = (i + 1) % segs
            bm.faces.new((r0[i], r0[j], r1[j], r1[i]))
    if cap_bottom:
        bm.faces.new(list(reversed(verts_rings[0])))
    if cap_top:
        bm.faces.new(verts_rings[-1])
    return add_obj_from_bm(name, bm, mat, parent=parent, smooth=True)


def make_cyl(name, radius, depth, loc, rot_euler, mat, parent=None, segs=48, bevel=0.002):
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=segs,
        radius1=radius,
        radius2=radius,
        depth=depth,
    )
    mat_t = Matrix.Translation(loc) @ Euler(rot_euler, "XYZ").to_matrix().to_4x4()
    bmesh.ops.transform(bm, matrix=mat_t, verts=bm.verts)
    return add_obj_from_bm(name, bm, mat, parent=parent, bevel_width=bevel, smooth=True)


def make_box(name, size_xyz, loc, mat, parent=None, bevel=0.003, rot_euler=(0, 0, 0)):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    sx, sy, sz = size_xyz
    bmesh.ops.scale(bm, vec=(sx, sy, sz), verts=bm.verts)
    mat_t = Matrix.Translation(loc) @ Euler(rot_euler, "XYZ").to_matrix().to_4x4()
    bmesh.ops.transform(bm, matrix=mat_t, verts=bm.verts)
    return add_obj_from_bm(name, bm, mat, parent=parent, bevel_width=bevel, smooth=True)


def make_led_ring(name, r_outer, r_inner, h, loc, rot_euler, mat, parent=None, segs=56):
    bm = bmesh.new()
    top_o, top_i, bot_o, bot_i = [], [], [], []
    hz = h / 2.0
    for i in range(segs):
        a = 2.0 * math.pi * i / segs
        ca, sa = math.cos(a), math.sin(a)
        top_o.append(bm.verts.new((r_outer * ca, r_outer * sa, hz)))
        top_i.append(bm.verts.new((r_inner * ca, r_inner * sa, hz)))
        bot_o.append(bm.verts.new((r_outer * ca, r_outer * sa, -hz)))
        bot_i.append(bm.verts.new((r_inner * ca, r_inner * sa, -hz)))
    for i in range(segs):
        j = (i + 1) % segs
        bm.faces.new((bot_o[i], bot_o[j], top_o[j], top_o[i]))
        bm.faces.new((top_i[i], top_i[j], bot_i[j], bot_i[i]))
        bm.faces.new((top_o[i], top_o[j], top_i[j], top_i[i]))
        bm.faces.new((bot_i[i], bot_i[j], bot_o[j], bot_o[i]))
    mat_t = Matrix.Translation(loc) @ Euler(rot_euler, "XYZ").to_matrix().to_4x4()
    bmesh.ops.transform(bm, matrix=mat_t, verts=bm.verts)
    return add_obj_from_bm(name, bm, mat, parent=parent, smooth=True)


def add_bolt_ring(prefix, n_bolts, bolt_r, z_pos, head_r, head_h, mat, parent, rot_axis="Z"):
    objs = []
    for i in range(n_bolts):
        ang = 2.0 * math.pi * i / n_bolts + math.pi / n_bolts
        if rot_axis == "Z":
            loc = (bolt_r * math.cos(ang), bolt_r * math.sin(ang), z_pos)
            rot = (0, 0, 0)
        else:
            loc = (bolt_r * math.cos(ang), z_pos, bolt_r * math.sin(ang))
            rot = (math.pi / 2, 0, 0)
        objs.append(make_cyl(f"{prefix}_{i}", head_r, head_h, loc, rot, mat, parent, segs=6, bevel=0.0005))
    return objs


def make_empty(name, parent=None, loc=(0, 0, 0)):
    obj = bpy.data.objects.new(name, None)
    bpy.context.scene.collection.objects.link(obj)
    obj.location = loc
    if parent is not None:
        obj.parent = parent
    return obj


# ---------------------------------------------------------------------------
# 4. Build every link in its own clean local frame (exported directly to OBJ!)
# ---------------------------------------------------------------------------
def build_ee_arm7(mats):
    K = KINEMATICS
    links = {}  # name -> (empty_root, list_of_mesh_objs, density_kg_m3)

    # --- LINK 0: Base pedestal (z=0..0.110) ---
    r0 = make_empty("link0_base")
    o0 = []
    o0.append(make_cyl("l0_flange", 0.098, 0.016, (0, 0, 0.008), (0, 0, 0), mats["charcoal"], r0, segs=64, bevel=0.003))
    o0.append(loft_profile(
        "l0_shell",
        [
            (0.014, 0.090, 0.090, 0, 0),
            (0.032, 0.082, 0.082, 0, 0),
            (0.072, 0.070, 0.070, 0, 0),
            (0.098, 0.066, 0.066, 0, 0),
            (0.104, 0.062, 0.062, 0, 0),
        ],
        mats["ceramic"], r0, segs=64,
    ))
    o0.append(make_led_ring("l0_led", 0.0655, 0.059, 0.005, (0, 0, 0.104), (0, 0, 0), mats["teal_led"], r0))
    o0.append(make_cyl("l0_collar", 0.060, 0.008, (0, 0, 0.107), (0, 0, 0), mats["charcoal"], r0, segs=56, bevel=0.001))
    o0.extend(add_bolt_ring("l0_bolt", 6, 0.084, 0.017, 0.0045, 0.004, mats["titanium"], r0))
    links["link0_base"] = (r0, o0, 2.8)  # target mass kg

    # --- LINK 1: Shoulder turret (j1 origin at z=0.110; spans z_local 0..0.150) ---
    r1 = make_empty("link1_shoulder", r0, (0, 0, K["base_h"]))
    o1 = []
    o1.append(make_cyl("l1_ring", 0.061, 0.016, (0, 0, 0.008), (0, 0, 0), mats["charcoal"], r1, segs=56, bevel=0.002))
    o1.append(loft_profile(
        "l1_body",
        [
            (0.014, 0.060, 0.058, 0, 0),
            (0.050, 0.062, 0.058, 0, 0),
            (0.105, 0.058, 0.056, 0, 0),
            (0.140, 0.052, 0.054, 0, 0),
            (0.160, 0.044, 0.050, 0, 0),
        ],
        mats["ceramic"], r1, segs=56,
    ))
    # Shoulder pitch actuator drum centered at z=0.150 (axis Y)
    o1.append(make_cyl("l1_j2_drum", 0.052, 0.126, (0, 0, K["l1_shoulder"]), (math.pi/2, 0, 0), mats["charcoal"], r1, segs=56, bevel=0.004))
    for s in (-1, 1):
        o1.append(make_cyl(f"l1_cap_{s}", 0.042, 0.008, (0, s*0.064, K["l1_shoulder"]), (math.pi/2, 0, 0), mats["titanium"], r1, segs=48, bevel=0.002))
        o1.append(make_led_ring(f"l1_led_{s}", 0.047, 0.043, 0.003, (0, s*0.064, K["l1_shoulder"]), (math.pi/2, 0, 0), mats["teal_led"], r1))
    links["link1_shoulder"] = (r1, o1, 2.3)

    # --- LINK 2: Shoulder yoke to roll j3 (j2 origin at [0,0,0.150] in link1; spans z_local 0..0.160) ---
    r2 = make_empty("link2_arm_root", r1, (0, 0, K["l1_shoulder"]))
    o2 = []
    # Side yoke arms gripping the drum smoothly
    o2.append(loft_profile(
        "l2_core",
        [
            (0.018, 0.052, 0.072, 0, 0),
            (0.045, 0.056, 0.074, 0, 0),
            (0.085, 0.052, 0.058, 0, 0),
            (0.130, 0.048, 0.048, 0, 0),
            (0.152, 0.047, 0.047, 0, 0),
        ],
        mats["ceramic"], r2, segs=56,
    ))
    for s in (-1, 1):
        o2.append(make_box(f"l2_cheek_{s}", (0.074, 0.014, 0.078), (0, s*0.067, 0.020), mats["ceramic"], r2, bevel=0.005))
        o2.append(make_cyl(f"l2_boss_{s}", 0.026, 0.018, (0, s*0.069, 0.0), (math.pi/2, 0, 0), mats["titanium"], r2, segs=36, bevel=0.002))
    o2.append(make_cyl("l2_j3_collar", 0.048, 0.014, (0, 0, K["l2_collar"]-0.007), (0, 0, 0), mats["charcoal"], r2, segs=48, bevel=0.002))
    links["link2_arm_root"] = (r2, o2, 1.9)

    # --- LINK 3: Upper arm to elbow j4 (j3 origin at [0,0,0.160]; spans z_local 0..0.180) ---
    r3 = make_empty("link3_upper_arm", r2, (0, 0, K["l2_collar"]))
    o3 = []
    o3.append(make_cyl("l3_ring", 0.049, 0.012, (0, 0, 0.006), (0, 0, 0), mats["charcoal"], r3, segs=48, bevel=0.0015))
    o3.append(loft_profile(
        "l3_fairing",
        [
            (0.010, 0.048, 0.048, 0, 0),
            (0.045, 0.052, 0.049, 0, 0),
            (0.110, 0.049, 0.046, 0, 0),
            (0.158, 0.045, 0.044, 0, 0),
            (0.180, 0.038, 0.042, 0, 0),
        ],
        mats["ceramic"], r3, segs=56,
    ))
    # Subtle side accent strip on ceramic shell
    o3.append(make_box("l3_stripe", (0.005, 0.098, 0.085), (0.0, 0.0, 0.090), mats["charcoal"], r3, bevel=0.002))
    # Elbow pitch drum centered at z=0.180 (axis Y)
    o3.append(make_cyl("l3_j4_drum", 0.044, 0.110, (0, 0, K["l3_upper"]), (math.pi/2, 0, 0), mats["charcoal"], r3, segs=56, bevel=0.0035))
    for s in (-1, 1):
        o3.append(make_cyl(f"l3_cap_{s}", 0.034, 0.008, (0, s*0.056, K["l3_upper"]), (math.pi/2, 0, 0), mats["titanium"], r3, segs=40, bevel=0.0015))
        o3.append(make_led_ring(f"l3_led_{s}", 0.039, 0.035, 0.003, (0, s*0.056, K["l3_upper"]), (math.pi/2, 0, 0), mats["teal_led"], r3))
    links["link3_upper_arm"] = (r3, o3, 1.8)

    # --- LINK 4: Elbow yoke to j5 (j4 origin at [0,0,0.180]; spans z_local 0..0.140) ---
    r4 = make_empty("link4_elbow", r3, (0, 0, K["l3_upper"]))
    o4 = []
    o4.append(loft_profile(
        "l4_body",
        [
            (0.015, 0.044, 0.062, 0, 0),
            (0.042, 0.048, 0.062, 0, 0),
            (0.082, 0.044, 0.048, 0, 0),
            (0.125, 0.041, 0.041, 0, 0),
            (0.136, 0.040, 0.040, 0, 0),
        ],
        mats["ceramic"], r4, segs=48,
    ))
    for s in (-1, 1):
        o4.append(make_box(f"l4_cheek_{s}", (0.064, 0.012, 0.068), (0, s*0.058, 0.018), mats["ceramic"], r4, bevel=0.004))
        o4.append(make_cyl(f"l4_boss_{s}", 0.022, 0.016, (0, s*0.060, 0.0), (math.pi/2, 0, 0), mats["titanium"], r4, segs=32, bevel=0.0015))
    o4.append(make_cyl("l4_j5_collar", 0.041, 0.012, (0, 0, K["l4_elbow"]-0.006), (0, 0, 0), mats["charcoal"], r4, segs=48, bevel=0.0015))
    links["link4_elbow"] = (r4, o4, 1.4)

    # --- LINK 5: Sculpted forearm to wrist j6 (j5 origin at [0,0,0.140]; spans z_local 0..0.160) ---
    r5 = make_empty("link5_forearm", r4, (0, 0, K["l4_elbow"]))
    o5 = []
    o5.append(make_cyl("l5_ring", 0.042, 0.010, (0, 0, 0.005), (0, 0, 0), mats["charcoal"], r5, segs=48, bevel=0.0015))
    o5.append(loft_profile(
        "l5_shell",
        [
            (0.008, 0.041, 0.041, 0, 0),
            (0.045, 0.044, 0.041, 0, 0),
            (0.105, 0.039, 0.037, 0, 0),
            (0.145, 0.034, 0.034, 0, 0),
            (0.160, 0.030, 0.032, 0, 0),
        ],
        mats["ceramic"], r5, segs=48,
    ))
    o5.append(make_cyl("l5_j6_drum", 0.035, 0.088, (0, 0, K["l5_forearm"]), (math.pi/2, 0, 0), mats["charcoal"], r5, segs=48, bevel=0.003))
    for s in (-1, 1):
        o5.append(make_cyl(f"l5_cap_{s}", 0.026, 0.007, (0, s*0.045, K["l5_forearm"]), (math.pi/2, 0, 0), mats["titanium"], r5, segs=36, bevel=0.0015))
        o5.append(make_led_ring(f"l5_led_{s}", 0.031, 0.028, 0.0028, (0, s*0.045, K["l5_forearm"]), (math.pi/2, 0, 0), mats["teal_led"], r5))
    links["link5_forearm"] = (r5, o5, 1.2)

    # --- LINK 6: Wrist pitch yoke to j7 (j6 origin at [0,0,0.160]; spans z_local 0..0.080) ---
    r6 = make_empty("link6_wrist", r5, (0, 0, K["l5_forearm"]))
    o6 = []
    o6.append(loft_profile(
        "l6_body",
        [
            (0.012, 0.035, 0.049, 0, 0),
            (0.038, 0.036, 0.046, 0, 0),
            (0.068, 0.034, 0.035, 0, 0),
            (0.078, 0.033, 0.033, 0, 0),
        ],
        mats["ceramic"], r6, segs=48,
    ))
    for s in (-1, 1):
        o6.append(make_box(f"l6_cheek_{s}", (0.048, 0.010, 0.052), (0, s*0.047, 0.014), mats["ceramic"], r6, bevel=0.003))
    links["link6_wrist"] = (r6, o6, 0.8)

    # --- LINK 7: Flange & gripper base (j7 origin at [0,0,0.080]) ---
    r7 = make_empty("link7_flange", r6, (0, 0, K["l6_wrist"]))
    o7 = []
    o7.append(make_cyl("l7_flange", 0.034, 0.016, (0, 0, 0.008), (0, 0, 0), mats["charcoal"], r7, segs=48, bevel=0.002))
    o7.append(make_led_ring("l7_led", 0.035, 0.030, 0.004, (0, 0, 0.018), (0, 0, 0), mats["teal_led"], r7))
    o7.append(make_cyl("l7_adapter", 0.031, 0.024, (0, 0, 0.031), (0, 0, 0), mats["titanium"], r7, segs=48, bevel=0.002))
    o7.extend(add_bolt_ring("l7_bolt", 6, 0.024, 0.043, 0.0026, 0.003, mats["charcoal"], r7))

    # Sculpted parallel-jaw gripper body integrated onto link7 (z=0.044..0.106)
    gz0 = K["l7_flange"]
    o7.append(make_box("g_body_upper", (0.056, 0.118, 0.044), (0, 0, gz0 + 0.022), mats["ceramic"], r7, bevel=0.008))
    o7.append(make_box("g_side_trim", (0.060, 0.098, 0.016), (0, 0, gz0 + 0.026), mats["charcoal"], r7, bevel=0.003))
    o7.append(make_box("g_rail_housing", (0.048, 0.128, 0.020), (0, 0, gz0 + 0.052), mats["charcoal"], r7, bevel=0.004))
    # Twin chrome linear guide rails visibly spanning inside the housing
    for sx in (-0.014, 0.014):
        o7.append(make_cyl(f"g_rail_{sx:.3f}", 0.0055, 0.116, (sx, 0, gz0 + 0.062), (math.pi/2, 0, 0), mats["titanium"], r7, segs=24, bevel=0.0005))
    links["link7_flange"] = (r7, o7, 0.95)

    # --- LEFT FINGER (origin at inner pad face y=+q_f, rail center z=gz0+0.062) ---
    # Local coords: +Y is outward from pad face, +Z is toward tip
    # Inner silicone pad face sits at y_local = 0!
    def build_finger(name, sign_y):
        rf = make_empty(name, r7, (0, sign_y * 0.032, gz0 + 0.062))
        of = []
        # Sliding carriage riding directly on the twin chrome rails
        of.append(make_box(f"{name}_carriage", (0.034, 0.020, 0.020), (0, sign_y * 0.012, 0.0), mats["titanium"], rf, bevel=0.0025))
        # Tapered anodized jaw bracket stepping down along +Z
        of.append(make_box(f"{name}_jaw", (0.028, 0.014, 0.066), (0, sign_y * 0.013, 0.037), mats["charcoal"], rf, bevel=0.0025))
        # High-grip silicone pad whose INNER face is exactly y_local = 0!
        of.append(make_box(f"{name}_pad", (0.028, 0.012, 0.052), (0, sign_y * 0.006, 0.044), mats["silicone"], rf, bevel=0.0018))
        # 3 subtle grip ribs across the silicone pad (recessed slightly so contact box stays flush)
        for rz in (0.030, 0.044, 0.058):
            of.append(make_box(f"{name}_rib_{rz:.3f}", (0.025, 0.0025, 0.003), (0, sign_y * 0.0012, rz), mats["teal_led"], rf, bevel=0.0005))
        # 2 M3 socket screws on jaw outer face
        for sz in (0.028, 0.054):
            of.append(make_cyl(f"{name}_scr_{sz:.3f}", 0.0032, 0.003, (0, sign_y * 0.0205, sz), (math.pi/2, 0, 0), mats["titanium"], rf, segs=12, bevel=0.0004))
        return rf, of

    rf_l, of_l = build_finger("left_finger", +1.0)
    rf_r, of_r = build_finger("right_finger", -1.0)
    links["left_finger"] = (rf_l, of_l, 0.09)
    links["right_finger"] = (rf_r, of_r, 0.09)

    return links


# ---------------------------------------------------------------------------
# 5. Compute exact mesh-derived CoM & principal inertia tensors (triangle ineq!)
# ---------------------------------------------------------------------------
def compute_link_inertia(objs, target_mass):
    """Exact tetrahedral signed-volume moment of inertia relative to link origin,
    then shifted to CoM via parallel-axis theorem and scaled to target_mass.
    """
    vol_total = 0.0
    com_acc = Vector((0.0, 0.0, 0.0))
    # Accumulate covariance C_ij = integral(x_i x_j dV) about origin
    cov = [[0.0]*3 for _ in range(3)]
    depsgraph = bpy.context.evaluated_depsgraph_get()
    for obj in objs:
        # Local transform relative to parent link empty
        M = obj.matrix_local
        mesh = obj.to_mesh(preserve_all_data_layers=False, depsgraph=depsgraph)
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bmesh.ops.triangulate(bm, faces=bm.faces)
        for f in bm.faces:
            v0, v1, v2 = [M @ v.co for v in f.verts]
            det = v0.dot(v1.cross(v2))
            v_tet = det / 6.0
            vol_total += v_tet
            com_acc += v_tet * (v0 + v1 + v2) / 4.0
            # Exact tetrahedron second-moment matrix (canonical formula)
            s = [v0, v1, v2]
            for i in range(3):
                for j in range(3):
                    val = (
                        s[0][i]*s[0][j] + s[1][i]*s[1][j] + s[2][i]*s[2][j]
                        + 0.5*(s[0][i]*s[1][j] + s[1][i]*s[0][j]
                             + s[0][i]*s[2][j] + s[2][i]*s[0][j]
                             + s[1][i]*s[2][j] + s[2][i]*s[1][j])
                    ) / 10.0
                    cov[i][j] += v_tet * val
        bm.free()
        obj.to_mesh_clear()

    if abs(vol_total) < 1e-12:
        raise RuntimeError("Zero volume link!")
    sign = 1.0 if vol_total > 0 else -1.0
    vol = abs(vol_total)
    com = com_acc / vol_total
    density = target_mass / vol
    # Shift covariance to CoM: C_com = C - V * com * com^T
    c = [[sign * cov[i][j] - vol * com[i] * com[j] for j in range(3)] for i in range(3)]
    # Inertia tensor I = density * (tr(C)*I - C)
    tr = c[0][0] + c[1][1] + c[2][2]
    I = [[density * ((tr if i == j else 0.0) - c[i][j]) for j in range(3)] for i in range(3)]
    # Symmetrize cleanly
    for i in range(3):
        for j in range(i + 1, 3):
            avg = 0.5 * (I[i][j] + I[j][i])
            I[i][j] = I[j][i] = avg
    # Eigenvalues (numpy not required — use tiny Jacobi 3x3)
    import numpy as np
    evals, evecs = np.linalg.eigh(np.array(I))
    assert np.all(evals > 0), f"Non-PD inertia: {evals}"
    assert evals[0] + evals[1] > evals[2] and evals[1] + evals[2] > evals[0] and evals[0] + evals[2] > evals[1], f"Triangle ineq failed: {evals}"
    return {
        "mass": round(float(target_mass), 6),
        "volume_cm3": round(float(vol * 1e6), 2),
        "com": [round(float(com[0]), 6), round(float(com[1]), 6), round(float(com[2]), 6)],
        "inertia_full": [
            round(float(I[0][0]), 8), round(float(I[1][1]), 8), round(float(I[2][2]), 8),
            round(float(I[0][1]), 8), round(float(I[0][2]), 8), round(float(I[1][2]), 8),
        ],
        "principal": [round(float(x), 8) for x in evals],
        "tri_ineq_margin": round(float(evals[0] + evals[1] - evals[2]), 8),
    }


# ---------------------------------------------------------------------------
# 6. Export per-link multi-material OBJs (in each link's local coordinate frame)
# ---------------------------------------------------------------------------
def export_link_objs(links):
    inertia_report = {}
    for link_name, (root, objs, target_mass) in links.items():
        inertia_report[link_name] = compute_link_inertia(objs, target_mass)
        # Export separate mesh per material group so MuJoCo can color every material cleanly!
        by_mat = {}
        for o in objs:
            mname = o.data.materials[0].name
            by_mat.setdefault(mname, []).append(o)
        exported_parts = []
        for mname, group_objs in by_mat.items():
            bpy.ops.object.select_all(action="DESELECT")
            clones = []
            for o in group_objs:
                cp = o.copy()
                cp.data = o.data.copy()
                cp.parent = None
                cp.matrix_world = o.matrix_local.copy()
                bpy.context.scene.collection.objects.link(cp)
                clones.append(cp)
            bpy.ops.object.select_all(action="DESELECT")
            for cp in clones:
                cp.select_set(True)
            bpy.context.view_layer.objects.active = clones[0]
            if len(clones) > 1:
                bpy.ops.object.join()
            joined = bpy.context.view_layer.objects.active
            out_obj = MESH_DIR / f"{link_name}__{mname}.obj"
            bpy.ops.wm.obj_export(
                filepath=str(out_obj),
                export_selected_objects=True,
                export_materials=False,
                export_normals=True,
                export_uv=False,
                forward_axis="Y",
                up_axis="Z",
            )
            exported_parts.append(out_obj.name)
            mesh_data = joined.data
            bpy.data.objects.remove(joined, do_unlink=True)
            bpy.data.meshes.remove(mesh_data)
        inertia_report[link_name]["meshes"] = exported_parts
        print(f"[INERTIA] {link_name:16s} m={target_mass:.2f}kg V={inertia_report[link_name]['volume_cm3']:6.1f}cm3 I={inertia_report[link_name]['principal']} margin={inertia_report[link_name]['tri_ineq_margin']:.2e}", flush=True)

    (OUT_DIR / "ee_arm7_inertia.json").write_text(json.dumps(inertia_report, indent=2), encoding="utf-8")
    return inertia_report


# ---------------------------------------------------------------------------
# 7. Pose the arm gracefully & render Blender Cycles studio hero shot!
# ---------------------------------------------------------------------------
def setup_studio_and_render(scene, links, mats):
    # Pose joints in a dynamic sculpted S-arch reaching toward a terracotta cube!
    links["link1_shoulder"][0].rotation_euler = (0, 0, math.radians(-18))
    links["link2_arm_root"][0].rotation_euler = (0, math.radians(28), 0)
    links["link3_upper_arm"][0].rotation_euler = (0, 0, math.radians(0))
    links["link4_elbow"][0].rotation_euler = (0, math.radians(82), 0)
    links["link5_forearm"][0].rotation_euler = (0, 0, math.radians(0))
    links["link6_wrist"][0].rotation_euler = (0, math.radians(70), 0)
    links["link7_flange"][0].rotation_euler = (0, 0, math.radians(18))

    # Clean studio floor sweep
    floor_mat = make_mat("mat_studio_floor", (0.91, 0.93, 0.95, 1.0), metallic=0.0, roughness=0.45)
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=6.0)
    floor = add_obj_from_bm("studio_floor", bm, floor_mat, smooth=False)
    floor.location = (0, 0, 0)

    # Terracotta target cube on floor in front of gripper
    cube = make_box("hero_cube", (0.046, 0.046, 0.046), (0.37, -0.12, 0.023), mats["cube_wood"], bevel=0.0025)

    # Soft studio world with luxury contrast
    floor_mat.node_tree.nodes.get("Principled BSDF").inputs["Base Color"].default_value = (0.83, 0.86, 0.89, 1.0)
    floor_mat.node_tree.nodes.get("Principled BSDF").inputs["Roughness"].default_value = 0.38
    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.85, 0.88, 0.92, 1.0)
    bg.inputs["Strength"].default_value = 0.22

    def add_area_light(name, loc, target, energy, color, size):
        ld = bpy.data.lights.new(name=name, type="AREA")
        ld.energy = energy
        ld.color = color
        ld.size = size
        lo = bpy.data.objects.new(name, ld)
        scene.collection.objects.link(lo)
        lo.location = loc
        direction = Vector(target) - Vector(loc)
        lo.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

    add_area_light("KeyLight", (1.35, -1.55, 1.75), (0.18, -0.02, 0.30), 110.0, (1.0, 0.96, 0.90), 1.05)
    add_area_light("FillLight", (-1.5, -1.0, 1.0), (0.18, -0.02, 0.30), 28.0, (0.78, 0.87, 1.0), 1.8)
    add_area_light("RimLight", (-0.5, 1.55, 1.45), (0.18, -0.02, 0.36), 85.0, (0.90, 0.96, 1.0), 1.0)

    # Camera setup helper
    cam_data = bpy.data.cameras.new("HeroCam")
    cam_data.lens = 50.0
    cam_obj = bpy.data.objects.new("HeroCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    def look_at(loc, target):
        cam_obj.location = loc
        direction = Vector(target) - Vector(loc)
        cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 64
    scene.cycles.use_denoising = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.resolution_percentage = 100
    scene.view_settings.view_transform = "AgX"

    # Hero 3/4 view (full arm + unclipped terracotta cube + crisp shadow)
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 900
    look_at((1.22, -1.16, 0.68), (0.18, -0.04, 0.25))
    scene.render.filepath = str(RENDER_DIR / "ee_arm7_hero.png")
    bpy.ops.render.render(write_still=True)
    print(f"SAVED {scene.render.filepath}", flush=True)

    # Close-up of gripper & rails (framed cleanly to show housing, twin rails & blue pads)
    scene.render.resolution_x = 960
    scene.render.resolution_y = 720
    look_at((0.66, -0.44, 0.23), (0.37, -0.11, 0.165))
    scene.render.filepath = str(RENDER_DIR / "ee_arm7_gripper_closeup.png")
    bpy.ops.render.render(write_still=True)
    print(f"SAVED {scene.render.filepath}", flush=True)


def main():
    scene = reset_scene()
    mats = build_materials()
    links = build_ee_arm7(mats)
    export_link_objs(links)
    setup_studio_and_render(scene, links, mats)
    # Save .blend file for readers who want to inspect or remix!
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_DIR / "ee_arm7.blend"))
    print("DONE EE-Arm7 Blender build!", flush=True)


if __name__ == "__main__":
    main()
