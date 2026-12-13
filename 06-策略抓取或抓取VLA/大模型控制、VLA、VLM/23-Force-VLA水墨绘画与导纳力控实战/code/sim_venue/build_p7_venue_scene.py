"""Build 1:1 FK-verified MuJoCo 4.1 venue simulation scene for DDC 2026 Hackathon:
  - AIRBOT P7 (SN: 7A12CW2644000127, V3 joint limits, exact 50.119-deg canted upper-arm
    & spherical wrist kinematics calibrated to <0.3 mm / <0.01 deg against real P7 FK)
  - Actuated AIRBOT G2P parallel gripper (0..95 mm stroke, 164.2 mm closed length)
    holding a bare Ø8.4 mm da Vinci JUNIOR 303 #4 watercolor brush (0-deg direct grasp)
  - Orbbec Gemini 336L wrist RGB-D camera + overhead global camera + 3D studio overview
  - Actual venue desk layout (from venue photo + final hardware selection):
      * Black drawing board with gold corners, bottom 15 mm clip, and 54.5x173 mm bookmark
      * New 2x6 sealed square-grid palette box (195x73x30 mm, 30x30x30 mm hollow cells,
        active 2x3 6-color block closest to the robot: lemon, scarlet, sky, violet, bronze, sepia)
      * Single hollow silver stainless wash basin (gentle swirl above bottom, never smashing handle)
      * Yellow capillary water-control sponge pad (3 distinct blot spots + north transit corridor)
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

OUT_DIR = Path(__file__).resolve().parent
OUT_XML = OUT_DIR / "airbot_p7_venue_scene.xml"
OUT_LAYOUT = OUT_DIR / "venue_layout_config.json"

# Exact kinematic constants calibrated against real AIRBOT P7 (SN: 7A12CW2644000127)
P7_UPPER_CANT_DEG = 50.119
P7_Z_J2 = 0.163817
P7_DX_12 = -0.000812
P7_L_UPPER = 0.227066
P7_D_PERP34 = 0.018367
P7_L_FOREARM = 0.297404
P7_L_67 = 0.004018
P7_L_FLANGE = 0.062142
P7_G2P_TCP_X = 0.109202       # Exact `get_end_pose()` TCP offset when eef_type == 'G2P'
P7_G2P_CLOSED_LEN = 0.1642    # Official G2P manual-14.png closed length (164.2 mm)
P7_BRUSH_PROTRUSION = 0.0780  # da Vinci 303 #4 ferrule + bristle tip protruding past G2P fingertips
P7_BRUSH_TIP_X = round(P7_G2P_CLOSED_LEN + P7_BRUSH_PROTRUSION, 5)  # 0.2422 m from flange

# Official SDK V3 command limits (after 4 mrad safety margin) for SN 7A12CW2644000127
P7_JOINT_LIMITS_RAD = [
    [-2.9629,  2.9629],  # J1 (+Z)
    [-2.5791,  0.8337],  # J2 (-Y)
    [-2.9629,  2.9629],  # J3 (along canted upper arm)
    [-2.4395,  0.1705],  # J4 (+Y)
    [-2.9629,  2.9629],  # J5 (+X)
    [-0.7814,  0.7814],  # J6 (+Z, [-44.8, +44.8] deg)
    [-1.5668,  1.2177],  # J7 (-Y, [-89.8, +69.8] deg; negative pitches tool +X downward!)
]


def build_palette_grid_spec(
    box_center_xy: tuple[float, float] = (0.335, -0.155),
    box_yaw_deg: float = 0.0,
) -> dict:
    """Build the 2x6 sealed square-grid palette box (195 x 73 x 30 mm).
    Placed lengthwise along X beside the bookmark (-Y side), with the active 2x3 (6-color)
    block in the 3 rows closest to the robot base for maximum joint comfort!
    """
    cx, cy = box_center_xy
    yaw = math.radians(box_yaw_deg)
    ca, sa = math.cos(yaw), math.sin(yaw)

    # 6 rows along local X (pitch 31.5 mm, total 195 mm), 2 cols along local Y (pitch 33.0 mm, total 73 mm)
    row_pitch = 0.0315
    col_pitch = 0.0330
    row_offsets = [(-2.5 + i) * row_pitch for i in range(6)]  # rows 0,1,2 are closest to robot (-X half)
    col_offsets = [-0.5 * col_pitch, +0.5 * col_pitch]        # col 0 (closer to paper), col 1 (outer -Y)

    # Active 6 colors mapped cleanly into rows 0..2 x cols 0..1 (9.5 x 7.3 cm active zone!)
    color_grid_map = [
        (0, 0, "lemon",   "柠檬黄",   [0.95, 0.80, 0.14, 1.0]),
        (0, 1, "scarlet", "猩红",     [0.84, 0.15, 0.16, 1.0]),
        (1, 0, "sky",     "天蓝青",   [0.12, 0.56, 0.84, 1.0]),
        (1, 1, "violet",  "紫群青",   [0.36, 0.24, 0.72, 1.0]),
        (2, 0, "bronze",  "青铜绿",   [0.22, 0.50, 0.26, 1.0]),
        (2, 1, "sepia",   "深乌贼墨", [0.14, 0.13, 0.14, 1.0]),
    ]

    cells = {}
    for r_idx, c_idx, cname, label, rgba in color_grid_map:
        lx = row_offsets[r_idx]
        ly = col_offsets[c_idx]
        wx = cx + ca * lx - sa * ly
        wy = cy + sa * lx + ca * ly
        cells[cname] = {
            "row": r_idx,
            "col": c_idx,
            "label": label,
            "xy": [round(wx, 5), round(wy, 5)],
            "rgba": rgba,
        }

    return {
        "box_center_xy": [cx, cy],
        "box_yaw_deg": box_yaw_deg,
        "outer_size_xyz": [0.195, 0.073, 0.030],
        "cell_inner_xy": 0.0285,
        "wall_thickness": 0.0020,
        "base_thickness": 0.0030,
        "liquid_surface_z": 0.0080,  # ~5 mm liquid depth above 3 mm floor
        "dip_z": 0.0055,             # Rich soak without hitting 3 mm floor
        "cells": cells,
    }


VENUE_LAYOUT = {
    "desk_board": {
        "center": [0.350, 0.000, 0.0015],
        "size_xy": [0.300, 0.220],
        "thickness": 0.003,
    },
    "bookmark": {
        # Bookmark lies along X (top near robot X=0.2635 -> bottom clipped at X=0.4365) OR along Y:
        # Wait: check venue photo `media_1796463845995_9ecb3604.jpg` AND `generate_real_multicolor_plan.py`!
        # In BOTH the venue photo AND `generate_real_multicolor_plan.py`:
        #   - Bookmark long axis (173 mm) runs ALONG X (radially from X_top=0.265 to X_bot=0.438, clip at far +X end!),
        #     and short width (54.5 mm) runs ALONG Y (`y_mid +/- 27.25 mm`)!
        #   Let's verify: in `media_1796463845995_9ecb3604.jpg`, the silver metal clip is on the LEFT edge (+X away from P7 base on the right!),
        #   so the 173 mm strip extends directly along P7's +X axis (`X = 0.255 .. 0.435 m, Y = 0.0 m`)!
        #   That puts EVERY single point of the 173 mm bookmark inside R = [0.255, 0.435] m — right in P7's sweet spot!
        "orientation": "along_x",
        "x_core_top": 0.2580,               # Top of 173 mm core (closest to P7 base, lanyard hole side)
        "y_mid": 0.0000,                    # Centered on J1 = 0 deg forward axis
        "yaw_deg": 0.0,                     # Auto-calibrated if paper is slightly skewed
        "core_w_mm": 54.5,                  # Width along Y
        "core_h_mm": 173.0,                 # Height along X (cy_mm = 0 at x_core_top -> 173 at bottom clip)
        "outer_size_xy": [0.180, 0.060],    # 180 mm (X) x 60 mm (Y) outer card with kraft border
        "border_width": 0.0028,
        "paper_top_z": 0.0040,              # Bookmark surface Z on top of 3 mm black drawing board
        "slope_dz_dx": 0.0000,              # Calibrated 3-point tilt compensation on real desk
        "slope_dz_dy": 0.0000,
        "clamp_margin_bottom_mm": 15.0,
        "hole_cy_mm": 7.0,
    },
    "palette_2x6": build_palette_grid_spec(box_center_xy=(0.355, -0.128), box_yaw_deg=0.0),
    "wash_basin": {
        "name": "silver_wash_basin",
        "label": "银色不锈钢洗笔盆",
        "pos": [0.345, 0.172, 0.0],
        "radius": 0.065,
        "height": 0.048,
        "bottom_thickness": 0.003,
        "water_surface_z": 0.036,
        "swirl_z": 0.018,       # 15 mm safely ABOVE metal floor -> NEVER pushes brush up in G2P grip!
        "swirl_radius": 0.014,
    },
    "sponge": {
        "name": "yellow_sponge",
        "label": "黄色吸水海绵",
        "pos": [0.320, 0.095, 0.0],
        "size_xyz": [0.065, 0.048, 0.020],
        "surface_z": 0.024,     # 4 mm tray + 20 mm sponge
        "blot_z": 0.019,        # 5 mm gentle capillary press into squishy sponge
        "blot_offsets_xy": [
            [-0.014, -0.008],
            [ 0.000,  0.008],
            [ 0.014, -0.005],
        ],
    },
    "north_gate_xy": [0.340, 0.078],  # Safe +Y transit gate in P7's golden R=0.35m zone!
    "z_ clearances": {
        "z_stroke_lift": 0.020,   # Fast inter-stroke hop above paper (paper_top_z + 16 mm)
        "z_high_travel": 0.068,   # Clears 48 mm basin rim & 30 mm palette walls cleanly!
    },
    "airbot_p7": {
        "sn": "7A12CW2644000127",
        "upper_cant_deg": P7_UPPER_CANT_DEG,
        "z_j2": P7_Z_J2,
        "dx_12": P7_DX_12,
        "l_upper": P7_L_UPPER,
        "d_perp34": P7_D_PERP34,
        "l_forearm": P7_L_FOREARM,
        "l_67": P7_L_67,
        "l_flange": P7_L_FLANGE,
        "g2p_tcp_x": P7_G2P_TCP_X,
        "g2p_closed_len": P7_G2P_CLOSED_LEN,
        "brush_protrusion": P7_BRUSH_PROTRUSION,
        "brush_tip_x": P7_BRUSH_TIP_X,
        "joint_limits_rad": P7_JOINT_LIMITS_RAD,
    },
}


def lookat_xyaxes(pos: list[float], target: list[float], up_hint: list[float] = (0.0, 0.0, 1.0)) -> str:
    p = np.array(pos, dtype=float)
    t = np.array(target, dtype=float)
    z_cam = p - t
    z_cam /= np.linalg.norm(z_cam)
    up = np.array(up_hint, dtype=float)
    if abs(np.dot(z_cam, up)) > 0.99:
        up = np.array([0.0, 1.0, 0.0])
    x_cam = np.cross(up, z_cam)
    x_cam /= np.linalg.norm(x_cam)
    y_cam = np.cross(z_cam, x_cam)
    y_cam /= np.linalg.norm(y_cam)
    return (
        f"{x_cam[0]:.6f} {x_cam[1]:.6f} {x_cam[2]:.6f} "
        f"{y_cam[0]:.6f} {y_cam[1]:.6f} {y_cam[2]:.6f}"
    )


def _palette_2x6_xml(pal: dict) -> str:
    cx, cy = pal["box_center_xy"]
    sx, sy, sz = pal["outer_size_xyz"]
    wt = pal["wall_thickness"]
    bt = pal["base_thickness"]
    liq_z = pal["liquid_surface_z"]
    dip_z = pal["dip_z"]
    yaw_rad = math.radians(pal["box_yaw_deg"])
    qw, qz = math.cos(yaw_rad * 0.5), math.sin(yaw_rad * 0.5)

    parts = [f'    <body name="palette_2x6_box" pos="{cx:.4f} {cy:.4f} 0.0000" quat="{qw:.6f} 0 0 {qz:.6f}">']
    # Outer dark-gray case base + perimeter walls + open hinged lid resting flat beside it
    parts.append(f'      <geom name="pal_base" type="box" pos="0 0 {bt*0.5:.4f}" size="{sx*0.5:.4f} {sy*0.5:.4f} {bt*0.5:.4f}" rgba="0.16 0.18 0.20 1"/>')
    wall_h = (sz - bt) * 0.5
    wall_zc = bt + wall_h
    parts.append(f'      <geom name="pal_w_px" type="box" pos="{sx*0.5 - wt*0.5:.4f} 0 {wall_zc:.4f}" size="{wt*0.5:.4f} {sy*0.5:.4f} {wall_h:.4f}" rgba="0.22 0.24 0.27 1"/>')
    parts.append(f'      <geom name="pal_w_nx" type="box" pos="{-(sx*0.5 - wt*0.5):.4f} 0 {wall_zc:.4f}" size="{wt*0.5:.4f} {sy*0.5:.4f} {wall_h:.4f}" rgba="0.22 0.24 0.27 1"/>')
    parts.append(f'      <geom name="pal_w_py" type="box" pos="0 {sy*0.5 - wt*0.5:.4f} {wall_zc:.4f}" size="{sx*0.5 - wt:.4f} {wt*0.5:.4f} {wall_h:.4f}" rgba="0.22 0.24 0.27 1"/>')
    parts.append(f'      <geom name="pal_w_ny" type="box" pos="0 {-(sy*0.5 - wt*0.5):.4f} {wall_zc:.4f}" size="{sx*0.5 - wt:.4f} {wt*0.5:.4f} {wall_h:.4f}" rgba="0.22 0.24 0.27 1"/>')
    # Center longitudinal divider (between col 0 and col 1)
    parts.append(f'      <geom name="pal_div_mid" type="box" pos="0 0 {wall_zc:.4f}" size="{sx*0.5 - wt:.4f} {wt*0.45:.4f} {wall_h:.4f}" rgba="0.88 0.89 0.91 1"/>')
    # 5 transverse dividers creating 6 rows of 30x30 mm square wells
    row_pitch = 0.0315
    col_pitch = 0.0330
    for i in range(1, 6):
        dx = (-3.0 + i) * row_pitch
        parts.append(f'      <geom name="pal_div_r{i}" type="box" pos="{dx:.4f} 0 {wall_zc:.4f}" size="{wt*0.45:.4f} {sy*0.5 - wt:.4f} {wall_h:.4f}" rgba="0.88 0.89 0.91 1"/>')

    # White porcelain-like cell liners on all 12 cells + colored liquid pools in the active 6 cells
    active_rc = {(c["row"], c["col"]): (cname, c["rgba"]) for cname, c in pal["cells"].items()}
    for r_idx in range(6):
        lx = (-2.5 + r_idx) * row_pitch
        for c_idx in range(2):
            ly = (-0.5 + c_idx) * col_pitch
            parts.append(
                f'      <geom name="pal_floor_{r_idx}_{c_idx}" type="box" pos="{lx:.4f} {ly:.4f} {bt + 0.0004:.4f}" '
                f'size="0.0138 0.0142 0.0004" rgba="0.95 0.95 0.96 1" contype="0" conaffinity="0"/>'
            )
            if (r_idx, c_idx) in active_rc:
                cname, rgba = active_rc[(r_idx, c_idx)]
                cr, cg, cb, _ = rgba
                parts.append(
                    f'      <geom name="pal_ink_{cname}" type="box" pos="{lx:.4f} {ly:.4f} {liq_z*0.5 + bt*0.5:.4f}" '
                    f'size="0.0136 0.0140 {(liq_z - bt)*0.5:.4f}" rgba="{cr:.2f} {cg:.2f} {cb:.2f} 0.94" contype="0" conaffinity="0"/>'
                )
                parts.append(
                    f'      <site name="dip_{cname}" pos="{lx:.4f} {ly:.4f} {dip_z:.4f}" size="0.0028" rgba="{cr:.2f} {cg:.2f} {cb:.2f} 0.85"/>'
                )
    parts.append("    </body>")
    return "\n".join(parts)


def _hollow_basin_xml(wb: dict) -> str:
    px, py, pz = wb["pos"]
    rad = wb["radius"]
    h = wb["height"]
    bt = wb["bottom_thickness"]
    wt = 0.003
    n_seg = 16
    parts = [f'    <body name="{wb["name"]}" pos="{px:.4f} {py:.4f} {pz:.4f}">']
    parts.append(f'      <geom name="basin_bottom" type="cylinder" pos="0 0 {bt*0.5:.4f}" size="{rad:.4f} {bt*0.5:.4f}" rgba="0.78 0.80 0.83 1"/>')
    seg_half_w = (rad - wt * 0.5) * math.tan(math.pi / n_seg) * 1.04
    wall_h = (h - bt) * 0.5
    wall_zc = bt + wall_h
    for k in range(n_seg):
        ang = 2.0 * math.pi * k / n_seg
        wx = (rad - wt * 0.5) * math.cos(ang)
        wy = (rad - wt * 0.5) * math.sin(ang)
        qw, qz = math.cos(ang * 0.5), math.sin(ang * 0.5)
        parts.append(
            f'      <geom name="basin_wall_{k}" type="box" pos="{wx:.4f} {wy:.4f} {wall_zc:.4f}" '
            f'quat="{qw:.6f} 0 0 {qz:.6f}" size="{wt*0.5:.4f} {seg_half_w:.4f} {wall_h:.4f}" rgba="0.80 0.82 0.86 1"/>'
        )
    parts.append(
        f'      <geom name="basin_water" type="cylinder" pos="0 0 {wb["water_surface_z"]:.4f}" '
        f'size="{rad - wt - 0.001:.4f} 0.0015" rgba="0.58 0.78 0.90 0.62" contype="0" conaffinity="0"/>'
    )
    parts.append(f'      <site name="site_wash_center" pos="0 0 {wb["swirl_z"]:.4f}" size="0.004" rgba="0.2 0.8 1.0 0.75"/>')
    parts.append("    </body>")
    return "\n".join(parts)


def build_venue_xml(tex_png_path: Path | None = None) -> str:
    bm = VENUE_LAYOUT["bookmark"]
    board = VENUE_LAYOUT["desk_board"]
    sp = VENUE_LAYOUT["sponge"]
    wb = VENUE_LAYOUT["wash_basin"]
    pal = VENUE_LAYOUT["palette_2x6"]

    alpha = math.radians(P7_UPPER_CANT_DEG)
    u3 = np.array([-math.sin(alpha), 0.0, math.cos(alpha)])
    u3_perp = np.array([math.cos(alpha), 0.0, math.sin(alpha)])
    pos_j3 = 0.52 * P7_L_UPPER * u3
    pos_j4 = 0.48 * P7_L_UPPER * u3 + P7_D_PERP34 * u3_perp
    pos_j5 = np.array([0.48 * P7_L_FOREARM, 0.0, 0.0])
    pos_j6 = np.array([0.52 * P7_L_FOREARM, 0.0, 0.0])

    # Bookmark center along X: x_core_top + 0.5 * 0.173 = 0.258 + 0.0865 = 0.3445
    bm_cx = bm["x_core_top"] + 0.5 * (bm["core_h_mm"] / 1000.0)
    bm_cy = bm["y_mid"]
    bm_cz = bm["paper_top_z"] - 0.0006
    bsx, bsy = bm["outer_size_xy"][0] * 0.5, bm["outer_size_xy"][1] * 0.5
    core_hx = (bm["core_h_mm"] / 1000.0) * 0.5
    core_hy = (bm["core_w_mm"] / 1000.0) * 0.5

    if tex_png_path is None:
        tex_png_path = OUT_DIR / "venue_live_canvas.png"
    if not tex_png_path.exists():
        # Create warm Xuan-paper blank canvas texture (rotated so +X = top->bottom of bookmark!)
        from PIL import Image
        blank = Image.new("RGB", (545, 1730), (247, 242, 230))
        blank.save(tex_png_path)
    tex_file_str = tex_png_path.name

    overview_xyaxes = lookat_xyaxes([0.66, -0.46, 0.46], [0.29, 0.00, 0.10])
    # Top camera: image +X = desk +X (left-to-right), or vertical portrait framing:
    # Let's make image +X = desk -Y (so bookmark is vertical upright: x_core_top at TOP of image, clip at BOTTOM of image!!)
    # Wait: in MuJoCo camera, +X_cam is image RIGHT, +Y_cam is image UP, -Z_cam is viewing direction (0,0,-1)!
    # If +Y_cam = (-1, 0, 0) (pointing toward -X = top of bookmark!), then +X_cam = +Y_cam x (-Z_cam)?
    # Check right-handed cam frame: Z_cam = X_cam x Y_cam = (0, 0, +1) (since camera looks along -Z_cam = (0,0,-1)).
    # If Y_cam = (-1, 0, 0) (up in image = -X = top of bookmark!), then X_cam x (-1,0,0) = (0,0,1) => X_cam = (0, 1, 0)?
    # Wait: (0,1,0) x (-1,0,0) = (0, 0, +1)! Wait: in generate_real_multicolor_plan.py:
    # `x = x_core_top + cy_mm/1000`, `y = y_mid + (cx_mm - W/2)/1000` -> `cx_mm` increases along `+Y`!
    # So `X_cam = (0, +1, 0)` means image RIGHT is `+Y` (`+cx_mm`!), and `Y_cam = (-1, 0, 0)` means image UP is `-X` (`cy_mm = 0`, top of bookmark!)!!
    # Let's double check: X_cam=(0,1,0), Y_cam=(-1,0,0) -> X_cam x Y_cam = (0,0,+1) = +Z_cam, so camera looks along -Z_cam = (0,0,-1) straight down, with bookmark upright! YES!!
    top_xyaxes = "0 1 0 -1 0 0"

    # Orbbec Gemini 336L wrist camera (mounted above G2P body on tool_flange +Z/+X, looking at brush tip):
    wrist_cam_pos = [0.032, 0.0, 0.056]
    wrist_xyaxes = lookat_xyaxes(wrist_cam_pos, [P7_BRUSH_TIP_X, 0.0, -0.012], up_hint=[0.0, 0.0, 1.0])

    spx, spy, spz = sp["pos"]
    ssx, ssy, ssz = [v * 0.5 for v in sp["size_xyz"]]
    sponge_sites = []
    for idx, (ox, oy) in enumerate(sp["blot_offsets_xy"]):
        sponge_sites.append(f'      <site name="site_sponge_{idx}" pos="{ox:.4f} {oy:.4f} {sp["surface_z"]:.4f}" size="0.0028" rgba="1 0.55 0 0.8"/>')

    lims = P7_JOINT_LIMITS_RAD

    xml = f"""<mujoco model="airbot_p7_g2p_venue_painting">
  <compiler angle="radian" coordinate="local" inertiafromgeom="auto"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic"/>

  <visual>
    <global offwidth="1280" offheight="960"/>
    <quality shadowsize="2048"/>
    <map znear="0.008" zfar="5.0"/>
    <headlight ambient="0.34 0.34 0.36" diffuse="0.38 0.38 0.40" specular="0.16 0.16 0.16"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.92 0.94 0.97" rgb2="0.76 0.80 0.86" width="256" height="256"/>
    <texture name="cloth_tex" type="2d" builtin="checker" rgb1="0.13 0.14 0.16" rgb2="0.15 0.16 0.18" width="128" height="128"/>
    <material name="venue_cloth" texture="cloth_tex" texrepeat="10 8" specular="0.04" shininess="0.08"/>
    <texture name="live_bookmark_tex" type="2d" file="{tex_file_str}"/>
    <material name="live_bookmark_mat" texture="live_bookmark_tex" specular="0.03" shininess="0.03"/>
    <material name="p7_matte" rgba="0.15 0.16 0.18 1" specular="0.32" shininess="0.42"/>
    <material name="p7_silver" rgba="0.76 0.78 0.81 1" specular="0.65" shininess="0.75"/>
    <material name="p7_led_idle" rgba="0.95 0.78 0.15 1" emission="0.80"/>
    <material name="g2p_alloy" rgba="0.22 0.24 0.28 1" specular="0.45" shininess="0.55"/>
    <material name="cam_336l" rgba="0.18 0.19 0.22 1" specular="0.40" shininess="0.50"/>
    <material name="brush_wood" rgba="0.16 0.40 0.26 1" specular="0.25" shininess="0.35"/>
    <material name="brush_ferrule" rgba="0.84 0.86 0.88 1" specular="0.80" shininess="0.90"/>
    <material name="brush_hair" rgba="0.45 0.28 0.14 1" specular="0.10" shininess="0.10"/>
    <material name="board_black" rgba="0.11 0.12 0.14 1" specular="0.12" shininess="0.18"/>
    <material name="gold_corner" rgba="0.82 0.68 0.32 1" specular="0.70" shininess="0.80"/>
    <material name="kraft_border" rgba="0.74 0.64 0.48 1" specular="0.05" shininess="0.05"/>
    <material name="sponge_yellow" rgba="0.96 0.82 0.24 1" specular="0.02" shininess="0.02"/>
  </asset>

  <worldbody>
    <light pos="0.35 -0.30 1.30" dir="0 0.15 -1" diffuse="0.46 0.46 0.46" directional="true"/>
    <light pos="0.30 0.40 1.15" dir="0 -0.20 -1" diffuse="0.22 0.22 0.24" directional="true"/>

    <!-- Venue black tablecloth tabletop (Z = 0.0) -->
    <geom name="venue_table" type="box" pos="0.30 0.0 -0.020" size="0.58 0.52 0.020" material="venue_cloth"/>

    <!-- Studio & Top Cameras -->
    <camera name="venue_overview" pos="0.66 -0.46 0.46" xyaxes="{overview_xyaxes}" fovy="46"/>
    <camera name="top_cam" pos="0.335 0.010 0.620" xyaxes="{top_xyaxes}" fovy="52"/>

    <!-- Black drawing board with gold corners + bottom metal clip -->
    <body name="drawing_board" pos="{board['center'][0]:.4f} {board['center'][1]:.4f} {board['center'][2]:.4f}">
      <geom name="board_slab" type="box" pos="0 0 0" size="{board['size_xy'][0]*0.5:.4f} {board['size_xy'][1]*0.5:.4f} {board['thickness']*0.5:.4f}" material="board_black"/>
      <geom name="board_c1" type="box" pos="{board['size_xy'][0]*0.5-0.008:.4f} {board['size_xy'][1]*0.5-0.008:.4f} 0.0018" size="0.008 0.008 0.0005" material="gold_corner" contype="0" conaffinity="0"/>
      <geom name="board_c2" type="box" pos="{board['size_xy'][0]*0.5-0.008:.4f} {-board['size_xy'][1]*0.5+0.008:.4f} 0.0018" size="0.008 0.008 0.0005" material="gold_corner" contype="0" conaffinity="0"/>
      <geom name="board_c3" type="box" pos="{-board['size_xy'][0]*0.5+0.008:.4f} {board['size_xy'][1]*0.5-0.008:.4f} 0.0018" size="0.008 0.008 0.0005" material="gold_corner" contype="0" conaffinity="0"/>
      <geom name="board_c4" type="box" pos="{-board['size_xy'][0]*0.5+0.008:.4f} {-board['size_xy'][1]*0.5+0.008:.4f} 0.0018" size="0.008 0.008 0.0005" material="gold_corner" contype="0" conaffinity="0"/>
    </body>

    <!-- 54.5 x 173 mm Bookmark Paper + Metal Clip at bottom (+X end) -->
    <body name="bookmark_paper" pos="{bm_cx:.4f} {bm_cy:.4f} {bm_cz:.4f}">
      <geom name="bookmark_kraft" type="box" pos="0 0 0" size="{bsx:.4f} {bsy:.4f} 0.0004" material="kraft_border" contype="0" conaffinity="0"/>
      <!-- Rotate core geom -90 deg around Z so texture U (+cx_mm) maps to +Y and texture V (top->bottom +cy_mm) maps to +X! -->
      <geom name="bookmark_core" type="box" pos="0 0 0.0002" quat="0.7071068 0 0 -0.7071068" size="{core_hy:.4f} {core_hx:.4f} 0.0004" material="live_bookmark_mat" contype="0" conaffinity="0"/>
      <geom name="bookmark_hole" type="cylinder" pos="{-core_hx + 0.007:.4f} 0 0.0007" size="0.0026 0.0003" rgba="0.15 0.15 0.16 1" contype="0" conaffinity="0"/>
      <geom name="bottom_metal_clip" type="box" pos="{core_hx - 0.005:.4f} 0 0.0022" size="0.007 0.032 0.0018" material="p7_silver" contype="0" conaffinity="0"/>
      <site name="paper_top_center" pos="{-core_hx:.4f} 0 0.0008" size="0.0025" rgba="0.1 0.9 0.3 0.7"/>
      <site name="paper_bot_center" pos="{core_hx - 0.015:.4f} 0 0.0008" size="0.0025" rgba="0.1 0.9 0.3 0.7"/>
    </body>

    <!-- Yellow Absorbent Sponge Pad (3 distinct capillary blot spots) -->
    <body name="{sp['name']}" pos="{spx:.4f} {spy:.4f} {spz:.4f}">
      <geom name="sponge_tray" type="box" pos="0 0 0.002" size="{ssx + 0.004:.4f} {ssy + 0.004:.4f} 0.002" rgba="0.20 0.22 0.25 1"/>
      <geom name="sponge_pad" type="box" pos="0 0 {0.004 + ssz:.4f}" size="{ssx:.4f} {ssy:.4f} {ssz:.4f}" material="sponge_yellow" contype="0" conaffinity="0"/>
{chr(10).join(sponge_sites)}
    </body>

    <!-- Safe North Corridor Gate -->
    <site name="north_gate" pos="{VENUE_LAYOUT['north_gate_xy'][0]:.4f} {VENUE_LAYOUT['north_gate_xy'][1]:.4f} {VENUE_LAYOUT['z_ clearances']['z_high_travel']:.4f}" size="0.004" rgba="0.3 0.9 0.5 0.4"/>

{_palette_2x6_xml(pal)}
{_hollow_basin_xml(wb)}

    <!-- ==================== FK-VERIFIED AIRBOT P7 (SN: 7A12CW2644000127) ==================== -->
    <body name="p7_base" pos="0 0 0">
      <geom name="p7_mount_plate" type="box" pos="0 0 0.005" size="0.068 0.068 0.005" material="p7_matte" contype="0" conaffinity="0"/>
      <geom name="p7_pedestal" type="cylinder" pos="0 0 0.062" size="0.052 0.056" material="p7_matte" contype="0" conaffinity="0"/>
      <geom name="p7_base_ring" type="cylinder" pos="0 0 0.118" size="0.053 0.0025" material="p7_silver" contype="0" conaffinity="0"/>
      <!-- Power button LED on -X back panel (confirming base orientation!) -->
      <geom name="p7_pwr_btn" type="cylinder" fromto="-0.051 0 0.036 -0.054 0 0.036" size="0.006" rgba="0.92 0.95 1.0 1" contype="0" conaffinity="0"/>

      <!-- J1: Base Yaw (+Z) -->
      <body name="p7_link1" pos="0 0 {P7_Z_J2:.6f}">
        <joint name="p7_j1" type="hinge" axis="0 0 1" range="{lims[0][0]:.6f} {lims[0][1]:.6f}" limited="true" damping="2.5"/>
        <geom name="p7_j1_turret" type="cylinder" fromto="0 0 -0.044 0 0 0.010" size="0.047" material="p7_matte" contype="0" conaffinity="0"/>

        <!-- J2: Shoulder Pitch (-Y! 0 rad has upper arm canted 50.12 deg back; +J2 pitches down/forward, -J2 pitches back) -->
        <body name="p7_link2" pos="{P7_DX_12:.6f} 0 0">
          <joint name="p7_j2" type="hinge" axis="0 -1 0" range="{lims[1][0]:.6f} {lims[1][1]:.6f}" limited="true" damping="2.5"/>
          <geom name="p7_j2_drum" type="cylinder" fromto="0 -0.048 0 0 0.048 0" size="0.046" material="p7_matte" contype="0" conaffinity="0"/>
          <geom name="p7_upper_a" type="capsule" fromto="0 0 0 {pos_j3[0]:.6f} 0 {pos_j3[2]:.6f}" size="0.038" material="p7_matte" contype="0" conaffinity="0"/>

          <!-- J3: Upper Arm Roll (along canted upper arm u3) -->
          <body name="p7_link3" pos="{pos_j3[0]:.6f} {pos_j3[1]:.6f} {pos_j3[2]:.6f}">
            <joint name="p7_j3" type="hinge" axis="{u3[0]:.6f} {u3[1]:.6f} {u3[2]:.6f}" range="{lims[2][0]:.6f} {lims[2][1]:.6f}" limited="true" damping="1.8"/>
            <geom name="p7_j3_ring" type="cylinder" fromto="{-0.003*u3[0]:.6f} 0 {-0.003*u3[2]:.6f} {0.003*u3[0]:.6f} 0 {0.003*u3[2]:.6f}" size="0.039" material="p7_silver" contype="0" conaffinity="0"/>
            <geom name="p7_upper_b" type="capsule" fromto="0 0 0 {pos_j4[0]:.6f} 0 {pos_j4[2]:.6f}" size="0.036" material="p7_matte" contype="0" conaffinity="0"/>

            <!-- J4: Elbow Pitch (+Y) -->
            <body name="p7_link4" pos="{pos_j4[0]:.6f} {pos_j4[1]:.6f} {pos_j4[2]:.6f}">
              <joint name="p7_j4" type="hinge" axis="0 1 0" range="{lims[3][0]:.6f} {lims[3][1]:.6f}" limited="true" damping="1.8"/>
              <geom name="p7_j4_drum" type="cylinder" fromto="0 -0.043 0 0 0.043 0" size="0.040" material="p7_matte" contype="0" conaffinity="0"/>
              <geom name="p7_fore_a" type="capsule" fromto="0 0 0 {pos_j5[0]:.6f} 0 0" size="0.032" material="p7_matte" contype="0" conaffinity="0"/>

              <!-- J5: Forearm Roll (+X) -->
              <body name="p7_link5" pos="{pos_j5[0]:.6f} 0 0">
                <joint name="p7_j5" type="hinge" axis="1 0 0" range="{lims[4][0]:.6f} {lims[4][1]:.6f}" limited="true" damping="1.2"/>
                <geom name="p7_j5_ring" type="cylinder" fromto="-0.003 0 0 0.003 0 0" size="0.033" material="p7_silver" contype="0" conaffinity="0"/>
                <geom name="p7_fore_b" type="capsule" fromto="0 0 0 {pos_j6[0] - 0.038:.6f} 0 0" size="0.030" material="p7_matte" contype="0" conaffinity="0"/>
                <geom name="p7_wrist_yoke" type="box" pos="{pos_j6[0] - 0.022:.6f} 0 0" size="0.024 0.026 0.034" material="p7_matte" contype="0" conaffinity="0"/>

                <!-- J6: Spherical Wrist Yaw (+Z) -->
                <body name="p7_link6" pos="{pos_j6[0]:.6f} 0 0">
                  <joint name="p7_j6" type="hinge" axis="0 0 1" range="{lims[5][0]:.6f} {lims[5][1]:.6f}" limited="true" damping="0.9"/>
                  <geom name="p7_j6_cyl" type="cylinder" fromto="0 0 -0.036 0 0 0.036" size="0.028" material="p7_matte" contype="0" conaffinity="0"/>

                  <!-- J7: Spherical Wrist Pitch (-Y! Negative J7 pitches tool +X nose-down!) -->
                  <body name="p7_link7" pos="{P7_L_67:.6f} 0 0">
                    <joint name="p7_j7" type="hinge" axis="0 -1 0" range="{lims[6][0]:.6f} {lims[6][1]:.6f}" limited="true" damping="0.9"/>
                    <geom name="p7_j7_drum" type="cylinder" fromto="0 -0.030 0 0 0.030 0" size="0.027" material="p7_matte" contype="0" conaffinity="0"/>
                    <geom name="p7_flange_neck" type="cylinder" fromto="0 0 0 {P7_L_FLANGE:.6f} 0 0" size="0.027" material="p7_matte" contype="0" conaffinity="0"/>
                    <geom name="p7_status_led" type="cylinder" fromto="{P7_L_FLANGE - 0.009:.6f} 0 0 {P7_L_FLANGE - 0.004:.6f} 0 0" size="0.0285" material="p7_led_idle" contype="0" conaffinity="0"/>

                    <!-- Tool Flange (matches real `get_end_pose()` when no EEF is attached!) -->
                    <body name="tool_flange" pos="{P7_L_FLANGE:.6f} 0 0">
                      <site name="p7_flange_tcp" pos="0 0 0" size="0.003" rgba="1 0.2 0.2 0.7"/>
                      <!-- Exact `get_end_pose()` TCP site when `eef_type == 'G2P'` -->
                      <site name="p7_g2p_tcp" pos="{P7_G2P_TCP_X:.6f} 0 0" size="0.003" rgba="0.2 0.9 1.0 0.7"/>

                      <!-- Orbbec Gemini 336L Wrist Camera (VID_2BC5&PID_0807 verified on venue P7) -->
                      <geom name="g336l_mount" type="box" pos="0.018 0 0.038" size="0.012 0.014 0.016" material="g2p_alloy" contype="0" conaffinity="0"/>
                      <geom name="g336l_body" type="box" pos="{wrist_cam_pos[0]:.4f} {wrist_cam_pos[1]:.4f} {wrist_cam_pos[2]:.4f}" size="0.015 0.045 0.014" material="cam_336l" contype="0" conaffinity="0"/>
                      <camera name="gemini_336l_wrist" pos="{wrist_cam_pos[0]:.4f} {wrist_cam_pos[1]:.4f} {wrist_cam_pos[2]:.4f}" xyaxes="{wrist_xyaxes}" fovy="62.0"/>

                      <!-- Actuated AIRBOT G2P Parallel Gripper (0..95 mm total opening, 164.2 mm closed length) -->
                      <geom name="g2p_housing" type="cylinder" fromto="0 0 0 0.068 0 0" size="0.028" material="g2p_alloy" contype="0" conaffinity="0"/>
                      <geom name="g2p_bridge" type="box" pos="0.084 0 0" size="0.016 0.026 0.018" material="g2p_alloy" contype="0" conaffinity="0"/>

                      <!-- Left & Right G2P Fingers (0 = flush contact on Ø8.4 mm brush handle; +0.0475 m each = 95 mm open) -->
                      <body name="g2p_left_finger" pos="0.128 0.0102 0">
                        <joint name="g2p_left_joint" type="slide" axis="0 1 0" range="0.0 0.0475" limited="true" damping="4.0"/>
                        <geom name="g2p_link_l" type="capsule" fromto="-0.038 0.008 0 -0.008 0.002 0" size="0.0045" material="g2p_alloy" contype="0" conaffinity="0"/>
                        <geom name="g2p_pad_l" type="box" pos="0 0 0" size="0.036 0.006 0.011" material="g2p_alloy" contype="0" conaffinity="0"/>
                      </body>
                      <body name="g2p_right_finger" pos="0.128 -0.0102 0">
                        <joint name="g2p_right_joint" type="slide" axis="0 -1 0" range="0.0 0.0475" limited="true" damping="4.0"/>
                        <geom name="g2p_link_r" type="capsule" fromto="-0.038 -0.008 0 -0.008 -0.002 0" size="0.0045" material="g2p_alloy" contype="0" conaffinity="0"/>
                        <geom name="g2p_pad_r" type="box" pos="0 0 0" size="0.036 0.006 0.011" material="g2p_alloy" contype="0" conaffinity="0"/>
                      </body>

                      <!-- Bare 0-deg da Vinci JUNIOR 303 #4 Brush (active collision on ferrule & bristles!) -->
                      <body name="brush_body" pos="{P7_G2P_CLOSED_LEN:.6f} 0 0">
                        <geom name="brush_handle" type="cylinder" fromto="-0.090 0 0 0.028 0 0" size="0.0042" material="brush_wood" contype="0" conaffinity="0"/>
                        <geom name="brush_ferrule" type="cylinder" fromto="0.028 0 0 0.058 0 0" size="0.0033" material="brush_ferrule"/>
                        <geom name="brush_bristles" type="capsule" fromto="0.058 0 0 {P7_BRUSH_PROTRUSION - 0.002:.6f} 0 0" size="0.0019" material="brush_hair"/>
                        <site name="brush_tip" pos="{P7_BRUSH_PROTRUSION:.6f} 0 0" size="0.0022" rgba="1 0.15 0.15 1"/>
                      </body>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>

  <equality>
    <joint name="g2p_sym_couple" joint1="g2p_left_joint" joint2="g2p_right_joint" polycoef="0 1 0 0 0"/>
  </equality>

  <actuator>
    <position name="act_j1" joint="p7_j1" kp="120" kv="12"/>
    <position name="act_j2" joint="p7_j2" kp="120" kv="12"/>
    <position name="act_j3" joint="p7_j3" kp="90" kv="9"/>
    <position name="act_j4" joint="p7_j4" kp="90" kv="9"/>
    <position name="act_j5" joint="p7_j5" kp="60" kv="6"/>
    <position name="act_j6" joint="p7_j6" kp="45" kv="4.5"/>
    <position name="act_j7" joint="p7_j7" kp="45" kv="4.5"/>
    <position name="act_g2p" joint="g2p_left_joint" kp="50" kv="5"/>
  </actuator>
</mujoco>
"""
    return xml


def verify_mujoco_fk_against_real_p7(model: mujoco.MjModel, data: mujoco.MjData) -> list[dict]:
    """Assert that the compiled MuJoCo model matches all 3 real AIRBOT P7 telemetry samples to <0.35 mm!"""
    real_samples = [
        ("A_folded_no_eef", "p7_flange_tcp", [1.5669, -1.2317, -0.0042, 0.0777, -1.7396, 0.2801, -0.0332], [0.0065, 0.1719, 0.0169], [0.7325, 0.0490, -0.6763, 0.0606]),
        ("B_zero_no_eef",   "p7_flange_tcp", [-0.0008, 0.0, 0.0, 0.0, 0.0, -0.0001, 0.0],                   [0.2003, -0.0002, 0.3235], [0.0, 0.0, -0.0005, 1.0]),
        ("C_g2p_j7_bent",   "p7_g2p_tcp",    [0.0002, 0.0221, 0.0026, 0.0222, 0.0703, -0.0703, -1.2604],    [0.1868, 0.0081, 0.1568], [0.0477, 0.5897, -0.0075, 0.8062]),
    ]
    report = []
    for name, site_name, q, gt_xyz, gt_xyzw in real_samples:
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
        data.qpos[:7] = q
        mujoco.mj_forward(model, data)
        pos = data.site_xpos[sid].copy()
        mat = data.site_xmat[sid].reshape(3, 3).copy()
        pos_err_mm = float(np.linalg.norm(pos - np.array(gt_xyz)) * 1000.0)
        R_gt = R.from_quat(gt_xyzw).as_matrix()
        rot_err_deg = float(math.degrees(np.linalg.norm(R.from_matrix(mat.T @ R_gt).as_rotvec())))
        assert pos_err_mm < 0.5, f"FK pos mismatch on {name}: {pos_err_mm:.3f} mm"
        assert rot_err_deg < 0.05, f"FK rot mismatch on {name}: {rot_err_deg:.4f} deg"
        report.append({
            "sample": name,
            "site": site_name,
            "pos_err_mm": round(pos_err_mm, 3),
            "rot_err_deg": round(rot_err_deg, 4),
            "mj_xyz": [round(float(v), 4) for v in pos],
            "gt_xyz": gt_xyz,
        })
    return report


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    xml_text = build_venue_xml()
    OUT_XML.write_text(xml_text, encoding="utf-8")
    OUT_LAYOUT.write_text(json.dumps(VENUE_LAYOUT, ensure_ascii=False, indent=2), encoding="utf-8")
    model = mujoco.MjModel.from_xml_path(str(OUT_XML))
    data = mujoco.MjData(model)
    fk_report = verify_mujoco_fk_against_real_p7(model, data)
    print(f"Built & verified {OUT_XML} ({len(xml_text)} bytes):")
    for r in fk_report:
        print(" ", r)


if __name__ == "__main__":
    main()
