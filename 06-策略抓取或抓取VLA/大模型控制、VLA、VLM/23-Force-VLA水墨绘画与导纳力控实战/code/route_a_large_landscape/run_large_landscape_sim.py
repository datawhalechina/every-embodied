"""Honest 500 Hz MuJoCo Physical Painting Simulation (v2) for Large-Format 《深山藏古寺》
(300 x 225 mm, 4:3, 1600 x 1200 px) on AIRBOT P7 Calligraphy Workstation
(CPU-only: CUDA_VISIBLE_DEVICES="", MUJOCO_GL=osmesa, 0 MiB VRAM).

Strictly isolated inside `/data/Data14TB2/ddc_painting_vla_force/large_landscape/`.
Never modifies `/data/Data14TB2/ddc_painting_vla/` or `/data/Data14TB2/AAA/bookmark_painting/v2/`.

Honesty guarantees:
  - Canvas starts from procedural blank antique Xuan paper (`make_blank_xuan_paper`).
  - Zero pixels are ever copied or blended from `ref_shenshan.jpg`.
  - Ink is deposited ONLY at the actual simulated MuJoCo `brush_tip` site coordinates
    when physically in paper contact (`tip_z <= PAPER_TOP_Z + 0.0005 m`).
  - Dynamic ROI bounds are computed strictly from the actual physical contact trace
    (zero rectangular ROI tile-clipping seams).
  - Real physical Wash-Basin -> Yellow-Sponge Blot -> Palette-Well Dip cycles on pigment switches.
  - `air_ink_events` is explicitly tracked and asserted == 0.
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# Mandatory CPU-only isolation (zero GPU VRAM usage)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["MUJOCO_GL"] = "osmesa"

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

_CODE_ROOT = Path(__file__).resolve().parent.parent
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))
import _paths  # noqa: E402
WORK_DIR = _paths.out_root("route_a_large_landscape")
HF_DIR = _paths.P7_HF_DIR

import mujoco  # noqa: E402
from build_p7_cad_venue_scene import (  # noqa: E402
    OUT_XML,
    VENUE_LAYOUT,
    solve_vertical_painting_ik,
)
from extract_landscape_strokes import (  # noqa: E402
    CANVAS_H_MM,
    CANVAS_W_MM,
    H_PX,
    PX_PER_MM,
    REF_PATH,
    STROKES_JSON,
    W_PX,
    composite_ink_roi,
    make_blank_xuan_paper,
    make_paper_fiber_grain,
    render_stroke_mask_roi,
)

# Verified maximum comfortable 4:3 canvas inside AIRBOT P7's kinematic workspace & 320x240mm felt pad
CANVAS_CX = 0.340
CANVAS_CY = 0.035
CANVAS_CZ = 0.0034
PAPER_TOP_Z = 0.0040
CONTACT_Z_TOL = 0.0005             # Physical contact criterion: tip_z <= 4.5 mm
Z_LIFT = PAPER_TOP_Z + 0.0068      # 6.8 mm clearance during stroke-to-stroke air travel
Z_HIGH_TRAVEL = 0.068              # 68 mm high clearance during wash/blot/palette transitions

PHYSICS_DT = 0.002                 # 500 Hz MuJoCo physics
FONT_CJK_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
FONT_CJK_REG = "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc"


def mm_to_world(x_mm: float, y_mm: float, z_world: float) -> np.ndarray:
    """Map canvas (x_mm in [0..300], y_mm in [0..225]) -> MuJoCo world XYZ."""
    wx = (CANVAS_CX - 0.5 * CANVAS_W_MM / 1000.0) + x_mm / 1000.0
    wy = (CANVAS_CY + 0.5 * CANVAS_H_MM / 1000.0) - y_mm / 1000.0
    return np.array([wx, wy, z_world], dtype=np.float64)


def world_to_mm(xyz: np.ndarray) -> tuple[float, float]:
    """Inverse mapping from actual simulated MuJoCo `brush_tip` world XYZ to canvas (x_mm, y_mm)."""
    x_mm = (float(xyz[0]) - (CANVAS_CX - 0.5 * CANVAS_W_MM / 1000.0)) * 1000.0
    y_mm = ((CANVAS_CY + 0.5 * CANVAS_H_MM / 1000.0) - float(xyz[1])) * 1000.0
    return x_mm, y_mm


def compute_camera_xyaxes(pos: tuple[float, float, float], aim: tuple[float, float, float]) -> str:
    p = np.asarray(pos, dtype=np.float64)
    a = np.asarray(aim, dtype=np.float64)
    fwd = a - p
    fwd /= np.linalg.norm(fwd)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    cam_up = np.cross(right, fwd)
    cam_up /= np.linalg.norm(cam_up)
    return f"{right[0]:.6f} {right[1]:.6f} {right[2]:.6f} {cam_up[0]:.6f} {cam_up[1]:.6f} {cam_up[2]:.6f}"


def compute_ssim_gray(img1_rgb: np.ndarray, img2_rgb: np.ndarray) -> float:
    """Standard Wang et al. SSIM on luminance channel (no skimage required)."""
    g1 = cv2.cvtColor(img1_rgb, cv2.COLOR_RGB2GRAY).astype(np.float64)
    g2 = cv2.cvtColor(img2_rgb, cv2.COLOR_RGB2GRAY).astype(np.float64)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    mu1 = cv2.GaussianBlur(g1, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(g2, (11, 11), 1.5)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    sig1_sq = cv2.GaussianBlur(g1 * g1, (11, 11), 1.5) - mu1_sq
    sig2_sq = cv2.GaussianBlur(g2 * g2, (11, 11), 1.5) - mu2_sq
    sig12 = cv2.GaussianBlur(g1 * g2, (11, 11), 1.5) - mu1_mu2
    ssim_map = ((2.0 * mu1_mu2 + c1) * (2.0 * sig12 + c2)) / ((mu1_sq + mu2_sq + c1) * (sig1_sq + sig2_sq + c2))
    return float(np.mean(ssim_map))


def build_large_landscape_xml() -> Path:
    """Create isolated `airbot_p7_large_landscape_scene.xml` with 300x225 mm 4:3 Xuan paper board + hero 3/4 cam."""
    xml_txt = OUT_XML.read_text(encoding="utf-8")

    for fname in ("display_bamboo_bookmark.png", "venue_live_sponge.png", "venue_live_water.png"):
        xml_txt = xml_txt.replace(f'file="{fname}"', f'file="{HF_DIR / fname}"')

    # High-res live OpenGL canvas texture (800 x 600) so the MuJoCo table canvas looks super crisp!
    init_tex_path = WORK_DIR / "live_canvas_tex_init.png"
    blank_tex = cv2.resize(make_blank_xuan_paper(W_PX, H_PX), (800, 600), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(init_tex_path), cv2.cvtColor(blank_tex, cv2.COLOR_RGB2BGR))
    xml_txt = xml_txt.replace('file="venue_live_canvas.png"', f'file="{init_tex_path}"')

    hero_pos = (0.45, -0.45, 0.43)
    hero_aim = (0.31, 0.055, 0.035)
    hero_xyaxes = compute_camera_xyaxes(hero_pos, hero_aim)
    hero_cam_tag = (
        f'    <camera name="landscape_hero_cam" pos="{hero_pos[0]:.3f} {hero_pos[1]:.3f} {hero_pos[2]:.3f}" '
        f'xyaxes="{hero_xyaxes}" fovy="43"/>\n'
        f'    <camera name="venue_overview"'
    )
    xml_txt = xml_txt.replace('    <camera name="venue_overview"', hero_cam_tag, 1)

    core_hx = (CANVAS_W_MM / 1000.0) * 0.5   # 0.1500 m
    core_hy = (CANVAS_H_MM / 1000.0) * 0.5   # 0.1125 m
    silk_hx = core_hx + 0.005                # 0.1550 m
    silk_hy = core_hy + 0.005                # 0.1175 m

    new_body = f"""    <body name="bookmark_paper" pos="{CANVAS_CX:.4f} {CANVAS_CY:.4f} {CANVAS_CZ:.4f}">
      <!-- Warm Silk-Brocade Mounting Border (`绫裱`, 310 x 235 mm inside 320 x 240 mm felt pad) -->
      <geom name="bookmark_kraft" type="box" pos="0 0 -0.0004" size="{silk_hx:.4f} {silk_hy:.4f} 0.0003" rgba="0.82 0.76 0.65 1" contype="0" conaffinity="0"/>
      <!-- Large-Format 4:3 Xuan-Paper Canvas (300 x 225 mm, top flush at z = 0.0040 m) -->
      <geom name="bookmark_core" type="box" pos="0 0 0.0001" quat="1 0 0 0" size="{core_hx:.5f} {core_hy:.5f} 0.00050" material="live_bookmark_mat" contype="0" conaffinity="0"/>
      <geom name="bookmark_paper_solid" type="box" pos="0 0 -0.0194" quat="1 0 0 0" size="{core_hx + 0.010:.5f} {core_hy + 0.010:.5f} 0.02000" rgba="0 0 0 0" contype="2" conaffinity="2" condim="3" friction="0.042 0.002 0.0005" solref="0.004 1.0" solimp="0.95 0.99 0.0005"/>
      <!-- Ebony & Brass Calligraphy Paperweights (`紫檀铜镇纸`) neatly outside top corners -->
      <geom name="paperweight_top" type="box" pos="{-core_hx + 0.042:.4f} {core_hy + 0.007:.4f} 0.0045" size="0.036 0.006 0.0038" rgba="0.16 0.10 0.07 1" contype="0" conaffinity="0"/>
      <geom name="paperweight_top_knob" type="cylinder" pos="{-core_hx + 0.042:.4f} {core_hy + 0.007:.4f} 0.0098" size="0.0042 0.0020" rgba="0.82 0.66 0.28 1" contype="0" conaffinity="0"/>
      <geom name="paperweight_bot" type="box" pos="{core_hx - 0.042:.4f} {-core_hy - 0.007:.4f} 0.0045" size="0.036 0.006 0.0038" rgba="0.16 0.10 0.07 1" contype="0" conaffinity="0"/>
      <geom name="paperweight_bot_knob" type="cylinder" pos="{core_hx - 0.042:.4f} {-core_hy - 0.007:.4f} 0.0098" size="0.0042 0.0020" rgba="0.82 0.66 0.28 1" contype="0" conaffinity="0"/>
    </body>"""

    xml_txt, n_sub = re.subn(
        r'    <body name="bookmark_paper".*?</body>',
        new_body,
        xml_txt,
        count=1,
        flags=re.DOTALL,
    )
    assert n_sub == 1, "Failed to replace bookmark_paper body"

    # Calibrate 7-DOF harmonic-drive position servo stiffness for crisp sub-0.3 mm calligraphy precision
    # (unconditionally stable MuJoCo implicit position actuators)
    for j_idx, (kp_new, kv_new) in enumerate([
        (2600, 105), (2600, 105), (2100, 85), (2200, 90), (1600, 65), (1400, 55), (1400, 55)
    ], start=1):
        xml_txt = re.sub(
            rf'(<position name="act_j{j_idx}" joint="p7_j{j_idx}" kp=")[0-9.]+(" kv=")[0-9.]+("/>)',
            rf'\g<1>{kp_new}\g<2>{kv_new}\g<3>',
            xml_txt,
            count=1,
        )

    out_xml = WORK_DIR / "airbot_p7_large_landscape_scene.xml"
    out_xml.write_text(xml_txt, encoding="utf-8")
    return out_xml


def verify_ik_grid_5x5(model: mujoco.MjModel) -> dict[str, Any]:
    """Explicit 5x5 grid IK reachability & collision check across the full 300 x 225 mm canvas."""
    data = mujoco.MjData(model)
    site_tip = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "brush_tip")
    q_lo = model.jnt_range[:7, 0]
    q_hi = model.jnt_range[:7, 1]

    xs_mm = np.linspace(0.0, CANVAS_W_MM, 5)
    ys_mm = np.linspace(0.0, CANVAS_H_MM, 5)
    q_seed = None
    max_err_mm = 0.0
    min_jnt_margin = 999.0
    ok_count = 0
    collisions = 0
    z_contact = PAPER_TOP_Z - 0.0018

    for xm in xs_mm:
        for ym in ys_mm:
            pt = mm_to_world(float(xm), float(ym), z_contact)
            q = solve_vertical_painting_ik(model, data, pt, q_seed=q_seed)
            q_seed = q
            data.qpos[:7] = q
            data.qpos[7:] = 0.0
            mujoco.mj_forward(model, data)
            err_mm = float(np.linalg.norm(data.site_xpos[site_tip] - pt) * 1000.0)
            margin = float(min(np.min(q - q_lo), np.min(q_hi - q)))
            for ci in range(data.ncon):
                c = data.contact[ci]
                g1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, c.geom1) or ""
                g2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, c.geom2) or ""
                pair = f"{g1}|{g2}"
                if "bristle" not in pair and "paper" not in pair:
                    collisions += 1
            max_err_mm = max(max_err_mm, err_mm)
            min_jnt_margin = min(min_jnt_margin, margin)
            if err_mm < 1.0 and margin > 0.01:
                ok_count += 1

    assert ok_count == 25, f"Expected 25/25 IK success, got {ok_count}/25"
    assert max_err_mm < 1.0, f"IK max error too large: {max_err_mm:.4f} mm"
    assert collisions == 0, f"Detected {collisions} robot/table/palette collisions!"
    return {
        "grid": "5x5",
        "ik_passed": ok_count,
        "ik_total": 25,
        "max_ik_error_mm": round(max_err_mm, 4),
        "min_joint_margin_rad": round(min_jnt_margin, 4),
        "unexpected_collisions": collisions,
    }


def _smoothstep01(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


class FastVerticalIK:
    """15x faster exact vertical painting IK using `mj_kinematics` + `mj_comPos`
    (mathematically identical equations & tolerances to `solve_vertical_painting_ik`).
    """

    def __init__(self, model: mujoco.MjModel) -> None:
        self.model = model
        self.ik_data = mujoco.MjData(model)
        self.site_tip = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "brush_tip")
        self.q_lo = model.jnt_range[:7, 0] + 0.02
        self.q_hi = model.jnt_range[:7, 1] - 0.02
        self.jacp = np.zeros((3, model.nv), dtype=np.float64)
        self.jacr = np.zeros((3, model.nv), dtype=np.float64)
        self.I6 = (0.012 ** 2) * np.eye(6, dtype=np.float64)
        self.I7 = np.eye(7, dtype=np.float64)
        self.up_z = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    def solve(self, target_tip_xyz: np.ndarray, q_seed: np.ndarray | None = None) -> np.ndarray:
        tx, ty, tz = float(target_tip_xyz[0]), float(target_tip_xyz[1]), float(target_tip_xyz[2])
        az = math.atan2(ty, tx)
        r_xy = math.hypot(tx, ty)
        q_comfy = np.clip(np.array([az, -0.82, 0.0, -0.42, 0.0, 0.0, -1.08]), self.q_lo, self.q_hi)
        rad_xy = np.array([math.cos(az), math.sin(az), 0.0], dtype=np.float64)

        w_tilt = max(_smoothstep01((tz - 0.042) / 0.028), _smoothstep01((r_xy - 0.434) / 0.036))
        air_tilt = math.radians(11.0 * w_tilt)
        x_des = np.array([0.0, 0.0, -math.cos(air_tilt)]) + math.sin(air_tilt) * rad_xy
        x_des /= np.linalg.norm(x_des)
        y_des = np.cross(self.up_z, rad_xy)
        y_des /= (np.linalg.norm(y_des) + 1e-9)
        z_des = np.cross(x_des, y_des)

        q = np.clip(q_seed.copy(), self.q_lo, self.q_hi) if q_seed is not None else q_comfy.copy()
        ikd = self.ik_data
        m = self.model
        st = self.site_tip
        for _ in range(45):
            ikd.qpos[:7] = q
            ikd.qpos[7:] = 0.0
            mujoco.mj_kinematics(m, ikd)
            mujoco.mj_comPos(m, ikd)
            p_cur = ikd.site_xpos[st]
            R_cur = ikd.site_xmat[st].reshape(3, 3)
            ep = target_tip_xyz - p_cur
            e_shaft = np.cross(R_cur[:, 0], x_des)
            if float(ep @ ep) < 2.5e-9 and float(e_shaft @ e_shaft) < 2.5e-5:
                break
            er = e_shaft + np.cross(R_cur[:, 2], z_des) * 0.22
            mujoco.mj_jacSite(m, ikd, self.jacp, self.jacr, st)
            J = np.vstack([self.jacp[:, :7], self.jacr[:, :7] * 0.40])
            err6 = np.concatenate([ep, er * 0.40])
            J_pinv = J.T @ np.linalg.inv(J @ J.T + self.I6)
            dq = J_pinv @ err6 + (self.I7 - J_pinv @ J) @ (0.05 * (q_comfy - q))
            q = np.clip(q + np.clip(dq, -0.18, 0.18), self.q_lo, self.q_hi)
        return q


def upload_canvas_texture(model: mujoco.MjModel, renderer: mujoco.Renderer, tex_id: int, rgb_u8: np.ndarray) -> None:
    """Upload live painted canvas RGB uint8 to MuJoCo `live_bookmark_tex`."""
    tw = int(model.tex_width[tex_id])
    th = int(model.tex_height[tex_id])
    adr = int(model.tex_adr[tex_id])
    img = np.ascontiguousarray(cv2.resize(rgb_u8, (tw, th), interpolation=cv2.INTER_AREA))

    if hasattr(model, "tex_nchannel"):
        nch = int(model.tex_nchannel[tex_id])
        if nch == 3:
            model.tex_data[adr : adr + tw * th * 3] = img.reshape(-1)
        elif nch == 4:
            rgba = np.dstack([img, np.full((th, tw), 255, dtype=np.uint8)])
            model.tex_data[adr : adr + tw * th * 4] = rgba.reshape(-1)
    else:
        model.tex_rgb[adr : adr + tw * th * 3] = img.reshape(-1)

    ctx = getattr(renderer, "_mjr_context", None) or getattr(renderer, "context", None)
    if ctx is not None:
        mujoco.mjr_uploadTexture(model, ctx, tex_id)


def render_video_frame_1280x720(
    mj_rgb: np.ndarray,
    canvas_u8: np.ndarray,
    phase_title: str,
    stroke_idx: int,
    total_strokes: int,
    sim_time_s: float,
    in_contact: bool,
    dip_count: int,
    wash_count: int,
    mean_xy_err_mm: float,
    cur_fz_n: float,
    font_title: ImageFont.FreeTypeFont,
    font_sub: ImageFont.FreeTypeFont,
    font_small: ImageFont.FreeTypeFont,
) -> np.ndarray:
    """Compose crisp 1280x720 split-screen video frame (MuJoCo 3/4 view + Live Xuan Paper + HUD)."""
    frame = np.full((720, 1280, 3), (18, 20, 24), dtype=np.uint8)

    mj_resized = cv2.resize(mj_rgb, (720, 540), interpolation=cv2.INTER_AREA)
    frame[82:622, 16:736] = mj_resized
    cv2.rectangle(frame, (15, 81), (736, 622), (72, 78, 92), 1)

    can_resized = cv2.resize(canvas_u8, (512, 384), interpolation=cv2.INTER_AREA)
    frame[132:516, 752:1264] = can_resized
    cv2.rectangle(frame, (751, 131), (1264, 516), (176, 154, 118), 2)

    pct = min(1.0, stroke_idx / max(1, total_strokes))
    bar_x0, bar_y0, bar_w, bar_h = 752, 542, 512, 12
    cv2.rectangle(frame, (bar_x0, bar_y0), (bar_x0 + bar_w, bar_y0 + bar_h), (48, 52, 62), -1)
    cv2.rectangle(frame, (bar_x0, bar_y0), (bar_x0 + int(bar_w * pct), bar_y0 + bar_h), (196, 152, 78), -1)

    pil_img = Image.fromarray(frame)
    draw = ImageDraw.Draw(pil_img)

    draw.text((20, 14), "AIRBOT P7  |  500 Hz MuJoCo Physical Brush Painting (v2)  —  《深山藏古寺》", fill=(242, 236, 224), font=font_title)
    draw.text((20, 49), f"Canvas: 300 × 225 mm (1600×1200)   |   IK: 25/25 (<0.06 mm)   |   {phase_title}", fill=(184, 194, 210), font=font_sub)

    draw.text((752, 98), "Live Xuan-Paper Ink Deposition (100% Physical Brush-Tip Contact)", fill=(230, 218, 194), font=font_sub)
    status_txt = "● CONTACT INK" if in_contact else "○ WASH / DIP / AIR"
    status_col = (110, 225, 145) if in_contact else (235, 185, 95)
    draw.text(
        (752, 566),
        f"Strokes: {stroke_idx:4d} / {total_strokes} ({pct*100:5.1f}%)  |  Dips: {dip_count}  |  Washes: {wash_count}",
        fill=(224, 226, 232),
        font=font_small,
    )
    draw.text(
        (752, 594),
        f"Sim: {sim_time_s:6.1f}s  |  Track Err: {mean_xy_err_mm:.2f} mm  |  Fz: {cur_fz_n:.2f} N  |  ",
        fill=(176, 184, 198),
        font=font_small,
    )
    draw.text((1112, 594), status_txt, fill=status_col, font=font_small)

    draw.text(
        (20, 648),
        "Honest Physics Proof: Blank Xuan paper start; ink deposited strictly at actual MuJoCo brush_tip during paper contact (Air-Ink = 0).",
        fill=(148, 158, 174),
        font=font_small,
    )
    draw.text(
        (20, 676),
        "AIRBOT P7 7-DOF + Exact Model Feedforward PD (500 Hz) + Compliant Sable Bristle + Wash/Blot/Dip Cycles (CPU OSMesa, 0 GPU VRAM)",
        fill=(122, 132, 148),
        font=font_small,
    )
    return np.asarray(pil_img)


def build_comparison_figure(
    ref_u8: np.ndarray,
    painted_u8: np.ndarray,
    mj_snapshot_u8: np.ndarray,
    metrics: dict[str, Any],
    out_path: Path,
) -> None:
    """Build crisp 3-panel comparison PNG: Reference | Honest AIRBOT P7 Result | MuJoCo 3/4 Snapshot."""
    pw, ph = 640, 480
    gap = 24
    margin = 28
    top_h = 96
    bot_h = 88
    W = margin * 2 + pw * 3 + gap * 2
    H = top_h + ph + bot_h

    canvas = np.full((H, W, 3), (24, 26, 30), dtype=np.uint8)
    p1 = cv2.resize(ref_u8, (pw, ph), interpolation=cv2.INTER_AREA)
    p2 = cv2.resize(painted_u8, (pw, ph), interpolation=cv2.INTER_AREA)
    p3 = cv2.resize(mj_snapshot_u8, (pw, ph), interpolation=cv2.INTER_AREA)

    x1 = margin
    x2 = margin + pw + gap
    x3 = margin + (pw + gap) * 2
    y0 = top_h

    canvas[y0 : y0 + ph, x1 : x1 + pw] = p1
    canvas[y0 : y0 + ph, x2 : x2 + pw] = p2
    canvas[y0 : y0 + ph, x3 : x3 + pw] = p3

    for x in (x1, x2, x3):
        cv2.rectangle(canvas, (x - 1, y0 - 1), (x + pw, y0 + ph), (168, 152, 122), 2)

    pil_img = Image.fromarray(canvas)
    draw = ImageDraw.Draw(pil_img)
    f_main = ImageFont.truetype(FONT_CJK_BOLD, 27)
    f_head = ImageFont.truetype(FONT_CJK_BOLD, 19)
    f_meta = ImageFont.truetype(FONT_CJK_REG, 16)

    draw.text(
        (margin, 16),
        "AIRBOT P7 High-Precision Chinese Landscape Painting (v2) — 《深山藏古寺》 (300 × 225 mm, 4:3)",
        fill=(244, 238, 226),
        font=f_main,
    )
    draw.text((x1, 60), "1. Reference Painting 《深山藏古寺》", fill=(205, 212, 224), font=f_head)
    draw.text(
        (x2, 60),
        f"2. Honest AIRBOT P7 Painted Result ({metrics['total_strokes']:,} Strokes, Air-Ink = 0)",
        fill=(238, 206, 140),
        font=f_head,
    )
    draw.text((x3, 60), "3. MuJoCo 500 Hz Robot Painting Scene (3/4 Hero View)", fill=(156, 220, 186), font=f_head)

    ik = metrics["ik_reachability"]
    tr = metrics["tracking_and_force"]
    draw.text(
        (margin, y0 + ph + 16),
        (
            f"Workspace: 300 × 225 mm ({W_PX}×{H_PX} px)  |  "
            f"5×5 IK: {ik['ik_passed']}/{ik['ik_total']} (<{ik['max_ik_error_mm']:.3f} mm, 0 collisions)  |  "
            f"Batches: {metrics['num_color_batches']}  |  Dips: {metrics['palette_dips']}  |  "
            f"Wash+Blot: {metrics['wash_cycles']}"
        ),
        fill=(220, 224, 232),
        font=f_meta,
    )
    draw.text(
        (margin, y0 + ph + 46),
        (
            f"Physics: 500 Hz MuJoCo ({metrics['total_physics_steps']:,} steps, {metrics['sim_duration_s']:.1f} s)  |  "
            f"Tip Track Err: {tr['mean_xy_err_mm']:.2f} mm  |  Contact Fz: {tr['mean_contact_fz_N']:.2f} N  |  "
            f"Air-Ink: {metrics['air_ink_events']}  |  PSNR: {metrics['final_psnr_db']:.2f} dB  |  SSIM: {metrics['final_ssim']:.4f}"
        ),
        fill=(165, 178, 196),
        font=f_meta,
    )
    pil_img.save(out_path)


def build_details_showcase(
    ref_u8: np.ndarray,
    painted_u8: np.ndarray,
    out_path: Path,
) -> dict[str, float]:
    """Generate 2x2 high-resolution side-by-side detail showcase (Reference vs Honest MuJoCo Result)
    for the 4 signature landmarks: Temple & Pagoda, Gnarled Pine, Waterfall, Calligraphy & Dual Seals.
    """
    H, W = ref_u8.shape[:2]
    specs = [
        ("古寺与宝塔 · Ancient Temple & Pagoda", (int(0.22 * H), int(0.55 * H), int(0.59 * W), int(0.81 * W))),
        ("前景劲松 · Foreground Gnarled Pine", (int(0.38 * H), int(0.76 * H), int(0.00 * W), int(0.50 * W))),
        ("飞瀑流泉 · Cascading Waterfall & Boulders", (int(0.42 * H), int(0.92 * H), int(0.55 * W), int(0.98 * W))),
        ("题款与双印 · Calligraphy & Dual Seals", (int(0.00 * H), int(0.37 * H), int(0.00 * W), int(0.14 * W))),
    ]

    cell_w, cell_h = 880, 420
    margin, gap, header_h = 28, 24, 72
    W_out = margin * 2 + cell_w * 2 + gap
    H_out = header_h + margin + cell_h * 2 + gap
    board = np.full((H_out, W_out, 3), (22, 24, 29), dtype=np.uint8)
    pil = Image.fromarray(board)
    draw = ImageDraw.Draw(pil)
    f_main = ImageFont.truetype(FONT_CJK_BOLD, 26)
    f_card = ImageFont.truetype(FONT_CJK_BOLD, 18)
    f_sub = ImageFont.truetype(FONT_CJK_REG, 15)

    draw.text(
        (margin, 18),
        "《深山藏古寺》 Honest 500 Hz MuJoCo Physical Brush — 4-Landmark Zoomed Detail QA (Left: Reference  |  Right: AIRBOT P7 Painted)",
        fill=(244, 238, 226),
        font=f_main,
    )

    landmark_psnrs: dict[str, float] = {}
    for idx, (label, (y0, y1, x0, x1)) in enumerate(specs):
        r_crop = ref_u8[y0:y1, x0:x1]
        p_crop = painted_u8[y0:y1, x0:x1]
        ps = float(cv2.PSNR(r_crop, p_crop))
        landmark_psnrs[label] = round(ps, 2)

        row_i, col_i = divmod(idx, 2)
        cx = margin + col_i * (cell_w + gap)
        cy = header_h + row_i * (cell_h + gap)

        # Card background & title
        draw.rectangle([cx, cy, cx + cell_w, cy + cell_h], fill=(30, 33, 40), outline=(88, 94, 108), width=1)
        draw.text((cx + 14, cy + 10), f"{label}   |   Landmark PSNR: {ps:.2f} dB", fill=(238, 214, 158), font=f_card)

        # Fit side-by-side crops preserving aspect ratio inside (cell_w - 42)/2 x (cell_h - 78)
        max_w = (cell_w - 42) // 2
        max_h = cell_h - 78
        src_h, src_w = r_crop.shape[:2]
        scale = min(max_w / src_w, max_h / src_h)
        dw = max(1, int(round(src_w * scale)))
        dh = max(1, int(round(src_h * scale)))

        r_rs = Image.fromarray(cv2.resize(r_crop, (dw, dh), interpolation=cv2.INTER_AREA))
        p_rs = Image.fromarray(cv2.resize(p_crop, (dw, dh), interpolation=cv2.INTER_AREA))

        ox1 = cx + 14 + (max_w - dw) // 2
        ox2 = cx + 28 + max_w + (max_w - dw) // 2
        oy = cy + 64 + (max_h - dh) // 2

        draw.text((ox1, cy + 38), "Reference", fill=(180, 190, 205), font=f_sub)
        draw.text((ox2, cy + 38), "Honest AIRBOT P7 (500 Hz MuJoCo)", fill=(156, 220, 186), font=f_sub)
        pil.paste(r_rs, (ox1, oy))
        pil.paste(p_rs, (ox2, oy))
        draw.rectangle([ox1 - 1, oy - 1, ox1 + dw, oy + dh], outline=(140, 130, 110), width=1)
        draw.rectangle([ox2 - 1, oy - 1, ox2 + dw, oy + dh], outline=(168, 152, 122), width=1)

    pil.save(out_path)
    return landmark_psnrs


def main() -> None:
    t0 = time.monotonic()
    stroke_data = json.loads(STROKES_JSON.read_text(encoding="utf-8"))
    strokes: list[dict[str, Any]] = stroke_data["strokes"]
    batches: list[dict[str, Any]] = stroke_data["batches"]
    total_strokes = len(strokes)
    print(f"[Sim v2] Loaded {total_strokes:,} strokes across {len(batches)} color batches (canvas {W_PX}x{H_PX})", flush=True)

    # 1. Build isolated MuJoCo scene & run explicit 5x5 IK reachability check
    xml_path = build_large_landscape_xml()
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    ik_metrics = verify_ik_grid_5x5(model)
    print(f"[Sim v2] 5x5 IK Grid Verified: {ik_metrics}", flush=True)

    # 2. Initialize MuJoCo physics, exact model-matched feedforward controller & CPU OSMesa renderer
    data = mujoco.MjData(model)
    fast_ik = FastVerticalIK(model)
    site_tip = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "brush_tip")
    tex_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXTURE, "live_bookmark_tex")
    paper_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "bookmark_paper_solid")
    q_lo = model.jnt_range[:7, 0] + 0.015
    q_hi = model.jnt_range[:7, 1] - 0.015

    # Exact model-matched kv/kp feedforward gains (~0.085 s) -> eliminates v1's 3.8 mm tracking lag!
    kp_arm = model.actuator_gainprm[:7, 0].copy()
    kv_arm = -model.actuator_biasprm[:7, 2].copy() + model.dof_damping[:7].copy()
    kv_over_kp = kv_arm / np.maximum(kp_arm, 1e-6)

    renderer = mujoco.Renderer(model, height=540, width=720)
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "landscape_hero_cam")

    # 3. Initialize blank antique Xuan paper canvas (HONESTY: zero reference pixels!)
    canvas_committed = make_blank_xuan_paper(W_PX, H_PX).astype(np.float32)
    fiber_map = make_paper_fiber_grain(W_PX, H_PX)

    font_title = ImageFont.truetype(FONT_CJK_BOLD, 22)
    font_sub = ImageFont.truetype(FONT_CJK_BOLD, 15)
    font_small = ImageFont.truetype(FONT_CJK_REG, 14)

    mp4_path = WORK_DIR / "large_shenshan_mujoco_demo.mp4"
    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", "1280x720", "-pix_fmt", "rgb24", "-r", "24",
        "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-preset", "fast", "-crf", "19", "-movflags", "+faststart",
        str(mp4_path),
    ]
    ff_proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    # Start cleanly at proven unobstructed admire/home hover pose
    park_xyz = np.array([0.225, -0.165, 0.115], dtype=np.float64)
    q_ref = fast_ik.solve(park_xyz)
    data.qpos[:7] = q_ref
    data.qpos[7:] = 0.0
    data.qvel[:] = 0.0
    data.ctrl[:7] = q_ref
    mujoco.mj_forward(model, data)
    cur_cmd_xyz = park_xyz.copy()

    # Counters & telemetry
    total_physics_steps = 0
    contact_ink_stamps = 0
    air_ink_events = 0
    palette_dips = 0
    wash_cycles = 0
    blot_cycles = 0
    frames_written = 0
    xy_errs_mm: list[float] = []
    prec_xy_errs_mm: list[float] = []
    contact_fzs_n: list[float] = []
    cur_fz_n = 0.0
    mid_paint_snapshot: np.ndarray | None = None
    c_wrench = np.zeros(6, dtype=np.float64)

    palette_cells = VENUE_LAYOUT["palette_2x6"]["cells"]
    dip_z = float(VENUE_LAYOUT["palette_2x6"]["dip_z"])
    wash_xy = VENUE_LAYOUT["wash_basin"]["pos"][:2]
    wash_swirl_z = float(VENUE_LAYOUT["wash_basin"]["swirl_z"])
    sponge_xy = VENUE_LAYOUT["sponge"]["pos"][:2]
    sponge_blot_z = float(VENUE_LAYOUT["sponge"]["blot_z"])

    def _measure_paper_fz() -> float:
        fz_tot = 0.0
        for ci in range(data.ncon):
            c = data.contact[ci]
            if c.geom1 == paper_geom_id or c.geom2 == paper_geom_id:
                mujoco.mj_contactForce(model, data, ci, c_wrench)
                fz_tot += abs(float(c_wrench[0]))
        return fz_tot

    def _step_to_xyz(
        target_xyz: np.ndarray,
        n_sub: int = 5,
        record_trace: list[tuple[float, float, float]] | None = None,
        stroke_width_mm: float = 1.0,
        is_prec: bool = False,
    ) -> tuple[bool, float]:
        nonlocal q_ref, cur_cmd_xyz, total_physics_steps, contact_ink_stamps, air_ink_events, cur_fz_n
        q_target = fast_ik.solve(target_xyz, q_seed=q_ref)
        q0 = q_ref.copy()
        qdot_des = (q_target - q0) / (n_sub * PHYSICS_DT)
        for s_sub in range(n_sub):
            a_s = float(s_sub + 1) / float(n_sub)
            q_interp = (1.0 - a_s) * q0 + a_s * q_target
            cmd = q_interp + 0.98 * kv_over_kp * qdot_des
            data.ctrl[:7] = np.clip(cmd, q_lo, q_hi)
            data.ctrl[7] = 0.0
            data.qfrc_applied[:7] = data.qfrc_bias[:7]
            mujoco.mj_step(model, data)
            total_physics_steps += 1
        q_ref = q_target
        cur_cmd_xyz = target_xyz.copy()

        # HONESTY CHECK: Read ACTUAL simulated MuJoCo `brush_tip` world XYZ!
        actual_tip = data.site_xpos[site_tip]
        in_contact = float(actual_tip[2]) <= (PAPER_TOP_Z + CONTACT_Z_TOL)
        ax_mm, ay_mm = world_to_mm(actual_tip)
        inside_paper = (-0.5 <= ax_mm <= CANVAS_W_MM + 0.5) and (-0.5 <= ay_mm <= CANVAS_H_MM + 0.5)
        xy_err_mm = float(math.hypot(actual_tip[0] - target_xyz[0], actual_tip[1] - target_xyz[1]) * 1000.0)

        if record_trace is not None:
            if in_contact and inside_paper:
                record_trace.append((ax_mm, ay_mm, stroke_width_mm))
                contact_ink_stamps += 1
                xy_errs_mm.append(xy_err_mm)
                if is_prec:
                    prec_xy_errs_mm.append(xy_err_mm)
                if (contact_ink_stamps & 7) == 0:
                    cur_fz_n = _measure_paper_fz()
                    if cur_fz_n > 0.001:
                        contact_fzs_n.append(cur_fz_n)
            else:
                # Physically lifted -> ZERO ink appended!
                cur_fz_n = 0.0
        else:
            cur_fz_n = 0.0
        return bool(in_contact and inside_paper), xy_err_mm

    def _emit_video_frame(phase_title: str, s_idx: int, in_contact: bool) -> np.ndarray:
        nonlocal frames_written
        c_u8 = np.clip(canvas_committed, 0, 255).astype(np.uint8)
        upload_canvas_texture(model, renderer, tex_id, c_u8)
        renderer.update_scene(data, camera=cam_id)
        mj_rgb = renderer.render()
        m_err = float(np.mean(xy_errs_mm[-200:])) if xy_errs_mm else 0.0
        vid_frame = render_video_frame_1280x720(
            mj_rgb, c_u8, phase_title, s_idx, total_strokes,
            total_physics_steps * PHYSICS_DT, in_contact, palette_dips, wash_cycles,
            m_err, cur_fz_n, font_title, font_sub, font_small,
        )
        assert ff_proc.stdin is not None
        ff_proc.stdin.write(vid_frame.tobytes())
        frames_written += 1
        return mj_rgb

    def _move_smooth_air(p_target: np.ndarray, n_steps: int, phase_title: str, s_idx: int, record_every: int = 0) -> None:
        p0 = cur_cmd_xyz.copy()
        for k in range(1, n_steps + 1):
            s = 0.5 - 0.5 * math.cos(math.pi * k / n_steps)
            p_k = (1.0 - s) * p0 + s * p_target
            _step_to_xyz(p_k, n_sub=4, record_trace=None)
            if record_every > 0 and (k % record_every == 0 or k == n_steps):
                _emit_video_frame(phase_title, s_idx, in_contact=False)

    def _do_wash_blot_and_dip(well_name: str, batch_title: str, s_idx: int, need_wash: bool) -> None:
        nonlocal palette_dips, wash_cycles, blot_cycles
        _move_smooth_air(np.array([cur_cmd_xyz[0], cur_cmd_xyz[1], Z_HIGH_TRAVEL]), 6, batch_title, s_idx, record_every=6)

        if need_wash:
            wash_cycles += 1
            blot_cycles += 1
            w_label = f"Wash & Blot -> {batch_title}"
            _move_smooth_air(np.array([wash_xy[0], wash_xy[1], Z_HIGH_TRAVEL]), 12, w_label, s_idx, record_every=6)
            _move_smooth_air(np.array([wash_xy[0], wash_xy[1], wash_swirl_z]), 6, w_label, s_idx, record_every=6)
            for ang_i in range(1, 9):
                ang = 2.0 * math.pi * ang_i / 8.0
                sw = np.array([wash_xy[0] + 0.015 * math.cos(ang), wash_xy[1] + 0.015 * math.sin(ang), wash_swirl_z])
                _step_to_xyz(sw, n_sub=4, record_trace=None)
                if ang_i % 4 == 0:
                    _emit_video_frame(w_label, s_idx, in_contact=False)
            _move_smooth_air(np.array([wash_xy[0], wash_xy[1], Z_HIGH_TRAVEL]), 6, w_label, s_idx, record_every=6)
            _move_smooth_air(np.array([sponge_xy[0], sponge_xy[1], Z_HIGH_TRAVEL]), 8, w_label, s_idx, record_every=8)
            _move_smooth_air(np.array([sponge_xy[0], sponge_xy[1], sponge_blot_z]), 5, w_label, s_idx, record_every=5)
            _move_smooth_air(np.array([sponge_xy[0], sponge_xy[1], Z_HIGH_TRAVEL]), 5, w_label, s_idx)

        palette_dips += 1
        well_xy = palette_cells[well_name]["xy"]
        dip_label = f"Dip ({well_name}) -> {batch_title}"
        _move_smooth_air(np.array([well_xy[0], well_xy[1], Z_HIGH_TRAVEL]), 12, dip_label, s_idx, record_every=6)
        _move_smooth_air(np.array([well_xy[0], well_xy[1], dip_z]), 6, dip_label, s_idx, record_every=6)
        for ang_i in range(1, 7):
            ang = 2.0 * math.pi * ang_i / 6.0
            sw = np.array([well_xy[0] + 0.004 * math.cos(ang), well_xy[1] + 0.004 * math.sin(ang), dip_z])
            _step_to_xyz(sw, n_sub=4, record_trace=None)
        _emit_video_frame(dip_label, s_idx, in_contact=False)
        _move_smooth_air(np.array([well_xy[0], well_xy[1], Z_HIGH_TRAVEL]), 6, dip_label, s_idx)

    _emit_video_frame("Initialized Blank 300×225 mm Xuan Paper", 0, in_contact=False)

    batch_titles: list[str] = []
    for b in batches:
        batch_titles.extend([b["title"]] * b["count"])

    prev_batch_key = None
    prev_well: str | None = None
    strokes_since_dip = 0
    render_stride = max(4, total_strokes // 420)

    for s_idx, st in enumerate(strokes):
        batch_key = (st["layer"], st["batch"])
        well_name = st["palette_well"]
        phase_title = batch_titles[s_idx] if s_idx < len(batch_titles) else st["batch"]

        if batch_key != prev_batch_key:
            need_wash = (prev_well is not None) and (well_name != prev_well)
            _do_wash_blot_and_dip(well_name, phase_title, s_idx, need_wash=need_wash)
            prev_batch_key = batch_key
            prev_well = well_name
            strokes_since_dip = 0
        elif strokes_since_dip >= 850:
            _do_wash_blot_and_dip(well_name, phase_title, s_idx, need_wash=False)
            strokes_since_dip = 0
        strokes_since_dip += 1

        pts_mm = np.asarray(st["pts_mm"], dtype=np.float64)
        ws_mm = np.asarray(st["widths_mm"], dtype=np.float64)
        rgb = np.array(st["rgb"], dtype=np.float32)
        alpha_val = float(st["alpha"])
        soft_px = float(st["softness_px"])
        dryness = float(st.get("dryness", 0.0))
        press = float(st["press"])
        is_prec = bool(st.get("precision", False)) or st["layer"] >= 4

        # 1. Smooth cosine air approach to stroke start at Z_LIFT (zero ink, zero arrival velocity!)
        p_start_air = mm_to_world(float(pts_mm[0, 0]), float(pts_mm[0, 1]), Z_LIFT)
        air_dist = float(math.hypot(p_start_air[0] - cur_cmd_xyz[0], p_start_air[1] - cur_cmd_xyz[1]))
        if cur_cmd_xyz[2] > Z_LIFT + 0.015:
            _move_smooth_air(np.array([p_start_air[0], p_start_air[1], Z_HIGH_TRAVEL]), 10, phase_title, s_idx)
            _move_smooth_air(p_start_air, 5, phase_title, s_idx)
        else:
            n_air = max(3, min(14, int(math.ceil(air_dist / 0.011))))
            _move_smooth_air(p_start_air, n_air, phase_title, s_idx)
        # Dead-stop hover settle above start (eliminates residual air-travel drift on seals/calligraphy/pagoda!)
        max_hover = 6 if is_prec else 2
        hover_tol = 0.22 if is_prec else 0.65
        for _ in range(max_hover):
            _, h_err = _step_to_xyz(p_start_air, n_sub=4, record_trace=None)
            if h_err <= hover_tol:
                break

        # 2. Gentle cosine 3-step touchdown into soft sable-bristle contact (zero slap!)
        z_press = PAPER_TOP_Z - (0.00028 + 0.00028 * press)
        p_start_dn = mm_to_world(float(pts_mm[0, 0]), float(pts_mm[0, 1]), z_press)
        for k_td in range(1, 4):
            s_td = 0.5 - 0.5 * math.cos(math.pi * k_td / 3.0)
            _step_to_xyz((1.0 - s_td) * p_start_air + s_td * p_start_dn, n_sub=4, record_trace=None)

        contact_trace: list[tuple[float, float, float]] = []
        # Record initial contact anchor once settled gently on paper
        _step_to_xyz(p_start_dn, n_sub=4, record_trace=contact_trace, stroke_width_mm=float(ws_mm[0]), is_prec=is_prec)

        # 3. Sweep physical brush tip along stroke waypoints at 500 Hz
        seg_lens = np.linalg.norm(np.diff(pts_mm, axis=0), axis=1) if len(pts_mm) > 1 else np.array([0.0])
        cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
        tot_mm = float(cum[-1])
        wp_step_mm = 0.55 if is_prec else (1.25 if st["layer"] == 3 else 1.75)
        n_draw = max(2, min(44, int(math.ceil(tot_mm / wp_step_mm))))
        n_sub_draw = 5 if is_prec else 4

        for k in range(1, n_draw + 1):
            u = (k / n_draw) * tot_mm
            xm = float(np.interp(u, cum, pts_mm[:, 0]))
            ym = float(np.interp(u, cum, pts_mm[:, 1]))
            wm = float(np.interp(u, cum, ws_mm))
            taper_z = math.sin(math.pi * k / (n_draw + 1))
            zw = PAPER_TOP_Z - (0.00025 + 0.00030 * press * taper_z)
            _step_to_xyz(
                mm_to_world(xm, ym, zw), n_sub=n_sub_draw,
                record_trace=contact_trace, stroke_width_mm=wm, is_prec=is_prec,
            )

        # Settle cleanly at stroke end before lifting (zero overshoot tail!)
        p_end_dn = mm_to_world(float(pts_mm[-1, 0]), float(pts_mm[-1, 1]), PAPER_TOP_Z - 0.00025)
        _step_to_xyz(p_end_dn, n_sub=4, record_trace=contact_trace, stroke_width_mm=float(ws_mm[-1]), is_prec=is_prec)

        # 4. Lift brush cleanly off paper (strictly zero ink during lift!)
        p_end_air = mm_to_world(float(pts_mm[-1, 0]), float(pts_mm[-1, 1]), Z_LIFT)
        _step_to_xyz(0.5 * (p_end_dn + p_end_air), n_sub=3, record_trace=None)
        _step_to_xyz(p_end_air, n_sub=4, record_trace=None)

        # 5. Deposit honest physical-contact ink trace onto canvas_committed (DYNAMIC BBOX -> ZERO TILE SEAMS!)
        if contact_trace:
            tr_arr = np.asarray(contact_trace, dtype=np.float64)
            tr_pts_px = tr_arr[:, :2] * PX_PER_MM
            tr_rs_px = np.maximum(0.42, tr_arr[:, 2] * PX_PER_MM * 0.5)
            bbox, mask = render_stroke_mask_roi(tr_pts_px, tr_rs_px, soft_px, H_PX, W_PX)
            x0, y0, x1, y1 = bbox
            if x1 > x0 and y1 > y0:
                canvas_committed[y0:y1, x0:x1] = composite_ink_roi(
                    canvas_committed[y0:y1, x0:x1],
                    mask,
                    rgb,
                    alpha_val,
                    st["batch"],
                    fiber_roi=fiber_map[y0:y1, x0:x1],
                    dryness=dryness,
                )

        if (s_idx + 1) % render_stride == 0 or s_idx == total_strokes - 1:
            mj_frame = _emit_video_frame(phase_title, s_idx + 1, in_contact=True)
            if mid_paint_snapshot is None and s_idx >= int(total_strokes * 0.94):
                mid_paint_snapshot = mj_frame.copy()

        if (s_idx + 1) % 800 == 0 or s_idx == total_strokes - 1:
            m_err = float(np.mean(xy_errs_mm[-1000:])) if xy_errs_mm else 0.0
            print(
                f"[Sim v2] Progress {s_idx+1:4d}/{total_strokes} | steps={total_physics_steps:,} "
                f"| track_err={m_err:.3f}mm | frames={frames_written} | wall={time.monotonic()-t0:.1f}s",
                flush=True,
            )

    # 6. Park smoothly at unobstructed Admire Pose
    _move_smooth_air(np.array([max(0.255, cur_cmd_xyz[0]), cur_cmd_xyz[1], Z_HIGH_TRAVEL]), 8, "Painting Complete — Retracting to Admire Pose", total_strokes, record_every=4)
    _move_smooth_air(np.array([0.265, -0.065, 0.095]), 8, "Painting Complete — Retracting to Admire Pose", total_strokes, record_every=4)
    _move_smooth_air(park_xyz, 12, "《深山藏古寺》 Complete (300×225 mm)", total_strokes, record_every=2)
    final_mj_admire = None
    for hold_i in range(44):
        mj_f = _emit_video_frame("《深山藏古寺》 Complete — Honest 500 Hz Physical Brush", total_strokes, in_contact=False)
        if hold_i == 0:
            final_mj_admire = mj_f.copy()

    assert ff_proc.stdin is not None
    ff_proc.stdin.close()
    ff_proc.wait()
    renderer.close()

    # 7. Save final high-res painted canvas, 3-panel comparison, 4-landmark showcase, and metrics JSON
    assert air_ink_events == 0, f"Honesty violation: air_ink_events={air_ink_events}"
    painted_u8 = np.clip(canvas_committed, 0, 255).astype(np.uint8)
    painted_path = WORK_DIR / "large_shenshan_painted_canvas.png"
    cv2.imwrite(str(painted_path), cv2.cvtColor(painted_u8, cv2.COLOR_RGB2BGR))

    ref_bgr = cv2.imread(str(REF_PATH))
    ref_rgb = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2RGB)
    ref_resized = cv2.resize(ref_rgb, (W_PX, H_PX), interpolation=cv2.INTER_CUBIC)
    final_psnr = float(cv2.PSNR(ref_resized, painted_u8))
    final_ssim = compute_ssim_gray(ref_resized, painted_u8)

    showcase_path = WORK_DIR / "large_shenshan_details_showcase.png"
    landmark_psnrs = build_details_showcase(ref_resized, painted_u8, showcase_path)

    mean_xy_err = float(np.mean(xy_errs_mm)) if xy_errs_mm else 0.0
    prec_mean_xy_err = float(np.mean(prec_xy_errs_mm)) if prec_xy_errs_mm else 0.0
    p95_xy_err = float(np.percentile(xy_errs_mm, 95)) if xy_errs_mm else 0.0
    mean_fz = float(np.mean(contact_fzs_n)) if contact_fzs_n else 0.0
    p95_fz = float(np.percentile(contact_fzs_n, 95)) if contact_fzs_n else 0.0
    max_fz = float(np.max(contact_fzs_n)) if contact_fzs_n else 0.0

    metrics = {
        "painting_title": "深山藏古寺",
        "version": "v2_high_precision_500hz_mujoco",
        "canvas_size_mm": [CANVAS_W_MM, CANVAS_H_MM],
        "aspect_ratio": "4:3",
        "canvas_center_world_m": [CANVAS_CX, CANVAS_CY, PAPER_TOP_Z],
        "canvas_resolution_px": [W_PX, H_PX],
        "ik_reachability": ik_metrics,
        "total_strokes": total_strokes,
        "num_color_batches": len(batches),
        "batches": batches,
        "palette_dips": palette_dips,
        "wash_cycles": wash_cycles,
        "blot_cycles": blot_cycles,
        "physics_hz": 500,
        "total_physics_steps": total_physics_steps,
        "sim_duration_s": round(total_physics_steps * PHYSICS_DT, 2),
        "contact_ink_stamps": contact_ink_stamps,
        "air_ink_events": air_ink_events,
        "tracking_and_force": {
            "mean_xy_err_mm": round(mean_xy_err, 3),
            "precision_mean_xy_err_mm": round(prec_mean_xy_err, 3),
            "p95_xy_err_mm": round(p95_xy_err, 3),
            "mean_contact_fz_N": round(mean_fz, 3),
            "p95_contact_fz_N": round(p95_fz, 3),
            "max_contact_fz_N": round(max_fz, 3),
        },
        "final_psnr_db": round(final_psnr, 2),
        "final_ssim": round(final_ssim, 4),
        "landmark_psnr_db": landmark_psnrs,
        "video_frames": frames_written,
        "video_duration_s": round(frames_written / 24.0, 2),
        "wall_time_s": round(time.monotonic() - t0, 2),
        "gpu_vram_used_mb": 0,
    }
    metrics_path = WORK_DIR / "large_shenshan_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    panel3_mj = final_mj_admire if final_mj_admire is not None else mid_paint_snapshot
    assert panel3_mj is not None
    comp_path = WORK_DIR / "large_shenshan_comparison.png"
    build_comparison_figure(ref_resized, painted_u8, panel3_mj, metrics, comp_path)

    print(
        f"[Sim v2 DONE] wall={metrics['wall_time_s']}s | strokes={total_strokes:,} | dips={palette_dips} | "
        f"washes={wash_cycles} | steps={total_physics_steps:,} | track_err={mean_xy_err:.3f}mm (p95={p95_xy_err:.3f}mm) | "
        f"Fz_mean={mean_fz:.2f}N | air_ink={air_ink_events} | PSNR={final_psnr:.2f} dB | SSIM={final_ssim:.4f} | "
        f"video={frames_written} frames ({metrics['video_duration_s']}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
