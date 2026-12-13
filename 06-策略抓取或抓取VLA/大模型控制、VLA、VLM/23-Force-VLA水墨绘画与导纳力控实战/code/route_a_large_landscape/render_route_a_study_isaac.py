"""Export & Render Route-A Hierarchical Hybrid Force-VLA 《深山藏古寺》 (300 x 225 mm, 7,417 Strokes,
Unseen Tilted + Elevated + Warped Board) inside the **Walnut Carved Chinese Study Room**
in Isaac Sim 5.1 RTX PathTracing + Synchronized Live Force-VLA Telemetry HUD Composite.

Strictly isolated inside `/data/Data14TB2/ddc_painting_vla_force/large_landscape/route_a_force_vla/`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageFilter

ROUTE_A_DIR = Path("/data/Data14TB2/ddc_painting_vla_force/large_landscape/route_a_force_vla")
HF_DIR = Path("/data/Data14TB2/ddc_painting_vla/p7_high_fidelity_sim")

DEFAULT_NPZ = ROUTE_A_DIR / "route_a_shenshan_traj.npz"
DEFAULT_XML = ROUTE_A_DIR / "airbot_p7_route_a_shenshan_scene.xml"
DEFAULT_REPORT = ROUTE_A_DIR / "route_a_report.json"
DEFAULT_STAGE_DIR = ROUTE_A_DIR / "usd_stage"
DEFAULT_OUT_DIR = ROUTE_A_DIR / "renders"

SHARED_USDC = HF_DIR / "isaac_usd_realcam/cad_meshes_shared.usdc"
HDRI_PATH = Path("/data/Data14TB/robotics_shared/repos/aura_home_20261019/usd-home-v1/textures/qwantani_4k.hdr")
ISAAC_ASSETS = Path("/home/ubuntu/isaacsim_assets_5.0/Assets/Isaac/5.0/Isaac")
RSD455_USD = ISAAC_ASSETS / "Sensors/Intel/RealSense/rsd455.usd"
ARTVIP_SCENES = Path("/data/Data14TB/robotics_shared/datasets/artvip/ArtVIP/Scenes")
STUDY_ROOM_USD = ARTVIP_SCENES / "dining_room/diningroom.usd"
ARTVIP_WALNUT = ARTVIP_SCENES / "dining_room/teatable/model_teatable.usd"
PIPER_SRC = Path("/data/Data14TB2/opt-po/work/PiPER-Xiangqi/source")

HUD_STAGES: tuple[tuple[str, str], ...] = (
    ("1. L2 pi0.5 Tool Dip Check", "pi0.5"),
    ("2. L3a 5-Pt F/T Z-Plane Calib", "5-Pt"),
    ("3. L1 Mist & Celadon Washes", "500Hz"),
    ("4. L2-3 Ochre Cliffs & Waterfall", "500Hz"),
    ("5. L4 Pine, Temple & Calligraphy", "500Hz"),
    ("6. L5 Cinnabar Dual Seals", "500Hz"),
    ("7. Complete - Admire Pose", "DONE"),
)


def _draw_waveform_clean(
    img: np.ndarray,
    x0: int,
    y0: int,
    w: int,
    h: int,
    title: str,
    y_min: float,
    y_max: float,
    series: list[tuple[list[float], tuple[int, int, int], str]],
    ref_line: tuple[float, tuple[int, int, int], str] | None = None,
) -> None:
    """Crisp waveform panel with zero title/legend overlap."""
    cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), (24, 28, 38), -1)
    cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), (76, 86, 108), 1)
    cv2.putText(img, title, (x0 + 10, y0 + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (232, 238, 248), 1, cv2.LINE_AA)

    # Right-aligned spaced legend on same header row (short title guarantees zero overlap!)
    lx = x0 + w - 10
    for vals, col, lbl in reversed(series):
        tw_px = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)[0][0]
        lx -= (tw_px + 22)
        cv2.line(img, (lx - 14, y0 + 16), (lx - 3, y0 + 16), col, 2)
        cv2.putText(img, lbl, (lx, y0 + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)

    px0, py0 = x0 + 50, y0 + 32
    pw, ph = w - 62, h - 42
    cv2.rectangle(img, (px0, py0), (px0 + pw, py0 + ph), (15, 19, 27), -1)

    def _map_y(val: float) -> int:
        t = (val - y_min) / max(1e-6, (y_max - y_min))
        t = max(0.0, min(1.0, t))
        return int(py0 + ph - t * ph)

    for g in np.linspace(y_min, y_max, 4):
        gy = _map_y(float(g))
        cv2.line(img, (px0, gy), (px0 + pw, gy), (38, 44, 56), 1)
        cv2.putText(img, f"{g:.1f}", (x0 + 6, gy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (152, 162, 182), 1, cv2.LINE_AA)

    if ref_line is not None:
        rv, rc, rlabel = ref_line
        ry = _map_y(rv)
        for xx in range(px0, px0 + pw, 12):
            cv2.line(img, (xx, ry), (min(px0 + pw, xx + 6), ry), rc, 1)
        cv2.putText(img, rlabel, (px0 + pw - 135, max(py0 + 14, ry - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, rc, 1, cv2.LINE_AA)

    win = 150
    for vals, col, _ in series:
        if len(vals) < 2:
            continue
        sub = vals[-win:]
        pts = [(int(px0 + (i / max(1, win - 1)) * pw), _map_y(float(v))) for i, v in enumerate(sub)]
        cv2.polylines(img, [np.array(pts, dtype=np.int32)], False, col, 2, cv2.LINE_AA)


def compose_route_a_hud_1080p(
    hero_rgb: np.ndarray,
    macro_rgb: np.ndarray,
    top_rgb: np.ndarray,
    canvas_rgb: np.ndarray,
    f_idx: int,
    n_frames: int,
    fps: int,
    stage_id_seq: np.ndarray,
    stroke_idx_seq: np.ndarray,
    fz_meas_seq: np.ndarray,
    fz_tgt_seq: np.ndarray,
    dz_adm_seq: np.ndarray,
    warp_seq: np.ndarray,
    over_press_seq: np.ndarray,
    report: dict[str, Any],
) -> np.ndarray:
    """Compose 1920x1080 Route-A Isaac Sim 5.1 RTX Chinese Study Room + Live Force-VLA HUD frame."""
    frame = np.full((1080, 1920, 3), (18, 21, 28), dtype=np.uint8)

    # Top Header Bar
    cv2.rectangle(frame, (0, 0), (1920, 52), (24, 30, 44), -1)
    cv2.line(frame, (0, 52), (1920, 52), (82, 96, 126), 1)
    p = report["unseen_perturbation"]
    hdr = (
        f"Isaac Sim 5.1 RTX Chinese Study  |  Route-A Force-VLA Large Landscape (300x225mm, 7,417 Strokes)  |  "
        f"Unseen Board: dz={p['dz0_mm']:+.1f}mm tilt=({p['slope_x']:+.3f},{p['slope_y']:+.3f}) warp=+/-{p['local_warp_amp_mm']:.2f}mm"
    )
    cv2.putText(frame, hdr, (14, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (238, 242, 252), 1, cv2.LINE_AA)
    cv2.putText(frame, f"t = {f_idx / fps:4.1f}s", (1815, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (120, 225, 255), 1, cv2.LINE_AA)

    # ---- LEFT (x = 0..1152): Isaac Sim 5.1 RTX 3-Camera Showcase ----
    frame[52:700, 0:1152] = cv2.resize(hero_rgb, (1152, 648), interpolation=cv2.INTER_AREA)
    cv2.rectangle(frame, (10, 62), (385, 92), (14, 18, 26), -1)
    cv2.putText(frame, "ISAAC SIM 5.1 RTX | WALNUT CHINESE STUDY", (18, 83), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (238, 224, 190), 1, cv2.LINE_AA)

    frame[700:1080, 0:576] = cv2.resize(macro_rgb, (576, 380), interpolation=cv2.INTER_AREA)
    cv2.rectangle(frame, (10, 710), (330, 738), (14, 18, 26), -1)
    cv2.putText(frame, "MACRO | BRISTLE / RIPPLES / SPONGE", (18, 730), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 225, 255), 1, cv2.LINE_AA)

    frame[700:1080, 576:1152] = cv2.resize(top_rgb, (576, 380), interpolation=cv2.INTER_AREA)
    cv2.rectangle(frame, (586, 710), (920, 738), (14, 18, 26), -1)
    cv2.putText(frame, "TOP CAM | UPRIGHT 300x225mm CANVAS", (594, 730), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 240, 180), 1, cv2.LINE_AA)

    cv2.line(frame, (0, 700), (1152, 700), (50, 58, 74), 2)
    cv2.line(frame, (576, 700), (576, 1080), (50, 58, 74), 2)
    cv2.line(frame, (1152, 52), (1152, 1080), (70, 82, 105), 2)

    # ---- RIGHT (x = 1166..1906): Synchronized Route-A Force-VLA HUD ----
    hx = 1166
    hw = 740
    cur_sid = int(stage_id_seq[f_idx])
    cur_stroke = int(stroke_idx_seq[f_idx])
    tot_strokes = int(report["layer3b_force_and_quality"]["total_strokes"])

    # 1. Architecture Stage Checklist (left column) + Live 4:3 Canvas Preview (right column)
    cv2.putText(frame, "ROUTE-A HYBRID FORCE-VLA PIPELINE", (hx, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.53, (125, 215, 255), 1, cv2.LINE_AA)
    row_y = 106
    for i, (s_lbl, s_tag) in enumerate(HUD_STAGES):
        if cur_sid >= 6 or i < cur_sid:
            col, mark = (95, 232, 138), "[OK]"
        elif i == cur_sid:
            col, mark = (255, 222, 88), "[>>]"
        else:
            col, mark = (128, 138, 158), "[  ]"
        cv2.putText(frame, f"{mark} {s_lbl}", (hx + 2, row_y), cv2.FONT_HERSHEY_SIMPLEX, 0.44, col, 1, cv2.LINE_AA)
        row_y += 26

    # Live 4:3 Xuan-Paper Preview Card (320 x 240)
    cx0, cy0, cw, ch = hx + 412, 64, 328, 246
    cv2.rectangle(frame, (cx0 - 2, cy0 - 2), (cx0 + cw + 2, cy0 + ch + 2), (172, 152, 118), 2)
    frame[cy0 : cy0 + ch, cx0 : cx0 + cw] = cv2.resize(canvas_rgb, (cw, ch), interpolation=cv2.INTER_AREA)
    cv2.rectangle(frame, (cx0, cy0), (cx0 + 188, cy0 + 22), (18, 22, 30), -1)
    cv2.putText(frame, f"LIVE XUAN ({cur_stroke}/{tot_strokes})", (cx0 + 6, cy0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (238, 226, 198), 1, cv2.LINE_AA)

    # Progress bar under checklist
    bar_y = 294
    pct = min(1.0, cur_stroke / max(1, tot_strokes))
    cv2.rectangle(frame, (hx, bar_y), (hx + 398, bar_y + 14), (40, 46, 58), -1)
    cv2.rectangle(frame, (hx, bar_y), (hx + int(398 * pct), bar_y + 14), (205, 162, 84), -1)
    cv2.putText(frame, f"Strokes: {cur_stroke:,} / {tot_strokes:,} ({pct*100:5.1f}%)", (hx, bar_y + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (226, 232, 242), 1, cv2.LINE_AA)

    # 2. Layer-2 pi0.5 + Layer-3a 3-Pt Calibration Status Card
    cal_y = 338
    cv2.rectangle(frame, (hx, cal_y), (hx + hw, cal_y + 84), (26, 33, 46), -1)
    cv2.rectangle(frame, (hx, cal_y), (hx + hw, cal_y + 84), (78, 100, 136), 1)
    p5 = report["layer2_pi05_verification"]
    c3 = report["layer3a_z_calibration"]
    l2_txt = (
        f"LAYER-2 pi0.5 Force v1 Tool Dip: {'PASS' if p5['success'] else 'FAIL'} | "
        f"Shift (+6,-5)mm -> dipXY={p5['dip_min_xy_mm']:.2f}mm | Col={p5['vessel_collisions']} | {p5['mean_infer_ms']:.1f}ms"
    )
    cv2.putText(frame, l2_txt, (hx + 10, cal_y + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (130, 235, 185), 1, cv2.LINE_AA)
    if cur_sid >= 2:
        l3_1 = (
            f"LAYER-3a 5-PT CALIB: dz0={c3['recovered_dz0_mm']:+.2f}mm (GT {c3['gt_dz0_mm']:+.2f}) | "
            f"ax={c3['ax_cal']:+.4f} ay={c3['ay_cal']:+.4f} (GT {c3['gt_slope_x']:+.3f},{c3['gt_slope_y']:+.3f})"
        )
        l3_2 = f"Tilted Plane Fit RMS = {c3['plane_rms_mm']:.3f} mm  |  Residual +/-{p['local_warp_amp_mm']:.2f} mm warp handled by 500 Hz Admittance"
        cv2.putText(frame, l3_1, (hx + 10, cal_y + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 234, 252), 1, cv2.LINE_AA)
        cv2.putText(frame, l3_2, (hx + 10, cal_y + 73), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (168, 210, 245), 1, cv2.LINE_AA)
    else:
        cv2.putText(frame, "LAYER-3a 5-PT Z-CALIB: Probing 4 corners + center of tilted 300x225mm paper (Fz >= 0.08N)...", (hx + 10, cal_y + 58), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 222, 92), 1, cv2.LINE_AA)

    # 3. Live 6-Axis F/T Force Waveform (`Fz_meas` vs `Fz_target`) — ZERO label overlap!
    w1_y = cal_y + 96
    _draw_waveform_clean(
        frame, hx, w1_y, hw, 290,
        "6-Axis F/T Normal Force (N)",
        0.0, 1.4,
        [
            (fz_tgt_seq[: f_idx + 1].tolist(), (255, 198, 65), "Fz_target"),
            (fz_meas_seq[: f_idx + 1].tolist(), (75, 225, 255), "Fz_meas"),
        ],
        ref_line=(1.20, (255, 85, 85), "Over-Press 1.2N"),
    )

    # 4. Live 500 Hz Hybrid Z-Admittance Compliance Waveform (`dz_adm` vs unseen `local_warp`)
    w2_y = w1_y + 302
    _draw_waveform_clean(
        frame, hx, w2_y, hw, 286,
        "500 Hz Z-Admittance vs Unseen Paper Warp (mm)",
        -1.5, 1.5,
        [
            (warp_seq[: f_idx + 1].tolist(), (235, 130, 210), "Paper Warp"),
            (dz_adm_seq[: f_idx + 1].tolist(), (108, 242, 148), "dz_adm(mm)"),
        ],
        ref_line=(0.0, (120, 130, 150), "0.0 mm"),
    )

    # Bottom Status Strip
    fq = report["layer3b_force_and_quality"]
    stat = (
        f"Fz={float(fz_meas_seq[f_idx]):.2f}N (tgt {float(fz_tgt_seq[f_idx]):.2f}N) | "
        f"dz_adm={float(dz_adm_seq[f_idx]):+.2f}mm | Over-Press={int(over_press_seq[f_idx])} | "
        f"Air-Ink=0 | PSNR={fq['final_psnr_db']:.2f}dB"
    )
    cv2.putText(frame, stat, (hx, 1064), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (238, 242, 252), 1, cv2.LINE_AA)
    return frame


def export_route_a_usdc(
    stage_dir: Path = DEFAULT_STAGE_DIR,
    npz_path: Path = DEFAULT_NPZ,
    cad_xml_path: Path = DEFAULT_XML,
) -> Path:
    """Export binary `.usdc` stage for Route-A Force-VLA 《深山藏古寺》 in the Walnut Chinese Study Room."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

    sys.path.insert(0, str(HF_DIR))
    from build_home_healing_previews import _make_procedural_textures
    from export_cad_realcam_usd import (
        _create_uv_box,
        _define_pbr_mat,
        _look_at_R,
        _rot_to_gf_quatf,
        _set_animated_xform,
        bounds,
        build_shared_cad_usdc,
    )
    from flexible_brush_physics import define_animated_usd_tuft_mesh
    from render_physical_study_isaac import (
        KNOWN_SHARED_CAD_MESHES,
        _author_time_sampled_deformable_mesh,
        _normalize_rgb01_seq,
        _npz_get_scalar_float,
        _npz_get_scalar_int,
        _npz_get_vec3,
        _recompute_vertex_normals_batch,
        _to_vt_int_array,
        _to_vt_vec3f_array,
        align_sponge_mesh_above_green_base,
        align_water_mesh_to_bowl_local,
        compute_animated_fk_via_mujoco,
    )

    t_exp0 = time.monotonic()
    shared_usdc = build_shared_cad_usdc(SHARED_USDC)
    stage_dir.mkdir(parents=True, exist_ok=True)
    fan_png, _ = _make_procedural_textures(stage_dir / "textures")

    fk = compute_animated_fk_via_mujoco(npz_path, cad_xml_path)
    z = np.load(npz_path, allow_pickle=False)

    canvas_seq = np.asarray(z["canvas_rgb"], dtype=np.uint8)
    n_frames = len(canvas_seq)
    fps = _npz_get_scalar_int(z, "fps", 20)
    bowl_pos = _npz_get_vec3(z, "bowl_pos", tuple(fk["default_bowl_pos"]))
    sponge_pos = _npz_get_vec3(z, "sponge_pos", tuple(fk["default_sponge_pos"]))
    sponge_yaw_deg = _npz_get_scalar_float(z, "sponge_yaw_deg", float(fk["default_sponge_yaw"]))
    bristle_seq = _normalize_rgb01_seq(z["bristle_rgb"], n_frames)

    tuft_verts = np.asarray(z["tuft_verts"], dtype=np.float32)
    tuft_norms = np.asarray(z["tuft_norms"], dtype=np.float32)
    tuft_faces = np.asarray(z["tuft_faces"], dtype=np.int32).reshape(-1)
    tuft_counts = np.asarray(z["tuft_counts"], dtype=np.int32).reshape(-1)

    water_verts = align_water_mesh_to_bowl_local(np.asarray(z["water_verts"], dtype=np.float32), bowl_pos)
    water_norms = np.asarray(z["water_norms"], dtype=np.float32)
    water_uvs = np.asarray(z["water_uvs"], dtype=np.float32)
    water_faces = np.asarray(z["water_faces"], dtype=np.int32).reshape(-1)
    water_counts = np.asarray(z["water_counts"], dtype=np.int32).reshape(-1)
    water_rgba = np.asarray(z["water_rgba"], dtype=np.uint8)

    sponge_uvs = np.asarray(z["sponge_uvs"], dtype=np.float32)
    sponge_faces = np.asarray(z["sponge_faces"], dtype=np.int32).reshape(-1)
    sponge_counts = np.asarray(z["sponge_counts"], dtype=np.int32).reshape(-1)
    sponge_verts, sponge_norms = align_sponge_mesh_above_green_base(
        np.asarray(z["sponge_verts"], dtype=np.float32),
        np.asarray(z["sponge_norms"], dtype=np.float32),
        sponge_faces, sponge_pos=sponge_pos, sponge_yaw_deg=sponge_yaw_deg,
        green_top_z=0.005, sponge_top_z=0.022,
    )
    sponge_rgb_seq = np.asarray(z["sponge_rgb"], dtype=np.uint8)

    png_fast = [cv2.IMWRITE_PNG_COMPRESSION, 1]
    c_dir = stage_dir / "canvas_frames"
    c_dir.mkdir(parents=True, exist_ok=True)
    canvas_rels: list[str] = []
    last_c = -1
    for f in range(n_frames):
        if last_c < 0 or f == n_frames - 1 or not np.array_equal(canvas_seq[f], canvas_seq[last_c]):
            rel = f"canvas_frames/frame_{f:04d}.png"
            # Upright 4:3 landscape UV alignment (NO flip!)
            cv2.imwrite(str(stage_dir / rel), cv2.cvtColor(np.ascontiguousarray(canvas_seq[f]), cv2.COLOR_RGB2BGR), png_fast)
            last_c = f
        else:
            rel = f"canvas_frames/frame_{last_c:04d}.png"
        canvas_rels.append(rel)

    w_dir = stage_dir / "water_frames"
    w_dir.mkdir(parents=True, exist_ok=True)
    water_rels: list[str] = []
    last_w = -1
    for f in range(n_frames):
        if last_w < 0 or f == n_frames - 1 or not np.array_equal(water_rgba[f], water_rgba[last_w]):
            rel = f"water_frames/water_{f:04d}.png"
            cv2.imwrite(str(stage_dir / rel), cv2.cvtColor(np.ascontiguousarray(water_rgba[f]), cv2.COLOR_RGBA2BGRA), png_fast)
            last_w = f
        else:
            rel = f"water_frames/water_{last_w:04d}.png"
        water_rels.append(rel)

    s_dir = stage_dir / "sponge_frames"
    s_dir.mkdir(parents=True, exist_ok=True)
    sponge_rels: list[str] = []
    last_s = -1
    for f in range(n_frames):
        if last_s < 0 or f == n_frames - 1 or not np.array_equal(sponge_rgb_seq[f], sponge_rgb_seq[last_s]):
            rel = f"sponge_frames/sponge_{f:04d}.png"
            cv2.imwrite(str(stage_dir / rel), cv2.cvtColor(np.ascontiguousarray(sponge_rgb_seq[f]), cv2.COLOR_RGB2BGR), png_fast)
            last_s = f
        else:
            rel = f"sponge_frames/sponge_{last_s:04d}.png"
        sponge_rels.append(rel)

    disp_src = HF_DIR / "display_bamboo_bookmark.png"
    d_bgr = cv2.imread(str(disp_src))
    if d_bgr is not None:
        cv2.imwrite(str(stage_dir / "disp_uv.png"), np.ascontiguousarray(d_bgr[::-1, ::-1]), png_fast)

    milestones = [int(x) for x in z["milestone_frames"]]
    m_names = [str(x) for x in z["milestone_names"]]
    (stage_dir / "milestones.json").write_text(json.dumps({"frames": milestones, "names": m_names}, indent=2), encoding="utf-8")

    out_usdc = stage_dir / "route_a_shenshan_study.usdc"
    if out_usdc.exists():
        out_usdc.unlink()

    stage = Usd.Stage.CreateNew(str(out_usdc))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(n_frames - 1)
    stage.SetTimeCodesPerSecond(fps)
    stage.SetFramesPerSecond(fps)

    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.Scope.Define(stage, "/World/Materials")

    # ---- Rich Walnut Chinese Study PBR Materials (proven museum-grade palette!) ----
    mat_p7 = _define_pbr_mat(stage, "/World/Materials/P7AnodizedBlack", (0.028, 0.030, 0.034), rough=0.34, metal=0.45, clearcoat=0.15)
    mat_g2 = _define_pbr_mat(stage, "/World/Materials/G2AnodizedBlack", (0.022, 0.024, 0.028), rough=0.32, metal=0.48, clearcoat=0.15)
    mat_bolt = _define_pbr_mat(stage, "/World/Materials/StainlessBolt", (0.52, 0.54, 0.58), rough=0.20, metal=0.88)
    mat_bowl = _define_pbr_mat(stage, "/World/Materials/StainlessBowl", (0.62, 0.64, 0.68), rough=0.12, metal=0.92, clearcoat=0.42)
    mat_saucer = _define_pbr_mat(stage, "/World/Materials/SaucerDark", (0.030, 0.031, 0.035), rough=0.52, metal=0.08)
    mat_porcelain = _define_pbr_mat(stage, "/World/Materials/PorcelainWhite", (0.56, 0.56, 0.58), rough=0.20, metal=0.0, clearcoat=0.35)
    mat_green_wood = _define_pbr_mat(stage, "/World/Materials/BrushGreenWood", (0.09, 0.32, 0.04), rough=0.30, metal=0.0, clearcoat=0.38)
    mat_board = _define_pbr_mat(stage, "/World/Materials/BoardBlack", (0.014, 0.015, 0.018), rough=0.94, metal=0.0)
    mat_riser = _define_pbr_mat(stage, "/World/Materials/CalibrationRiserShim", (0.28, 0.16, 0.08), rough=0.48, metal=0.0)
    mat_silk = _define_pbr_mat(stage, "/World/Materials/SilkBrocade", (0.58, 0.52, 0.41), rough=0.82, metal=0.0)
    mat_rosewood = _define_pbr_mat(stage, "/World/Materials/RosewoodPaperweight", (0.068, 0.032, 0.018), rough=0.24, metal=0.0, clearcoat=0.48)
    mat_brass = _define_pbr_mat(stage, "/World/Materials/AntiqueBrassKnob", (0.76, 0.56, 0.18), rough=0.22, metal=0.90)
    mat_sponge_green = _define_pbr_mat(stage, "/World/Materials/SpongeGreenBase", (0.035, 0.160, 0.060), rough=0.94, metal=0.0)

    mat_s600_shroud = _define_pbr_mat(stage, "/World/Materials/S600Shroud", (0.036, 0.038, 0.042), rough=0.38, metal=0.45, clearcoat=0.10)
    mat_s600_pcb = _define_pbr_mat(stage, "/World/Materials/S600PCB", (0.022, 0.026, 0.024), rough=0.62, metal=0.08)
    mat_s600_orange = _define_pbr_mat(stage, "/World/Materials/S600Orange", (0.76, 0.22, 0.02), rough=0.30, metal=0.05, clearcoat=0.25)
    mat_s600_fan = _define_pbr_mat(stage, "/World/Materials/S600FanGrille", (0.45, 0.45, 0.48), rough=0.42, metal=0.35, tex_path=f"./textures/{fan_png.name}", tex_repeat=(1.0, 1.0))
    mat_usb_blue = _define_pbr_mat(stage, "/World/Materials/USB3Blue", (0.03, 0.24, 0.68), rough=0.35, metal=0.05)
    mat_cable_white = _define_pbr_mat(stage, "/World/Materials/CableWhite", (0.58, 0.58, 0.60), rough=0.60, metal=0.0)

    mat_led = UsdShade.Material.Define(stage, "/World/Materials/LEDGreen")
    sh_led = UsdShade.Shader.Define(stage, "/World/Materials/LEDGreen/Shader")
    sh_led.CreateIdAttr("UsdPreviewSurface")
    sh_led.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.08, 0.65, 0.16))
    sh_led.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.12, 2.20, 0.35))
    sh_led.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.15)
    mat_led.CreateSurfaceOutput().ConnectToSource(sh_led.CreateOutput("surface", Sdf.ValueTypeNames.Token))

    mat_hair = UsdShade.Material.Define(stage, "/World/Materials/BrushHairDynamic")
    sh_hair = UsdShade.Shader.Define(stage, "/World/Materials/BrushHairDynamic/Shader")
    sh_hair.CreateIdAttr("UsdPreviewSurface")
    sh_hair.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.28)
    sh_hair.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    sh_hair.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(0.65)
    sh_hair.CreateInput("clearcoatRoughness", Sdf.ValueTypeNames.Float).Set(0.08)
    hair_col_in = sh_hair.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
    hair_col_in.Set(Gf.Vec3f(*[float(x) * 0.68 for x in bristle_seq[0]]))
    for fi, br in enumerate(bristle_seq):
        hair_col_in.Set(Gf.Vec3f(*[float(x) * 0.68 for x in br]), Usd.TimeCode(fi))
    mat_hair.CreateSurfaceOutput().ConnectToSource(sh_hair.CreateOutput("surface", Sdf.ValueTypeNames.Token))

    mat_water_live = UsdShade.Material.Define(stage, "/World/Materials/BowlWaterLiveMat")
    sh_water = UsdShade.Shader.Define(stage, "/World/Materials/BowlWaterLiveMat/Shader")
    sh_water.CreateIdAttr("UsdPreviewSurface")
    sh_water.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.025)
    sh_water.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    sh_water.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.333)
    sh_water.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(1.0)
    sh_water.CreateInput("clearcoatRoughness", Sdf.ValueTypeNames.Float).Set(0.02)
    sh_water.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.92, 0.94, 0.96))
    sh_water.CreateInput("opacityThreshold", Sdf.ValueTypeNames.Float).Set(0.0)
    w_pvr = UsdShade.Shader.Define(stage, "/World/Materials/BowlWaterLiveMat/PrimvarReader")
    w_pvr.CreateIdAttr("UsdPrimvarReader_float2")
    w_pvr.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    w_tx = UsdShade.Shader.Define(stage, "/World/Materials/BowlWaterLiveMat/Tex")
    w_tx.CreateIdAttr("UsdUVTexture")
    w_file_in = w_tx.CreateInput("file", Sdf.ValueTypeNames.Asset)
    w_file_in.Set(Sdf.AssetPath(f"./{water_rels[0]}"))
    for fi, rpath in enumerate(water_rels):
        w_file_in.Set(Sdf.AssetPath(f"./{rpath}"), Usd.TimeCode(fi))
    w_tx.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(w_pvr.CreateOutput("result", Sdf.ValueTypeNames.Float2))
    w_tx.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("clamp")
    w_tx.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("clamp")
    w_tx.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(0.76, 0.76, 0.76, 1.0))
    w_tx.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(0.0, 0.0, 0.0, 0.05))
    sh_water.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(w_tx.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
    sh_water.CreateInput("opacity", Sdf.ValueTypeNames.Float).ConnectToSource(w_tx.CreateOutput("a", Sdf.ValueTypeNames.Float))
    mat_water_live.CreateSurfaceOutput().ConnectToSource(sh_water.CreateOutput("surface", Sdf.ValueTypeNames.Token))

    mat_sponge_live = UsdShade.Material.Define(stage, "/World/Materials/SpongeLiveMat")
    sh_sp = UsdShade.Shader.Define(stage, "/World/Materials/SpongeLiveMat/Shader")
    sh_sp.CreateIdAttr("UsdPreviewSurface")
    sh_sp.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.92)
    sh_sp.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    sp_pvr = UsdShade.Shader.Define(stage, "/World/Materials/SpongeLiveMat/PrimvarReader")
    sp_pvr.CreateIdAttr("UsdPrimvarReader_float2")
    sp_pvr.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    sp_tx = UsdShade.Shader.Define(stage, "/World/Materials/SpongeLiveMat/Tex")
    sp_tx.CreateIdAttr("UsdUVTexture")
    sp_file_in = sp_tx.CreateInput("file", Sdf.ValueTypeNames.Asset)
    sp_file_in.Set(Sdf.AssetPath(f"./{sponge_rels[0]}"))
    for fi, rpath in enumerate(sponge_rels):
        sp_file_in.Set(Sdf.AssetPath(f"./{rpath}"), Usd.TimeCode(fi))
    sp_tx.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(sp_pvr.CreateOutput("result", Sdf.ValueTypeNames.Float2))
    sp_tx.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("clamp")
    sp_tx.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("clamp")
    sp_tx.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(0.72, 0.70, 0.66, 1.0))
    sh_sp.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(sp_tx.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
    mat_sponge_live.CreateSurfaceOutput().ConnectToSource(sh_sp.CreateOutput("surface", Sdf.ValueTypeNames.Token))

    bm_live_mat = UsdShade.Material.Define(stage, "/World/Materials/BookmarkLive")
    bm_sh = UsdShade.Shader.Define(stage, "/World/Materials/BookmarkLive/Shader")
    bm_sh.CreateIdAttr("UsdPreviewSurface")
    bm_sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.92)
    bm_sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    bm_pvr = UsdShade.Shader.Define(stage, "/World/Materials/BookmarkLive/PrimvarReader")
    bm_pvr.CreateIdAttr("UsdPrimvarReader_float2")
    bm_pvr.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    bm_tx = UsdShade.Shader.Define(stage, "/World/Materials/BookmarkLive/Tex")
    bm_tx.CreateIdAttr("UsdUVTexture")
    bm_file_in = bm_tx.CreateInput("file", Sdf.ValueTypeNames.Asset)
    bm_file_in.Set(Sdf.AssetPath(f"./{canvas_rels[0]}"))
    for fi, rpath in enumerate(canvas_rels):
        bm_file_in.Set(Sdf.AssetPath(f"./{rpath}"), Usd.TimeCode(fi))
    bm_tx.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(bm_pvr.CreateOutput("result", Sdf.ValueTypeNames.Float2))
    bm_tx.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("clamp")
    bm_tx.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("clamp")
    bm_tx.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(0.64, 0.62, 0.59, 1.0))
    bm_sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(bm_tx.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
    bm_live_mat.CreateSurfaceOutput().ConnectToSource(bm_sh.CreateOutput("surface", Sdf.ValueTypeNames.Token))

    bm_disp_mat = _define_pbr_mat(
        stage, "/World/Materials/BookmarkDisplay", (0.72, 0.70, 0.67),
        rough=0.88, metal=0.0, tex_path="./disp_uv.png" if (stage_dir / "disp_uv.png").exists() else None,
    )

    # ---- 1. Three Deformable Physics Meshes ----
    try:
        tuft_mesh = define_animated_usd_tuft_mesh(
            stage=stage, prim_path="/World/DeformableBrushTuft",
            vertices_seq=tuft_verts, normals_seq=tuft_norms,
            face_indices_i32=tuft_faces, face_counts_i32=tuft_counts, material=mat_hair,
        )
        tuft_mesh.CreateDoubleSidedAttr(True)
    except Exception:
        _author_time_sampled_deformable_mesh(
            stage=stage, prim_path="/World/DeformableBrushTuft",
            verts_seq=tuft_verts, norms_seq=tuft_norms, faces_flat=tuft_faces,
            counts_flat=tuft_counts, uvs=None, material=mat_hair, double_sided=True,
        )

    bowl_xf = UsdGeom.Xform.Define(stage, "/World/BowlFluid")
    bowl_xf.AddTranslateOp().Set(Gf.Vec3d(float(bowl_pos[0]), float(bowl_pos[1]), float(bowl_pos[2])))
    _author_time_sampled_deformable_mesh(
        stage=stage, prim_path="/World/BowlFluid/WaterSurface",
        verts_seq=water_verts, norms_seq=water_norms, faces_flat=water_faces,
        counts_flat=water_counts, uvs=water_uvs, material=mat_water_live, double_sided=True,
    )

    sp_xf = UsdGeom.Xform.Define(stage, "/World/DeformableSponge")
    sp_xf.AddTranslateOp().Set(Gf.Vec3d(float(sponge_pos[0]), float(sponge_pos[1]), float(sponge_pos[2])))
    sp_xf.AddRotateZOp().Set(float(sponge_yaw_deg))
    _author_time_sampled_deformable_mesh(
        stage=stage, prim_path="/World/DeformableSponge/YellowTop",
        verts_seq=sponge_verts, norms_seq=sponge_norms, faces_flat=sponge_faces,
        counts_flat=sponge_counts, uvs=sponge_uvs, material=mat_sponge_live, double_sided=True,
    )

    # ---- 2. Warm Sculpted Walnut Study Lighting (Proven Gallery Contrast) ----
    key_rgb = (1.00, 0.90, 0.76)
    if HDRI_PATH.exists():
        dome = UsdLux.DomeLight.Define(stage, "/World/StudioHDRI")
        dome.CreateTextureFileAttr(Sdf.AssetPath(str(HDRI_PATH)))
        dome.CreateTextureFormatAttr("latlong")
        dome.CreateIntensityAttr(36.0)
        dome.CreateColorAttr(Gf.Vec3f(*key_rgb))
        dome.AddRotateZOp().Set(125.0)

    aim = (0.30, 0.03, 0.06)
    key = UsdLux.RectLight.Define(stage, "/World/KeySoftbox")
    UsdLux.ShapingAPI.Apply(key.GetPrim()).CreateShapingFocusAttr(2.1)
    key.AddTranslateOp().Set(Gf.Vec3d(1.28, 0.25, 1.38))
    key.AddOrientOp().Set(_rot_to_gf_quatf(_look_at_R((1.28, 0.25, 1.38), aim)))
    key.CreateWidthAttr(0.78)
    key.CreateHeightAttr(0.62)
    key.CreateIntensityAttr(1180.0)
    key.CreateColorAttr(Gf.Vec3f(*key_rgb))

    ovh = UsdLux.RectLight.Define(stage, "/World/OverheadBounce")
    ovh.AddTranslateOp().Set(Gf.Vec3d(0.30, 0.04, 1.90))
    ovh.AddOrientOp().Set(_rot_to_gf_quatf(_look_at_R((0.30, 0.04, 1.90), aim)))
    ovh.CreateWidthAttr(1.30)
    ovh.CreateHeightAttr(1.05)
    ovh.CreateIntensityAttr(185.0)
    ovh.CreateDiffuseAttr(0.75)
    ovh.CreateColorAttr(Gf.Vec3f(0.98, 0.94, 0.88))

    ret = UsdLux.RectLight.Define(stage, "/World/FrontWallReturn")
    ret.AddTranslateOp().Set(Gf.Vec3d(-0.72, -0.78, 1.08))
    ret.AddOrientOp().Set(_rot_to_gf_quatf(_look_at_R((-0.72, -0.78, 1.08), aim)))
    ret.CreateWidthAttr(0.92)
    ret.CreateHeightAttr(0.92)
    ret.CreateIntensityAttr(175.0)
    ret.CreateDiffuseAttr(0.65)
    ret.CreateColorAttr(Gf.Vec3f(1.00, 0.93, 0.84))

    rim_fill = UsdLux.RectLight.Define(stage, "/World/MacroRimFill")
    rim_fill.AddTranslateOp().Set(Gf.Vec3d(0.85, 0.78, 0.88))
    rim_fill.AddOrientOp().Set(_rot_to_gf_quatf(_look_at_R((0.85, 0.78, 0.88), (0.36, -0.10, 0.02))))
    rim_fill.CreateWidthAttr(0.68)
    rim_fill.CreateHeightAttr(0.54)
    rim_fill.CreateIntensityAttr(165.0)
    rim_fill.CreateDiffuseAttr(0.70)
    rim_fill.CreateColorAttr(Gf.Vec3f(1.00, 0.95, 0.88))

    # ---- 3. Four Synchronized Study Cameras (Exact Perfected 《深山藏古寺》 Framing!) ----
    hero_eye = np.array([0.46, -0.74, 0.55], dtype=float)
    hero_R = _look_at_R(hero_eye, (0.28, 0.04, 0.11))
    hcam = UsdGeom.Camera.Define(stage, "/World/HeroCam")
    hcam.AddTranslateOp().Set(Gf.Vec3d(*hero_eye.tolist()))
    hcam.AddOrientOp().Set(_rot_to_gf_quatf(hero_R))
    hcam.CreateFocalLengthAttr(23.5)
    hcam.CreateHorizontalApertureAttr(36.0)
    hcam.CreateVerticalApertureAttr(20.25)
    hcam.CreateFStopAttr(0.0)
    hcam.CreateClippingRangeAttr(Gf.Vec2f(0.02, 50.0))

    macro_eye = np.array([0.625, -0.310, 0.160], dtype=float)
    macro_R = _look_at_R(macro_eye, (0.375, -0.075, 0.015))
    mcam = UsdGeom.Camera.Define(stage, "/World/MacroSideCam")
    mcam.AddTranslateOp().Set(Gf.Vec3d(*macro_eye.tolist()))
    mcam.AddOrientOp().Set(_rot_to_gf_quatf(macro_R))
    mcam.CreateFocalLengthAttr(25.5)
    mcam.CreateHorizontalApertureAttr(36.0)
    mcam.CreateVerticalApertureAttr(20.25)
    mcam.CreateFStopAttr(0.0)
    mcam.CreateClippingRangeAttr(Gf.Vec2f(0.015, 20.0))

    top_eye = np.array([0.340, -0.135, 0.660], dtype=float)
    top_R = _look_at_R(top_eye, (0.340, 0.032, 0.006), up=(0.0, 1.0, 0.0))
    tcam = UsdGeom.Camera.Define(stage, "/World/TopGeminiCam")
    tcam.AddTranslateOp().Set(Gf.Vec3d(*top_eye.tolist()))
    tcam.AddOrientOp().Set(_rot_to_gf_quatf(top_R))
    tcam.CreateFocalLengthAttr(43.5)
    tcam.CreateHorizontalApertureAttr(36.0)
    tcam.CreateVerticalApertureAttr(20.25)
    tcam.CreateFStopAttr(0.0)
    tcam.CreateClippingRangeAttr(Gf.Vec2f(0.015, 20.0))

    wcam = UsdGeom.Camera.Define(stage, "/World/WristCam")
    _set_animated_xform(wcam, [np.array(p) for p in fk["wrist_pos"]], [np.array(r) for r in fk["wrist_rot"]])
    wcam.CreateFocalLengthAttr(18.0)
    wcam.CreateHorizontalApertureAttr(24.0)
    wcam.CreateVerticalApertureAttr(13.5)
    wcam.CreateFStopAttr(0.0)
    wcam.CreateClippingRangeAttr(Gf.Vec2f(0.015, 20.0))

    # ---- 4. Official Wrist RealSense D455 Sensor ----
    if RSD455_USD.exists():
        w_r0 = np.array(fk["wrist_rot"][0])
        f_r0 = np.array(fk["flange_rot"][0])
        f_p0 = np.array(fk["flange_pos"][0])
        w_p0 = np.array(fk["wrist_raw_pos"][0])
        sensor_axes_0 = np.column_stack((-w_r0[:, 2], -w_r0[:, 0], w_r0[:, 1]))
        mount_local_p = f_r0.T @ (w_p0 - f_p0)
        mount_local_R = f_r0.T @ sensor_axes_0
        rs_h = UsdGeom.Xform.Define(stage, "/World/WristRealSense")
        _set_animated_xform(rs_h, [np.array(p) for p in fk["flange_pos"]], [np.array(r) for r in fk["flange_rot"]])
        rs_m = UsdGeom.Xform.Define(stage, "/World/WristRealSense/SensorPose")
        rs_m.AddTranslateOp().Set(Gf.Vec3d(*mount_local_p.tolist()))
        rs_m.AddOrientOp().Set(_rot_to_gf_quatf(mount_local_R))
        rs_ref = UsdGeom.Xform.Define(stage, "/World/WristRealSense/SensorPose/D455")
        rs_ref.GetPrim().GetReferences().AddReference(str(RSD455_USD))
        stage.OverridePrim("/World/WristRealSense/SensorPose/D455/RSD455").CreateAttribute(
            "physics:rigidBodyEnabled", Sdf.ValueTypeNames.Bool
        ).Set(False)

    # ---- 5. Emit All Non-Skipped Rigid CAD & Workstation Geoms ----
    ink_mats: dict[int, Any] = {}
    extra_meshes: dict[str, dict[str, Any]] = fk.get("extra_meshes", {})

    for g, gname, gtype, gsize, grgba, mname, mat_name in fk["geoms_meta"]:
        if gname.startswith("gantry_"):
            continue
        safe = f"G_{g}_{''.join(c if c.isalnum() else '_' for c in gname)}"
        ppath = f"/World/{safe}"
        pos_s = [np.array(p) for p in fk["g_pos"][str(g)]]
        rot_s = [np.array(r) for r in fk["g_rot"][str(g)]]

        if mat_name == "live_bookmark_mat" or gname == "bookmark_core":
            bmat = bm_live_mat
        elif gname == "board_riser_shim":
            bmat = mat_riser
        elif gname == "bookmark_kraft" or mat_name == "kraft_border":
            bmat = mat_silk
        elif gname in ("paperweight_top", "paperweight_bot"):
            bmat = mat_rosewood
        elif gname in ("paperweight_top_knob", "paperweight_bot_knob"):
            bmat = mat_brass
        elif mat_name == "display_bookmark_mat":
            bmat = bm_disp_mat
        elif gname == "sponge_green_base" or "sponge_green" in mat_name or "sponge_green" in gname:
            bmat = mat_sponge_green
        elif mat_name == "p7_anodized_black":
            bmat = mat_p7
        elif mat_name == "g2_anodized_black":
            bmat = mat_g2
        elif mat_name == "stainless_bowl" or gname.startswith(("basin_wall", "basin_rim", "basin_bottom", "basin_flange", "basin_skirt", "basin_liner", "basin_cove", "basin_inner", "bowl_")):
            bmat = mat_bowl
        elif mat_name == "saucer_dark" or gname in ("basin_saucer", "basin_rubber_ring"):
            bmat = mat_saucer
        elif mat_name == "porcelain_white":
            bmat = mat_porcelain
        elif mat_name in ("stainless_bolt", "brush_ferrule"):
            bmat = mat_bolt
        elif mat_name == "brush_green_wood":
            bmat = mat_green_wood
        elif mat_name == "brush_hair":
            bmat = mat_hair
        elif mat_name == "board_black":
            bmat = mat_board
        elif mat_name == "sponge_yellow":
            bmat = mat_sponge_live
        elif mat_name == "s600_shroud_black":
            bmat = mat_s600_shroud
        elif mat_name == "s600_pcb_black":
            bmat = mat_s600_pcb
        elif mat_name == "s600_orange_accent":
            bmat = mat_s600_orange
        elif mat_name == "s600_fan_grille":
            bmat = mat_s600_fan
        elif mat_name == "usb3_blue":
            bmat = mat_usb_blue
        elif mat_name == "led_green":
            bmat = mat_led
        elif mat_name == "cable_white":
            bmat = mat_cable_white
        elif gname.startswith("pal_ink_"):
            rgb_lin = tuple(float(grgba[i]) * 0.65 for i in range(3))
            ink_mats[g] = _define_pbr_mat(stage, f"/World/Materials/Ink_{g}", rgb_lin, rough=0.04, metal=0.0, clearcoat=0.95)
            bmat = ink_mats[g]
        else:
            bmat = mat_board

        if gtype == 7:
            xf = UsdGeom.Xform.Define(stage, ppath)
            _set_animated_xform(xf, pos_s, rot_s)
            if mname in KNOWN_SHARED_CAD_MESHES:
                rp = stage.DefinePrim(f"{ppath}/Mesh")
                rp.GetReferences().AddReference(str(shared_usdc), f"/CADLibrary/{mname}")
            elif mname in extra_meshes:
                em = extra_meshes[mname]
                em_v = np.asarray(em["verts"], dtype=np.float32)
                em_f = np.asarray(em["faces"], dtype=np.int32).reshape(-1)
                em_n = _recompute_vertex_normals_batch(em_v[None, :, :], em_f)[0]
                cm = UsdGeom.Mesh.Define(stage, f"{ppath}/Mesh")
                cm.CreatePointsAttr(_to_vt_vec3f_array(em_v))
                cm.CreateNormalsAttr(_to_vt_vec3f_array(em_n))
                cm.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
                cm.CreateFaceVertexIndicesAttr(_to_vt_int_array(em_f))
                cm.CreateFaceVertexCountsAttr(_to_vt_int_array(np.full(len(em_f) // 3, 3, dtype=np.int32)))
                cm.CreateDoubleSidedAttr(True)
                cm.CreateSubdivisionSchemeAttr("none")
            UsdShade.MaterialBindingAPI.Apply(xf.GetPrim()).Bind(bmat, UsdShade.Tokens.strongerThanDescendants)
        elif gtype == 6:
            mesh = _create_uv_box(stage, ppath, float(gsize[0]), float(gsize[1]), float(gsize[2]))
            _set_animated_xform(mesh, pos_s, rot_s)
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(bmat)
        elif gtype == 5:
            if gname in ("s600_fan_recess", "s600_orange_ring"):
                rad = float(gsize[0])
                mesh = UsdGeom.Mesh.Define(stage, ppath)
                n_seg = 72
                pts = [Gf.Vec3f(0.0, 0.0, float(gsize[1]))]
                uvs = [Gf.Vec2f(0.5, 0.5)]
                for k in range(n_seg):
                    a = 2.0 * math.pi * k / n_seg
                    pts.append(Gf.Vec3f(rad * math.cos(a), rad * math.sin(a), float(gsize[1])))
                    uvs.append(Gf.Vec2f(0.5 + 0.48 * math.cos(a), 0.5 + 0.48 * math.sin(a)))
                fvi: list[int] = []
                for k in range(n_seg):
                    fvi.extend([0, 1 + k, 1 + (k + 1) % n_seg])
                mesh.CreatePointsAttr(pts)
                mesh.CreateFaceVertexIndicesAttr(fvi)
                mesh.CreateFaceVertexCountsAttr([3] * n_seg)
                pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
                pv.Set(uvs)
                mesh.CreateDoubleSidedAttr(True)
                mesh.CreateSubdivisionSchemeAttr("none")
                _set_animated_xform(mesh, pos_s, rot_s)
                UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(bmat)
            else:
                cyl = UsdGeom.Cylinder.Define(stage, ppath)
                cyl.CreateRadiusAttr(float(gsize[0]))
                cyl.CreateHeightAttr(float(2.0 * gsize[1]))
                cyl.CreateAxisAttr("Z")
                _set_animated_xform(cyl, pos_s, rot_s)
                UsdShade.MaterialBindingAPI.Apply(cyl.GetPrim()).Bind(bmat)
        elif gtype == 4:
            sph = UsdGeom.Sphere.Define(stage, ppath)
            sph.CreateRadiusAttr(1.0)
            _set_animated_xform(sph, pos_s, rot_s)
            sph.AddScaleOp().Set(Gf.Vec3f(float(gsize[0]), float(gsize[1]), float(gsize[2])))
            UsdShade.MaterialBindingAPI.Apply(sph.GetPrim()).Bind(bmat)
        elif gtype == 3:
            cap = UsdGeom.Capsule.Define(stage, ppath)
            cap.CreateRadiusAttr(float(gsize[0]))
            cap.CreateHeightAttr(float(2.0 * gsize[1]))
            cap.CreateAxisAttr("Z")
            _set_animated_xform(cap, pos_s, rot_s)
            UsdShade.MaterialBindingAPI.Apply(cap.GetPrim()).Bind(bmat)
        elif gtype == 2:
            sph = UsdGeom.Sphere.Define(stage, ppath)
            sph.CreateRadiusAttr(float(gsize[0]))
            _set_animated_xform(sph, pos_s, rot_s)
            UsdShade.MaterialBindingAPI.Apply(sph.GetPrim()).Bind(bmat)

    # ---- 6. Compose Walnut Carved Chinese Study Room (`yaw=+102 deg`) + Carved Walnut Desk ----
    ax, ay, yaw = 2.60, 5.25, 102.0
    if STUDY_ROOM_USD.exists():
        placement = UsdGeom.Xform.Define(stage, "/World/Architecture")
        interior = stage.DefinePrim("/World/Architecture/Interior")
        interior.GetReferences().AddReference(str(STUDY_ROOM_USD))
        for ch in list(interior.GetChildren()):
            if ch.GetName() in (
                "model_TeaTable", "model_TeaTableChair", "model_TeaTableChair_01",
                "model_TeaTableChair01", "model_potted_plant_04",
            ):
                ch.SetActive(False)
        ang = math.radians(yaw)
        placement.AddTranslateOp().Set(
            Gf.Vec3d(
                0.24 - (math.cos(ang) * ax - math.sin(ang) * ay),
                0.01 - (math.sin(ang) * ax + math.cos(ang) * ay),
                -0.78,
            )
        )
        placement.AddRotateZOp().Set(yaw)

    if ARTVIP_WALNUT.exists():
        wb = UsdGeom.Xform.Define(stage, "/World/Workbench")
        wb_model = stage.DefinePrim("/World/Workbench/Model")
        wb_model.GetReferences().AddReference(str(ARTVIP_WALNUT))
        ts = stage.GetPrimAtPath("/World/Workbench/Model/E_Teatable_29")
        if ts.IsValid():
            ts.SetActive(False)
        raw = bounds(wb_model)
        sx = 0.88 / float(raw.GetMax()[0] - raw.GetMin()[0])
        sy = 0.94 / float(raw.GetMax()[1] - raw.GetMin()[1])
        sz = 0.78 / float(raw.GetMax()[2] - raw.GetMin()[2])
        cx = 0.5 * float(raw.GetMin()[0] + raw.GetMax()[0])
        cy = 0.5 * float(raw.GetMin()[1] + raw.GetMax()[1])
        wb.AddTranslateOp().Set(Gf.Vec3d(0.25 - cx * sx, 0.01 - cy * sy, -float(raw.GetMax()[2]) * sz))
        wb.AddScaleOp().Set(Gf.Vec3f(sx, sy, sz))

    stage.GetRootLayer().Save()
    print(f"[Route-A Study USD] Exported {out_usdc} in {time.monotonic() - t_exp0:.1f}s ({n_frames} frames @ {fps} FPS)", flush=True)
    return out_usdc


def render_route_a_study(
    usdc_path: Path,
    npz_path: Path,
    report_path: Path,
    out_dir: Path,
    video_spp: int = 12,
    still_spp: int = 64,
    stills_only: bool = False,
    preview_frame: int | None = None,
) -> None:
    """Render Route-A milestone stills + 4-cam RTX videos + Synchronized 1080p Force-VLA HUD Showcase."""
    sys.path.insert(0, str(HF_DIR))
    from render_physical_study_isaac import compose_studio_quad_1080p, encode_bt709_mp4

    if PIPER_SRC.exists():
        sys.path.insert(0, str(PIPER_SRC))
        from shutter import expose
        from steady_lighting import steady_lighting
    else:
        def steady_lighting(seq: Any) -> Any:
            return seq

        def expose(seq: Any, _fps: int) -> Any:
            return seq

    from isaacsim import SimulationApp

    app = SimulationApp(
        {
            "headless": True,
            "width": 1280,
            "height": 720,
            "renderer": "PathTracing",
            "samples_per_pixel_per_frame": video_spp,
            "active_gpu": 0,
            "multi_gpu": False,
            "max_bounces": 6,
            "denoiser": True,
            "sync_loads": True,
        }
    )

    import carb
    import omni.replicator.core as rep
    import omni.timeline
    import omni.usd
    from pxr import UsdLux, UsdPhysics

    settings = carb.settings.get_settings()
    settings.set("/rtx-transient/resourcemanager/texturestreaming/async", False)
    settings.set("/rtx/rendermode", "PathTracing")
    settings.set("/rtx/pathtracing/maxBounces", 6)
    settings.set("/rtx/pathtracing/maxSpecularAndTransmissionBounces", 6)
    settings.set("/rtx/pathtracing/optixDenoiser/enabled", True)
    settings.set("/rtx/pathtracing/optixDenoiser/temporalMode/enabled", False)
    settings.set("/rtx/pathtracing/fireflyFilter/enabled", True)
    settings.set("/rtx/pathtracing/fireflyFilter/maxUnexposedIntensityPerSample", 8.0)
    settings.set("/rtx/pathtracing/fireflyFilter/maxUnexposedIntensityPerSampleDiffuse", 6.0)
    settings.set("/rtx/post/dlss/execMode", 2)
    settings.set("/rtx/post/motionblur/enabled", False)
    settings.set("/rtx/post/tonemap/op", 4)
    settings.set("/rtx/post/tonemap/whitepoint", 6500.0)
    settings.set("/rtx/post/histogram/enabled", False)
    settings.set("/app/viewport/grid/enabled", False)
    settings.set("/rtx/post/tonemap/filmIso", 920.0)

    usd_ctx = omni.usd.get_context()
    timeline = omni.timeline.get_timeline_interface()
    rep.orchestrator.set_capture_on_play(False)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    usd_ctx.open_stage(str(usdc_path))
    stage = usd_ctx.get_stage()
    timeline.pause()
    settings.set("/rtx/pathtracing/clampSpp", max(128, int(still_spp)))

    fps = int(round(stage.GetTimeCodesPerSecond() or 20))
    end_tc = int(round(stage.GetEndTimeCode()))
    num_frames = end_tc + 1

    m_loaded = json.loads((usdc_path.parent / "milestones.json").read_text(encoding="utf-8"))
    milestones = [int(x) for x in m_loaded["frames"]]
    m_names = [str(x) for x in m_loaded["names"]]

    from pxr import Gf

    # Bright, luminous daytime Chinese scholar's study lighting (clean shadow detail on matte-black arm & bookshelves,
    # vibrant walnut grain, crisp Xuan-paper contrast without blowing out highlights).
    studio_light_overrides = {
        "/World/StudioHDRI": (95.0, (1.00, 0.96, 0.91)),
        "/World/KeySoftbox": (1590.0, (1.00, 0.95, 0.88)),
        "/World/OverheadBounce": (405.0, (1.00, 0.97, 0.93)),
        "/World/FrontWallReturn": (460.0, (1.00, 0.96, 0.91)),
        "/World/MacroRimFill": (305.0, (1.00, 0.97, 0.92)),
    }
    for prim in stage.Traverse():
        pstr = str(prim.GetPath())
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            attr_rb = prim.GetAttribute("physics:rigidBodyEnabled")
            if attr_rb:
                attr_rb.Set(False)
        if pstr in studio_light_overrides:
            new_i, new_col = studio_light_overrides[pstr]
            attr_i = prim.GetAttribute("inputs:intensity")
            if attr_i:
                attr_i.Set(float(new_i))
            attr_c = prim.GetAttribute("inputs:color")
            if attr_c:
                attr_c.Set(Gf.Vec3f(*new_col))
            continue
        if prim.HasAPI(UsdLux.LightAPI) or prim.GetTypeName().endswith("Light"):
            attr = prim.GetAttribute("inputs:intensity")
            if attr and attr.Get() is not None:
                attr.Set(float(attr.Get()) * 0.60)

    for _ in range(12):
        app.update()

    rp_hero = rep.create.render_product("/World/HeroCam", (1280, 720), name="RouteAHero")
    rp_macro = rep.create.render_product("/World/MacroSideCam", (960, 540), name="RouteAMacro")
    rp_top = rep.create.render_product("/World/TopGeminiCam", (960, 540), name="RouteATop")
    rp_wrist = rep.create.render_product("/World/WristCam", (960, 540), name="RouteAWrist")

    ann_hero = rep.AnnotatorRegistry.get_annotator("rgb")
    ann_macro = rep.AnnotatorRegistry.get_annotator("rgb")
    ann_top = rep.AnnotatorRegistry.get_annotator("rgb")
    ann_wrist = rep.AnnotatorRegistry.get_annotator("rgb")
    ann_hero.attach([rp_hero])
    ann_macro.attach([rp_macro])
    ann_top.attach([rp_top])
    ann_wrist.attach([rp_wrist])

    settings.set("/rtx/pathtracing/spp", 1)
    settings.set("/rtx/pathtracing/totalSpp", 1)
    timeline.set_current_time(end_tc / fps)
    timeline.commit()
    for _ in range(12):
        rep.orchestrator.step(rt_subframes=2, delta_time=0.0, wait_for_render=True)

    # 0. Optional single-frame lighting preview (fast QA before full 413-frame render)
    if preview_frame is not None:
        pf = int(np.clip(int(preview_frame), 0, end_tc))
        settings.set("/rtx/pathtracing/spp", max(16, int(still_spp)))
        settings.set("/rtx/pathtracing/totalSpp", max(16, int(still_spp)))
        timeline.set_current_time(pf / fps)
        timeline.commit()
        rep.orchestrator.step(rt_subframes=2, delta_time=0.0, wait_for_render=True)
        h_arr = np.asarray(ann_hero.get_data())[:, :, :3].copy()
        m_arr = np.asarray(ann_macro.get_data())[:, :, :3].copy()
        t_arr = np.asarray(ann_top.get_data())[:, :, :3].copy()
        w_arr = np.asarray(ann_wrist.get_data())[:, :, :3].copy()
        quad_arr = compose_studio_quad_1080p(h_arr, m_arr, t_arr, w_arr)
        prev_path = out_dir / f"preview_bright_frame_{pf:04d}_quad.png"
        Image.fromarray(quad_arr).save(prev_path)
        luma = 0.2126 * h_arr[:, :, 0] + 0.7152 * h_arr[:, :, 1] + 0.0722 * h_arr[:, :, 2]
        t_luma = 0.2126 * t_arr[:, :, 0] + 0.7152 * t_arr[:, :, 1] + 0.0722 * t_arr[:, :, 2]
        print(
            f"[PREVIEW] {prev_path} | Hero mean={luma.mean():.1f} p50={np.percentile(luma,50):.1f} p98={np.percentile(luma,98):.1f} | "
            f"Top mean={t_luma.mean():.1f} p98={np.percentile(t_luma,98):.1f} (t={time.monotonic()-t0:.1f}s)",
            flush=True,
        )
        ann_hero.detach(); ann_macro.detach(); ann_top.detach(); ann_wrist.detach()
        rp_hero.destroy(); rp_macro.destroy(); rp_top.destroy(); rp_wrist.destroy()
        app.close()
        return

    # 1. Milestone Stills
    if still_spp > 0:
        settings.set("/rtx/pathtracing/spp", still_spp)
        settings.set("/rtx/pathtracing/totalSpp", still_spp)
        for m_idx, mf in enumerate(milestones):
            mf_c = int(np.clip(int(mf), 0, end_tc))
            timeline.set_current_time(mf_c / fps)
            timeline.commit()
            rep.orchestrator.step(rt_subframes=2, delta_time=0.0, wait_for_render=True)

            h_pil = Image.fromarray(np.asarray(ann_hero.get_data())[:, :, :3].copy()).filter(ImageFilter.GaussianBlur(0.32))
            m_pil = Image.fromarray(np.asarray(ann_macro.get_data())[:, :, :3].copy()).filter(ImageFilter.GaussianBlur(0.28))
            t_pil = Image.fromarray(np.asarray(ann_top.get_data())[:, :, :3].copy()).filter(ImageFilter.GaussianBlur(0.28))
            w_pil = Image.fromarray(np.asarray(ann_wrist.get_data())[:, :, :3].copy()).filter(ImageFilter.GaussianBlur(0.28))

            tag = m_names[m_idx]
            h_pil.save(out_dir / f"isaac_route_a_{tag}_main.png")
            quad_arr = compose_studio_quad_1080p(np.asarray(h_pil), np.asarray(m_pil), np.asarray(t_pil), np.asarray(w_pil))
            Image.fromarray(quad_arr).save(out_dir / f"isaac_route_a_{tag}_studio_quad.png")
            print(f"[MILESTONE STILL] {tag} (frame {mf_c}) saved ({time.monotonic() - t0:.1f}s)", flush=True)

    # 2. Full Synchronized RTX Videos + Route-A Force Telemetry HUD Showcase
    if not stills_only:
        z_tel = np.load(npz_path, allow_pickle=False)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        canvas_seq = np.asarray(z_tel["canvas_rgb"], dtype=np.uint8)
        stage_id_seq = np.asarray(z_tel["stage_id"], dtype=np.int32)
        stroke_idx_seq = np.asarray(z_tel["stroke_indices"], dtype=np.int32)
        fz_meas_seq = np.asarray(z_tel["fz_meas"], dtype=np.float32)
        fz_tgt_seq = np.asarray(z_tel["fz_target"], dtype=np.float32)
        dz_adm_seq = np.asarray(z_tel["dz_adm_mm"], dtype=np.float32)
        warp_seq = np.asarray(z_tel["warp_mm"], dtype=np.float32)
        over_press_seq = np.asarray(z_tel["over_press_total"], dtype=np.int32)

        t_vid = time.monotonic()
        settings.set("/rtx/pathtracing/spp", video_spp)
        settings.set("/rtx/pathtracing/totalSpp", video_spp)

        hero_seq: list[np.ndarray] = []
        macro_seq: list[np.ndarray] = []
        top_seq: list[np.ndarray] = []
        wrist_seq: list[np.ndarray] = []

        for f in range(num_frames):
            timeline.set_current_time(f / fps)
            timeline.commit()
            rep.orchestrator.step(rt_subframes=2, delta_time=0.0, wait_for_render=True)
            hero_seq.append(np.asarray(ann_hero.get_data())[:, :, :3].copy())
            macro_seq.append(np.asarray(ann_macro.get_data())[:, :, :3].copy())
            top_seq.append(np.asarray(ann_top.get_data())[:, :, :3].copy())
            wrist_seq.append(np.asarray(ann_wrist.get_data())[:, :, :3].copy())
            if (f + 1) % 40 == 0 or f == num_frames - 1:
                print(f"  [ROUTE-A ISAAC 4-CAM] {f + 1}/{num_frames} ({time.monotonic() - t_vid:.1f}s)", flush=True)

        print("[POST] Running steady_lighting + 180-deg shutter.expose across 4 cameras...", flush=True)
        h_post = list(expose(steady_lighting(hero_seq), fps))
        del hero_seq
        m_post = list(expose(steady_lighting(macro_seq), fps))
        del macro_seq
        t_post = list(expose(steady_lighting(top_seq), fps))
        del top_seq
        w_post = list(expose(steady_lighting(wrist_seq), fps))
        del wrist_seq

        encode_bt709_mp4(h_post, out_dir / "isaac_route_a_shenshan_main.mp4", 1280, 720, fps)

        def _gen_quad():
            for hi, mi, ti, wi in zip(h_post, m_post, t_post, w_post):
                yield compose_studio_quad_1080p(hi, mi, ti, wi)

        encode_bt709_mp4(_gen_quad(), out_dir / "isaac_route_a_shenshan_quad_4cam.mp4", 1920, 1080, fps)

        def _gen_hud():
            for fi, (hi, mi, ti) in enumerate(zip(h_post, m_post, t_post)):
                yield compose_route_a_hud_1080p(
                    hi, mi, ti, canvas_seq[fi], fi, num_frames, fps,
                    stage_id_seq, stroke_idx_seq, fz_meas_seq, fz_tgt_seq,
                    dz_adm_seq, warp_seq, over_press_seq, report,
                )

        encode_bt709_mp4(_gen_hud(), out_dir / "isaac_route_a_shenshan_telemetry_showcase.mp4", 1920, 1080, fps)
        print(
            f"[ROUTE-A ISAAC VIDEO DONE] Saved _main.mp4 + _quad_4cam.mp4 + _telemetry_showcase.mp4 "
            f"({num_frames} frames @ {fps}fps = {num_frames/fps:.1f}s) in {time.monotonic() - t0:.1f}s!",
            flush=True,
        )

    ann_hero.detach()
    ann_macro.detach()
    ann_top.detach()
    ann_wrist.detach()
    rp_hero.destroy()
    rp_macro.destroy()
    rp_top.destroy()
    rp_wrist.destroy()
    app.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Export & render Route-A Force-VLA 《深山藏古寺》 in Isaac Sim 5.1.")
    ap.add_argument("--export-only", action="store_true")
    ap.add_argument("--render-only", action="store_true")
    ap.add_argument("--stills-only", action="store_true")
    ap.add_argument("--npz", type=Path, default=DEFAULT_NPZ)
    ap.add_argument("--xml", type=Path, default=DEFAULT_XML)
    ap.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    ap.add_argument("--stage-dir", type=Path, default=DEFAULT_STAGE_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--video-spp", type=int, default=12)
    ap.add_argument("--still-spp", type=int, default=64)
    ap.add_argument("--preview-frame", type=int, default=None)
    args = ap.parse_args()

    usdc_path = args.stage_dir / "route_a_shenshan_study.usdc"
    if args.export_only:
        export_route_a_usdc(stage_dir=args.stage_dir, npz_path=args.npz, cad_xml_path=args.xml)
        return
    if args.render_only:
        render_route_a_study(
            usdc_path=usdc_path, npz_path=args.npz, report_path=args.report, out_dir=args.out_dir,
            video_spp=args.video_spp, still_spp=args.still_spp, stills_only=args.stills_only,
            preview_frame=args.preview_frame,
        )
        return

    export_env = dict(os.environ)
    export_env["CUDA_VISIBLE_DEVICES"] = "-1"
    subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--export-only",
         "--npz", str(args.npz), "--xml", str(args.xml), "--stage-dir", str(args.stage_dir)],
        env=export_env, check=True,
    )
    render_route_a_study(
        usdc_path=usdc_path, npz_path=args.npz, report_path=args.report, out_dir=args.out_dir,
        video_spp=args.video_spp, still_spp=args.still_spp, stills_only=args.stills_only,
    )


if __name__ == "__main__":
    main()
