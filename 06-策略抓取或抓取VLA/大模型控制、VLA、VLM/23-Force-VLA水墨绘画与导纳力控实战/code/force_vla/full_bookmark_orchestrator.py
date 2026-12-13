"""3-Layer Full-Bookmark Force-VLA Orchestrator (Single Continuous 500 Hz MuJoCo Rollout).

Architecture:
  Layer 1 (Task Planner) : llm_bookmark_planner.py -> ordered language-conditioned subtasks
  Layer 2 (Subtask Policy): --mode expert_force (calibrated Z-plane + expert + 500 Hz admittance)
                            OR --mode pi05_server (queries pi05_force_policy_server.py with
                            14-D [joints(7), wrench(6), contact(1)] + top/wrist RGB + prompt
                            -> [q_target(7), fz_target(1)])
  Layer 3 (Force Control) : z_plane_calibration.py (3-point F/T touch-off Z-plane fit)
                            + 500 Hz Hybrid Z-Admittance inner loop (PaintingVLAForceEnv)

Executes the entire bookmark workflow WITHOUT resetting the painted canvas between stages:
  z_calibrate -> skill_b1_align -> skill_b2_dip (scarlet) -> skill_a2_sun
  -> wash_and_blot -> skill_b2_dip (sepia) -> skill_a1_bamboo

Outputs:
  - Per-stage metrics report: reports/full_bookmark_orchestrator_report.json
  - Z-plane calibration JSON: reports/z_plane_calibration.json
  - Multi-panel HUD demo MP4: reports/full_bookmark_3layer_demo.mp4
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

_CODE_ROOT = Path(__file__).resolve().parent.parent
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))
import _paths  # noqa: E402
FORCE_ROOT = _paths.out_root("force_vla")

from llm_bookmark_planner import DEFAULT_THEME, generate_bookmark_plan
from painting_vla_force_env import PaintingVLAForceEnv, TASKS, press_to_target_fz
from z_plane_calibration import ZPlaneCalibration, run_ft_z_plane_calibration


def _encode_rgb_b64_jpeg(img_rgb: np.ndarray, quality: int = 88) -> str:
    buf = io.BytesIO()
    Image.fromarray(img_rgb).save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class Pi05ForceServerClient:
    """HTTP+JSON client for pi05_force_policy_server.py (14-D state -> 8-D [q_target(7), fz_target(1)])."""

    def __init__(self, server_url: str, timeout_s: float = 15.0):
        self.base_url = server_url.rstrip("/")
        self.timeout_s = float(timeout_s)

    def _req(self, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        if payload is None:
            req = urllib.request.Request(url, method="GET")
        else:
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def health(self) -> dict[str, Any]:
        return self._req("/health")

    def reset(self) -> dict[str, Any]:
        return self._req("/reset", {})

    def infer(self, obs: dict[str, Any], prompt: str) -> tuple[np.ndarray, float, float]:
        payload = {
            "top_b64": _encode_rgb_b64_jpeg(obs["observation.images.top"]),
            "wrist_b64": _encode_rgb_b64_jpeg(obs["observation.images.wrist"]),
            "state": obs["observation.state"].tolist(),
            "prompt": str(prompt),
        }
        out = self._req("/infer", payload)
        if not out.get("ok", False):
            raise RuntimeError(f"pi05 server error: {out}")
        q_target = np.asarray(out["q_target"], dtype=float)
        fz_target = float(out["fz_target"])
        server_ms = float(out.get("server_ms", 0.0))
        return q_target, fz_target, server_ms


class VideoHUDWriter:
    """Renders crisp 1280x720 4-panel HUD frames directly into ffmpeg libx264 MP4."""

    W = 1280
    H = 720
    HEADER_H = 44
    CAM_W = 440
    CAM_H = 338
    CANVAS_W = 216
    HUD_W = 624

    def __init__(self, out_path: Path, fps: int = 15, theme: str = DEFAULT_THEME, mode: str = "expert_force"):
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = int(fps)
        self.theme = theme
        self.mode = mode
        self.frames_written = 0
        self.fz_hist: list[float] = []
        self.fz_tgt_hist: list[float] = []
        self.dz_hist: list[float] = []
        self.proc = subprocess.Popen(
            [
                "ffmpeg",
                "-y",
                "-loglevel", "error",
                "-f", "rawvideo",
                "-vcodec", "rawvideo",
                "-pix_fmt", "rgb24",
                "-s", f"{self.W}x{self.H}",
                "-r", str(self.fps),
                "-i", "-",
                "-c:v", "libx264",
                "-preset", "fast",
                "-crf", "20",
                "-pix_fmt", "yuv420p",
                str(self.out_path),
            ],
            stdin=subprocess.PIPE,
        )

    def _draw_waveform(
        self,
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
        cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), (28, 32, 42), -1)
        cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), (70, 80, 100), 1)
        cv2.putText(img, title, (x0 + 8, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 230, 245), 1, cv2.LINE_AA)

        px0, py0 = x0 + 44, y0 + 26
        pw, ph = w - 54, h - 38
        cv2.rectangle(img, (px0, py0), (px0 + pw, py0 + ph), (18, 22, 30), -1)

        def _map_y(val: float) -> int:
            t = (val - y_min) / max(1e-6, (y_max - y_min))
            t = max(0.0, min(1.0, t))
            return int(py0 + ph - t * ph)

        for g in np.linspace(y_min, y_max, 4):
            gy = _map_y(float(g))
            cv2.line(img, (px0, gy), (px0 + pw, gy), (42, 48, 60), 1)
            cv2.putText(img, f"{g:.1f}", (x0 + 4, gy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (150, 160, 180), 1, cv2.LINE_AA)

        if ref_line is not None:
            rv, rc, rlabel = ref_line
            ry = _map_y(rv)
            for xx in range(px0, px0 + pw, 10):
                cv2.line(img, (xx, ry), (min(px0 + pw, xx + 5), ry), rc, 1)
            cv2.putText(img, rlabel, (px0 + pw - 115, ry - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, rc, 1, cv2.LINE_AA)

        win = 180
        lx = x0 + w - 10
        for vals, col, lbl in reversed(series):
            lx -= 115
            cv2.putText(img, lbl, (lx, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)
            if len(vals) < 2:
                continue
            sub = vals[-win:]
            pts = []
            for i, v in enumerate(sub):
                xx = int(px0 + (i / max(1, win - 1)) * pw)
                yy = _map_y(float(v))
                pts.append((xx, yy))
            cv2.polylines(img, [np.array(pts, dtype=np.int32)], False, col, 2, cv2.LINE_AA)

    def write_frame(
        self,
        env: PaintingVLAForceEnv,
        plan_subtasks: list[dict[str, Any]],
        active_idx: int,
        stage_status: list[str],
        calib: ZPlaneCalibration | None,
        info: dict[str, Any],
        perturbation: dict[str, float],
        phase_note: str = "",
    ) -> None:
        hero, wrist = env.render_hi_res(width=self.CAM_W, height=self.CAM_H)
        fz = float(info["wrench"][2])
        fz_tgt = float(info.get("fz_target", 0.0))
        dz_mm = float(info.get("dz_adm_mm", 0.0))
        self.fz_hist.append(fz)
        self.fz_tgt_hist.append(fz_tgt)
        self.dz_hist.append(dz_mm)

        frame = np.full((self.H, self.W, 3), 18, dtype=np.uint8)

        # Header bar
        cv2.rectangle(frame, (0, 0), (self.W, self.HEADER_H), (26, 34, 48), -1)
        hdr = (
            f"3-Layer Force-VLA Bookmark Rollout | Mode: {self.mode} | "
            f"Perturb: dx={perturbation.get('dx_bm_mm',0):+.1f}mm dy={perturbation.get('dy_bm_mm',0):+.1f}mm "
            f"dz={perturbation.get('dz_bm_mm',0):+.1f}mm"
        )
        cv2.putText(frame, hdr, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (235, 242, 255), 1, cv2.LINE_AA)
        st_txt = f"Stage {min(active_idx + 1, len(plan_subtasks))}/{len(plan_subtasks)} | Step {self.frames_written}"
        cv2.putText(frame, st_txt, (self.W - 260, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (120, 225, 255), 1, cv2.LINE_AA)

        # Left-Top: Top Camera
        y_top = self.HEADER_H
        frame[y_top : y_top + self.CAM_H, 0 : self.CAM_W] = hero
        cv2.rectangle(frame, (0, y_top), (195, y_top + 24), (15, 20, 28), -1)
        cv2.putText(frame, "TOP CAM (venue_overview)", (8, y_top + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 240, 255), 1, cv2.LINE_AA)

        # Left-Bottom: Wrist Camera
        y_bot = self.HEADER_H + self.CAM_H
        frame[y_bot : y_bot + self.CAM_H, 0 : self.CAM_W] = wrist
        cv2.rectangle(frame, (0, y_bot), (210, y_bot + 24), (15, 20, 28), -1)
        cv2.putText(frame, "WRIST CAM (gemini_336l)", (8, y_bot + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 240, 255), 1, cv2.LINE_AA)

        # Center: Live Painted Bookmark Canvas
        cx0 = self.CAM_W
        cv2.rectangle(frame, (cx0, y_top), (cx0 + self.CANVAS_W, self.H), (24, 28, 36), -1)
        cv2.putText(frame, "LIVE BOOKMARK CANVAS", (cx0 + 18, y_top + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (230, 240, 255), 1, cv2.LINE_AA)
        c_rgb = env.ctrl.canvas.rgb_u8()
        box_w = self.CANVAS_W - 28
        box_h = self.H - y_top - 48
        ch, cw = c_rgb.shape[:2]
        scale = min(box_w / cw, box_h / ch)
        nw, nh = max(1, int(cw * scale)), max(1, int(ch * scale))
        c_res = cv2.resize(c_rgb, (nw, nh), interpolation=cv2.INTER_AREA)
        ox = cx0 + (self.CANVAS_W - nw) // 2
        oy = y_top + 32 + (box_h - nh) // 2
        frame[oy : oy + nh, ox : ox + nw] = c_res
        cv2.rectangle(frame, (ox - 2, oy - 2), (ox + nw + 2, oy + nh + 2), (160, 145, 115), 2)

        # Right: 3-Layer Telemetry HUD
        hx0 = self.CAM_W + self.CANVAS_W
        cv2.rectangle(frame, (hx0, y_top), (self.W, self.H), (20, 24, 32), -1)

        # Section 1: Layer-1 Plan Checklist
        cv2.putText(frame, "LAYER-1 PLAN & LAYER-2 POLICY EXECUTION", (hx0 + 12, y_top + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (120, 215, 255), 1, cv2.LINE_AA)
        row_y = y_top + 44
        for i, st in enumerate(plan_subtasks):
            status = stage_status[i]
            if status == "DONE":
                col = (90, 230, 130)
                tag = "[OK]"
            elif status == "ACTIVE":
                col = (255, 215, 80)
                tag = "[>>]"
            elif status == "FAIL":
                col = (255, 95, 95)
                tag = "[!!]"
            else:
                col = (130, 140, 160)
                tag = "[  ]"
            ink = f" ({st['ink_color']})" if st.get("ink_color") else ""
            line = f"{tag} {i+1}. {st['stage']}{ink}: {st['prompt'][:44]}"
            cv2.putText(frame, line, (hx0 + 14, row_y), cv2.FONT_HERSHEY_SIMPLEX, 0.40, col, 1, cv2.LINE_AA)
            row_y += 22

        # Section 2: Layer-3 Z-Plane Calibration Box
        cal_y = row_y + 8
        cv2.rectangle(frame, (hx0 + 12, cal_y), (self.W - 12, cal_y + 56), (28, 34, 46), -1)
        cv2.rectangle(frame, (hx0 + 12, cal_y), (self.W - 12, cal_y + 56), (70, 90, 120), 1)
        if calib is not None:
            c1 = f"LAYER-3 Z-CALIB: z0={calib.z0*1000:+.2f}mm  ax={calib.a_x:+.4f}  ay={calib.a_y:+.4f}"
            c2 = f"Recovered dz={(calib.z0 - env.base_layout['bookmark']['paper_top_z'])*1000:+.2f}mm (GT {perturbation.get('dz_bm_mm',0):+.2f}mm) | RMS Err: {calib.residual_rms_mm:.3f}mm"
            cv2.putText(frame, c1, (hx0 + 20, cal_y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (130, 240, 180), 1, cv2.LINE_AA)
            cv2.putText(frame, c2, (hx0 + 20, cal_y + 44), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (215, 230, 250), 1, cv2.LINE_AA)
        else:
            cv2.putText(frame, f"LAYER-3 Z-CALIB: {phase_note or 'Probing 3 corners via 6-axis F/T...'}", (hx0 + 20, cal_y + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 215, 80), 1, cv2.LINE_AA)

        # Section 3: Live Force Waveform (Fz vs Fz_target)
        w1_y = cal_y + 68
        self._draw_waveform(
            frame,
            hx0 + 12,
            w1_y,
            self.HUD_W - 24,
            165,
            "6-Axis F/T Normal Force Fz (N)",
            0.0,
            1.4,
            [
                (self.fz_tgt_hist, (255, 195, 65), "Fz_tgt"),
                (self.fz_hist, (75, 225, 255), "Fz_meas"),
            ],
            ref_line=(1.20, (255, 85, 85), "Over-press 1.2N"),
        )

        # Section 4: Live 500 Hz Z-Admittance Waveform (dz_adm mm)
        w2_y = w1_y + 175
        self._draw_waveform(
            frame,
            hx0 + 12,
            w2_y,
            self.HUD_W - 24,
            145,
            "500 Hz Z-Admittance Compliance dz_adm (mm)",
            -4.5,
            4.5,
            [(self.dz_hist, (110, 240, 145), "dz_adm(mm)")],
            ref_line=(0.0, (120, 130, 150), "0.0 mm"),
        )

        # Bottom Live Counter Strip
        b_y = self.H - 18
        stat = (
            f"Fz={fz:.2f}N (tgt {fz_tgt:.2f}N) | dz_adm={dz_mm:+.2f}mm | "
            f"Over-Press={env.over_press_steps} | Collisions={env.vessel_collisions}"
        )
        cv2.putText(frame, stat, (hx0 + 14, b_y), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (235, 240, 250), 1, cv2.LINE_AA)

        assert self.proc.stdin is not None
        self.proc.stdin.write(frame.tobytes())
        self.frames_written += 1

    def close(self) -> None:
        if self.proc.stdin is not None:
            self.proc.stdin.close()
        self.proc.wait(timeout=30)


def _target_pts_for_stage(stage: str) -> list[tuple[float, float]]:
    if stage == "skill_a1_bamboo":
        pts = []
        segs = [
            ((36.5, 148.0), (35.0, 125.0)),
            ((34.7, 121.5), (33.0, 99.0)),
            ((32.7, 95.5), (30.8, 74.0)),
        ]
        for (x0, y0), (x1, y1) in segs:
            for t in np.linspace(0.0, 1.0, 12):
                pts.append((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t))
        return pts
    if stage == "skill_a2_sun":
        pts = []
        cx0, cy0, r = 21.0, 92.0, 10.0
        for a in np.linspace(0.0, 2.0 * math.pi, 32):
            pts.append((cx0 + r * math.cos(a), cy0 + r * math.sin(a)))
        return pts
    return []


def _generate_calibrated_stage_trajectory(
    env: PaintingVLAForceEnv,
    stage: str,
    calib: ZPlaneCalibration,
    ink_color: str | None = None,
) -> list[tuple[np.ndarray, str | None]]:
    """Generate 15 Hz 8-D trajectory [q(7), fz_target(1)] using CALIBRATED Z-plane (not oracle Z!)."""
    q_cur = env.ctrl.q_current.copy()
    waypoints: list[tuple[np.ndarray, str | None]] = []

    def _append_interp(tip_xyz: tuple[float, float, float], n_steps: int, fz_tgt: float = 0.0, hook: str | None = None) -> None:
        nonlocal q_cur
        q_tgt, _ = env.ctrl.solve_brush_ik(tip_xyz, q_cur)
        for k in range(1, n_steps + 1):
            a = 0.5 - 0.5 * math.cos(math.pi * (k / n_steps))
            q_k = q_cur * (1.0 - a) + q_tgt * a
            ev = hook if k == n_steps else None
            waypoints.append((np.concatenate([q_k, [fz_tgt]]), ev))
        q_cur = q_tgt

    def _append_linear_tip(p0: np.ndarray, p1: np.ndarray, n_steps: int, press_fn=None) -> None:
        nonlocal q_cur
        for k in range(1, n_steps + 1):
            t = k / n_steps
            xy = p0[:2] * (1.0 - t) + p1[:2] * t
            if press_fn is not None:
                pr = float(press_fn(t))
                z = calib.press_to_target_z(pr, float(xy[0]), float(xy[1]))
                fz_tgt = press_to_target_fz(pr)
            else:
                z = float(p0[2] * (1.0 - t) + p1[2] * t)
                fz_tgt = 0.0
            q_tgt, _ = env.ctrl.solve_brush_ik((float(xy[0]), float(xy[1]), float(z)), q_cur)
            waypoints.append((np.concatenate([q_tgt, [fz_tgt]]), None))
            q_cur = q_tgt

    if stage == "skill_b1_align":
        tx, ty = env.ctrl.core_mm_to_desk_xy(27.25, 78.0)
        z_mid = calib.z_at(tx, ty) + 0.072
        z_tgt = calib.z_at(tx, ty) + 0.004
        _append_interp((tx, ty, z_mid), 16, fz_tgt=0.0)
        _append_interp((tx, ty, z_tgt), 16, fz_tgt=0.0)
        for _ in range(5):
            waypoints.append((np.concatenate([q_cur.copy(), [0.0]]), None))

    elif stage == "skill_b2_dip":
        color_key = ink_color or "sepia"
        cells = env.ctrl.layout["palette_2x6"]["cells"]
        wx, wy = float(cells[color_key]["xy"][0]), float(cells[color_key]["xy"][1])
        dip_z = float(env.ctrl.layout["palette_2x6"]["dip_z"])
        z_high = 0.072
        tip_now = env.data.site_xpos[env.ctrl.site_brush_tip].copy()
        if float(tip_now[2]) < 0.055:
            _append_interp((float(tip_now[0]), float(tip_now[1]), z_high), 10, fz_tgt=0.0)
        _append_interp((wx, wy, z_high), 16, fz_tgt=0.0)
        _append_interp((wx, wy, dip_z), 12, fz_tgt=0.0, hook=f"dip:{color_key}")
        for ang in np.linspace(0.0, 2.0 * math.pi, 12):
            q_tgt, _ = env.ctrl.solve_brush_ik(
                (wx + 0.002 * math.cos(ang), wy + 0.002 * math.sin(ang), dip_z), q_cur
            )
            waypoints.append((np.concatenate([q_tgt, [0.0]]), None))
            q_cur = q_tgt
        _append_interp((wx, wy, z_high), 14, fz_tgt=0.0)

    elif stage == "skill_a2_sun":
        cx0, cy0, r = 21.0, 92.0, 10.0
        wx0, wy0 = env.ctrl.core_mm_to_desk_xy(cx0 + r, cy0)
        _append_interp((wx0, wy0, 0.072), 14, fz_tgt=0.0)
        _append_interp((wx0, wy0, calib.z_at(wx0, wy0) + 0.022), 10, fz_tgt=0.0)
        _append_interp((wx0, wy0, calib.z_at(wx0, wy0) + 0.002), 4, fz_tgt=0.0)
        _append_interp((wx0, wy0, calib.press_to_target_z(0.55, wx0, wy0)), 2, fz_tgt=press_to_target_fz(0.55))
        fz_sun = press_to_target_fz(0.62)
        for k in range(1, 49):
            ang = 2.0 * math.pi * (k / 36.0)
            rad = r if k <= 36 else r * (1.0 - 0.45 * ((k - 36) / 12.0))
            wx, wy = env.ctrl.core_mm_to_desk_xy(cx0 + rad * math.cos(ang), cy0 + rad * math.sin(ang))
            z = calib.press_to_target_z(0.62, wx, wy)
            q_tgt, _ = env.ctrl.solve_brush_ik((wx, wy, z), q_cur)
            waypoints.append((np.concatenate([q_tgt, [fz_sun]]), None))
            q_cur = q_tgt
        wx_c, wy_c = env.ctrl.core_mm_to_desk_xy(cx0, cy0)
        _append_interp((wx_c, wy_c, calib.z_at(wx_c, wy_c) + 0.055), 12, fz_tgt=0.0)

    elif stage == "wash_and_blot":
        wb = env.ctrl.layout["wash_basin"]
        sp = env.ctrl.layout["sponge"]
        gate_xy = env.ctrl.layout["north_gate_xy"]
        z_high = 0.072
        bx, by, _ = wb["pos"]
        swirl_z = float(wb["swirl_z"])
        rad = float(wb["swirl_radius"])
        n_swirls = 7

        _append_interp((float(gate_xy[0]), float(gate_xy[1]), z_high), 12, fz_tgt=0.0)
        _append_interp((float(bx), float(by), z_high), 12, fz_tgt=0.0)
        _append_interp((float(bx), float(by), swirl_z), 10, fz_tgt=0.0)
        for i in range(n_swirls * 3):
            ang = 2.0 * math.pi * (i / 6.0)
            q_tgt, _ = env.ctrl.solve_brush_ik(
                (float(bx) + rad * math.cos(ang), float(by) + rad * math.sin(ang), swirl_z), q_cur
            )
            ev = "wash:7" if i == n_swirls * 3 - 1 else None
            waypoints.append((np.concatenate([q_tgt, [0.0]]), ev))
            q_cur = q_tgt
        _append_interp((float(bx), float(by), float(wb["water_surface_z"]) + 0.010), 6, fz_tgt=0.0)
        _append_interp((float(bx), float(by), z_high), 10, fz_tgt=0.0)

        sx, sy, _ = sp["pos"]
        blot_z = float(sp["blot_z"])
        surf_z = float(sp["surface_z"])
        _append_interp((float(sx), float(sy), z_high), 10, fz_tgt=0.0)
        for j, (ox, oy) in enumerate(sp["blot_offsets_xy"]):
            px, py = float(sx) + float(ox), float(sy) + float(oy)
            _append_interp((px, py, surf_z + 0.016), 5, fz_tgt=0.0)
            _append_interp((px, py, blot_z), 5, fz_tgt=0.0, hook="blot" if j == 2 else None)
            _append_interp((px, py, surf_z + 0.016), 5, fz_tgt=0.0)
        _append_interp((float(sx), float(sy), z_high), 8, fz_tgt=0.0)

    elif stage == "skill_a1_bamboo":
        segs = [
            ((36.5, 148.0), (35.0, 125.0)),
            ((34.7, 121.5), (33.0, 99.0)),
            ((32.7, 95.5), (30.8, 74.0)),
        ]
        nodes = [(34.85, 123.25), (32.85, 97.25)]
        wx_first, wy_first = env.ctrl.core_mm_to_desk_xy(segs[0][0][0], segs[0][0][1])
        _append_interp((wx_first, wy_first, 0.072), 14, fz_tgt=0.0)
        for idx, ((x0, y0), (x1, y1)) in enumerate(segs):
            wx0, wy0 = env.ctrl.core_mm_to_desk_xy(x0, y0)
            wx1, wy1 = env.ctrl.core_mm_to_desk_xy(x1, y1)
            z_hover = calib.z_at(wx0, wy0) + 0.018
            _append_interp((wx0, wy0, z_hover), 10 if idx == 0 else 8, fz_tgt=0.0)
            z_start = calib.press_to_target_z(0.18, wx0, wy0)
            _append_interp((wx0, wy0, calib.z_at(wx0, wy0) + 0.002), 3, fz_tgt=0.0)
            _append_interp((wx0, wy0, z_start), 2, fz_tgt=press_to_target_fz(0.18))
            _append_linear_tip(
                np.array([wx0, wy0, z_start]),
                np.array([wx1, wy1, z_start]),
                16,
                press_fn=lambda t: 0.16 + 0.72 * math.sin(math.pi * t),
            )
            _append_interp((wx1, wy1, calib.z_at(wx1, wy1) + 0.018), 5, fz_tgt=0.0)
            if idx < len(nodes):
                nx, ny = nodes[idx]
                nwx0, nwy0 = env.ctrl.core_mm_to_desk_xy(nx - 2.6, ny + 0.3)
                nwx1, nwy1 = env.ctrl.core_mm_to_desk_xy(nx + 2.6, ny - 0.3)
                _append_interp((nwx0, nwy0, calib.z_at(nwx0, nwy0) + 0.015), 5, fz_tgt=0.0)
                _append_linear_tip(
                    np.array([nwx0, nwy0, calib.press_to_target_z(0.28, nwx0, nwy0)]),
                    np.array([nwx1, nwy1, calib.press_to_target_z(0.28, nwx1, nwy1)]),
                    6,
                    press_fn=lambda t: 0.25 + 0.35 * math.sin(math.pi * t),
                )
                _append_interp((nwx1, nwy1, calib.z_at(nwx1, nwy1) + 0.018), 4, fz_tgt=0.0)
        wx_end, wy_end = env.ctrl.core_mm_to_desk_xy(30.8, 74.0)
        _append_interp((wx_end, wy_end, calib.z_at(wx_end, wy_end) + 0.055), 10, fz_tgt=0.0)

    return waypoints


def run_full_bookmark_orchestrator(args: argparse.Namespace) -> dict[str, Any]:
    t_start = time.perf_counter()

    # Layer 1: Generate structured bookmark plan
    plan = generate_bookmark_plan(theme=args.theme, use_llm=args.use_llm)
    subtasks = plan["subtasks"]
    stage_status = ["WAIT"] * len(subtasks)

    # Optional Layer-2 policy server check
    pi05_client: Pi05ForceServerClient | None = None
    if args.mode == "pi05_server":
        pi05_client = Pi05ForceServerClient(args.server_url)
        health = pi05_client.health()
        print(f"[orchestrator] Connected to pi05_force_policy_server: {health}", flush=True)

    # Initialize single continuous MuJoCo 500 Hz environment
    env = PaintingVLAForceEnv(obs_size=224, fps=15, seed=args.seed, enable_admittance=True)
    perturbation = {
        "dx_bm_mm": float(args.dx_bm_mm),
        "dy_bm_mm": float(args.dy_bm_mm),
        "dyaw_bm_deg": float(args.dyaw_bm_deg),
        "dz_bm_mm": float(args.dz_bm_mm),
        "dx_pal_mm": float(args.dx_pal_mm),
        "dy_pal_mm": float(args.dy_pal_mm),
        "dyaw_pal_deg": 0.0,
    }
    env.reset("skill_b1_align", seed=args.seed, perturbation=perturbation)
    # Start with clean dry brush & blank canvas (NEVER reset canvas again across stages!)
    env.ctrl.canvas.reset()
    env.ctrl._upload_canvas_to_mujoco_tex()

    video_writer: VideoHUDWriter | None = None
    if not args.no_video:
        video_writer = VideoHUDWriter(Path(args.out_video), fps=15, theme=args.theme, mode=args.mode)

    calib: ZPlaneCalibration | None = None
    stage_reports: list[dict[str, Any]] = []
    total_steps = 0

    try:
        for idx, st in enumerate(subtasks):
            stage = str(st["stage"])
            prompt = str(st["prompt"])
            ink_color = st.get("ink_color")
            stage_status[idx] = "ACTIVE"
            print(f"[orchestrator] Stage {idx+1}/{len(subtasks)}: {stage} (ink={ink_color}) | '{prompt}'", flush=True)

            if stage == "z_calibrate":
                def _calib_cb(payload: dict[str, Any]) -> None:
                    if video_writer is not None:
                        video_writer.write_frame(
                            env, subtasks, idx, stage_status, calib, payload["info"],
                            env.perturbation, phase_note=payload.get("phase_note", "")
                        )

                calib, cal_metrics = run_ft_z_plane_calibration(
                    env, fz_threshold_N=0.08, frame_callback=_calib_cb
                )
                calib.save_json(args.out_calib)
                cal_metrics["stage_idx"] = idx + 1
                cal_metrics["ink_color"] = None
                cal_metrics["backend"] = "layer3_ft_calibration"
                stage_reports.append(cal_metrics)
                total_steps += int(cal_metrics["steps"])
                stage_status[idx] = "DONE" if cal_metrics["stage_success"] else "FAIL"
                continue

            assert calib is not None, "z_calibrate must execute before painting stages"

            # Per-stage telemetry tracking (canvas & robot pose persist continuously!)
            env.task_key = stage if stage in TASKS else "skill_b1_align"
            over_press_start = int(env.over_press_steps)
            col_start = int(env.vessel_collisions)
            contact_pts_start = len(env.contact_core_pts)
            fz_hist: list[float] = []
            fz_contact_hist: list[float] = []
            dz_adm_hist: list[float] = []
            dip_min_xy_mm = 999.0
            dip_min_z_mm = 999.0
            dip_reached = False
            steps_stage = 0
            server_ms_hist: list[float] = []

            use_pi05 = (args.mode == "pi05_server") and (stage in TASKS) and (pi05_client is not None)
            backend_used = "pi05_server" if use_pi05 else ("layer3_motion_primitive" if stage == "wash_and_blot" else "expert_force")

            if use_pi05 and pi05_client is not None:
                pi05_client.reset()
                max_steps = int(TASKS[stage]["max_steps"])
                q_lo = env.model.jnt_range[:7, 0] + 0.03
                q_hi = env.model.jnt_range[:7, 1] - 0.03
                bm_base = env.base_layout["bookmark"]
                bm_cur = env.ctrl.layout["bookmark"]
                x_ref = float(bm_cur["x_core_top"]) + 0.0865
                y_ref = float(bm_cur["y_mid"])

                for _ in range(max_steps):
                    obs = env.get_obs()
                    q_tgt, fz_tgt, srv_ms = pi05_client.infer(obs, prompt)
                    server_ms_hist.append(srv_ms)

                    # Layer-3 calibrated Z-plane feedforward offset on top of pi0.5 q_target
                    tip_now = env.data.site_xpos[env.ctrl.site_brush_tip]
                    z_unpert = (
                        float(bm_base["paper_top_z"])
                        + float(bm_base["slope_dz_dx"]) * (float(tip_now[0]) - x_ref)
                        + float(bm_base["slope_dz_dy"]) * (float(tip_now[1]) - y_ref)
                    )
                    dz_cal = calib.z_at(float(tip_now[0]), float(tip_now[1])) - z_unpert
                    q_cal = env._apply_z_admittance_ik(q_tgt, dz_cal, q_lo, q_hi)

                    _, info = env.step(np.concatenate([q_cal, [fz_tgt]]))
                    steps_stage += 1
                    fz = float(info["wrench"][2])
                    fz_hist.append(fz)
                    if fz > 0.04:
                        fz_contact_hist.append(fz)
                    dz_adm_hist.append(float(info["dz_adm_mm"]))

                    if stage == "skill_b2_dip":
                        ckey = ink_color or "sepia"
                        cxy = env.ctrl.layout["palette_2x6"]["cells"][ckey]["xy"]
                        dip_z_mm = float(env.ctrl.layout["palette_2x6"]["dip_z"]) * 1000.0
                        tip = info["tip_xyz"]
                        d_xy = math.hypot(tip[0] - cxy[0], tip[1] - cxy[1]) * 1000.0
                        z_mm = tip[2] * 1000.0
                        dip_min_xy_mm = min(dip_min_xy_mm, d_xy)
                        if d_xy < 9.0:
                            dip_min_z_mm = min(dip_min_z_mm, z_mm)
                        if d_xy < 9.0 and z_mm <= dip_z_mm + 4.5 and not dip_reached:
                            dip_reached = True
                            env.ctrl.canvas.on_physical_palette_dip(ckey)

                    if video_writer is not None:
                        video_writer.write_frame(env, subtasks, idx, stage_status, calib, info, env.perturbation)
            else:
                waypoints = _generate_calibrated_stage_trajectory(env, stage, calib, ink_color=ink_color)
                for act_8d, hook in waypoints:
                    _, info = env.step(act_8d)
                    steps_stage += 1
                    fz = float(info["wrench"][2])
                    fz_hist.append(fz)
                    if fz > 0.04:
                        fz_contact_hist.append(fz)
                    dz_adm_hist.append(float(info["dz_adm_mm"]))

                    if hook is not None:
                        if hook.startswith("dip:"):
                            env.ctrl.canvas.on_physical_palette_dip(hook.split(":", 1)[1])
                        elif hook.startswith("wash:"):
                            env.ctrl.canvas.on_physical_wash_swirl(int(hook.split(":", 1)[1]))
                        elif hook == "blot":
                            env.ctrl.canvas.on_physical_sponge_blot(3, 0.8)

                    if stage == "skill_b2_dip":
                        ckey = ink_color or "sepia"
                        cxy = env.ctrl.layout["palette_2x6"]["cells"][ckey]["xy"]
                        dip_z_mm = float(env.ctrl.layout["palette_2x6"]["dip_z"]) * 1000.0
                        tip = info["tip_xyz"]
                        d_xy = math.hypot(tip[0] - cxy[0], tip[1] - cxy[1]) * 1000.0
                        z_mm = tip[2] * 1000.0
                        dip_min_xy_mm = min(dip_min_xy_mm, d_xy)
                        if d_xy < 9.0:
                            dip_min_z_mm = min(dip_min_z_mm, z_mm)
                        if d_xy < 9.0 and z_mm <= dip_z_mm + 4.5:
                            dip_reached = True

                    if video_writer is not None:
                        video_writer.write_frame(env, subtasks, idx, stage_status, calib, info, env.perturbation)

            total_steps += steps_stage
            stage_over_press = int(env.over_press_steps - over_press_start)
            stage_col = int(env.vessel_collisions - col_start)
            tip_end = env.data.site_xpos[env.ctrl.site_brush_tip].copy()

            rep: dict[str, Any] = {
                "stage_idx": idx + 1,
                "stage": stage,
                "prompt": prompt,
                "ink_color": ink_color,
                "backend": backend_used,
                "steps": steps_stage,
                "fz_mean_N": round(float(np.mean(fz_hist)) if fz_hist else 0.0, 4),
                "fz_contact_mean_N": round(float(np.mean(fz_contact_hist)) if fz_contact_hist else 0.0, 4),
                "fz_max_N": round(float(np.max(fz_hist)) if fz_hist else 0.0, 4),
                "over_press_steps": stage_over_press,
                "max_abs_dz_adm_mm": round(float(np.max(np.abs(dz_adm_hist))) if dz_adm_hist else 0.0, 3),
                "vessel_collisions": stage_col,
            }
            if server_ms_hist:
                rep["mean_server_ms"] = round(float(np.mean(server_ms_hist)), 2)

            if stage == "skill_b1_align":
                tx, ty = env.ctrl.core_mm_to_desk_xy(27.25, 78.0)
                tz = env.ctrl.z_paper_at(tx, ty) + 0.004
                xy_err = math.hypot(float(tip_end[0]) - tx, float(tip_end[1]) - ty) * 1000.0
                z_err = abs(float(tip_end[2]) - tz) * 1000.0
                ok = (xy_err < 5.5) and (z_err < 4.5) and (stage_col == 0) and (stage_over_press == 0)
                rep.update({
                    "final_xy_err_mm": round(xy_err, 2),
                    "final_z_err_mm": round(z_err, 2),
                    "stage_success": bool(ok),
                })
            elif stage == "skill_b2_dip":
                end_z_mm = float(tip_end[2]) * 1000.0
                ok = dip_reached and (end_z_mm >= 35.0) and (stage_col == 0) and (stage_over_press == 0)
                rep.update({
                    "dip_min_xy_mm": round(dip_min_xy_mm, 2),
                    "dip_min_z_mm": round(dip_min_z_mm, 2),
                    "end_lift_z_mm": round(end_z_mm, 2),
                    "dip_reached": bool(dip_reached),
                    "stage_success": bool(ok),
                })
            elif stage in ("skill_a2_sun", "skill_a1_bamboo"):
                stage_pts = env.contact_core_pts[contact_pts_start:]
                tgt_pts = _target_pts_for_stage(stage)
                if stage_pts and tgt_pts:
                    c_arr = np.array(stage_pts, dtype=float)
                    t_arr = np.array(tgt_pts, dtype=float)
                    d_c2t = np.min(np.linalg.norm(c_arr[:, None, :] - t_arr[None, :, :], axis=2), axis=1)
                    d_t2c = np.min(np.linalg.norm(t_arr[:, None, :] - c_arr[None, :, :], axis=2), axis=1)
                    mean_err = float(np.mean(d_c2t))
                    cov_pct = float(np.mean(d_t2c < 6.0) * 100.0)
                else:
                    mean_err, cov_pct = 999.0, 0.0
                ok = (mean_err < 5.5) and (cov_pct >= 70.0) and (stage_col == 0) and (stage_over_press == 0) and (rep["fz_max_N"] <= 1.25)
                rep.update({
                    "contact_pts": len(stage_pts),
                    "mean_err_mm": round(mean_err, 2),
                    "coverage_pct": round(cov_pct, 1),
                    "stage_success": bool(ok),
                })
            elif stage == "wash_and_blot":
                ok = (stage_col == 0) and (stage_over_press == 0) and (env.ctrl.canvas.total_washes >= 1) and (env.ctrl.canvas.total_blots >= 1)
                rep.update({
                    "total_washes": int(env.ctrl.canvas.total_washes),
                    "total_blots": int(env.ctrl.canvas.total_blots),
                    "stage_success": bool(ok),
                })
            else:
                rep["stage_success"] = (stage_col == 0) and (stage_over_press == 0)

            stage_reports.append(rep)
            stage_status[idx] = "DONE" if rep["stage_success"] else "FAIL"
            print(
                f"  -> {stage:15s} succ={rep['stage_success']} steps={steps_stage} "
                f"Fz(mean/max)={rep['fz_mean_N']:.2f}/{rep['fz_max_N']:.2f}N "
                f"overP={stage_over_press} dzAdmMax={rep['max_abs_dz_adm_mm']:.2f}mm",
                flush=True,
            )

        # Hold final 15 frames (1.0 s) on finished bookmark
        if video_writer is not None:
            final_info = {
                "wrench": env.wrench_ema.tolist(),
                "fz_target": 0.0,
                "dz_adm_mm": round(env.dz_adm * 1000.0, 3),
            }
            for _ in range(15):
                video_writer.write_frame(env, subtasks, len(subtasks) - 1, stage_status, calib, final_info, env.perturbation)
    finally:
        if video_writer is not None:
            video_writer.close()

    # Save final painted canvas PNG alongside report for easy visual inspection
    canvas_png_path = Path(args.out_report).with_name("full_bookmark_final_canvas.png")
    Image.fromarray(env.ctrl.canvas.rgb_u8()).save(canvas_png_path)

    passed = sum(1 for r in stage_reports if r["stage_success"])
    wall_s = time.perf_counter() - t_start
    video_size = Path(args.out_video).stat().st_size if (not args.no_video and Path(args.out_video).exists()) else 0

    report = {
        "mode": args.mode,
        "theme": plan["theme"],
        "planner_backend": plan["planner_backend"],
        "perturbation": env.perturbation,
        "calibration": calib.to_airbot_p7_dict() if calib is not None else None,
        "summary": {
            "all_stages_succeeded": passed == len(stage_reports),
            "passed_stages": passed,
            "total_stages": len(stage_reports),
            "total_steps": total_steps,
            "total_over_press_steps": int(env.over_press_steps),
            "total_vessel_collisions": int(env.vessel_collisions),
            "calibration_residual_rms_mm": calib.residual_rms_mm if calib is not None else None,
            "calibration_residual_max_mm": calib.residual_max_mm if calib is not None else None,
            "recovered_dz_mm": round((calib.z0 - float(env.base_layout["bookmark"]["paper_top_z"])) * 1000.0, 3) if calib is not None else None,
            "gt_dz_mm": round(float(env.perturbation.get("dz_bm_mm", 0.0)), 3),
            "canvas_total_dips": int(env.ctrl.canvas.total_dips),
            "canvas_total_washes": int(env.ctrl.canvas.total_washes),
            "canvas_total_blots": int(env.ctrl.canvas.total_blots),
            "wall_time_s": round(wall_s, 2),
            "video_path": str(args.out_video) if not args.no_video else None,
            "video_size_bytes": int(video_size),
            "final_canvas_png": str(canvas_png_path),
        },
        "stages": stage_reports,
    }

    out_rep = Path(args.out_report)
    out_rep.parent.mkdir(parents=True, exist_ok=True)
    out_rep.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[orchestrator] Report saved -> {out_rep}", flush=True)
    if not args.no_video:
        print(f"[orchestrator] Video  saved -> {args.out_video} ({video_size:,} bytes)", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="3-Layer Full-Bookmark Force-VLA Orchestrator")
    ap.add_argument("--mode", choices=["expert_force", "pi05_server"], default="expert_force")
    ap.add_argument("--server-url", type=str, default="http://127.0.0.1:18081")
    ap.add_argument("--theme", type=str, default=DEFAULT_THEME)
    ap.add_argument("--use-llm", action="store_true")
    ap.add_argument("--dz-bm-mm", type=float, default=2.2)
    ap.add_argument("--dx-bm-mm", type=float, default=4.0)
    ap.add_argument("--dy-bm-mm", type=float, default=-3.0)
    ap.add_argument("--dyaw-bm-deg", type=float, default=0.0)
    ap.add_argument("--dx-pal-mm", type=float, default=0.0)
    ap.add_argument("--dy-pal-mm", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-report", type=str, default=str(FORCE_ROOT / "reports" / "full_bookmark_orchestrator_report.json"))
    ap.add_argument("--out-video", type=str, default=str(FORCE_ROOT / "reports" / "full_bookmark_3layer_demo.mp4"))
    ap.add_argument("--out-calib", type=str, default=str(FORCE_ROOT / "reports" / "z_plane_calibration.json"))
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()

    rep = run_full_bookmark_orchestrator(args)
    print(json.dumps(rep["summary"], ensure_ascii=False, indent=2))
    if not rep["summary"]["all_stages_succeeded"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
