"""High-fidelity AIRBOT P7 + G2P Watercolor Painting VLA Environment (Skills A + B).

Supports 4 language-conditioned skills in the 1:1 real-aligned MuJoCo venue scene:
  - A1: "paint bamboo stalk on the bookmark"   (visual closed-loop olive-pressure bamboo culm + node accents)
  - A2: "paint red sun on the bookmark"        (visual closed-loop vermilion sunset arc/disc)
  - B1: "align brush to bookmark start position" (visual adaptive servoing to perturbed bookmark start)
  - B2: "dip brush into black ink well"        (visual adaptive servoing + ink soak into perturbed palette well)

Every episode physically & visually perturbs `bookmark_paper` and `palette_2x6_box` bodies in MuJoCo,
keeping visual rendering, physical brush-paper contact, and honest watercolor ink deposition 100% consistent.
Also supports recording exact `.npz` trajectories + canvas snapshots for both MuJoCo and Isaac Sim 5.1 RTX videos.
"""
from __future__ import annotations

import copy
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import mujoco
import numpy as np

VLA_ROOT = Path("/data/Data14TB2/ddc_painting_vla")
PAINTING_ROOT = VLA_ROOT / "painting_p7"
HW_DIR = PAINTING_ROOT / "hardware"
SIM_DIR = PAINTING_ROOT / "sim" / "airbot_p7_painting"
V2_DIR = SIM_DIR / "bookmark_v2"
for _p in (str(HW_DIR), str(SIM_DIR), str(V2_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from p7_venue_engine import (  # noqa: E402
    P7_STANDBY_JOINTS,
    P7VenuePaintingController,
)

TASKS: dict[str, dict[str, Any]] = {
    "skill_a1_bamboo": {
        "prompt": "paint bamboo stalk on the bookmark",
        "paint": "sepia",
        "max_steps": 135,
    },
    "skill_a2_sun": {
        "prompt": "paint red sun on the bookmark",
        "paint": "scarlet",
        "max_steps": 105,
    },
    "skill_b1_align": {
        "prompt": "align brush to bookmark start position",
        "paint": "sepia",
        "max_steps": 65,
    },
    "skill_b2_dip": {
        "prompt": "dip brush into black ink well",
        "paint": "sepia",
        "max_steps": 80,
    },
}


def _yaw_to_quat_wxyz(yaw_rad: float) -> np.ndarray:
    return np.array([math.cos(yaw_rad * 0.5), 0.0, 0.0, math.sin(yaw_rad * 0.5)], dtype=float)


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ], dtype=float)


class PaintingVLAEnv:
    """Real-matched MuJoCo environment for AIRBOT P7 A+B painting VLA skills."""

    def __init__(self, obs_size: int = 224, fps: int = 15, seed: int = 0):
        self.obs_size = int(obs_size)
        self.fps = int(fps)
        self.rng = np.random.default_rng(seed)
        self.ctrl = P7VenuePaintingController(mode="sim")
        self.model = self.ctrl.model
        self.data = self.ctrl.data

        self.bm_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "bookmark_paper")
        self.pal_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "palette_2x6_box")

        self.base_bm_pos = self.model.body_pos[self.bm_body_id].copy()
        self.base_bm_quat = self.model.body_quat[self.bm_body_id].copy()
        self.base_pal_pos = self.model.body_pos[self.pal_body_id].copy()
        self.base_pal_quat = self.model.body_quat[self.pal_body_id].copy()
        self.base_layout = copy.deepcopy(self.ctrl.layout)

        self._obs_renderer = mujoco.Renderer(self.model, height=self.obs_size, width=self.obs_size)
        self._hi_renderer: mujoco.Renderer | None = None

        self.task_key: str = "skill_a1_bamboo"
        self.perturbation: dict[str, float] = {}
        self.step_idx: int = 0
        self.prev_tip_xyz: np.ndarray | None = None
        self.target_core_pts: list[tuple[float, float]] = []
        self.contact_core_pts: list[tuple[float, float]] = []
        self.dip_min_xy_mm: float = 999.0
        self.dip_min_z_mm: float = 999.0
        self.dip_reached: bool = False
        self.vessel_collisions: int = 0

    def _find_black_well_xy(self) -> tuple[float, float]:
        cells = self.ctrl.layout["palette_2x6"]["cells"]
        if isinstance(cells, dict):
            xy = cells["sepia"]["xy"]
            return float(xy[0]), float(xy[1])
        c0 = cells[0]
        return float(c0["x"]), float(c0["y"])

    def _apply_perturbation(self, dx_bm: float, dy_bm: float, dyaw_bm_deg: float,
                            dx_pal: float, dy_pal: float, dyaw_pal_deg: float) -> None:
        self.ctrl.layout = copy.deepcopy(self.base_layout)
        # Bookmark body + layout
        self.model.body_pos[self.bm_body_id] = self.base_bm_pos + np.array([dx_bm, dy_bm, 0.0])
        self.model.body_quat[self.bm_body_id] = _quat_mul(
            _yaw_to_quat_wxyz(math.radians(dyaw_bm_deg)), self.base_bm_quat
        )
        bm = self.ctrl.layout["bookmark"]
        half_h = bm["core_h_mm"] * 0.0005
        cx_new = float(self.base_bm_pos[0] + dx_bm)
        cy_new = float(self.base_bm_pos[1] + dy_bm)
        yaw_rad = math.radians(self.base_layout["bookmark"]["yaw_deg"] + dyaw_bm_deg)
        bm["x_core_top"] = float(cx_new - half_h * math.cos(yaw_rad))
        bm["y_mid"] = float(cy_new - half_h * math.sin(yaw_rad))
        bm["yaw_deg"] = float(self.base_layout["bookmark"]["yaw_deg"] + dyaw_bm_deg)

        # Palette body + layout
        self.model.body_pos[self.pal_body_id] = self.base_pal_pos + np.array([dx_pal, dy_pal, 0.0])
        self.model.body_quat[self.pal_body_id] = _quat_mul(
            _yaw_to_quat_wxyz(math.radians(dyaw_pal_deg)), self.base_pal_quat
        )
        from build_p7_venue_scene import build_palette_grid_spec
        base_cx = float(self.base_pal_pos[0])
        base_cy = float(self.base_pal_pos[1])
        self.ctrl.layout["palette_2x6"] = build_palette_grid_spec(
            (base_cx + dx_pal, base_cy + dy_pal), dyaw_pal_deg
        )
        self.ctrl.layout["palette_2x6"]["dip_z"] = float(self.base_layout["palette_2x6"]["dip_z"])

        self.perturbation = {
            "dx_bm_mm": round(dx_bm * 1000.0, 2),
            "dy_bm_mm": round(dy_bm * 1000.0, 2),
            "dyaw_bm_deg": round(dyaw_bm_deg, 2),
            "dx_pal_mm": round(dx_pal * 1000.0, 2),
            "dy_pal_mm": round(dy_pal * 1000.0, 2),
            "dyaw_pal_deg": round(dyaw_pal_deg, 2),
        }

    def reset(
        self,
        task_key: str,
        seed: int | None = None,
        perturbation: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        assert task_key in TASKS, f"Unknown task: {task_key}"
        self.task_key = task_key
        self.step_idx = 0
        self.contact_core_pts = []
        self.target_core_pts = []
        self.dip_min_xy_mm = 999.0
        self.dip_min_z_mm = 999.0
        self.dip_reached = False
        self.vessel_collisions = 0
        self.ctrl.collision_count = 0

        if perturbation is None:
            dx_bm = float(self.rng.uniform(-0.012, 0.012))
            dy_bm = float(self.rng.uniform(-0.010, 0.010))
            dyaw_bm = float(self.rng.uniform(-4.0, 4.0))
            dx_pal = float(self.rng.uniform(-0.014, 0.014))
            dy_pal = float(self.rng.uniform(-0.014, 0.014))
            dyaw_pal = float(self.rng.uniform(-4.5, 4.5))
        else:
            dx_bm = float(perturbation.get("dx_bm_mm", 0.0)) / 1000.0
            dy_bm = float(perturbation.get("dy_bm_mm", 0.0)) / 1000.0
            dyaw_bm = float(perturbation.get("dyaw_bm_deg", 0.0))
            dx_pal = float(perturbation.get("dx_pal_mm", 0.0)) / 1000.0
            dy_pal = float(perturbation.get("dy_pal_mm", 0.0)) / 1000.0
            dyaw_pal = float(perturbation.get("dyaw_pal_deg", 0.0))

        self._apply_perturbation(dx_bm, dy_bm, dyaw_bm, dx_pal, dy_pal, dyaw_pal)

        # Reset honest watercolor canvas & load matching pigment
        self.ctrl.canvas.reset()
        paint_key = TASKS[task_key]["paint"]
        self.ctrl.canvas.on_physical_palette_dip(paint_key)
        self._in_stroke = False
        self.ctrl._upload_canvas_to_mujoco_tex()

        # Starting joint pose with slight random jitter
        if task_key in ("skill_a1_bamboo", "skill_a2_sun"):
            # Start hovering comfortably above bookmark center
            sx, sy = self.ctrl.core_mm_to_desk_xy(27.0, 102.0)
            sz = self.ctrl.z_paper_at(sx, sy) + 0.048
            q0, _ = self.ctrl.solve_brush_ik((sx, sy, sz), np.array(P7_STANDBY_JOINTS))
            q0 = q0 + self.rng.uniform(-0.03, 0.03, size=7)
        else:
            q0 = np.array(P7_STANDBY_JOINTS, dtype=float) + self.rng.uniform(-0.06, 0.06, size=7)

        self.ctrl.q_current = np.clip(
            q0, self.model.jnt_range[:7, 0] + 0.05, self.model.jnt_range[:7, 1] - 0.05
        )
        self.ctrl.g2p_opening_mm = 0.0
        self.ctrl._sync_mujoco_state()
        self.prev_tip_xyz = self.data.site_xpos[self.ctrl.site_brush_tip].copy()

        # Precompute target core points for evaluation
        self._build_target_reference()
        return self.get_obs()

    def _build_target_reference(self) -> None:
        if self.task_key == "skill_a1_bamboo":
            # 3-segment graceful wind-blown bamboo culm on right-center of bookmark
            pts = []
            segs = [
                ((36.5, 148.0), (35.0, 125.0)),
                ((34.7, 121.5), (33.0, 99.0)),
                ((32.7, 95.5), (30.8, 74.0)),
            ]
            for (x0, y0), (x1, y1) in segs:
                for t in np.linspace(0.0, 1.0, 12):
                    pts.append((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t))
            self.target_core_pts = pts
        elif self.task_key == "skill_a2_sun":
            # Classic sunset circle in upper-left/center of bookmark (cx=22mm, cy=36mm, r=9.5mm)
            pts = []
            cx0, cy0, r = 21.0, 92.0, 10.0
            for a in np.linspace(0.0, 2.0 * math.pi, 32):
                pts.append((cx0 + r * math.cos(a), cy0 + r * math.sin(a)))
            self.target_core_pts = pts

    def _upload_tex_to_renderer(self, renderer: mujoco.Renderer) -> None:
        if self.ctrl.tex_id >= 0:
            try:
                mujoco.mjr_uploadTexture(self.model, renderer._mjr_context, self.ctrl.tex_id)
            except Exception:
                pass

    def get_obs(self) -> dict[str, Any]:
        self._upload_tex_to_renderer(self._obs_renderer)
        self._obs_renderer.update_scene(self.data, camera="venue_overview")
        top_img = self._obs_renderer.render().copy()
        self._obs_renderer.update_scene(self.data, camera="gemini_336l_wrist")
        wrist_img = self._obs_renderer.render().copy()
        return {
            "observation.images.top": top_img,
            "observation.images.wrist": wrist_img,
            "observation.state": self.ctrl.q_current.astype(np.float32).copy(),
            "task": TASKS[self.task_key]["prompt"],
        }

    def render_hi_res(self, width: int = 640, height: int = 480) -> tuple[np.ndarray, np.ndarray]:
        if self._hi_renderer is None:
            self._hi_renderer = mujoco.Renderer(self.model, height=height, width=width)
        self._upload_tex_to_renderer(self._hi_renderer)
        self._hi_renderer.update_scene(self.data, camera="venue_overview")
        hero = self._hi_renderer.render().copy()
        self._hi_renderer.update_scene(self.data, camera="gemini_336l_wrist")
        wrist = self._hi_renderer.render().copy()
        return hero, wrist

    def step(self, action_q: np.ndarray) -> tuple[dict[str, Any], dict[str, Any]]:
        action_q = np.asarray(action_q, dtype=float).reshape(7)
        q_lo = self.model.jnt_range[:7, 0] + 0.03
        q_hi = self.model.jnt_range[:7, 1] - 0.03
        # Smooth joint-space step with sub-steps for continuous ink deposition
        q_prev = self.ctrl.q_current.copy()
        q_target = np.clip(action_q, q_lo, q_hi)
        # Clamp per-step delta for physical realism
        dq = np.clip(q_target - q_prev, -0.18, 0.18)
        q_next = np.clip(q_prev + dq, q_lo, q_hi)

        n_sub = 4
        canvas_dirty = False
        for k in range(1, n_sub + 1):
            a = k / n_sub
            self.ctrl.q_current = q_prev * (1.0 - a) + q_next * a
            self.ctrl._sync_mujoco_state()
            tip = self.data.site_xpos[self.ctrl.site_brush_tip].copy()

            # Check honest physical paper contact
            z_paper = self.ctrl.z_paper_at(float(tip[0]), float(tip[1]))
            pen_m = z_paper - float(tip[2])
            if pen_m >= -0.0004:
                cx_mm, cy_mm = self.ctrl.desk_xy_to_core_mm(float(tip[0]), float(tip[1]))
                bm = self.ctrl.layout["bookmark"]
                if 0.0 <= cx_mm <= bm["core_w_mm"] and 0.0 <= cy_mm <= bm["core_h_mm"]:
                    if not getattr(self, "_in_stroke", False):
                        self.ctrl.canvas.begin_stroke(soft=0.06, reach=240.0)
                        self._in_stroke = True
                    if self.ctrl.canvas.deposit_contact_mm(cx_mm, cy_mm, pen_m):
                        self.contact_core_pts.append((cx_mm, cy_mm))
                        canvas_dirty = True
            else:
                if getattr(self, "_in_stroke", False):
                    if hasattr(self.ctrl.canvas, "end_stroke"):
                        self.ctrl.canvas.end_stroke()
                    self._in_stroke = False

            # Track dip metrics for B2
            if self.task_key == "skill_b2_dip":
                wx, wy = self._find_black_well_xy()
                d_xy = math.hypot(float(tip[0]) - wx, float(tip[1]) - wy) * 1000.0
                z_mm = float(tip[2]) * 1000.0
                if d_xy < self.dip_min_xy_mm:
                    self.dip_min_xy_mm = d_xy
                if d_xy < 9.0 and z_mm < self.dip_min_z_mm:
                    self.dip_min_z_mm = z_mm
                dip_z_mm = float(self.ctrl.layout["palette_2x6"]["dip_z"]) * 1000.0
                if d_xy < 8.0 and z_mm <= dip_z_mm + 5.0:
                    self.dip_reached = True

            self.prev_tip_xyz = tip

        if canvas_dirty:
            self.ctrl._upload_canvas_to_mujoco_tex()

        self.vessel_collisions = self.ctrl.collision_count
        self.step_idx += 1
        return self.get_obs(), {"tip_xyz": self.prev_tip_xyz.tolist()}

    def evaluate_episode(self) -> dict[str, Any]:
        tip = self.data.site_xpos[self.ctrl.site_brush_tip].copy()
        res: dict[str, Any] = {
            "task": self.task_key,
            "prompt": TASKS[self.task_key]["prompt"],
            "perturbation": self.perturbation,
            "steps": self.step_idx,
            "vessel_collisions": int(self.vessel_collisions),
        }
        if self.task_key in ("skill_a1_bamboo", "skill_a2_sun"):
            # Compare contact points vs target reference in bookmark mm
            if not self.contact_core_pts or not self.target_core_pts:
                res.update({"contact_pts": 0, "mean_err_mm": 99.0, "coverage_pct": 0.0, "success": False})
                return res
            c_arr = np.asarray(self.contact_core_pts, dtype=float)
            t_arr = np.asarray(self.target_core_pts, dtype=float)
            # Forward chamfer (contact -> target) and recall (target -> contact)
            d_c2t = np.min(np.linalg.norm(c_arr[:, None, :] - t_arr[None, :, :], axis=2), axis=1)
            d_t2c = np.min(np.linalg.norm(t_arr[:, None, :] - c_arr[None, :, :], axis=2), axis=1)
            mean_err = float(np.mean(d_c2t))
            cov_pct = float(np.mean(d_t2c < 6.0) * 100.0)
            lifted = float(tip[2]) > self.ctrl.z_paper_at(float(tip[0]), float(tip[1])) + 0.015
            ok = (mean_err < 5.5) and (cov_pct >= 70.0) and (self.vessel_collisions == 0)
            res.update({
                "contact_pts": len(self.contact_core_pts),
                "mean_err_mm": round(mean_err, 2),
                "coverage_pct": round(cov_pct, 1),
                "end_lifted": lifted,
                "success": bool(ok),
            })
        elif self.task_key == "skill_b1_align":
            tx, ty = self.ctrl.core_mm_to_desk_xy(27.25, 78.0)
            tz = self.ctrl.z_paper_at(tx, ty) + 0.004
            xy_err = math.hypot(float(tip[0]) - tx, float(tip[1]) - ty) * 1000.0
            z_err = abs(float(tip[2]) - tz) * 1000.0
            ok = (xy_err < 5.5) and (z_err < 4.5) and (self.vessel_collisions == 0)
            res.update({
                "final_xy_err_mm": round(xy_err, 2),
                "final_z_err_mm": round(z_err, 2),
                "success": bool(ok),
            })
        elif self.task_key == "skill_b2_dip":
            end_z_mm = float(tip[2]) * 1000.0
            ok = self.dip_reached and (end_z_mm >= 35.0) and (self.vessel_collisions == 0)
            res.update({
                "dip_min_xy_mm": round(self.dip_min_xy_mm, 2),
                "dip_min_z_mm": round(self.dip_min_z_mm, 2),
                "end_lift_z_mm": round(end_z_mm, 2),
                "dip_reached": bool(self.dip_reached),
                "success": bool(ok),
            })
        return res

    def generate_expert_trajectory(self) -> list[np.ndarray]:
        """Generate smooth, 15 Hz real-matched joint trajectory for the currently reset task & perturbation."""
        q_cur = self.ctrl.q_current.copy()
        waypoints_q: list[np.ndarray] = []

        def _append_interp(tip_xyz: tuple[float, float, float], n_steps: int) -> None:
            nonlocal q_cur
            q_tgt, _ = self.ctrl.solve_brush_ik(tip_xyz, q_cur)
            for k in range(1, n_steps + 1):
                a = 0.5 - 0.5 * math.cos(math.pi * (k / n_steps))
                waypoints_q.append(q_cur * (1.0 - a) + q_tgt * a)
            q_cur = q_tgt

        def _append_linear_tip(p0: np.ndarray, p1: np.ndarray, n_steps: int,
                               press_fn=None) -> None:
            nonlocal q_cur
            for k in range(1, n_steps + 1):
                t = k / n_steps
                xy = p0[:2] * (1.0 - t) + p1[:2] * t
                if press_fn is not None:
                    z = self.ctrl.press_to_target_z(press_fn(t), float(xy[0]), float(xy[1]))
                else:
                    z = float(p0[2] * (1.0 - t) + p1[2] * t)
                q_tgt, _ = self.ctrl.solve_brush_ik((float(xy[0]), float(xy[1]), float(z)), q_cur)
                waypoints_q.append(q_tgt)
                q_cur = q_tgt

        if self.task_key == "skill_a1_bamboo":
            # 3 graceful jointed bamboo segments + 2 horizontal node accents with <5mm internode gaps
            segs = [
                ((36.5, 148.0), (35.0, 125.0)),
                ((34.7, 121.5), (33.0, 99.0)),
                ((32.7, 95.5), (30.8, 74.0)),
            ]
            nodes = [(34.85, 123.25), (32.85, 97.25)]
            for idx, ((x0, y0), (x1, y1)) in enumerate(segs):
                wx0, wy0 = self.ctrl.core_mm_to_desk_xy(x0, y0)
                wx1, wy1 = self.ctrl.core_mm_to_desk_xy(x1, y1)
                z_hover = self.ctrl.z_paper_at(wx0, wy0) + 0.018
                _append_interp((wx0, wy0, z_hover), 12 if idx == 0 else 8)
                z_start = self.ctrl.press_to_target_z(0.18, wx0, wy0)
                _append_interp((wx0, wy0, z_start), 4)
                # Olive-curve pressure: light entry -> full middle -> light lift
                _append_linear_tip(
                    np.array([wx0, wy0, z_start]),
                    np.array([wx1, wy1, z_start]),
                    16,
                    press_fn=lambda t: 0.16 + 0.72 * math.sin(math.pi * t),
                )
                _append_interp((wx1, wy1, self.ctrl.z_paper_at(wx1, wy1) + 0.018), 5)
                if idx < len(nodes):
                    nx, ny = nodes[idx]
                    nwx0, nwy0 = self.ctrl.core_mm_to_desk_xy(nx - 2.6, ny + 0.3)
                    nwx1, nwy1 = self.ctrl.core_mm_to_desk_xy(nx + 2.6, ny - 0.3)
                    _append_interp((nwx0, nwy0, self.ctrl.z_paper_at(nwx0, nwy0) + 0.015), 5)
                    _append_linear_tip(
                        np.array([nwx0, nwy0, self.ctrl.press_to_target_z(0.28, nwx0, nwy0)]),
                        np.array([nwx1, nwy1, self.ctrl.press_to_target_z(0.28, nwx1, nwy1)]),
                        6,
                        press_fn=lambda t: 0.25 + 0.35 * math.sin(math.pi * t),
                    )
                    _append_interp((nwx1, nwy1, self.ctrl.z_paper_at(nwx1, nwy1) + 0.018), 4)
            # Final clean lift
            wx_end, wy_end = self.ctrl.core_mm_to_desk_xy(30.8, 74.0)
            _append_interp((wx_end, wy_end, self.ctrl.z_paper_at(wx_end, wy_end) + 0.050), 10)

        elif self.task_key == "skill_a2_sun":
            cx0, cy0, r = 21.0, 92.0, 10.0
            wx0, wy0 = self.ctrl.core_mm_to_desk_xy(cx0 + r, cy0)
            _append_interp((wx0, wy0, self.ctrl.z_paper_at(wx0, wy0) + 0.022), 14)
            _append_interp((wx0, wy0, self.ctrl.press_to_target_z(0.55, wx0, wy0)), 6)
            # Outer ring + inner spiral fill
            for k in range(1, 49):
                ang = 2.0 * math.pi * (k / 36.0)
                rad = r if k <= 36 else r * (1.0 - 0.45 * ((k - 36) / 12.0))
                wx, wy = self.ctrl.core_mm_to_desk_xy(cx0 + rad * math.cos(ang), cy0 + rad * math.sin(ang))
                z = self.ctrl.press_to_target_z(0.62, wx, wy)
                q_tgt, _ = self.ctrl.solve_brush_ik((wx, wy, z), q_cur)
                waypoints_q.append(q_tgt)
                q_cur = q_tgt
            wx_c, wy_c = self.ctrl.core_mm_to_desk_xy(cx0, cy0)
            _append_interp((wx_c, wy_c, self.ctrl.z_paper_at(wx_c, wy_c) + 0.052), 14)

        elif self.task_key == "skill_b1_align":
            tx, ty = self.ctrl.core_mm_to_desk_xy(27.25, 78.0)
            z_mid = self.ctrl.z_paper_at(tx, ty) + 0.078
            z_tgt = self.ctrl.z_paper_at(tx, ty) + 0.004
            _append_interp((tx, ty, z_mid), 26)
            _append_interp((tx, ty, z_tgt), 22)
            # Hold steady for 6 frames
            for _ in range(6):
                waypoints_q.append(q_cur.copy())

        elif self.task_key == "skill_b2_dip":
            wx, wy = self._find_black_well_xy()
            dip_z = float(self.ctrl.layout["palette_2x6"]["dip_z"])
            z_high = 0.072
            _append_interp((wx, wy, z_high), 22)
            _append_interp((wx, wy, dip_z), 14)
            # Gentle ±2mm ink-soak wiggle
            for ang in np.linspace(0.0, 2.0 * math.pi, 14):
                q_tgt, _ = self.ctrl.solve_brush_ik(
                    (wx + 0.002 * math.cos(ang), wy + 0.002 * math.sin(ang), dip_z), q_cur
                )
                waypoints_q.append(q_tgt)
                q_cur = q_tgt
            _append_interp((wx, wy, z_high), 16)

        return waypoints_q


if __name__ == "__main__":
    import json
    env = PaintingVLAEnv(obs_size=224, fps=15, seed=42)
    for tk in TASKS:
        env.reset(tk, seed=101)
        traj = env.generate_expert_trajectory()
        for q in traj:
            env.step(q)
        m = env.evaluate_episode()
        print(f"[{tk}] len={len(traj)} metrics={json.dumps(m, ensure_ascii=False)}")
