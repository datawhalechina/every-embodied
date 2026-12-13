"""Force-Aware AIRBOT P7 + G2P Watercolor Painting VLA Environment (6-Axis F/T + 500 Hz Z-Admittance).

Extends the 1:1 real-aligned MuJoCo venue scene (read-only from /data/Data14TB2/ddc_painting_vla) with:
  1. 6-axis Wrist/G2P Force-Torque sensor [fx, fy, fz, tx, ty, tz] + contact_flag -> 14-D observation.state.
  2. 8-D action [j1..j7, fz_target] where fz_target in [0.0, 1.2] N specifies desired normal contact force.
  3. 500 Hz Hybrid Z-Admittance controller (dt = 0.002 s, 33 sub-steps per 15 Hz VLA tick) tracking fz_target
     via damped least-squares Jacobian Z-compliance even under unseen paper Z-height shifts dz_bm in [-3, +3] mm.
  4. Full support for both Force-Aware 8-D policies and Position-Only 7-D baseline policies in paired evaluations.
"""
from __future__ import annotations

import copy
import math
import os
import sys
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

REF_VLA_ROOT = Path("/data/Data14TB2/ddc_painting_vla")
PAINTING_ROOT = REF_VLA_ROOT / "painting_p7"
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

STATE_NAMES = [
    "j1", "j2", "j3", "j4", "j5", "j6", "j7",
    "fx", "fy", "fz", "tx", "ty", "tz", "contact_flag",
]
ACTION_NAMES = ["j1", "j2", "j3", "j4", "j5", "j6", "j7", "fz_target"]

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
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=float)


def pen_m_to_elastic_fz(pen_m: float) -> float:
    """Physically calibrated da Vinci #4 sable bristle + ferrule normal force model (N)."""
    if pen_m <= 0.0:
        return 0.0
    # Soft bristle bending (0..5 mm): 1.5 mm -> 0.21 N, 3.0 mm -> 0.50 N, 4.0 mm -> 0.72 N
    fz = 120.0 * pen_m + 15000.0 * (pen_m ** 2)
    # Stiff ferrule bottom-out above 5.0 mm (crash / over-press regime)
    if pen_m > 0.005:
        fz += 800.0 * (pen_m - 0.005)
    return float(fz)


def press_to_target_fz(press: float) -> float:
    """Map normalized stroke pressure [0.06..1.0] to target normal force Fz (N) matching bristle mechanics."""
    p = float(np.clip(press, 0.06, 1.0))
    depth_m = 0.0014 + 0.0028 * p
    return float(np.clip(pen_m_to_elastic_fz(depth_m), 0.12, 0.90))


class PaintingVLAForceEnv:
    """Force-Aware MuJoCo environment with 6-axis wrist F/T sensing and 500 Hz Z-admittance control."""

    def __init__(
        self,
        obs_size: int = 224,
        fps: int = 15,
        seed: int = 0,
        enable_admittance: bool = True,
        admittance_D_z: float = 5.0,
        admittance_K_z: float = 6.0,
        admittance_max_dz_m: float = 0.006,
        sensor_noise: bool = True,
    ):
        self.obs_size = int(obs_size)
        self.fps = int(fps)
        self.rng = np.random.default_rng(seed)
        self.enable_admittance = bool(enable_admittance)
        self.D_z = float(admittance_D_z)
        self.K_z = float(admittance_K_z)
        self.max_dz_m = float(admittance_max_dz_m)
        self.sensor_noise = bool(sensor_noise)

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

        self._jacp = np.zeros((3, self.model.nv), dtype=float)
        self._jacr = np.zeros((3, self.model.nv), dtype=float)

        # Runtime state
        self.task_key: str = "skill_a1_bamboo"
        self.perturbation: dict[str, float] = {}
        self.step_idx: int = 0
        self.prev_tip_xyz: np.ndarray | None = None
        self.q_nom_current: np.ndarray = np.array(P7_STANDBY_JOINTS, dtype=float)
        self.dz_adm: float = 0.0
        self.wrench_ema: np.ndarray = np.zeros(6, dtype=float)
        self.contact_flag: float = 0.0
        self._in_stroke: bool = False

        # Episode evaluation buffers
        self.target_core_pts: list[tuple[float, float]] = []
        self.contact_core_pts: list[tuple[float, float]] = []
        self.dip_min_xy_mm: float = 999.0
        self.dip_min_z_mm: float = 999.0
        self.dip_reached: bool = False
        self.vessel_collisions: int = 0

        # Force & contact diagnostics
        self.contact_fz_hist: list[float] = []
        self.all_fz_hist: list[float] = []
        self.fz_target_hist: list[float] = []
        self.dz_adm_mm_hist: list[float] = []
        self.over_press_steps: int = 0
        self.contact_steps: int = 0
        self.force_track_err_samples: list[float] = []
        self.air_miss_steps: int = 0
        self.commanded_contact_steps: int = 0

    def _find_black_well_xy(self) -> tuple[float, float]:
        cells = self.ctrl.layout["palette_2x6"]["cells"]
        if isinstance(cells, dict):
            xy = cells["sepia"]["xy"]
            return float(xy[0]), float(xy[1])
        c0 = cells[0]
        return float(c0["x"]), float(c0["y"])

    def _apply_perturbation(
        self,
        dx_bm: float,
        dy_bm: float,
        dyaw_bm_deg: float,
        dz_bm: float,
        dx_pal: float,
        dy_pal: float,
        dyaw_pal_deg: float,
    ) -> None:
        self.ctrl.layout = copy.deepcopy(self.base_layout)
        # Bookmark body + layout (with Z-height shift dz_bm!)
        self.model.body_pos[self.bm_body_id] = self.base_bm_pos + np.array([dx_bm, dy_bm, dz_bm])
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
        bm["paper_top_z"] = float(self.base_layout["bookmark"]["paper_top_z"] + dz_bm)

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
            "dz_bm_mm": round(dz_bm * 1000.0, 2),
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

        self.dz_adm = 0.0
        self.wrench_ema = np.zeros(6, dtype=float)
        self.contact_flag = 0.0
        self.contact_fz_hist = []
        self.all_fz_hist = []
        self.fz_target_hist = []
        self.dz_adm_mm_hist = []
        self.over_press_steps = 0
        self.contact_steps = 0
        self.force_track_err_samples = []
        self.air_miss_steps = 0
        self.commanded_contact_steps = 0

        if perturbation is None:
            dx_bm = float(self.rng.uniform(-0.012, 0.012))
            dy_bm = float(self.rng.uniform(-0.010, 0.010))
            dyaw_bm = float(self.rng.uniform(-4.0, 4.0))
            dz_bm = float(self.rng.uniform(-0.003, 0.003))
            dx_pal = float(self.rng.uniform(-0.014, 0.014))
            dy_pal = float(self.rng.uniform(-0.014, 0.014))
            dyaw_pal = float(self.rng.uniform(-4.5, 4.5))
        else:
            dx_bm = float(perturbation.get("dx_bm_mm", 0.0)) / 1000.0
            dy_bm = float(perturbation.get("dy_bm_mm", 0.0)) / 1000.0
            dyaw_bm = float(perturbation.get("dyaw_bm_deg", 0.0))
            dz_bm = float(perturbation.get("dz_bm_mm", 0.0)) / 1000.0
            dx_pal = float(perturbation.get("dx_pal_mm", 0.0)) / 1000.0
            dy_pal = float(perturbation.get("dy_pal_mm", 0.0)) / 1000.0
            dyaw_pal = float(perturbation.get("dyaw_pal_deg", 0.0))

        self._apply_perturbation(dx_bm, dy_bm, dyaw_bm, dz_bm, dx_pal, dy_pal, dyaw_pal)

        # Reset honest watercolor canvas & load matching pigment
        self.ctrl.canvas.reset()
        paint_key = TASKS[task_key]["paint"]
        self.ctrl.canvas.on_physical_palette_dip(paint_key)
        self._in_stroke = False
        self.ctrl._upload_canvas_to_mujoco_tex()

        # Starting joint pose with slight random jitter
        if task_key in ("skill_a1_bamboo", "skill_a2_sun"):
            sx, sy = self.ctrl.core_mm_to_desk_xy(27.0, 102.0)
            sz = self.ctrl.z_paper_at(sx, sy) + 0.048
            q0, _ = self.ctrl.solve_brush_ik((sx, sy, sz), np.array(P7_STANDBY_JOINTS))
            q0 = q0 + self.rng.uniform(-0.03, 0.03, size=7)
        else:
            q0 = np.array(P7_STANDBY_JOINTS, dtype=float) + self.rng.uniform(-0.06, 0.06, size=7)

        self.ctrl.q_current = np.clip(
            q0, self.model.jnt_range[:7, 0] + 0.05, self.model.jnt_range[:7, 1] - 0.05
        )
        self.q_nom_current = self.ctrl.q_current.copy()
        self.ctrl.g2p_opening_mm = 0.0
        self.ctrl._sync_mujoco_state()
        self.prev_tip_xyz = self.data.site_xpos[self.ctrl.site_brush_tip].copy()

        self._build_target_reference()
        return self.get_obs()

    def _build_target_reference(self) -> None:
        if self.task_key == "skill_a1_bamboo":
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
            pts = []
            cx0, cy0, r = 21.0, 92.0, 10.0
            for a in np.linspace(0.0, 2.0 * math.pi, 32):
                pts.append((cx0 + r * math.cos(a), cy0 + r * math.sin(a)))
            self.target_core_pts = pts

    def _compute_wrist_wrench(self, tip: np.ndarray, tip_vel: np.ndarray, pen_m: float, on_board: bool) -> np.ndarray:
        """Compute 6-axis wrench [fx, fy, fz, tx, ty, tz] in canonical G2P/wrist frame (+Z = upward normal)."""
        f_world = np.zeros(3, dtype=float)
        tau_world = np.zeros(3, dtype=float)
        wrist_pos = self.data.site_xpos[self.ctrl.site_g2p_tcp]

        # 1. Brush-paper / board compliant contact force
        if on_board and pen_m > 0.0:
            fz_el = pen_m_to_elastic_fz(pen_m)
            fz_damp = 2.0 * max(0.0, -float(tip_vel[2]))
            fz_n = max(0.0, fz_el + fz_damp)
            v_xy = tip_vel[:2]
            f_xy = -0.22 * fz_n * np.tanh(v_xy / 0.005)
            f_paper = np.array([f_xy[0], f_xy[1], fz_n], dtype=float)
            f_world += f_paper
            tau_world += np.cross(tip - wrist_pos, f_paper)

        # 2. Real MuJoCo mj_contactForce from hard palette/basin vessel collisions
        for i in range(int(self.data.ncon)):
            c = self.data.contact[i]
            n1 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, c.geom1) or ""
            n2 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, c.geom2) or ""
            is_b1 = "brush_" in n1
            is_b2 = "brush_" in n2
            is_v1 = ("pal_" in n1) or ("basin_" in n1)
            is_v2 = ("pal_" in n2) or ("basin_" in n2)
            if (is_b1 and is_v2) or (is_b2 and is_v1):
                f6 = np.zeros(6, dtype=float)
                mujoco.mj_contactForce(self.model, self.data, i, f6)
                R_c = c.frame.reshape(3, 3)
                f_c_world = R_c.T @ f6[:3]
                if is_b1:
                    f_c_world = -f_c_world
                f_c_world = np.clip(f_c_world, -20.0, 20.0)
                f_world += f_c_world
                tau_world += np.cross(c.pos - wrist_pos, f_c_world)

        # 3. Rotate to canonical G2P/wrist sensor frame (+Z_sens = -X_flange, det=+1)
        R_fl = self.data.site_xmat[self.ctrl.site_g2p_tcp].reshape(3, 3)
        R_sens = np.column_stack([R_fl[:, 1], -R_fl[:, 2], -R_fl[:, 0]])
        f_sens = R_sens.T @ f_world
        tau_sens = R_sens.T @ tau_world
        raw = np.concatenate([f_sens, tau_sens])

        if self.sensor_noise:
            noise_f = self.rng.normal(0.0, 0.004, size=3)
            noise_t = self.rng.normal(0.0, 0.0004, size=3)
            raw = raw + np.concatenate([noise_f, noise_t])

        # EMA low-pass filter
        alpha = 0.35
        self.wrench_ema = alpha * raw + (1.0 - alpha) * self.wrench_ema
        self.contact_flag = 1.0 if float(self.wrench_ema[2]) > 0.04 else 0.0
        return self.wrench_ema.copy()

    def _apply_z_admittance_ik(self, q_nom: np.ndarray, dz: float, q_lo: np.ndarray, q_hi: np.ndarray) -> np.ndarray:
        """Apply compliant Z-offset dz (in [-6, +6] mm) on top of q_nom via fast damped Jacobian."""
        if abs(dz) < 1e-6:
            return q_nom
        self.data.qpos[:7] = q_nom
        mujoco.mj_forward(self.model, self.data)
        mujoco.mj_jacSite(self.model, self.data, self._jacp, self._jacr, self.ctrl.site_brush_tip)
        Jp = self._jacp[:, :7]
        Jr = self._jacr[:, :7]
        J = np.vstack([Jp, Jr * 0.45])
        JJT = J @ J.T + (0.018 ** 2) * np.eye(6)
        err6 = np.array([0.0, 0.0, dz, 0.0, 0.0, 0.0], dtype=float)
        dq = J.T @ np.linalg.solve(JJT, err6)
        return np.clip(q_nom + np.clip(dq, -0.15, 0.15), q_lo, q_hi)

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
        state_14 = np.concatenate([
            self.ctrl.q_current.astype(np.float32),
            self.wrench_ema.astype(np.float32),
            np.array([self.contact_flag], dtype=np.float32),
        ])
        return {
            "observation.images.top": top_img,
            "observation.images.wrist": wrist_img,
            "observation.state": state_14,
            "observation.state_7d": self.ctrl.q_current.astype(np.float32).copy(),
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

    def step(self, action: np.ndarray) -> tuple[dict[str, Any], dict[str, Any]]:
        act = np.asarray(action, dtype=float).reshape(-1)
        if act.shape[0] == 8:
            action_q = act[:7]
            fz_target = float(np.clip(act[7], 0.0, 1.2))
        elif act.shape[0] == 7:
            action_q = act[:7]
            fz_target = 0.0
        else:
            raise ValueError(f"Expected 7-D or 8-D action, got {act.shape}")

        q_lo = self.model.jnt_range[:7, 0] + 0.03
        q_hi = self.model.jnt_range[:7, 1] - 0.03

        q_nom_prev = self.q_nom_current.copy()
        q_target = np.clip(action_q, q_lo, q_hi)
        dq = np.clip(q_target - q_nom_prev, -0.18, 0.18)
        q_nom_next = np.clip(q_nom_prev + dq, q_lo, q_hi)

        # 500 Hz physics & Z-admittance loop (33 sub-steps * 0.002 s = 0.066 s ~ 15 Hz)
        dt = float(self.model.opt.timestep)  # 0.002 s (500 Hz)
        n_sub = 33
        deposit_indices = {8, 16, 24, 33}
        canvas_dirty = False
        step_fz_max = 0.0
        step_pen_max = -1.0

        for k in range(1, n_sub + 1):
            a = k / n_sub
            q_nom_k = q_nom_prev * (1.0 - a) + q_nom_next * a

            # Hybrid Z-admittance update at 500 Hz (asymmetric damping prevents free-air windup & impact spikes)
            if self.enable_admittance and fz_target > 0.05:
                fz_meas = float(self.wrench_ema[2])
                err_f = fz_meas - fz_target - self.K_z * self.dz_adm
                # Fast upward yield on contact overshoot; gentle downward search in free air
                d_eff = 2.8 if err_f > 0.0 else (8.5 if fz_meas < 0.04 else self.D_z)
                self.dz_adm += (dt / d_eff) * err_f
                # Anti-windup: cap downward free-air search to -4.5 mm, upward yield to +6.0 mm
                lo_dz = -0.0045 if fz_meas < 0.04 else -self.max_dz_m
                self.dz_adm = float(np.clip(self.dz_adm, lo_dz, self.max_dz_m))
            else:
                self.dz_adm *= math.exp(-dt / 0.035)
                if abs(self.dz_adm) < 1e-6:
                    self.dz_adm = 0.0

            q_exec = self._apply_z_admittance_ik(q_nom_k, self.dz_adm, q_lo, q_hi)
            self.ctrl.q_current = q_exec
            self.ctrl._sync_mujoco_state()

            tip = self.data.site_xpos[self.ctrl.site_brush_tip].copy()
            tip_vel = (tip - self.prev_tip_xyz) / dt if self.prev_tip_xyz is not None else np.zeros(3)

            z_paper = self.ctrl.z_paper_at(float(tip[0]), float(tip[1]))
            pen_m = z_paper - float(tip[2])
            cx_mm, cy_mm = self.ctrl.desk_xy_to_core_mm(float(tip[0]), float(tip[1]))
            bm = self.ctrl.layout["bookmark"]
            on_bookmark = (0.0 <= cx_mm <= bm["core_w_mm"]) and (0.0 <= cy_mm <= bm["core_h_mm"])
            on_board = (-40.0 <= cx_mm <= bm["core_w_mm"] + 40.0) and (-40.0 <= cy_mm <= bm["core_h_mm"] + 40.0)

            wrench = self._compute_wrist_wrench(tip, tip_vel, pen_m, on_board)
            step_fz_max = max(step_fz_max, float(wrench[2]))
            step_pen_max = max(step_pen_max, float(pen_m))

            # Deposit watercolor ink at ~4x per 15 Hz frame (matching baseline canvas density)
            if k in deposit_indices:
                if pen_m >= -0.0004 and on_bookmark:
                    if not self._in_stroke:
                        self.ctrl.canvas.begin_stroke(soft=0.06, reach=240.0)
                        self._in_stroke = True
                    if self.ctrl.canvas.deposit_contact_mm(cx_mm, cy_mm, pen_m):
                        self.contact_core_pts.append((cx_mm, cy_mm))
                        canvas_dirty = True
                else:
                    if self._in_stroke:
                        if hasattr(self.ctrl.canvas, "end_stroke"):
                            self.ctrl.canvas.end_stroke()
                        self._in_stroke = False

            # Track dip metrics for B2
            if self.task_key == "skill_b2_dip" and k in deposit_indices:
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

        self.q_nom_current = q_nom_next.copy()
        if canvas_dirty:
            self.ctrl._upload_canvas_to_mujoco_tex()

        # Per-step force & contact diagnostics
        fz_now = float(self.wrench_ema[2])
        self.all_fz_hist.append(fz_now)
        self.fz_target_hist.append(fz_target)
        self.dz_adm_mm_hist.append(self.dz_adm * 1000.0)

        if fz_now > 0.04:
            self.contact_steps += 1
            self.contact_fz_hist.append(fz_now)
        if step_pen_max > 0.0052 or step_fz_max > 1.20:
            self.over_press_steps += 1
        if fz_target > 0.05:
            self.commanded_contact_steps += 1
            if step_pen_max < -0.0004:
                self.air_miss_steps += 1
            else:
                self.force_track_err_samples.append(abs(fz_now - fz_target))

        self.vessel_collisions = self.ctrl.collision_count
        self.step_idx += 1
        info = {
            "tip_xyz": self.prev_tip_xyz.tolist(),
            "wrench": self.wrench_ema.tolist(),
            "fz_target": fz_target,
            "dz_adm_mm": round(self.dz_adm * 1000.0, 3),
        }
        return self.get_obs(), info

    def evaluate_episode(self) -> dict[str, Any]:
        tip = self.data.site_xpos[self.ctrl.site_brush_tip].copy()
        mean_fz = float(np.mean(self.contact_fz_hist)) if self.contact_fz_hist else 0.0
        max_fz = float(np.max(self.all_fz_hist)) if self.all_fz_hist else 0.0
        over_press_pct = float(self.over_press_steps / max(1, self.step_idx) * 100.0)
        air_miss_pct = float(self.air_miss_steps / max(1, self.commanded_contact_steps) * 100.0) if self.commanded_contact_steps > 0 else 0.0
        mean_fz_err = float(np.mean(self.force_track_err_samples)) if self.force_track_err_samples else 0.0
        max_abs_dz_adm = float(np.max(np.abs(self.dz_adm_mm_hist))) if self.dz_adm_mm_hist else 0.0

        res: dict[str, Any] = {
            "task": self.task_key,
            "prompt": TASKS[self.task_key]["prompt"],
            "perturbation": self.perturbation,
            "steps": self.step_idx,
            "vessel_collisions": int(self.vessel_collisions),
            "mean_fz_N": round(mean_fz, 3),
            "max_fz_N": round(max_fz, 3),
            "mean_fz_track_err_N": round(mean_fz_err, 3),
            "over_press_steps": int(self.over_press_steps),
            "over_press_pct": round(over_press_pct, 2),
            "air_miss_pct": round(air_miss_pct, 2),
            "max_abs_dz_adm_mm": round(max_abs_dz_adm, 2),
        }

        if self.task_key in ("skill_a1_bamboo", "skill_a2_sun"):
            if not self.contact_core_pts or not self.target_core_pts:
                res.update({
                    "contact_pts": 0, "mean_err_mm": 99.0, "coverage_pct": 0.0,
                    "end_lifted": True, "air_miss_episode": True, "over_press_episode": False,
                    "geom_success": False, "success": False,
                })
                return res
            c_arr = np.asarray(self.contact_core_pts, dtype=float)
            t_arr = np.asarray(self.target_core_pts, dtype=float)
            d_c2t = np.min(np.linalg.norm(c_arr[:, None, :] - t_arr[None, :, :], axis=2), axis=1)
            d_t2c = np.min(np.linalg.norm(t_arr[:, None, :] - c_arr[None, :, :], axis=2), axis=1)
            mean_err = float(np.mean(d_c2t))
            cov_pct = float(np.mean(d_t2c < 6.0) * 100.0)
            lifted = float(tip[2]) > self.ctrl.z_paper_at(float(tip[0]), float(tip[1])) + 0.015
            air_miss_ep = cov_pct < 70.0
            over_press_ep = (max_fz > 1.25) or (self.over_press_steps >= 5)
            geom_ok = (mean_err < 5.5) and (cov_pct >= 70.0) and (self.vessel_collisions == 0)
            ok = geom_ok and (not over_press_ep)
            res.update({
                "contact_pts": len(self.contact_core_pts),
                "mean_err_mm": round(mean_err, 2),
                "coverage_pct": round(cov_pct, 1),
                "end_lifted": lifted,
                "air_miss_episode": bool(air_miss_ep),
                "over_press_episode": bool(over_press_ep),
                "geom_success": bool(geom_ok),
                "success": bool(ok),
            })
        elif self.task_key == "skill_b1_align":
            tx, ty = self.ctrl.core_mm_to_desk_xy(27.25, 78.0)
            tz = self.ctrl.z_paper_at(tx, ty) + 0.004
            xy_err = math.hypot(float(tip[0]) - tx, float(tip[1]) - ty) * 1000.0
            z_err = abs(float(tip[2]) - tz) * 1000.0
            over_press_ep = (max_fz > 1.25) or (self.over_press_steps >= 3)
            geom_ok = (xy_err < 5.5) and (z_err < 4.5) and (self.vessel_collisions == 0)
            ok = geom_ok and (not over_press_ep)
            res.update({
                "final_xy_err_mm": round(xy_err, 2),
                "final_z_err_mm": round(z_err, 2),
                "air_miss_episode": False,
                "over_press_episode": bool(over_press_ep),
                "geom_success": bool(geom_ok),
                "success": bool(ok),
            })
        elif self.task_key == "skill_b2_dip":
            end_z_mm = float(tip[2]) * 1000.0
            geom_ok = self.dip_reached and (end_z_mm >= 35.0) and (self.vessel_collisions == 0)
            res.update({
                "dip_min_xy_mm": round(self.dip_min_xy_mm, 2),
                "dip_min_z_mm": round(self.dip_min_z_mm, 2),
                "end_lift_z_mm": round(end_z_mm, 2),
                "dip_reached": bool(self.dip_reached),
                "air_miss_episode": not bool(self.dip_reached),
                "over_press_episode": False,
                "geom_success": bool(geom_ok),
                "success": bool(geom_ok),
            })
        return res

    def generate_expert_trajectory(self, use_nominal_z_for_test: bool = False) -> list[np.ndarray]:
        """Generate smooth 15 Hz 8-D expert trajectory [q(7), fz_target(1)] for the current task."""
        q_cur = self.ctrl.q_current.copy()
        waypoints_8d: list[np.ndarray] = []

        # Optional test hook: plan at unperturbed Z (dz_bm=0) to verify Z-admittance alone tracks unseen dz_bm!
        z_bias = -self.perturbation.get("dz_bm_mm", 0.0) / 1000.0 if use_nominal_z_for_test else 0.0

        def _append_interp(tip_xyz: tuple[float, float, float], n_steps: int, fz_tgt: float = 0.0) -> None:
            nonlocal q_cur
            tx, ty, tz = tip_xyz
            q_tgt, _ = self.ctrl.solve_brush_ik((tx, ty, tz + z_bias), q_cur)
            for k in range(1, n_steps + 1):
                a = 0.5 - 0.5 * math.cos(math.pi * (k / n_steps))
                q_k = q_cur * (1.0 - a) + q_tgt * a
                waypoints_8d.append(np.concatenate([q_k, [fz_tgt]]))
            q_cur = q_tgt

        def _append_linear_tip(p0: np.ndarray, p1: np.ndarray, n_steps: int, press_fn=None) -> None:
            nonlocal q_cur
            for k in range(1, n_steps + 1):
                t = k / n_steps
                xy = p0[:2] * (1.0 - t) + p1[:2] * t
                if press_fn is not None:
                    pr = float(press_fn(t))
                    z = self.ctrl.press_to_target_z(pr, float(xy[0]), float(xy[1])) + z_bias
                    fz_tgt = press_to_target_fz(pr)
                else:
                    z = float(p0[2] * (1.0 - t) + p1[2] * t) + z_bias
                    fz_tgt = 0.0
                q_tgt, _ = self.ctrl.solve_brush_ik((float(xy[0]), float(xy[1]), float(z)), q_cur)
                waypoints_8d.append(np.concatenate([q_tgt, [fz_tgt]]))
                q_cur = q_tgt

        if self.task_key == "skill_a1_bamboo":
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
                _append_interp((wx0, wy0, z_hover), 12 if idx == 0 else 8, fz_tgt=0.0)
                z_start = self.ctrl.press_to_target_z(0.18, wx0, wy0)
                _append_interp((wx0, wy0, self.ctrl.z_paper_at(wx0, wy0) + 0.002), 3, fz_tgt=0.0)
                _append_interp((wx0, wy0, z_start), 2, fz_tgt=press_to_target_fz(0.18))
                _append_linear_tip(
                    np.array([wx0, wy0, z_start]),
                    np.array([wx1, wy1, z_start]),
                    16,
                    press_fn=lambda t: 0.16 + 0.72 * math.sin(math.pi * t),
                )
                _append_interp((wx1, wy1, self.ctrl.z_paper_at(wx1, wy1) + 0.018), 5, fz_tgt=0.0)
                if idx < len(nodes):
                    nx, ny = nodes[idx]
                    nwx0, nwy0 = self.ctrl.core_mm_to_desk_xy(nx - 2.6, ny + 0.3)
                    nwx1, nwy1 = self.ctrl.core_mm_to_desk_xy(nx + 2.6, ny - 0.3)
                    _append_interp((nwx0, nwy0, self.ctrl.z_paper_at(nwx0, nwy0) + 0.015), 5, fz_tgt=0.0)
                    _append_linear_tip(
                        np.array([nwx0, nwy0, self.ctrl.press_to_target_z(0.28, nwx0, nwy0)]),
                        np.array([nwx1, nwy1, self.ctrl.press_to_target_z(0.28, nwx1, nwy1)]),
                        6,
                        press_fn=lambda t: 0.25 + 0.35 * math.sin(math.pi * t),
                    )
                    _append_interp((nwx1, nwy1, self.ctrl.z_paper_at(nwx1, nwy1) + 0.018), 4, fz_tgt=0.0)
            wx_end, wy_end = self.ctrl.core_mm_to_desk_xy(30.8, 74.0)
            _append_interp((wx_end, wy_end, self.ctrl.z_paper_at(wx_end, wy_end) + 0.050), 10, fz_tgt=0.0)

        elif self.task_key == "skill_a2_sun":
            cx0, cy0, r = 21.0, 92.0, 10.0
            wx0, wy0 = self.ctrl.core_mm_to_desk_xy(cx0 + r, cy0)
            _append_interp((wx0, wy0, self.ctrl.z_paper_at(wx0, wy0) + 0.022), 14, fz_tgt=0.0)
            _append_interp((wx0, wy0, self.ctrl.z_paper_at(wx0, wy0) + 0.002), 4, fz_tgt=0.0)
            _append_interp((wx0, wy0, self.ctrl.press_to_target_z(0.55, wx0, wy0)), 2, fz_tgt=press_to_target_fz(0.55))
            fz_sun = press_to_target_fz(0.62)
            for k in range(1, 49):
                ang = 2.0 * math.pi * (k / 36.0)
                rad = r if k <= 36 else r * (1.0 - 0.45 * ((k - 36) / 12.0))
                wx, wy = self.ctrl.core_mm_to_desk_xy(cx0 + rad * math.cos(ang), cy0 + rad * math.sin(ang))
                z = self.ctrl.press_to_target_z(0.62, wx, wy) + z_bias
                q_tgt, _ = self.ctrl.solve_brush_ik((wx, wy, z), q_cur)
                waypoints_8d.append(np.concatenate([q_tgt, [fz_sun]]))
                q_cur = q_tgt
            wx_c, wy_c = self.ctrl.core_mm_to_desk_xy(cx0, cy0)
            _append_interp((wx_c, wy_c, self.ctrl.z_paper_at(wx_c, wy_c) + 0.052), 14, fz_tgt=0.0)

        elif self.task_key == "skill_b1_align":
            tx, ty = self.ctrl.core_mm_to_desk_xy(27.25, 78.0)
            z_mid = self.ctrl.z_paper_at(tx, ty) + 0.078
            z_tgt = self.ctrl.z_paper_at(tx, ty) + 0.004
            _append_interp((tx, ty, z_mid), 26, fz_tgt=0.0)
            _append_interp((tx, ty, z_tgt), 22, fz_tgt=0.0)
            for _ in range(6):
                waypoints_8d.append(np.concatenate([q_cur.copy(), [0.0]]))

        elif self.task_key == "skill_b2_dip":
            wx, wy = self._find_black_well_xy()
            dip_z = float(self.ctrl.layout["palette_2x6"]["dip_z"])
            z_high = 0.072
            _append_interp((wx, wy, z_high), 22, fz_tgt=0.0)
            _append_interp((wx, wy, dip_z), 14, fz_tgt=0.0)
            for ang in np.linspace(0.0, 2.0 * math.pi, 14):
                q_tgt, _ = self.ctrl.solve_brush_ik(
                    (wx + 0.002 * math.cos(ang), wy + 0.002 * math.sin(ang), dip_z), q_cur
                )
                waypoints_8d.append(np.concatenate([q_tgt, [0.0]]))
                q_cur = q_tgt
            _append_interp((wx, wy, z_high), 16, fz_tgt=0.0)

        return waypoints_8d


if __name__ == "__main__":
    print("=== Physics Sanity Check: Nominal-Z Trajectory under unseen dz_bm = -2.5, 0.0, +2.5 mm ===")
    for adm in (False, True):
        env = PaintingVLAForceEnv(obs_size=224, fps=15, seed=42, enable_admittance=adm)
        for dz_mm in (-2.5, 0.0, +2.5):
            for tk in ("skill_a1_bamboo", "skill_a2_sun"):
                env.reset(tk, seed=101, perturbation={"dz_bm_mm": dz_mm})
                traj = env.generate_expert_trajectory(use_nominal_z_for_test=True)
                for act in traj:
                    env.step(act if adm else act[:7])
                m = env.evaluate_episode()
                print(
                    f"[adm={str(adm):5s} dz={dz_mm:+.1f}mm {tk:15s}] "
                    f"succ={str(m['success']):5s} geom={str(m['geom_success']):5s} "
                    f"cov={m['coverage_pct']:5.1f}% err={m['mean_err_mm']:4.2f}mm "
                    f"Fz(mean/max)={m['mean_fz_N']:.2f}/{m['max_fz_N']:.2f}N "
                    f"trackErr={m['mean_fz_track_err_N']:.3f}N "
                    f"overP={m['over_press_steps']:2d} dzAdmMax={m['max_abs_dz_adm_mm']:.2f}mm"
                )

